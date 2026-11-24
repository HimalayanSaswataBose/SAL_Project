"""Command-line options and setup shared by every task's train.py."""
import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch

from common.anticollapse import AntiCollapse, default_layers
from common.lora import configure_encoder
from common.model import TaskModel
from common.ssl import MaskedReconstruction
from common.trainer import TrainConfig
from encoder.arch import ARCHS, LORA_TARGETS, build_arch
from encoder.build import build_encoder, fingerprint
from encoder.configs import CONFIGS, DEFAULT
from encoder.conformer import FRONTENDS

ROOT = Path(__file__).resolve().parents[1]


ARCH_DIR = {"hubert": "hubert_base", "cpc": "cpc", "vit": "vit_base", "hubert_cnn": "hubert_base_cnnlora",
            "hubert_mel": "hubert_base_mel", "conformer_hubertfe": "d1024_L4_hubertfe",
            "conformer_hubertfe_conv": "d1024_L4_hubertfe_convlora", "conformer_mel20": "d1024_L4_mel20",
            "conformer_cpcfe": "d1024_L4_cpcfe", "conformer_cpcfe_conv": "d1024_L4_cpcfe_convlora",
            "conformer_vitfe": "d1024_L4_vitfe", "fbank": "fbank_linear",
            "tera": "tera_large", "tera_s2": "tera_large_s2", "vit_s2": "vit_base_s2"}


def encoder_dir(encoder, frontend, arch="conformer"):
    """Run-directory level for the encoder: d1024_L4 (filterbank front end), d1024_L4_patch, or the
    baseline architecture (hubert_base, cpc, vit_base)."""
    if arch != "conformer":
        return ARCH_DIR[arch]
    return encoder if frontend == "fbank" else f"{encoder}_{frontend}"


def parser(task, defaults):
    p = argparse.ArgumentParser(description=f"Train the {task} task on the frozen random Conformer.")
    p.add_argument("--mode", choices=["lora", "full", "head"], default="lora",
                   help="lora: adapters on frozen W0; full: full-rank baseline; head: decoder-only probe")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--encoder", default=DEFAULT, choices=[*CONFIGS, "smoke"])
    p.add_argument("--arch", choices=ARCHS, default="conformer",
                   help="encoder architecture: our Conformer (--encoder, --frontend) or a baseline's "
                        "(hubert, cpc, vit: encoder/arch.py)")
    p.add_argument("--frontend", choices=FRONTENDS, default="fbank",
                   help="fbank: log-mel filterbank frames through the conv subsampler; patch: AST-style "
                        "linear embedding of 7x16 spectrogram patches (encoder/conformer.py)")
    p.add_argument("--seed", type=int, default=0,
                   help="the one seed of the run: W0, adapters, decoder, dropout, augmentation, batch order "
                        "(keep it the same across tasks so they share W0)")
    p.add_argument("--use-pitch", action="store_true", help="append log-F0 + voicing channels to the input")
    p.add_argument("--anticollapse", choices=["none", "vicreg"], default="none",
                   help="VICReg variance/covariance regulariser on encoder blocks (ignored for --mode head)")
    p.add_argument("--ac-weight", type=float, default=1.0, help="weight of the anti-collapse loss")
    p.add_argument("--ac-gamma", type=float, default=0.5, help="target per-dimension temporal std")
    p.add_argument("--ac-cov", type=float, default=0.04, help="covariance weight relative to variance (VICReg 1:25)")
    p.add_argument("--ac-uniformity", type=float, default=0.0, help="weight of the uniformity term (0 = off)")
    p.add_argument("--ac-layers", default="auto", help="blocks to regularise, e.g. 2,4 (auto = quarter depths)")
    p.add_argument("--ssl", choices=["none", "masked_recon"], default="none",
                   help="auxiliary self-supervised loss on the encoder (common/ssl.py; ignored for --mode head)")
    p.add_argument("--ssl-weight", type=float, default=1.0, help="weight of the SSL loss")
    p.add_argument("--ssl-mask-prob", type=float, default=0.15, help="fraction of 40 ms encoder frames masked")
    p.add_argument("--ssl-span", type=int, default=3, help="masked span length in encoder frames (3 = 120 ms)")
    p.add_argument("--max-steps", type=int, default=defaults.get("max_steps", 20000))
    p.add_argument("--lr", type=float, default=None, help="default: 1e-3 (lora/head), 3e-4 (full)")
    p.add_argument("--eval-every", type=int, default=defaults.get("eval_every", 1000))
    p.add_argument("--patience", type=int, default=defaults.get("patience", 5),
                   help="stop after this many evaluations without a better dev macro-F1")
    p.add_argument("--max-frames", type=int, default=None,
                   help="padded input frames per training batch (segment tasks; default 24000, 16000 for full)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--in-memory", action="store_true", help="load features into RAM (needs ~6 GB for train-clean-100)")
    p.add_argument("--out", default=None, help="run directory (default runs/<task>/<encoder>/<mode>_r<rank>_s<seed>)")
    p.add_argument("--encoder-init", default=None,
                   help="start the encoder from a pre-training checkpoint (tasks/ssl_hubert ssl_final.pt): its LoRA "
                        "adapters or full weights are loaded onto W0 before --mode applies (head: all frozen)")
    p.add_argument("--smoke", action="store_true",
                   help="tiny encoder, a few steps on a few batches: checks the pipeline end to end on CPU")
    return p


STREAMS = {"train": 1, "ssl_head": 2}


def stream_seed(seed, stream):
    """Seed of one of a run's random streams, derived from --seed. W0 takes --seed itself (its own
    generator, see encoder/build.py); the other streams must not reuse that integer, or they would
    replay W0's random numbers (the first LoRA A matrices would be scaled copies of W0's first layer)."""
    return int(np.random.SeedSequence([seed, STREAMS[stream]]).generate_state(1)[0])


def setup(task, args, lora_cfg, n_classes, kind, feat_dim, run_group=None, decoder_kw=None, model_kw=None,
          arch_kw=None):
    """One seed drives everything: W0 = f(--seed); python/numpy/torch (CPU and every GPU: LoRA and
    decoder init, dropout, SpecAugment, SSL masks, DataLoader worker seeds -> training crops) from
    stream_seed(seed, "train"); the SSL head from its own stream; batch order from
    default_rng([seed, epoch]) in common/samplers.py."""
    if args.smoke:
        args.encoder, args.max_steps, args.eval_every, args.num_workers = "smoke", 3, 3, 0
    train_seed = stream_seed(args.seed, "train")
    random.seed(train_seed)
    np.random.seed(train_seed)  # generate_state gives uint32, within numpy's range
    arch = getattr(args, "arch", "conformer")
    if arch == "conformer":
        encoder = build_encoder(args.encoder, seed=args.seed, in_dim=feat_dim, frontend=args.frontend)
        targets = lora_cfg["targets"]
    else:  # a baseline's architecture; its own LoRA targets (attention, or every matrix for CPC)
        encoder = build_arch(arch, seed=args.seed, small=args.smoke, **(arch_kw or {}))
        targets = LORA_TARGETS[arch]
    w0 = fingerprint(encoder)
    init = getattr(args, "encoder_init", None)
    if init:  # e.g. the self-supervised builds, probed with SUPERB's frozen-encoder protocol (--mode head)
        from common.lora import apply_lora
        ckpt = torch.load(init, map_location="cpu", weights_only=False)
        icfg = ckpt["config"]
        assert icfg["arch"] == arch and icfg["w0_fingerprint"] == w0, f"{init} was trained on another W0"
        if icfg["mode"] == "lora":
            apply_lora(encoder, icfg["lora_targets"], icfg["rank"], icfg["alpha"], 0.0)
        own = dict(encoder.named_parameters())
        for n, v in ckpt["encoder"].items():
            own[n].data.copy_(v)
    torch.manual_seed(train_seed)
    rank = args.rank if args.mode == "lora" else None
    alpha = None if rank is None else lora_cfg["alpha_per_sqrt_rank"] * math.sqrt(rank)  # see tasks/phoneme/lora.py
    configure_encoder(encoder, args.mode, targets, rank, alpha, lora_cfg["dropout"])
    # Always attached: with weight 0 it only monitors collapse (per-block temporal std, frame cosine),
    # so runs with and without VICReg log the same statistics. A frozen encoder (--mode head) has
    # nothing to regularise.
    vicreg = args.anticollapse == "vicreg" and args.mode != "head"
    layers = (default_layers(encoder.cfg.n_layers) if args.ac_layers == "auto"
              else tuple(int(x) for x in args.ac_layers.split(",")))
    ac = AntiCollapse(layers, weight=args.ac_weight if vicreg else 0.0, cov_weight=args.ac_cov,
                      unif_weight=args.ac_uniformity, gamma=args.ac_gamma)
    ssl = None
    assert arch.startswith("conformer") or (args.ssl == "none" and args.anticollapse == "none"), \
        "SSL and VICReg are implemented for the Conformer only; the baseline architectures run the base condition"
    if args.ssl == "masked_recon" and args.mode != "head":  # needs trainable encoder weights
        with torch.random.fork_rng():  # own RNG stream: the decoder below gets the same init with or without SSL
            torch.manual_seed(stream_seed(args.seed, "ssl_head"))
            rate = getattr(encoder, "rate", None)  # head-to-head Conformers: 10 ms log-mel frames per encoder frame
            ssl = MaskedReconstruction(encoder.cfg.d_model, mask_prob=args.ssl_mask_prob, span=args.ssl_span,
                                       weight=args.ssl_weight, **({"frames_per_step": rate} if rate else {}))
    model = TaskModel(encoder, n_classes, kind, **(decoder_kw or {}), **(model_kw or {}), anticollapse=ac, ssl=ssl)
    lr = args.lr or (3e-4 if args.mode == "full" else 1e-3)
    cfg = TrainConfig(max_steps=args.max_steps, lr=lr, eval_every=args.eval_every, patience=args.patience,
                      device=args.device, max_eval_batches=2 if args.smoke else 0)
    name = args.out or ROOT / "runs" / (run_group or task) / encoder_dir(args.encoder, args.frontend, arch) / (
        f"{args.mode}" + (f"_r{rank}" if rank else "") + f"_s{args.seed}"
        + ("_pitch" if args.use_pitch else "") + ("_vicreg" if vicreg else "") + ("_mrec" if ssl else "")
        + ("_smoke" if args.smoke else ""))
    info = {"task": task, "mode": args.mode, "rank": rank,
            "lora": dict(lora_cfg, alpha=alpha, scale=alpha / rank) if rank else None,
            "encoder": {"name": args.encoder if arch == "conformer" else encoder.cfg.name, "arch": arch,
                        "frontend": args.frontend if arch == "conformer" else encoder.cfg.input,
                        "seed": args.seed, "in_dim": feat_dim, "arch_kw": arch_kw or {},
                        "fingerprint": w0, "torch": str(torch.__version__)},  # plain str: weights_only loading
            "model_kw": model_kw or {}, "encoder_init": init,
            "seed": args.seed, "stream_seeds": {s: stream_seed(args.seed, s) for s in STREAMS},
            "num_workers": args.num_workers,  # training crops are drawn per data worker
            "use_pitch": args.use_pitch, "decoder": decoder_kw or {},
            "anticollapse": {"name": "vicreg" if vicreg else "monitor only", "layers": list(ac.layers),
                             "weight": ac.weight, "gamma": ac.gamma, "var_weight": ac.var_weight,
                             "cov_weight": ac.cov_weight, "uniformity_weight": ac.unif_weight},
            "ssl": None if ssl is None else {"name": "masked_recon", "weight": ssl.weight,
                                             "mask_prob": ssl.mask_prob, "span_frames": ssl.span}}
    return model, cfg, Path(name), info


def train_frames(args):
    """Frame budget per training batch. encoder.memcheck (d512_L16, bf16) measured ~0.29 MB of
    saved activations per input frame for LoRA and ~0.35 MB + 1.5 GB of states for full rank,
    so 24k frames (~7.9 GB) fits a 12 GB RTX 3080 Ti for LoRA/head and 16k (~7.7 GB) for full;
    the first d512_L16 LoRA run peaked at 4.4 GB. Shallower, wider configs need less per frame."""
    return args.max_frames or (16000 if args.mode == "full" else 24000)


def loader(dataset, batch_sampler, collate, args):
    return torch.utils.data.DataLoader(dataset, batch_sampler=batch_sampler, collate_fn=collate,
                                       num_workers=args.num_workers, pin_memory=args.device.startswith("cuda"))


def class_weights(labels, n_classes, power=0.5):
    """Inverse-frequency^power weights from training labels, normalised to mean 1."""
    c = np.bincount(labels, minlength=n_classes).astype(np.float64)
    w = np.where(c > 0, np.maximum(c, 1) ** -power, 0.0)
    return torch.tensor(w / w[c > 0].mean(), dtype=torch.float32)
