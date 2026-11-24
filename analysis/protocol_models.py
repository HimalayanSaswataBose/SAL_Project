"""Rebuild any trained run of the one-to-one protocols (our Conformers, the baselines, the head-to-heads) from
its config.json and best.pt, for analysis (analysis/ctc_attribution.py, analysis/protocol_tsne.py).

The model is W0 (a pure function of architecture and seed, checked against the saved fingerprint), LoRA
configured as in training (common/cli.setup), the task head, and the trainable tensors of best.pt.
"""
import json
import tarfile
from pathlib import Path

import torch

from common.data import task_meta
from common.lora import configure_encoder
from common.model import TaskModel
from encoder.arch import INPUT, LORA_TARGETS, build_arch
from encoder.build import build_encoder, fingerprint

KIND = {"phoneme_ctc": "ctc", "phone_cpc": "frame"}  # every other protocol task: one label per item


def extract(tar_path, dest):
    """config.json and best.pt of an archived run (/share6 .../runs/<task>/<enc>/<run>.tar) into dest/<run>."""
    dest = Path(dest)
    with tarfile.open(tar_path) as t:
        members = [m for m in t.getmembers() if Path(m.name).name in ("config.json", "best.pt", "results.json")]
        t.extractall(dest, members=members)
    return dest / Path(members[0].name).parent


def input_of(cfg):
    arch = cfg["encoder"]["arch"]
    return "fbank" if arch == "conformer" else INPUT[arch]


def load_run(path, device="cpu"):
    """(model in eval mode with frozen parameters, config dict)."""
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    enc, lora = cfg["encoder"], cfg.get("lora")
    arch = enc["arch"]
    if arch == "conformer":
        encoder = build_encoder(enc["name"], seed=enc["seed"], in_dim=enc["in_dim"], frontend=enc["frontend"])
        targets = lora["targets"] if lora else ()
    else:
        encoder = build_arch(arch, seed=enc["seed"], **(enc.get("arch_kw") or {}))
        targets = LORA_TARGETS[arch]
    assert fingerprint(encoder) == enc["fingerprint"], f"W0 does not match {path}"
    configure_encoder(encoder, cfg["mode"], targets if lora else (), cfg["rank"], lora["alpha"] if lora else None, 0.0)
    n_classes = len(task_meta(cfg["task"])["classes"])
    model = TaskModel(encoder, n_classes, KIND.get(cfg["task"], "utterance"), **(cfg.get("decoder") or {}),
                      **(cfg.get("model_kw") or {}))
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=False)["trainable"]
    own = model.state_dict()
    used = {k: v for k, v in state.items() if k in own}
    need = [k for k in own if "lora_" in k or k.startswith("decoder.")
            or (cfg["mode"] == "full" and k.startswith("encoder."))]
    missing = [k for k in need if k not in used]
    assert not missing, f"{path}: trainable tensors missing from best.pt: {missing[:5]}"
    model.load_state_dict(used, strict=False)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval().to(device), cfg
