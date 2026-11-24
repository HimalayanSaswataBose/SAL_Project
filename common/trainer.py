"""Training loop shared by every task.

Fixed step budget (the same for every rank, so ranks are compared at equal compute),
linear warmup + cosine LR, bf16 autocast on GPU, early stopping on dev macro-F1, and
checkpoints holding only the trainable tensors plus the W0 fingerprint.

Run directory:
  log.jsonl      a row every eval_every steps: running train loss, dev loss/accuracy/macro-F1
                 (these evaluations drive early stopping and best.pt), collapse statistics
  epochs.jsonl   a row per epoch: train loss, accuracy and macro-F1 over the epoch's batches
                 (training mode: dropout and augmentation on); dev loss, accuracy, macro-F1;
                 effective ranks (common/geometry.py) of the decoder's input vectors (train and
                 dev), of each encoder block's dev frames, and of the LoRA updates. The last row
                 is marked complete=false when the run stops mid-epoch.
  epochs/epoch_NNN.pt  trainable tensors after each epoch (not with SAL_EPOCH_CKPTS=0: the seed 1-2
                 replicates, 2026-11-16, keep only best.pt; training is unaffected)
  best.pt, results.json, config.json
  resume-eNNNN.pt/.json  with SAL_RESUME_EVERY=<seconds> (a PC worker, 2026-11-16): at an epoch's end, at most
                 that often, everything needed to go on with epoch NNNN (common/resume.py), removed when the
                 run finishes. A run directory holding one at the start goes on from it rather than from W0:
                 same data order, LR schedule, RNG streams, early-stopping state and logs (GPU kernels are
                 not bitwise deterministic, so it agrees with an uninterrupted run as reruns of a seed do).
  resumed.json   only in a resumed run: which machine trained which epochs
"""
import json
import math
import os
import random
import socket
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import editdistance
import numpy as np
import torch

from common import resume as rs
from common.geometry import Spectrum, lora_effective_ranks
from common.metrics import report

EPOCH_CKPTS = os.environ.get("SAL_EPOCH_CKPTS", "1") != "0"
RESUME_EVERY = float(os.environ.get("SAL_RESUME_EVERY", "0") or 0)  # s between resume states; 0 = none
from common.model import ctc_greedy


@dataclass
class TrainConfig:
    max_steps: int = 20000
    lr: float = 1e-3
    weight_decay: float = 0.0
    warmup: int = 500
    grad_clip: float = 5.0
    eval_every: int = 1000
    patience: int = 5
    device: str = "cuda"
    max_eval_batches: int = 0  # 0 = full dev set


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def trainable_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def identity(run_info, cfg):
    """What a resume state must share with the run that loads it: the run's definition, W0 included, not the
    machine (torch version, paths)."""
    enc = run_info.get("encoder") or {}
    init = run_info.get("encoder_init")
    return json.dumps({**{k: run_info.get(k) for k in ("task", "mode", "rank", "seed", "lora", "model_kw", "stream_seeds",
                                                       "num_workers", "use_pitch", "decoder", "anticollapse", "ssl")},
                       "encoder_init": os.path.basename(str(init)) if init else init,
                       "encoder": {k: enc.get(k) for k in ("name", "arch", "frontend", "seed", "in_dim", "arch_kw", "fingerprint")},
                       "train": {k: v for k, v in asdict(cfg).items() if k != "device"}}, sort_keys=True, default=str)


def rng_state(device):
    """Every random stream training draws from, in types torch.load(weights_only=True) accepts."""
    kind, keys, pos, has_gauss, gauss = np.random.get_state()
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if device.startswith("cuda") else None,
            "numpy": [kind, torch.from_numpy(keys.astype(np.int64)), int(pos), int(has_gauss), float(gauss)],
            "python": random.getstate()}


def set_rng_state(r, device):
    torch.set_rng_state(r["torch"])
    if r["cuda"] is not None and device.startswith("cuda"):
        torch.cuda.set_rng_state(r["cuda"])
    kind, keys, pos, has_gauss, gauss = r["numpy"]
    np.random.set_state((kind, keys.numpy().astype(np.uint32), pos, has_gauss, gauss))
    version, internal, gauss_next = r["python"]
    random.setstate((version, tuple(internal), gauss_next))


def machine(device):
    return {"host": socket.gethostname(), "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else "cpu"}


@torch.no_grad()
def predict(model, loader, device, max_batches=0):
    model.eval()
    preds, targets = [], []
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        batch = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            logp = model(batch)
        preds.append(logp.argmax(-1).cpu().numpy())
        targets.append(batch["labels"].cpu().numpy())
    model.train()
    return np.concatenate(preds), np.concatenate(targets)


@torch.no_grad()
def evaluate(model, loader, device, class_names, loss_fn, max_batches=0, geometry=False):
    """report() plus the mean loss; geometry=True adds the effective rank of the decoder's input
    vectors (`erank`) and of each encoder block's valid frames (`erank_b<k>`)."""
    model.eval()
    if isinstance(loss_fn, torch.nn.Module):
        loss_fn.eval()  # AAM-softmax counts margin-warmup steps in training mode only
    preds, targets, loss_sum, n = [], [], 0.0, 0
    edits, ref_len = 0, 0  # CTC: phone error rate
    pooled, blocks = Spectrum(), None
    ctc = getattr(model, "ctc", False)
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        batch = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(batch, layers=geometry)
        labels = batch["labels"]
        if ctc:
            loss_sum += model.ctc_loss(out.float(), batch).item() * len(labels)
            hyp = ctc_greedy(out, model.out_lengths, model.blank)
            refs = torch.split(batch["targets"].cpu(), batch["target_lengths"].cpu().tolist())
            edits += sum(editdistance.eval(h, r.tolist()) for h, r in zip(hyp, refs))
            ref_len += int(batch["target_lengths"].sum())
        else:
            loss_sum += loss_fn(out.float(), labels).item() * len(labels)
            preds.append(out.argmax(-1).cpu().numpy())
            targets.append(labels.cpu().numpy())
        n += len(labels)
        if geometry and model.pooled is not None:
            pooled.update(model.pooled)
            layers, lengths = model.layers
            valid = torch.arange(layers[0].shape[1], device=lengths.device)[None, :] < lengths[:, None]
            blocks = blocks or [Spectrum() for _ in layers]
            for spectrum, h in zip(blocks, layers):
                spectrum.update(h[valid])
    model.train()
    if isinstance(loss_fn, torch.nn.Module):
        loss_fn.train()
    if ctc:
        per = edits / max(1, ref_len)
        r = {"per": per, "score": 1 - per, "phones": ref_len, "loss": loss_sum / max(1, n)}
    else:
        r = {**report(np.concatenate(preds), np.concatenate(targets), class_names), "loss": loss_sum / max(1, n)}
        r["score"] = r[getattr(model, "select_on", "macro_f1")]  # what model selection maximises
    if geometry:
        r["erank"] = pooled.effective_rank() if not ctc else None
        r.update({f"erank_b{k}": s.effective_rank() for k, s in enumerate(blocks or [], 1)})
    return r


def fit(model, train_loader, dev_loader, test_loaders, loss_fn, class_names, cfg: TrainConfig,
        run_dir, run_info, augment=None):
    run_dir = Path(run_dir)
    (run_dir / "epochs").mkdir(parents=True, exist_ok=True)
    device = cfg.device
    model.to(device).train()
    if isinstance(loss_fn, torch.nn.Module):
        loss_fn.to(device)  # class weights live on the loss module
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg.warmup) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / cfg.max_steps))))

    n_enc = sum(p.numel() for n, p in model.named_parameters() if n.startswith("encoder.") and ".lora_" not in n)
    n_train_enc = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder."))
    n_dec = sum(p.numel() for p in model.decoder.parameters())
    n_aux = sum(p.numel() for n, p in model.named_parameters()  # e.g. the SSL reconstruction head
                if p.requires_grad and not n.startswith(("encoder.", "decoder.")))
    info = {**run_info, "train_config": asdict(cfg), "encoder_base_params": n_enc,
            "encoder_trainable_params": n_train_enc, "decoder_params": n_dec, "aux_head_params": n_aux,
            "encoder_trainable_fraction": n_train_enc / max(1, n_enc)}
    (run_dir / "config.json").write_text(json.dumps(info, indent=1))
    print(f"trainable: encoder {n_train_enc:,} ({100 * n_train_enc / max(1, n_enc):.2f}% of {n_enc:,}), decoder {n_dec:,}"
          + (f", auxiliary heads {n_aux:,}" if n_aux else ""), flush=True)

    step, epoch, best, bad_evals, t0 = 0, 0, -math.inf, 0, time.time()  # CTC scores (1 - PER) can be < -1
    running, running_aux, running_stats = [], [], {}
    param_names = {n for n, _ in model.named_parameters()}
    me, segments, saved_at = machine(device), [], time.time()

    def save_resume():
        """The state at the end of epoch `epoch` (the next one to run is epoch + 1); then older states go."""
        best_pt = run_dir / "best.pt"
        state = {"format": 1, "identity": identity(run_info, cfg), "epoch": epoch + 1, "step": step, "best": best,
                 "bad_evals": bad_evals, "sec": time.time() - t0, "trainable": trainable_state(model),
                 "buffers": {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k not in param_names},
                 "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "loss": ({"state": loss_fn.state_dict(), "steps": getattr(loss_fn, "steps", None)}
                          if isinstance(loss_fn, torch.nn.Module) else None),
                 "rng": rng_state(device), "running": [running, running_aux, running_stats],
                 "best_ckpt": torch.load(best_pt, map_location="cpu") if best_pt.exists() else None,
                 "logs": {f: (run_dir / f).read_text() if (run_dir / f).exists() else "" for f in ("log.jsonl", "epochs.jsonl")},
                 "segments": segments + [{**me, "from_epoch": start[0], "from_step": start[1], "to_epoch": epoch + 1,
                                          "to_step": step}]}
        name = f"resume-e{epoch + 1:04d}"
        tmp = run_dir / f".{name}.pt.tmp"
        torch.save(state, tmp)
        os.replace(tmp, run_dir / f"{name}.pt")
        info = {"epoch": epoch + 1, "step": step, "max_steps": cfg.max_steps, "best": best, "sec": round(state["sec"], 1),
                **me, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "bytes": (run_dir / f"{name}.pt").stat().st_size}
        (run_dir / f".{name}.json.tmp").write_text(json.dumps(info))
        os.replace(run_dir / f".{name}.json.tmp", run_dir / f"{name}.json")
        rs.prune(run_dir)
        print(f"resume state saved: {name} ({info['bytes'] / 2 ** 30:.2f} GB)", flush=True)

    found = rs.latest(run_dir)
    if found is not None:
        r = torch.load(found[1], map_location="cpu", weights_only=True)
        if r.get("format") != 1 or r.get("identity") != identity(run_info, cfg):
            print(f"resume state {found[1].name} belongs to another run definition: ignored, starting from W0", flush=True)
            for f in (found[2], found[1]):
                f.rename(f.with_name(f.name + ".rejected"))
        else:
            model.load_state_dict({**r["trainable"], **r["buffers"]}, strict=False)
            # hyperparameters from this run's optimiser (torch versions differ in the keys they keep), moments
            # and step counts from the state
            fresh = opt.state_dict()["param_groups"]
            for g, f in zip(r["opt"]["param_groups"], fresh):
                g.update({k: v for k, v in f.items() if k not in ("params", "lr", "initial_lr")})
            opt.load_state_dict(r["opt"])
            sched.load_state_dict(r["sched"])
            if r["loss"] is not None and isinstance(loss_fn, torch.nn.Module):
                loss_fn.load_state_dict(r["loss"]["state"])
                if r["loss"]["steps"] is not None:
                    loss_fn.steps = r["loss"]["steps"]
            if r["best_ckpt"] is not None:
                torch.save(r["best_ckpt"], run_dir / "best.pt")
            for f, text in r["logs"].items():  # rows written after the state was saved are dropped
                (run_dir / f).write_text(text)
            epoch, step, best, bad_evals = r["epoch"], r["step"], r["best"], r["bad_evals"]
            running, running_aux, running_stats = r["running"]
            segments, t0 = r["segments"], time.time() - r["sec"]
            set_rng_state(r["rng"], device)
            last = segments[-1]
            print(f"resumed at epoch {epoch} (step {step}) from {found[1].name}, saved on {last['host']} "
                  f"({last['gpu']}, torch {last['torch']})", flush=True)
    start = (epoch, step)

    log, epoch_log = open(run_dir / "log.jsonl", "a"), open(run_dir / "epochs.jsonl", "a")
    while step < cfg.max_steps and bad_evals < cfg.patience:
        train_loader.batch_sampler.set_epoch(epoch)
        epoch_batches, done_batches = len(train_loader.batch_sampler), 0
        ep_loss, ep_aux, ep_pred, ep_target, ep_pooled = [], [], [], [], Spectrum()
        for batch in train_loader:
            batch = to_device(batch, device)
            if augment is not None:
                batch["feats_clean"] = batch["feats"]  # SSL reconstructs un-augmented frames
                batch["feats"] = augment(batch["feats"], batch["lengths"])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                logp = model(batch)
            ctc = getattr(model, "ctc", False)
            loss = model.ctc_loss(logp.float(), batch) if ctc else loss_fn(logp.float(), batch["labels"])
            running.append(loss.item())
            ep_loss.append(running[-1])
            if not ctc:
                ep_pred.append(logp.detach().argmax(-1).cpu().numpy())
                ep_target.append(batch["labels"].cpu().numpy())
                ep_pooled.update(model.pooled)
            if model.aux_loss is not None:  # anti-collapse and/or SSL objectives (see TaskModel)
                loss = loss + model.aux_loss
                running_aux.append(model.aux_loss.item())
                ep_aux.append(running_aux[-1])
                for k, v in model.aux_stats.items():
                    running_stats.setdefault(k, []).append(v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            sched.step()
            step += 1
            done_batches += 1
            if step % cfg.eval_every == 0 or step == cfg.max_steps:
                dev = evaluate(model, dev_loader, device, class_names, loss_fn, cfg.max_eval_batches)
                improved = dev["score"] > best
                if improved:
                    best, bad_evals = dev["score"], 0
                    torch.save({"trainable": trainable_state(model), "step": step, "dev_macro_f1": best,
                                **run_info}, run_dir / "best.pt")
                else:
                    bad_evals += 1
                row = {"step": step, "epoch": epoch, "train_loss": float(np.mean(running)),
                       "lr": sched.get_last_lr()[0], "dev_loss": dev["loss"],
                       **({"dev_per": dev["per"]} if "per" in dev else
                          {"dev_acc": dev["accuracy"], "dev_macro_f1": dev["macro_f1"]}),
                       "best": best, "sec": round(time.time() - t0, 1)}
                if running_aux:
                    row["train_aux_loss"] = float(np.mean(running_aux))
                    row.update({k: round(float(np.mean(v)), 4) for k, v in running_stats.items()})
                if device.startswith("cuda"):
                    row["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(row, flush=True)
                running, running_aux, running_stats = [], [], {}
            if step >= cfg.max_steps or bad_evals >= cfg.patience:
                break

        # Epoch summary. The extra dev pass runs on a forked RNG so that it leaves the training
        # stream (DataLoader seeds, dropout, augmentation) exactly as it would be without it.
        if done_batches:
            with torch.random.fork_rng(devices=[]):
                dev = evaluate(model, dev_loader, device, class_names, loss_fn, cfg.max_eval_batches, geometry=True)
            lora = list(lora_effective_ranks(model).values())
            row = {"epoch": epoch, "step": step, "complete": done_batches == epoch_batches, "batches": done_batches,
                   "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0, 1),
                   "train_loss": float(np.mean(ep_loss)), "dev_loss": dev["loss"],
                   **{f"dev_{k}": v for k, v in dev.items() if k.startswith("erank")}}
            if ep_pred:
                train = report(np.concatenate(ep_pred), np.concatenate(ep_target), class_names)
                row.update(train_acc=train["accuracy"], train_macro_f1=train["macro_f1"],
                           train_erank=ep_pooled.effective_rank(), dev_acc=dev["accuracy"], dev_macro_f1=dev["macro_f1"])
            else:
                row["dev_per"] = dev["per"]
            if ep_aux:
                row["train_aux_loss"] = float(np.mean(ep_aux))
            if lora:
                row.update(lora_erank_mean=float(np.mean(lora)), lora_erank_min=min(lora), lora_erank_max=max(lora))
            epoch_log.write(json.dumps(row) + "\n")
            epoch_log.flush()
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            if EPOCH_CKPTS:
                torch.save({"trainable": trainable_state(model), "epoch": epoch, "step": step,
                            "dev_macro_f1": dev["score"], **run_info}, run_dir / "epochs" / f"epoch_{epoch:03d}.pt")
            if (RESUME_EVERY and done_batches == epoch_batches and step < cfg.max_steps and bad_evals < cfg.patience
                    and time.time() - saved_at >= RESUME_EVERY):
                save_resume()
                saved_at = time.time()
        epoch += 1

    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    model.load_state_dict(ckpt["trainable"], strict=False)
    results = {"best_step": ckpt["step"], "dev_macro_f1": ckpt["dev_macro_f1"]}
    for name, loader in test_loaders.items():
        results[name] = evaluate(model, loader, device, class_names, loss_fn, cfg.max_eval_batches)
        r = results[name]
        print(f"{name}: " + (f"PER {r['per']:.4f}" if "per" in r else f"acc {r['accuracy']:.4f}  macro-F1 {r['macro_f1']:.4f}"),
              flush=True)
    (run_dir / "results.json").write_text(json.dumps(results, indent=1))
    if segments:  # a resumed run: which machine trained which epochs
        (run_dir / "resumed.json").write_text(json.dumps(
            {"segments": segments + [{**me, "from_epoch": start[0], "from_step": start[1], "to_epoch": epoch, "to_step": step}]},
            indent=1))
    for _, pt, js in rs.states(run_dir):  # finished: its resume states are of no more use
        js.unlink(missing_ok=True)
        pt.unlink(missing_ok=True)
    return results
