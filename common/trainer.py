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
  epochs/epoch_NNN.pt  trainable tensors after each epoch
  best.pt, results.json, config.json
"""
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from common.geometry import Spectrum, lora_effective_ranks
from common.metrics import report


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
    pooled, blocks = Spectrum(), None
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        batch = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model(batch, layers=geometry)
        labels = batch["labels"]
        loss_sum += loss_fn(out.float(), labels).item() * len(labels)
        n += len(labels)
        preds.append(out.argmax(-1).cpu().numpy())
        targets.append(labels.cpu().numpy())
        if geometry:
            pooled.update(model.pooled)
            layers, lengths = model.layers
            valid = torch.arange(layers[0].shape[1], device=lengths.device)[None, :] < lengths[:, None]
            blocks = blocks or [Spectrum() for _ in layers]
            for spectrum, h in zip(blocks, layers):
                spectrum.update(h[valid])
    model.train()
    if isinstance(loss_fn, torch.nn.Module):
        loss_fn.train()
    r = {**report(np.concatenate(preds), np.concatenate(targets), class_names), "loss": loss_sum / max(1, n)}
    if geometry:
        r["erank"] = pooled.effective_rank()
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
            "encoder_trainable_fraction": n_train_enc / n_enc}
    (run_dir / "config.json").write_text(json.dumps(info, indent=1))
    print(f"trainable: encoder {n_train_enc:,} ({100 * n_train_enc / n_enc:.2f}% of {n_enc:,}), decoder {n_dec:,}"
          + (f", auxiliary heads {n_aux:,}" if n_aux else ""), flush=True)

    log, epoch_log = open(run_dir / "log.jsonl", "a"), open(run_dir / "epochs.jsonl", "a")
    step, epoch, best, bad_evals, t0 = 0, 0, -1.0, 0, time.time()
    running, running_aux, running_stats = [], [], {}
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
            loss = loss_fn(logp.float(), batch["labels"])
            running.append(loss.item())
            ep_loss.append(running[-1])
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
                improved = dev["macro_f1"] > best
                if improved:
                    best, bad_evals = dev["macro_f1"], 0
                    torch.save({"trainable": trainable_state(model), "step": step, "dev_macro_f1": best,
                                **run_info}, run_dir / "best.pt")
                else:
                    bad_evals += 1
                row = {"step": step, "epoch": epoch, "train_loss": float(np.mean(running)),
                       "lr": sched.get_last_lr()[0], "dev_loss": dev["loss"], "dev_acc": dev["accuracy"],
                       "dev_macro_f1": dev["macro_f1"], "best": best, "sec": round(time.time() - t0, 1)}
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
            train = report(np.concatenate(ep_pred), np.concatenate(ep_target), class_names)
            lora = list(lora_effective_ranks(model).values())
            row = {"epoch": epoch, "step": step, "complete": done_batches == epoch_batches, "batches": done_batches,
                   "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0, 1),
                   "train_loss": float(np.mean(ep_loss)), "train_acc": train["accuracy"],
                   "train_macro_f1": train["macro_f1"], "train_erank": ep_pooled.effective_rank(),
                   "dev_loss": dev["loss"], "dev_acc": dev["accuracy"], "dev_macro_f1": dev["macro_f1"],
                   **{f"dev_{k}": v for k, v in dev.items() if k.startswith("erank")}}
            if ep_aux:
                row["train_aux_loss"] = float(np.mean(ep_aux))
            if lora:
                row.update(lora_erank_mean=float(np.mean(lora)), lora_erank_min=min(lora), lora_erank_max=max(lora))
            epoch_log.write(json.dumps(row) + "\n")
            epoch_log.flush()
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            torch.save({"trainable": trainable_state(model), "epoch": epoch, "step": step,
                        "dev_macro_f1": dev["macro_f1"], **run_info}, run_dir / "epochs" / f"epoch_{epoch:03d}.pt")
        epoch += 1

    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    model.load_state_dict(ckpt["trainable"], strict=False)
    results = {"best_step": ckpt["step"], "dev_macro_f1": ckpt["dev_macro_f1"]}
    for name, loader in test_loaders.items():
        results[name] = evaluate(model, loader, device, class_names, loss_fn, cfg.max_eval_batches)
        print(f"{name}: acc {results[name]['accuracy']:.4f}  macro-F1 {results[name]['macro_f1']:.4f}", flush=True)
    (run_dir / "results.json").write_text(json.dumps(results, indent=1))
    return results
