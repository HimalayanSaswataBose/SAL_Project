"""Training loop shared by every task.

Fixed step budget (the same for every rank, so ranks are compared at equal compute),
linear warmup + cosine LR, bf16 autocast on GPU, early stopping on dev macro-F1, and
checkpoints holding only the trainable tensors plus the W0 fingerprint.
"""
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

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


def fit(model, train_loader, dev_loader, test_loaders, loss_fn, class_names, cfg: TrainConfig,
        run_dir, run_info, augment=None):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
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

    log = open(run_dir / "log.jsonl", "a")
    step, epoch, best, bad_evals, t0 = 0, 0, -1.0, 0, time.time()
    running, running_aux, running_stats = [], [], {}
    while step < cfg.max_steps and bad_evals < cfg.patience:
        train_loader.batch_sampler.set_epoch(epoch)
        for batch in train_loader:
            batch = to_device(batch, device)
            if augment is not None:
                batch["feats_clean"] = batch["feats"]  # SSL reconstructs un-augmented frames
                batch["feats"] = augment(batch["feats"], batch["lengths"])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                logp = model(batch)
            loss = loss_fn(logp.float(), batch["labels"])
            running.append(loss.item())
            if model.aux_loss is not None:  # anti-collapse and/or SSL objectives (see TaskModel)
                loss = loss + model.aux_loss
                running_aux.append(model.aux_loss.item())
                for k, v in model.aux_stats.items():
                    running_stats.setdefault(k, []).append(v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            sched.step()
            step += 1
            if step % cfg.eval_every == 0 or step == cfg.max_steps:
                pred, target = predict(model, dev_loader, device, cfg.max_eval_batches)
                dev = report(pred, target, class_names)
                improved = dev["macro_f1"] > best
                if improved:
                    best, bad_evals = dev["macro_f1"], 0
                    torch.save({"trainable": trainable_state(model), "step": step, "dev_macro_f1": best,
                                **run_info}, run_dir / "best.pt")
                else:
                    bad_evals += 1
                row = {"step": step, "epoch": epoch, "train_loss": float(np.mean(running)),
                       "lr": sched.get_last_lr()[0], "dev_acc": dev["accuracy"], "dev_macro_f1": dev["macro_f1"],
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
        epoch += 1

    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    model.load_state_dict(ckpt["trainable"], strict=False)
    results = {"best_step": ckpt["step"], "dev_macro_f1": ckpt["dev_macro_f1"]}
    for name, loader in test_loaders.items():
        pred, target = predict(model, loader, device, cfg.max_eval_batches)
        results[name] = report(pred, target, class_names)
        print(f"{name}: acc {results[name]['accuracy']:.4f}  macro-F1 {results[name]['macro_f1']:.4f}", flush=True)
    (run_dir / "results.json").write_text(json.dumps(results, indent=1))
    return results
