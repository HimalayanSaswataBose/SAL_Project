"""Does the attribution of a phone sit on the frequency bands that define it, and does that change with LoRA rank?

Works on the saved output of analysis/ctc_attribution.py (per item: each map's frequency profile inside the phone
+-2 frames, `<map>_bands`, and the segment's mean normalised log-mel, `seg_spectrum`). Only models with a
spectrogram input (the Conformers, MelHuBERT, TERA-20ms, ViT-20ms); HuBERT reads the waveform.

Two measures, both against the acoustics of the 1,558 sampled segments themselves:

- Phone identification from the map's frequency profile. Each phone's "defining spectrum" is the mean log-mel of
  its segments minus the mean over all segments (leaving the item out). Subtract the model's mean profile from the
  item's profile (what the map does for every phone), correlate the rest with each phone's defining spectrum and
  ask whether the item's own phone ranks first. Chance is 1 / (number of phones). Reference lines: the
  segment's own spectrum (the acoustic ceiling of this nearest-centroid test) and |input| (what grad x input
  would show with a flat gradient: the input's imprint).
- Band enrichment per phone group, where acoustic phonetics says the cue is (frication of /s z/ at 4-8 kHz, of
  /sh zh ch jh/ at 2-4 kHz, the nasal murmur below 500 Hz, the high F2 of front vowels at 1.5-3 kHz, the low
  F1/F2 of back vowels at 250-1,200 Hz): the group's share of the map in that band over the share for all phones.

    python -m analysis.ctc_frequency OUT [--md FILE] [--figures DIR] [--boot 1000]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENCS = {"d1024_L4": "Conformer, log-mel", "d1024_L4_patch": "Conformer, patch", "hubert_base_mel": "MelHuBERT",
        "tera_large_s2": "TERA-20ms", "vit_base_s2": "ViT-20ms"}
MODES = ["head", "lora_r8", "lora_r16", "lora_r32", "lora_r64", "lora_r128", "lora_r256", "full"]
MAPS = {"cam": "Grad-CAM", "hires": "HiResCAM", "layercam": "LayerCAM", "gxi": "grad x input", "ig": "IG"}
GROUPS = [("/s z/", {"S", "Z"}, (4000, 8001), "frication"),
          ("/sh zh ch jh/", {"SH", "ZH", "CH", "JH"}, (2000, 4000), "frication"),
          ("nasals", {"M", "N", "NG"}, (0, 500), "murmur"),
          ("front vowels", {"IY", "IH", "EY", "EH", "AE"}, (1500, 3000), "high F2"),
          ("back vowels", {"UW", "UH", "OW", "AO", "AA"}, (250, 1200), "low F1/F2")]
MIN_ITEMS = 5
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]                      # one per architecture
RANK_COLORS = {"head": "#86b6ef", "lora_r8": "#5598e7", "lora_r64": "#256abf", "lora_r256": "#104281",
               "full": "#0b0b0b"}                                                       # light -> dark with capacity


def mel_centres_hz(n=80, low=20.0, high=8000.0):
    """Centre frequencies of the Kaldi mel bins (as analysis/attribution.py; kept here so no torch is needed)."""
    mel = lambda f: 1127.0 * math.log(1 + f / 700.0)
    lo, hi = mel(low), mel(high)
    d = (hi - lo) / (n + 1)
    return np.array([700.0 * (math.exp((lo + (b + 1) * d) / 1127.0) - 1) for b in range(n)])


def mode_label(m):
    return {"head": "head only", "full": "full rank"}.get(m, m.replace("lora_r", "LoRA r"))


def rowcorr(a, b):
    """Pearson correlation of each row of a (N, F) with each row of b (K, F) -> (N, K)."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return a @ b.T


def identification(profile, idx, y_all, spec_all, phones):
    """Per item (global indices idx): rank of its own phone among `phones` by the correlation of (profile - mean
    profile) with each phone's defining spectrum, computed from all sampled segments and leaving the item out; also
    that correlation and its excess over the other phones'."""
    mu = spec_all.mean(0)
    n = np.array([(y_all == q).sum() for q in phones])
    tot = np.stack([spec_all[y_all == q].sum(0) for q in phones])
    D = tot / n[:, None] - mu
    p = profile - profile.mean(0)
    C = rowcorr(p, D)
    col = {q: i for i, q in enumerate(phones)}
    own = np.array([col[v] for v in y_all[idx]])
    loo = (tot[own] - spec_all[idx]) / (n[own] - 1)[:, None] - mu
    unit = lambda a: (a - a.mean(1, keepdims=True)) / np.maximum(
        np.linalg.norm(a - a.mean(1, keepdims=True), axis=1, keepdims=True), 1e-12)
    c_own = (unit(p) * unit(loo)).sum(1)
    C[np.arange(len(idx)), own] = c_own
    rank = (C > c_own[:, None]).sum(1)
    other = (C.sum(1) - c_own) / (len(phones) - 1)
    return rank, c_own, c_own - other


def boot_ci(x, n_boot, rng):
    if n_boot <= 0 or len(x) == 0:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    m = x[idx].mean(1)
    return tuple(float(v) for v in np.percentile(m, [2.5, 97.5]))


def load(out):
    """{(enc, mode): npz} for the spectrogram-input models."""
    runs = {}
    for enc in ENCS:
        for mode in MODES:
            f = sorted((Path(out) / enc).glob(f"{mode}_s*.npz"))
            if f:
                runs[(enc, mode)] = (f[0], np.load(f[0]))
    return runs


def pooled(a, pool):
    """Sum an (N, 80) profile into 80 / pool frequency blocks (pool=1: unchanged)."""
    return a if pool == 1 else a.reshape(len(a), -1, pool).sum(2)


def paired(ra, rb, key, n_boot, rng):
    """Mean of rb - ra over the items both cover, with a paired bootstrap interval."""
    common = sorted(set(ra["items"]) & set(rb["items"]))
    ia = {k: i for i, k in enumerate(ra["items"])}
    ib = {k: i for i, k in enumerate(rb["items"])}
    d = np.array([rb[f"{key}_items"][ib[k]] - ra[f"{key}_items"][ia[k]] for k in common])
    lo, hi = boot_ci(d, n_boot, rng)
    return (float(d.mean()), lo, hi, len(common))


def analyse(runs, classes, n_boot=1000, seed=0, pool=1):
    """pool > 1 sums the 80 mel bins into blocks of `pool` for every map and for the spectra, so that maps of
    different frequency resolution (19 CAM rows for the log-mel Conformer, 9 for patch, 7 for ViT-20ms; 80 for
    grad x input and IG) are compared at the same resolution."""
    rng = np.random.default_rng(seed)
    hz = mel_centres_hz()
    any_z = next(iter(runs.values()))[1]
    spec_full = any_z["seg_spectrum"].astype(np.float64)
    spec_all = pooled(spec_full, pool) / pool
    y_all = any_z["items"][:, 4].astype(int)
    counts = np.bincount(y_all, minlength=len(classes))
    phones = [q for q in range(len(classes)) if counts[q] >= MIN_ITEMS]
    keep = np.isin(y_all, phones)
    rows = []

    def summarise(enc, mode, m, prof80, sel):
        idx = np.flatnonzero(sel)
        prof = pooled(prof80, pool)
        rank, c_own, excess = identification(prof, idx, y_all, spec_all, phones)
        top1 = (rank == 0).astype(float)
        r = {"encoder": enc, "mode": mode, "map": m, "pool": pool, "n": int(len(idx)), "top1": float(top1.mean()),
             "top1_ci": boot_ci(top1, n_boot, rng), "top5": float((rank < 5).mean()), "r_own": float(c_own.mean()),
             "r_own_ci": boot_ci(c_own, n_boot, rng), "excess": float(excess.mean()),
             "items": idx.tolist(), "top1_items": top1.tolist(), "r_items": c_own.tolist()}
        y = y_all[idx]
        for name, members, (lo, hi), _ in GROUPS:
            band = (hz >= lo) & (hz < hi)
            g = np.array([classes[v] in members for v in y])
            if g.sum() >= MIN_ITEMS:
                r[f"enrich::{name}"] = float(prof80[g][:, band].sum(1).mean() / prof80[:, band].sum(1).mean())
        return r

    # references: the segment's own spectrum (acoustic ceiling), |input| (flat-gradient imprint)
    absx = np.abs(spec_full)
    absx /= absx.sum(1, keepdims=True)
    rows.append(summarise("-", "-", "spectrum", spec_full[keep], keep))
    rows.append(summarise("-", "-", "|input|", absx[keep], keep))
    for (enc, mode), (_, z) in runs.items():
        for m in MAPS:
            b = z[f"{m}_bands"].astype(np.float64)
            sel = keep & ~np.isnan(b[:, 0]) & (np.nan_to_num(b).sum(1) > 0)
            if sel.sum() < 100:
                continue
            rows.append(summarise(enc, mode, m, b[sel] / b[sel].sum(1, keepdims=True), sel))
    get = lambda e, mo, m: next((r for r in rows if (r["encoder"], r["mode"], r["map"]) == (e, mo, m)), None)
    for enc in ENCS:
        for m in MAPS:
            # across capacity, within an architecture (paired on items)
            for a, b_ in (("head", "full"), ("lora_r8", "lora_r256"), ("head", "lora_r8"), ("lora_r256", "full")):
                ra, rb = get(enc, a, m), get(enc, b_, m)
                if ra and rb:
                    for key in ("top1", "r"):
                        rb.setdefault("vs", {})[f"{key}:{a}"] = paired(ra, rb, key, n_boot, rng)
            # across architectures, at the same capacity: this model minus the log-mel Conformer
            if enc != "d1024_L4":
                for mo in MODES:
                    ra, rb = get("d1024_L4", mo, m), get(enc, mo, m)
                    if ra and rb:
                        rb.setdefault("vs", {})["top1:conformer"] = paired(ra, rb, "top1", n_boot, rng)
    return rows, phones, hz


def reference_enrichment(spec, y, classes, hz):
    """Acoustic check of the bands: the group's mean normalised log-mel in its band minus the all-phone mean there
    (in standard units of the input: > 0 means the group has more energy there than phones on average)."""
    out = {}
    for name, members, (lo, hi), _ in GROUPS:
        band = (hz >= lo) & (hz < hi)
        g = np.array([classes[v] in members for v in y])
        out[name] = float(spec[g][:, band].mean() - spec[:, band].mean())
    return out


def tables(rows, phones, classes, hz, spec, y):
    get = lambda e, mo, m: next((r for r in rows if (r["encoder"], r["mode"], r["map"]) == (e, mo, m)), None)
    ref_s, ref_x = get("-", "-", "spectrum"), get("-", "-", "|input|")
    chance = 1 / len(phones)
    md = ["## Do the gradients sit on the frequency bands that define the phone?", "",
          f"{len(phones)} phones with at least {MIN_ITEMS} of the 1,558 sampled segments. Single seed (seed 0; ViT-20ms "
          "LoRA r8-r64 seed 1); the intervals are 95% bootstrap intervals over items, so they cover the choice of "
          "segments, not training noise.", "",
          "### Phone identification from the map's frequency profile", "",
          "Share of segments whose own phone ranks first when the map's frequency profile inside the phone (+-2 "
          "frames, minus the model's average profile) is correlated with every phone's defining spectrum (its mean "
          "log-mel minus the all-phone mean, leaving the item out). "
          f"Chance {chance:.3f}. The segment's own spectrum scores {ref_s['top1']:.3f} (the ceiling of this test); "
          f"|input|, what grad x input would show if the gradient were flat, scores {ref_x['top1']:.3f}. "
          "r: the mean correlation with the own phone's defining spectrum (spectrum: "
          f"{ref_s['r_own']:.2f}, |input|: {ref_x['r_own']:.2f}).", ""]
    for m, name in MAPS.items():
        encs = [e for e in ENCS if any(get(e, mo, m) for mo in MODES)]
        if not encs:
            continue
        md += [f"**{name}**" + (" (390 segments: 10 per phone)" if m == "ig" else ""), "",
               "| model | " + " | ".join(mode_label(mo) for mo in MODES) + " | full - head (95% CI) |",
               "|---|" + "---|" * (len(MODES) + 1)]
        for e in encs:
            cells = []
            for mo in MODES:
                r = get(e, mo, m)
                cells.append("-" if r is None else f"{r['top1']:.2f} (r {r['r_own']:.2f})")
            rf = get(e, "full", m)
            d = rf.get("vs", {}).get("top1:head") if rf else None
            dtxt = "-" if d is None else f"{d[0]:+.2f} ({d[1]:+.2f}, {d[2]:+.2f})"
            md.append(f"| {ENCS[e]} | " + " | ".join(cells) + f" | {dtxt} |")
        md.append("")
    md += ["### Band enrichment per phone group", "",
           "The group's share of the map in the band where its cue lies, over the share all phones give that band "
           "(1 = no preference; > 1 = the map moves to the cue for this group). Spectrum row: how much more energy "
           "(normalised log-mel units) the group has in that band than phones on average, to confirm the band is "
           "the group's own.", ""]
    ref = reference_enrichment(spec, y, classes, hz)
    head = "| model | map | mode | " + " | ".join(f"{g} {lo/1000:g}-{hi/1000:g} kHz" for g, _, (lo, hi), _ in GROUPS) + " |"
    md += [head, "|---|---|---|" + "---|" * len(GROUPS),
           "| segment spectrum | - | - | " + " | ".join(f"{ref[g]:+.2f}" for g, *_ in GROUPS) + " |",
           "| abs(input) | - | - | " + " | ".join(f"{ref_x.get(f'enrich::{g}', np.nan):.2f}" for g, *_ in GROUPS) + " |"]
    for m in ("cam", "hires", "gxi", "ig"):
        for e in ENCS:
            for mo in ("head", "lora_r8", "lora_r64", "lora_r256", "full"):
                r = get(e, mo, m)
                if r is None:
                    continue
                md.append(f"| {ENCS[e]} | {MAPS[m]} | {mode_label(mo)} | "
                          + " | ".join(f"{r.get(f'enrich::{g}', np.nan):.2f}" for g, *_ in GROUPS) + " |")
    return md


def comparison(rows, coarse, phones):
    """Architectures against the log-mel Conformer at equal capacity, at full and at matched frequency resolution."""
    md = ["", "### Architectures compared at the same capacity", "",
          "Identification (as above) minus the log-mel Conformer's, on the same segments, with a 95% paired bootstrap "
          "interval. Left of the bar: at each map's own resolution. Right: all maps and spectra summed into 8 blocks "
          "of 10 mel bins first, so that the 19 CAM rows of the log-mel Conformer, the 9 of patch and the 7 of "
          "ViT-20ms are compared at one resolution (at 8 blocks the segment's own spectrum scores "
          f"{next(r for r in coarse if r['map'] == 'spectrum')['top1']:.2f} and chance is {1 / len(phones):.3f}).", ""]
    for m in ("cam", "hires", "layercam", "gxi", "ig"):
        for tab_rows, tag in ((rows, "own resolution"), (coarse, "8 blocks")):
            get = lambda e, mo: next((r for r in tab_rows if (r["encoder"], r["mode"], r["map"]) == (e, mo, m)), None)
            encs = [e for e in ENCS if any(get(e, mo) for mo in MODES)]
            if len(encs) < 2:
                continue
            md += [f"**{MAPS[m]}, {tag}**", "", "| model | " + " | ".join(mode_label(mo) for mo in MODES) + " |",
                   "|---|" + "---|" * len(MODES)]
            base = [get("d1024_L4", mo) for mo in MODES]
            md.append("| Conformer, log-mel (identification) | "
                      + " | ".join("-" if r is None else f"{r['top1']:.2f}" for r in base) + " |")
            for e in encs:
                if e == "d1024_L4":
                    continue
                cells = []
                for mo in MODES:
                    r = get(e, mo)
                    d = r.get("vs", {}).get("top1:conformer") if r else None
                    cells.append("-" if d is None else f"{d[0]:+.2f} ({d[1]:+.2f}, {d[2]:+.2f})")
                md.append(f"| {ENCS[e]} minus it | " + " | ".join(cells) + " |")
            md.append("")
    return md


def figure_identification(rows, phones, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    get = lambda e, mo, m: next((r for r in rows if (r["encoder"], r["mode"], r["map"]) == (e, mo, m)), None)
    ref_s, ref_x = get("-", "-", "spectrum"), get("-", "-", "|input|")
    maps = [m for m in MAPS if any(get(e, mo, m) for e in ENCS for mo in MODES)]
    fig, axes = plt.subplots(1, len(maps), figsize=(3.1 * len(maps), 3.2), sharey=True, squeeze=False)
    x = np.arange(len(MODES))
    for ax, m in zip(axes[0], maps):
        for c, e in zip(COLORS, ENCS):
            pts = [(i, get(e, mo, m)) for i, mo in enumerate(MODES)]
            pts = [(i, r) for i, r in pts if r is not None]
            if not pts:
                continue
            xs = [i for i, _ in pts]
            ys = [r["top1"] for _, r in pts]
            lo = [r["top1"] - r["top1_ci"][0] for _, r in pts]
            hi = [r["top1_ci"][1] - r["top1"] for _, r in pts]
            ax.errorbar(xs, ys, yerr=[lo, hi], color=c, lw=2, marker="o", ms=4, capsize=0, elinewidth=1, label=ENCS[e])
        ax.axhline(ref_s["top1"], color="#52514e", ls="--", lw=1)
        ax.axhline(ref_x["top1"], color="#52514e", ls=":", lw=1)
        ax.axhline(1 / len(phones), color="#a3a29c", ls="-", lw=0.8)
        ax.set_title(MAPS[m], fontsize=9)
        ax.set_xticks(x, ["head", "r8", "r16", "r32", "r64", "r128", "r256", "full"], fontsize=7, rotation=45)
        ax.tick_params(axis="y", labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e5e4e0", lw=0.6)
    axes[0][0].set_ylabel("own phone ranked first", fontsize=8)
    ax = axes[0][-1]
    ax.text(len(MODES) - 0.6, ref_s["top1"], "segment's spectrum", fontsize=6, color="#52514e", va="bottom", ha="right")
    ax.text(len(MODES) - 0.6, ref_x["top1"], "|input|", fontsize=6, color="#52514e", va="bottom", ha="right")
    ax.text(len(MODES) - 0.6, 1 / len(phones), "chance", fontsize=6, color="#a3a29c", va="bottom", ha="right")
    h, l = axes[0][0].get_legend_handles_labels()
    for a in axes[0]:
        hh, ll = a.get_legend_handles_labels()
        if len(ll) > len(l):
            h, l = hh, ll
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=7, frameon=False)
    fig.suptitle("Phone identity from the frequency profile of the attribution inside the phone", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def figure_profiles(runs, classes, hz, m, path):
    """Rows: phone groups; columns: architectures. Lines: the group's frequency profile divided by the model's
    profile over all phones (1 = no preference), light -> dark with capacity; dashed grey: the group's defining
    spectrum (normalised log-mel minus the all-phone mean, right-hand scale replaced by a shared rescaling to the
    same panel)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    encs = [e for e in ENCS if any((e, mo) in runs and not np.isnan(runs[(e, mo)][1][f"{m}_bands"][:, 0]).all()
                                   for mo in MODES)]
    if not encs:
        return False
    fig, axes = plt.subplots(len(GROUPS), len(encs), figsize=(2.6 * len(encs), 1.7 * len(GROUPS)), sharex=True,
                             squeeze=False)
    any_z = next(iter(runs.values()))[1]
    spec, y = any_z["seg_spectrum"].astype(np.float64), any_z["items"][:, 4].astype(int)
    for c, e in enumerate(encs):
        for r, (name, members, (lo, hi), cue) in enumerate(GROUPS):
            ax = axes[r][c]
            g = np.array([classes[v] in members for v in y])
            ax.axvspan(lo, min(hi, 8000), color="#f0efec", lw=0)
            ax.axhline(1, color="#a3a29c", lw=0.6)
            for mo, col in RANK_COLORS.items():
                if (e, mo) not in runs:
                    continue
                b = runs[(e, mo)][1][f"{m}_bands"].astype(np.float64)
                ok = ~np.isnan(b[:, 0]) & (np.nan_to_num(b).sum(1) > 0)
                if ok.sum() < 100 or (ok & g).sum() < MIN_ITEMS:
                    continue
                p = b / np.maximum(b.sum(1, keepdims=True), 1e-12)
                ratio = p[ok & g].mean(0) / np.maximum(p[ok].mean(0), 1e-12)
                ax.plot(hz, ratio, color=col, lw=1.4 if mo in ("head", "full") else 1.0, label=mode_label(mo))
            d = spec[g].mean(0) - spec.mean(0)
            ax.plot(hz, 1 + 0.25 * d, color="#52514e", ls="--", lw=0.9, label="defining spectrum (scaled)")
            ax.set_xscale("symlog", linthresh=500)
            ax.set_xlim(20, 8000)
            ax.set_xticks([250, 500, 1000, 2000, 4000, 8000], ["0.25", "0.5", "1", "2", "4", "8"], fontsize=6)
            ax.tick_params(axis="y", labelsize=6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if r == 0:
                ax.set_title(ENCS[e], fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{name}\n({cue})", fontsize=7)
            if r == len(GROUPS) - 1:
                ax.set_xlabel("kHz", fontsize=7)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=7, frameon=False)
    fig.suptitle(f"{MAPS[m]}: frequency profile inside the phone, per group, relative to all phones "
                 "(shaded: where the cue lies)", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--md", default=None)
    p.add_argument("--figures", default=None)
    p.add_argument("--json", default=None)
    p.add_argument("--boot", type=int, default=1000)
    a = p.parse_args()
    classes = json.loads((ROOT / "data" / "tasks" / "phoneme_ctc" / "meta.json").read_text())["classes"]
    runs = load(a.out)
    rows, phones, hz = analyse(runs, classes, a.boot)
    coarse, _, _ = analyse(runs, classes, a.boot, pool=10)
    any_z = next(iter(runs.values()))[1]
    md = tables(rows, phones, classes, hz, any_z["seg_spectrum"].astype(np.float64), any_z["items"][:, 4].astype(int))
    md += comparison(rows, coarse, phones)
    if a.figures:
        fig_dir = Path(a.figures)
        fig_dir.mkdir(parents=True, exist_ok=True)
        figure_identification(rows, phones, fig_dir / "freq_identification.png")
        md += ["", f"![identification]({fig_dir / 'freq_identification.png'})"]
        for m in ("cam", "hires", "gxi"):
            if figure_profiles(runs, classes, hz, m, fig_dir / f"freq_profiles_{m}.png"):
                md += ["", f"![{m}]({fig_dir / f'freq_profiles_{m}.png'})"]
    text = "\n".join(md) + "\n"
    if a.md:
        Path(a.md).write_text(text)
    if a.json:
        slim = [{k: v for k, v in r.items() if not k.endswith("_items") and k != "items"} for r in rows + coarse]
        Path(a.json).write_text(json.dumps(slim, indent=1))
    print(text)


if __name__ == "__main__":
    main()
