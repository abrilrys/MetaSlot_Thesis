"""
Training and validation curves from logs

Usage
    python plot_logs.py 
        "save/dinosaur_rvoc_short/*.txt:baseline" 
        "save_ste_only/dinosaur_rvoc_short/*.txt:ste" 
        "save_ste_ema005/dinosaur_rvoc_short/*.txt:ste+ema" 
        --out curvas.png --table resumen_ablaciones.csv
"""
import csv
import glob
import json
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TRAIN_KEYS = ["recon", "mbo", "commit", "cb_used", "slots_kept", "p_hard"]
VAL_KEYS = ["recon", "ari", "ari_fg", "mbo", "miou", "cb_used", "slots_kept"]
TABLE_KEYS = ["mbo", "miou", "ari", "ari_fg", "recon", "slots_kept", "cb_used"]
# lower is better
LOWER_BETTER = {"recon", "commit"}


# loading
def read_log(path, run="last"):
    """return train and val metrics"""
    runs, cur = [], []
    last_ep = -1
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue  # half written line
        key, vals = next(iter(d.items()))
        is_val = key.endswith("/val")
        ep = int(key.split("/")[0])
        if not is_val and ep < last_ep:  # another run starts
            runs.append(cur)
            cur = []
        if not is_val:
            last_ep = ep
        cur.append((ep, is_val, vals))
    runs.append(cur)
    runs = [r for r in runs if r]
    if not runs:
        raise SystemExit(f"{path}: log vacio")
    if len(runs) > 1:
        print(f"[plot_logs] {path}: {len(runs)} corridas pegadas, uso la {run}")
    rows = runs[-1] if run == "last" else runs[0]

    train, val = {}, {}
    for ep, is_val, vals in rows:
        dst = val if is_val else train
        for k, v in vals.items():
            dst.setdefault(k, ([], []))
            dst[k][0].append(ep)
            dst[k][1].append(float(v))
    to_np = lambda d: {k: (np.array(e), np.array(v)) for k, (e, v) in d.items()}
    return to_np(train), to_np(val)


def load_groups(specs, run_mode):
    """group runs by label"""
    groups = {}
    for spec in specs:
        path, sep, label = spec.rpartition(":")
        if not sep or "/" in label:  # no label
            path, label = spec, None
        paths = sorted(glob.glob(path)) or [path]
        for p in paths:
            if not Path(p).is_file():
                raise SystemExit(f"no existe {p}")
            lab = label or Path(p).parent.parent.name or Path(p).stem
            train, val = read_log(p, run_mode)
            groups.setdefault(lab, []).append(
                dict(path=p, seed=Path(p).stem, train=train, val=val)
            )
    return groups


# aggregation
def aggregate(runs, part, key):
    """mean and std over shared epochs"""
    curves = [r[part][key] for r in runs if key in r[part]]
    if not curves:
        return None
    common = set(curves[0][0].tolist())
    for e, _ in curves[1:]:
        common &= set(e.tolist())
    common = np.array(sorted(common))
    if len(common) == 0:
        return None
    vals = np.stack([v[np.searchsorted(e, common)] for e, v in curves])
    return common, vals.mean(0), vals.std(0), len(curves)


def final_value(run, key, last_k):
    """mean of last validations"""
    if key not in run["val"]:
        return np.nan
    v = run["val"][key][1]
    return float(v[-last_k:].mean())


# plots
def smooth(y, w):
    """centered moving average"""
    if w <= 1 or len(y) < w:
        return y
    pad = w // 2
    yp = np.pad(y, pad, mode="edge")
    return np.convolve(yp, np.ones(w) / w, mode="valid")


def plot(groups, colors, args):
    allruns = [r for rs in groups.values() for r in rs]
    tkeys = [k for k in TRAIN_KEYS if any(k in r["train"] for r in allruns)]
    vkeys = [k for k in VAL_KEYS if any(k in r["val"] for r in allruns)]
    ncol = max(len(tkeys), len(vkeys))
    fig, axes = plt.subplots(2, ncol, figsize=(3.6 * ncol, 6.6), squeeze=False)
    xlab = "paso" if args.steps_per_epoch else "epoca"
    sx = args.steps_per_epoch or 1

    for row, (keys, part) in enumerate([(tkeys, "train"), (vkeys, "val")]):
        for c in range(ncol):
            ax = axes[row, c]
            if c >= len(keys):
                ax.axis("off")
                continue
            k = keys[c]
            for label, runs in groups.items():
                agg = aggregate(runs, part, k)
                if agg is None:
                    continue
                e, mu, sd, n = agg
                if part == "train":
                    mu, sd = smooth(mu, args.smooth), smooth(sd, args.smooth)
                name = f"{label} (n={n})"
                style = "-" if part == "train" else "o-"
                ax.plot(e * sx, mu, style, color=colors[label], ms=2.5, lw=1.3,
                        label=name)
                if n > 1:
                    ax.fill_between(e * sx, mu - sd, mu + sd, color=colors[label],
                                    alpha=0.18, lw=0)
                if args.show_seeds and n > 1:
                    for r in runs:
                        if k in r[part]:
                            ee, vv = r[part][k]
                            ax.plot(ee * sx, vv, color=colors[label], lw=0.5,
                                    alpha=0.35)
            if args.cut:
                ax.axvline(args.cut * sx, color="gray", ls="--", lw=0.8)
            ax.set_title(f"{part} / {k}", fontsize=10)
            ax.set_xlabel(xlab, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("media +- desviacion estandar entre semillas", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out, dpi=150)
    print(f"[plot_logs] guardado {args.out}")


def plot_final(groups, colors, args, path):
    """final metric bars per group"""
    keys = [k for k in TABLE_KEYS
            if any(k in r["val"] for rs in groups.values() for r in rs)]
    fig, axes = plt.subplots(1, len(keys), figsize=(2.6 * len(keys), 3.4),
                             squeeze=False)
    labels = list(groups)
    for c, k in enumerate(keys):
        ax = axes[0, c]
        for i, lab in enumerate(labels):
            vals = np.array([final_value(r, k, args.last_k) for r in groups[lab]])
            vals = vals[~np.isnan(vals)]
            if len(vals) == 0:
                continue
            ax.bar(i, vals.mean(), yerr=vals.std() if len(vals) > 1 else None,
                   color=colors[lab], alpha=0.7, capsize=3)
            ax.scatter(np.full(len(vals), i) + np.linspace(-0.15, 0.15, len(vals)),
                       vals, color="black", s=10, zorder=3)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        lo = min((final_value(r, k, args.last_k) for rs in groups.values()
                  for r in rs if k in r["val"]), default=0)
        hi = max((final_value(r, k, args.last_k) for rs in groups.values()
                  for r in rs if k in r["val"]), default=1)
        pad = 0.15 * (hi - lo + 1e-9)
        ax.set_ylim(lo - 3 * pad, hi + 2 * pad)
        ax.set_title(f"val / {k}", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle(f"valor final (media de las ultimas {args.last_k} validaciones); "
                 "barra = media, error = desviacion, puntos = semillas", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    print(f"[plot_logs] guardado {path}")


# printed analysis
def table(groups, args):
    labels = list(groups)
    ref = labels[0]
    print(f"\n== valor final por grupo (media de las ultimas {args.last_k} "
          f"validaciones de cada corrida; media +- desv. entre semillas) ==")
    print(f"   referencia para las diferencias: {ref}")
    rows = []
    header = f"  {'grupo':18s} {'n':>2s} " + " ".join(f"{k:>16s}" for k in TABLE_KEYS)
    print(header)
    stats = {}
    for lab in labels:
        cells = []
        row = dict(grupo=lab, n=len(groups[lab]),
                   semillas=" ".join(r["seed"] for r in groups[lab]))
        for k in TABLE_KEYS:
            vals = np.array([final_value(r, k, args.last_k) for r in groups[lab]])
            vals = vals[~np.isnan(vals)]
            if len(vals) == 0:
                cells.append(f"{'-':>16s}")
                continue
            mu, sd = vals.mean(), (vals.std(ddof=1) if len(vals) > 1 else 0.0)
            stats[(lab, k)] = (mu, sd, len(vals))
            cells.append(f"{mu:8.4f}+-{sd:6.4f}")
            row[f"{k}_media"] = round(mu, 5)
            row[f"{k}_desv"] = round(sd, 5)
        print(f"  {lab:18s} {len(groups[lab]):2d} " + " ".join(cells))
        rows.append(row)

    if len(labels) > 1:
        print(f"\n== diferencia contra {ref} (delta +- error estandar; "
              "'*' si |delta| > 2 errores estandar) ==")
        print(f"  {'grupo':18s}    " + " ".join(f"{k:>16s}" for k in TABLE_KEYS))
        for lab in labels[1:]:
            cells = []
            for k in TABLE_KEYS:
                if (lab, k) not in stats or (ref, k) not in stats:
                    cells.append(f"{'-':>16s}")
                    continue
                m1, s1, n1 = stats[(lab, k)]
                m0, s0, n0 = stats[(ref, k)]
                d = m1 - m0
                se = np.sqrt(s1 ** 2 / n1 + s0 ** 2 / n0)
                mark = "*" if se > 0 and abs(d) > 2 * se else " "
                cells.append(f"{d:+8.4f}+-{se:6.4f}{mark}")
            print(f"  {lab:18s}    " + " ".join(cells))
        if min(len(rs) for rs in groups.values()) < 3:
            print("  ojo: con menos de 3 semillas por grupo el error estandar no es fiable")

    print("\n  por semilla:")
    for lab in labels:
        for r in groups[lab]:
            vals = " ".join(f"{k}={final_value(r, k, args.last_k):.4f}"
                            for k in ("mbo", "miou", "ari", "ari_fg", "slots_kept")
                            if k in r["val"])
            print(f"    {lab:18s} semilla {r['seed']:>5s}  {vals}")

    if args.table:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (
            ["grupo", "n", "semillas"].index(k) if k in ("grupo", "n", "semillas")
            else 3 + TABLE_KEYS.index(k.rsplit("_", 1)[0]) * 2 + k.endswith("desv")))
        with open(args.table, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\n[plot_logs] tabla guardada en {args.table}")


def convergence(groups, fracs=(0.9, 0.95, 0.99)):
    """epoch where metric stabilizes"""
    print("\n== convergencia en val (media del grupo): epoca desde la que la metrica")
    print("   queda a menos de 10% / 5% / 1% del rango de su valor final ==")
    for lab, runs in groups.items():
        print(f"\n[{lab}]")
        for k in ("recon", "mbo", "miou", "ari_fg", "ari"):
            agg = aggregate(runs, "val", k)
            if agg is None or len(agg[0]) < 2:
                continue
            e, v, _, _ = agg
            end, span = v[-1], v.max() - v.min()
            cells = []
            for f in fracs:
                if span < 1e-9:
                    cells.append(f"{e[0]:5d}")
                    continue
                ok = np.abs(v - end) <= (1 - f) * span
                tail_ok = np.flip(np.cumprod(np.flip(ok)))
                cells.append(f"{e[int(np.argmax(tail_ok))]:5d}")
            print(f"  {k:7s} final={end:.4f}  " +
                  "  ".join(f"{int(round((1-f)*100))}%:{c}" for f, c in zip(fracs, cells)))


def kendall_tau(a, b):
    n = len(a)
    s = sum(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
            for i, j in combinations(range(n), 2))
    return s / (n * (n - 1) / 2)


def ranking(groups):
    if len(groups) < 2:
        return
    labels = list(groups)
    print("\n== estabilidad del ranking entre grupos (kendall tau vs final, con la media) ==")
    for k in ("mbo", "miou", "ari_fg", "ari", "recon"):
        aggs = [aggregate(groups[l], "val", k) for l in labels]
        if any(a is None for a in aggs):
            continue
        common = set(aggs[0][0].tolist())
        for a in aggs[1:]:
            common &= set(a[0].tolist())
        common = sorted(common)
        if len(common) < 2:
            print(f"\n  {k}: menos de 2 validaciones comunes, se omite")
            continue
        at = lambda a, ep: a[1][np.where(a[0] == ep)[0][0]]
        final = [at(a, common[-1]) for a in aggs]
        sign = -1 if k in LOWER_BETTER else 1
        order = " > ".join(l for _, l in sorted(zip(final, labels), key=lambda t: -sign * t[0]))
        taus = [(ep, kendall_tau([at(a, ep) for a in aggs], final)) for ep in common]
        stable = next((ep for i, (ep, _) in enumerate(taus)
                       if all(t == 1 for _, t in taus[i:])), None)
        print(f"\n  {k} (orden final: {order})")
        print("    " + " ".join(f"{ep}:{t:+.2f}" for ep, t in taus))
        print(f"    ranking estable desde la epoca: {stable}")


def main():
    p = ArgumentParser()
    p.add_argument("logs", nargs="+", help="ruta[:etiqueta]; la ruta acepta comodines")
    p.add_argument("--out", default="curvas.png")
    p.add_argument("--table", default=None, help="guarda la tabla final en csv")
    p.add_argument("--last_k", type=int, default=3,
                   help="validaciones finales que se promedian por corrida")
    p.add_argument("--smooth", type=int, default=9, help="ventana de suavizado train")
    p.add_argument("--run", choices=["last", "first"], default="last",
                   help="si un log trae varias corridas pegadas, cual usar")
    p.add_argument("--steps_per_epoch", type=int, default=0,
                   help="si se da, el eje x es en pasos (voc con bs=32: ~46)")
    p.add_argument("--cut", type=int, default=0,
                   help="dibuja una linea vertical en esta epoca")
    p.add_argument("--show_seeds", action="store_true",
                   help="dibuja tambien cada semilla con linea tenue")
    p.add_argument("--no_analysis", action="store_true",
                   help="solo graficas y tabla, sin convergencia ni ranking")
    args = p.parse_args()

    groups = load_groups(args.logs, args.run)
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {lab: palette[i % len(palette)] for i, lab in enumerate(groups)}
    for lab, runs in groups.items():
        print(f"[plot_logs] {lab}: {len(runs)} corrida(s): "
              + ", ".join(r["path"] for r in runs))

    plot(groups, colors, args)
    out = Path(args.out)
    plot_final(groups, colors, args, out.with_name(out.stem + "_final" + out.suffix))
    table(groups, args)
    if not args.no_analysis:
        convergence(groups)
        ranking(groups)


if __name__ == "__main__":
    main()
