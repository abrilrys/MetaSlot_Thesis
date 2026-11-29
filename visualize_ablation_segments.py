"""
Per object segmentation for each ablation

Usage
    python visualize_ablation_segments.py 
        save/dinosaur_rvoc_short/42:baseline 
        save_ste_only/dinosaur_rvoc_short/42:ste 
        save_ste_ema005/dinosaur_r-voc/42:ste+ema 
        --data_dir ./data --num_images 16
"""
import csv
import colorsys
import re
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch as pt
import torch.nn.functional as ptnf
from scipy.ndimage import distance_transform_edt

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53]).reshape(3, 1, 1)
IMAGENET_STD = np.array([58.395, 57.12, 57.375]).reshape(3, 1, 1)
VOID = 255  # void label in voc


# runs
def resolve_run(spec, fallback_cfg):
    """parse run path and label"""
    # label follows the last separator
    path, label = spec, None
    if ":" in spec:
        head, tail = spec.rsplit(":", 1)
        if "/" not in tail and not tail.endswith(".pth"):
            path, label = head, tail
    path = Path(path)
    if path.is_dir():
        ckpts = sorted(path.glob("*.pth"))
        if not ckpts:
            raise SystemExit(f"no hay checkpoints .pth en {path}")
        ckpt = ckpts[-1]
    else:
        ckpt = path
    if not ckpt.is_file():
        raise SystemExit(f"no existe {ckpt}")

    run_dir = ckpt.parent  # save dir then config then seed
    seed = run_dir.name
    cfg_name = run_dir.parent.name
    save_name = run_dir.parent.parent.name or "save"
    label = label or save_name

    # train copies the config there
    cfg_file = run_dir.parent / f"{cfg_name}.py"
    if not cfg_file.is_file():
        if fallback_cfg is None:
            raise SystemExit(
                f"no encontre {cfg_file}; pasa --cfg_file para esta corrida"
            )
        cfg_file = Path(fallback_cfg)

    grad = (run_dir / "_grad_metaslot.txt").is_file()
    safe = lambda s: re.sub(r"[^A-Za-z0-9+_.-]", "-", str(s))
    run_id = "__".join(
        [safe(label), safe(save_name), safe(cfg_name), f"seed{safe(seed)}",
         f"ckpt{safe(ckpt.stem)}"]
    )
    return dict(label=label, ckpt=ckpt, cfg_file=cfg_file, grad=grad,
                run_id=run_id, seed=seed)


def build_model(run, device):
    from object_centric_bench.model import ModelWrap
    from object_centric_bench.utils import Config, build_from_config

    cfg = Config.fromfile(run["cfg_file"])
    if run["grad"]:
        from train_grad_metaslot import setup_grad_metaslot

        setup_grad_metaslot(cfg, run["ckpt"])
    cfg.model.if_vq = True
    cfg.model.aggregat.if_downstream = True
    cfg.model_omap = list(cfg.model_omap) + ["idx"]

    model = ModelWrap(build_from_config(cfg.model), cfg.model_imap, cfg.model_omap)
    state = pt.load(run["ckpt"], map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    cur = model.state_dict()
    state = {k: v for k, v in state.items() if k in cur and v.shape == cur[k].shape}
    ret = model.load_state_dict(state, strict=False)
    miss = [k for k in ret.missing_keys if cur[k].numel() > 1]
    if miss:
        print(f"[segmentos] aviso {run['label']}: {len(miss)} tensores sin cargar, "
              f"ej. {miss[:3]}")
    return cfg, model.to(device).eval()


# inference
@pt.no_grad()
def predict(model, cfg, dataset, indices, device, batch_size, seed):
    """predicted masks and prototype per slot"""
    res = cfg.resolut0
    out = {}
    for s in range(0, len(indices), batch_size):
        chunk = indices[s : s + batch_size]
        # keep void pixels
        samples = [dataset.__getitem__(i, compact=False) for i in chunk]
        images = pt.stack([x["image"] for x in samples]).to(device)
        # fixed seed per batch
        # keeps ablations comparable
        pt.manual_seed(seed + s)
        with pt.autocast(device.type, enabled=device.type == "cuda"):
            o = model({"image": images})
        att = ptnf.interpolate(o["attent2"].float(), size=list(res), mode="bilinear")
        seg = att.argmax(1).cpu().numpy()
        idx = o["idx"].cpu().numpy()
        for k, i in enumerate(chunk):
            out[i] = dict(
                image=denorm(samples[k]["image"]),
                gt=samples[k]["segment"].numpy(),
                seg=seg[k],
                proto=idx[k],
            )
    return out


def denorm(img):
    x = img.detach().float().cpu().numpy() * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(x / 255.0, 0, 1).transpose(1, 2, 0)


# drawing
def proto_color(pid):
    """fixed color per prototype"""
    if pid < 0:
        return np.array([0.55, 0.55, 0.55])
    h = (pid * 0.6180339887) % 1.0
    s = 0.55 + 0.35 * ((pid * 7) % 3) / 2
    v = 0.95 - 0.2 * ((pid * 5) % 2)
    return np.array(colorsys.hsv_to_rgb(h, s, v))


def boundaries(lab):
    b = np.zeros(lab.shape, dtype=bool)
    b[:-1, :] |= lab[:-1, :] != lab[1:, :]
    b[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    return b


def color_pred(seg, proto):
    rgb = np.zeros(seg.shape + (3,))
    for j in np.unique(seg):
        rgb[seg == j] = proto_color(int(proto[j]))
    return rgb


def color_gt(gt):
    rgb = np.zeros(gt.shape + (3,))
    cmap = plt.get_cmap("tab20")
    objs = [v for v in np.unique(gt) if v not in (0, VOID)]
    rgb[gt == 0] = (0.12, 0.12, 0.12)
    rgb[gt == VOID] = (1.0, 1.0, 1.0)
    for k, v in enumerate(objs):
        rgb[gt == v] = cmap(k % 20)[:3]
    return rgb, len(objs)


def segment_stats(seg, proto, min_area):
    """slots alive after dedup and area filter"""
    areas = {int(j): int((seg == j).sum()) for j in np.unique(seg)}
    n_seg = sum(a >= min_area for a in areas.values())
    kept = int((proto >= 0).sum())
    return areas, n_seg, kept


def annotate(ax, seg, proto, areas, min_area, fontsize=7):
    for j, a in areas.items():
        if a < min_area:
            continue
        # innermost point of the segment
        dist = distance_transform_edt(np.pad(seg == j, 1))[1:-1, 1:-1]
        y, x = np.unravel_index(np.argmax(dist), dist.shape)
        pid = int(proto[j])
        txt = f"p{pid} s{j}" if pid >= 0 else f"dup s{j}"
        ax.text(x, y, txt, fontsize=fontsize, ha="center", va="center",
                color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55, lw=0))


def draw_pred(ax, item, alpha, min_area, overlay=True, fontsize=7):
    seg, proto = item["seg"], item["proto"]
    rgb = color_pred(seg, proto)
    if overlay:
        rgb = (1 - alpha) * item["image"] + alpha * rgb
    rgb[boundaries(seg)] = 1.0
    ax.imshow(rgb)
    areas, _, _ = segment_stats(seg, proto, min_area)
    annotate(ax, seg, proto, areas, min_area, fontsize)
    ax.axis("off")


def figure_run(run, i, item, path, args):
    gt_rgb, n_obj = color_gt(item["gt"])
    areas, n_seg, kept = segment_stats(item["seg"], item["proto"], args.min_area)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    axes[0].imshow(item["image"]); axes[0].set_title(f"imagen val #{i}", fontsize=9)
    axes[1].imshow(gt_rgb); axes[1].set_title(f"ground truth ({n_obj} objetos)", fontsize=9)
    draw_pred(axes[2], item, args.alpha, args.min_area)
    axes[2].set_title(f"prediccion ({n_seg} segmentos, {kept} slots vivos)", fontsize=9)
    draw_pred(axes[3], item, 1.0, args.min_area, overlay=False)
    axes[3].set_title("prediccion (solida)", fontsize=9)
    for ax in axes[:2]:
        ax.axis("off")
    fig.suptitle(
        f"{run['label']}  |  semilla {run['seed']}  |  {run['ckpt'].parent.parent.parent.name}"
        f"/{run['ckpt'].parent.parent.name}  |  ckpt {run['ckpt'].stem}",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)
    return n_obj, n_seg, kept


def figure_compare(runs, preds, i, path, args):
    n = len(runs) + 2
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.7))
    item0 = preds[0][i]
    gt_rgb, n_obj = color_gt(item0["gt"])
    axes[0].imshow(item0["image"]); axes[0].set_title(f"imagen val #{i}", fontsize=9)
    axes[1].imshow(gt_rgb); axes[1].set_title(f"gt ({n_obj} objetos)", fontsize=9)
    axes[0].axis("off"); axes[1].axis("off")
    for k, (run, pred) in enumerate(zip(runs, preds)):
        item = pred[i]
        _, n_seg, kept = segment_stats(item["seg"], item["proto"], args.min_area)
        draw_pred(axes[k + 2], item, args.alpha, args.min_area, fontsize=6)
        axes[k + 2].set_title(
            f"{run['label']} s{run['seed']}\n{n_seg} segmentos, {kept} slots vivos",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)


# main
def parse_args():
    p = ArgumentParser()
    p.add_argument("runs", nargs="+",
                   help="ruta[:etiqueta]; ruta = checkpoint .pth o directorio de la corrida")
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--cfg_file", default=None,
                   help="config de respaldo si no esta la copia junto a la corrida")
    p.add_argument("--out_dir", default="segmentaciones_por_ablacion")
    p.add_argument("--num_images", type=int, default=16,
                   help="imagenes repartidas uniformemente en val")
    p.add_argument("--indices", default=None, help="indices concretos, ej. 3,17,42")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0, help="semilla de la inferencia")
    p.add_argument("--min_area", type=int, default=64,
                   help="area minima (px) para contar y rotular un segmento")
    p.add_argument("--alpha", type=float, default=0.55)
    p.add_argument("--dpi", type=int, default=130)
    p.add_argument("--no_compare", action="store_true",
                   help="no generar las figuras lado a lado")
    p.add_argument("--device", default="cuda" if pt.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    pt._dynamo.config.suppress_errors = True
    import object_centric_bench.datum  # noqa: F401 registers datasets
    from object_centric_bench.utils import build_from_config

    device = pt.device(args.device)
    runs = [resolve_run(s, args.cfg_file) for s in args.runs]
    out_dir = Path(args.out_dir)

    preds, dataset, indices = [], None, None
    for run in runs:
        print(f"[segmentos] {run['run_id']}  ({'MetaSlotGrad' if run['grad'] else 'MetaSlot'})")
        cfg, model = build_model(run, device)
        if dataset is None:  # same val set for all runs
            cfg.dataset_v.base_dir = Path(args.data_dir)
            dataset = build_from_config(cfg.dataset_v)
            if args.indices:
                indices = [int(x) for x in args.indices.split(",")]
            else:
                indices = np.linspace(0, len(dataset) - 1, args.num_images)
                indices = sorted(set(int(round(x)) for x in indices))
        pred = predict(model, cfg, dataset, indices, device, args.batch_size, args.seed)
        preds.append(pred)
        del model
        if device.type == "cuda":
            pt.cuda.empty_cache()

        rdir = out_dir / run["run_id"]
        rdir.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in indices:
            path = rdir / f"{run['run_id']}__img{i:04d}.png"
            n_obj, n_seg, kept = figure_run(run, i, pred[i], path, args)
            rows.append(dict(imagen=i, objetos_gt=n_obj, segmentos=n_seg,
                             slots_vivos=kept))
        with open(rdir / "resumen.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        m = lambda k: np.mean([r[k] for r in rows])
        print(f"   {len(rows)} imagenes -> {rdir}  | promedio: objetos gt "
              f"{m('objetos_gt'):.2f}, segmentos {m('segmentos'):.2f}, "
              f"slots vivos {m('slots_vivos'):.2f}")

    if not args.no_compare and len(runs) > 1:
        tag = "_vs_".join(re.sub(r"[^A-Za-z0-9+_.-]", "-", r["label"]) for r in runs)
        cdir = out_dir / f"comparacion__{tag}"
        cdir.mkdir(parents=True, exist_ok=True)
        for i in indices:
            figure_compare(runs, preds, i, cdir / f"img{i:04d}.png", args)
        print(f"[segmentos] comparacion -> {cdir}")


if __name__ == "__main__":
    main()
