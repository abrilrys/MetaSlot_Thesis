"""
Visualize regions seen by each slot

Usage
    python visualize_slot_attention.py 
        --data_dir ./data 
        --cfg_file ./Config/config-metaslot/dinosaur_r-voc.py 
        --ckpt_file save_grad/dinosaur_r-voc/42/1086.pth 
        --out_dir viz_attention --max_images 6 
        --grad
"""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch as pt
import torch.nn.functional as ptnf

from object_centric_bench.datum import DataLoader
from object_centric_bench.model import ModelWrap
from object_centric_bench.utils import Config, build_from_config

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53]).reshape(3, 1, 1)
IMAGENET_STD = np.array([58.395, 57.12, 57.375]).reshape(3, 1, 1)


# helpers
def denorm(img):
    """normalized tensor to image"""
    x = img.detach().float().cpu().numpy() * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(x / 255.0, 0, 1).transpose(1, 2, 0)


def norm01(x):
    x = np.asarray(x, dtype=np.float32)
    return (x - float(x.min())) / (float(x.max()) - float(x.min()) + 1e-8)


def upsample(x, res):
    x = pt.as_tensor(np.asarray(x), dtype=pt.float32)[None, None]
    x = ptnf.interpolate(x, size=(res, res), mode="bilinear", align_corners=False)
    return x[0, 0].numpy()


def show(ax, img, mask=None, title=None, ylabel=None, title_gray=False, alpha=0.55):
    ax.imshow(img)
    if mask is not None:
        ax.imshow(norm01(mask), cmap="jet", vmin=0, vmax=1, alpha=alpha)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8, color="#888888" if title_gray else "black")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)


def warn_refine_mismatch(ret):
    """warn about refine weight mismatch"""
    unexpected = [k for k in ret.unexpected_keys if ".refine." in k]
    missing = [k for k in ret.missing_keys if ".refine." in k]
    if unexpected:
        print(
            f"[attention] WARNING: {len(unexpected)} refine.* tensors of the "
            "checkpoint were ignored -> stage 2 uses stage-1 weights. "
            "Re-run with --grad to build MetaSlotGrad."
        )
    if missing:
        print(
            f"[attention] WARNING: the model has a refine block but "
            f"{len(missing)} refine.* tensors are missing from the checkpoint "
            "-> stage 2 falls back to stage-1 weights."
        )


# model and data
def build_model(args):
    cfg = Config.fromfile(Path(args.cfg_file))

    if args.grad:
        from train_grad_metaslot import setup_grad_metaslot

        dedup_mode = None if args.dedup_mode == "auto" else args.dedup_mode
        separate_refine = (
            None if args.separate_refine == "auto" else args.separate_refine == "on"
        )
        setup_grad_metaslot(cfg, args.ckpt_file, dedup_mode, separate_refine)

    if cfg.model.aggregat.get("type") not in ("MetaSlot", "MetaSlotGrad"):
        raise SystemExit(
            "this script expects aggregat.type in ('MetaSlot', 'MetaSlotGrad')"
        )

    cfg.model.if_vq = True
    cfg.model.aggregat.if_downstream = True
    if args.noise == "off":
        cfg.model.aggregat.if_noise = False
    if "idx" not in cfg.model_omap:
        cfg.model_omap = list(cfg.model_omap) + ["idx"]

    cfg.dataset_v.base_dir = Path(args.data_dir)
    dataset_v = build_from_config(cfg.dataset_v)
    loader = DataLoader(
        dataset_v,
        args.batch_size,
        shuffle=False,
        num_workers=cfg.num_work,
        collate_fn=build_from_config(cfg.collate_fn_v),
        pin_memory=True,
    )

    model = build_from_config(cfg.model)
    model = ModelWrap(model, cfg.model_imap, cfg.model_omap)

    state = pt.load(args.ckpt_file, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    current = model.state_dict()
    skipped = []
    for k in list(state.keys()):
        if k in current and state[k].shape != current[k].shape:
            skipped.append(
                f"{k}: ckpt {tuple(state[k].shape)} vs model {tuple(current[k].shape)}"
            )
            del state[k]
    if skipped:
        print("[attention] skipped training-only buffers (irrelevant at inference):")
        [print(f"  {s}") for s in skipped]
    ret = model.load_state_dict(state, strict=False)
    warn_refine_mismatch(ret)
    model = model.cuda().eval()

    return cfg, model, loader


# rendering
def render_grid(imgs, maps, protos, res, out_dir, source):
    """rows are images and columns are slots"""
    b, n = len(imgs), maps[0].shape[0]
    fig, axes = plt.subplots(b, n, figsize=(2.2 * n, 2.4 * b), squeeze=False)
    for i in range(b):
        for j in range(n):
            pid = int(protos[i][j])
            title = f"#{pid:03d}" if pid >= 0 else "dedup"
            show(
                axes[i, j],
                imgs[i],
                upsample(maps[i][j].numpy(), res),
                title=title,
                ylabel=f"img {i}" if j == 0 else None,
                title_gray=pid < 0,
            )
    fig.suptitle(f"MetaSlot | per-slot {source} maps", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = out_dir / f"attention_grid_{source}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"saved {path}")


def render_composite(imgs, maps, protos, res, out_dir):
    """one color per slot"""
    cmap = plt.get_cmap("tab20")
    b, n = len(imgs), maps[0].shape[0]

    fig, axes = plt.subplots(1, b, figsize=(3.6 * b, 4.2), squeeze=False)
    for i in range(b):
        alpha = np.stack([upsample(maps[i][j].numpy(), res) for j in range(n)])  # shape n res res
        alpha[protos[i].numpy() < 0] = -1.0  # exclude deduplicated slots
        seg = alpha.argmax(0)

        ax = axes[0, i]
        ax.imshow(imgs[i])
        rgba = np.zeros((res, res, 4), dtype=np.float32)
        handles = []
        for j in range(n):
            pid = int(protos[i][j])
            if pid < 0:
                handles.append(Patch(color="#dddddd", label="dedup"))
                continue
            color = cmap(j % 20)
            rgba[seg == j] = color
            handles.append(Patch(color=color, label=f"#{pid:03d}"))
        ax.imshow(rgba, alpha=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"img {i}", fontsize=9)
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=min(n, 6),
            fontsize=6,
            frameon=False,
        )
    fig.suptitle("MetaSlot | composite slot masks (argmax of attent2)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out_dir / "attention_composite.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def render_per_image(img, maps, protos, res, out_dir, idx):
    n = maps.shape[0]
    fig, axes = plt.subplots(1, n + 1, figsize=(2.2 * (n + 1), 2.5), squeeze=False)
    show(axes[0, 0], img, None, title="input", ylabel=f"img {idx}")
    for j in range(n):
        pid = int(protos[j])
        title = f"#{pid:03d}" if pid >= 0 else "dedup"
        show(axes[0, j + 1], img, upsample(maps[j].numpy(), res), title=title, title_gray=pid < 0)
    fig.suptitle(f"MetaSlot | image {idx}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = out_dir / f"attention_img{idx:04d}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)


# main
def parse_args():
    p = ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--cfg_file", type=str, required=True)
    p.add_argument("--ckpt_file", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="viz_attention")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_images", type=int, default=6)
    p.add_argument(
        "--source",
        type=str,
        default="attent",
        choices=["attent", "attent2", "both"],
        help="attent = what slots read, attent2 = what slots reconstruct",
    )
    p.add_argument("--per_image", action="store_true")
    p.add_argument("--noise", type=str, default="off", choices=["on", "off"])
    p.add_argument(
        "--grad",
        action="store_true",
        help="checkpoint from train_grad_metaslot.py (builds MetaSlotGrad)",
    )
    p.add_argument(
        "--dedup_mode",
        choices=["auto", "closest", "first"],
        default="auto",
        help="with --grad: auto = read from _grad_metaslot.txt next to the ckpt",
    )
    p.add_argument(
        "--separate_refine",
        choices=["auto", "on", "off"],
        default="auto",
        help="with --grad: auto = read from _grad_metaslot.txt / checkpoint keys",
    )
    p.add_argument("--amp", type=lambda s: s.lower() != "false", default=True)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    pt.manual_seed(args.seed)

    cfg, model, loader = build_model(args)
    res = int(cfg.resolut0[0])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs, maps_attent, maps_attent2, protos = [], [], [], []
    with pt.no_grad():
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            with pt.autocast("cuda", enabled=args.amp):
                out = model(batch)

            attn = out["attent"].detach().float().cpu()  # shape b n h w
            alpha = out["attent2"].detach().float().cpu()  # shape b n h w
            idx = out["idx"].detach().cpu()  # minus one means deduplicated

            for i in range(attn.size(0)):
                imgs.append(denorm(batch["image"][i]))
                maps_attent.append(attn[i])
                maps_attent2.append(alpha[i])
                protos.append(idx[i])

            if len(imgs) >= args.max_images:
                break

    imgs = imgs[: args.max_images]
    maps_attent = maps_attent[: args.max_images]
    maps_attent2 = maps_attent2[: args.max_images]
    protos = protos[: args.max_images]

    if args.source in ("attent", "both"):
        render_grid(imgs, maps_attent, protos, res, out_dir, "attent")
    if args.source in ("attent2", "both"):
        render_grid(imgs, maps_attent2, protos, res, out_dir, "attent2")
    render_composite(imgs, maps_attent2, protos, res, out_dir)

    if args.per_image:
        for i in range(len(imgs)):
            render_per_image(imgs[i], maps_attent2[i], protos[i], res, out_dir, i)
        print(f"saved {len(imgs)} per-image strips to {out_dir}/")

    print(f"done: {len(imgs)} images, {len(maps_attent[0])} slots each")


if __name__ == "__main__":
    pt._dynamo.config.suppress_errors = True
    main()
