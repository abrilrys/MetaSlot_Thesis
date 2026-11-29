"""
Group crops by prototype slot

Usage
    python visualize_prototypes.py 
        --data_dir ./data 
        --cfg_file ./Config/config-metaslot/dinosaur_r-voc.py 
        --ckpt_file save_grad/dinosaur_r-voc/42/1086.pth 
        --out metaslot_grad_prototypes.png

Add --grad for MetaSlotGrad checkpoints
"""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch as pt
import torch.nn.functional as ptnf

from object_centric_bench.datum import DataLoader
from object_centric_bench.model import ModelWrap
from object_centric_bench.utils import Config, build_from_config

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53]).reshape(3, 1, 1)
IMAGENET_STD = np.array([58.395, 57.12, 57.375]).reshape(3, 1, 1)


def denorm(img):
    """normalized tensor to image"""
    x = img.detach().float().cpu().numpy() * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(x / 255.0, 0, 1).transpose(1, 2, 0)


def warn_refine_mismatch(ret):
    """warn about refine weight mismatch"""
    unexpected = [k for k in ret.unexpected_keys if ".refine." in k]
    missing = [k for k in ret.missing_keys if ".refine." in k]
    if unexpected:
        print(
            f"[prototypes] WARNING: {len(unexpected)} refine.* tensors of the "
            "checkpoint were ignored -> stage 2 uses stage-1 weights. "
            "Re-run with --grad to build MetaSlotGrad."
        )
    if missing:
        print(
            f"[prototypes] WARNING: the model has a refine block but "
            f"{len(missing)} refine.* tensors are missing from the checkpoint "
            "-> stage 2 falls back to stage-1 weights."
        )


@pt.no_grad()
def collect(args):
    cfg = Config.fromfile(Path(args.cfg_file))

    if args.grad:
        from train_grad_metaslot import setup_grad_metaslot

        dedup_mode = None if args.dedup_mode == "auto" else args.dedup_mode
        separate_refine = (
            None if args.separate_refine == "auto" else args.separate_refine == "on"
        )
        setup_grad_metaslot(cfg, args.ckpt_file, dedup_mode, separate_refine)

    cfg.model.if_vq = True
    cfg.model.aggregat.if_downstream = True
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
            skipped.append(f"{k}: ckpt {tuple(state[k].shape)} vs model {tuple(current[k].shape)}")
            del state[k]
    if skipped:
        print("[visualize] skipped training-only buffers (irrelevant at inference):")
        [print(f"  {s}") for s in skipped]
    ret = model.load_state_dict(state, strict=False)
    warn_refine_mismatch(ret)
    model = model.cuda().eval()

    res = cfg.resolut0[0]
    crops = {}
    counts = {}
    n_images = 0

    for batch in loader:
        batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
        with pt.autocast("cuda", enabled=True):
            out = model(batch)

        attent2 = ptnf.interpolate(
            out["attent2"].float(), size=(res, res), mode="bilinear"
        )
        seg = attent2.argmax(1)  # slot index per pixel
        idx = out["idx"]  # prototype index or minus one
        images = batch["image"]

        b, n = idx.shape
        for i in range(b):
            img = denorm(images[i])
            for j in range(n):
                pid = int(idx[i, j].item())
                if pid < 0:
                    continue
                mask = seg[i] == j
                if int(mask.sum()) < args.min_area:
                    continue
                crop = img * mask.unsqueeze(-1).float().cpu().numpy()
                crops.setdefault(pid, []).append(crop)
                counts[pid] = counts.get(pid, 0) + 1

        n_images += b
        print(f"\r{n_images} images | {len(counts)} active prototypes", end="", flush=True)
        if args.max_images and n_images >= args.max_images:
            break
    print()

    return crops, counts


def render(crops, counts, args):
    if args.protos:
        top = [int(p) for p in args.protos.split(",")]
        top = [p for p in top if p in crops]
    else:
        top = sorted(counts, key=counts.get, reverse=True)[: args.columns]
    if not top:
        raise SystemExit("no matching prototypes with valid crops")

    rows = args.rows
    fig, axes = plt.subplots(rows, len(top), figsize=(2.3 * len(top), 2.5 * rows), squeeze=False)
    fig.suptitle("MetaSlot", fontsize=16)

    for c, pid in enumerate(top):
        axes[0, c].set_title(f"#slot {pid:03d}", fontsize=12, fontweight="bold")
        examples = crops[pid]
        sel = np.linspace(0, len(examples) - 1, rows).astype(int)
        for r in range(rows):
            axes[r, c].imshow(examples[sel[r]])
            axes[r, c].axis("off")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")
    print("top prototypes (index: crops collected):")
    for pid in top:
        print(f"  #{pid:03d}: {counts[pid]}")


def parse_args():
    p = ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--cfg_file", type=str, required=True)
    p.add_argument("--ckpt_file", type=str, required=True)
    p.add_argument("--out", type=str, default="metaslot_prototypes.png")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_images", type=int, default=1000)
    p.add_argument("--min_area", type=int, default=256, help="min mask area in pixels")
    p.add_argument("--columns", type=int, default=9)
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--protos", type=str, default=None, help="comma-separated ids, e.g. 238,438,208")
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
    return p.parse_args()


if __name__ == "__main__":
    pt._dynamo.config.suppress_errors = True
    args = parse_args()
    crops, counts = collect(args)
    render(crops, counts, args)
