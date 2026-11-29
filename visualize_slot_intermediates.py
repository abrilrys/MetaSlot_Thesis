"""
Inspect slot attention at inference

Usage
    python visualize_slot_intermediates.py 
        --data_dir ./data 
        --cfg_file ./Config/config-metaslot/dinosaur_r-voc.py 
        --ckpt_file save/dinosaur_r-voc/42/0543.pth 
        --out_dir viz_intermediates

Add --grad for MetaSlotGrad checkpoints
"""
from argparse import ArgumentParser
import colorsys
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch as pt
import torch.nn.functional as ptnf

from object_centric_bench.datum import DataLoader
from object_centric_bench.model import ModelWrap
from object_centric_bench.utils import Config, build_from_config

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53]).reshape(3, 1, 1)
IMAGENET_STD = np.array([58.395, 57.12, 57.375]).reshape(3, 1, 1)


# generic helpers
def denorm(img):
    """normalized tensor to image"""
    x = img.detach().float().cpu().numpy() * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(x / 255.0, 0, 1).transpose(1, 2, 0)


def upsample(x, res):
    """bilinear resize to square"""
    x = pt.as_tensor(np.asarray(x), dtype=pt.float32)[None, None]
    x = ptnf.interpolate(x, size=(res, res), mode="bilinear", align_corners=False)
    return x[0, 0].numpy()


def norm01(x):
    x = np.asarray(x, dtype=np.float32)
    return (x - float(x.min())) / (float(x.max()) - float(x.min()) + 1e-8)


def show(ax, img, mask=None, title=None, ylabel=None, alpha=0.55, cmap="jet"):
    ax.imshow(img)
    if mask is not None:
        ax.imshow(norm01(mask), cmap=cmap, vmin=0, vmax=1, alpha=alpha)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8)


def pid_color(pid):
    """fixed color per prototype"""
    h = (int(pid) * 0.618033988749895) % 1.0
    return colorsys.hsv_to_rgb(h, 0.55, 0.95)


# recording
class MetaSlotRecorder:
    """capture internals without editing the model"""

    def __init__(self, aggregat):
        self.aggregat = aggregat
        self.steps = []
        self.dedup = {}
        self.codebook = {}
        self._install()

    def _install(self):
        agg = self.aggregat

        # MetaSlotGrad uses its own methods
        if callable(getattr(agg, "_step", None)):
            orig_step = agg._step

            def step(block, q, k, v, smask=None):
                q_out, a = orig_step(block, q, k, v, smask)
                self.steps.append(
                    dict(
                        q_out=q_out.detach().float().cpu(),
                        attn=a.detach().float().cpu(),
                        smask=None if smask is None else smask.detach().cpu(),
                    )
                )
                return q_out, a

            agg._step = step
        else:
            orig_step = agg.step

            def step(q, k, v, smask=None):
                q_out, a = orig_step(q, k, v, smask)
                self.steps.append(
                    dict(
                        q_out=q_out.detach().float().cpu(),
                        attn=a.detach().float().cpu(),
                        smask=None if smask is None else smask.detach().cpu(),
                    )
                )
                return q_out, a

            agg.step = step

        if callable(getattr(agg, "_initial_slots", None)):
            orig_dedup = agg._initial_slots

            def dedup(slots, indices, dist=None):
                # clone since slots change in place
                slots_in = slots.detach().clone()
                q_init, smask = orig_dedup(slots, indices, dist)
                self.dedup = dict(
                    q_vq=slots_in.float().cpu(),
                    zidx=indices.detach().cpu(),
                    q_init=q_init.detach().float().cpu(),
                    smask=smask.detach().cpu(),
                )
                return q_init, smask

            agg._initial_slots = dedup
        else:
            orig_dedup = agg.from_slots_get_initial_slots

            def dedup(slots, indices):
                # clone since slots change in place
                slots_in = slots.detach().clone()
                q_init, smask = orig_dedup(slots, indices)
                self.dedup = dict(
                    q_vq=slots_in.float().cpu(),
                    zidx=indices.detach().cpu(),
                    q_init=q_init.detach().float().cpu(),
                    smask=smask.detach().cpu(),
                )
                return q_init, smask

            agg.from_slots_get_initial_slots = dedup

        def codebook_hook(module, inputs, output):
            quant, zidx = output
            self.codebook = dict(
                q_vq=quant.detach().float().cpu(),
                zidx=zidx.detach().cpu(),
            )

        agg.vq.codebook.register_forward_hook(codebook_hook)

    def reset(self):
        self.steps = []
        self.dedup = {}
        self.codebook = {}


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
        print("[intermediates] skipped training-only buffers (irrelevant at inference):")
        [print(f"  {s}") for s in skipped]
    ret = model.load_state_dict(state, strict=False)
    unexpected = [k for k in ret.unexpected_keys if ".refine." in k]
    missing = [k for k in ret.missing_keys if ".refine." in k]
    if unexpected:
        print(
            f"[intermediates] WARNING: {len(unexpected)} refine.* tensors of the "
            "checkpoint were ignored -> stage 2 uses stage-1 weights. "
            "Re-run with --grad to build MetaSlotGrad."
        )
    if missing:
        print(
            f"[intermediates] WARNING: the model has a refine block but "
            f"{len(missing)} refine.* tensors are missing from the checkpoint "
            "-> stage 2 falls back to stage-1 weights."
        )
    model = model.cuda().eval()

    return cfg, model, loader


# rendering
def render_compare(img, attn_smid, attn_final, zidx_i, fidx_i, res, out_dir, stem):
    """compare stage 1 and refined slots"""
    n = attn_smid.shape[0]
    h = w = int(round(math.sqrt(attn_smid.shape[1])))
    fig, axes = plt.subplots(2, n, figsize=(2.25 * n, 5.2), squeeze=False)

    for j in range(n):
        pid = int(zidx_i[j])
        kept = int(fidx_i[j]) >= 0

        show(
            axes[0, j],
            img,
            upsample(attn_smid[j].reshape(h, w).numpy(), res),
            title=f"slot {j} → #{pid:03d}",
        )
        show(
            axes[1, j],
            img,
            upsample(attn_final[j].reshape(h, w).numpy(), res) if kept else None,
            title=f"slot {j} → #{pid:03d}" if kept else f"slot {j} → #{pid:03d}\n(dedup)",
        )

    axes[0, 0].set_ylabel("s_mid\n(stage 1)", fontsize=11)
    axes[1, 0].set_ylabel("refined\n(MetaSlot)", fontsize=11)
    fig.suptitle(f"{stem}  |  slot attention before vs after MetaSlot refinement", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_dir / f"{stem}_compare.png", dpi=140)
    plt.close(fig)


def render_compare_all(items, res, out_dir):
    """two rows per image"""
    b = len(items)
    n = items[0]["attn_smid"].shape[0]
    h = w = int(round(math.sqrt(items[0]["attn_smid"].shape[1])))

    fig, axes = plt.subplots(2 * b, n, figsize=(2.2 * n, 2.1 * 2 * b), squeeze=False)
    for i, it in enumerate(items):
        for j in range(n):
            pid = int(it["zidx"][j])
            kept = int(it["fidx"][j]) >= 0

            show(
                axes[2 * i, j],
                it["img"],
                upsample(it["attn_smid"][j].reshape(h, w).numpy(), res),
                title=f"slot {j} → #{pid:03d}" if i == 0 else None,
            )
            show(
                axes[2 * i + 1, j],
                it["img"],
                upsample(it["attn_final"][j].reshape(h, w).numpy(), res) if kept else None,
                title=None,
            )
            if not kept:
                axes[2 * i + 1, j].set_title("dedup", fontsize=8, color="#888888")

        axes[2 * i, 0].set_ylabel(f"img {i}\ns_mid", fontsize=9)
        axes[2 * i + 1, 0].set_ylabel("refined", fontsize=9)

    fig.suptitle("MetaSlot | s_mid vs refined slots (columns = slots)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = out_dir / "compare_all.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"saved {path}")


def render_codebook(img, attn_final, zidx_i, fidx_i, res, out_dir, stem):
    """assigned prototypes and pixel share"""
    n = attn_final.shape[0]
    h = w = int(round(math.sqrt(attn_final.shape[1])))
    alive = [j for j in range(n) if int(fidx_i[j]) >= 0]

    if alive:
        maps = np.stack(
            [upsample(attn_final[j].reshape(h, w).numpy(), res) for j in alive]
        )
        seg = maps.argmax(0)
        share = [(seg == k).mean() for k in range(len(alive))]
    else:
        share = []

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1.5, 1])
    )

    ax = axes[0]
    if alive:
        ax.bar(
            range(len(alive)),
            share,
            color=[pid_color(int(fidx_i[j])) for j in alive],
        )
        ax.set_xticks(range(len(alive)))
        ax.set_xticklabels(
            [f"slot {j}\n#{int(fidx_i[j]):03d}" for j in alive], fontsize=8
        )
    ax.set_ylabel("pixel share")
    ax.set_title("assigned prototypes in this image", fontsize=10)

    ax = axes[1]
    ax.axis("off")
    lines = []
    for j in range(n):
        pid = int(zidx_i[j])
        kept = int(fidx_i[j]) >= 0
        lines.append(f"slot {j:>2} -> #{pid:03d}   {'kept' if kept else 'dedup'}")
    ax.text(
        0.0,
        0.5,
        "\n".join(lines),
        family="monospace",
        fontsize=9,
        va="center",
        ha="left",
        transform=ax.transAxes,
    )

    fig.suptitle(f"{stem}  |  codebook assignment", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_dir / f"{stem}_codebook.png", dpi=140)
    plt.close(fig)


def render_margins(q_smid, weight, zidx_i, fidx_i, out_dir, stem):
    """assignment confidence per slot"""
    n = q_smid.shape[0]
    dist = pt.cdist(q_smid.float().cpu(), weight.float().cpu())  # shape n m
    val, _ = dist.topk(2, dim=1, largest=False)
    d1, margin = val[:, 0].numpy(), (val[:, 1] - val[:, 0]).numpy()

    fig, ax = plt.subplots(figsize=(1.15 * n + 2, 3.2))
    colors = [
        "#bbbbbb" if int(fidx_i[j]) < 0 else "#2c7fb8" for j in range(n)
    ]
    ax.bar(np.arange(n), margin, color=colors)
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(
        [
            f"slot {j}\n#{int(zidx_i[j]):03d}"
            if int(fidx_i[j]) >= 0
            else f"slot {j}\n#{int(zidx_i[j]):03d}×"
            for j in range(n)
        ],
        fontsize=8,
    )
    ax.set_ylabel("margin = d2 - d1 (small = ambiguous)")
    ax.set_title(
        f"{stem}  |  top-1 distance: " + ", ".join(f"{v:.2f}" for v in d1), fontsize=9
    )
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}_margins.png", dpi=140)
    plt.close(fig)


def render_batch_assignments(rows_fidx, rows_zidx, out_dir):
    """prototype id per image and slot"""
    b, n = len(rows_fidx), len(rows_fidx[0])
    fig, ax = plt.subplots(figsize=(1.35 * n + 2.5, 0.6 * b + 1.9))

    for i in range(b):
        y = b - 1 - i
        for j in range(n):
            pid = rows_zidx[i][j]
            kept = rows_fidx[i][j] >= 0
            face = pid_color(pid) if kept else "#f2f2f2"
            ax.add_patch(
                Rectangle((j, y), 1, 1, facecolor=face, edgecolor="white", lw=1.5)
            )
            ax.text(
                j + 0.5,
                y + 0.5,
                f"#{pid:03d}" if kept else f"#{pid:03d}\ndedup",
                ha="center",
                va="center",
                fontsize=7,
                color="black" if kept else "#999999",
            )

    ax.set_xlim(0, n)
    ax.set_ylim(0, b)
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_xticklabels([f"slot {j}" for j in range(n)], fontsize=9)
    ax.set_yticks([b - 1 - i + 0.5 for i in range(b)])
    ax.set_yticklabels([f"img {i}" for i in range(b)], fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(
        "MetaSlot | codebook prototype assigned to each slot\n(gray = deduplicated)",
        fontsize=11,
    )
    fig.tight_layout()
    path = out_dir / "batch_assignments.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def render_usage(counts_assigned, counts_kept, out_dir, n_images):
    m = len(counts_assigned)
    active_a = int((counts_assigned > 0).sum())
    active_k = int((counts_kept > 0).sum())

    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
    for ax, counts, name, active in [
        (axes[0], counts_assigned, "assigned (all slots)", active_a),
        (axes[1], counts_kept, "kept (after dedup)", active_k),
    ]:
        top = np.argsort(counts)[::-1][:60]
        ax.bar(np.arange(len(top)), counts[top])
        ax.set_xticks(np.arange(len(top)))
        ax.set_xticklabels([str(t) for t in top], rotation=90, fontsize=6)
        ax.set_title(f"{name}: {active}/{m} prototypes used  ({n_images} images)")
        ax.set_ylabel("# slots")
    fig.tight_layout()
    path = out_dir / "codebook_usage.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)

    print(
        f"codebook: assigned={active_a}/{m}, kept={active_k}/{m} "
        f"({n_images} images, {counts_assigned.sum()} slot assignments)"
    )


# main
def parse_args():
    p = ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--cfg_file", type=str, required=True)
    p.add_argument("--ckpt_file", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="viz_intermediates")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_images", type=int, default=6, help="images scanned")
    p.add_argument("--fig_images", type=int, default=6, help="images with detailed figures")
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
    agg = model.m.aggregat
    recorder = MetaSlotRecorder(agg)

    num_iter = int(agg.num_iter)
    res = int(cfg.resolut0[0])
    m = int(agg.vq.codebook.num_embed)
    weight = agg.vq.codebook.templat.weight.detach()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts_assigned = np.zeros(m, dtype=np.int64)
    counts_kept = np.zeros(m, dtype=np.int64)
    rows_fidx, rows_zidx = [], []
    compare_items = []
    seen = 0
    figs = 0
    warned = False

    with pt.no_grad():
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            recorder.reset()
            with pt.autocast("cuda", enabled=args.amp):
                out = model(batch)

            fidx = out["idx"].detach().cpu()
            zidx_flat = recorder.codebook["zidx"].numpy().ravel()
            counts_assigned += np.bincount(zidx_flat, minlength=m)
            valid = fidx[fidx >= 0].numpy()
            counts_kept += np.bincount(valid, minlength=m)

            zidx = recorder.dedup["zidx"]
            attn_smid = recorder.steps[num_iter - 1]["attn"]
            attn_final = recorder.steps[-1]["attn"]
            q_smid = recorder.steps[num_iter - 1]["q_out"]

            n_done = 0
            for i in range(fidx.size(0)):
                if seen + n_done >= args.max_images:
                    break
                n_done += 1
                rows_fidx.append([int(v) for v in fidx[i].tolist()])
                rows_zidx.append([int(v) for v in zidx[i].tolist()])

                if figs < args.fig_images:
                    try:
                        img = denorm(batch["image"][i])
                        stem = f"img{seen + i:04d}"
                        render_compare(
                            img,
                            attn_smid[i],
                            attn_final[i],
                            zidx[i],
                            fidx[i],
                            res,
                            out_dir,
                            stem,
                        )
                        render_codebook(
                            img, attn_final[i], zidx[i], fidx[i], res, out_dir, stem
                        )
                        render_margins(q_smid[i], weight, zidx[i], fidx[i], out_dir, stem)
                        compare_items.append(
                            dict(
                                img=img,
                                attn_smid=attn_smid[i],
                                attn_final=attn_final[i],
                                zidx=zidx[i],
                                fidx=fidx[i],
                            )
                        )
                        print(
                            f"  {stem}: alive={int((fidx[i] >= 0).sum())}/{fidx.size(1)} "
                            f"prototypes={fidx[i][fidx[i] >= 0].tolist()}"
                        )
                    except Exception as e:  # unexpected decoder or shape
                        if not warned:
                            print(f"[intermediates] figure skipped: {e}")
                            warned = True
                    figs += 1

            seen += n_done
            print(f"\r{seen} images scanned", end="", flush=True)
            if seen >= args.max_images:
                break
    print()

    if compare_items:
        render_compare_all(compare_items, res, out_dir)
    render_batch_assignments(rows_fidx, rows_zidx, out_dir)
    render_usage(counts_assigned, counts_kept, out_dir, seen)
    print(f"saved figures to {out_dir}/")


if __name__ == "__main__":
    pt._dynamo.config.suppress_errors = True
    main()
