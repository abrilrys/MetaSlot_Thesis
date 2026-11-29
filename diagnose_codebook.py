"""
Diagnose codebook collapse

Usage with grad model
    python diagnose_codebook.py --grad 
        --cfg_file ./Config/config-metaslot/dinosaur_r-voc.py 
        --data_dir ./data 
        --ckpt_file save_ste_only/dinosaur_r-voc/62/1086.pth

Baseline without grad
    python diagnose_codebook.py 
    --cfg_file ./Config/config-metaslot/dinosaur_r-voc.py 
    --data_dir ./data 
    --ckpt_file save/dinosaur_r-voc/42/1086.pth 
    --out diag_base.json
"""
import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
import torch as pt
import torch.nn.functional as ptnf

from object_centric_bench.datum import DataLoader
from object_centric_bench.model import ModelWrap
from object_centric_bench.utils import Config, build_from_config


def build(args):
    cfg = Config.fromfile(Path(args.cfg_file))
    if args.grad:
        from train_grad_metaslot import setup_grad_metaslot

        setup_grad_metaslot(cfg, args.ckpt_file)
    cfg.model.if_vq = True
    cfg.model.aggregat.if_downstream = True
    cfg.model_omap = list(cfg.model_omap) + ["idx"]
    cfg.dataset_v.base_dir = Path(args.data_dir)

    loader = DataLoader(
        build_from_config(cfg.dataset_v),
        args.batch_size,
        shuffle=False,
        num_workers=cfg.num_work,
        collate_fn=build_from_config(cfg.collate_fn_v),
    )
    model = ModelWrap(build_from_config(cfg.model), cfg.model_imap, cfg.model_omap)
    state = pt.load(args.ckpt_file, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    cur = model.state_dict()
    state = {k: v for k, v in state.items() if k in cur and v.shape == cur[k].shape}
    ret = model.load_state_dict(state, strict=False)
    miss = [k for k in ret.missing_keys if cur[k].numel() > 1]
    if miss:
        print(f"[diag] aviso: {len(miss)} tensores sin cargar, ej. {miss[:4]}")
    return cfg, loader, model


@pt.no_grad()
def main(args):
    dev = pt.device(args.device)
    cfg, loader, model = build(args)
    model = model.to(dev).eval()
    agg = model.m.aggregat
    cb = agg.vq.codebook
    W = cb.templat.weight.detach().float()  # shape m c
    m = W.size(0)

    # eval queries the codebook once with q_mid
    cap = {}
    orig_fwd = cb.forward

    def hooked(encode):
        quant, zidx = orig_fwd(encode)
        cap["q_mid"] = encode.detach().float()
        cap["zidx"] = zidx.detach()
        return quant, zidx

    cb.forward = hooked

    res = cfg.resolut0[0]
    use_mid, use_q, use_kept, use_area = Counter(), Counter(), Counter(), Counter()
    per_img = {"uniq_mid": [], "kept": [], "area": [], "cos_mid": [], "cos_q": []}
    norms_mid, norms_q, d_mid = [], [], []
    min_d_mid = pt.full((m,), float("inf"), device=dev)
    min_d_q = pt.full((m,), float("inf"), device=dev)
    W = W.to(dev)
    n_img = 0

    for batch in loader:
        batch = {k: v.to(dev) for k, v in batch.items()}
        with pt.autocast(dev.type, enabled=dev.type == "cuda"):
            out = model(batch)

        q_mid = cap["q_mid"]  # shape b n c
        zmid = cap["zidx"].reshape(q_mid.shape[:2])
        q = out["slotz"].float()  # stage 2 output b n c
        fidx = out["idx"]  # minus one if removed by dedup
        b, n, c = q.shape

        dq = pt.cdist(q.reshape(-1, c), W)  # shape bn m
        zq = dq.argmin(1).reshape(b, n)
        dm = pt.cdist(q_mid.reshape(-1, c), W)
        min_d_mid = pt.minimum(min_d_mid, dm.min(0).values)
        min_d_q = pt.minimum(min_d_q, dq.min(0).values)
        d_mid += dm.gather(1, zmid.reshape(-1, 1)).squeeze(1).tolist()
        norms_mid += q_mid.norm(dim=-1).flatten().tolist()
        norms_q += q.norm(dim=-1).flatten().tolist()

        att = ptnf.interpolate(out["attent2"].float(), size=(res, res), mode="bilinear")
        seg = att.argmax(1)

        for i in range(b):
            zm, zqi, fi = zmid[i].tolist(), zq[i].tolist(), fidx[i].tolist()
            use_mid.update(zm)
            use_q.update(zqi)
            kept = [p for p in fi if p >= 0]
            use_kept.update(kept)
            area = [fi[j] for j in range(n) if fi[j] >= 0 and int((seg[i] == j).sum()) >= args.min_area]
            use_area.update(area)
            per_img["uniq_mid"].append(len(set(zm)))
            per_img["kept"].append(len(kept))
            per_img["area"].append(len(area))
            # mean cosine similarity between slots
            for key, x in (("cos_mid", q_mid[i]), ("cos_q", q[i])):
                xn = ptnf.normalize(x, dim=-1)
                s = xn @ xn.t()
                per_img[key].append(float((s.sum() - n) / (n * (n - 1))))

        n_img += b
        print(f"\r{n_img} imagenes", end="", flush=True)
        if args.max_images and n_img >= args.max_images:
            break
    print()

    def perplexity(cnt):
        p = np.array(list(cnt.values()), dtype=float)
        p /= p.sum()
        return float(np.exp(-(p * np.log(p)).sum()))

    set_mid, set_q = set(use_mid), set(use_q)
    used = pt.zeros(m, dtype=pt.bool, device=dev)
    used[list(set_mid)] = True
    wn = W.norm(dim=-1)

    rep = {
        "imagenes": n_img,
        "prototipos_unicos": {
            "q_mid (lookup real)": len(set_mid),
            "q (lo que ve replace)": len(set_q),
            "tras dedup (idx>=0)": len(use_kept),
            "tras filtro min_area (visualizador)": len(use_area),
            "interseccion q_mid y q": len(set_mid & set_q),
            "solo en q": len(set_q - set_mid),
        },
        "perplejidad": {"q_mid": perplexity(use_mid), "q": perplexity(use_q)},
        "top10_q_mid": use_mid.most_common(10),
        "top10_q": use_q.most_common(10),
        "por_imagen_media": {k: float(np.mean(v)) for k, v in per_img.items()},
        "normas": {
            "q_mid mediana": float(np.median(norms_mid)),
            "q mediana": float(np.median(norms_q)),
            "dist q_mid->su prototipo mediana": float(np.median(d_mid)),
            "proto usados mediana": float(wn[used].median()) if used.any() else None,
            "proto no usados mediana": float(wn[~used].median()) if (~used).any() else None,
        },
        "dist_minima_de_cada_prototipo": {
            "no usados -> q_mid (mediana)": float(min_d_mid[~used].median()) if (~used).any() else None,
            "no usados -> q (mediana)": float(min_d_q[~used].median()) if (~used).any() else None,
            "usados -> q_mid (mediana)": float(min_d_mid[used].median()) if used.any() else None,
        },
    }

    print(json.dumps(rep, indent=2, ensure_ascii=True))
    out = Path(args.out)
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=True))
    print(f"guardado en {out}")


def parse_args():
    p = ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--cfg_file", type=str, required=True)
    p.add_argument("--ckpt_file", type=str, required=True)
    p.add_argument("--grad", action="store_true", help="checkpoint de train_grad_metaslot.py")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_images", type=int, default=1000)
    p.add_argument("--min_area", type=int, default=256)
    p.add_argument("--device", type=str, default="cuda" if pt.cuda.is_available() else "cpu")
    p.add_argument("--out", type=str, default="diag_codebook.json")
    return p.parse_args()


if __name__ == "__main__":
    pt._dynamo.config.suppress_errors = True
    main(parse_args())
