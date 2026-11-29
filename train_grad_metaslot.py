"""
MetaSlot training with a differentiable codebook

Straight through Gumbel softmax lookup
Separate refinement weights
Dedup keeps the closest slot
EMA prototype update
NaN guard
Commitment loss and normalized logits
Library files are not modified

Usage
    python train_grad_metaslot.py 
        --cfg_file ./Config/config-metaslot/dinosaur_r-voc.py 
        --data_dir ./data 
        --save_dir save_grad                 # differs from baseline

Warm start from baseline
    python train_grad_metaslot.py ... 
        --ckpt_file save/dinosaur_r-voc/42/0543.pth

Old assignment rules
    python train_grad_metaslot.py ... --dedup_mode first --cb_ema 0

Restart after NaN
    python train_grad_metaslot.py ... --cb_ema 0 --nan_guard raise

STE only
    python train_grad_metaslot.py --cfg_file ./Config/config-metaslot/dinosaur_rvoc_short.py 
    --data_dir ./data --save_dir save_ste_only 
    --no_separate_refine --commit_beta 0 --cb_ema 0 --dedup_mode first --gumbel_tau 0.3

STE with EMA
    python train_grad_metaslot.py --cfg_file ./Config/config-metaslot/dinosaur_r-voc.py 
    --data_dir ./data --save_dir save_ste_ema005 
    --no_separate_refine --commit_beta 0 --cb_ema 0.05 --dedup_mode first --gumbel_tau 0.3

Several seeds
    for s in 44 45; do
    python train_grad_metaslot.py --cfg_file ./Config/config-metaslot/dinosaur_rvoc_short.py 
      --data_dir ./data --save_dir save_ste_ema005 --seed $s 
      --no_separate_refine --commit_beta 0 --cb_ema 0.05 --dedup_mode first --gumbel_tau 0.3;
    done
"""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch as pt
import torch.nn as nn

import train as base_train
from object_centric_bench.model.basic import ModelWrap
from object_centric_bench.model.metaslot import Codebook, MetaSlot
from object_centric_bench.utils import MODULE_DICT


# architecture change
class _RefineBlock(nn.Module):
    """query side weights for stage 2"""

    def __init__(self, src: MetaSlot):
        super().__init__()
        self.norm1q = deepcopy(src.norm1q)
        self.proj_q = deepcopy(src.proj_q)
        self.rnn = deepcopy(src.rnn)
        self.norm2 = deepcopy(src.norm2)
        self.ffn = deepcopy(src.ffn)

    def load_from(self, src: MetaSlot):
        self.norm1q.load_state_dict(src.norm1q.state_dict())
        self.proj_q.load_state_dict(src.proj_q.state_dict())
        self.rnn.load_state_dict(src.rnn.state_dict())
        self.norm2.load_state_dict(src.norm2.state_dict())
        self.ffn.load_state_dict(src.ffn.state_dict())


class MetaSlotGrad(MetaSlot):
    """MetaSlot with differentiable codebook"""

    def __init__(
        self,
        *args,
        gumbel_tau: float = 1.0,
        separate_refine: bool = True,
        grad_proto: bool = False,
        dedup_mode: str = "closest",
        cb_ema: float = 0.05,
        cb_gamma: float = 2.0,
        cb_clip: float = 3.0,
        nan_guard: str = "raise",
        cb_source: str = "mid",
        commit_beta: float = 0.25,
        logit_norm: str = "std",
        hard_sample: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert dedup_mode in ("closest", "first"), dedup_mode
        assert nan_guard in ("raise", "skip", "off"), nan_guard
        assert cb_source in ("mid", "q"), cb_source
        assert logit_norm in ("none", "dim", "std"), logit_norm
        self.hard_sample = bool(hard_sample)
        self._cb_stats = None
        self.cb_source = str(cb_source)
        self.commit_beta = float(commit_beta)
        self.logit_norm = str(logit_norm)
        self._commit_loss = None
        self.gumbel_tau = float(gumbel_tau)
        self.separate_refine = bool(separate_refine)
        self.grad_proto = bool(grad_proto)
        self.dedup_mode = str(dedup_mode)
        self.cb_ema = float(cb_ema)
        self.cb_gamma = float(cb_gamma)
        self.cb_clip = float(cb_clip)
        self.nan_guard = str(nan_guard)
        self._fwd_count = 0
        self._nan_events = 0
        self._nan_skips = 0
        self._nan_update_skips = 0
        self._cb_clipped = 0
        self.refine = _RefineBlock(self) if self.separate_refine else None

    # helpers

    def _check_finite(self, name, tensor):
        """stop on non finite activations"""
        if self.nan_guard == "off":
            return True
        if bool(pt.isfinite(tensor).all()):
            return True

        self._nan_events += 1
        flat = tensor.detach().float()
        n_nan = int(pt.isnan(flat).sum())
        n_inf = int(pt.isinf(flat).sum())
        max_abs = float(flat.nan_to_num(0.0).abs().max())
        msg = (
            f"[MetaSlotGrad] non-finite values in {name} at forward "
            f"#{self._fwd_count}: nan={n_nan} inf={n_inf} max|x|={max_abs:.4g} "
            f"shape={tuple(tensor.shape)}"
        )
        if self.nan_guard == "raise":
            raise RuntimeError(msg)
        self._nan_skips += 1
        if self._nan_skips <= 5 or self._nan_skips % 100 == 0:
            print(msg + " -> codebook update skipped (--nan_guard skip)")
        return False

    def sync_refine_from_stage1(self):
        if self.refine is not None:
            self.refine.load_from(self)

    def _initial_slots(self, slots, indices, dist=None):
        """stage 2 init and dedup"""
        if self.dedup_mode == "first" or dist is None:
            return MetaSlot.from_slots_get_initial_slots(self, slots, indices)

        if indices.dim() == 3:
            indices = indices.squeeze(-1)

        smask = pt.ones_like(indices, dtype=pt.bool)
        # CPU lists avoid repeated syncs
        idx_list = indices.detach().cpu().tolist()
        score_list = (-dist).detach().float().cpu().tolist()  # higher is closer

        for b in range(len(idx_list)):
            best = {}
            for i, m in enumerate(idx_list[b]):
                s = score_list[b][i]
                if m not in best or s > best[m][0]:
                    best[m] = (s, i)
            for i, m in enumerate(idx_list[b]):
                if best[m][1] != i:
                    slots[b, i] = 0
                    smask[b, i] = False

        return slots, smask

    def _update_codebook_weighted(self, encode, zidx, probs, smask=None):
        """weighted prototype update"""
        lr = float(self.cb_ema)
        if lr <= 0 or probs is None:
            return

        cb = self.vq.codebook
        weight = cb.templat.weight
        b, n, c = encode.shape
        m = weight.size(0)

        enc = encode.detach().reshape(-1, c).to(
            device=weight.device, dtype=weight.dtype
        )
        p = probs.detach().reshape(-1, m).to(
            device=weight.device, dtype=weight.dtype
        )

        # never write bad values to codebook
        if not bool(pt.isfinite(enc).all()) or not bool(pt.isfinite(p).all()):
            return
        if not bool(pt.isfinite(weight).all()):
            if not getattr(self, "_cb_bad_reported", False):
                self._cb_bad_reported = True
                print(
                    "[MetaSlotGrad] codebook already has non-finite rows; "
                    "skipping the weighted update (further messages suppressed)"
                )
            return

        idx = zidx.detach().reshape(-1).to(weight.device)
        if smask is None:
            keep = pt.ones(b * n, dtype=pt.bool, device=weight.device)
        else:
            keep = smask.detach().reshape(-1).to(weight.device)

        # probability of the chosen prototype
        w = p.gather(1, idx[:, None]).squeeze(1).clamp_min(0)
        w = w.pow(self.cb_gamma) * keep.to(w.dtype)

        num = pt.zeros(m, c, dtype=weight.dtype, device=weight.device)
        den = pt.zeros(m, dtype=weight.dtype, device=weight.device)
        num.index_add_(0, idx, enc * w[:, None])
        den.index_add_(0, idx, w)

        valid = den > 0
        if not bool(valid.any()):
            return

        centroid = num[valid] / den[valid, None]

        # bound EMA target by typical slot norm
        if self.cb_clip > 0:
            limit = self.cb_clip * enc.norm(dim=-1).median()
            cnorm = centroid.norm(dim=-1, keepdim=True)
            scale = (limit / cnorm.clamp_min(1e-6)).clamp(max=1.0)
            self._cb_clipped += int((scale < 1).sum())
            centroid = centroid * scale

        new = weight.data[valid] * (1 - lr) + centroid.to(weight.dtype) * lr

        # bound the written rows too
        if self.cb_clip > 0:
            nrm = new.norm(dim=-1, keepdim=True)
            new = new * (limit / nrm.clamp_min(1e-6)).clamp(max=1.0)

        # write data directly like replace does
        weight.data[valid] = new

    def _logits(self, encode, weight):
        """match logits in fp32"""
        # fp32 to avoid overflow
        with pt.autocast(device_type=encode.device.type, enabled=False):
            encode = encode.float()
            weight = weight.float()
            dist = (
                encode.pow(2).sum(-1, keepdim=True)
                - 2 * encode @ weight.t()
                + weight.pow(2).sum(-1, keepdim=True).t()
            )
            if self.logit_norm == "none":
                return -dist
            if self.logit_norm == "dim":
                return -dist / encode.size(-1)
            # standardize per slot without gradient
            d0 = dist.detach().min(-1, keepdim=True).values
            scale = dist.detach().std(-1, keepdim=True).clamp_min(1e-6)
            return -(dist - d0) / scale

    def _step(self, block, q, k, v, smask=None):
        """MetaSlot step with swappable weights"""
        b, n, c = q.shape
        x = q
        q = block.norm1q(q)
        q = block.proj_q(q)
        u, a = self.inverted_scaled_dot_product_attention(q, k, v, smask)
        y = block.rnn(u.flatten(0, 1), x.flatten(0, 1)).view(b, n, -1)
        z = block.norm2(y)
        q = y + block.ffn(z)
        return q, a

    def _quantize(self, encode):
        """codebook lookup with straight through gradient"""
        cb = self.vq.codebook
        weight = cb.templat.weight

        if not self.training:  # inference uses the exact hard path
            quant, zidx = cb(encode)
            dist = (encode.detach() - quant.detach()).pow(2).sum(-1)
            return quant, zidx, dist, None

        # deterministic softmax in fp32
        with pt.no_grad():
            probs = self._logits(
                encode.detach().float(), weight.detach().float()
            ).softmax(-1)

        w = weight if self.grad_proto else weight.detach()
        logits = self._logits(encode, w)
        if self.gumbel_tau > 0:
            zsoft = nn.functional.gumbel_softmax(
                logits, tau=self.gumbel_tau, hard=self.hard_sample, dim=-1
            )
        else:
            zsoft = logits.softmax(-1)
        if self.hard_sample:
            zidx = zsoft.argmax(-1)
        else:
            # forward picks nearest prototype
            zidx = logits.detach().argmax(-1)
        # soft probability of chosen prototype
        # only for logging
        with pt.no_grad():
            tau = self.gumbel_tau if self.gumbel_tau > 0 else 1.0
            self._p_hard = (
                (logits.detach() / tau).softmax(-1).gather(-1, zidx[..., None]).mean()
            )
        soft = zsoft.to(w.dtype) @ w
        hard = cb.select(zidx)
        quant = soft + (hard - soft).detach()

        dist = (encode.detach() - quant.detach()).pow(2).sum(-1)
        return quant, zidx, dist, probs

    # forward copied from MetaSlot

    def forward(self, input, query, smask=None, num_iter=None):
        self._fwd_count += 1
        self_num_iter = num_iter or self.num_iter
        kv = self.norm1kv(input)
        if self.if_noise is False:
            k = self.proj_k(kv)
            v = self.proj_v(kv)

        refine = self.refine if self.refine is not None else self

        # stage 1 slot attention
        q_d = query.detach()

        for i in range(self_num_iter):
            if self.if_noise:
                k, v = self.noisy(kv, i, self_num_iter)
            q_d, a = self._step(self, q_d, k, v, smask)

        # differentiable codebook
        q_mid = q_d  # stage 1 slots
        q_vq, zidx, dist, probs = self._quantize(q_mid)

        # commitment anchors q_mid to codebook
        if self.commit_beta > 0:
            target = self.vq.codebook.select(zidx).detach()
            self._commit_loss = self.commit_beta * nn.functional.mse_loss(
                q_mid.float(), target.float()
            )
        else:
            self._commit_loss = None

        # check before writing anything
        book_ok = self._check_finite("stage-1 slots (q_mid)", q_mid)
        if book_ok:
            book_ok = self._check_finite("quantized slots (q_vq)", q_vq)
        if book_ok and probs is not None:
            book_ok = self._check_finite("codebook probs", probs)

        if self.training:
            self.clust_prob = pt.clamp(self.clust_prob * 1.001, max=1)
            if np.random.random() > self.clust_prob or self.if_mask is False:
                smask = None
                if self.if_proto:
                    q_d = q_vq
            else:
                if self.if_proto:
                    # clone since helper writes in place
                    q_d, smask = self._initial_slots(q_vq.clone(), zidx, dist)
                else:
                    q_d, smask = self._initial_slots(q_d.clone(), zidx, dist)
        else:
            if self.if_proto:
                q_d, smask = self._initial_slots(q_vq.clone(), zidx, dist)
            else:
                q_d, smask = self._initial_slots(q_d.clone(), zidx, dist)

        # codebook usage for logging
        with pt.no_grad():
            kept = (
                float(q_d.size(1)) if smask is None
                else float(smask.float().sum(1).mean())
            )
            self._cb_stats = {
                "cb_used": pt.tensor(float(pt.unique(zidx).numel())),
                "slots_kept": pt.tensor(kept),
            }
            if self.training:
                self._cb_stats["p_hard"] = self._p_hard.float().cpu()

        # stage 2 refinement
        for i in range(self_num_iter):
            if self.if_noise:
                k, v = self.noisy(kv, i, self_num_iter)

            if i + 1 == self_num_iter:
                q = q_d + query - query.detach()
                q, a = self._step(refine, q, k, v, smask)
            else:
                q_d, a = self._step(refine, q_d, k, v, smask)

        if self.training:
            # bad values written here are permanent
            q_ok = book_ok and self._check_finite("stage-2 slots (q)", q)
            if q_ok:
                self._update_codebook_weighted(q_mid, zidx, probs, smask)
                src = q_mid if self.cb_source == "mid" else q
                self.vq.update_codebook(src.detach(), smask=smask)
            else:
                self._nan_update_skips += 1
                if self._nan_update_skips <= 5 or self._nan_update_skips % 100 == 0:
                    print(
                        "[MetaSlotGrad] warning: codebook/EMA update skipped "
                        f"({self._nan_update_skips} skipped forwards)"
                    )

        if self.if_downstream:
            if smask is None:
                smask = pt.ones(q.size(0), q.size(1), dtype=pt.bool, device=q.device)

            fidx = zidx.clone()
            fidx[~smask] = -1

            return q, a, fidx

        return q, a


# runtime patches
_OVERRIDES = dict(
    gumbel_tau=1.0,
    separate_refine=True,
    grad_proto=False,
    dedup_mode="closest",
    cb_ema=0.05,
    cb_gamma=2.0,
    cb_clip=3.0,
    nan_guard="raise",
    cb_source="mid",
    commit_beta=0.25,
    logit_norm="std",
    hard_sample=False,
    allow_bad_ckpt=False,
)


def _swap_metaslot(cfg):
    """swap MetaSlot for MetaSlotGrad"""
    if isinstance(cfg, dict):
        if cfg.get("type") in ("MetaSlot", "MetaSlotGrad"):
            cfg["type"] = "MetaSlotGrad"
            cfg["gumbel_tau"] = _OVERRIDES["gumbel_tau"]
            cfg["separate_refine"] = _OVERRIDES["separate_refine"]
            cfg["grad_proto"] = _OVERRIDES["grad_proto"]
            cfg["dedup_mode"] = _OVERRIDES["dedup_mode"]
            cfg["cb_ema"] = _OVERRIDES["cb_ema"]
            cfg["cb_gamma"] = _OVERRIDES["cb_gamma"]
            cfg["cb_clip"] = _OVERRIDES["cb_clip"]
            cfg["nan_guard"] = _OVERRIDES["nan_guard"]
            cfg["cb_source"] = _OVERRIDES["cb_source"]
            cfg["commit_beta"] = _OVERRIDES["commit_beta"]
            cfg["logit_norm"] = _OVERRIDES["logit_norm"]
            cfg["hard_sample"] = _OVERRIDES["hard_sample"]
        for value in list(cfg.values()):  # copy since keys may be added
            _swap_metaslot(value)
    elif isinstance(cfg, (list, tuple)):
        for value in cfg:
            _swap_metaslot(value)
    return cfg


# shared helpers
def _read_flag_file(ckpt_file):
    """read saved grad flags"""
    if ckpt_file is None:
        return {}
    path = Path(ckpt_file).parent / "_grad_metaslot.txt"
    if not path.is_file():
        return {}
    flags = {}
    for line in path.read_text().splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        flags[key.strip()] = value.strip()
    return flags


def _ckpt_has_refine(ckpt_file):
    """check for refine weights"""
    if ckpt_file is None:
        return None
    try:
        state = pt.load(ckpt_file, map_location="cpu", weights_only=True)
    except Exception:
        try:
            state = pt.load(ckpt_file, map_location="cpu", weights_only=False)
        except Exception:
            return None
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        return None
    return any(str(k).startswith("m.aggregat.refine.") for k in state)


def setup_grad_metaslot(
    cfg, ckpt_file=None, dedup_mode=None, separate_refine=None
):
    """configure MetaSlotGrad for inference"""
    MODULE_DICT["MetaSlotGrad"] = MetaSlotGrad

    flags = _read_flag_file(ckpt_file)

    if dedup_mode is None:
        dedup_mode = flags.get("dedup_mode", "closest")
    dedup_mode = str(dedup_mode).lower()
    assert dedup_mode in ("closest", "first"), dedup_mode

    if separate_refine is None:
        if "separate_refine" in flags:
            separate_refine = flags["separate_refine"].lower() in (
                "true",
                "1",
                "yes",
            )
        else:
            has_refine = _ckpt_has_refine(ckpt_file)
            separate_refine = True if has_refine is None else has_refine

    _OVERRIDES.update(
        separate_refine=bool(separate_refine),
        dedup_mode=dedup_mode,
    )
    _swap_metaslot(cfg)

    source = "flags file" if flags else "defaults"
    where = Path(ckpt_file).parent if ckpt_file else "n/a"
    print(
        "[MetaSlotGrad] visualization build: "
        f"dedup_mode={dedup_mode}, separate_refine={bool(separate_refine)} "
        f"({source}: {where})"
    )
    return cfg


def _patched_load(self, ckpt_file, ckpt_map=None, verbose=True):
    """partial load with shape check"""
    try:
        state = pt.load(ckpt_file, map_location="cpu", weights_only=True)
    except Exception:
        state = pt.load(ckpt_file, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]

    current = self.state_dict()
    keep, skipped = {}, []
    for key, value in state.items():
        if not pt.is_tensor(value):
            continue
        if key not in current:
            continue
        if current[key].shape != value.shape:
            skipped.append(f"{key}: {tuple(value.shape)} -> {tuple(current[key].shape)}")
            continue
        keep[key] = value

    # a poisoned codebook cannot recover
    bad = [
        k
        for k, v in keep.items()
        if v.is_floating_point() and not bool(pt.isfinite(v).all())
    ]
    if bad:
        msg = (
            f"[MetaSlotGrad] checkpoint ``{ckpt_file}`` contains "
            f"{len(bad)} non-finite tensor(s): {bad[:5]}"
            f"{' ...' if len(bad) > 5 else ''}"
        )
        if not _OVERRIDES.get("allow_bad_ckpt", False):
            raise SystemExit(
                msg + "\nrefusing to warm start from a poisoned checkpoint; "
                "pass --allow_bad_ckpt to override"
            )
        print(msg + " -> continuing anyway (--allow_bad_ckpt)")

    self.load_state_dict(keep, strict=False)
    missing = [k for k in current if k not in keep and current[k].numel() > 1]

    print(
        f"[MetaSlotGrad] warm start ``{ckpt_file}``: "
        f"{len(keep)} tensors loaded, {len(missing)} left at init"
    )
    if ckpt_map:
        print("[MetaSlotGrad] non-empty ckpt_map ignored; names are matched directly")
    for line in skipped[:10]:
        print(f"  skipped {line}")
    if len(skipped) > 10:
        print(f"  ... {len(skipped) - 10} more skipped")
    if missing and verbose:
        print(f"  not in checkpoint: {missing[:8]}{' ...' if len(missing) > 8 else ''}")

    # init refine block from stage 1
    aggregat = getattr(getattr(self, "m", None), "aggregat", None)
    if aggregat is not None and getattr(aggregat, "refine", None) is not None:
        if not any(k.startswith("m.aggregat.refine.") for k in keep):
            aggregat.sync_refine_from_stage1()
            print("[MetaSlotGrad] refine block copied from stage-1 weights (warm start)")


class _MetricWrapCommit(base_train.MetricWrap):
    """add commitment loss to metrics"""

    def _forward(self, **pack):
        metrics = super()._forward(**pack)
        if not self.detach:
            model = pack.get("model")
            agg = getattr(getattr(model, "m", None), "aggregat", None)
            commit = getattr(agg, "_commit_loss", None)
            if commit is not None:
                metrics["commit"] = commit
                agg._commit_loss = None  # consumed once per forward
        else:
            model = pack.get("model")
            agg = getattr(getattr(model, "m", None), "aggregat", None)
            stats = getattr(agg, "_cb_stats", None)
            if stats:
                metrics.update(stats)
                agg._cb_stats = None
        return metrics


def install_patches():
    """apply patches before training"""
    MODULE_DICT["MetaSlotGrad"] = MetaSlotGrad
    base_train.MetricWrap = _MetricWrapCommit

    original_build = base_train.build_from_config

    def build_from_config(cfg):
        return original_build(_swap_metaslot(cfg))

    base_train.build_from_config = build_from_config
    ModelWrap.load = _patched_load


# cli
def parse_args():
    parser = ArgumentParser(description="MetaSlot + differentiable codebook (Gumbel-STE)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cfg_file",
        type=str,
        default="./Config/config-metaslot/dinosaur_r-voc.py",
    )
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument(
        "--save_dir",
        type=str,
        default="save_grad",
        help="default differs from ``save`` so the baseline run is not clobbered",
    )
    parser.add_argument(
        "--ckpt_file",
        type=str,
        default=None,
        help="optional partial warm start (shape-checked, refine.* may be absent)",
    )
    parser.add_argument(
        "--gumbel_tau",
        type=float,
        default=1.0,
        help="temperature of the Gumbel-softmax used for the STE",
    )
    parser.add_argument("--separate_refine", action="store_true", default=True)
    parser.add_argument(
        "--no_separate_refine",
        dest="separate_refine",
        action="store_false",
        help="ablation: stage 2 reuses stage-1 parameters",
    )
    parser.add_argument(
        "--grad_proto",
        action="store_true",
        default=False,
        help="also send gradient into the prototype embeddings (default off)",
    )
    parser.add_argument(
        "--dedup_mode",
        choices=["closest", "first"],
        default="closest",
        help="'closest': the slot nearest the prototype keeps it; "
        "'first': original lowest-index rule",
    )
    parser.add_argument(
        "--cb_ema",
        type=float,
        default=0.05,
        help="EMA rate of the weighted prototype update; 0 disables it",
    )
    parser.add_argument(
        "--cb_gamma",
        type=float,
        default=2.0,
        help="sharpening of the per-slot weights (higher -> closest dominates)",
    )
    parser.add_argument(
        "--cb_clip",
        type=float,
        default=3.0,
        help="bound the EMA target to this multiple of median(||q_mid||); "
        "0 disables the bound",
    )
    parser.add_argument(
        "--nan_guard",
        choices=["raise", "skip", "off"],
        default="raise",
        help="'raise': abort at the first non-finite slot (recommended); "
        "'skip': only skip the codebook/EMA writes; 'off': original behaviour",
    )
    parser.add_argument(
        "--cb_source",
        choices=["mid", "q"],
        default="mid",
        help="slots fed to VQ.update_codebook (buffer + replace): 'mid' = "
        "stage-1 slots, same as lookup/EMA; 'q' = stock (stage-2 slots)",
    )
    parser.add_argument(
        "--commit_beta",
        type=float,
        default=0.25,
        help="weight of the commitment loss mse(q_mid, sg(W[zidx])); 0 disables",
    )
    parser.add_argument(
        "--logit_norm",
        choices=["none", "dim", "std"],
        default="std",
        help="'std': logits standardized per slot (recommended); 'dim': "
        "-dist / embed_dim (collapses, kept for reproducibility); 'none': stock",
    )
    parser.add_argument(
        "--hard_sample",
        action="store_true",
        default=False,
        help="sample the hard index from the Gumbel-softmax instead of the "
        "nearest prototype (default off: forward == original lookup)",
    )
    parser.add_argument(
        "--allow_bad_ckpt",
        action="store_true",
        default=False,
        help="allow warm starting from a checkpoint that already contains "
        "NaN/Inf tensors (a poisoned codebook cannot be recovered)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    _OVERRIDES.update(
        gumbel_tau=args.gumbel_tau,
        separate_refine=args.separate_refine,
        grad_proto=args.grad_proto,
        dedup_mode=args.dedup_mode,
        cb_ema=args.cb_ema,
        cb_gamma=args.cb_gamma,
        cb_clip=args.cb_clip,
        nan_guard=args.nan_guard,
        cb_source=args.cb_source,
        commit_beta=args.commit_beta,
        logit_norm=args.logit_norm,
        hard_sample=args.hard_sample,
        allow_bad_ckpt=args.allow_bad_ckpt,
    )
    install_patches()

    cfg_name = Path(args.cfg_file).name.split(".")[0]
    run_dir = Path(args.save_dir) / cfg_name / str(args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "_grad_metaslot.txt").write_text(
        "runtime architecture overrides (train_grad_metaslot.py)\n"
        "aggregat: MetaSlot -> MetaSlotGrad\n"
        f"gumbel_tau     = {args.gumbel_tau}\n"
        f"separate_refine= {args.separate_refine}\n"
        f"grad_proto     = {args.grad_proto}\n"
        f"dedup_mode     = {args.dedup_mode}\n"
        f"cb_ema         = {args.cb_ema}\n"
        f"cb_gamma       = {args.cb_gamma}\n"
        f"cb_clip        = {args.cb_clip}\n"
        f"nan_guard      = {args.nan_guard}\n"
        f"cb_source      = {args.cb_source}\n"
        f"commit_beta    = {args.commit_beta}\n"
        f"logit_norm     = {args.logit_norm}\n"
        f"hard_sample    = {args.hard_sample}\n"
        f"warm_start     = {args.ckpt_file}\n"
    )

    print(
        "[MetaSlotGrad] differentiable codebook: Gumbel-STE "
        f"(tau={args.gumbel_tau}), separate_refine={args.separate_refine}, "
        f"grad_proto={args.grad_proto}"
    )
    print(
        "[MetaSlotGrad] assignment: dedup_mode="
        f"{args.dedup_mode}, cb_ema={args.cb_ema}, cb_gamma={args.cb_gamma}, "
        f"cb_clip={args.cb_clip}, nan_guard={args.nan_guard}"
    )
    print(
        f"[MetaSlotGrad] codebook: cb_source={args.cb_source}, "
        f"commit_beta={args.commit_beta}, logit_norm={args.logit_norm}, hard_sample={args.hard_sample}"
    )
    if Path(args.save_dir) == Path("save"):
        print(
            "[MetaSlotGrad] WARNING: --save_dir save is the baseline directory; "
            "use save_grad to keep both runs."
        )

    base_train.main(args)


if __name__ == "__main__":
    pt._dynamo.config.suppress_errors = True
    main()
