"""
Train a model with MetaSlot

Single run
    python train.py --cfg_file ./Config/config-metaslot/dinosaur_rvoc_short.py 
    --data_dir ./data --save_dir save

Several seeds
    for s in 43 44 45; do
    python train.py --cfg_file ./Config/config-metaslot/dinosaur_rvoc_short.py 
      --data_dir ./data --save_dir save --seed $s; 
    done
"""
from argparse import ArgumentParser
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch as pt
import tqdm

from object_centric_bench.datum import DataLoader
from object_centric_bench.learn import MetricWrap
from object_centric_bench.model import ModelWrap
from object_centric_bench.utils import Config, build_from_config
# import torch._dynamo
# torch._dynamo.config.capture_scalar_outputs = True
pt.use_deterministic_algorithms(False)


def train_epoch(pack):
    t0 = time.time()
    pack.model.train()
    [_.before_epoch(**pack) for _ in pack.callback_t]

    for batch in tqdm.tqdm(pack.dataset_t):
        if pack.step_count + 1 > pack.total_step:
            break
        pack.batch = {k: v.cuda() for k, v in batch.items()}

        [_.before_step(**pack) for _ in pack.callback_t]

        with pt.autocast("cuda", enabled=True):
            pack.output = pack.model(pack.batch)
            [_.after_forward(**pack) for _ in pack.callback_t]
            pack.loss = pack.loss_fn(**pack)
            # pack.loss["vq_loss"] = pack.output.vq_loss
            # pack.loss["commitment_loss"] = 50 * pack.output.commitment_loss
        pack.metric = pack.metric_fn_t(**pack)  # in autocast may cause inf
        pack.metric.update(pop_cb_stats(pack.model))

        pack.optimiz.zero_grad()
        pack.optimiz.gscale.scale(sum(pack.loss.values())).backward()
        if pack.optimiz.gclip is not None:
            pack.optimiz.gscale.unscale_(pack.optimiz)
            pack.optimiz.gclip(pack.model.parameters())
        pack.optimiz.gscale.step(pack.optimiz)
        pack.optimiz.gscale.update()

        [_.after_step(**pack) for _ in pack.callback_t]

        pack.step_count += 1

    [_.after_epoch(**pack) for _ in pack.callback_t]

    # batches per second（每秒批次数）
    print("b/s:", len(pack.dataset_t) / (time.time() - t0))


@pt.no_grad()
def val_epoch(pack):
    pack.model.eval()
    [_.before_epoch(**pack) for _ in pack.callback_v]

    for batch in pack.dataset_v:
        pack.batch = {k: v.cuda() for k, v in batch.items()}

        [_.before_step(**pack) for _ in pack.callback_v]

        with pt.autocast("cuda", enabled=True):
            pack.output = pack.model(pack.batch)
            [_.after_forward(**pack) for _ in pack.callback_v]
            pack.loss = pack.loss_fn(**pack)
        pack.metric = pack.metric_fn_v(**pack)  # in autocast may cause inf
        pack.metric.update(pop_cb_stats(pack.model))

        [_.after_step(**pack) for _ in pack.callback_v]

    [_.after_epoch(**pack) for _ in pack.callback_v]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    pt.manual_seed(seed)


def instrument_codebook(model):
    """log cb_used and slots_kept without editing library files"""
    agg = getattr(getattr(model, "m", None), "aggregat", None)
    if agg is None or not hasattr(agg, "vq") or hasattr(agg, "_cb_stats"):
        return
    cb = agg.vq.codebook
    cb_forward = cb.forward
    agg_forward = agg.forward
    dedup = agg.from_slots_get_initial_slots

    def cb_hook(encode):
        quant, zidx = cb_forward(encode)
        cap = getattr(agg, "_cb_capture", None)
        # first query is stage 1
        # second is ignored
        if cap is not None and cap["zidx"] is None:
            cap["zidx"] = zidx.detach()
        return quant, zidx

    def dedup_hook(slots, indices):
        slots, smask = dedup(slots, indices)
        cap = getattr(agg, "_cb_capture", None)
        if cap is not None:
            cap["smask"] = smask.detach()
        return slots, smask

    def agg_hook(*args, **kwargs):
        agg._cb_capture = {"zidx": None, "smask": None}
        try:
            out = agg_forward(*args, **kwargs)
            cap = agg._cb_capture
            with pt.no_grad():
                zidx, smask = cap["zidx"], cap["smask"]
                if zidx is not None:
                    n = zidx.shape[-1]
                    kept = n if smask is None else float(smask.float().sum(1).mean())
                    agg._cb_stats_base = {
                        "cb_used": pt.tensor(float(pt.unique(zidx).numel())),
                        "slots_kept": pt.tensor(float(kept)),
                    }
        finally:
            agg._cb_capture = None
        return out

    cb.forward = cb_hook
    agg.from_slots_get_initial_slots = dedup_hook
    agg.forward = agg_hook
    print("[train] codebook instrumentado: se registran cb_used y slots_kept")


def pop_cb_stats(model):
    """stats from last forward"""
    agg = getattr(getattr(model, "m", None), "aggregat", None)
    stats = getattr(agg, "_cb_stats_base", None) if agg is not None else None
    if not stats:
        return {}
    agg._cb_stats_base = None
    return stats


def main(args):
    pack = Config({})
    print(args)

    cfg_file = Path(args.cfg_file)
    data_path = Path(args.data_dir)
    ckpt_file = Path(args.ckpt_file) if args.ckpt_file else None

    assert cfg_file.name.endswith(".py")
    print("cfg_file: ", cfg_file)
    assert cfg_file.is_file()
    cfg_name = cfg_file.name.split(".")[0]
    cfg = Config.fromfile(args.cfg_file)

    save_path = Path(args.save_dir) / cfg_name / str(args.seed)
    save_path.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.cfg_file, save_path.parent)

    set_seed(args.seed)  # for reproducibility
    pt.backends.cudnn.benchmark = False  # XXX True: faster but stochastic
    pt.backends.cudnn.deterministic = True  # for cuda devices
    pt.use_deterministic_algorithms(True, warn_only=True)  # for all devices

    ## datum init

    work_init_fn = lambda _: set_seed(args.seed)  # for reproducibility
    rng = pt.Generator()
    rng.manual_seed(args.seed)

    cfg.dataset_t.base_dir = cfg.dataset_v.base_dir = data_path
    print("cfg.dataset_t: ", cfg.dataset_t)
    dataset_t = build_from_config(cfg.dataset_t)
    print("data_path:", dataset_t)
    dataload_t = DataLoader(
        dataset_t,
        cfg.batch_size_t,  # TODO XXX TODO XXX TODO XXX TODO XXX // 2
        shuffle=True,
        num_workers=cfg.num_work,
        collate_fn=build_from_config(cfg.collate_fn_t),
        pin_memory=True,
        worker_init_fn=work_init_fn,
        generator=rng,
    )
    dataset_v = build_from_config(cfg.dataset_v)
    dataload_v = DataLoader(
        dataset_v,
        cfg.batch_size_v,
        shuffle=False,
        num_workers=cfg.num_work,
        collate_fn=build_from_config(cfg.collate_fn_v),
        pin_memory=True,
        worker_init_fn=work_init_fn,
        generator=rng,
    )

    ## model init

    model = build_from_config(cfg.model)
    print(model)
    model = ModelWrap(model, cfg.model_imap, cfg.model_omap)

    if ckpt_file:
        model.load(ckpt_file, cfg.ckpt_map)
    if cfg.freez:
        model.freez(cfg.freez)

    instrument_codebook(model)
    model = model.cuda()
    # model.compile()

    ## learn init

    if cfg.param_groups:
        cfg.optimiz.params = model.group_params(**cfg.param_groups)
    else:
        cfg.optimiz.params = model.parameters()
    optimiz = build_from_config(cfg.optimiz)
    optimiz.gscale = build_from_config(cfg.gscale)
    optimiz.gclip = build_from_config(cfg.gclip)

    loss_fn = MetricWrap(**build_from_config(cfg.loss_fn))
    metric_fn_t = MetricWrap(detach=True, **build_from_config(cfg.metric_fn_t))
    metric_fn_v = MetricWrap(detach=True, **build_from_config(cfg.metric_fn_v))
    # loss_fn.compile()  # TODO lose some ops ???
    # metric_fn.compile()

    for cb in cfg.callback_t + cfg.callback_v:
        if cb.type == "AverageLog":
            cb.log_file = f"{save_path}.txt"
        elif cb.type == "SaveModel":
            cb.save_dir = save_path
    callback_t = build_from_config(cfg.callback_t)
    callback_v = build_from_config(cfg.callback_v)

    ## train loop

    pack.dataset_t = dataload_t
    pack.dataset_v = dataload_v
    pack.model = model
    pack.optimiz = optimiz
    pack.loss_fn = loss_fn
    pack.metric_fn_t = metric_fn_t
    pack.metric_fn_v = metric_fn_v
    pack.callback_t = callback_t
    pack.callback_v = callback_v
    pack.total_step = cfg.total_step
    pack.val_interval = cfg.val_interval

    epoch_count = 0
    epoch_count_v = 0
    pack.step_count = 0
    [_.before_train(**pack) for _ in pack.callback_t]

    while pack.step_count < pack.total_step:
        pack.epoch = epoch_count
        pt.cuda.empty_cache()
        train_epoch(pack)

        flag1 = pack.step_count >= (epoch_count_v + 1) * pack.val_interval
        flag2 = pack.step_count >= pack.total_step
        if flag1 or flag2:
            pt.cuda.empty_cache()
            with pt.inference_mode(True):
                val_epoch(pack)
            epoch_count_v += 1

        epoch_count += 1

    assert pack.step_count == pack.total_step
    [_.after_train(**pack) for _ in pack.callback_t]


def parse_args():
    parser = ArgumentParser()
    parser.add_argument(
        "--seed",
        type=int,
        default=42,  # TODO XXX
        # default=np.random.randint(2**32),
    )
    parser.add_argument(
        "--cfg_file",
        type=str,
        # default="config-spot/spot_r-coco.py",
        default="config-spot/spot_r_distill-coco.py",
    )
    parser.add_argument(
        "--data_dir", type=str, default="/media/GeneralZ/Storage/Static/datasets"
    )
    parser.add_argument("--save_dir", type=str, default="save")
    parser.add_argument(
        "--ckpt_file",
        type=str,
        # default="archive-initq/initq_dinosaur_r-coco-encode-twoway-regulariz/best.pth",
    )
    return parser.parse_args()


if __name__ == "__main__":
    # with pt.autograd.detect_anomaly(True):  # detect NaN
    pt._dynamo.config.suppress_errors = True  # TODO XXX one_hot, interplolate
    main(parse_args())