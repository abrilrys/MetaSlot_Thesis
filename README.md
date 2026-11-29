# MetaSlot with a Differentiable Codebook

Final project for the Deep Learning course (PCIC, UNAM). This repository builds on [MetaSlot](https://github.com/lhj-lhj/MetaSlot) (Liu et al., NeurIPS 2025) and adds a differentiable codebook lookup together with changes to deduplication, codebook updates and the second aggregation stage.

<p align="center">
  <img src="imgs/model.jpg" width="600">
</p>

---

## Background: MetaSlot

MetaSlot is an aggregation module for Object-Centric Learning that replaces Slot Attention. It works in two stages:

1. **Stage 1:** Slot Attention produces intermediate slots.
2. **Quantization and deduplication:** each slot is mapped to its nearest prototype in a codebook. Slots that share a prototype are treated as duplicates, and only the one with the lowest index is kept.
3. **Stage 2:** masked Slot Attention refines the remaining slots, with progressively weaker noise injection. It shares weights with stage 1.
4. **Codebook update:** prototypes are updated with the stage 2 slots.

In the original code, the nearest-prototype lookup is not differentiable and stage 1 is detached, so the reconstruction gradient never reaches the slots that are quantized.

---

## Implemented Changes

All changes live in `train_grad_metaslot.py`. They are applied at runtime by replacing `MetaSlot` with a subclass, `MetaSlotGrad`, so the library files in `object_centric_bench/` are not modified. Each change has its own command-line flag.

1. **Differentiable codebook lookup (Gumbel-softmax with straight-through estimator).** During training, the forward pass still uses the nearest prototype, so quantization is identical to the original. The backward pass sends the gradient through a Gumbel-softmax relaxation over the codebook, so it reaches the stage 1 slots. The temperature is fixed with `--gumbel_tau`. Prototypes do not receive gradient unless `--grad_proto` is set. At inference the exact hard lookup is used.
2. **Separate stage 2 weights.** Stage 2 gets its own copy of the query-side modules (`norm1q`, `proj_q`, `rnn`, `norm2`, `ffn`) instead of sharing them with stage 1.
3. **Closest-slot deduplication.** Among slots that share a prototype, the one closest to the prototype is kept instead of the one with the lowest index.
4. **Weighted EMA prototype update.** Each prototype moves toward the centroid of its assigned slots. Every slot is weighted by the probability of its chosen prototype raised to `--cb_gamma`. The update target is bounded to `--cb_clip` times the median slot norm.
5. **Commitment loss.** Optional `mse(q_mid, sg(W[zidx]))` term that pulls the stage 1 slots toward their prototypes.
6. **Logit normalization.** Distance logits can be standardized per slot before the softmax.

Every run writes its settings to `_grad_metaslot.txt` inside the run directory. The visualization scripts read this file to rebuild the same model.

### Flags of `train_grad_metaslot.py`

| Flag | Default | Description |
|---|---|---|
| `--gumbel_tau` | `1.0` | Gumbel-softmax temperature. `0` uses a plain softmax |
| `--hard_sample` | off | Sample the forward index from the Gumbel-softmax instead of taking the nearest prototype |
| `--grad_proto` | off | Also send gradient into the prototype embeddings |
| `--separate_refine` / `--no_separate_refine` | on | Separate stage 2 weights |
| `--dedup_mode` | `closest` | `closest`: keep the slot nearest to the prototype. `first`: original lowest-index rule |
| `--cb_ema` | `0.05` | Rate of the weighted EMA update. `0` disables it |
| `--cb_gamma` | `2.0` | Sharpening of the per-slot weights in the EMA update |
| `--cb_clip` | `3.0` | Bound on the EMA target, as a multiple of the median slot norm. `0` disables it |
| `--cb_source` | `mid` | Slots used for the buffer and dead-code replacement. `mid`: stage 1 slots. `q`: stage 2 slots, as in the original |
| `--commit_beta` | `0.25` | Weight of the commitment loss. `0` disables it |
| `--logit_norm` | `std` | `std`: standardize logits per slot. `dim`: divide by the embedding dimension. `none`: original logits |
| `--nan_guard` | `raise` | `raise`: stop at the first non-finite value. `skip`: only skip codebook writes. `off`: original behavior |
| `--ckpt_file` | none | Warm start from a checkpoint. Shapes are checked, and `refine.*` weights may be missing |
| `--allow_bad_ckpt` | off | Allow warm starting from a checkpoint that already contains NaN or Inf values |
| `--save_dir` | `save_grad` | Output directory. It defaults to a different folder than `train.py` so baseline runs are not overwritten |

---

## Repository Structure

```
ProyectoDL_MetaSlot/
│── object_centric_bench/                    # original library (unchanged)
│── Config/config-metaslot/
│    ├── dinosaur_r-voc.py                   # DINOSAUR + MetaSlot on VOC, 100k steps
│    └── dinosaur_rvoc_short.py              # same model, 15k steps, saves checkpoints from the start
│── train.py                                 # baseline training
│── train_grad_metaslot.py                   # training with the changes above
│── eval.py                                  # evaluation
│── plot_logs.py                             # training/validation curves and summary table
│── visualize_ablation_segments.py           # per-object segmentations, side by side across runs
│── visualize_prototypes.py                  # image crops grouped by prototype
│── visualize_slot_attention.py              # attention maps of each slot
│── visualize_slot_intermediates.py          # stage 1 vs stage 2 slots, codebook usage and margins
│── diagnose_codebook.py                     # codebook collapse diagnostics (JSON)
│── check.py                                 # parameter norm comparison between two checkpoints
│── resumen_ablaciones.csv                   # summary table of the ablations
│── segmentaciones_por_ablacion/             # segmentation figures per run
│── viz_attention/, viz_intermediates/       # example outputs of the visualization scripts
```

---

## Setup

```bash
conda create -n MetaSlot python=3.10
conda activate MetaSlot
pip install -r requirements.txt
```

Download the converted Pascal VOC dataset from the [VQ-VFM-OCL releases](https://github.com/Genera1Z/VQ-VFM-OCL/releases/tag/dataset-voc) and place it under `./data`.

---

## Training

Each run is saved under `<save_dir>/<config_name>/<seed>/`.

**Baseline (original MetaSlot):**

```bash
python train.py --cfg_file ./Config/config-metaslot/dinosaur_rvoc_short.py \
    --data_dir ./data --save_dir save
```

**STE only** (original deduplication, shared weights, no EMA or commitment loss):

```bash
python train_grad_metaslot.py --cfg_file ./Config/config-metaslot/dinosaur_rvoc_short.py \
    --data_dir ./data --save_dir save_ste_only \
    --no_separate_refine --commit_beta 0 --cb_ema 0 --dedup_mode first --gumbel_tau 0.3
```

**STE + weighted EMA:**

```bash
python train_grad_metaslot.py --cfg_file ./Config/config-metaslot/dinosaur_rvoc_short.py \
    --data_dir ./data --save_dir save_ste_ema005 \
    --no_separate_refine --commit_beta 0 --cb_ema 0.05 --dedup_mode first --gumbel_tau 0.3
```

**All changes enabled** (default flags):

```bash
python train_grad_metaslot.py --cfg_file ./Config/config-metaslot/dinosaur_r-voc.py \
    --data_dir ./data --save_dir save_grad
```

**Several seeds:**

```bash
for s in 42 43 44 45; do
  python train_grad_metaslot.py --cfg_file ./Config/config-metaslot/dinosaur_rvoc_short.py \
    --data_dir ./data --save_dir save_ste_ema005 --seed $s \
    --no_separate_refine --commit_beta 0 --cb_ema 0.05 --dedup_mode first --gumbel_tau 0.3
done
```

**Original assignment rules with the differentiable lookup:** add `--dedup_mode first --cb_ema 0`.

---

## Evaluation and Analysis

Validation metrics (mBO, mIoU, ARI, FG-ARI, reconstruction loss, slots kept after deduplication and prototypes used) are logged during training.

**Curves and summary table across runs and seeds:**

```bash
python plot_logs.py \
    "save/dinosaur_rvoc_short/*.txt:baseline" \
    "save_ste_only/dinosaur_rvoc_short/*.txt:ste" \
    "save_ste_ema005/dinosaur_rvoc_short/*.txt:ste+ema" \
    --out curvas.png --table resumen_ablaciones.csv
```

The table reports the mean and standard deviation over seeds of the average of the last `--last_k` validations (3 by default).

**Evaluate a baseline checkpoint:**

```bash
python eval.py --data_dir ./data \
    --cfg_file ./Config/config-metaslot/dinosaur_rvoc_short.py \
    --ckpt_file save/dinosaur_rvoc_short/42/<ckpt>.pth
```

### Visualization

Scripts that load a checkpoint from `train_grad_metaslot.py` need `--grad`. With `--grad`, `--dedup_mode` and `--separate_refine` default to `auto` and are read from `_grad_metaslot.txt`.

**Per-object segmentations, compared across runs** (`path:label` per run):

```bash
python visualize_ablation_segments.py \
    save/dinosaur_rvoc_short/42:baseline \
    save_ste_only/dinosaur_rvoc_short/42:ste \
    save_ste_ema005/dinosaur_r-voc/42:ste+ema \
    --data_dir ./data --num_images 16
```

**Crops grouped by prototype:**

```bash
python visualize_prototypes.py --data_dir ./data \
    --cfg_file ./Config/config-metaslot/dinosaur_r-voc.py \
    --ckpt_file save_grad/dinosaur_r-voc/42/<ckpt>.pth \
    --out metaslot_grad_prototypes.png --grad
```

**Attention maps per slot:**

```bash
python visualize_slot_attention.py --data_dir ./data \
    --cfg_file ./Config/config-metaslot/dinosaur_r-voc.py \
    --ckpt_file save_grad/dinosaur_r-voc/42/<ckpt>.pth \
    --out_dir viz_attention --max_images 6 --grad
```

**Stage 1 vs stage 2 slots, codebook usage and assignment margins:**

```bash
python visualize_slot_intermediates.py --data_dir ./data \
    --cfg_file ./Config/config-metaslot/dinosaur_r-voc.py \
    --ckpt_file save_grad/dinosaur_r-voc/42/<ckpt>.pth \
    --out_dir viz_intermediates --grad
```

**Codebook collapse diagnostics:**

```bash
python diagnose_codebook.py --grad --data_dir ./data \
    --cfg_file ./Config/config-metaslot/dinosaur_r-voc.py \
    --ckpt_file save_ste_only/dinosaur_r-voc/42/<ckpt>.pth \
    --out diag_grad.json
```

---

## Results

Pascal VOC validation, DINOSAUR + MetaSlot. Mean and standard deviation over seeds of the average of the last three validations (`resumen_ablaciones.csv`).

| Run | Seeds | mBO | mIoU | ARI | FG-ARI | Recon. loss | Slots kept | Prototypes used |
|---|---|---|---|---|---|---|---|---|
| Baseline | 42, 43, 44, 45 | 0.331 ± 0.004 | 0.308 ± 0.002 | 0.280 ± 0.004 | 0.283 ± 0.004 | 2.693 ± 0.008 | 4.44 ± 0.09 | 94.1 ± 2.6 |
| STE | 42, 43, 44, 45 | 0.324 ± 0.007 | 0.302 ± 0.007 | 0.256 ± 0.012 | 0.258 ± 0.013 | 2.705 ± 0.007 | 4.81 ± 0.04 | 105.6 ± 2.8 |
| STE + EMA | 43, 44, 45 | 0.322 ± 0.002 | 0.303 ± 0.002 | 0.252 ± 0.002 | 0.251 ± 0.002 | 2.606 ± 0.006 | 5.22 ± 0.04 | 130.0 ± 1.3 |

<p align="center">
  <img src="curvas_final.png" width="900">
</p>

<p align="center">
  <img src="curvas.png" width="900">
</p>

Example segmentations (image, ground truth, baseline, STE, STE + EMA):

<p align="center">
  <img src="segmentaciones_por_ablacion/comparacion__baseline_vs_ste_vs_ste%2Bema/img0028.png" width="900">
</p>

---

## Acknowledgments

This project builds on:

- [MetaSlot](https://github.com/lhj-lhj/MetaSlot)
- [VQ-VFM-OCL](https://github.com/Genera1Z/VQ-VFM-OCL)

## Citation

```bibtex
@article{liu2025metaslot,
  title={MetaSlot: Break Through the Fixed Number of Slots in Object-Centric Learning},
  author={Liu, Hongjia and Zhao, Rongzhen and Chen, Haohan and Pajarinen, Joni},
  journal={arXiv preprint arXiv:2505.20772},
  year={2025}
}
```

## License

MIT. See `LICENSE`.
