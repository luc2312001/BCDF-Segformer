# Experiments

Training, evaluation, and ablation configs for BCDF-SegFormer. Everything else in this repository
is the `segmentation_models_pytorch` library (reused, not ours). Team-written files:
`segmentation_models_pytorch/decoders/bcdf_segformer/`, `encoders/bcdf_detail.py`,
`losses/bcdf_segformer.py`, `BCDF-SegFormer-Test/`, `BCDF-SegFormer Docs/`, and this folder.

Status: all 15 runs of the matrix below were trained on the PraNet polyp data (50 epochs, batch 8,
Tesla T4) and evaluated; the results are in the report (`report/`). Run folders are not committed:
`runs/<config>_s<seed>/` holds `best.pt`, `config.yaml`, `log.json` and `results.json`.

## Ablation switches (`BCDFSegformer(...)`)

| Argument | Values | Meaning |
|---|---|---|
| `interaction_mode` | `gated` (default), `concat` | gated bidirectional interaction vs concatenation + 1x1 Conv-BN-ReLU |
| `decoder_mode` | `bidirectional` (default), `topdown` | with or without the bottom-up pass |
| `scale_fusion` | `acsf` (default), `concat`, `mean` | per-pixel softmax weights vs concat + 1x1 conv vs equal-weight mean |
| `boundary_mode` | `full` (default), `aux`, `none` | boundary head + modulation; head with loss only (no modulation); no boundary head |
| `boundary_detach` | `True` (default), `False` | stop-gradient on the boundary probability used for modulation |

Defaults reproduce the original combined model exactly (checked: identical output for a fixed seed).
The detail branch cannot be switched off inside `BCDFSegformer`; the no-detail baseline is the
unmodified `smp.Segformer` (config `e0_segformer`).

## Configs

`configs/data_polyp.yaml`, `configs/data_cityscapes.yaml`: data, input size, training settings.
`configs/models/`:

| Config | Setup |
|---|---|
| `e0_segformer` | unmodified SegFormer-B0 (baseline) |
| `e1star_capacity` | SegFormer-B0 + extra decoder blocks, parameter-matched control (no detail branch) |
| `e1_concat` | detail branch, concat interaction, top-down decoder, concat fusion, no boundary |
| `e2_gated` | e1 with gated interaction |
| `e3_bidir` | e2 with bidirectional decoder |
| `e4_acsf` | e3 with ACSF fusion |
| `e5_full` | all five parts |
| `a1_boundary_aux`, `a2_boundary_nodetach`, `a3_full_no_gate`, `a4_full_topdown`, `a5_full_concat_fusion` | e5 with one thing changed: boundary head without modulation, no stop-gradient, concat interaction, top-down decoder only, concat fusion. One seed each. |

This ladder is simpler than the E-series in the proposal: the decoder here always aggregates
through the top-down path, so the original SegFormer aggregation (C0) is not a step in it.
The detail branch adds about 2.5M parameters, so `e1star_capacity` is the capacity control: SegFormer-B0
plus 4 residual 3x3 Conv-BN-ReLU blocks on the decoder output (6.08M parameters vs 6.14M for
`e5_full`, 3.72M for `e0_segformer`, binary segmentation). It matches parameters, not FLOPs or latency;
report all three. Any gain of `e5_full` is only meaningful relative to this control, not to `e0_segformer`.

## Run

On Colab, use `notebooks/colab_run.ipynb` (GPU check, install, data import, inspection, splits, timing test, runs, results table).

```
# polyp: data/polyp/<dataset>/{images,masks}, datasets kvasir, clinicdb, colondb, etis, cvc300
# copy a downloaded dataset into that layout (matches masks to images by file stem):
python -m experiments.import_dataset --name etis --images <originals dir> --masks <masks dir> [--mask-suffix _mask]
# inspect it: counts, unpaired files, sizes, mask values, duplicates within and across datasets:
python -m experiments.check_data --root data/polyp
python -m experiments.make_splits --root data/polyp --seed 0

python -m experiments.train    --data experiments/configs/data_polyp.yaml \
                               --model experiments/configs/models/e5_full.yaml --seed 0
python -m experiments.evaluate --run runs/e5_full_s0
```

Whole matrix (resumable; skips finished runs) and the results table:

```
python -m experiments.run_matrix --data experiments/configs/data_polyp.yaml --run
python -m experiments.aggregate --runs runs --metric fg_dice   # also: fg_iou, boundary_f, dice_small, dice_medium, dice_large, hd95, pixel_acc, miou, mdice
```

`run_matrix.MATRIX` lists the seeds per config (3 for e0, e1star, e5; 1 for the others: 15 runs).
Report the 1-seed rows as single runs; they do not support claims on their own.

`train` keeps the checkpoint with the best validation mIoU and never looks at the test splits.
`evaluate` reports, per test set, the foreground Dice and IoU averaged over images (`fg_dice`, `fg_iou`, the
metrics used in the report), Dice by ground-truth area tercile (small, medium, large), boundary F-score
(tolerance 2 px), HD95 in pixels, pixel accuracy, and the class-averaged mIoU and mDice (stored, not used
for comparison). It also records parameters and batch-1 latency/FPS at the evaluation size on the machine
it runs on. To add metrics to finished runs, run `python -m experiments.evaluate --run runs/<run>
--keep-efficiency` on each of them: it reloads `best.pt` and keeps the latency measured earlier.
Use `--no-pretrained` for smoke tests without downloading ImageNet weights.

Other tools:

```
python -m experiments.flops --runs runs/e0_segformer_s0 runs/e1star_capacity_s0 runs/e5_full_s0
python -m experiments.make_figure --runs runs/e0_segformer_s0 runs/e1star_capacity_s0 runs/e5_full_s0     --labels E0 "E1*" E5 --sets etis colondb --out report/figures/qualitative.png
```

`flops` counts the FLOPs of one 352x352 image. `make_figure` draws the qualitative figure of the report;
the shown images are chosen by a fixed rule (largest gain, largest loss, one random image) and the per-image
Dice values are saved next to the figure.

## Known gaps

- Random per-image split in `make_splits` (see the caveat in that file).
- Cityscapes: masks must be converted to train ids (255 = ignore) and split files written by hand.
- Mixed precision is on by default on CUDA; the loss is computed in fp32.
- Not yet run: the repository's own tests (pytest is not installed in the dev environment).
