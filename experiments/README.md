# Experiments

Training, evaluation, and ablation configs for BCDF-SegFormer. Everything else in this repository
is the `segmentation_models_pytorch` library (reused, not ours). Team-written files:
`segmentation_models_pytorch/decoders/bcdf_segformer/`, `encoders/bcdf_detail.py`,
`losses/bcdf_segformer.py`, `BCDF-SegFormer-Test/`, `BCDF-SegFormer Docs/`, and this folder.

Status: pipeline verified on synthetic data only (a few random images, 2 epochs). No real dataset
has been trained and no result here supports any claim yet.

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
| `e1_concat` | detail branch, concat interaction, top-down decoder, concat fusion, no boundary |
| `e2_gated` | e1 with gated interaction |
| `e3_bidir` | e2 with bidirectional decoder |
| `e4_acsf` | e3 with ACSF fusion |
| `e5_full` | all five parts |
| `a1`..`a5` | e5 with one thing changed: boundary aux only, no stop-gradient, concat interaction, top-down only, concat fusion |

This ladder is simpler than the E-series in the proposal: the decoder here always aggregates
through the top-down path, so the original SegFormer aggregation (C0) is not a step in it.
The parameter-matched control (E1*) is not implemented yet; the detail branch adds about 2.5M
parameters, so a capacity control is needed before claiming that the architecture helps.

## Run

```
# polyp: data/polyp/<dataset>/{images,masks}, datasets kvasir, clinicdb, colondb, etis, cvc300
python -m experiments.make_splits --root data/polyp --seed 0

python -m experiments.train    --data experiments/configs/data_polyp.yaml \
                               --model experiments/configs/models/e5_full.yaml --seed 0
python -m experiments.evaluate --run runs/e5_full_s0
```

`train` keeps the checkpoint with the best validation mIoU and never looks at the test splits.
`evaluate` reports mIoU, mean Dice, per-class IoU, boundary F-score (tolerance 2 px), parameters,
and batch-1 latency/FPS at the evaluation size on the machine it runs on.
Use `--no-pretrained` for smoke tests without downloading ImageNet weights.

## Known gaps

- Random per-image split in `make_splits` (see the caveat in that file).
- Cityscapes: masks must be converted to train ids (255 = ignore) and split files written by hand.
- Mixed precision is on by default on CUDA; the loss is computed in fp32.
- Not yet run: the repository's own tests (pytest is not installed in the dev environment).
