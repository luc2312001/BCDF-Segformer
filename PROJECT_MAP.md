# Project map (CO3133 project)

This repository is a fork of `segmentation_models_pytorch` (library, reused). The team's own work is in the
folders below. Do not move the library folders: the package must stay at the repository root.

| Where | What | Who edits |
|---|---|---|
| `segmentation_models_pytorch/decoders/bcdf_segformer/` | BCDF-SegFormer model and decoder, with ablation switches | model |
| `segmentation_models_pytorch/encoders/bcdf_detail.py` | CNN detail encoder | model |
| `segmentation_models_pytorch/losses/bcdf_segformer.py` | boundary + semantic loss | model |
| `experiments/` | data tools, training, evaluation, experiment matrix, results table, configs | experiments |
| `experiments/configs/models/` | one file per experiment (E0..E5, A1..A5, E1* capacity control) | experiments |
| `notebooks/colab_run.ipynb` | step-by-step runner for Google Colab | experiments |
| `report/` | LNCS report, one file per section in `report/sections/` | report |
| `BCDF-SegFormer Docs/` | original proposal (LaTeX, PDF, architecture figure) | reference only |
| `BCDF-SegFormer-Test/`, `tests/models/test_bcdf_segformer.py` | model tests | model |
| `data/` | datasets and splits (never committed) | local |
| `runs/` | checkpoints and results (never committed) | local, Drive on Colab |

Start here: `experiments/README.md` (how to run), `report/README.md` (how to write).
