"""Print (or run) the planned experiment matrix.

python -m experiments.run_matrix --data experiments/configs/data_polyp.yaml           # print commands
python -m experiments.run_matrix --data experiments/configs/data_polyp.yaml --run     # run them
python -m experiments.run_matrix --data ... --only e0_segformer e5_full               # subset

Runs that already have results.json are skipped, so an interrupted session can be resumed.
"""
import argparse
import subprocess
import sys
from pathlib import Path

# config name -> seeds. Three seeds for the configs the main claim rests on, one for the rest.
MATRIX = {
    "e0_segformer": [0, 1, 2],
    "e1star_capacity": [0, 1, 2],
    "e5_full": [0, 1, 2],
    "e1_concat": [0],
    "e2_gated": [0],
    "e3_bidir": [0],
    "e4_acsf": [0],
    "a1_boundary_aux": [0],
    "a3_full_no_gate": [0],
    # optional, added later: the remaining single changes to the full model
    "a2_boundary_nodetach": [0],
    "a4_full_topdown": [0],
    "a5_full_concat_fusion": [0],
    # an existing method trained with the same recipe, for context (U-Net, ImageNet ResNet-34)
    "baseline_unet_r34": [0, 1, 2],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    for name, seeds in MATRIX.items():
        if a.only and name not in a.only:
            continue
        for seed in seeds:
            out = Path(a.runs_dir) / f"{name}_s{seed}"
            if (out / "results.json").exists():
                print(f"# skip {out} (done)")
                continue
            train = [sys.executable, "-m", "experiments.train", "--data", a.data, "--model",
                     f"experiments/configs/models/{name}.yaml", "--seed", str(seed), "--out", str(out)]
            evalc = [sys.executable, "-m", "experiments.evaluate", "--run", str(out)]
            if a.run:
                subprocess.run(train, check=True)
                subprocess.run(evalc, check=True)
            else:
                print(" ".join(train))
                print(" ".join(evalc))


if __name__ == "__main__":
    main()
