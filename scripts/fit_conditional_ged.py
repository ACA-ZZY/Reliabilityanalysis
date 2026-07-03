from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from random_field_analysis.reliability.conditional_ged import bucket_by_slope, fit_conditional_ged_runtime, load_error_yhat_fold, split_fit_test


def _write_runtime(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Mode: conditional_yhat",
        "ParamForm: binned",
        f"GlobalBeta: {model.global_beta:.12g}",
        f"GlobalLoc: {model.global_loc:.12g}",
        f"GlobalScale: {model.global_scale:.12g}",
        "BinEdges: " + ",".join(f"{x:.12g}" for x in model.edges),
        "BinBetas: " + ",".join(f"{x:.12g}" for x in model.betas),
        "BinLocs: " + ",".join(f"{x:.12g}" for x in model.locs),
        "BinScales: " + ",".join(f"{x:.12g}" for x in model.scales),
    ]
    if model.pit_x is not None and model.pit_y is not None:
        lines.append("PitTailMode: " + model.pit_tail_mode)
        lines.append("PitX: " + ",".join(f"{x:.12g}" for x in model.pit_x))
        lines.append("PitY: " + ",".join(f"{x:.12g}" for x in model.pit_y))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/conditional_ged.yaml")
    args = parser.parse_args()

    root = ROOT
    with (root / args.config).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    fold_dir = root / cfg["fold_dir"]
    out_dir = root / cfg["output_dir"]

    err, yhat = load_error_yhat_fold(fold_dir)
    split = split_fit_test(err, yhat, int(cfg.get("test_count", 500)))
    fit_err, fit_yhat = split["fit"]
    buckets = bucket_by_slope(fit_err, fit_yhat, int(cfg.get("test_count", 500)), int(cfg.get("num_slopes", 10)))
    for slope, (err_s, yhat_s) in buckets.items():
        valid = np.isfinite(err_s) & np.isfinite(yhat_s)
        if valid.sum() < int(cfg.get("min_samples_per_slope", 30)):
            continue
        runtime = fit_conditional_ged_runtime(err_s[valid], yhat_s[valid], stage2_pit=bool(cfg.get("stage2_pit", True)))
        _write_runtime(runtime, out_dir / f"slope_{slope}" / "ged_params.txt")


if __name__ == "__main__":
    main()
