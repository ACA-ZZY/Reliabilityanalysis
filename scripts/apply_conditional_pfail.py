from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from random_field_analysis.reliability.conditional_ged import load_conditional_ged


def _model_path(base: Path, fold: str, slope: int) -> Path:
    candidates = [
        base / fold / "Verify" / f"slope_{slope}" / "ged_params.txt",
        base / fold / f"slope_{slope}" / "ged_params.txt",
        base / f"slope_{slope}" / "ged_params.txt",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing GED params for fold={fold}, slope={slope}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/surrogate_sus.yaml")
    args = parser.parse_args()

    with (ROOT / args.config).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    candidate_csv = ROOT / cfg["candidate_csv"]
    out_csv = ROOT / cfg["output_csv"]
    ged_dir = ROOT / cfg["conditional_ged_dir"]
    fold = str(cfg.get("fold", "fold_1"))
    slope_col = str(cfg.get("slope_column", "slope"))
    yhat_col = str(cfg.get("yhat_column", "y_hat"))
    weight_col = cfg.get("weight_column")
    threshold = float(cfg.get("failure_threshold", 1.0))
    error_sign = int(cfg.get("error_sign", 1))

    df = pd.read_csv(candidate_csv)
    if slope_col not in df.columns or yhat_col not in df.columns:
        raise ValueError(f"Input CSV must contain {slope_col!r} and {yhat_col!r}")

    pfail = np.zeros(len(df), dtype=float)
    for slope in sorted(df[slope_col].dropna().astype(int).unique()):
        mask = df[slope_col].astype(int) == int(slope)
        model = load_conditional_ged(_model_path(ged_dir, fold, int(slope)))
        pfail[mask.to_numpy()] = model.p_fail(df.loc[mask, yhat_col].to_numpy(dtype=float), threshold=threshold, error_sign=error_sign)

    out = df.copy()
    out["p_fail_conditional_ged"] = pfail
    if weight_col and weight_col in out.columns:
        w = pd.to_numeric(out[weight_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        pf = float(np.sum(w * pfail) / np.sum(w)) if np.sum(w) > 0 else float(np.mean(pfail))
    else:
        pf = float(np.mean(pfail))
    out["pf_estimate_mean"] = pf
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"pf_estimate_mean={pf:.12g}")
    print(out_csv)


if __name__ == "__main__":
    main()
