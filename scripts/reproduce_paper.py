from __future__ import annotations

from datetime import datetime
from pathlib import Path
import hashlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "source_data"
OUT = ROOT / "outputs"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)


def read_csv(rel: str) -> pd.DataFrame:
    path = DATA / rel
    if not path.exists():
        raise FileNotFoundError(f"Missing required source file: {path}")
    return pd.read_csv(path)


def write_table(df: pd.DataFrame, name: str) -> Path:
    path = TABLES / name
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def write_source_manifest() -> Path:
    rows = []
    for base in [ROOT / "paper", ROOT / "source_data", ROOT / "reference_figures", ROOT / "heavy_reproduction"]:
        if not base.exists():
            continue
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(
                {
                    "path": str(path.relative_to(ROOT)),
                    "size_bytes": path.stat().st_size,
                    "sha256": digest,
                }
            )
    manifest = pd.DataFrame(rows)
    path = OUT / "source_manifest.csv"
    manifest.to_csv(path, index=False, encoding="utf-8")
    return path


def fmt(x: object, digits: int = 6) -> str:
    if pd.isna(x):
        return "NA"
    if isinstance(x, (float, np.floating)):
        if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
            return f"{x:.{digits}e}"
        return f"{x:.{digits}f}".rstrip("0").rstrip(".")
    return str(x)


def table_to_md(df: pd.DataFrame, max_rows: int = 20) -> str:
    shown = df.head(max_rows).copy()
    headers = list(shown.columns)
    rows = []
    rows.append("| " + " | ".join(headers) + " |")
    rows.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in shown.iterrows():
        rows.append("| " + " | ".join(fmt(row[col]) for col in headers) + " |")
    if len(df) > max_rows:
        rows.append(f"| ... | {len(df) - max_rows} more rows |" + " |" * max(0, len(headers) - 2))
    return "\n".join(rows)


def reproduce_tables() -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}

    model = read_csv("surrogate/model_overall_sample_metrics.csv")
    model_table = model[
        [
            "model",
            "n_total_samples",
            "mean_abs_error",
            "median_abs_error",
            "pearson_r",
            "spearman_rho",
            "fs_min",
            "fs_max",
            "fs_mean",
        ]
    ].copy()
    write_table(model_table, "table_surrogate_model_comparison.csv")
    tables["surrogate_model_comparison"] = model_table

    dep = read_csv("surrogate/error_slope_dependency_overall_summary.csv")
    dep_table = dep[
        [
            "model",
            "target",
            "n_total",
            "spearman_rho",
            "spearman_p",
            "eta_sq",
            "effect_strength",
            "dependency_decision",
        ]
    ].copy()
    write_table(dep_table, "table_surrogate_slope_dependency.csv")
    tables["surrogate_slope_dependency"] = dep_table

    disp = read_csv("prediction_validation/analysis_overall_metrics.csv")
    write_table(disp, "table_displacement_overall_metrics.csv")
    tables["displacement_overall_metrics"] = disp

    disp_slope = read_csv("prediction_validation/analysis_slope_mean.csv")
    write_table(disp_slope, "table_displacement_slope_metrics.csv")
    tables["displacement_slope_metrics"] = disp_slope

    fold = read_csv("prediction_validation/summary_by_fold.csv")
    numeric_fold = fold[pd.to_numeric(fold["fold"], errors="coerce").notna()].copy()
    metric_cols = [col for col in numeric_fold.columns if col != "fold"]
    fold_stats = numeric_fold[metric_cols].agg(["mean", "std", "min", "max"]).T.reset_index()
    fold_stats = fold_stats.rename(columns={"index": "metric"})
    write_table(fold_stats, "table_prediction_10fold_stability.csv")
    tables["prediction_10fold_stability"] = fold_stats

    fe = read_csv("reliability/fs_comparison_overall_summary.csv")
    write_table(fe, "table_fe_proxy_validation.csv")
    tables["fe_proxy_validation"] = fe

    rel = read_csv("reliability/reliability_composite_plot_source.csv")
    nature = read_csv("reliability/reliability_fused_spectrum_bars_nature_source.csv")
    rel_table = rel.merge(
        nature[["slope_deg", "status", "display_pf_for_spectrum"]],
        on="slope_deg",
        how="left",
    )
    write_table(rel_table, "table_reliability_summary.csv")
    tables["reliability_summary"] = rel_table

    k_summary = read_csv("sliding_body/k_summary_metrics.csv")
    write_table(k_summary, "table_sliding_body_k2_summary.csv")
    tables["sliding_body_k2_summary"] = k_summary

    per_slope = read_csv("sliding_body/bestk_2_per_slope_metrics.csv")
    write_table(per_slope, "table_sliding_body_k2_per_slope.csv")
    tables["sliding_body_k2_per_slope"] = per_slope

    variance = read_csv("sliding_body/volume_log_variance_decomposition_source.csv")
    write_table(variance, "table_volume_variance_decomposition.csv")
    tables["volume_variance_decomposition"] = variance

    subset = read_csv("fe_archive/subset_levels_archive5_1-175.csv")
    subset_cols = [
        "level",
        "threshold_in",
        "threshold_next",
        "proposal_scale",
        "selected_unique_states",
        "mh_accept_rate",
        "acs_lambda_final",
        "subset_event_prob",
        "pk_hard",
        "pf_hard",
    ]
    subset_table = subset[subset_cols].copy()
    write_table(subset_table, "table_fe_archive5_subset_levels.csv")
    tables["fe_archive5_subset_levels"] = subset_table

    return tables


def plot_surrogate() -> Path:
    model = read_csv("surrogate/model_overall_sample_metrics.csv")
    abs_bins = read_csv("surrogate/plot_bins_abs_error_vs_predicted_fos_2-TDUNet.csv")
    disp_bins = read_csv("surrogate/plot_bins_disp_rmse_vs_predicted_fos_2-TDUNet.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)

    axes[0].bar(model["model"], model["mean_abs_error"], color=["#2f6f8f", "#b65f4a"])
    axes[0].set_ylabel("FOS MAE")
    axes[0].set_title("Surrogate FOS error")
    for i, value in enumerate(model["mean_abs_error"]):
        axes[0].text(i, value, f"{value:.4f}", ha="center", va="bottom", fontsize=9)

    for ax, df, title, ylabel in [
        (axes[1], abs_bins, "2-TDUNet FOS error by predicted FOS", "Absolute FOS error"),
        (axes[2], disp_bins, "2-TDUNet displacement RMSE by predicted FOS", "Displacement RMSE"),
    ]:
        x = df["x_center"].to_numpy()
        q25 = df["q25"].to_numpy()
        med = df["median"].to_numpy()
        q75 = df["q75"].to_numpy()
        ax.fill_between(x, q25, q75, color="#8fb3c7", alpha=0.35, label="IQR")
        ax.plot(x, med, color="#1d4e66", linewidth=2, label="median")
        ax.set_xlabel("Predicted FOS")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)

    path = FIGURES / "fig_surrogate_error_summary.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_prediction_validation() -> Path:
    slope = read_csv("prediction_validation/analysis_slope_mean.csv")
    fold = read_csv("prediction_validation/summary_by_fold.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)

    axes[0].plot(slope["slope"], slope["rmse_vec"], marker="o", label="RMSE vec")
    axes[0].plot(slope["slope"], slope["iou_high"], marker="s", label="High-displacement IoU")
    axes[0].plot(slope["slope"], slope["dice_high"], marker="^", label="High-displacement Dice")
    axes[0].set_xlabel("Slope angle")
    axes[0].set_title("Displacement and spatial metrics by slope")
    axes[0].grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)

    metric_cols = ["rmse_vec", "acc_k3", "iou_high", "dice_high"]
    fold_plot = fold[pd.to_numeric(fold["fold"], errors="coerce").notna()].copy()
    fold_plot["fold"] = pd.to_numeric(fold_plot["fold"])
    for col in metric_cols:
        axes[1].plot(fold_plot["fold"], fold_plot[col], marker="o", label=col)
    axes[1].set_xlabel("Fold")
    axes[1].set_title("10-fold validation stability")
    axes[1].grid(alpha=0.2)
    axes[1].legend(frameon=False, fontsize=8)

    path = FIGURES / "fig_prediction_validation_summary.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_slope_dependency() -> Path:
    dep = read_csv("surrogate/error_slope_dependency_overall_summary.csv")
    labels = dep["model"] + "\n" + dep["target"]
    x = np.arange(len(dep))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), constrained_layout=True)
    axes[0].bar(x, dep["spearman_rho"], color="#6e8fa8")
    axes[0].axhline(0, color="#333333", linewidth=1)
    axes[0].set_xticks(x, labels, rotation=0)
    axes[0].set_ylabel("Spearman rho")
    axes[0].set_title("Error-slope rank association")
    axes[0].grid(axis="y", alpha=0.2)

    colors = np.where(dep["effect_strength"].astype(str).str.contains("very", case=False), "#b65f4a", "#557f6b")
    axes[1].bar(x, dep["eta_sq"], color=colors)
    axes[1].set_xticks(x, labels, rotation=0)
    axes[1].set_ylabel("Eta squared")
    axes[1].set_title("Effect size remains weak")
    axes[1].grid(axis="y", alpha=0.2)
    for i, row in dep.iterrows():
        axes[1].text(i, row["eta_sq"], row["effect_strength"], ha="center", va="bottom", fontsize=8)

    path = FIGURES / "fig_surrogate_slope_dependency.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_reliability() -> Path:
    rel = read_csv("reliability/reliability_fused_spectrum_bars_nature_source.csv")

    fig, ax1 = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    colors = np.where(rel["status"].astype(str).str.contains("diagnostic", case=False), "#b65f4a", "#2f6f8f")
    ax1.semilogy(rel["slope_deg"], rel["pf"], marker="o", color="#2f6f8f", linewidth=2)
    ax1.scatter(rel["slope_deg"], rel["pf"], c=colors, s=65, zorder=3)
    ax1.axhline(1e-6, color="#444444", linestyle="--", linewidth=1.2, label="1e-6 empirical resolution")
    ax1.set_xlabel("Slope angle")
    ax1.set_ylabel("Failure probability Pf")
    ax1.set_title("Reliability probability and beta by slope")
    ax1.grid(alpha=0.25, which="both")
    ax1.legend(frameon=False, fontsize=8, loc="lower left")

    ax2 = ax1.twinx()
    ax2.plot(rel["slope_deg"], rel["beta"], marker="s", color="#7a4e8a", linewidth=1.8, label="Reliability beta")
    ax2.set_ylabel("Reliability index beta")

    for _, row in rel.iterrows():
        if "diagnostic" in str(row["status"]).lower():
            ax1.annotate("diagnostic", (row["slope_deg"], row["pf"]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7)

    path = FIGURES / "fig_reliability_pf_beta.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_sliding_body() -> Path:
    k = read_csv("sliding_body/k_summary_metrics.csv")
    variance = read_csv("sliding_body/volume_log_variance_decomposition_source.csv")
    per_slope = read_csv("sliding_body/bestk_2_per_slope_metrics.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4), constrained_layout=True)

    metrics = [
        "mean_body_iou",
        "mean_body_dice",
        "mean_body_precision",
        "mean_body_recall",
        "mean_edge_iou",
        "mean_edge_dice",
    ]
    values = k.loc[0, metrics].to_numpy(dtype=float)
    axes[0].barh(metrics, values, color="#557f6b")
    axes[0].set_xlim(0, 1)
    axes[0].set_title("K=2 sliding-body metrics")

    axes[1].bar(variance["source"], variance["share_percent"], color="#8f6f3f")
    axes[1].set_ylabel("Share (%)")
    axes[1].set_title("Log-volume variance decomposition")
    axes[1].tick_params(axis="x", rotation=30)

    axes[2].plot(per_slope["slope"], per_slope["body_iou"], marker="o", label="Body IoU")
    axes[2].plot(per_slope["slope"], per_slope["edge_iou"], marker="s", label="Edge IoU")
    axes[2].plot(per_slope["slope"], per_slope["disp_vec_rmse"], marker="^", label="Disp. RMSE")
    axes[2].set_xlabel("Slope angle")
    axes[2].set_title("Representative per-slope body metrics")
    axes[2].grid(alpha=0.2)
    axes[2].legend(frameon=False, fontsize=8)

    path = FIGURES / "fig_sliding_body_summary.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_fe_archive() -> Path:
    subset = read_csv("fe_archive/subset_levels_archive5_1-175.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    axes[0].plot(subset["level"], subset["threshold_in"], marker="o", label="threshold_in")
    axes[0].plot(subset["level"], subset["threshold_next"], marker="s", label="threshold_next")
    axes[0].set_xlabel("Subset level")
    axes[0].set_ylabel("FOS threshold")
    axes[0].set_title("Archive 5 subset thresholds")
    axes[0].grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].bar(subset["level"], subset["mh_accept_rate"], color="#6e8fa8", label="MH accept rate")
    axes[1].set_xlabel("Subset level")
    axes[1].set_ylabel("MH accept rate")
    axes[1].set_title("Archive 5 sampler health")
    axes[1].set_ylim(0, max(0.55, subset["mh_accept_rate"].max() * 1.15))
    axes[1].grid(axis="y", alpha=0.2)

    path = FIGURES / "fig_fe_archive5_subset_health.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def build_report(tables: dict[str, pd.DataFrame], figures: list[Path]) -> Path:
    model = tables["surrogate_model_comparison"]
    fe = tables["fe_proxy_validation"].iloc[0]
    rel = tables["reliability_summary"]
    k = tables["sliding_body_k2_summary"].iloc[0]
    variance = tables["volume_variance_decomposition"]
    disp = read_csv("prediction_validation/summary_by_fold.csv")
    disp_all = disp.loc[disp["fold"].astype(str).str.upper() == "ALL"]

    tdunet = model.loc[model["model"] == "2-TDUNet"].iloc[0]
    baseline = model.loc[model["model"] == "3-degree"].iloc[0]
    improvement = 1 - float(tdunet["mean_abs_error"]) / float(baseline["mean_abs_error"])

    lines: list[str] = []
    lines.append("# Random Field Analysis Reproduction Report")
    lines.append("")
    lines.append(f"Generated at: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append("This run regenerates manuscript-level summary tables and diagnostic figures from archived CSV outputs bundled in this package. It does not rerun Abaqus, neural-network training, or the full 3 TB raw workflow.")
    lines.append("")
    lines.append("## Key Reproduced Numbers")
    lines.append("")
    lines.append(f"- Surrogate FOS MAE: 2-TDUNet = {tdunet['mean_abs_error']:.5f}, 3-degree = {baseline['mean_abs_error']:.5f}, relative reduction = {improvement:.2%}.")
    lines.append(f"- FE/proxy validation: valid pairs = {int(fe['pair_count_valid'])}/{int(fe['pair_count_total'])}, FS MAE = {fe['fs_mae_valid']:.5f}, FS RMSE = {fe['fs_rmse_valid']:.5f}, event consistency = {fe['event_consistency_rate_by_group_max_valid']:.2f}.")
    if not disp_all.empty:
        row = disp_all.iloc[0]
        lines.append(f"- 10-fold displacement validation ALL row: rmse_vec = {row['rmse_vec']:.5f}, acc_k3 = {row['acc_k3']:.5f}, IoU high = {row['iou_high']:.5f}, Dice high = {row['dice_high']:.5f}.")
    lines.append(f"- Sliding-body K=2 summary: body Dice = {k['mean_body_dice']:.5f}, body IoU = {k['mean_body_iou']:.5f}, edge Dice = {k['mean_edge_dice']:.5f}.")
    lines.append("- Reliability values marked below-resolution or diagnostic should be read as empirical lower-bound diagnostics; the repeated `1e-16` values are a plotting/reporting floor, not directly resolved FE probabilities.")
    if not variance.empty:
        top_var = variance.sort_values("share_percent", ascending=False).iloc[0]
        lines.append(f"- Sliding-body log-volume variance is dominated by {top_var['source']} ({top_var['share_percent']:.2f}%).")
    lines.append("")
    lines.append("## Reliability Summary")
    lines.append("")
    lines.append(table_to_md(rel[["slope_deg", "pf", "reliability_beta", "plot_status", "status", "required_min_exceeds_fit_max"]]))
    lines.append("")
    lines.append("## Generated Tables")
    lines.append("")
    for path in sorted(TABLES.glob("*.csv")):
        lines.append(f"- `{path.relative_to(ROOT)}`")
    lines.append("")
    lines.append("## Generated Figures")
    lines.append("")
    for path in figures:
        lines.append(f"- `{path.relative_to(ROOT)}`")
    lines.append("")
    lines.append("## Reproduction Caveats")
    lines.append("")
    lines.append("- `summary_by_fold.csv` contains an `ALL` row; generated fold-stability statistics exclude that row to avoid double counting.")
    lines.append("- `analysis_overall_metrics.overall_std` is preserved from the archive; this package does not reinterpret its statistical denominator.")
    lines.append("- `k_summary_metrics.csv` contains only the selected `k=2` summary, even though the source directory name records a broader 6-KNN/k-search workflow.")
    lines.append("- `fs_comparison_overall_summary.csv` has 428 invalid FE/proxy pairs out of 5000; generated FE validation metrics use the archived valid-pair columns.")
    lines.append("- `pf=1e-16` and beta around 8.222 are reporting floors for below-resolution reliability diagnostics.")
    lines.append("")
    lines.append("## Manuscript Figure/Table Mapping")
    lines.append("")
    lines.append("- Fig.1: original geometry/random-field/FEM data-generation assets remain in the heavy repository; the manuscript docx media are under `paper/docx_media/`.")
    lines.append("- Fig.2: regenerated `fig_surrogate_error_summary.png`; reference figures under `reference_figures/fig2_surrogate/`.")
    lines.append("- Fig.3: regenerated `fig_prediction_validation_summary.png`; source metrics under `source_data/prediction_validation/`.")
    lines.append("- Fig.4: reference GED/KS/q-value figures under `reference_figures/fig4_error_model/`; archived reliability/error inputs under `source_data/reliability/`.")
    lines.append("- Fig.5: regenerated `fig_reliability_pf_beta.png`; source CSVs under `source_data/reliability/`.")
    lines.append("- Fig.6: regenerated `fig_sliding_body_summary.png`; reference phase-density figures under `reference_figures/fig6_sliding_body/`.")
    lines.append("- Tables 1-4: manuscript originals are preserved in the docx/text extraction; generated summary tables are in `outputs/tables/`.")
    lines.append("")
    lines.append("## Heavy Reproduction")
    lines.append("")
    lines.append("See `heavy_reproduction/README_HEAVY_PIPELINE.md` for the full raw workflow map and why Abaqus/training jobs are not bundled into this lightweight package.")

    path = OUT / "reproduction_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    ensure_dirs()
    tables = reproduce_tables()
    figures = [
        plot_surrogate(),
        plot_slope_dependency(),
        plot_prediction_validation(),
        plot_reliability(),
        plot_sliding_body(),
        plot_fe_archive(),
    ]
    manifest = write_source_manifest()
    report = build_report(tables, figures)
    print(f"Generated {len(list(TABLES.glob('*.csv')))} tables")
    print(f"Generated {len(figures)} figures")
    print(f"Manifest: {manifest}")
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
