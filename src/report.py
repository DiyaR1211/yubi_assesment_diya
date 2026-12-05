"""Writes two PNG plots and a self-contained HTML report from experiment results."""
from __future__ import annotations

import html
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _plot_calibration(curve, path: Path):
    nominal = [c[0] for c in curve]
    empirical = [c[1] for c in curve]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0.5, 1], [0.5, 1], "k--", label="perfect calibration")
    ax.plot(nominal, empirical, "o-", label="ours (Mondrian conformal)")
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage (test set)")
    ax.set_title("Calibration curve")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_stress(stress: dict, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(stress["rolling"]["static"], label="static conformal")
    ax.plot(stress["rolling"]["aci"], label="ACI (adaptive)")
    ax.axhline(stress["target"], color="k", linestyle="--", label="target")
    ax.set_xlabel("Bond index in stream (stress ramps 0 -> 1)")
    ax.set_ylabel("Rolling coverage (window 200)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Coverage under a regime shift")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _table(headers, rows) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>"
        for r in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


def make_report(res: dict, out_dir) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    A, B, C, D, env = res["A"], res["B"], res["C"], res["D"], res["env"]
    _plot_calibration(A["calibration_curve"], out / "calibration_curve.png")
    _plot_stress(B, out / "stress_rolling_coverage.png")

    names = {"ours": "Ours (Mondrian)", "plain_split_conformal": "Plain split conformal",
             "naive_gaussian": "Naive Gaussian"}
    sections = []
    for a, row in A["levels"].items():
        rows = []
        for key, label in names.items():
            r = row[key]
            rows.append([label, f"{r['coverage_all']:.3f}",
                         f"{min(r['by_bucket'].values()):.3f}",
                         f"{r['width_bp']:.1f}", f"{r['interval_score_bp']:.1f}",
                         f"{r['pinball_bp']:.2f}"])
        sections.append(f"<h3>Target {1 - float(a):.0%}</h3>" + _table(
            ["Method", "Coverage", "Worst-bucket coverage", "Width (bp)",
             "Interval score (bp)", "Pinball (bp)"], rows))

    pe = A["point_error_price_MAE_vs_latent"]
    stress_rows = [
        ["Static conformal", f"{B['static']['coverage']:.3f}",
         f"{B['static']['coverage_last_quarter']:.3f}", f"{B['static']['width_bp']:.1f}"],
        ["ACI", f"{B['aci']['coverage']:.3f}",
         f"{B['aci']['coverage_last_quarter']:.3f}", f"{B['aci']['width_bp']:.1f}"]]
    lat = D["single_bond_latency_ms"]

    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Illiquid bond valuation report</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse;margin:.5rem 0 1rem}}td,th{{border:1px solid #ccc;padding:4px 10px;text-align:right}}
th{{background:#f0f0f0}}td:first-child,th:first-child{{text-align:left}}img{{max-width:100%}}</style></head><body>
<h1>Illiquid bond valuation: calibration report</h1>
<h2>Environment</h2>{_table(["Key", "Value"], [[k, v] for k, v in env.items()])}
<h2>A. In-distribution coverage</h2>{''.join(sections)}
<img src="calibration_curve.png" alt="calibration curve">
<h2>Point accuracy (price MAE vs latent true price)</h2>
{_table(["Model", "MAE (price points)"], [["GBM", f"{pe['gbm_model']:.4f}"], ["Ridge baseline", f"{pe['ridge_baseline']:.4f}"]])}
<h2>B. Regime shift (stress ramp)</h2>
{_table(["Method", "Coverage", "Last-quarter coverage", "Width (bp)"], stress_rows)}
<img src="stress_rolling_coverage.png" alt="stress coverage">
<h2>C. Seed sweep ({C['n_seeds']} seeds, target {C['target']:.0%})</h2>
{_table(["Mean", "Std", "Min", "Max", "Worst-bucket mean"],
        [[f"{C['coverage_mean']:.3f}", f"{C['coverage_std']:.3f}", f"{C['coverage_min']:.3f}",
          f"{C['coverage_max']:.3f}", f"{C['worst_bucket_coverage_mean']:.3f}"]])}
<h2>D. Speed</h2>
{_table(["Metric", "Value"], [["Batch throughput (bonds/s)", f"{D['throughput_bonds_per_sec']:.0f}"],
 ["Single-bond latency p50 / p95 / p99 (ms)", f"{lat['p50']:.1f} / {lat['p95']:.1f} / {lat['p99']:.1f}"]])}
</body></html>"""
    path = out / "report.html"
    path.write_text(page, encoding="utf-8")
    return path