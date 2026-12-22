"""Capacity mix of the VRE-financing sensitivity runs, side by side with the baseline.

    python scripts/plot_vre_sensitivity.py [--metric capacity|contracted] [--out PATH]

--metric capacity (default): installed capacity K_z, results/figs/vre_sensitivity/capacity_comparison.png.
--metric contracted: contracted capacity Q_z = chi_z K_z in the regimes with SFPFCs (every bar sums to
Q_bar), results/figs/vre_sensitivity/contracts_comparison.png.

One panel per regime (shared y axis); within a panel one stacked bar per scenario, with the GW of
each technology written in its segment.  The planner (SP) is the same in every scenario (risk
neutral, no financing frictions), so it is drawn once.  The forced and induced runs change only
the contract share, so they exist only in the regimes with SFPFCs (DM-FC, DM-FC-tau).  Scenarios
whose output is missing (e.g. a run still in progress) are skipped.  Also writes the numbers
behind the figure to a CSV next to it.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eq_model.plots import REGIME_LABELS, TECH_COLORS  # noqa: E402  (the paper's regime names and colours)

RAW = os.path.join(ROOT, "results", "raw")
# (key for --only, tick label, directory, footnote description) in bar order
SCENARIOS = [
    ("base", "Baseline", "diffGamma1.25_tau100",
     "Baseline: capital-scaled γ = 1.25 (CCGT); contract share χ chosen freely."),
    ("spread100", "+100 bp\nspread", "vreSpread100_diffGamma1.25_tau100",
     "+100 bp spread: as baseline, but merchant wind and solar also pay 100 bp more on capital; "
     "contracting removes this in proportion to χ."),
    ("forced", "Forced\n50%", "vreFixedChi50_diffGamma1.25_tau100",
     "Forced 50%: wind and solar must sell contracts equal to 50% of their expected output."),
    ("induced", "Induced\n50%", "vreTargetChi50_diffGamma1.25_tau100",
     "Induced 50%: wind and solar are paid the smallest amount per unit χ that makes them choose 50%."),
    ("g0", "Empirical\nspreads", "g0Spread200-100_cap50_tau100",
     "Empirical spreads: γ = 0 (no variance penalty); merchant spreads 200 bp (dispatchable) and 100 bp (VRE); VRE χ capped."),
]
REGIMES = ["DM", "DM-FC", "DM-tau", "DM-FC-tau"]   # panel titles spelled out by REGIME_LABELS
TECHS = ["nuclear", "coal", "ccgt", "ct", "storage4", "storage8", "solar", "wind"]
LABELS = {"nuclear": "Nuclear", "coal": "Coal", "ccgt": "CCGT", "ct": "CT", "storage4": "Storage (4 h)",
          "storage8": "Storage (8 h)", "solar": "Solar", "wind": "Wind"}
MIN_LABEL_GW = {"capacity": 8.0, "contracted": 3.0}   # thinner segments are not labelled (the CSV has every value)
OUT_NAME = {"capacity": "capacity_comparison.png", "contracted": "contracts_comparison.png"}


def load_result(run_dir: str, regime: str):
    """The saved result JSON of one regime, or None if it is absent (e.g. still running)."""
    hits = glob.glob(os.path.join(run_dir, "**", f"result_{regime}.json"), recursive=True)
    return json.load(open(hits[0])) if hits else None


def gw_by_tech(r: dict, metric: str):
    """Installed (K_z) or contracted (chi_z K_z) capacity in GW by technology."""
    K = {z: max(0.0, r["K"].get(z, 0.0)) for z in TECHS}
    if metric == "capacity":
        return {z: K[z] / 1e3 for z in TECHS}
    chi = r["forward"]["chi"]
    return {z: chi.get(z, 0.0) * K[z] / 1e3 for z in TECHS}


def _ink(fill: str) -> str:
    """Dark or white label text, whichever reads better on this fill."""
    r, g, b = to_rgb(fill)
    return "#1a1a1a" if 0.299 * r + 0.587 * g + 0.114 * b > 0.55 else "white"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric", choices=["capacity", "contracted"], default="capacity")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default="", help="comma-separated scenario keys to draw, e.g. base,g0 (default: all)")
    ap.add_argument("--no-notes", action="store_true", help="omit the footnote (for a paper figure with a caption)")
    a = ap.parse_args()
    keep = set(filter(None, a.only.split(",")))
    unknown = keep - {k for k, *_ in SCENARIOS}
    if unknown:
        ap.error(f"unknown scenario keys {sorted(unknown)}; choose from {[k for k, *_ in SCENARIOS]}")
    scenarios = [(lab, d, desc) for k, lab, d, desc in SCENARIOS if not keep or k in keep]
    out = a.out or os.path.join(ROOT, "results", "figs", "vre_sensitivity", OUT_NAME[a.metric])
    contracted = a.metric == "contracted"
    min_label = MIN_LABEL_GW[a.metric]

    panels, chis, q_bar = [], {}, None
    if not contracted:      # the planner has no contracts
        sp = load_result(os.path.join(RAW, SCENARIOS[0][2]), "SP")
        panels.append(("SP", [("Planner", gw_by_tech(sp, a.metric))]))
    for reg in REGIMES:
        if contracted and "FC" not in reg:
            continue
        bars = []
        for lab, d, _ in scenarios:
            r = load_result(os.path.join(RAW, d), reg)
            if r is None:
                continue
            bars.append((lab, gw_by_tech(r, a.metric)))
            chis[(reg, lab)] = r["forward"]["chi"]
            q_bar = r["q_bar"] / 1e3 if r.get("q_bar") else q_bar
        if bars:
            panels.append((reg, bars))
    used = [z for z in TECHS if any(k[z] > 0.05 for _, bars in panels for _, k in bars)]

    widths = [len(b) for _, b in panels]
    fig, axes = plt.subplots(1, len(panels), sharey=True, figsize=(1.2 + (1.1 if contracted else 0.95) * sum(widths), 5.2),
                             gridspec_kw={"width_ratios": widths, "wspace": 0.10})
    ymax = max(sum(k.values()) for _, bars in panels for _, k in bars)
    for ax, (reg, bars) in zip(axes, panels):
        for i, (lab, k) in enumerate(bars):
            bottom = 0.0
            for z in used:
                if k[z] <= 0:
                    continue
                ax.bar(i, k[z], bottom=bottom, width=0.74, color=TECH_COLORS[z],
                       edgecolor="white", linewidth=1.0, zorder=2)
                if k[z] >= min_label:
                    ax.text(i, bottom + k[z] / 2, f"{k[z]:.0f}", ha="center", va="center",
                            fontsize=7, color=_ink(TECH_COLORS[z]), zorder=3)
                bottom += k[z]
            ax.text(i, bottom + ymax * 0.012, f"{bottom:.0f}", ha="center", va="bottom",
                    fontsize=7.5, fontweight="bold", color="#333333")
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels([lab for lab, _ in bars], fontsize=7.5)
        ax.set_title(REGIME_LABELS.get(reg, reg), fontsize=8.5)
        ax.set_xlim(-0.6, len(bars) - 0.4)
        ax.grid(axis="y", color="#E3E3E3", linewidth=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#999999"); ax.spines["bottom"].set_color("#999999")
        ax.tick_params(colors="#333333", length=0)
    axes[0].set_ylabel(("Contracted capacity χ·K (GW)" if contracted else "Installed capacity (GW)")
                       + "; totals in bold")
    axes[0].set_ylim(0, ymax * 1.08)
    handles = [Patch(facecolor=TECH_COLORS[z], edgecolor="white", label=LABELS[z]) for z in used]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=len(handles),
               frameon=False, fontsize=8.5, title="Stacked bottom to top:", title_fontsize=8)
    present = [lab for _, bars in panels for lab, _ in bars]
    notes = [desc for lab, _, desc in scenarios if lab in present]
    if contracted:
        notes.append(f"Contracted capacity of a technology is its contract share χ times its installed capacity. "
                     f"Every bar sums to the fixed contract quantity $\\bar{{Q}} = {q_bar:.0f}$ GW (70% of the 2025 peak load).")
        notes.append("Only the regimes with SFPFCs have contracts.  "
                     f"Segments under {min_label:.0f} GW are not labelled.")
    else:
        notes.append("Forced and induced runs change only the contract share, so they appear only in regimes "
                     f"with SFPFCs.  Segments under {min_label:.0f} GW are not labelled.")
    notes.append("All runs: τ = \\$100/tCO₂, 2017–2025 weather years, fixed gas price.")
    if not a.no_notes:
        fig.text(0.01, -0.10, "\n".join(notes), fontsize=7, color="#555555", ha="left", va="top")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")

    csv_path = os.path.splitext(out)[0] + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["regime", "scenario"] + [f"{z}_GW" for z in TECHS] + ["total_GW"]
                   + ([f"{z}_chi" for z in TECHS] if contracted else []))
        for reg, bars in panels:
            for lab, k in bars:
                chi = [f"{chis[(reg, lab)].get(z, 0.0):.4f}" for z in TECHS] if contracted else []
                w.writerow([reg, lab.replace("\n", " ")] + [f"{k[z]:.2f}" for z in TECHS]
                           + [f"{sum(k.values()):.2f}"] + chi)
    print(f"wrote {out} and {csv_path}")


if __name__ == "__main__":
    main()
