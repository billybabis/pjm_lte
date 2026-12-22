"""
Publication figures from a directory (or several) of solved results.

Six figure types, all laid out as one panel per gamma, side by side:

``capacity_panels``       stacked installed capacity K_z by regime, total reliability cost overlaid.
``energy_panels``         stacked share of load served by technology, curtailed VRE GWh overlaid.
``contract_panels``       stacked contracted capacity chi_z*K_z, forward price p_hat overlaid.
``reliability_panels``    stacked reliability costs (lost load, flexibility reserve, regulation),
                          lost load GWh overlaid.
``price_panels``          average spot price with the range of weather-year averages; hours
                          per year at VOLL underneath.
``cost_panels``           stacked system-cost components, labelled with the total and the total
                          excl. SCC; emissions underneath.

They answer different questions and should be read together.  Nameplate MW are not comparable
across technologies with different capacity factors, so the total height of a capacity bar is
not a meaningful quantity -- a mix that swaps wind for gas gets shorter without serving less
load.  The energy panels are the ones whose columns genuinely sum to 100 % of load.

Reads the ``row_<regime>.json`` files written by ``run``/``sweep`` (see cli.py), so it works
equally on a local run and on a directory of artifacts downloaded from the CI matrix.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

log = logging.getLogger("eq_model")

# Colour-blind-safe qualitative palette (Okabe-Ito), assigned by technology so that a
# technology keeps its colour across every figure in the paper.
TECH_COLORS: Dict[str, str] = {
    "nuclear":  "#CC79A7",
    "coal":     "#000000",
    "ccgt":     "#0072B2",
    "ct":       "#56B4E9",
    "solar":    "#E69F00",
    "wind":     "#009E73",
    "storage4": "#D55E00",
    "storage8": "#8C4A00",
}
# Stacking order, bottom to top: firm thermal, then variable, then storage.
TECH_ORDER: List[str] = ["nuclear", "coal", "ccgt", "ct", "solar", "wind", "storage4", "storage8"]

TECH_LABELS: Dict[str, str] = {
    "nuclear": "Nuclear", "coal": "Coal", "ccgt": "CCGT", "ct": "CT",
    "solar": "Solar", "wind": "Wind", "storage4": "Storage (4 h)", "storage8": "Storage (8 h)",
}

CURT_COLOR = "#444444"
LOST_LOAD_COLOR = "#B22222"       # unserved energy: a share of load that no technology served


def _require_mpl():
    try:
        import matplotlib
    except ImportError as e:                                   # pragma: no cover
        raise SystemExit("plotting needs matplotlib: pip install matplotlib") from e
    matplotlib.use("Agg")                                      # no display on CI runners
    import matplotlib.pyplot as plt
    return plt


def _tech_columns(df: pd.DataFrame) -> List[str]:
    """Technologies present in the table, in TECH_ORDER, dropping any that are zero everywhere."""
    present = [z for z in TECH_ORDER if f"K_{z}_MW" in df.columns]
    present += [c[2:-3] for c in df.columns
                if c.startswith("K_") and c.endswith("_MW") and c[2:-3] not in present]
    keep = []
    for z in present:
        k = df[f"K_{z}_MW"].to_numpy(dtype=float)
        if np.nanmax(np.abs(k)) > 1.0:                         # ignore numerically-zero technologies
            keep.append(z)
    return keep


def _gamma_col(df: pd.DataFrame) -> str:
    """Group panels by the gamma the run was launched with.  The planner regime SP is
    risk-neutral by construction and report gamma=0 in every run, so grouping on their own
    ``gamma`` would drop them from every panel but the first."""
    return "gamma_requested" if "gamma_requested" in df.columns else "gamma"


def _curtailment_hours(df: pd.DataFrame) -> Optional[np.ndarray]:
    if "curt_hours_any_mean" in df.columns:
        return df["curt_hours_any_mean"].to_numpy(dtype=float)
    per_tech = [c for c in df.columns if c.startswith("curt_hours_") and c.endswith("_mean")
                and c != "curt_hours_any_mean"]
    if per_tech:
        # No union available (older results): the max over technologies is the tightest
        # lower bound on the number of hours with any curtailment.
        log.warning("no curt_hours_any_mean column; using max over %s as a lower bound", per_tech)
        return df[per_tech].max(axis=1).to_numpy(dtype=float)
    return None


def _panel_figure(n: int, panel_width: float, height: float):
    plt = _require_mpl()
    fig, axes = plt.subplots(1, n, figsize=(panel_width * n, height), sharey=True, squeeze=False)
    return fig, axes[0]


# ---------------------------------------------------------------------------
# regime axis, shared by every figure
# ---------------------------------------------------------------------------

# Spelled-out regime names, one policy component per line.
REGIME_LABELS: Dict[str, str] = {
    "SP": "Social Planner",
    "DM": "Decent. Market",
    "DM-FC": "Decent. Market\nForward Contracts",
    "DM-tau": "Decent. Market\nCarbon Price",
    "DM-FC-tau": "Decent. Market\nForward Contracts\nCarbon Price",
}
# The two benchmarks first (the planner, and the market design meant to replicate it), then the rest.
REGIME_ORDER: List[str] = ["SP", "DM-FC-tau", "DM", "DM-FC", "DM-tau"]
BENCHMARK_REGIMES = ("SP", "DM-FC-tau")
DIVIDER_GAP = 0.4            # extra x-space (in bar slots) opened up at the benchmark divider
DIVIDER_COLOR = "#C8C8C8"


def _order_regimes(present: Sequence[str], regimes: Optional[Sequence[str]] = None) -> List[str]:
    """Bar order: ``regimes`` if given, else REGIME_ORDER, then anything else found."""
    if regimes is not None:
        return list(regimes)
    present = list(dict.fromkeys(str(r) for r in present))
    return [r for r in REGIME_ORDER if r in present] + [r for r in present if r not in REGIME_ORDER]


def _has_divider(order: Sequence[str]) -> bool:
    return len(order) > 2 and tuple(order[:2]) == BENCHMARK_REGIMES


def _bar_positions(order: Sequence[str]) -> np.ndarray:
    """Bar x positions; the bars after the benchmark pair shift right to open space for the divider."""
    x = np.arange(len(order), dtype=float)
    if _has_divider(order):
        x[2:] += DIVIDER_GAP
    return x


def _divider(ax, x, order: Sequence[str]):
    if _has_divider(order):
        ax.axvline((x[1] + x[2]) / 2, color=DIVIDER_COLOR, linewidth=0.8, zorder=3)


def _staggered_labels(ax, x, regimes, fontsize: float = 7.5, pad: float = 9.0, drop: float = 16.0):
    """Horizontal, multi-line regime names, each tied to its bar by a thin leader line; every
    other label hangs ``drop`` points lower so neighbouring labels never collide.  Drawn as
    annotations because matplotlib rebuilds tick objects at draw time (per-tick tweaks are lost)."""
    ax.set_xticks(x)
    ax.set_xticklabels([])
    ax.tick_params(axis="x", length=0)
    for i, (xi, r) in enumerate(zip(x, regimes)):
        off = pad + (drop if i % 2 else 0.0)
        ax.annotate(REGIME_LABELS.get(r, r), xy=(xi, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, -off), textcoords="offset points", ha="center", va="top",
                    fontsize=fontsize, linespacing=1.15, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color="#BBBBBB", linewidth=0.6,
                                    shrinkA=1, shrinkB=0))


def _panel_title(g: float, n_panels: int) -> str:
    """No title on a single panel: the scenario (gamma, tau) belongs in the caption, since gamma
    can be technology-specific and a bare "gamma = x" would misstate it.  Several panels still
    need telling apart, so they keep a gamma label."""
    return rf"$\gamma$ = {g:g}" if n_panels > 1 else ""


def _style_panel(ax, x, labels, g: float, n_panels: int = 1):
    labels = [str(s) for s in labels]
    _staggered_labels(ax, x, labels)
    _divider(ax, x, labels)
    ax.set_title(_panel_title(g, n_panels), fontsize=11, pad=14)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _panel_legend(fig, handles, labels, title: Optional[str], ncol: Optional[int] = None):
    # Lay out the panels first, then hang the legend below the figure: it can then never collide
    # with (rotated) regime labels, and savefig(bbox_inches="tight") grows the canvas to fit it.
    if title:
        fig.suptitle(title, fontsize=12)
    import warnings
    with warnings.catch_warnings():         # twin axes: matplotlib warns but lays them out fine
        warnings.filterwarnings("ignore", message=".*not compatible with tight_layout.*")
        fig.tight_layout(rect=(0, 0, 1, 0.97 if title else 1.0))
    # Hang the legend just below the lowest artist (the staggered regime labels reach below the
    # figure's bottom edge, by an amount that depends on the figure height).
    renderer = fig.canvas.get_renderer()
    low = min(ax.get_tightbbox(renderer).y0 for ax in fig.axes)
    y = min(0.0, fig.transFigure.inverted().transform((0, low))[1]) - 8.0 / (fig.get_figheight() * 72)
    fig.legend(handles, labels, loc="upper center", ncol=ncol or min(len(labels), 3), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, y))


def _panel_setup(df: pd.DataFrame, gammas, regimes):
    """Shared filtering/ordering for both figure types."""
    if regimes is not None:
        df = df[df["regime"].isin(list(regimes))]
    if not len(df):
        raise SystemExit("nothing to plot after filtering")
    gcol = _gamma_col(df)
    gs = list(gammas) if gammas is not None else sorted(df[gcol].unique())
    missing = [g for g in gs if not (df[gcol] == g).any()]
    if missing:
        raise SystemExit(f"no rows for gamma={missing}; present: {sorted(df[gcol].unique())}")
    bar_order = _order_regimes(df["regime"].astype(str), regimes)
    return df, gcol, gs, bar_order


def _panel_rows(df: pd.DataFrame, gcol: str, g: float, bar_order: List[str]) -> pd.DataFrame:
    sub = df[df[gcol] == g].copy()
    sub["regime"] = sub["regime"].astype(str)
    return sub.set_index("regime").reindex(bar_order)      # missing regimes keep their slot


def energy_panels(df: pd.DataFrame, gammas: Optional[Sequence[float]] = None,
                  regimes: Optional[Sequence[str]] = None, out: str = "energy.png",
                  title: Optional[str] = None, panel_width: float = 3.4, height: float = 4.0,
                  dpi: int = 300, show_curtailment: bool = True):
    """Share of load served, stacked by technology, one panel per gamma.

    Columns sum to 100 % of load: every technology's generation plus any unserved energy.
    Storage is *net* of round-trip losses, so its segment is negative and is drawn below the
    axis rather than stacked on top -- charging consumes more than discharging returns.
    Curtailed VRE energy (GWh/yr, all VRE technologies) goes on the secondary axis.
    """
    plt = _require_mpl()
    df, gcol, gs, bar_order = _panel_setup(df, gammas, regimes)

    techs = [z for z in TECH_ORDER if f"share_{z}" in df.columns]
    techs += [c[6:] for c in df.columns if c.startswith("share_") and c[6:] not in techs
              and c[6:] != "lost_load"]
    techs = [z for z in techs if np.nanmax(np.abs(df[f"share_{z}"].to_numpy(dtype=float))) > 1e-4]
    has_ll = ("share_lost_load" in df.columns
              and np.nanmax(df["share_lost_load"].to_numpy(dtype=float)) > 1e-6)

    fig, axes = _panel_figure(len(gs), panel_width, height)
    curt_cols = [c for c in df.columns if c.startswith("curt_GWh_") and c.endswith("_mean")]
    curt_all = df[curt_cols].sum(axis=1, min_count=1).to_numpy(dtype=float) if curt_cols else None
    curt_max = float(np.nanmax(curt_all)) if (
        curt_all is not None and show_curtailment and np.isfinite(curt_all).any()) else 0.0
    twins = []

    for ax, g in zip(axes, gs):
        sub = _panel_rows(df, gcol, g, bar_order)
        x = _bar_positions(bar_order)
        pos = np.zeros(len(sub)); neg = np.zeros(len(sub))
        for z in techs + (["lost_load"] if has_ll else []):
            v = np.nan_to_num(sub[f"share_{z}"].to_numpy(dtype=float), nan=0.0) * 100.0
            color = LOST_LOAD_COLOR if z == "lost_load" else TECH_COLORS.get(z, "#999999")
            label = "Unserved energy" if z == "lost_load" else TECH_LABELS.get(z, z)
            up, dn = np.clip(v, 0, None), np.clip(v, None, 0)
            ax.bar(x, up, bottom=pos, width=0.68, color=color, edgecolor="white",
                   linewidth=0.4, label=label, zorder=2)
            pos += up
            if (dn < 0).any():                             # storage net consumption
                ax.bar(x, dn, bottom=neg, width=0.68, color=color, edgecolor="white",
                       linewidth=0.4, zorder=2)
                neg += dn
        ax.axhline(0, color="#333333", linewidth=0.8, zorder=3)
        _style_panel(ax, x, sub.index, g, len(gs))

        if show_curtailment and curt_cols:
            curt = np.nan_to_num(sub[curt_cols].sum(axis=1, min_count=1).to_numpy(dtype=float), nan=0.0)
            tw = ax.twinx()
            tw.plot(x, curt, linestyle="none", marker="D", markersize=5.5, color=CURT_COLOR,
                    markeredgecolor="white", markeredgewidth=0.7, zorder=4, clip_on=False)
            top = max(curt_max * 1.25, 1.0)
            tw.set_ylim(-0.045 * top, top)                 # keep a zero marker off the tick labels
            tw.spines["top"].set_visible(False)
            twins.append(tw)

    axes[0].set_ylabel("Share of load served (%)")
    for tw in twins[:-1]:
        tw.set_yticklabels([])
    if twins:
        twins[-1].set_ylabel("Curtailed VRE (GWh/yr)", color=CURT_COLOR)
        twins[-1].tick_params(axis="y", colors=CURT_COLOR)

    handles, labels = axes[0].get_legend_handles_labels()
    if twins:
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], linestyle="none", marker="D", markersize=5.5, color=CURT_COLOR))
        labels.append("Curtailed VRE, GWh/yr (right axis)")
    _panel_legend(fig, handles, labels, title)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s (%d panel(s), %d technologies)", out, len(gs), len(techs))
    return out


def contract_panels(df: pd.DataFrame, gammas: Optional[Sequence[float]] = None,
                    regimes: Optional[Sequence[str]] = None, out: str = "contracts.png",
                    title: Optional[str] = None, capacity_unit: str = "GW",
                    panel_width: float = 3.4, height: float = 4.0, dpi: int = 300,
                    show_price: bool = True, show_empty: bool = False):
    """Contracted capacity Q_z = chi_z * K_z, stacked by technology, one panel per gamma.

    The forward market clears at sum_z Q_z = Q_bar, so every contracting regime's bar has the
    same height and the figure is about the *mix*: which technologies take the fixed pool of
    contracts, and how that reallocates as agents become more risk averse.  The forward
    clearing price p_hat goes on the secondary axis.

    Planner (SP) and merchant (DM, DM-tau) regimes have no forward market -- chi_z = 0 by
    construction -- so they carry no information here and are omitted.  ``show_empty=True``
    keeps their slots, labelled, when the regime axis must line up with the capacity and
    energy figures.
    """
    plt = _require_mpl()
    df, gcol, gs, bar_order = _panel_setup(df, gammas, regimes)

    chi_techs = [z for z in TECH_ORDER if f"chi_{z}" in df.columns and f"K_{z}_MW" in df.columns]
    if not chi_techs:
        raise SystemExit("no chi_* columns found; these results predate the contract reporting")
    scale = 1e-3 if capacity_unit.upper() == "GW" else 1.0
    q = {z: (df[f"chi_{z}"].to_numpy(dtype=float) * df[f"K_{z}_MW"].to_numpy(dtype=float))
         for z in chi_techs}
    chi_techs = [z for z in chi_techs if np.nanmax(np.abs(q[z])) > 1.0]
    q_bar = float(np.nanmax(df["Q_bar_MW"].to_numpy(dtype=float))) * scale if "Q_bar_MW" in df else 0.0

    # Planner and merchant regimes have no forward market at all, so a bar for them would be
    # empty by construction rather than by outcome.  Drop them unless asked to keep the slot.
    if not show_empty:
        contracted = df.assign(_q=sum(q[z] for z in chi_techs)).groupby(
            df["regime"].astype(str))["_q"].max()
        keep = [r for r in bar_order if contracted.get(r, 0.0) > 1.0]
        dropped = [r for r in bar_order if r not in keep]
        if dropped:
            log.info("contract figure: no forward market in %s; omitted (pass show_empty to keep "
                     "the slots)", ", ".join(dropped))
        if not keep:
            raise SystemExit("no regime in this selection has a forward market (chi = 0 everywhere); "
                             "the contract figure needs DM-FC or DM-FC-tau")
        bar_order = keep

    fig, axes = _panel_figure(len(gs), panel_width, height)
    p_all = df["p_hat"].to_numpy(dtype=float) if ("p_hat" in df.columns and show_price) else None
    p_max = float(np.nanmax(p_all)) if p_all is not None and np.isfinite(p_all).any() else 0.0
    twins = []

    for ax, g in zip(axes, gs):
        sub = _panel_rows(df, gcol, g, bar_order)
        x = _bar_positions(bar_order)
        bottom = np.zeros(len(sub))
        for z in chi_techs:
            v = np.nan_to_num(sub[f"chi_{z}"].to_numpy(dtype=float), nan=0.0) *                 np.nan_to_num(sub[f"K_{z}_MW"].to_numpy(dtype=float), nan=0.0) * scale
            v = np.clip(v, 0.0, None)
            ax.bar(x, v, bottom=bottom, width=0.68, color=TECH_COLORS.get(z, "#999999"),
                   edgecolor="white", linewidth=0.4, label=TECH_LABELS.get(z, z), zorder=2)
            bottom += v
        if q_bar > 0:
            ax.axhline(q_bar, color="#333333", linewidth=0.9, linestyle=(0, (4, 3)), zorder=3)
        # Say why a bar is empty: no forward market is a regime property, not missing data.
        for i, r in enumerate(sub.index):
            if bottom[i] <= 1e-9 * max(q_bar, 1.0):
                ax.text(x[i], q_bar * 0.5 if q_bar else 0.5, "no forward market", rotation=90,
                        ha="center", va="center", fontsize=7.5, color="#888888", zorder=4)
        _style_panel(ax, x, sub.index, g, len(gs))

        if p_all is not None:
            tw = ax.twinx()
            ph = sub["p_hat"].to_numpy(dtype=float)
            tw.plot(x, np.where(np.isfinite(ph), ph, np.nan), linestyle="none", marker="o",
                    markersize=5.0, color=CURT_COLOR, markeredgecolor="white",
                    markeredgewidth=0.7, zorder=4, clip_on=False)
            top = max(p_max * 1.25, 1.0)
            tw.set_ylim(-0.045 * top, top)
            tw.spines["top"].set_visible(False)
            twins.append(tw)

    axes[0].set_ylabel(f"Contracted capacity $Q_z$ ({capacity_unit})")
    for tw in twins[:-1]:
        tw.set_yticklabels([])
    if twins:
        twins[-1].set_ylabel(r"Forward price $\hat{p}$ (\$/MWh)", color=CURT_COLOR)
        twins[-1].tick_params(axis="y", colors=CURT_COLOR)

    handles, labels = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    if q_bar > 0:
        handles.append(Line2D([], [], color="#333333", linewidth=0.9, linestyle=(0, (4, 3))))
        labels.append(r"$\bar{Q}$" + f" = {q_bar:,.0f} {capacity_unit} (contract pool)")
    if twins:
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=5.0, color=CURT_COLOR))
        labels.append(r"$\hat{p}$ (right axis)")
    _panel_legend(fig, handles, labels, title)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s (%d panel(s), %d technologies)", out, len(gs), len(chi_techs))
    return out


RELIABILITY_COLOR = "#B22222"


def _reliability_total(df: pd.DataFrame) -> Optional[np.ndarray]:
    """Total reliability cost, $M/yr: lost load at VOLL plus VRE-driven reserve costs (the
    components the reliability figure stacks).  NaN for an absent regime."""
    if "cost_lost_load_$bn" not in df.columns:
        return None
    ll = df["cost_lost_load_$bn"].to_numpy(dtype=float)
    if "cost_reliability_psi_$bn" in df.columns:
        res = np.nan_to_num(df["cost_reliability_psi_$bn"].to_numpy(dtype=float), nan=0.0)
    else:
        res = sum((np.nan_to_num(df[c].to_numpy(dtype=float), nan=0.0)
                   for c in ("cost_reliability_flex_$bn", "cost_reliability_reg_$bn") if c in df.columns),
                  np.zeros(len(df)))
    return (ll + res) * 1e3


def capacity_panels(df: pd.DataFrame, gammas: Optional[Sequence[float]] = None,
                    regimes: Optional[Sequence[str]] = None, out: str = "capacity.png",
                    title: Optional[str] = None, capacity_unit: str = "GW",
                    panel_width: float = 3.4, height: float = 4.0, dpi: int = 300,
                    show_reliability: bool = True):
    """Stacked capacity bars by regime, one panel per gamma, total reliability cost ($M/yr:
    lost load + reserves) on the right axis.

    Bars run SP, DM-FC-tau | DM, DM-FC, DM-tau unless ``regimes`` gives an order; a divider
    separates the two benchmarks from the rest.  Panels share both axes so bars and markers
    compare across gammas; only the right-most panel labels the right axis.
    """
    plt = _require_mpl()

    if regimes is not None:
        df = df[df["regime"].isin(list(regimes))]
    if not len(df):
        raise SystemExit("nothing to plot after filtering")
    gcol = _gamma_col(df)
    gs = list(gammas) if gammas is not None else sorted(df[gcol].unique())
    missing = [g for g in gs if not (df[gcol] == g).any()]
    if missing:
        raise SystemExit(f"no rows for gamma={missing}; present: {sorted(df[gcol].unique())}")
    # Every panel shows the same regimes in the same slots, so bars line up across gammas.
    bar_order = _order_regimes(df["regime"].astype(str), regimes)

    techs = _tech_columns(df)
    scale = 1e-3 if capacity_unit.upper() == "GW" else 1.0

    fig, axes = plt.subplots(1, len(gs), figsize=(panel_width * len(gs), height),
                             sharey=True, squeeze=False)
    axes = axes[0]
    # Common right-hand axis limit so reliability markers are comparable across panels.
    rel_all = _reliability_total(df) if show_reliability else None
    rel_max = float(np.nanmax(rel_all)) if rel_all is not None and np.isfinite(rel_all).any() else 0.0
    twins = []

    for ax, g in zip(axes, gs):
        sub = df[df[gcol] == g].copy()
        sub["regime"] = sub["regime"].astype(str)
        sub = sub.set_index("regime").reindex(bar_order)          # missing regimes keep their slot
        absent = [r for r in bar_order if sub[f"K_{techs[0]}_MW"].isna().get(r, True)]
        if absent:
            log.warning("gamma=%g has no rows for %s; leaving those slots empty", g, absent)
        x = _bar_positions(bar_order)
        bottom = np.zeros(len(sub))
        for z in techs:
            v = sub[f"K_{z}_MW"].to_numpy(dtype=float) * scale
            v = np.clip(np.nan_to_num(v, nan=0.0), 0.0, None)  # tiny negative LP values; absent = 0
            ax.bar(x, v, bottom=bottom, width=0.68, color=TECH_COLORS.get(z, "#999999"),
                   edgecolor="white", linewidth=0.4, label=TECH_LABELS.get(z, z), zorder=2)
            bottom += v
        _style_panel(ax, x, sub.index, g, len(gs))

        if show_reliability:
            rel = _reliability_total(sub.reset_index())
            if rel is not None:
                twins.append(_right_markers(ax, x, rel, rel_max, "D", RELIABILITY_COLOR))

    axes[0].set_ylabel(f"Installed capacity ({capacity_unit})")
    _label_right_axis(twins, "Reliability cost ($M/yr)", RELIABILITY_COLOR)

    handles, labels = axes[0].get_legend_handles_labels()
    if twins:
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], linestyle="none", marker="D", markersize=5.5, color=RELIABILITY_COLOR))
        labels.append("Total reliability cost, $M/yr (right axis)")
    _panel_legend(fig, handles, labels, title)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s (%d panel(s), %d technologies)", out, len(gs), len(techs))
    return out


# ---------------------------------------------------------------------------
# reliability, prices, costs
# ---------------------------------------------------------------------------

# Colours for cost components (distinct from the technology palette).
RELIABILITY_PARTS = [("cost_lost_load_$bn", "Lost load (VOLL x unserved energy)", LOST_LOAD_COLOR),
                     ("cost_reliability_flex_$bn", "Flexibility reserve (firming)", "#6A3D9A"),
                     ("cost_reliability_reg_$bn", "Regulation (balancing)", "#B9A3D0")]
# (column, label, colour, hatch); carbon is hatched to mark it as an external cost valued at the SCC.
COST_PARTS = [("cost_capex_annualized_$bn", "Capital", "#1F4E79", None),
              ("cost_variable_om_fuel_$bn", "Fuel + variable O&M", "#5B9BD5", None),
              ("cost_lost_load_$bn", "Lost load", LOST_LOAD_COLOR, None),
              ("cost_reliability_psi_$bn", "Reserves (flexibility + regulation)", "#8E6BBF", None),
              ("cost_carbon_at_tau_welfare_$bn", "Carbon at SCC", "#E3A33B", "///")]
EMISSIONS_COLOR = "#2E8B57"


def _right_markers(ax, x, vals, top, marker, color):
    """Markers on a twin axis with a shared upper limit, so they compare across panels."""
    tw = ax.twinx()
    tw.plot(x, vals, linestyle="none", marker=marker, markersize=5.5, color=color,
            markeredgecolor="white", markeredgewidth=0.7, zorder=4, clip_on=False)
    top = max(top * 1.25, 1e-9)
    tw.set_ylim(-0.045 * top, top)                     # keep a zero marker off the tick labels
    tw.spines["top"].set_visible(False)
    return tw


def _label_right_axis(twins, label, color):
    for tw in twins[:-1]:
        tw.set_yticklabels([])
    if twins:
        twins[-1].set_ylabel(label, color=color)
        twins[-1].tick_params(axis="y", colors=color)


def _stacked(ax, x, sub, parts, scale):
    bottom = np.zeros(len(x))
    for col, label, color in parts:
        v = np.clip(np.nan_to_num(sub[col].to_numpy(dtype=float), nan=0.0) * scale, 0.0, None)
        ax.bar(x, v, bottom=bottom, width=0.68, color=color, edgecolor="white", linewidth=0.4,
               label=label, zorder=2)
        bottom += v
    return bottom


def reliability_panels(df: pd.DataFrame, gammas: Optional[Sequence[float]] = None,
                       regimes: Optional[Sequence[str]] = None, out: str = "reliability.png",
                       title: Optional[str] = None, panel_width: float = 3.4, height: float = 4.0,
                       dpi: int = 300):
    """Reliability costs by regime, $M/yr, stacked: lost load valued at VOLL, and the reserve
    costs caused by VRE (flexibility reserve and regulation).  Lost load in GWh/yr on the right.

    The load-driven regulation requirement (1 % of load) is identical in every regime and is
    not part of system cost, so it is not shown.  Results written before the flexibility /
    regulation split was recorded show the reserve cost as one segment."""
    plt = _require_mpl()
    df, gcol, gs, bar_order = _panel_setup(df, gammas, regimes)
    parts = [p for p in RELIABILITY_PARTS if p[0] in df.columns]
    if "cost_reliability_flex_$bn" not in df.columns and "cost_reliability_psi_$bn" in df.columns:
        log.info("reliability figure: no flexibility/regulation split in these results; "
                 "showing the reserve cost as one segment")
        parts = [RELIABILITY_PARTS[0],
                 ("cost_reliability_psi_$bn", "Reserves (flexibility + regulation)", "#6A3D9A")]
    ll_col = "lost_load_GWh_mean" if "lost_load_GWh_mean" in df.columns else None
    ll_max = float(np.nanmax(df[ll_col].to_numpy(dtype=float))) if ll_col else 0.0

    fig, axes = _panel_figure(len(gs), panel_width, height)
    twins = []
    for ax, g in zip(axes, gs):
        sub = _panel_rows(df, gcol, g, bar_order)
        x = _bar_positions(bar_order)
        _stacked(ax, x, sub, parts, 1e3)                # $bn -> $M
        _style_panel(ax, x, sub.index, g, len(gs))
        if ll_col:
            twins.append(_right_markers(ax, x, sub[ll_col].to_numpy(dtype=float), ll_max, "D", CURT_COLOR))
    axes[0].set_ylabel("Reliability cost ($M/yr)")
    _label_right_axis(twins, "Lost load (GWh/yr)", CURT_COLOR)

    handles, labels = axes[0].get_legend_handles_labels()
    if twins:
        from matplotlib.lines import Line2D
        handles.append(Line2D([], [], linestyle="none", marker="D", markersize=5.5, color=CURT_COLOR))
        labels.append("Lost load, GWh/yr (right axis)")
    _panel_legend(fig, handles, labels, title, ncol=1)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s (%d panel(s))", out, len(gs))
    return out


def _two_row_figure(n: int, panel_width: float, height: float, ratio=(3, 1.3)):
    """One column per gamma, a main row on top and a smaller row underneath; rows share x."""
    plt = _require_mpl()
    fig, axes = plt.subplots(2, n, figsize=(panel_width * n, height), sharex="col", sharey="row",
                             squeeze=False, gridspec_kw=dict(height_ratios=list(ratio), hspace=0.08))
    return fig, axes[0], axes[1]


def _style_rows(top, bottom, x, labels, g: float, n_panels: int = 1):
    """Gamma title (several panels only) and gridlines on the top row, regime labels on the
    bottom row only; the benchmark divider runs through both rows."""
    labels = [str(s) for s in labels]
    _style_panel(bottom, x, labels, g, n_panels)
    bottom.set_title("")
    _divider(top, x, labels)
    top.set_title(_panel_title(g, n_panels), fontsize=11, pad=14)
    top.grid(axis="y", color="#DDDDDD", linewidth=0.6, zorder=0)
    top.set_axisbelow(True)
    top.tick_params(axis="x", length=0)
    for side in ("top", "right"):
        top.spines[side].set_visible(False)


def cost_panels(df: pd.DataFrame, gammas: Optional[Sequence[float]] = None,
                regimes: Optional[Sequence[str]] = None, out: str = "costs.png",
                title: Optional[str] = None, panel_width: float = 4.2, height: float = 5.2,
                dpi: int = 300):
    """System cost by regime, $bn/yr, stacked: capital, fuel + variable O&M, lost load,
    reserves, and (hatched) carbon valued at the SCC.  Each bar is labelled with its total and,
    underneath, the total excluding the SCC.  Emissions (Mt CO2/yr) in a row of bars below."""
    plt = _require_mpl()
    df, gcol, gs, bar_order = _panel_setup(df, gammas, regimes)
    parts = [p for p in COST_PARTS if p[0] in df.columns]
    has_em = "emissions_Mt_mean" in df.columns

    fig, tops, bottoms = _two_row_figure(len(gs), panel_width, height)
    for top, bottom, g in zip(tops, bottoms, gs):
        sub = _panel_rows(df, gcol, g, bar_order)
        x = _bar_positions(bar_order)
        base = np.zeros(len(x))
        excl_scc = np.zeros(len(x))
        for col, label, color, hatch in parts:
            v = np.clip(np.nan_to_num(sub[col].to_numpy(dtype=float), nan=0.0), 0.0, None)
            top.bar(x, v, bottom=base, width=0.68, color=color, edgecolor="white", linewidth=0.4,
                    hatch=hatch, label=label, zorder=2)
            base += v
            if col != "cost_carbon_at_tau_welfare_$bn":
                excl_scc += v
        ymax = float(np.nanmax(base)) if len(base) else 1.0
        for xi, tot, ex in zip(x, base, excl_scc):
            if tot > 0:
                show_ex = tot - ex > 0.05 * ymax            # only when the SCC part is visible
                # The total sits above the bar, and also clear of the "excl. SCC" box (~12 % of
                # the axis tall) when a short carbon segment would put the two on top of each other.
                y_tot = max(tot + 0.015 * ymax, ex + 0.14 * ymax) if show_ex else tot + 0.015 * ymax
                top.text(xi, y_tot, f"{tot:.1f}", ha="center", va="bottom", fontsize=8,
                         fontweight="bold", zorder=6)
                if show_ex:
                    top.text(xi, ex + 0.02 * ymax, f"{ex:.1f}\nexcl. SCC", ha="center", va="bottom",
                             fontsize=6.5, color="#222222", linespacing=1.0, zorder=6,
                             bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))
        if has_em:
            em = np.nan_to_num(sub["emissions_Mt_mean"].to_numpy(dtype=float), nan=0.0)
            bottom.bar(x, em, width=0.68, color=EMISSIONS_COLOR, zorder=2)
            for xi, e in zip(x, em):
                bottom.text(xi, e, f"{e:.0f}", ha="center", va="bottom", fontsize=7, zorder=6)
        _style_rows(top, bottom, x, sub.index, g, len(gs))
    tops[0].set_ylabel("System cost ($bn/yr)")
    bottoms[0].set_ylabel("Emissions\n(Mt CO$_2$/yr)")
    for ax in list(tops) + list(bottoms):
        ax.margins(y=0.15)

    handles, labels = tops[0].get_legend_handles_labels()
    _panel_legend(fig, handles, labels, title)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s (%d panel(s))", out, len(gs))
    return out


def load_price_curves(dirs: Sequence[str]) -> List[Dict]:
    """Hourly prices for every solved regime under ``dirs``: the ``prices_<suffix>.npz`` next to
    each ``row_<suffix>.json``, with regime, gamma and the row itself attached."""
    import glob
    import json
    import os
    out = []
    for d in dirs:
        for fn in sorted(glob.glob(os.path.join(d, "**", "row_*.json"), recursive=True)):
            pfn = os.path.join(os.path.dirname(fn), "prices_" + os.path.basename(fn)[4:-5] + ".npz")
            with open(fn) as fh:
                row = json.load(fh)
            if not os.path.exists(pfn):
                log.warning("no prices file for %s (%s); skipped in the price figure", row.get("regime"), fn)
                continue
            with np.load(pfn) as z:
                price = np.asarray(z["price"], dtype=float)
            out.append(dict(regime=str(row["regime"]), gamma=row.get("gamma_requested", row.get("gamma")),
                            price=price, row=row))
    return out


def price_panels(curves: List[Dict], gammas: Optional[Sequence[float]] = None,
                 regimes: Optional[Sequence[str]] = None, out: str = "prices.png",
                 title: Optional[str] = None, panel_width: float = 4.2, height: float = 5.2,
                 dpi: int = 300):
    """Spot prices by regime.  Top: average price over all hours of the 9 weather years (bar,
    labelled), with a whisker from the cheapest to the most expensive weather year's average --
    the year-to-year volatility investors face.  Bottom: hours per year at VOLL.  The hourly
    maximum is VOLL in every regime with any scarcity, so its frequency is what differs."""
    plt = _require_mpl()
    if regimes is not None:
        curves = [c for c in curves if c["regime"] in set(regimes)]
    if not curves:
        raise SystemExit("no price files (prices_*.npz) found for the selected regimes")
    gs = list(gammas) if gammas is not None else sorted({c["gamma"] for c in curves})
    order = _order_regimes([c["regime"] for c in curves], regimes)

    fig, tops, bottoms = _two_row_figure(len(gs), panel_width, height)
    for top, bottom, g in zip(tops, bottoms, gs):
        here = {c["regime"]: c for c in curves if c["gamma"] == g}
        x = _bar_positions(order)
        mean = np.full(len(order), np.nan); lo = mean.copy(); hi = mean.copy(); voll = mean.copy()
        for i, r in enumerate(order):
            if r not in here:
                continue
            p, row = here[r]["price"], here[r]["row"]
            annual = p.mean(axis=1)                     # each weather year's average price
            mean[i], lo[i], hi[i] = p.mean(), annual.min(), annual.max()
            voll[i] = float(row.get("hours_at_VOLL", np.nan)) / p.shape[0]
        top.bar(x, np.nan_to_num(mean), width=0.68, color="#0072B2", zorder=2, label="Average price")
        top.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor="#222222",
                     elinewidth=1.1, capsize=4, zorder=3, label="Range of weather-year averages")
        for xi, m, h in zip(x, mean, hi):
            if np.isfinite(m):                          # average above the whisker, out of its way
                top.text(xi, h, f"{m:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold", zorder=4)
        bottom.bar(x, np.nan_to_num(voll), width=0.68, color=LOST_LOAD_COLOR, zorder=2)
        for xi, v in zip(x, voll):
            if np.isfinite(v):
                bottom.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7, zorder=6)
        _style_rows(top, bottom, x, order, g, len(gs))
    tops[0].set_ylabel("Spot price ($/MWh)")
    bottoms[0].set_ylabel("Hours/yr\nat VOLL")
    for ax in list(tops) + list(bottoms):
        ax.margins(y=0.15)

    handles, labels = tops[0].get_legend_handles_labels()
    _panel_legend(fig, handles, labels, title)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote %s (%d panel(s))", out, len(gs))
    return out
