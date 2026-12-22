"""
Agent-side economics for the decentralised market (empirical_model_setup.tex,
"Decentralized market").

Linearisation of the contract term
----------------------------------
The profit term (p_hat - p_hy) * lambda_h * chi_z * K_z is bilinear in (chi_z, K_z).
Defining the *contracted capacity* Q_z := chi_z K_z (0 <= Q_z <= K_z) makes every
agent's problem an LP in (K_z, Q_z, q...) for given prices, and the forward clearing
sum_z chi_z K_z = Q_bar becomes sum_z Q_z = Q_bar.  chi_z = Q_z / K_z is recovered
afterwards.  This is the "chi tweak" that keeps the model linear.

Because each agent's problem is positively homogeneous of degree one in (K_z, Q_z),
its optimal value is 0 (K_z = 0) or +inf, and a competitive equilibrium requires the
*per-MW risk-adjusted profit* to be exactly zero for every active technology and
non-positive for inactive ones:

    rho_z^*(K, p_hat) := max_{chi in [0,1]} [ mean_y pi_zy(chi) - gamma * Var_y pi_zy(chi) ] = 0,
    pi_zy(chi) = m_zy(K) - I_z + s_zy(p_hat) * chi ,
    s_zy      = Lambda * (p_hat - a_z) - Pbar_y ,   Lambda = sum_h lambda_h ,  Pbar_y = sum_h lambda_h p_hy ,

where m_zy(K) is the spot margin per MW of z in year y at the competitive dispatch
given K, and a_z is the E-SFPFC-RA markdown ($/MWh, VRE only when reliability is "priced"; no current regime uses it).  The variance is taken
with profits in $M per MW-yr (see ``rho``), so gamma has units 1/($M per MW-yr).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .lp import StorageArbitrageLP
from .panel import HourlyPanel
from .params import ModelParams

log = logging.getLogger("eq_model")


# ---------------------------------------------------------------------------
# risk measure  rho(Pi) = mean_y Pi_y - gamma * Var_y Pi_y      (eq. rho)
# ---------------------------------------------------------------------------

# Profits are in $/MW-yr; the variance is measured in ($M/MW-yr)^2, so gamma is per $M and of
# order 1 (gamma ~ 1.25 gives CCGT a ~25 % premium in the merchant regime).
_RISK_UNIT = 1e6


def rho(pi: np.ndarray, gamma: float) -> float:
    """Mean-variance risk-adjusted profit; equal weights 1/Y (population variance)."""
    return float(np.mean(pi) - gamma / _RISK_UNIT * np.var(pi))


# ---------------------------------------------------------------------------
# contract choice: maximise the concave quadratic  g(chi) = rho(pi0 + s chi) on [0,1]
# ---------------------------------------------------------------------------

def best_chi(pi0: np.ndarray, s: np.ndarray, gamma: float, tol: float = 1e-9) -> Tuple[float, float, float]:
    """Return (chi_lo, chi_hi, value): the interval of maximisers of
    g(chi) = mean(pi0) + chi*mean(s) - gamma'*(Var(pi0) + 2 chi Cov(pi0,s) + chi^2 Var(s)) on [0, 1]
    and the maximum, gamma' = gamma / _RISK_UNIT.  For gamma' Var(s) > 0 g is strictly concave and
    the maximiser is unique (the minimum-variance hedge ratio -Cov/Var plus a speculative term
    mean(s)/(2 gamma' Var(s)), clipped to [0,1]).  Otherwise g is linear in chi: a corner, or every
    chi in [0,1] when mean(s) is zero (indifference, e.g. at gamma = 0)."""
    g = gamma / _RISK_UNIT
    ms = float(np.mean(s))
    vs = float(np.var(s))
    cov = float(np.mean((pi0 - pi0.mean()) * (s - ms)))
    if g * vs > 0:
        x = float(np.clip((ms - 2 * g * cov) / (2 * g * vs), 0.0, 1.0))
        return x, x, rho(pi0 + s * x, gamma)
    slope = ms - 2 * g * cov
    scale = 1.0 + float(np.max(np.abs(s)))
    if slope > tol * scale:
        return 1.0, 1.0, rho(pi0 + s, gamma)
    if slope < -tol * scale:
        return 0.0, 0.0, rho(pi0, gamma)
    return 0.0, 1.0, rho(pi0, gamma)


# ---------------------------------------------------------------------------
# spot margins per MW from a price path
# ---------------------------------------------------------------------------

class MarginEvaluator:
    """m_zy(p): per-MW spot profit of every technology in every year at prices p (Y,H).

    thermal: sum_h (p_hy - c_m - e_m tau)^+ ; VRE: sum_h theta_rhy p_hy^+ ;
    storage: arbitrage LP with K_s = 1 (exact, also when K_s = 0 in the dispatch)."""

    def __init__(self, panel: HourlyPanel, params: ModelParams, tau: float):
        self.panel, self.params, self.tau = panel, params, tau
        self.mc = params.marginal_cost_yh(tau, panel)          # (Y, H) per tech
        self._arb = {t.name: StorageArbitrageLP(panel.H, t.duration_h, params.storage_eff_oneway)
                     for t in params.storage}

    def margins(self, price: np.ndarray) -> Dict[str, np.ndarray]:
        Y = price.shape[0]
        out = {}
        pos = np.maximum(price, 0.0)
        for t in self.params.techs:
            if t.kind == "thermal":
                out[t.name] = np.maximum(price - self.mc[t.name], 0.0).sum(axis=1)
            elif t.kind == "vre":
                out[t.name] = (self.panel.theta[t.vre_key] * pos).sum(axis=1)
            else:
                out[t.name] = np.array([self._arb[t.name].value(price[y]) for y in range(Y)])
        return out


# ---------------------------------------------------------------------------
# forward market
# ---------------------------------------------------------------------------

@dataclass
class ForwardResult:
    p_hat: float                       # $/MWh
    chi: Dict[str, float]              # contract ratio chi_z in [0,1]
    Q: Dict[str, float]                # contracted MW  Q_z = chi_z K_z
    chi_interval: Dict[str, Tuple[float, float]]
    rho_star: Dict[str, float]         # per-MW risk-adjusted profit at the optimal chi, $/MW-yr
    supply: float                      # sum_z Q_z
    q_bar: float
    rationed: bool = False
    notes: List[str] = field(default_factory=list)
    # contracting incentive b_z ($/MW-yr per unit chi) paid to reach target_chi (empty unless used)
    incentive: Dict[str, float] = field(default_factory=dict)


def _s_vec(p_hat: float, Lambda: float, Pbar: np.ndarray, a: float) -> np.ndarray:
    return Lambda * (p_hat - a) - Pbar


def forward_market(m: Dict[str, np.ndarray], I: Dict[str, float], K: Dict[str, float], Pbar: np.ndarray,
                   Lambda: float, gamma: Union[float, Dict[str, float]], q_bar: float, markdown: Dict[str, float],
                   contracts: bool, tol: float = 1e-7, spread: Optional[Dict[str, float]] = None,
                   fixed_chi: Optional[Dict[str, float]] = None,
                   target_chi: Optional[Dict[str, float]] = None,
                   chi_cap: Optional[Dict[str, float]] = None) -> ForwardResult:
    """Clear the forward market (eq. forward-clearing) given spot outcomes.

    m[z] : (Y,) spot margin per MW; I[z] : $/MW-yr; K[z] : MW; Pbar : (Y,) sum_h lambda_h p_hy;
    markdown[z] : a_z ($/MWh; 0 unless priced).  With ``contracts=False`` every chi_z = 0
    (merchant regimes DM, DM-tau) and p_hat is reported as NaN.
    spread[z] : Delta_z, $/MW-yr of extra financing cost on merchant capacity, removed in proportion
    to chi_z (params.contract_spread_bp): profit gains -Delta_z (1 - chi_z).
    fixed_chi[z] : contract share imposed on z instead of chosen (params.fixed_chi); contracts only.
    target_chi[z] : contract share z is induced to choose (params.target_chi): z receives the smallest
    payment b_z per unit of chi (no variance) at which its optimal chi reaches the target, and b_z = 0
    if it already chooses at least the target.  b_z is reported in ``incentive``.
    chi_cap[z] : upper bound on z's chosen contract share (params.chi_cap); the objective is concave
    in chi, so the capped optimum is the uncapped one clipped to the cap.
    """
    names = list(m.keys())
    # gamma may be one value for every agent or {z: gamma_z} (params.gamma_scaling); each agent's
    # problem is separate, so a per-technology gamma needs nothing beyond using its own value.
    g = gamma if isinstance(gamma, dict) else {z: gamma for z in names}
    dlt = {z: (spread or {}).get(z, 0.0) for z in names}
    fixed = dict(fixed_chi or {})
    target = dict(target_chi or {})
    cap = dict(chi_cap or {})

    def _incentive(z: str, pi0: np.ndarray, s: np.ndarray) -> float:
        """Smallest b >= 0 with argmax_chi rho(pi0 + (s + b) chi) >= target[z] (closed form FOC)."""
        gz = g[z] / _RISK_UNIT
        ms, vs = float(np.mean(s)), float(np.var(s))
        cov = float(np.mean((pi0 - pi0.mean()) * (s - ms)))
        return max(0.0, 2 * gz * vs * target[z] - (ms - 2 * gz * cov))
    if not contracts or q_bar <= 0:
        rs = {z: rho(m[z] - I[z] - dlt[z], g[z]) for z in names}
        return ForwardResult(p_hat=float("nan"), chi={z: 0.0 for z in names}, Q={z: 0.0 for z in names},
                             chi_interval={z: (0.0, 0.0) for z in names}, rho_star=rs, supply=0.0, q_bar=0.0)

    def intervals(p_hat: float):
        res = {}
        for z in names:
            s = _s_vec(p_hat, Lambda, Pbar, markdown.get(z, 0.0)) + dlt[z]
            pi0 = m[z] - I[z] - dlt[z]
            if z in fixed:
                x = fixed[z]
                res[z] = (x, x, rho(pi0 + s * x, g[z]))
            elif z in target:
                res[z] = best_chi(pi0, s + _incentive(z, pi0, s), g[z])
            else:
                res[z] = best_chi(pi0, s, g[z])
            if z in cap and res[z][1] > cap[z]:
                lo_z, hi_z = min(res[z][0], cap[z]), cap[z]
                res[z] = (lo_z, hi_z, rho(pi0 + s * hi_z, g[z]))
        return res

    def supply_bounds(p_hat: float):
        iv = intervals(p_hat)
        lo = sum(iv[z][0] * K[z] for z in names)
        hi = sum(iv[z][1] * K[z] for z in names)
        return lo, hi, iv

    total_K = sum(K.values())
    notes = []
    if total_K <= 0:
        return ForwardResult(float("nan"), {z: 0.0 for z in names}, {z: 0.0 for z in names},
                             {z: (0.0, 0.0) for z in names}, {z: rho(m[z] - I[z] - dlt[z], g[z]) for z in names},
                             0.0, q_bar, rationed=True, notes=["no capacity"])
    a_max = max(markdown.get(z, 0.0) for z in names)
    p_lo = float(Pbar.min() / Lambda) - 1.0
    p_hi = float(Pbar.max() / Lambda) + a_max + 1.0
    lo_s, hi_s, _ = supply_bounds(p_hi)
    if hi_s < q_bar - 1e-9:
        # even at chi=1 for everyone there is not enough capacity: rationed
        iv = intervals(p_hi)
        chi = {z: fixed.get(z, cap.get(z, 1.0)) for z in names}
        rs = {z: iv[z][2] for z in names}
        notes.append(f"forward market rationed: sum K = {total_K:.0f} < Q_bar = {q_bar:.0f}")
        return ForwardResult(p_hi, chi, {z: chi[z] * K[z] for z in names}, {z: (chi[z], chi[z]) for z in names}, rs,
                             sum(chi[z] * K[z] for z in names), q_bar, rationed=True, notes=notes)
    # bisection on p_hat: the supply interval [lo, hi] is monotone non-decreasing in p_hat.
    # Invariant: supply(p_lo) < q_bar <= supply(p_hi) in the set-valued sense.
    p_hat = None
    for _ in range(300):
        mid = 0.5 * (p_lo + p_hi)
        lo_s, hi_s, iv = supply_bounds(mid)
        if lo_s <= q_bar <= hi_s:
            p_hat = mid
            break
        if lo_s > q_bar:
            p_hi = mid          # too much supply -> lower price
        else:
            p_lo = mid          # too little supply -> raise price
        if p_hi - p_lo < tol * (1.0 + abs(mid)):
            p_hat = p_hi        # sup of prices with supply < q_bar: an indifference point up to tol
            break
    if p_hat is None:
        p_hat = 0.5 * (p_lo + p_hi)
    # At a price where some agent's optimal chi jumps, the exact indifference point is never
    # hit by the midpoints; the equilibrium chi of such an agent is any point of the union of
    # its optimal sets over the (collapsed) bracket.  Take [lo at p_lo, hi at p_hi].
    lo_s, hi_s, iv = supply_bounds(p_hat)
    if not (lo_s <= q_bar <= hi_s):
        iv_lo, iv_hi = intervals(p_lo), intervals(p_hi)
        iv = {z: (min(iv_lo[z][0], iv[z][0]), max(iv_hi[z][1], iv[z][1]), iv[z][2]) for z in names}
        lo_s = sum(iv[z][0] * K[z] for z in names)
        hi_s = sum(iv[z][1] * K[z] for z in names)
    if not (lo_s - 1e-6 * q_bar <= q_bar <= hi_s + 1e-6 * q_bar):
        notes.append(f"forward clearing tolerance: supply in [{lo_s:.1f},{hi_s:.1f}] vs Q_bar {q_bar:.1f}")
    # allocation: strict agents at their unique chi; indifferent agents share the residual pro rata
    chi = {z: iv[z][0] for z in names}
    residual = q_bar - lo_s
    slack = {z: (iv[z][1] - iv[z][0]) * K[z] for z in names}
    tot_slack = sum(slack.values())
    if tot_slack > 0 and residual > 0:
        frac = min(1.0, residual / tot_slack)
        for z in names:
            if K[z] > 0:
                chi[z] = iv[z][0] + frac * (iv[z][1] - iv[z][0])
    Q = {z: chi[z] * K[z] for z in names}
    inc = {z: _incentive(z, m[z] - I[z] - dlt[z], _s_vec(p_hat, Lambda, Pbar, markdown.get(z, 0.0)) + dlt[z])
           for z in target}
    return ForwardResult(p_hat=p_hat, chi=chi, Q=Q, chi_interval={z: (iv[z][0], iv[z][1]) for z in names},
                         rho_star={z: iv[z][2] for z in names}, supply=sum(Q.values()), q_bar=q_bar, notes=notes,
                         incentive=inc)


def agent_profit_paths(m: Dict[str, np.ndarray], I: Dict[str, float], K: Dict[str, float], chi: Dict[str, float],
                       p_hat: float, Pbar: np.ndarray, Lambda: float, markdown: Dict[str, float],
                       spread: Optional[Dict[str, float]] = None) -> Dict[str, np.ndarray]:
    """Realised annual profit Pi_zy (total $, not per MW) for reporting."""
    out = {}
    for z in m:
        s = _s_vec(p_hat, Lambda, Pbar, markdown.get(z, 0.0)) if np.isfinite(p_hat) else np.zeros_like(Pbar)
        d = (spread or {}).get(z, 0.0)
        out[z] = (m[z] - I[z] - d * (1.0 - chi[z]) + s * chi[z]) * K[z]
    return out
