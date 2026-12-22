"""
Model parameters for the PJM-calibrated long-run equilibrium model.

Every number here is transcribed from Appendix "Model Parameterization"
(parameters.tex).  Anything that is *not* pinned down in the appendix is
exposed as an explicit, documented default on ``ModelParams`` so that it can
be overridden from the command line or a config file.  See README.md,
section "Open parameters / inconsistencies" for the list.

Units
-----
* capacities K_z            MW  (AC nameplate for solar; see ``solar_capacity_basis``)
* energy q, D               MWh per hour (== MW over one hour)
* prices p, VOLL, c_m       $/MWh
* investment cost I_z       $/MW-yr
* reliability cost coefs    $/MW-h (per MW of reserve requirement per hour)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional
import math

import numpy as np


# ---------------------------------------------------------------------------
# Technology table (2025$), parameters.tex Table "Technology parameters"
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Tech:
    name: str
    kind: str                 # "thermal" | "vre" | "storage"
    occ_per_kw: float         # overnight capital cost, $/kW  (storage: per kW of power)
    fom_per_kw_yr: float      # fixed O&M, $/kW-yr
    life_yr: int              # technical life
    c_var: float = 0.0        # variable cost c_m, $/MWh (VOM + heat rate x fuel)
    e_rate: float = 0.0       # emissions rate e_m, tCO2/MWh
    duration_h: float = 0.0   # storage duration d_s (hours)
    vre_key: str = ""         # "solar" | "wind" for VRE (links to theta columns)
    gas_heat_rate: float = 0.0  # MMBtu/MWh of natural gas burned (0 = not gas-fired); see gas_price_file

    def annualized_cost(self, r: float) -> float:
        """I_z = OCC_z * CRF(r, L_z) + FOM_z, in $/MW-yr (eq. annualization)."""
        return 1000.0 * (self.occ_per_kw * crf(r, self.life_yr) + self.fom_per_kw_yr)


def crf(r: float, life: float) -> float:
    """Capital recovery factor CRF(r, L) = r(1+r)^L / ((1+r)^L - 1)."""
    if r == 0:
        return 1.0 / life
    return r * (1 + r) ** life / ((1 + r) ** life - 1)


# c_z = VOM + heat_rate * fuel  (values shown in the table notes; recomputed here so the
# provenance is explicit; the table's rounded values are reproduced to 2 decimals)
_GAS_PRICE = 4.68                  # $/MMBtu, the fixed gas price in c_var (ModelParams.gas_fuel_price)
_CCGT_HR, _CT_HR = 6.196, 9.717    # MMBtu/MWh
_NUC_C = 3.05 + 10.497 * 0.54      # 8.72
_CCGT_C = 2.22 + _CCGT_HR * _GAS_PRICE      # 31.22
_CT_C = 7.56 + _CT_HR * _GAS_PRICE          # 53.04
_COAL_C = 9.80 + 8.490 * 2.47      # 30.77
_LB_PER_T = 2204.62
_CCGT_E = 118.6 * 6.196 / _LB_PER_T   # 0.333
_CT_E = 119.0 * 9.717 / _LB_PER_T     # 0.524
_COAL_E = 202.3 * 8.490 / _LB_PER_T   # 0.779

DEFAULT_TECHS: List[Tech] = [
    Tech("nuclear", "thermal", 6268, 191, 60, c_var=_NUC_C, e_rate=0.0),
    Tech("ccgt",    "thermal", 1288,  34, 30, c_var=_CCGT_C, e_rate=_CCGT_E, gas_heat_rate=_CCGT_HR),
    Tech("ct",      "thermal", 1134,  27, 30, c_var=_CT_C,   e_rate=_CT_E,   gas_heat_rate=_CT_HR),
    Tech("coal",    "thermal", 3337,  91, 30, c_var=_COAL_C, e_rate=_COAL_E),
    Tech("solar",   "vre",     1138,  20, 30, vre_key="solar"),
    Tech("wind",    "vre",     1339,  32, 30, vre_key="wind"),
    Tech("storage4", "storage", 1417, 35, 15, duration_h=4.0),
    Tech("storage8", "storage", 2488, 62, 15, duration_h=8.0),
]


# ---------------------------------------------------------------------------
# Regimes (empirical_model_setup.tex, "Regimes" table)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Regime:
    name: str
    description: str
    planner: bool             # True: cost-minimising planner LP; False: decentralised market
    reliability: str          # "internalized" | "socialized" | "priced"  (priced = via a_r markdown)
    contracts: bool           # forward contracts available to agents (E-SFPFC)
    carbon_priced: bool       # tau > 0 in agents'/planner's cost


REGIMES: Dict[str, Regime] = {
    "SP": Regime("SP", "Social planner (carbon at SCC, reliability cost internalized)", True, "internalized", False, True),
    "DM": Regime("DM", "Decentralized market (merchant, chi_z=0)", False, "socialized", False, False),
    "DM-FC": Regime("DM-FC", "Decentralized market with SFPFCs", False, "socialized", True, False),
    "DM-FC-tau": Regime("DM-FC-tau", "Decentralized market with SFPFCs and carbon price", False, "socialized", True, True),
    "DM-tau": Regime("DM-tau", "Decentralized market with carbon price (merchant)", False, "socialized", False, True),
}


# ---------------------------------------------------------------------------
# All scalar parameters
# ---------------------------------------------------------------------------

@dataclass
class ModelParams:
    # --- Additional parameters table -------------------------------------
    r: float = 0.025                  # real discount rate
    voll: float = 10_000.0            # $/MWh
    tau_scc: float = 280.0            # social cost of carbon, $/t (2025$)
    # Risk aversion in rho = mean - gamma * Var of per-MW annual profit, with profit measured in
    # $M per MW-yr (agents._RISK_UNIT): gamma ~ 1.25 gives CCGT a ~25 % merchant premium.
    gamma: float = 0.0                # CALIBRATED - no value in appendix
    # Per-technology risk aversion of the market agents.  "none": every agent uses gamma.
    # "capital": gamma_z = gamma * OCC_z / OCC_ref (overnight capital per MW), i.e. risk aversion
    # proportional to the dollars at stake, so capital-heavy technologies (nuclear) are more risk
    # averse - encoding that revenue risk raises financing costs in proportion to the capital
    # financed.  Overnight (not annualised) capital, so a long asset life does not dilute it.
    # gamma keeps its meaning for the reference technology.
    gamma_scaling: str = "none"               # "none" | "capital"
    gamma_reference_tech: str = "ccgt"

    # --- Storage ---------------------------------------------------------
    storage_eff_oneway: float = math.sqrt(0.85)   # epsilon_s = 0.922

    # --- Reliability-cost block (parameters.tex "Reliability costs") ------
    p_ref: float = 50.73              # reference LMP, $/MWh (PJM 2025 RT load-weighted)
    flex_price_share: float = 0.03    # flexible/ramping reserve price = 3% of p_ref  -> 1.52 $/MW-h
    reg_price_share: float = 0.006    # regulation price = 0.6% of p_ref             -> 0.304 $/MW-h
    flex_wind_coef: float = 0.189     # 0.10 * 1.89   (per MWh of available wind)
    flex_solar_coef: float = 0.076    # 0.04 * 1.89   (per MW of AC solar capacity, daylight hours)
    reg_load_coef: float = 0.01       # regulation: 1% of load (decision-independent constant)
    reg_wind_coef: float = 0.005
    reg_solar_coef: float = 0.003
    # The appendix divides K_solar by 1.34 (ReEDS's DC->AC convention).  If K_solar is
    # already AC nameplate (EIA-860M "Nameplate Capacity (MW)"), no division is needed.
    # See README "AC vs DC".  Set to "DC" to reproduce the appendix formula literally.
    solar_capacity_basis: str = "AC"
    dc_ac_ratio: float = 1.34
    # daylight indicator rule for the solar reserve terms
    daylight_rule: str = "solar_threshold"   # "solar_threshold" | "fixed_hours"
    daylight_theta_threshold: float = 0.01   # hour counts as daylight if theta_solar > this
    daylight_fixed_hours: tuple = (6, 19)    # local hours [start, end) for "fixed_hours"

    # --- Contract (E-SFPFC) block -----------------------------------------
    # Fixed at 70% of the observed PJM RTO peak load in the supplied load CSVs:
    # 0.70 * 160154.429 MW = 112108.1003 MW (2025-06-23 21:00 UTC).
    q_bar_rule: str = "fixed"                # "mean_profile_peak" | "peak_load" | "mean_load" | "fixed"
    q_bar_coverage: float = 1.0              # multiplier on the rule's reference quantity
    q_bar_mw: Optional[float] = 112108.1003  # total contracted capacity Q_bar (MW)
    # a_r markdown ($/MWh of contracted energy). "regulation" calculates the value from
    # the active coefficients; "appendix" uses the printed values (0.0015, 0.0018) as a
    # legacy option; "full" also includes the flexible-reserve (psi_E) term. See README.
    markdown_mode: str = "regulation"        # "appendix" | "regulation" | "full"
    a_wind_appendix: float = 0.0015
    a_solar_appendix: float = 0.0018
    markdown_solar_cf: float = 0.25          # used by "regulation"/"full" to convert $/MW-yr -> $/MWh
    markdown_daylight_share: float = 0.5

    # An hour counts as curtailed for VRE r when available output theta_rh * K_r exceeds
    # dispatched output by more than this many MW (an absolute floor, so that LP round-off
    # in the many hours where VRE is fully absorbed does not register as curtailment).
    curtailment_hour_threshold_mw: float = 1.0

    # --- Welfare evaluation ----------------------------------------------
    # Carbon valued at the SCC in the welfare metric for ALL regimes (so that SP is the
    # first-best benchmark).  Set False to value emissions only where tau is priced.
    welfare_tau_always_scc: bool = True

    # --- Gas price ---------------------------------------------------------
    # "" (default): every gas unit burns gas at gas_fuel_price in every hour, as in c_var.
    # Otherwise a CSV with columns year, month, multiplier (scripts/build_gas_multiplier.py,
    # e.g. data/processed/gas_multiplier_monthly.csv); the fuel part of each gas unit's marginal
    # cost in local month (year, month) of the panel is gas_heat_rate * gas_fuel_price * multiplier.
    # The multiplier averages 1, so the mean fuel price is unchanged; it adds price-level risk.
    gas_price_file: str = ""
    gas_fuel_price: float = _GAS_PRICE        # $/MMBtu

    # --- Sensitivities on VRE contracting (both "" = off, the default) -------------------------
    # contract_spread_bp, e.g. "wind:100,solar:100": an empirical financing spread (basis points of
    # the discount rate) that merchant capacity pays on top of I_z and that SFPFCs remove in
    # proportion to chi_z.  Delta_z = I_z(r + bp) - I_z(r) enters profit as -Delta_z * (1 - chi_z):
    # a constant, so it shifts mean profit but adds no variance.  A private financing cost, like the
    # gamma premium, so it is not part of system cost.
    contract_spread_bp: str = ""
    # fixed_chi, e.g. "wind:energy0.5,solar:energy0.5" or "wind:0.18": these technologies sell
    # exactly this contract share in regimes with SFPFCs instead of choosing it.  "energyX" sets the
    # contracted energy (chi_z * Lambda per MW) to X times expected output (mean theta_z * hours).
    fixed_chi: str = ""
    # target_chi, same syntax as fixed_chi: instead of imposing the share, pay these technologies the
    # smallest per-unit contracting benefit b_z that makes them choose it (none if they already
    # choose more).  b_z is the financing benefit a contract would need to deliver; reported as
    # forward.incentive.  A private benefit, not a resource cost, so system cost is unchanged.
    target_chi: str = ""
    # chi_cap, same syntax as fixed_chi: an upper bound on the contract share these technologies may
    # choose (e.g. a firm-capacity style cap on VRE when gamma = 0 leaves nothing else to limit it).
    chi_cap: str = ""

    # --- Technologies --------------------------------------------------------
    techs: List[Tech] = field(default_factory=lambda: list(DEFAULT_TECHS))

    # ------------------------------------------------------------------ derived
    @property
    def tech_names(self) -> List[str]:
        return [t.name for t in self.techs]

    def tech(self, name: str) -> Tech:
        for t in self.techs:
            if t.name == name:
                return t
        raise KeyError(name)

    @property
    def thermal(self) -> List[Tech]:
        return [t for t in self.techs if t.kind == "thermal"]

    @property
    def vre(self) -> List[Tech]:
        return [t for t in self.techs if t.kind == "vre"]

    @property
    def storage(self) -> List[Tech]:
        return [t for t in self.techs if t.kind == "storage"]

    def investment_cost(self, hours: int = 8760) -> Dict[str, float]:
        """I_z in $/MW-yr for every technology.  ``hours`` < 8760 prorates the annual cost
        (only for sub-year smoke tests; the model is defined on 8760-hour years)."""
        s = hours / 8760.0
        return {t.name: s * t.annualized_cost(self.r) for t in self.techs}

    def marginal_cost(self, tau: float) -> Dict[str, float]:
        """c_m + e_m * tau for thermal units ($/MWh); 0 for VRE/storage."""
        return {t.name: (t.c_var + t.e_rate * tau if t.kind == "thermal" else 0.0) for t in self.techs}

    def gas_multiplier(self, panel) -> Optional[np.ndarray]:
        """(Y, H) gas-price multiplier for every panel hour, or None when gas_price_file is ""."""
        if not self.gas_price_file:
            return None
        import pandas as pd
        tab = pd.read_csv(self.gas_price_file)
        lut = {(int(y), int(m)): float(v) for y, m, v in zip(tab["year"], tab["month"], tab["multiplier"])}
        month = panel.local_month()
        out = np.empty(month.shape)
        for i, yr in enumerate(panel.years):
            for m in np.unique(month[i]):
                if (int(yr), int(m)) not in lut:
                    raise ValueError(f"{self.gas_price_file} has no multiplier for {yr}-{m:02d}")
                out[i, month[i] == m] = lut[(int(yr), int(m))]
        return out

    def marginal_cost_yh(self, tau: float, panel) -> Dict[str, np.ndarray]:
        """(Y, H) marginal cost of every technology: marginal_cost(tau), with the gas-fuel part of
        gas units scaled by gas_multiplier(panel).  Identical to marginal_cost when gas_price_file is ""."""
        base = self.marginal_cost(tau)
        g = self.gas_multiplier(panel)
        shape = (panel.Y, panel.H)
        out = {}
        for t in self.techs:
            if g is not None and t.gas_heat_rate > 0:
                out[t.name] = base[t.name] + t.gas_heat_rate * self.gas_fuel_price * (g - 1.0)
            else:
                out[t.name] = np.full(shape, base[t.name])
        return out

    # reliability-cost prices ($/MW-h of reserve)
    @property
    def flex_price(self) -> float:
        return self.flex_price_share * self.p_ref     # 1.5219 (appendix rounds to 1.52)

    @property
    def reg_price(self) -> float:
        return self.reg_price_share * self.p_ref      # 0.30438

    @property
    def solar_divisor(self) -> float:
        return self.dc_ac_ratio if self.solar_capacity_basis.upper() == "DC" else 1.0

    def psi_wind_per_mwh_available(self) -> float:
        """Reliability cost per MWh of *available* wind energy (theta*K), $/MWh.
        = flex_price*0.189 + reg_price*0.005."""
        return self.flex_price * self.flex_wind_coef + self.reg_price * self.reg_wind_coef

    def psi_solar_per_mw_daylight_hour(self) -> float:
        """Reliability cost per MW of solar capacity per daylight hour, $/MW-h.
        = (flex_price*0.076 + reg_price*0.003) / divisor."""
        return (self.flex_price * self.flex_solar_coef + self.reg_price * self.reg_solar_coef) / self.solar_divisor

    def psi_load_per_mwh(self) -> float:
        """Regulation cost attributable to load, $/MWh of load (decision independent)."""
        return self.reg_price * self.reg_load_coef

    def markdowns(self) -> Dict[str, float]:
        """a_r in $/MWh of contracted energy, for each VRE technology."""
        if self.markdown_mode == "appendix":
            return {"solar": self.a_solar_appendix, "wind": self.a_wind_appendix}
        # regulation-only, recomputed from the coefficients (reproduces the appendix numbers
        # when solar_capacity_basis == "AC")
        a_wind = self.reg_price * self.reg_wind_coef
        hours = 8760.0
        a_solar = (self.reg_price * self.reg_solar_coef / self.solar_divisor
                   * self.markdown_daylight_share * hours) / (self.markdown_solar_cf * hours)
        if self.markdown_mode == "regulation":
            return {"solar": a_solar, "wind": a_wind}
        if self.markdown_mode == "full":
            a_wind += self.flex_price * self.flex_wind_coef
            a_solar += (self.flex_price * self.flex_solar_coef / self.solar_divisor
                        * self.markdown_daylight_share * hours) / (self.markdown_solar_cf * hours)
            return {"solar": a_solar, "wind": a_wind}
        raise ValueError(f"unknown markdown_mode {self.markdown_mode!r}")

    def gamma_by_tech(self, gamma: Optional[float] = None) -> Dict[str, float]:
        """gamma_z used by each technology's agents (see ``gamma_scaling``)."""
        g = self.gamma if gamma is None else gamma
        if self.gamma_scaling == "none":
            return {t.name: g for t in self.techs}
        if self.gamma_scaling == "capital":
            ref = self.tech(self.gamma_reference_tech).occ_per_kw
            return {t.name: g * t.occ_per_kw / ref for t in self.techs}
        raise ValueError(f"unknown gamma_scaling {self.gamma_scaling!r}")

    @staticmethod
    def _tech_spec(spec: str) -> Dict[str, str]:
        """Parse "name:value,name:value" into {name: value}."""
        out = {}
        for item in filter(None, (s.strip() for s in spec.split(","))):
            if ":" not in item:
                raise ValueError(f"expected name:value, got {item!r}")
            k, v = (x.strip() for x in item.split(":", 1))
            out[k] = v
        return out

    def contract_spread_by_tech(self, hours: int = 8760) -> Dict[str, float]:
        """Delta_z in $/MW-yr (see ``contract_spread_bp``), prorated like investment_cost."""
        out = {}
        for z, v in self._tech_spec(self.contract_spread_bp).items():
            t = self.tech(z)
            out[z] = hours / 8760.0 * (t.annualized_cost(self.r + float(v) / 1e4) - t.annualized_cost(self.r))
        return out

    def fixed_chi_by_tech(self, panel, Lambda: float, spec: Optional[str] = None) -> Dict[str, float]:
        """chi_z fixed by ``fixed_chi`` (or ``spec``, e.g. target_chi); "energyX" -> X * mean(theta_z) * H / Lambda (VRE only)."""
        out = {}
        for z, v in self._tech_spec(self.fixed_chi if spec is None else spec).items():
            t = self.tech(z)
            if v.startswith("energy"):
                if t.kind != "vre":
                    raise ValueError(f"fixed_chi {z}:{v}: 'energy' needs a VRE technology")
                share = float(v[len("energy"):] or 1.0)
                theta = panel.theta[t.vre_key]
                out[z] = share * float(theta.mean()) * theta.shape[1] / Lambda
            else:
                out[z] = float(v)
            if not 0.0 <= out[z] <= 1.0:
                raise ValueError(f"fixed_chi {z} = {out[z]:.3f} is outside [0, 1]")
        return out

    def with_(self, **kw) -> "ModelParams":
        return replace(self, **kw)

    def summary(self) -> str:
        I = self.investment_cost()
        mc0 = self.marginal_cost(0.0)
        mc1 = self.marginal_cost(self.tau_scc)
        lines = [f"r={self.r}  VOLL={self.voll}  tau_SCC={self.tau_scc}  gamma={self.gamma}",
                 f"{'tech':10s} {'I ($/MW-yr)':>14s} {'c (tau=0)':>10s} {'c (tau=SCC)':>12s} {'e (t/MWh)':>10s}"]
        for t in self.techs:
            lines.append(f"{t.name:10s} {I[t.name]:14,.0f} {mc0[t.name]:10.2f} {mc1[t.name]:12.2f} {t.e_rate:10.3f}")
        lines.append(f"psi_wind = {self.psi_wind_per_mwh_available():.4f} $/MWh available wind; "
                     f"psi_solar = {self.psi_solar_per_mw_daylight_hour():.4f} $/MW-daylight-h "
                     f"(solar basis={self.solar_capacity_basis}, divisor={self.solar_divisor})")
        lines.append(f"markdowns a_r ({self.markdown_mode}): {self.markdowns()}")
        if self.gamma_scaling != "none":
            gz = self.gamma_by_tech()
            lines.append(f"gamma_scaling={self.gamma_scaling} (ref {self.gamma_reference_tech}): "
                         + ", ".join(f"{z}={v:.3g}" for z, v in gz.items()))
        return "\n".join(lines)


def implied_discount_rate(tech: Tech, target_I: float, lo: float = -0.5, hi: float = 2.0) -> float:
    """Solve OCC*CRF(r',L)+FOM = target_I for r' (bisection).  Used to translate an
    equilibrium risk premium (I_eff - I) into an equivalent cost-of-capital spread,
    the natural calibration target for gamma ("gamma and its financing-spread target")."""
    f = lambda rr: tech.annualized_cost(rr) - target_I
    if f(lo) > 0 or f(hi) < 0:
        return float("nan")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    print(ModelParams().summary())
