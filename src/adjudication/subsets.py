"""Fixed fields per dataset subset (thermal | photo | electro | gas_cat).

Every record keeps the common schema (per_source_prompts._OUTPUT_SCHEMA).  A
subset adds its own condition fields (into ``conditions``) and outcome fields
(into ``other_metrics``) with fixed names and units, so records of one subset
share one set of columns.  The subset comes from triage (``triage.json``).
"""
from typing import Dict, List, Optional, Tuple

# (field, unit / meaning) — names are final column names
COMMON_FLOW_CONDITIONS: List[Tuple[str, str]] = [
    ("reactor_volume_mL", "internal volume of the reactor (coil, chip, packed bed) in mL"),
    ("reactor_inner_diameter_mm", "tube / channel inner diameter in mm"),
    ("reactor_material", "e.g. PFA, stainless steel, glass, SiC"),
    ("concentration_M", "concentration of the limiting reactant in its feed stream, mol/L"),
    ("concentration_stream2_M", "concentration of the second feed stream, mol/L"),
    ("back_pressure_bar", "back-pressure regulator setting, bar"),
]

SUBSET_CONDITIONS: Dict[str, List[Tuple[str, str]]] = {
    "thermal": [],
    "photo": [
        ("light_source", "e.g. blue LED, Hg lamp, Kessil lamp"),
        ("wavelength_nm", "peak wavelength in nm"),
        ("light_power_W", "electrical or optical power of the light source in W"),
        ("irradiance_mW_cm2", "irradiance at the reactor in mW/cm2"),
        ("photocatalyst", "photocatalyst name (also put it in catalyst)"),
        ("photocatalyst_loading_pct", "photocatalyst loading in mol%"),
    ],
    "electro": [
        ("electrolysis_mode", "galvanostatic | potentiostatic"),
        ("current_mA", "cell current in mA"),
        ("current_density_mA_cm2", "current density in mA/cm2"),
        ("cell_voltage_V", "cell voltage or electrode potential in V"),
        ("reference_electrode", "reference electrode, if a potential is given"),
        ("charge_F_per_mol", "charge passed in F/mol"),
        ("anode_material", "anode material"),
        ("cathode_material", "cathode material"),
        ("electrode_area_cm2", "electrode area in cm2"),
        ("interelectrode_gap_mm", "electrode gap in mm"),
        ("electrolyte", "supporting electrolyte name"),
        ("electrolyte_concentration_M", "supporting electrolyte concentration, mol/L"),
        ("cell_divided", "true | false"),
    ],
    "gas_cat": [
        ("catalyst_composition", "full catalyst description, e.g. 5 wt% Ni/Al2O3"),
        ("catalyst_mass_g", "catalyst bed mass in g"),
        ("GHSV_h-1", "gas hourly space velocity in h-1 (mL g-1 h-1 -> put in WHSV_mL_g-1_h-1)"),
        ("WHSV_mL_g-1_h-1", "weight-based space velocity in mL g-1 h-1"),
        ("WHSV_h-1", "weight hourly space velocity in h-1"),
        ("feed_composition", "feed gas composition, e.g. H2/CO2 = 3, 10% CH4 in Ar"),
        ("total_flow_mL_min", "total gas flow in mL/min (STP)"),
    ],
}

SUBSET_METRICS: Dict[str, List[Tuple[str, str]]] = {
    "thermal": [("space_time_yield_g_L-1_h-1", "space-time yield"), ("productivity_g_h-1", "productivity in g/h"), ("productivity_mmol_h-1", "productivity in mmol/h")],
    "photo": [("quantum_yield", "quantum yield (0-1)"), ("space_time_yield_g_L-1_h-1", "space-time yield"),
              ("productivity_g_h-1", "productivity in g/h"), ("productivity_mmol_h-1", "productivity in mmol/h")],
    "electro": [("faradaic_efficiency_pct", "faradaic / current efficiency in %"),
                ("productivity_g_h-1", "productivity in g/h"), ("productivity_mmol_h-1", "productivity in mmol/h")],
    "gas_cat": [("TOF_h-1", "turnover frequency in h-1 (convert s-1 x 3600)"), ("TON", "turnover number"),
                ("space_time_yield_g_L-1_h-1", "space-time yield (g per L catalyst per h)"),
                ("STY_g_kgcat-1_h-1", "space-time yield per kg catalyst"),
                ("carbon_balance_pct", "carbon balance in %")],
}

# extra rules per subset, appended to the prompt block
SUBSET_RULES: Dict[str, List[str]] = {
    "electro": [
        "Faradaic (current) efficiency is never a selectivity: put it in other_metrics.faradaic_efficiency_pct as a",
        "  number, one value per record; leave selectivity_pct for product selectivity.",
        "A current, current density or electrode potential that changes between data points (figure axis, table",
        "  column, series) is a condition: give each record its own value in current_mA / current_density_mA_cm2 /",
        "  cell_voltage_V. A partial current density of a product is an outcome:",
        "  other_metrics.partial_current_density_mA_cm2.",
        "Read current, charge (F/mol), electrodes and electrolyte from the caption, table footnotes and the",
        "  general procedure when the source itself does not list them.",
    ],
}

# fields a record needs to count as ml_ready, per subset (any one of a tuple is enough)
ML_REQUIRED: Dict[str, List[Tuple[str, ...]]] = {
    "thermal": [("product_smiles", "product_name"), ("yield_pct", "conversion_pct", "selectivity_pct"),
                ("temperature_C",), ("residence_time_s", "flow_rate_mL_min")],
    "photo": [("product_smiles", "product_name"), ("yield_pct", "conversion_pct", "selectivity_pct"),
              ("residence_time_s", "flow_rate_mL_min"), ("wavelength_nm", "light_source")],
    "electro": [("product_smiles", "product_name"), ("yield_pct", "conversion_pct", "selectivity_pct", "faradaic_efficiency_pct"),
                ("residence_time_s", "flow_rate_mL_min"), ("current_mA", "current_density_mA_cm2", "cell_voltage_V")],
    "gas_cat": [("product_smiles", "product_name"), ("conversion_pct", "selectivity_pct", "yield_pct", "TOF_h-1"),
                ("temperature_C",), ("GHSV_h-1", "WHSV_mL_g-1_h-1", "WHSV_h-1", "residence_time_s", "total_flow_mL_min")],
}


def condition_fields(subset: Optional[str]) -> List[str]:
    return [f for f, _ in COMMON_FLOW_CONDITIONS + SUBSET_CONDITIONS.get(subset or "", [])]


def render_block(subset: Optional[str]) -> str:
    """Prompt block naming the extra fixed fields for this subset ('' without a subset)."""
    if subset not in SUBSET_CONDITIONS:
        return ""
    cond = COMMON_FLOW_CONDITIONS + SUBSET_CONDITIONS[subset]
    lines = [f"=== SUBSET FIELDS (this paper: {subset}) ===",
             "Besides the schema fields, fill these keys inside \"conditions\" when the source, its caption or the",
             "paper text states them (null otherwise; never estimate; convert to the unit given):"]
    lines += [f'  "{f}": {d}' for f, d in cond]
    lines.append("Put these outcome metrics inside \"other_metrics\" under exactly these keys when reported:")
    lines += [f'  "{f}": {d}' for f, d in SUBSET_METRICS[subset]]
    lines += SUBSET_RULES.get(subset, [])
    return "\n".join(lines)


DERIVED = {"paper_doc_derived"}      # provenance of values the model derived (not stated verbatim)


def _value(rec: dict, field: str, trusted: bool = True):
    if trusted and (rec.get("conditions_provenance") or {}).get(field) in DERIVED:
        return None
    for d in (rec, rec.get("conditions") or {}, rec.get("other_metrics") or {}):
        v = d.get(field)
        if v not in (None, "", [], {}):
            return v
    return None


def ml_ready(rec: dict, subset: Optional[str], trusted: bool = True) -> bool:
    """All required fields of the subset present.  ``trusted`` ignores derived values
    (the trusted dataset view); ``trusted=False`` is the rich view."""
    req = ML_REQUIRED.get(subset or "")
    return bool(req) and all(any(_value(rec, f, trusted) is not None for f in group) for group in req)


# ── unit normalisation of free-form metric keys the LLM invents ─────────────────
import re as _re

_AMOUNT = {"mol": ("mmol", 1000.0), "mmol": ("mmol", 1.0), "umol": ("mmol", 0.001), "µmol": ("mmol", 0.001),
           "kg": ("g", 1000.0), "g": ("g", 1.0), "mg": ("g", 0.001)}
_TIME_H = {"s": 1 / 3600.0, "min": 1 / 60.0, "h": 1.0, "day": 24.0, "d": 24.0}
_PRODUCTIVITY = _re.compile(r"^(?:.*_)?productivity_(mol|mmol|umol|µmol|kg|g|mg)_(?:per_)?(s|min|h|day|d)(?:-1)?$", _re.I)
_WHSV_MIN = _re.compile(r"^WHSV_N?mL_g(?:cat)?-1_min-1$", _re.I)


def subset_outcome(rec: dict, subset: Optional[str]) -> bool:
    """The record reports one of the subset's own outcome metrics (e.g. faradaic
    efficiency, TOF), which the common has_outcome test does not look at."""
    req = ML_REQUIRED.get(subset or "")
    return bool(req) and any(isinstance(_value(rec, f), (int, float)) and not isinstance(_value(rec, f), bool)
                             for f in req[1])


_PLUS_MINUS = _re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*(?:±|\+/-)\s*(\d+(?:\.\d+)?)\s*%?\s*$")


def normalize_metric_units(rec: dict) -> int:
    """Rename productivity keys to productivity_mmol_h-1 / productivity_g_h-1 and
    WHSV per minute to WHSV_mL_g-1_h-1 (into conditions).  Prefixed keys (e.g.
    ``vertical_chamber_productivity_...``) describe a variant and are left alone.
    A metric reported as "mean ± error" becomes the mean, the error goes to
    ``<key>_error``.  Returns the number of values converted."""
    om = rec.get("other_metrics") or {}
    n = 0
    for k in list(om):
        m = _PLUS_MINUS.match(om[k]) if isinstance(om[k], str) else None
        if m:
            om[k], om[f"{k}_error"] = float(m.group(1)), float(m.group(2))
            n += 1
    for k in list(om):
        v = om[k]
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        m = _PRODUCTIVITY.match(k)
        if m and k.lower().startswith("productivity_"):
            unit, f = _AMOUNT[m.group(1).lower()]
            new = f"productivity_{unit}_h-1"
            if new != k and om.get(new) is None:
                om[new] = round(v * f / _TIME_H[m.group(2).lower()], 6)
                del om[k]
                n += 1
        elif _WHSV_MIN.match(k):
            cond = rec.setdefault("conditions", {})
            if cond.get("WHSV_mL_g-1_h-1") is None:
                cond["WHSV_mL_g-1_h-1"] = v * 60
                del om[k]
                n += 1
    return n
