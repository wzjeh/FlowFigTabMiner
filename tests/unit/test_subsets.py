from src.adjudication.subsets import ml_ready, render_block


def test_render_block_names_subset_fields():
    assert render_block("") == "" and render_block("excluded") == ""
    b = render_block("electro")
    assert "current_density_mA_cm2" in b and "faradaic_efficiency_pct" in b and "reactor_volume_mL" in b


def test_ml_ready_per_subset():
    rec = {"product_name": "4a", "yield_pct": 80, "conditions": {"temperature_C": 25, "residence_time_s": 60}}
    assert ml_ready(rec, "thermal")
    assert not ml_ready(rec, "photo")                       # no light source / wavelength
    rec["conditions"]["wavelength_nm"] = 450
    assert ml_ready(rec, "photo")
    gas = {"product_name": "CH4", "conversion_pct": 40, "conditions": {"temperature_C": 300, "GHSV_h-1": 12000}}
    assert ml_ready(gas, "gas_cat") and not ml_ready(gas, "")


def test_metric_units_are_normalised():
    from src.adjudication.subsets import normalize_metric_units
    r = {"other_metrics": {"productivity_mmol_min-1": 0.5, "productivity_mg_h-1": 250, "WHSV_NmL_gcat-1_min-1": 100,
                           "vertical_chamber_productivity_mmol_min-1": 1}}
    assert normalize_metric_units(r) == 3
    assert r["other_metrics"] == {"productivity_mmol_h-1": 30.0, "productivity_g_h-1": 0.25,
                                  "vertical_chamber_productivity_mmol_min-1": 1}
    assert r["conditions"]["WHSV_mL_g-1_h-1"] == 6000


def test_subset_outcome_and_plus_minus():
    from src.adjudication.subsets import normalize_metric_units, subset_outcome
    r = {"other_metrics": {"faradaic_efficiency_pct": "21±1"}}
    assert normalize_metric_units(r) == 1
    assert r["other_metrics"] == {"faradaic_efficiency_pct": 21.0, "faradaic_efficiency_pct_error": 1.0}
    assert subset_outcome(r, "electro")
    assert not subset_outcome(r, "thermal")
    assert not subset_outcome({"other_metrics": {"faradaic_efficiency_pct": "per point"}}, "electro")
    assert "faradaic_efficiency_pct as a" in render_block("electro")
