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
