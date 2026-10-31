import json

from src.adjudication.triage import Triage, triage_excludes


def _setup(tmp_path, label):
    (tmp_path / "context").mkdir()
    (tmp_path / "context" / "page_3_figure_0_context.json").write_text(json.dumps({"label": label}))
    (tmp_path / "triage.json").write_text(json.dumps({"sources": [
        {"source_id": "page_3_figure_0", "outcome": False, "why": "stability run"},
        {"source_id": "page_4_table_0", "outcome": True, "why": ""}]}))


def test_captioned_negative_source_is_excluded(tmp_path):
    _setup(tmp_path, "Figure 3")
    assert triage_excludes(str(tmp_path), "page_3_figure_0") == "stability run"
    assert triage_excludes(str(tmp_path), "page_4_table_0") is None
    assert triage_excludes(str(tmp_path), "page_9_figure_0") is None


def test_uncaptioned_source_is_kept(tmp_path):
    _setup(tmp_path, "")
    assert triage_excludes(str(tmp_path), "page_3_figure_0") is None


def test_no_triage_keeps_everything(tmp_path):
    assert triage_excludes(str(tmp_path), "page_3_figure_0") is None


def _t(**kw):
    base = dict(driving_force="heat", phase="liquid", defined_small_molecule_products=True,
                has_experimental_outcomes=True, metrics_reported=["conversion"])
    return Triage(**{**base, **kw})


def test_subset_rules():
    assert _t().subset == "thermal"
    assert _t(driving_force="light").subset == "photo"
    assert _t(driving_force="electricity", phase="gas_solid").subset == "electro"
    assert _t(phase="gas_solid", out_of_scope="NOx pollutant abatement").subset == "gas_cat"
    assert _t(phase="gas_solid", out_of_scope="waste processing").subset == "excluded"
    assert _t(defined_small_molecule_products=False).subset == "excluded"
    assert _t(phase="gas_solid", defined_small_molecule_products=False).subset == "gas_cat"
    assert _t(driving_force="plasma").subset == "excluded"
