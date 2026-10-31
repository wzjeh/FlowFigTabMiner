from src.adjudication.doc_setup import fill_records


def test_own_setup_wins_and_values_are_never_overwritten():
    recs = [{"source_table_or_figure": "Table 1", "conditions": {"temperature_C": 25}},
            {"source_table_or_figure": "Figure 2", "conditions": {}}]
    setups = [{"applies_to": ["all"], "fields": {"reactor_volume_mL": 10, "temperature_C": 60}},
              {"applies_to": ["Table 1"], "fields": {"reactor_volume_mL": 2}}]
    assert fill_records(recs, setups) == 3
    assert recs[0]["conditions"] == {"temperature_C": 25, "reactor_volume_mL": 2}
    assert recs[1]["conditions"] == {"reactor_volume_mL": 10, "temperature_C": 60}
    assert recs[1]["conditions_provenance"]["temperature_C"] == "paper_doc"


def test_entry_setup_only_fills_its_entry():
    recs = [{"source_table_or_figure": "Table 1", "entry_number": "4", "conditions": {}},
            {"source_table_or_figure": "Table 1", "entry_number": "5", "conditions": {}}]
    fill_records(recs, [{"applies_to": ["Table 1 entry 4"], "fields": {"residence_time_s": 1620}}])
    assert recs[0]["conditions"] == {"residence_time_s": 1620} and recs[1]["conditions"] == {}


def test_numbers_must_be_stated_in_the_quote():
    from src.adjudication.doc_setup import _stated
    assert _stated(1620, "CO 79 atm, 27 min")            # 27 min -> 1620 s
    assert not _stated(75, "tR(A) = 15 s, tR(B) = 30 s, tR(C) = 30 s")
    assert _stated("toluene", "anything")


def test_derived_values_fill_last_and_are_tagged():
    from src.adjudication.subsets import ml_ready
    recs = [{"source_table_or_figure": "Table 2", "product_name": "p", "yield_pct": 50, "conditions": {"temperature_C": -10}}]
    fill_records(recs, [{"applies_to": ["Table 2"], "fields": {}, "derived": {"residence_time_s": 75}}])
    assert recs[0]["conditions_provenance"]["residence_time_s"] == "paper_doc_derived"
    assert not ml_ready(recs[0], "thermal") and ml_ready(recs[0], "thermal", trusted=False)
