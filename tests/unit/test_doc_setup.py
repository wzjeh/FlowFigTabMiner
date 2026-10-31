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
