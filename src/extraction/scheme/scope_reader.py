"""Substrate-scope figures -> tables.

A scope figure (drawn products, each with a compound number and a yield printed under it) is
not a plot, so macro YOLO rejects it and the figure pipeline reads nothing.  Triage marks it
as an outcome source.  Here the VLM transcribes such a figure as a table (compound | yield |
ee | ... | note) with the scope prompt; the result is written in the table layout
(``tables/<id>/<id>_evidence.json`` + ``tables/<id>_extracted.csv``) so the table assembly
path handles it, and compound labels link to SMILES through ``compound_pool.json``.
"""
import csv
import glob
import json
import os
import shutil
from pathlib import Path
from typing import List

from src.adjudication.triage import load_triage
from src.pipeline.status import write_status

PROMPT_PATH = Path(__file__).resolve().parents[1] / "table" / "prompts" / "scope_transcribe.md"


def scope_candidates(work_dir: str) -> List[str]:
    """Figure sources triage calls outcome sources that the figure pipeline did not extract."""
    tri = load_triage(work_dir) or {}
    out = []
    for s in tri.get("sources", []):
        sid = s["source_id"]
        if not s.get("outcome") or "_figure_" not in sid:
            continue
        if not os.path.exists(os.path.join(work_dir, "figures", sid + ".png")):
            continue
        mc = os.path.join(glob.escape(work_dir), "macro_cleaned", glob.escape(sid))
        if glob.glob(mc + "_evidence.json") or glob.glob(mc + "_t*_evidence.json"):
            continue                    # read as a plot by the figure pipeline
        out.append(sid)
    return out


def read_scope_figures(work_dir: str, transcriber) -> int:
    """Transcribe every scope candidate; returns the number written as tables."""
    written = 0
    for sid in scope_candidates(work_dir):
        tr = transcriber.transcribe(Path(work_dir) / "figures" / f"{sid}.png")
        tdir = os.path.join(work_dir, "tables", sid)
        csv_path = os.path.join(work_dir, "tables", f"{sid}_extracted.csv")
        if not tr.ok:
            shutil.rmtree(tdir, ignore_errors=True)          # a scope table from an earlier run is stale now
            if os.path.exists(csv_path):
                os.remove(csv_path)
            write_status(work_dir, sid, "scope_vlm", "failed", tr.notes or "no rows")
            continue
        os.makedirs(tdir, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerows(tr.header_rows + tr.data_rows)
        ctx_p = os.path.join(work_dir, "context", sid + "_context.json")
        ctx = json.load(open(ctx_p)) if os.path.exists(ctx_p) else {}
        ev = {"csv_path": csv_path, "num_extracted": len(tr.data_rows) * tr.n_cols, "n_rows": len(tr.data_rows),
              "n_cols": tr.n_cols, "header_row_count": len(tr.header_rows),
              "caption_text": ctx.get("caption") or tr.caption, "table_note_text": tr.footnotes,
              "scheme_conditions": tr.scheme_conditions, "is_relevant": True, "parse_status": "ok",
              "source_kind": "scope_figure", "molecules": [], "n_molecules": 0,
              "transcriber": {"model": tr.model, "tokens_in": tr.tokens_in, "tokens_out": tr.tokens_out,
                              "notes": tr.notes}}
        with open(os.path.join(tdir, f"{sid}_evidence.json"), "w") as f:
            json.dump(ev, f, indent=1, ensure_ascii=False)
        write_status(work_dir, sid, "scope_vlm", "ok", f"{len(tr.data_rows)} rows")
        written += 1
    return written
