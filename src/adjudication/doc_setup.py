"""Document-level completion (the hybrid part of the assembly).

Per-source assembly sees one figure or table plus a text window, so set-up facts stated
elsewhere (reactor volume and diameter, feed concentrations, light source, current density,
GHSV ...) are often missing.  One LLM call reads the whole reading-order document
(``paper.md``: text with the figure / table data blocks in place) and lists the flow set-ups
with the sources they apply to and a verbatim quote for each.  Code then fills only the
fields a record left empty, and only from set-ups whose quote occurs in the document.

Writes ``{work_dir}/paper.md`` (kept for later questions) and ``{work_dir}/doc_setup.json``.
"""
import json
import os
import re
from typing import Dict, List, Optional

from src.adjudication.subsets import condition_fields
from src.llm.json_utils import sanitize_json_text
from src.llm.types import ChatMessage, Role
from src.parsing.paper_doc import build as build_paper_doc

BASE_FIELDS = ["temperature_C", "residence_time_s", "flow_rate_mL_min", "flow_rate_stream1_mL_min",
               "flow_rate_stream2_mL_min", "solvent", "pressure_bar", "reactor_type", "catalyst"]
MAX_DOC_CHARS = 120000

PROMPT = """Below is one flow-chemistry paper as a reading-order document: body text, and at each figure /
table position a data block. List the experimental flow set-ups the paper describes for its OWN
experiments (not literature, not simulations).

For each set-up give:
  "applies_to": the figure / table labels it applies to, e.g. ["Table 1", "Figure 3"], or ["all"]
  "fields": values for any of these keys that the paper states (numbers in the unit named by the key;
            omit a key the paper does not state; never estimate or compute):
            {fields}
  "quote": one verbatim sentence or phrase from the document that states these values

Reply with JSON only: {{"setups": [{{"applies_to": ["all"], "fields": {{...}}, "quote": "..."}}],
 "metrics_reported": ["yield", ...]}}

=== DOCUMENT ===
{doc}"""

_LABEL = re.compile(r"(fig(?:ure)?\.?|table|scheme)\s*(\d+)", re.I)


def _norm_label(s: str) -> Optional[str]:
    m = _LABEL.search(s or "")
    if not m:
        return None
    k = m.group(1).lower()
    return ("figure" if k.startswith("fig") else k) + " " + m.group(2)


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9.%°]+", "", (s or "").lower())


_NUM = re.compile(r"[-+−]?\d+(?:\.\d+)?")
# value as stated -> value in the field's unit: same, min->s, h->s, MPa->bar, atm->bar (approx.)
_UNIT_FACTORS = (1, 60, 3600, 10, 1.01325, 1000, 0.001)


def _stated(value, quote: str) -> bool:
    """A numeric value counts only if the quote states it (directly or in a simple unit
    conversion); text values pass.  Keeps sums and estimates out."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return True
    nums = [float(x.replace("−", "-")) for x in _NUM.findall(quote or "")]
    return any(abs(n * f - value) <= 0.011 * max(abs(value), 1e-9) for n in nums for f in _UNIT_FACTORS)


def _entry(label: str) -> Optional[str]:
    m = re.search(r"\b(?:entry|entries|run)\s*([0-9]+[a-z]?)", label or "", re.I)
    return m.group(1).lower() if m else None


def run_doc_setup(work_dir: str, pdf: str, subset: str, llm, llm_cfg) -> dict:
    doc = build_paper_doc(work_dir, pdf)
    with open(os.path.join(work_dir, "paper.md"), "w") as f:
        f.write(doc)
    fields = BASE_FIELDS + condition_fields(subset)
    prompt = PROMPT.format(fields=", ".join(fields), doc=doc[:MAX_DOC_CHARS])
    out, error = {}, ""
    for _ in range(2):                  # one retry on an invalid reply, then give up (non-fatal)
        resp = llm.chat([ChatMessage(role=Role.USER, content=prompt)], llm_cfg)
        try:
            out = json.loads(re.search(r"\{.*\}", sanitize_json_text(resp.text), re.S).group(), strict=False)
            error = ""
            break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:200]
            prompt += "\n\nYour previous reply was not valid JSON. Reply with the JSON object only."
    squashed = _squash(doc)
    kept = []
    for s in out.get("setups") or []:
        given = {k: v for k, v in (s.get("fields") or {}).items() if k in fields and v not in (None, "", [])}
        vals = {k: v for k, v in given.items() if _stated(v, s.get("quote", ""))}
        derived = {k: v for k, v in given.items() if k not in vals}   # e.g. summed residence times
        quote = _squash(s.get("quote", ""))
        if given and len(quote) >= 8 and quote in squashed:     # deterministic guard: quote must exist
            kept.append({"applies_to": s.get("applies_to") or ["all"], "fields": vals, "derived": derived,
                         "quote": s.get("quote")})
    result = {"setups": kept, "dropped": len(out.get("setups") or []) - len(kept),
              "metrics_reported": out.get("metrics_reported") or [], "error": error,
              "tokens_in": resp.tokens_in, "tokens_out": resp.tokens_out, "model": resp.model}
    with open(os.path.join(work_dir, "doc_setup.json"), "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    return result


def fill_records(records: List[dict], setups: List[dict]) -> int:
    """Fill empty condition fields from the set-ups; a set-up naming the record's own
    figure / table wins over an "all" set-up, and values the quote states win over
    values the model derived (provenance ``paper_doc`` vs ``paper_doc_derived``; the
    trusted dataset view leaves the derived ones out).  Returns the number of fields filled."""
    filled = 0
    for r in records:
        lab = _norm_label(r.get("source_table_or_figure") or "")
        entry = str(r.get("entry_number") or "").strip().lower()
        own = [s for s in setups if lab and any(_norm_label(a) == lab and _entry(a) in (None, entry)
                                                for a in s["applies_to"])]
        own.sort(key=lambda s: not any(_entry(a) for a in s["applies_to"]))   # entry-level first
        general = [s for s in setups if any(str(a).lower() == "all" for a in s["applies_to"])]
        cond = r.setdefault("conditions", {})
        prov = r.setdefault("conditions_provenance", {})
        for key, tag in (("fields", "paper_doc"), ("derived", "paper_doc_derived")):
            for s in own + general:
                for k, v in (s.get(key) or {}).items():
                    if cond.get(k) in (None, ""):
                        cond[k] = v
                        prov[k] = tag
                        filled += 1
    return filled
