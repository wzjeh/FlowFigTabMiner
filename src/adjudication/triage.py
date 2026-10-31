"""Paper triage: one LLM call after detection decides the dataset subset, whether
the paper reports experimental reaction outcomes at all, and which figures and
tables carry them.  Written to ``{work_dir}/triage.json``.

Input is the main text up to the reference list plus every detected caption
(``context/*_context.json``); about 10k tokens per paper.
"""
import glob
import json
import os
import re
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from src.adjudication.pdf_parser import PDFParser
from src.llm.json_utils import sanitize_json_text
from src.llm.types import ChatMessage, Role

MAX_TEXT_CHARS = 40000


class SourceVerdict(BaseModel):
    source_id: str
    label: str = ""
    outcome: bool
    why: str = ""


class Stability(BaseModel):
    present: bool = False
    max_hours: Optional[float] = None


# gas_cat-type outcomes, and the out-of-scope reasons no catalytic outcome can rescue
_GAS_CAT_METRIC = re.compile(r"conversion|selectiv|yield|space.velocity|ghsv|whsv|tof|turnover|space.time|sty|rate", re.I)
_HARD_EXCLUDE = re.compile(r"waste|biomass|simulat|cfd|model|review|device|mixing|analytic|combustion|biolog|enzym|ferment|polymer|material", re.I)


class Triage(BaseModel):
    # facts answered by the LLM, in this order (the summary first, so the labels follow from it)
    reaction_summary: str = ""
    driving_force: Literal["heat", "light", "electricity", "plasma"]
    phase: Literal["liquid", "gas_liquid", "gas_solid"]
    defined_small_molecule_products: bool
    out_of_scope: str = ""
    has_experimental_outcomes: bool
    simulation_only: bool = False
    metrics_reported: List[str] = Field(default_factory=list)
    sources: List[SourceVerdict] = Field(default_factory=list)
    stability_reported: Stability = Field(default_factory=Stability)

    @property
    def subset(self) -> str:
        """Dataset subset, derived in code from the facts above."""
        if self.phase == "gas_solid" and self.driving_force == "heat" and self.has_experimental_outcomes \
                and not _HARD_EXCLUDE.search(self.out_of_scope) and any(_GAS_CAT_METRIC.search(m) for m in self.metrics_reported):
            # borderline gas-solid catalysis (NOx SCR, CO / VOC oxidation) counts as gas_cat when it reports
            # gas_cat-type outcomes; lumped product fractions (C5+, C2-C4) are normal here
            return "gas_cat"
        if self.out_of_scope or self.driving_force == "plasma":     # plasma: excluded (Zhao 2026-10-31)
            return "excluded"
        if not self.defined_small_molecule_products:
            return "excluded"
        if self.driving_force == "electricity":
            return "electro"
        if self.driving_force == "light":
            return "photo"
        return "gas_cat" if self.phase == "gas_solid" else "thermal"


PROMPT = """You triage one paper for a dataset of chemical reactions run in continuous flow.
Each dataset record holds reactants, products, conditions (temperature, residence time, flow rate,
concentration, reactor) and an outcome (yield, conversion, selectivity, ee, TOF, faradaic efficiency...).
Papers with both batch and flow experiments count as flow papers.

Answer these facts about the paper's own flow experiments:
1. "reaction_summary": one sentence: which reaction, how it is driven, in what reactor.
2. "driving_force": "plasma" if a non-thermal plasma (DBD, glow, corona, spark discharge) drives it;
   "electricity" if an electric current or potential between electrodes drives the reaction (electrolysis,
   electrosynthesis, CO2 electroreduction); "light" if irradiation drives it (photoredox, photocatalysis,
   UV / visible light); otherwise "heat".
3. "phase": "gas_solid" if gaseous reactants pass over a solid catalyst bed (reforming, CO2 hydrogenation,
   Fischer-Tropsch, SCR of NO, CO or VOC oxidation, cracking); "gas_liquid" if a gas reacts with a liquid
   stream (hydrogenation in a liquid stream, ozonolysis, carbonylation); otherwise "liquid".
4. "defined_small_molecule_products": true if the products are defined small molecules (not polymers,
   materials, nanoparticles, biocrude / fuel fractions, syngas from waste, or unspecified mixtures).
5. "out_of_scope": "" when in scope, otherwise a few words naming why: pollutant degradation or wastewater
   treatment, biological / enzymatic / fermentation, polymer or material synthesis, combustion, biomass or
   waste processing, simulation / CFD / modelling only, device / mixing / analytics only, review.
6. "has_experimental_outcomes": true only if the paper reports measured outcome numbers of its own
   experiments. Simulated, CFD or model-calculated values do not count ("simulation_only": true when the
   paper's only numbers are simulated).
7. "sources": one item per caption listed below; "outcome": true only if that figure or table shows
   measured outcomes of this paper's own experiments with varied conditions or substrates (substrate
   scope schemes with yields count). false for: simulations or model fits; bar charts; graphical
   abstracts / TOC images; schematics, reactor photos, characterisation (XRD, TEM, NMR, adsorption,
   spectra); comparisons with results from other papers; curves of an outcome versus time on stream /
   run time at fixed conditions (stability runs). "why": at most 8 words.
8. "stability_reported": {{"present": true, "max_hours": N}} if the paper reports a long-run or
   time-on-stream stability test, else {{"present": false}}.
9. "metrics_reported": the outcome metrics the paper reports for its own experiments, short names.

Reply with JSON only, keys in this order:
{{"reaction_summary": "...", "driving_force": "heat", "phase": "liquid",
  "defined_small_molecule_products": true, "out_of_scope": "", "has_experimental_outcomes": true,
  "simulation_only": false, "metrics_reported": ["yield"],
  "sources": [{{"source_id": "...", "label": "...", "outcome": true, "why": "..."}}],
  "stability_reported": {{"present": false, "max_hours": null}}}}

=== CAPTIONS (source_id | page | label: caption) ===
{captions}

=== MAIN TEXT (up to the references) ===
{text}"""


def _main_text(pdf: str) -> str:
    text = PDFParser().extract_text(pdf) or ""
    refs = [m.start() for m in re.finditer(r"(?im)^\s*(references|bibliography|literature cited)\s*$", text)]
    if refs and refs[-1] > len(text) * 0.4:
        text = text[: refs[-1]]
    return text[:MAX_TEXT_CHARS]


def _captions(work_dir: str) -> List[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(work_dir, "context", "*_context.json"))):
        c = json.load(open(p))
        out.append({"source_id": c.get("source_id"), "page": c.get("page"), "kind": c.get("kind"),
                    "label": (c.get("label") or "").strip(), "caption": (c.get("caption") or "").strip()[:400]})
    return out


def run_triage(pdf: str, work_dir: str, llm, llm_cfg) -> Triage:
    caps = _captions(work_dir)
    cap_text = "\n".join(f"{c['source_id']} | p{c['page']} | {c['label'] or c['kind']}: {c['caption'] or '(no caption)'}"
                         for c in caps) or "(none detected)"
    prompt = PROMPT.format(captions=cap_text, text=_main_text(pdf))
    last_err = None
    for _ in range(2):
        resp = llm.chat([ChatMessage(role=Role.USER, content=prompt)], llm_cfg)
        try:
            m = re.search(r"\{.*\}", sanitize_json_text(resp.text), re.S)
            tri = Triage.model_validate(json.loads(m.group(), strict=False))
            break
        except Exception as exc:
            last_err = exc
            prompt += "\n\nYour previous reply was not valid JSON for this schema. Reply with the JSON object only."
    else:
        raise ValueError(f"triage reply not valid: {last_err}")
    known = {c["source_id"] for c in caps}
    tri.sources = [s for s in tri.sources if s.source_id in known]
    with open(os.path.join(work_dir, "triage.json"), "w") as f:
        json.dump({"subset": tri.subset, **tri.model_dump(), "tokens_in": resp.tokens_in, "tokens_out": resp.tokens_out,
                   "model": resp.model}, f, indent=1, ensure_ascii=False)
    return tri


def load_triage(work_dir: str) -> Optional[dict]:
    p = os.path.join(work_dir, "triage.json")
    return json.load(open(p)) if os.path.exists(p) else None


def triage_excludes(work_dir: str, source_id: str) -> Optional[str]:
    """Why triage rules this figure / table out as an outcome source, or None.

    Only a captioned source can be ruled out; triage cannot judge one without a
    caption, so those are always assembled.  No triage.json -> None.
    """
    tri = load_triage(work_dir)
    if not tri:
        return None
    base = re.sub(r"_t\d+$", "", source_id)
    for s in tri.get("sources", []):
        if s["source_id"] == base and not s["outcome"]:
            ctx = os.path.join(work_dir, "context", base + "_context.json")
            labelled = os.path.exists(ctx) and (json.load(open(ctx)).get("label") or "").strip()
            return s.get("why") or "no outcome" if labelled else None
    return None
