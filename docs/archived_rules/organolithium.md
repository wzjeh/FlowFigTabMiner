# Archived organolithium-specific rules

The corpus run (four subsets: thermal / photo / electro / gas_cat) needs general prompts. The
organolithium wording below was removed or generalised on branch `feat/doc-level-assembly`.
The paper version (flowchem-bench, Chemical Science R1) keeps it: tag `pre-doclevel` on main.

To restore: put the text back at the place given, or `git checkout pre-doclevel -- <file>`.

## 1. Rule 13 (`src/adjudication/per_source_prompts.py`, `_BASE_RULES`)

Before:

    13. REACTION CLASS: REQUIRED on every record.  Read the paper text, identify the single
        main organolithium-enabled transformation of the paper, and assign that SAME class to
        every record from this source.  Use "other" if none fit.  Never leave reaction_class null.

Now: "identify the single main transformation of the paper". Reason: in the corpus most papers
are not organolithium chemistry, so the old wording pushed every paper towards organolithium classes.

## 2. reaction_class vocabulary (`_OUTPUT_SCHEMA`, `post_processor._REACTION_CLASS_SYNONYMS`)

Not removed. The organolithium classes ("nucleophilic addition", "halogen-metal exchange",
"directed metalation", "anionic cyclization") stay. General classes were added: cycloaddition,
rearrangement, substitution, condensation, multicomponent, dehydrogenation, reforming,
CO2 conversion, NOx reduction. To restore the old list, delete the added entries in both places.

## 3. Kept unchanged

- `_DOMAIN_KNOWLEDGE`: the default reactor "T-shaped micromixer + capillary/coil reactor" only
  applies "for organolithium flow chemistry papers", so it is kept.
- `post_processor` organolithium synonyms and regexes (carbolithiation, directed lithiation, …).
- `molnextr/abbrs.py` organolithium labels.
