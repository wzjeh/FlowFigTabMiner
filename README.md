# FlowFigTabMiner

**Automated multimodal mining of structured data locked in the figures and tables of flow chemistry literature.**

Much of the quantitative process data in chemistry papers sits inside figures and tables, where
molecular structures are drawn as images and yields are plotted rather than typed. FlowFigTabMiner
turns these figures and tables into structured reaction records. It chains five custom-trained YOLO
models with chemistry-specific tools (Florence-2/TF-ID, TATR, MolNexTR, PP-OCR via RapidOCR) and uses a
large language model (Claude, Gemini or OpenAI) only for table cells and the final record assembly.
The figure geometry is deterministic (YOLO + RANSAC axis mapping); the LLM reads labels and text.

> W. Zhao, X. Zhong, X. Jouffroy, Y. Ashikari, H. V. Miyagishi, M. S. Qenawy, S. Wang, Y. Peng,
> M. R. Munsyi and A. Nagaki, Automated multimodal mining of structured data locked in the figures
> and tables of flow chemistry literature, *Chem. Sci.*, 2026, DOI: [10.1039/d6sc06681j](https://doi.org/10.1039/d6sc06681j).

## How it works

```
PDF → [0] flow-chem pre-filter → [1] TF-ID detect figures/tables
    → figures: YOLO segment → YOLO detect points → RANSAC axis mapping → legend match
    → tables:  YOLO segment → TATR structure → LLM cells + MolNexTR + RapidOCR
    → [3.5] scheme parsing → compound pool   → [4.5] per-source variable libraries
    → [5] per-source LLM assembly → JSON records → [6] normalize + validate → dataset
```

## Install

Python **3.9**. Run everything from the project root.

```bash
git clone https://github.com/wzjeh/FlowFigTabMiner.git
cd FlowFigTabMiner
python3.9 -m venv flowfigtabminer && source flowfigtabminer/bin/activate
pip install -e .                       # installs deps (requirements.txt) + the CLI
```

**Models** (git-ignored, under `models/`). One Hugging Face repository holds the five YOLO
weights, the MolNexTR checkpoint and the PP-OCR models (ONNX, for RapidOCR), laid out as `config.yaml` expects:

```bash
pip install huggingface_hub
hf download wyzhaoc/FlowFigTabMiner-models --local-dir models/ --exclude "paddlex/*"
```

TF-ID, TATR and docling weights download on first run.

**LLM provider.** One setting in `config.yaml` picks the vendor for every LLM call:

```yaml
llm:
  provider: "claude"          # claude | gemini | openai
  models: {claude: "claude-haiku-5-5", gemini: "gemini-2.5-flash", openai: "gpt-5-nano"}
```

Put the matching key in `.env` (or the environment): `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or
`OPENAI_API_KEY`. `--provider` / `--model` (or `FFTM_LLM_PROVIDER` / `FFTM_LLM_MODEL`) override
the setting for one run. Gemini runs at temperature 0. Current Claude and OpenAI models do not
accept a temperature, so their repeated runs can differ slightly; responses are cached on disk.

```bash
echo "ANTHROPIC_API_KEY=your_key" > .env
```

### Docker

One CPU image runs the whole pipeline. Weights are fetched into the mounted `models/` volume on
first run (about 1.4 GB, once). The table stage needs about 10 GB of RAM.

```bash
mkdir -p models data/input/my_pdfs          # put PDFs in data/input/my_pdfs
docker run --rm -e ANTHROPIC_API_KEY=your_key \
    -v "$PWD/models:/app/models" -v "$PWD/data:/app/data" \
    ghcr.io/wzjeh/flowfigtabminer --dir data/input/my_pdfs
```

Results appear in `data/final_output/`. The image is built from `Dockerfile.full` by the
`docker-full` GitHub Actions workflow.

## Usage

```bash
set -a; source .env; set +a               # load the API key

flowfigtabminer path/to/paper.pdf         # single PDF, full pipeline
flowfigtabminer --dir data/input/corpus   # every PDF in a folder, one subprocess each
flowfigtabminer paper.pdf --steps prefilter,detect          # only these steps
flowfigtabminer paper.pdf --steps assemble,normalize --redo # re-run the LLM assembly
flowfigtabminer paper.pdf --provider gemini                 # another LLM vendor for this run

python scripts/batch_all.py --pdf-dir data/input/corpus --resume   # resumable batch
python scripts/reassemble.py paper.pdf    # re-run only the adjudication stages on existing crops
```

The steps, in order: `prefilter` · `detect` (TF-ID crops) · `figures` · `tables` · `schemes` ·
`context` (paper- and source-level variables) · `assemble` (LLM records) · `normalize`.
Each finished step is recorded in `<work dir>/steps.json` (status, time, LLM, code commit). A
rerun skips steps already done, `--redo` repeats them, and re-running a step also repeats every
later one. A step whose earlier steps have not run is refused.

Flags: `--dir` · `--steps` · `--redo` · `--work-root` · `--out-dir` · `--provider` · `--model` ·
`--no-prefilter` · `--no-smiles-lookup` · `--no-vlm`. Module form: `python -m src.pipeline.main paper.pdf`.

**Python.** The same pipeline as functions:

```python
from src.pipeline.api import Paper, build_llm, extract, detect, figures, tables

extract("paper.pdf", work_root="extract", out_dir="results")    # all steps; returns a status summary

paper, llm = Paper("paper.pdf"), build_llm(provider="openai")    # or one step at a time
detect(paper); figures(paper, llm); tables(paper, llm)
```

## Output

```
data/intermediate/<paper>/   crops, evidence JSONs, compound_pool.json, timing.json, steps.json
  layout.json, context/      crop geometry, figure/table labels, verbatim captions,
                             footnotes and in-box PDF text (from the PDF text layer)
  global_vars.json           paper-level defaults, each with a verbatim quote and scope
  local_vars/, status/       per-source semantics; per-source outcome (ok / filtered / failed)
data/final_output/<paper>_normalized.json   ← primary result (also .xlsx)
```

Each record is one reaction observation: `reactant1/2_smiles+name`, `product_smiles+name+label`,
`yield_pct` / `conversion_pct` / `ee_pct`, a nested `conditions` block (temperature, residence time,
solvent, reactor type, …) and `reaction_class`. SMILES are never guessed. They come from MolNexTR or a
deterministic label/name backfill. Records with neither identity nor outcome are flagged `is_hollow`
and kept; `has_outcome` marks records with a measured yield, conversion, selectivity or ee. Figure
records are built by code from the extracted data points, so numbers are copied, never re-typed.
Condition fields inherited from the paper-level pool are tagged in `conditions_provenance`.

## Configuration

`config.yaml` holds model paths, detection thresholds and LLM settings (`llm.adjudication.model`,
`llm.max_concurrent`, …), each key documented inline. `keywords.yaml` lists table-relevance keywords.
Runtime knobs as environment variables: `OCR_UPSCALE_MAX_SIDE` (default 1600),
`MOLNEXTR_NUM_WORKERS` (default 1), `OCR_PROFILE=1` (timing), `FFTM_OCR_ENGINE=apple` (Apple Vision OCR on macOS).

## Web tool

A hosted version for trial runs, with a per-user allowance:
https://flowfigtabminer-903119038444.asia-northeast1.run.app

## Data and models

Zenodo **[10.5281/zenodo.19436601](https://doi.org/10.5281/zenodo.19436601)**:

| File | Content |
|---|---|
| `organolithium_dataset_R1.xlsx` | 2,357 curated yield-vs-residence-time data points from 25 publications; the 5,351 raw pipeline records for the same 25 publications; per-publication audit |
| `ALL_organolithium_normalized_3195_records.csv` | 3,195 reaction records mined from the 114-publication corpus |
| `corpus_114_publications.csv` | the 114 publications (DOI, year, journal, records contributed) |
| `flowchem-bench-v1.0.4.tar.gz` | extraction benchmark: figure and table crops, ground truth, the outputs of every evaluated system, scoring code |

Custom YOLO weights are also mirrored at **[wyzhaoc/YOLO11](https://huggingface.co/wyzhaoc/YOLO11)**:

| Model | Task | mAP50 |
|-------|------|-------|
| FigSeg (YOLO11m) | figure macro segmentation | 91.7% |
| DataDet (YOLO11m) | figure micro detection | 92.5% |
| TabSeg (YOLO11m) | table segmentation | 94.8% |
| TabMol (YOLO11s) | molecule detection | 95.6% |
| SchemeParse (YOLO11n) | reaction-scheme parsing | 96.5% |

## Benchmark (30 figures, 30 tables)

Extraction F1 on flowchem-bench v1.0.4: 30 figures (971 data points) and 30 tables (2,438 cells)
from 45 flow chemistry articles and supporting-information files. A dash means no component for the
task and counts as 0 in the overall score.

| | FlowFigTabMiner | Gemini 3.1 Pro | Claude Sonnet 4.6 | DePlot | UniChart | Docling |
|---|---|---|---|---|---|---|
| Figures | **0.815** | 0.719 | 0.621 | 0.069 | 0.124 | – |
| Tables | 0.932 | **0.978** | 0.935 | – | – | 0.683 |
| **Overall** | **0.874** | 0.848 | 0.778 | 0.035 | 0.062 | 0.342 |

The published scores were produced with Gemini 2.5 Flash (temperature 0) and PaddleOCR; with
Gemini the pipeline output is byte-identical across repeated runs. RapidOCR runs the same PP-OCR
models and gives the same scores. Claude Haiku 5.5 scores 0.821 (figures), 0.931 (tables) and
0.876 overall. The benchmark archive, with protocol and
scoring code, is in the Zenodo record above.

## How to cite

If you use FlowFigTabMiner, its models, the benchmark or the dataset, please cite:

> W. Zhao, X. Zhong, X. Jouffroy, Y. Ashikari, H. V. Miyagishi, M. S. Qenawy, S. Wang, Y. Peng,
> M. R. Munsyi and A. Nagaki, Automated multimodal mining of structured data locked in the figures
> and tables of flow chemistry literature, *Chem. Sci.*, 2026, DOI: [10.1039/d6sc06681j](https://doi.org/10.1039/d6sc06681j).

```bibtex
@article{zhao2026flowfigtabminer,
  author  = {Zhao, Wenyuan and Zhong, Xianzhu and Jouffroy, Xavier and Ashikari, Yosuke and
             Miyagishi, Hiromichi V. and Qenawy, Mohmmad S. and Wang, Simeng and Peng, Yirui and
             Munsyi, Mikail Raffano and Nagaki, Aiichiro},
  title   = {Automated multimodal mining of structured data locked in the figures and tables of
             flow chemistry literature},
  journal = {Chemical Science},
  year    = {2026},
  doi     = {10.1039/d6sc06681j}
}
```

## License

[PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0): free for academic, research and personal use, including modification and redistribution. Commercial use is not permitted without permission from the authors. See `LICENSE`.
