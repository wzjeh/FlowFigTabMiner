"""Build one reading-order document (paper.md) from a paper's PDF and its
FlowFigTabMiner intermediates: body text in column order, and at each figure /
table position a data block (caption, footnote, table CSV with row ids, figure
axes / series / point summary, extraction status).  Compound labels harvested
from schemes go at the end.

Figure blocks carry a summary, not every point: the assembly LLM maps axes and
series to fields and code copies the numbers.
"""
import csv
import glob
import json
import os
import re

import fitz

REF_RE = re.compile(r"^\s*(references|notes and references|references and notes|bibliography|literature cited)\b", re.I)
CAP_RE = re.compile(r"^\s*(fig\.?|figure|table|scheme|chart)\s*\d", re.I)


def _blocks(page):
    h = page.rect.height
    out = []
    for b in page.get_text("blocks") or []:
        if len(b) > 6 and b[6] != 0:
            continue
        text = " ".join((b[4] or "").split())
        if not text or b[3] < 0.05 * h or b[1] > 0.95 * h:
            continue
        if re.fullmatch(r"\d{1,4}", text):
            continue
        out.append({"bbox": list(b[:4]), "text": text})
    return out


def _inside(bb, box, tol=2.0):
    cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
    return box[0] - tol <= cx <= box[2] + tol and box[1] - tol <= cy <= box[3] + tol


def _reading_order(items, width):
    """Two-column aware order: full-width items split the page into bands;
    within a band the left column comes before the right one."""
    mid = width / 2
    items = sorted(items, key=lambda it: (it["bbox"][1], it["bbox"][0]))
    out, band = [], []

    def flush():
        left = [i for i in band if i["bbox"][2] <= mid + 20]
        right = [i for i in band if i not in left]
        out.extend(sorted(left, key=lambda i: i["bbox"][1]) + sorted(right, key=lambda i: i["bbox"][1]))
        band.clear()

    for it in items:
        x0, _, x1, _ = it["bbox"]
        if x0 < mid - 20 and x1 > mid + 20:
            flush()
            out.append(it)
        else:
            band.append(it)
    flush()
    return out


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def figure_block(work, ctx, max_points):
    sid = ctx["source_id"]
    lines = [f'<<FIGURE id="{sid}" label="{ctx.get("label") or ""}" page="{ctx.get("page")}">>']
    if ctx.get("caption"):
        lines.append("caption: " + ctx["caption"])
    if ctx.get("footnote"):
        lines.append("footnote: " + ctx["footnote"])
    evs = sorted(glob.glob(os.path.join(glob.escape(work), "macro_cleaned", glob.escape(sid) + "_t*_evidence.json")))
    evs += sorted(glob.glob(os.path.join(glob.escape(work), "macro_cleaned", glob.escape(sid) + "_evidence.json")))
    if not evs:
        st = os.path.join(work, "status", sid + ".json")
        reason = json.load(open(st)).get("reason", "") if os.path.exists(st) else "no data extracted"
        lines.append(f"data: none ({reason})")
    for ev_path in evs:
        ev = json.load(open(ev_path))
        meta, te = ev.get("meta", {}), ev.get("text_evidence", {})
        facts = meta.get("facts", {})
        fid = meta.get("figure_id", os.path.basename(ev_path).replace("_evidence.json", ""))
        rd = ev.get("raw_data") or []
        lines.append(f'  <<PANEL data_id="{fid}" panel="{te.get("panel_marker") or ""}" type="{facts.get("chart_type") or meta.get("figure_type")}" points={len(rd)}>>')
        for axis, key, ticks in (("x", "x_axis_title", "x_ticks"), ("y_left", "y_axis_title", "y_left_ticks"),
                                 ("y_right", None, "y_right_ticks")):
            title = " ".join(t if isinstance(t, str) else str(t.get("text", t)) for t in (te.get(key) or [])) if key else ""
            scale = facts.get(f"{axis}_scale", "")
            tk = facts.get(ticks)
            if title or tk:
                lines.append(f"  axis {axis}: title={title!r} scale={scale} ticks={tk}")
        for k in ("legend_text", "chart_text"):
            if te.get(k):
                vals = [t if isinstance(t, str) else t.get("text", t) for t in te[k]]
                lines.append(f"  {k}: {json.dumps(vals, ensure_ascii=False)[:600]}")
        if not rd:
            lines.append("  points: none")
        else:
            cols = [c for c in rd[0] if c not in ("Series",)]
            series = {}
            for p in rd:
                series.setdefault(p.get("Series", "Default"), []).append(p)
            for s, pts in series.items():
                rng = []
                for c in cols:
                    vals = [p[c] for p in pts if isinstance(p.get(c), (int, float))]
                    if vals:
                        rng.append(f"{c} {_fmt(min(vals))}..{_fmt(max(vals))}")
                lines.append(f"  series {s!r}: {len(pts)} points; " + "; ".join(rng))
                for p in pts[:max_points]:
                    lines.append("    " + ", ".join(f"{c}={_fmt(p[c])}" for c in cols if p.get(c) is not None))
                if len(pts) > max_points:
                    lines.append(f"    ... {len(pts) - max_points} more points in {fid}")
        lines.append("  <</PANEL>>")
    lines.append("<</FIGURE>>")
    return "\n".join(lines)


def table_block(work, ctx):
    sid = ctx["source_id"]
    lines = [f'<<TABLE id="{sid}" label="{ctx.get("label") or ""}" page="{ctx.get("page")}">>']
    ev_path = os.path.join(work, "tables", sid, sid + "_evidence.json")
    ev = json.load(open(ev_path)) if os.path.exists(ev_path) else {}
    caption = ctx.get("caption") or ev.get("caption_text") or ""
    if caption:
        lines.append("caption: " + caption)
    if ev.get("scheme_conditions"):
        lines.append("conditions drawn above the table: " + ev["scheme_conditions"])
    csv_path = ev.get("csv_path") or os.path.join(work, "tables", sid + "_extracted.csv")
    if ev and str(ev.get("parse_status", "ok")).startswith("failed"):
        lines.append(f"data: none (transcription {ev.get('parse_status')})")
    elif os.path.exists(csv_path):
        hdr = int(ev.get("header_row_count") or 1)
        with open(csv_path, newline="") as f:
            rows = list(csv.reader(f))
        lines.append(f"rows (data_id={sid}; the first {hdr} row(s) are the header; r1.. are data rows):")
        lines.append("  col | " + " | ".join(f"c{j + 1}" for j in range(max(len(r) for r in rows) if rows else 0)))
        for i, r in enumerate(rows):
            tag = "h" if i < hdr else f"r{i - hdr + 1}"
            lines.append(f"  {tag} | " + " | ".join(c.strip() for c in r))
        if ev.get("molecules"):
            mols = ev["molecules"] if isinstance(ev["molecules"], list) else []
            for m in mols:
                if isinstance(m, dict) and m.get("smiles"):
                    lines.append(f"  structure at {m.get('cell') or m.get('row')}: {m['smiles']}")
    else:
        lines.append("data: none (no table extracted)")
    note = ev.get("table_note_text") or ctx.get("footnote")
    if note:
        lines.append("footnote: " + note)
    lines.append("<</TABLE>>")
    return "\n".join(lines)


def build(work, pdf=None, max_points=6):
    layout = json.load(open(os.path.join(work, "layout.json")))
    pdf = pdf or layout["pdf"]
    contexts = {}
    for p in glob.glob(os.path.join(glob.escape(work), "context", "*_context.json")):
        c = json.load(open(p))
        contexts[c["source_id"]] = c
    by_page = {}
    for s in layout.get("sources", []):
        ctx = dict(contexts.get(s["source_id"], {}), **{"source_id": s["source_id"], "kind": s["kind"]})
        ctx.setdefault("page", s["page"])
        by_page.setdefault(int(s["page"]), []).append((s["bbox_pt"], ctx))

    doc = fitz.open(pdf)
    out = [f"# {os.path.basename(work.rstrip('/'))}"]
    stop = False
    for pno in range(len(doc)):
        page = doc[pno]
        srcs = by_page.get(pno + 1, [])
        captions = [(c.get("caption") or "")[:40].lower() for _, c in srcs if c.get("caption")]
        items = []
        for b in _blocks(page):
            if any(_inside(b["bbox"], box) for box, _ in srcs):
                continue                         # text inside a figure / table crop
            low = b["text"].lower()
            if CAP_RE.match(b["text"]) and any(cap and low.startswith(cap[:25]) for cap in captions):
                continue                         # caption: printed inside the data block
            items.append({"bbox": b["bbox"], "text": b["text"]})
        for box, ctx in srcs:
            items.append({"bbox": list(box), "src": ctx})
        out.append(f"\n[page {pno + 1}]")
        for it in _reading_order(items, page.rect.width):
            if "src" in it:
                c = it["src"]
                out.append(table_block(work, c) if c["kind"] == "table" else figure_block(work, c, max_points))
                continue
            if REF_RE.match(it["text"]) and len(it["text"]) < 60:
                stop = True
                break
            out.append(it["text"])
        if stop:
            break

    pool_path = os.path.join(work, "compound_pool.json")
    if os.path.exists(pool_path):
        pools = json.load(open(pool_path))
        out.append("\n<<COMPOUNDS from scheme images (label -> SMILES read by MolNexTR)>>")
        for name, pool in pools.items():
            for label, smi in (pool or {}).items():
                smi = smi.get("smiles") if isinstance(smi, dict) else smi
                out.append(f"  {label}: {smi}  [{name}]")
        out.append("<</COMPOUNDS>>")
    return "\n".join(out) + "\n"
