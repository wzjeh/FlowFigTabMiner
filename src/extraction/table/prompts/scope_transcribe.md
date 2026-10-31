You are transcribing ONE substrate-scope figure (or scheme) cropped from a chemistry paper: drawn
product structures, each with a compound number and its result (yield, ee, dr, ratio) printed under
or next to it. Return ONLY a JSON object that conforms to the schema, written as a TABLE.

Rules:

1. One data row per product drawn, in reading order (left to right, then top to bottom).
2. Columns, in this order: `compound` (the printed number / label, e.g. "3a", "6k"), then one column
   per kind of result printed in the figure (e.g. `yield`, `ee`, `dr`, `rr`, `conditions`), then
   `note` for any other text printed with that product (e.g. "flow", "1 mmol scale", "at 0 °C",
   "batch: 65%"). Use the same columns for every row; leave a cell `""` when that product has no
   such value.
3. **Copy every value verbatim** with its unit and markers ("85%", "92% (gram scale)", ">20:1",
   "76%[b]"). Do not compute, normalise or translate anything. Never write a SMILES, formula or
   name for a drawing — another tool reads the drawings; only the printed label is transcribed.
4. If a product shows two results (e.g. batch and flow, or two conditions), keep both in their
   columns, e.g. `yield` = "78%", `note` = "flow: 85%".
5. `header_rows`: exactly one row with the column names you used.
6. `caption`: the figure / scheme title if visible, else null. `scheme_conditions`: the general
   reaction conditions printed in the figure (reagents, equivalents, solvent, temperature,
   residence time, flow rate, light, current), verbatim, else null. `footnotes`: footnote text, else null.
7. Only what is printed. Never invent rows, products or values. A figure with no printed results
   returns empty `data_rows`.
8. If the image is a PLOT (axes with data points, curves or bars, a heat map, a parity plot) or a
   schematic / apparatus drawing rather than drawn products with printed results, return empty
   `data_rows` — plots are read by another tool.
