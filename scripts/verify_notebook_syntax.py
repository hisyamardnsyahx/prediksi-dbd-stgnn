import ast
import json
from pathlib import Path


NB_PATH = Path(__file__).resolve().parent.parent / "notebooks" / "prediksi_dbd_indonesia_stgnn_colab.ipynb"
with open(NB_PATH, encoding="utf-8") as f:
    nb = json.load(f)

parsed = 0
skipped_shell = 0
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    if src.lstrip().startswith("!"):
        skipped_shell += 1
        continue
    ast.parse(src, filename=f"cell_{i}")
    parsed += 1

print({
    "parsed_code_cells": parsed,
    "skipped_shell_cells": skipped_shell,
    "total_cells": len(nb["cells"]),
})
