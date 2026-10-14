import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const source = fs.readFileSync(path.join(__dirname, "create_colab_notebook.py"), "utf8");
const cells = [];
const pattern = /(md|code)\(\s*(?:"""([\s\S]*?)"""|"([^"]*)")\s*\)/g;
let match;

while ((match = pattern.exec(source)) !== null) {
  const type = match[1] === "md" ? "markdown" : "code";
  const text = (match[2] ?? match[3] ?? "").trim();
  const cell = {
    cell_type: type,
    metadata: {},
    source: text.split(/\n/).map((line, idx, arr) => line + (idx < arr.length - 1 ? "\n" : "")),
  };
  if (type === "code") {
    cell.execution_count = null;
    cell.outputs = [];
  }
  cells.push(cell);
}

const notebook = {
  cells,
  metadata: {
    colab: { provenance: [] },
    kernelspec: { display_name: "Python 3", name: "python3" },
    language_info: { name: "python" },
  },
  nbformat: 4,
  nbformat_minor: 5,
};

const outPath = path.join(rootDir, "notebooks", "prediksi_dbd_indonesia_stgnn_colab.ipynb");
fs.mkdirSync(path.dirname(outPath), { recursive: true });
fs.writeFileSync(
  outPath,
  JSON.stringify(notebook, null, 2),
  "utf8",
);
console.log(`Wrote ${outPath} with ${cells.length} cells`);
