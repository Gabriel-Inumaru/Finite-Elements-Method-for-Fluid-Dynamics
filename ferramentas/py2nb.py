"""Converte um script no formato "percent" (células marcadas com `# %%`)
num notebook Jupyter e o executa, gravando as saídas no próprio .ipynb.

Uso (com o ambiente do Firedrake ativo):
    source ~/usp/elementos-finitos/ativar-firedrake.sh
    python ferramentas/py2nb.py ex01/ex01.py          # gera ex01/ex01.ipynb executado
    python ferramentas/py2nb.py ex01/ex01.py --no-exec

Células:
    # %%                -> célula de código
    # %% [markdown]     -> célula de texto; cada linha começa com "# "
"""
import argparse
import os
import re
import sys

import nbformat
from nbclient import NotebookClient


def parse_percent(path):
    cells = []
    kind, buf = None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "markdown":
            lines = []
            for ln in text.split("\n"):
                if ln.startswith("# "):
                    lines.append(ln[2:])
                elif ln.startswith("#"):
                    lines.append(ln[1:])
                else:
                    lines.append(ln)
            cells.append(nbformat.v4.new_markdown_cell("\n".join(lines)))
        elif text:
            cells.append(nbformat.v4.new_code_cell(text))

    with open(path, encoding="utf-8") as fh:
        for line in fh.read().split("\n"):
            m = re.match(r"^# %%( \[markdown\])?", line)
            if m:
                flush()
                kind = "markdown" if m.group(1) else "code"
                buf = []
            else:
                if kind is None:
                    kind = "code"
                buf.append(line)
    flush()
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--force", action="store_true", help="sobrescreve um .ipynb existente")
    ap.add_argument("--timeout", type=int, default=7200)
    args = ap.parse_args()

    script = os.path.abspath(args.script)
    nb = nbformat.v4.new_notebook()
    nb.cells = parse_percent(script)
    nb.metadata["kernelspec"] = {"name": "firedrake-relatorio",
                                 "display_name": "Firedrake (relatorio)",
                                 "language": "python"}
    out = os.path.splitext(script)[0] + ".ipynb"
    if os.path.exists(out) and not args.force:      # não apaga edições feitas à mão no notebook
        out = os.path.splitext(script)[0] + "_novo.ipynb"
    if not args.no_exec:
        client = NotebookClient(nb, timeout=args.timeout,
                                kernel_name="firedrake-relatorio",
                                resources={"metadata": {"path": os.path.dirname(script)}})
        client.execute()
    nbformat.write(nb, out)
    print("gravado:", out)


if __name__ == "__main__":
    sys.exit(main())
