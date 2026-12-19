"""Run the walkthrough and save the executed notebook."""
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
source = ROOT/"scripts/walkthrough.py"
parts = re.split(r"(?m)^# %%(\s*\[markdown\])?\n", source.read_text())
cells = []
scope = {"__name__":"__main__"}
count = 0
for kind, content in zip(parts[1::2], parts[2::2]):
    if kind:
        text = "\n".join(s.removeprefix("#").removeprefix(" ") for s in content.splitlines()).strip()
        cell = dict(cell_type="markdown", source=text)
    else:
        count += 1
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), patch.object(plt, "show"):
            exec(compile(content,str(source),"exec"),scope)
        out = buf.getvalue()
        outputs = [dict(output_type="stream",name="stdout",text=out)]
        if plt.get_fignums():
            png = io.BytesIO()
            plt.gcf().savefig(png,format="png",dpi=165)
            (ROOT/"results/paper/sign_walkthrough.png").write_bytes(png.getvalue())
            image = base64.b64encode(png.getvalue()).decode()
            outputs.append(dict(output_type="display_data",metadata={},data={"image/png":image}))
            plt.close("all")
        cell = dict(cell_type="code", source=content.strip(),outputs=outputs,execution_count=count)
    cell.update(id=f"lesson-{len(cells)+1}",metadata={})
    cells.append(cell)

notebook = dict(cells=cells,nbformat=4,nbformat_minor=5,
                metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3")))
(ROOT/"DEMO_CONVEX.ipynb").write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n")
print("Exported", count, "executed code cells.")
