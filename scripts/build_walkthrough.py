"""Run the local teaching script in cells, then export its notebook and offline viewer."""
import base64
import contextlib
import html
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
cells, pages = [], []
scope = {"__name__":"__main__"}
count = 0
for kind, content in zip(parts[1::2], parts[2::2]):
    if kind:
        text = "\n".join(s.removeprefix("#").removeprefix(" ") for s in content.splitlines()).strip()
        cell = dict(cell_type="markdown", source=text)
        titles = re.findall(r"(?m)^## \d+\. (.+)$",text)
        if titles:
            title = titles[0]
    else:
        count += 1
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), patch.object(plt, "show"):
            exec(compile(content,str(source),"exec"),scope)
        out = buf.getvalue()
        outputs = [dict(output_type="stream",name="stdout",text=out)]
        image = ""
        if plt.get_fignums():
            png = io.BytesIO()
            plt.gcf().savefig(png,format="png",dpi=165)
            (ROOT/"results/paper/sign_walkthrough.png").write_bytes(png.getvalue())
            image = base64.b64encode(png.getvalue()).decode()
            outputs.append(dict(output_type="display_data",metadata={},data={"image/png":image}))
            plt.close("all")
        pages.append((title,content,out,image))
        cell = dict(cell_type="code", source=content.strip(),outputs=outputs,execution_count=count)
    cell.update(id=f"lesson-{len(cells)+1}",metadata={})
    cells.append(cell)

notebook = dict(cells=cells,nbformat=4,nbformat_minor=5,
                metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3")))
(ROOT/"DEMO_CONVEX.ipynb").write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n")
notes = [
    "Hai symbol phức tạo bốn ẩn thực. Trị riêng nhỏ nhất của Q bằng 0,81342, lớn hơn 0. Bài toán có một nghiệm tối ưu duy nhất.",
    "Kẹp đưa nghiệm vào hộp. Thử giảm riêng tọa độ thứ ba đi 0,01. Chi phí giảm từ 0,341359 xuống 0,339960 nên điểm đã kẹp vẫn chưa tối ưu.",
    "Bắt đầu ở 0. Bước gradient đầu tiên đưa tọa độ thứ hai tới 0,79751. Phép chiếu đưa nó về cận 0,70711.",
    "Kéo thanh bên dưới để xem các lần cập nhật. Với riêng ô này, PGD cần 18 bước để đạt ngưỡng dừng 10⁻⁵.",
    "Ba tọa độ ở cận trên có gradient âm. Tăng chúng sẽ ra khỏi hộp. Tọa độ thứ ba còn tự do nên gradient của nó phải bằng 0.",
    "So sánh bước 8 và 9. Khi hai đầu khoảng đều âm, nghiệm tối ưu phải có phần ảo âm. Ta đã biết quyết định của nghiệm dù chưa biết bit phát.",
    "Đường xanh đậm bên trái là chặn trên. Bên phải, từ bước 9 dải xanh nằm trọn dưới đường 0. Đây là chặn tất định của sai số tối ưu.",
    "Cả hai ô đều giảm chi phí. Ở ô (5, 7), dấu mới khớp bit phát. Ở ô (1, 8), dấu mới lại sai. Kiểm tra KKT và kiểm tra BER trả lời hai câu hỏi khác nhau.",
    "Tại ô (1, 11), bán kính 0,81081 vượt ngưỡng 0,62828. Nghiệm robust bằng 0 làm chi phí Φ95 thấp nhất nhưng sai hai trong bốn bit."
]
assert len(pages)==len(notes)==9
steps = []
for k,x,cost,eta,gap in scope["history"]:
    r = scope["radius"](gap)
    steps.append([k,float(x[2]),float(cost),float(eta),float(x[2]-r),float(x[2]+r)])
template = (ROOT/"scripts/walkthrough_template.html").read_text()
sections = []
for n,(title,code,out,image) in enumerate(pages,1):
    extra = ""
    if n in (4,6,7):
        extra = '<div class="slider"><label>Bước <b></b> / 18<input aria-label="Bước PGD" type="range" min="0" max="18" value="8"></label><output></output></div>'
    media = f'<img alt="Chi phí và miền chứa nghiệm" src="data:image/png;base64,{image}">' if image else ""
    sections.append(f'''<section id="p{n}" {"hidden" if n!=1 else ""}>
<h1>{html.escape(title)}</h1><p>{notes[n-1]}</p>{extra}{media}
<details><summary>Xem code Python</summary><pre class="code">{html.escape(code.strip())}</pre></details>
<pre class="result">{html.escape(out.strip())}</pre></section>''')
(ROOT/"DEMO_CONVEX.html").write_text(template.replace("<!--PAGES-->", "\n".join(sections)).replace("/*STEPS*/",json.dumps(steps)))
print("Exported", count, "executed code cells.")
