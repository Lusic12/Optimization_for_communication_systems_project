"""Draw the analytic two-coordinate example from the nominal QP section."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "results/paper")
root = parser.parse_args().output
root.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "svg.hashsalt": "box-example"})
Q = np.array([[2., 1.], [1., 2.]])
p = np.array([1.9, .8])
c = 1 / np.sqrt(2)
ridge = np.linalg.solve(Q, p)
clip = np.clip(ridge, -c, c)
solution = np.array([c, (p[1]-c)/2])
assert np.allclose(np.clip(solution-(Q@solution-p),-c,c),solution)
x, y = np.meshgrid(np.linspace(.35,1.18,450), np.linspace(-.32,.35,350))
dx, dy = x-ridge[0], y-ridge[1]
cost = dx**2+dx*dy+dy**2
fig, ax = plt.subplots(figsize=(5.4,3.35),layout="constrained")
ax.axvspan(.35,c,color="#e5f4f0")
ax.contour(x,y,cost,levels=[.01,.035,.75*(1-c)**2,(1-c)**2,.15,.24,.36],
           colors="#9aaec1",linewidths=.85)
ax.axhline(0,color="#405b72",lw=1,ls="--")
ax.axvline(c,color="#193955",lw=1.4)
ax.text(.37,.281,"Feasible region",color="#00776c",weight="bold")
ax.text(c+.012,.28,r"$u_1=1/\sqrt{2}$",color="#193955")
ax.plot([ridge[0],c],[-.1,-.1],color="#b44619",lw=1.5,ls=":")
for v,label,xy,color in [(ridge,"Ridge",(.98,-.235),"#193955"),
                          (clip,"Clipped",(.44,-.222),"#b44619"),
                          (solution,"Box optimum",(.395,.145),"#00776c")]:
    ax.scatter(*v,s=60,color=color,zorder=5)
    ax.annotate(label,xy=v,xytext=xy,color=color,weight="bold",
                arrowprops=dict(arrowstyle="-",shrinkB=6,color=color))
ax.set(xlim=(.35,1.18),ylim=(-.32,.35),xlabel=r"$u_1$",ylabel=r"$u_2$",
       xticks=[.4,.6,.8,1,1.15],yticks=[-.3,-.2,-.1,0,.1,.2,.3])
ax.spines[['top','right']].set_visible(False)
fig.savefig(root/"box_geometry.svg",metadata={"Date":None})
fig.savefig(root/"box_geometry.png",dpi=180)
