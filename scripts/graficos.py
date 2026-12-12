from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]/"curvas"
with (root/"perdida_poster.csv").open() as f:
    rows=list(csv.DictReader(f))
fig,axs=plt.subplots(2,2,figsize=(9,6),sharex=True,sharey=True,layout="constrained")
methods=(("base","Base","#CE5806"),("xdog","XDoG","#087D4C"),("mapa_textual","Mapa textual","#7139C5"))
for i,n in enumerate(("8","16")):
    for j,(q,name) in enumerate((("camel","Camello"),("flamingo","Flamenco"))):
        ax=axs[i,j]
        for key,label,color in methods:
            found=sorted((int(r["paso"]),float(r["perdida"])) for r in rows if (r["imagen"],r["trazos"],r["metodo"])==(q,n,key))
            ax.plot(*zip(*found),color=color,marker="o",label=label)
        ax.set_title(f"{name} · {n} trazos")
        ax.set(xlim=(-4,304),ylim=(.18,.55),xticks=(0,100,200,300))
        ax.grid(axis="y",alpha=.23)
        if i==0 and j==0: ax.legend()
fig.supxlabel("Pasos de optimización")
fig.supylabel("Pérdida de imagen")
for extension in ("png","pdf"):fig.savefig(root/f"perdida_poster.{extension}",dpi=180)
