import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from demo import load_example

tables = Path("results/tables")
root = Path("results/public")
figures = Path("figures")
figures.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":9, "axes.spines.top":False, "axes.spines.right":False, "axes.prop_cycle":plt.cycler(color=["#17496b", "#c76126", "#1b866f", "#9364ac", "#666666"])})
methods = ["standard","bg","balanced","w75","fg"]
names = ["Standard","Background","Balanced","75% FG","Foreground"]


def finish(fig, name):
    fig.savefig(figures/f"{name}.png", dpi=220,bbox_inches="tight")
    plt.close(fig)


def error_figure():
    labels,row,mask,maps,_ = load_example()
    y,key = row["label"],row["id"]
    mean = maps["original"].mean((1,2))
    mean[y] = np.inf
    rival = mean.argmin()
    diffs = [a[rival]-a[y] for a in maps.values()]
    lim = np.quantile(np.abs(diffs),.97)
    fig,axes = plt.subplots(3,3,figsize=(7,6.6),layout="constrained")
    for i,(c,a) in enumerate(maps.items()):
        axes[0,i].imshow(Image.open("data/demo/" + c + ".JPEG"))
        axes[0,i].set_title(c.replace("_"," ").title())
        im = axes[1,i].imshow(a[y],vmin=0,vmax=.4,cmap="magma")
        dm = axes[2,i].imshow(diffs[i],vmin=-lim,vmax=lim,cmap="RdBu")
        for ax in axes[1:, i]:
            ax.contour(mask,levels=[.5],colors="white",linewidths=.6)
        for ax in axes[:, i]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[1,0].set_ylabel("True class error")
    axes[2,0].set_ylabel("Rival − true error")
    fig.colorbar(im,ax=axes[1,:],shrink=.8)
    fig.colorbar(dm,ax=axes[2,:],shrink=.8)
    fig.suptitle(f"{key}    •    True class {labels[y]}    •    Fixed rival {labels[rival]}")
    finish(fig,"error_maps")


def plot():
    matched = pd.read_csv(tables/"matched.csv")
    base = matched[matched.stage == "base"]
    fig,ax = plt.subplots(figsize=(7.3,3.6),layout="constrained")
    values = base.pivot(index=["dataset", "condition"], columns="method", values="accuracy")[methods]
    values.index = [f"{d} · {c}" for d,c in values.index]
    values.columns = names
    (100*values).plot.barh(ax=ax,width=.82)
    ax.set_xlabel("Accuracy on mask-eligible images (%)")
    ax.set_ylabel("")
    ax.legend(ncol=3,fontsize=8,loc="lower center",bbox_to_anchor=(.5,1))
    finish(fig,"regional")
    data = pd.read_csv(tables/"predictions.csv")
    mask = (data.dataset == "waterbirds") & (data.stage == "base") & (data.seed == 42)
    birds = data[mask]
    birds = birds[birds.coverage.between(0,1,inclusive="neither")]
    groups = birds.pivot_table(index="group", columns="method", values="correct")[methods]
    groups.columns = names
    groups.index = ["Landbird / land", "Landbird / water", "Waterbird / land", "Waterbird / water"]
    fig,ax = plt.subplots(figsize=(6,3),layout="constrained")
    (groups*100).plot.barh(ax=ax)
    ax.set_xlabel("Waterbirds group accuracy (%)")
    ax.legend(ncol=3,fontsize=8,bbox_to_anchor=(.5,1),loc="lower center")
    finish(fig,"groups")
    sens = pd.read_csv(tables/"sensitivity.csv")
    mask = (sens.dataset == "imagenet9") & (sens.stage == "base") & (sens.seed == 42)
    subset = sens[mask]
    fig,axes = plt.subplots(1,2,figsize=(6.7,2.7),layout="constrained")
    for c, g in subset.groupby("condition"):
        by = g.groupby("t").mse.mean()
        axes[0].plot(["Early", "Middle", "Late"], g[["early", "middle", "late"]].mean(), "o-", label=c)
        axes[1].plot(by.index,by,"o-",label=c)
    axes[0].set_ylabel("Relative foreground activation change")
    axes[1].set_ylabel("Foreground prediction-change MSE")
    axes[1].set_xlabel("Diffusion timestep")
    axes[0].legend()
    finish(fig,"layer_timestep")
    latent = sens[(sens.stage == "controls") & (sens.condition == "latent_rand")]
    if len(latent):
        fig,axes = plt.subplots(1,2,figsize=(7,2.7),layout="constrained")
        ref = latent[latent.layer == "base"]
        ref.groupby("t")[["early", "middle", "late"]].mean().plot(ax=axes[0], marker="o")
        axes[0].set(xlabel="Timestep", ylabel="Relative foreground activation change", xticks=[200, 500, 800])
        effects = latent[latent.layer != "base"]
        effects = effects.groupby(["layer","control"]).mse.mean()
        effects = effects.unstack()
        effects[["true","shift","random"]].plot.bar(ax=axes[1],rot=0)
        axes[1].axhline(ref.mse.mean(),ls="--",color="black",lw=1,label="baseline")
        axes[1].set(xlabel="", ylabel="Foreground prediction-change MSE", ylim=(0, .021))
        axes[1].legend(ncol=2,fontsize=7,loc="upper center")
        finish(fig,"latent_controls")
    times = pd.read_csv(tables/"timesteps.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), layout="constrained", sharey=True)
    for ax, (ds, g) in zip(axes, times.groupby("dataset")):
        for _, r in g.iterrows():
            ax.plot([200,500,800],100*r.iloc[2:].astype(float),"o-",label=r.condition)
        ax.set(ylim=(0,100),xticks=[200,500,800],title=ds,xlabel="Timestep")
        ax.legend(fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.24))
    axes[0].set_ylabel("Single-draw accuracy (%)")
    finish(fig,"timesteps")
    bench = pd.DataFrame(json.loads(Path("results/benchmark.json").read_text())["rows"])
    fig,axes = plt.subplots(1,2,figsize=(6.5,2.4),layout="constrained")
    values = [bench.samples_sec,bench.peak_allocated_bytes/2**30]
    labels = ["U-Net samples / second","Peak allocation (GiB)"]
    for ax, v, label in zip(axes, values, labels):
        ax.plot(bench.batch.astype(str),v,"o-")
        ax.set_xlabel("Batch size")
        ax.set_ylabel(label)
    finish(fig,"runtime")
    if (root/"selection.json").exists():
        cal = pd.DataFrame(json.loads((root/"selection.json").read_text())["calibration"])
        grid = cal[cal.layer.isin(["early","middle","late"])]
        grid = grid.pivot(index="layer",columns="alpha",values="accuracy")
        grid = grid.loc[["early","middle","late"]]*100
        fig,ax = plt.subplots(figsize=(5,2.3),layout="constrained")
        ax.imshow(grid,cmap="Blues",vmin=0,vmax=100,aspect="auto")
        for (i, j), v in np.ndenumerate(grid.values):
            color = "black"
            if v > 55:
                color = "white"
            ax.text(j,i,f"{v:.1f}",ha="center",va="center",color=color)
        ax.set_xticks(range(5),grid.columns)
        ax.set_yticks(range(3),grid.index)
        ax.set_xlabel("Background multiplier α")
        ax.set_title("Calibration accuracy (%) · 9 identities × 3 conditions")
        finish(fig,"ablation")
    if (matched.stage == "transfer").any():
        sub = matched[matched.method.isin(["standard","w75"])]
        v = sub.pivot(index=["dataset", "condition"], columns=["layer", "method"], values="gain")
        v = v.drop(columns=[("base","standard")])
        v.columns = [a + " / " + b for a,b in v.columns]
        v.index = [d + " · " + c for d,c in v.index]
        fig,ax = plt.subplots(figsize=(7.2,4.6),layout="constrained")
        (100*v).plot.barh(ax=ax)
        ax.axvline(0,color="black",lw=.7)
        ax.set_xlabel("Accuracy change vs. standard (percentage points)")
        ax.legend(ncol=2,fontsize=8,loc="lower center",bbox_to_anchor=(.5,1))
        finish(fig,"interventions")
    error_figure()

if __name__ == "__main__":
    plot()
