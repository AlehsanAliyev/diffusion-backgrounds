import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np
from PIL import Image


def load_example():
    folder = Path("results/public")/"imagenet9-base-42"
    cfg = json.loads((folder/"settings.json").read_text())
    key = cfg["ids"][0]
    row = json.loads((folder/(key + ".json")).read_text())
    labels = [p.removeprefix("a photo of a ") for p in cfg["prompts"]]
    pixels = np.array(Image.open("data/demo/mask.png"))/255

    windows = [slice(i*224//64,((i + 1)*224 + 63)//64) for i in range(64)]
    mask = np.empty((64,64))
    for i,y in enumerate(windows):
        for j,x in enumerate(windows):
            mask[i,j] = pixels[y,x].mean()
    with np.load(folder/(key + ".npz")) as raw:
        maps = {}
        for name in raw.files:
            maps[name] = raw[name].mean(0)
    scores = {}
    for item in row["records"]:
        c = item["condition"]
        a = maps[c]
        fg = (a*mask).sum((1,2))/mask.sum()
        bg = (a*(1 - mask)).sum((1,2))/(1 - mask).sum()
        np.testing.assert_allclose(fg,np.mean(item["scores"]["fg"],0),atol=2e-7)
        scores[c] = fg,bg
    return labels, row, mask, maps, scores


def main():
    labels,_,_,_,scores = load_example()
    fig,ax = plt.subplots(figsize=(9,4.5))
    fig.subplots_adjust(bottom=.33)
    slider = Slider(fig.add_axes([.20,.09,.62,.045]), "FG weight",0,1,valinit=.75)
    def update(value):
        ax.clear()
        for i, (c, (fg, bg)) in enumerate(scores.items()):
            s = value*fg + (1-value)*bg
            ax.bar(np.arange(len(s)) + .25*(i - 1), 1000*(s - s.min()), .25, label=c + " -> " + labels[s.argmin()])
        ax.set_xticks(np.arange(len(labels)),labels,rotation=22,ha="right")
        ax.set_ylabel("Excess error × 1,000 (lower wins)")
        ax.legend(fontsize=8)
        fig.canvas.draw_idle()
    slider.on_changed(update)
    update(.75)
    plt.show()

if __name__ == "__main__":
    main()
