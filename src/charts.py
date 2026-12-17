import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.config import PLOTS

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.18, "axes.axisbelow": True,
                     "font.size": 10, "axes.titlesize": 13, "axes.titleweight": "bold",
                     "axes.titlepad": 12, "figure.figsize": (8, 4.2)})
BLUE, ORANGE, GREEN = "#18558a", "#c44822", "#09746e"


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(PLOTS / (name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def compare(title, categories, series, name, ylabel):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for j, (label, values) in enumerate(series.items()):
        pos = [i + j * 0.36 - 0.18 for i in range(len(values))]
        ax.bar(pos, values, width=0.35, label=label, color=[BLUE, GREEN][j])
    ax.set_xticks(range(len(categories)), categories, fontsize=9)
    ax.set(title=title, ylabel=ylabel)
    ax.legend()
    finish(fig, name)

