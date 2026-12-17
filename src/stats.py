from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest
from src.config import CLEAN, RESULTS, SEED
from src.charts import plt, finish, BLUE, ORANGE, GREEN
from src.io_utils import save


def bootstrap(x, y=None):
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(2000):
        m = np.median(rng.choice(x, len(x)))
        if y is not None:
            m -= np.median(rng.choice(y, len(y)))
        values.append(m)
    return np.percentile(values, [2.5, 97.5]).tolist()


def scales(s):
    log = np.log1p(s)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, values, label in zip(axes, [s, log], ["GHI, ед. карты", "ln(1 + GHI)"]):
        ax.hist(values, bins=40, color=BLUE, edgecolor="white")
        ax.set(title=label, xlabel=label, ylabel="Число событий")
    finish(fig, "scales")
    return [s.mean(), s.median(), s.skew(), log.skew(), bootstrap(s.to_numpy()), 2000]


def hypotheses(df):
    names = ["hail", "thunderstorm wind", "flash flood", "tornado"]
    groups = {}
    for name in names:
        groups[name] = df.loc[df.event_type == name, "ghi"].to_numpy(dtype=float)
    a, b = groups["hail"], groups["thunderstorm wind"]
    first = [mannwhitneyu(a, b).pvalue, np.median(a) - np.median(b), bootstrap(a, b)]
    overall = kruskal(*groups.values()).pvalue
    pairs = list(combinations(names, 2))
    raw = [mannwhitneyu(groups[x], groups[y]).pvalue for x, y in pairs]
    reject, adj, _, _ = multipletests(raw, alpha=.05, method="holm")
    pair_table = pd.DataFrame(pairs, columns=["A", "B"])
    pair_table["p"], pair_table["holm"], pair_table["reject"] = raw, adj, reject
    pair_table.to_csv(RESULTS / "holm.csv", index=False)
    medians = [np.median(x) for x in groups.values()]
    second = [overall, max(medians) - min(medians), int(reject.sum())]
    north = df[df.latitude > 0]
    before = north[north.date.between("2023-03-01", "2023-05-31")]
    after = north[north.date.between("2023-06-01", "2023-08-31")]
    n = [len(before), len(after)]
    counts = [int((part.ghi >= 4.5).sum()) for part in [before, after]]
    p = proportions_ztest(counts, n)[1]
    third = [p, 100 * (counts[1] / n[1] - counts[0] / n[0]), counts, n]
    return [first, second, third]


def correlations(df):
    # Идентификаторы и булеву метку выброса не интерпретируем как величины.
    data = df[["latitude", "longitude", "wind_speed_100m", "ghi", "n_ghi", "n_wind_speed_100m"]]
    data.columns = ["Широта", "Долгота", "Ветер", "GHI", "N солнце", "N ветер"]
    p, s = data.corr(), data.corr("spearman")
    p.to_csv(RESULTS / "pearson.csv")
    s.to_csv(RESULTS / "spearman.csv")
    delta = p - s
    x, y = delta.abs().stack().idxmax()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.grid(False)
    lim = delta.abs().max().max()
    im = ax.imshow(delta, cmap="RdBu", vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(p)), p.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(p)), p.columns)
    ax.set_title("Корреляции Пирсона минус Спирмена")
    for i in range(len(p)):
        for j in range(len(p)):
            v = delta.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if abs(v) > lim * .6 else "black")
    fig.colorbar(im, ax=ax)
    finish(fig, "corr")
    return [x, y, p.loc[x, y], s.loc[x, y]]


def simpson(df):
    west = df.longitude < -90
    inside = df.groupby(["event_type", west], observed=True).ghi.median().unstack()
    overall = df.groupby(west).ghi.median()
    diffs = (inside[True] - inside[False]).dropna().sort_values().astype(float)
    diffs.index = diffs.index.astype(str)
    diffs.loc["Все события"] = overall[True] - overall[False]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(diffs.index, diffs, color=[BLUE] * (len(diffs) - 1) + [ORANGE])
    ax.axvline(0, color="black", linewidth=.7)
    ax.set(title="Разность медиан GHI по сторонам меридиана",
           xlabel="Западнее 90° з. д. минус остальные, ед. карты")
    finish(fig, "simpson")
    return diffs.to_dict()


def run():
    df = pd.read_parquet(CLEAN)
    result = {"scales": scales(df.ghi.astype(float)), "tests": hypotheses(df),
              "correlations": correlations(df), "simpson": simpson(df)}
    save("stats", result)
    return result


if __name__ == "__main__":
    print(run())
