import logging
from statistics import median
from time import perf_counter
import numpy as np
import pandas as pd
from src.config import CLEAN, RESULTS, LOGS
from src.cleaning import flags
from src.io_utils import save
from src.charts import plt, finish, BLUE, GREEN, ORANGE


def distribution(df):
    s = df.ghi
    return [len(s), int(s.isna().sum()), float(s.min()), s.quantile(.25),
            float(s.median()), float(s.mean()), s.quantile(.75), float(s.max()),
            "влево" if s.skew() < 0 else "вправо"]


def monthly(df):
    return df.set_index("date").ghi.resample("MS").agg(["size", "median", "mean"])


def groups(df):
    result = df.groupby("event_type", observed=True).ghi.agg(["size", "median", "mean", "count"])
    result["missing"] = 1 - result.pop("count") / result["size"]
    return result.sort_values("size", ascending=False)


def pivot(df):
    return df.pivot_table(values="ghi", index="event_type", columns=df.date.dt.month,
                          aggfunc="median", observed=True)


def anomalies(df):
    a, b = flags(df.ghi)
    n = [int(a.sum()), int(b.sum()), int((a & b).sum())]
    logging.info("IQR, z, пересечение: %s", n)
    return a, b, n


def loop(x):
    total = 0.0
    for value in x:
        total += float(value)
    return total / len(x)


def timing(df):
    x = df.ghi.dropna().to_numpy(dtype="float64")
    assert np.isclose(loop(x), np.mean(x), atol=1e-10, rtol=0)
    times = []
    for func in [loop, np.mean]:
        func(x)
        marks = []
        for _ in range(3):
            start = perf_counter()
            func(x)
            marks.append(perf_counter() - start)
        times.append(median(marks))
    return [len(x), loop(x), float(np.mean(x)), *times, times[0] / times[1]]


def graphs(df, dates, table, heat, a, b):
    rare = table.index[table["size"] < len(df) / 100]
    labels = df.event_type.astype(str).replace(dict.fromkeys(rare, "прочие"))
    s = df.ghi
    fig, ax = plt.subplots()
    ax.hist(s, bins=40, color=BLUE, edgecolor="white")
    ax.set(title="GHI в местах регистрации событий", xlabel="GHI, ед. карты", ylabel="Событий")
    finish(fig, "01_hist")
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(table.index.difference(rare)) + ["прочие"]
    ax.boxplot([s[labels == k] for k in names], tick_labels=names,
               vert=False, showfliers=False, medianprops={"color": ORANGE})
    ax.set(title="Разброс GHI по видам событий", xlabel="GHI, ед. карты")
    finish(fig, "02_box")
    fig, ax = plt.subplots()
    ax.bar(dates.index, dates["size"], width=23, color=BLUE)
    ax.set(title="События с двумя картографическими показателями",
           xlabel="Месяц начала", ylabel="Число событий")
    fig.autofmt_xdate()
    finish(fig, "03_time")
    fig, ax = plt.subplots()
    med = s.groupby(labels).median().sort_values()
    ax.barh(med.index, med, color=GREEN)
    ax.set(title="Типичное значение GHI по видам событий", xlabel="Медиана GHI, ед. карты")
    finish(fig, "04_bar")
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.grid(False)
    pic = ax.imshow(heat, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(heat.columns)), heat.columns)
    ax.set_yticks(range(len(heat)), heat.index)
    ax.set(title="Медиана GHI по типу и месяцу события", xlabel="Номер месяца")
    fig.colorbar(pic, ax=ax, label="GHI, ед. карты")
    finish(fig, "05_heat")
    fig, ax = plt.subplots()
    ax.hist([s[~(a | b)], s[a & ~b], s[b]], bins=50, stacked=True,
            label=["Остальные", "Только IQR", "|z| > 3"], color=[BLUE, ORANGE, GREEN])
    ax.set(title="Крайние значения на распределении", xlabel="GHI, ед. карты",
           ylabel="Число событий (лог. шкала)", yscale="log")
    ax.legend()
    finish(fig, "06_flags")


def run():
    df = pd.read_parquet(CLEAN)
    dates, table, heat = monthly(df), groups(df), pivot(df)
    a, b, counts = anomalies(df)
    for name, frame in [("dates", dates), ("groups", table), ("heat", heat)]:
        frame.to_csv(RESULTS / (name + ".csv"))
    result = {"summary": distribution(df), "anomalies": counts, "time": timing(df),
              "rare": int((table["size"] < len(df) * .01).sum())}
    save("eda", result)
    graphs(df, dates, table, heat, a, b)
    print(result)
    return result


if __name__ == "__main__":
    logging.basicConfig(filename=LOGS / "eda.log", level=logging.INFO, encoding="utf-8")
    run()
