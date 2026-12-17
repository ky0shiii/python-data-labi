import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf
from src.config import CLEAN, RESULTS
from src.eda import monthly
from src.io_utils import save
from src.charts import plt, finish, BLUE, GREEN, ORANGE


def forecast(s, h=4, k=4):
    train, test = s.iloc[:-h], s.iloc[-h:]
    pred = pd.DataFrame(index=test.index)
    pred["Последнее"] = train.iloc[-1]
    pred["Сезон"] = train.iloc[-12:-12 + h].to_numpy()
    pred["Среднее"] = train.iloc[-k:].mean()
    errors = []
    for col in pred:
        diff = abs(test - pred[col])
        mape = None if (test == 0).any() else 100 * (diff / test).mean()
        errors.append([col, diff.mean(), mape])
    fig, ax = plt.subplots()
    ax.plot(train.iloc[-14:], color=BLUE, label="Обучение")
    ax.plot(test, "ko-", label="Факт")
    for col in pred:
        ax.plot(pred[col], "o--", label=col)
    ax.legend(fontsize=8, ncol=2)
    ax.set(title="Прогноз на четыре отложенных месяца", xlabel="Месяц", ylabel="Событий")
    fig.autofmt_xdate()
    finish(fig, "forecast")
    pred["Факт"] = test
    pred.to_csv(RESULTS / "tail.csv")
    return errors


def trends(s):
    fig, ax = plt.subplots()
    ax.plot(s, label="Факт", color=BLUE)
    ax.plot(s.rolling(4).mean(), label="Среднее за 4 месяца", color=GREEN)
    ax.plot(s.ewm(span=4, adjust=False).mean(), label="Экспоненциальное", color=ORANGE)
    ax.set(title="Изменение числа событий", xlabel="Месяц", ylabel="Событий")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    finish(fig, "smooth")
    parts = seasonal_decompose(s, model="additive", period=12)
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(8, 5.2))
    for ax, x, name in zip(axes, [s, parts.trend, parts.seasonal, parts.resid],
                           ["Факт", "Тренд", "Сезон", "Остаток"]):
        ax.plot(x, color=BLUE)
        ax.set_ylabel(name)
    axes[0].set_title("Годовой цикл, число событий")
    fig.autofmt_xdate()
    finish(fig, "decomp")
    r = parts.resid.dropna()
    dev = (r - r.median()).abs()
    flags = r[dev > 3 * 1.4826 * dev.median()]
    shifts = s.rolling(4).mean().shift(-3) - s.rolling(4).mean().shift(1)
    point = shifts.abs().idxmax()
    diff = s.diff().dropna()
    ac = pd.Series({lag: diff.autocorr(lag) for lag in range(1, 25)})
    lag = int(ac.abs().idxmax())
    fig, ax = plt.subplots()
    plot_acf(diff, lags=24, zero=False, ax=ax, title="Автокорреляция первых разностей")
    ax.set(xlabel="Лаг, месяцев", ylabel="ACF")
    finish(fig, "acf")
    ac.to_csv(RESULTS / "acf.csv")
    return [lag, ac[lag], flags.index.strftime("%Y-%m").tolist(),
            point.strftime("%Y-%m"), shifts[point]]


def indices(df):
    fig, ax = plt.subplots()
    rows = {}
    for name in ["hail", "thunderstorm wind", "flash flood"]:
        counts = monthly(df[df.event_type == name])["size"].reindex(monthly(df).index, fill_value=0)
        rows[name] = counts / counts.iloc[:4].mean() * 100
        ax.plot(rows[name], label=name)
    ax.legend()
    ax.set(title="События относительно начала 2021 года", xlabel="Месяц",
           ylabel="Индекс, январь–апрель = 100")
    fig.autofmt_xdate()
    finish(fig, "indices")
    pd.DataFrame(rows).to_csv(RESULTS / "indices.csv")


def run():
    df = pd.read_parquet(CLEAN)
    s = monthly(df)["size"]
    result = {"errors": forecast(s), "trends": trends(s)}
    indices(df)
    save("series", result)
    return result


if __name__ == "__main__":
    print(run())
