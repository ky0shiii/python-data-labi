import re
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from src.config import ROOT, CLEAN, RESULTS, FEATURES, SEED
from src.io_utils import save
from src.charts import plt, finish

STOP = set("the and was were with that this are for from had has have near into along also its due off but then about some out during there reported".split())
TOKEN = re.compile(r"[a-z]+")
SPEED = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mph|kt|knots)\b", re.I)
LENGTH = re.compile(r"\b\d+(?:\.\d+)?\s*(?:inches|inch|feet|ft|miles|mile)\b", re.I)
TIME = re.compile(r"\b\d{1,2}:\d{2}\b")
WORDS = ["trees", "hail", "wind", "damage", "water", "road", "down", "power", "county", "winds", "inches"]
RAW_FIELDS = ["latitude", "longitude", "wind_speed_100m", "date", "event_type", "text"]


def tokens(text):
    words = TOKEN.findall(text.lower().replace("ё", "е"))
    return [word for word in words if len(word) > 2 and word not in STOP]


def vocabulary(df):
    freq, pairs = Counter(), Counter()
    for text in df.text:
        words = tokens(text)
        freq.update(words)
        pairs.update(zip(words, words[1:]))
    top = []
    for (word, n), (pair, m) in zip(freq.most_common(30), pairs.most_common(30)):
        top.append([word, n, " ".join(pair), m])
    pd.DataFrame(top, columns=["word", "count", "pair", "frequency"]).to_csv(
        RESULTS / "vocab.csv", index=False)
    shares = pd.DataFrame(index=df.index)
    for word in WORDS[:5]:
        shares[word] = df.text.str.contains(r"\b" + word + r"\b", case=False)
    shares = shares.groupby(df.date.dt.to_period("M")).mean() * 100
    shares.to_csv(RESULTS / "words.csv")
    fig, ax = plt.subplots()
    shares.plot(ax=ax)
    ax.set(title="Лексика описаний событий", xlabel="Месяц", ylabel="Доля записей, %")
    finish(fig, "words")
    vec = TfidfVectorizer(tokenizer=tokens, token_pattern=None, min_df=20)
    x = vec.fit_transform(df.text)
    avg = np.asarray(x.mean(axis=0)).ravel()
    result = {}
    for group in ["hail", "thunderstorm wind", "flash flood"]:
        subset = x[(df.event_type == group).to_numpy()]
        diff = np.asarray(subset.mean(axis=0)).ravel() - avg
        result[group] = vec.get_feature_names_out()[diff.argsort()[-5:][::-1]].tolist()
    save("tfidf", result)


def reference(df):
    # Отдельные ячейки карты для отбора и групповых показателей.
    cells = df.cell.drop_duplicates().sample(frac=.2, random_state=SEED)
    return df.cell.isin(cells)


def aggregates(df):
    data = df.groupby("event_type", observed=True).wind_speed_100m.agg(["size", "median"])
    return data.rename(columns={"size": "group_size", "median": "wind_median"})


def make_features(df, lookup):
    x = df[["latitude", "longitude", "wind_speed_100m", "event_type"]].copy()
    date = pd.to_datetime(df.date)
    x["year"] = date.dt.year
    x["month"] = date.dt.month
    x["weekday"] = date.dt.dayofweek
    x["weekend"] = (x.weekday >= 5).astype(int)
    x["days"] = (date - pd.Timestamp("2021-01-01")).dt.days
    x["season_sin"] = np.sin(2 * np.pi * x.month / 12)
    x["season_cos"] = np.cos(2 * np.pi * x.month / 12)
    for key in ["group_size", "wind_median"]:
        values = x.event_type.astype(str).map(lookup[key])
        x[key] = values.fillna(lookup[key].median()).astype(float)
    x["wind_diff"] = x.wind_speed_100m - x.wind_median
    text = df.text.astype(str).str.lower().str.replace("ё", "е")
    x["chars"] = text.str.len()
    x["words"] = text.str.count(r"[a-z]+")
    x["entities"] = text.str.count(SPEED) + text.str.count(LENGTH) + text.str.count(TIME)
    x["numbers"] = text.str.count(r"\d+")
    x["sentences"] = text.str.count(r"[.!?]")
    for word in WORDS:
        x["has_" + word] = text.str.contains(r"\b" + word + r"\b").astype(int)
    return x


def select(x):
    drop = {}
    for col in x:
        if x[col].value_counts(normalize=True).max() > .95:
            drop[col] = "одно значение > 95%"
    corr = x.corr(numeric_only=True).abs()
    kept = []
    for col in corr:
        if col in drop:
            continue
        for other in kept:
            if corr.loc[col, other] > .9:
                drop[col] = "корреляция > 0,9 с " + other
                break
        if col not in drop:
            kept.append(col)
    return drop


def describe(x, drop):
    sources = {"Категории": ["event_type"],
               "Дата": ["year", "month", "weekday", "weekend", "days", "season_sin", "season_cos"],
               "Агрегаты": ["group_size", "wind_median", "wind_diff"],
               "Числа": ["latitude", "longitude", "wind_speed_100m"]}
    sources["Текст"] = [c for c in x if c not in sum(sources.values(), [])]
    meaning = dict(zip(x.columns, [
        "Широта точки", "Долгота точки", "Среднее карты в квадрате", "Вид события NOAA",
        "Год", "Номер месяца", "Понедельник = 0", "Суббота или воскресенье",
        "Дней от 01.01.2021", "sin(2π × месяц / 12)", "cos(2π × месяц / 12)",
        "Частота группы в опорной части", "Медиана ветра группы в опорной части",
        "Ветер минус медиана", "Длина строки", "Число слов", "Скорости, длины и время",
        "Число групп цифр", "Число знаков конца фразы"]))
    lines = ["# Витрина признаков", "",
             "Опорная часть — случайные 20% ячеек карты вне выборки моделей. "
             "По ней фиксируются статистики групп и отбор. Пропущенная группа получает "
             "медиану по справочнику. Сервис читает готовые групповые значения из витрины.", "",
             "|Колонка|Тип|Источник|Расчёт|В модели|", "|---|---|---|---|---|",
             "|event_id|int32|NOAA|Ключ события|Нет|", "|ghi|float32|Карта|Цель, среднее ячейки|Нет|"]
    summary = []
    for source, cols in sources.items():
        kept = [c for c in cols if c not in drop]
        summary.append([source, len(kept), ", ".join(kept[:2]), len(cols) - len(kept)])
        for c in cols:
            reason = "Нет, " + drop[c] if c in drop else "Да"
            label = meaning.get(c, "Есть слово " + c[4:])
            lines.append(f"|{c}|{x[c].dtype}|{source}|{label}|{reason}|")
    (ROOT / "FEATURES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save("selection", {"summary": summary, "drop": drop})


def run():
    df = pd.read_parquet(CLEAN)
    vocabulary(df)
    mask = reference(df)
    lookup = aggregates(df[mask])
    x = make_features(df, lookup)
    drop = select(x[mask])
    describe(x, drop)
    x = x.drop(columns=list(drop))
    assert x.shape[1] >= 20
    x.insert(0, "event_id", df.event_id)
    x["ghi"] = df.ghi
    x.to_parquet(FEATURES, index=False)
    print(x.shape, drop)


if __name__ == "__main__":
    run()
