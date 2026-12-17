import logging
import pandas as pd
from src.config import TYPES
from src.io_utils import cell_id


def join_maps(events, grid):
    df = events.copy()
    lat, lon = df.BEGIN_LAT, df.BEGIN_LON
    valid = lat.between(-90, 90, inclusive="left") & lon.between(-180, 180, inclusive="left")
    df["cell"] = cell_id(lat, lon).where(valid).astype("Int32")
    joined = df.merge(grid, how="left", on="cell", validate="m:1")
    assert len(joined) == len(df)
    return joined


def names(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(r"\W+", "_", regex=True)
    df = df.rename(columns={"begin_lat": "latitude", "begin_lon": "longitude"})
    return df, len(df)


def types(df):
    date = df.pop("begin_yearmonth") * 100 + df.pop("begin_day")
    df["date"] = pd.to_datetime(date, format="%Y%m%d", errors="coerce")
    for key in ["latitude", "longitude", "wind_speed_100m", "ghi"]:
        df[key] = pd.to_numeric(df[key], errors="coerce").astype(TYPES[key])
    df["event_id"] = df.event_id.astype(TYPES["event_id"])
    return df, len(df)


def missing(df):
    n = 0
    for col in ["event_type", "event_narrative", "episode_narrative"]:
        mask = df[col].str.strip().str.lower().isin(["", "нет данных", "unknown", "-", "—", "n/a"])
        df.loc[mask, col] = pd.NA
        n += int(mask.sum())
    return df, n


def duplicates(df):
    df = df.drop_duplicates().sort_values("date", kind="stable", na_position="first")
    return df.drop_duplicates("event_id", keep="last").copy(), 0


def categories(df):
    df["event_type"] = df.event_type.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    df["event_type"] = df.event_type.replace({"tstm wind": "thunderstorm wind"})
    df["event_type"] = df.event_type.astype("category")
    return df, len(df)


def texts(df):
    event = df.pop("event_narrative")
    episode = df.pop("episode_narrative")
    txt = event.fillna(episode).fillna("")
    txt = txt.str.replace(r"<[^>]*>", " ", regex=True)
    df["text"] = txt.str.replace(r"\s+", " ", regex=True).str.strip().astype(TYPES["text"])
    return df, len(df)


def units(df):
    # У каждого показателя один источник. Шкалы GHI и скорости не складываем.
    return df, 0


def limits(df):
    required = ["date", "event_type", "latitude", "longitude", "ghi", "wind_speed_100m"]
    df = df.dropna(subset=required)
    good = (df.date <= pd.Timestamp.today()) & (df.ghi >= 0) & (df.wind_speed_100m >= 0)
    df = df.loc[good].copy()
    df["event_type"] = df.event_type.cat.remove_unused_categories()
    df["cell"] = df.cell.astype("int32")
    for col in ["n_ghi", "n_wind_speed_100m"]:
        df[col] = df[col].astype("int32")
    return df, len(df)


def flags(s):
    q1, q3 = s.quantile([0.25, 0.75])
    gap = 1.5 * (q3 - q1)
    iqr = (s < q1 - gap) | (s > q3 + gap)
    z = (s - s.mean()).abs() > 3 * s.std()
    return iqr, z


def outliers(df):
    a, b = flags(df.ghi)
    df["outlier"] = a | b
    logging.info("IQR %s, z %s, оба %s", a.sum(), b.sum(), (a & b).sum())
    return df, int(df.outlier.sum())


def finish(df):
    df = df.sort_values(["date", "event_id"]).reset_index(drop=True)
    assert df.event_id.is_unique
    return df, 0


STEPS = [names, types, missing, duplicates, categories, texts, units, limits, outliers, finish]


def step(df, func, journal):
    n = len(df)
    result, changed = func(df)
    record = [func.__name__, n, changed, n - len(result), len(result), len(result.columns)]
    journal.append(record)
    logging.info("%s", record)
    return result
