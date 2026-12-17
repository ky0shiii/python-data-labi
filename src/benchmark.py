import platform
import threading
import time
from statistics import median
import numpy as np
import pandas as pd
import polars as pl
import psutil
from src.config import INTERIM, TYPES, RESULTS
from src.io_utils import save
from src.charts import compare


def measure(func):
    # Замеряем RSS всего процесса, включая память библиотек на C и Rust.
    process = psutil.Process()
    peak = []
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            peak.append(process.memory_info().rss)
            stop.wait(0.002)

    func()
    thread = threading.Thread(target=monitor)
    thread.start()
    times = []
    try:
        for _ in range(3):
            start = time.perf_counter()
            result = func()
            times.append(time.perf_counter() - start)
            peak.append(process.memory_info().rss)
            del result
    finally:
        stop.set()
        thread.join()
    return [median(times), max(peak) / 1e6]


def formats(df):
    files = []
    for fmt in ["csv", "pickle", "feather", "parquet"]:
        path = INTERIM / ("source." + fmt)
        if fmt == "csv":
            write = lambda: df.to_csv(path, index=False)
        elif fmt == "parquet":
            write = lambda: df.to_parquet(path, compression="snappy", index=False)
        else:
            write = lambda: getattr(df, "to_" + fmt)(path)
        read = lambda: getattr(pd, "read_" + fmt)(path)
        wt = measure(write)[0]
        rt = measure(read)[0]
        assert read().shape == df.shape
        files.append([fmt, path.stat().st_size / 1e6, wt, rt])
    cols = ["event_id", "ghi", "event_type"]
    rt = measure(lambda: pd.read_parquet(path, columns=cols))[0]
    files.append(["Parquet 3", files[-1][1], None, rt])
    for row in files:
        row.append(row[3] / files[0][3])
    compare("Запись и чтение одной таблицы", [x[0] for x in files],
            {"Запись": [x[2] or 0 for x in files], "Чтение": [x[3] for x in files]},
            "formats", "Время, с")
    save("formats", files)


def optimize(df):
    before = df.copy()
    after = df.astype(TYPES)
    after.to_parquet(INTERIM / "typed.parquet", index=False)
    rows = []
    with (RESULTS / "memory.txt").open("w", encoding="utf-8") as file:
        for frame, name in [(before, "source"), (after, "typed")]:
            path = INTERIM / (name + ".parquet")
            frame.info(buf=file, memory_usage="deep")
            print(frame.memory_usage(deep=True), file=file)
            for col in frame.select_dtypes(include=["object", "string"]):
                print(col, frame[col].nunique() / len(frame), file=file)
            read = measure(lambda: pd.read_parquet(path))[0]
            group = measure(lambda: frame.groupby("event_type", observed=True).ghi.median())[0]
            rows.append([path.stat().st_size / 1e6, frame.memory_usage(deep=True).sum() / 1e6,
                         read, group, len(frame.select_dtypes("category").columns)])
    save("optimize", rows)
    compare("Размер таблицы до и после назначения типов", ["На диске", "В памяти"],
            {"До": rows[0][:2], "После": rows[1][:2]}, "memory", "МБ")


def libraries():
    path = INTERIM / "typed.parquet"
    a, b = pd.read_parquet(path), pl.read_parquet(path)
    key = "event_type"
    groups = sorted(a[key].dropna().unique())
    ref = pd.DataFrame({key: groups, "code": range(len(groups))})
    small = pl.from_pandas(ref)
    ref[key] = ref[key].astype(a[key].dtype)
    small = small.with_columns(pl.col(key).cast(b.schema[key]))

    def pandas_group(x):
        return x.groupby(key, observed=True, as_index=False).ghi.median()

    def polars_group(x):
        return x.group_by(key).agg(pl.col("ghi").median())

    def chain_pd():
        x = pd.read_parquet(path)
        return pandas_group(x[x.ghi > 0]).sort_values("ghi").merge(ref, on=key)

    def chain_pl():
        x = pl.scan_parquet(path).filter(pl.col("ghi") > 0)
        return polars_group(x).sort("ghi").join(small.lazy(), on=key).collect()

    p, q = pandas_group(a), polars_group(b)
    assert np.allclose(chain_pd().sort_values("code").ghi,
                       chain_pl().sort("code")["ghi"].to_numpy())
    pairs = [(lambda: pd.read_parquet(path), lambda: pl.read_parquet(path)),
             (lambda: a[a.ghi > 4], lambda: b.filter(pl.col("ghi") > 4)),
             (lambda: pandas_group(a), lambda: polars_group(b)),
             (lambda: p.sort_values("ghi"), lambda: q.sort("ghi")),
             (lambda: p.merge(ref, on=key), lambda: q.join(small, on=key)),
             (chain_pd, chain_pl),
             (lambda: pandas_group(a), lambda: polars_group(pl.scan_parquet(path)).collect())]
    rows = []
    for left, right in pairs:
        t1, mem1 = measure(left)
        t2, mem2 = measure(right)
        rows.append([t1, t2, t1 / t2, mem1, mem2])
    save("libraries", rows)
    compare("Операции с одной и той же таблицей",
            ["Чтение", "Фильтр", "Группы", "Порядок", "Связь", "Цепочка", "Lazy*"],
            {"pandas": [r[0] for r in rows], "polars": [r[1] for r in rows]},
            "libraries", "Время, с")


if __name__ == "__main__":
    df = pd.read_parquet(INTERIM / "joined.parquet")
    df = df.rename(columns={"EVENT_ID": "event_id", "EVENT_TYPE": "event_type",
                            "BEGIN_LAT": "latitude", "BEGIN_LON": "longitude",
                            "EVENT_NARRATIVE": "text"})
    df["date"] = pd.to_datetime(df.pop("BEGIN_YEARMONTH") * 100 + df.pop("BEGIN_DAY"),
                                format="%Y%m%d")
    df = df.drop(columns="EPISODE_NARRATIVE")
    df["cell"] = df.cell.astype("float64")
    save("machine", [platform.platform(), platform.processor(), psutil.cpu_count(),
                     psutil.virtual_memory().total, pd.__version__, pl.__version__, len(df)])
    formats(df)
    optimize(df)
    libraries()
