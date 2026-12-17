import json
import logging
import numpy as np
import pandas as pd
from src.config import RAW, MAPS, INTERIM, RESULTS, FIELDS


def save(name, value):
    path = RESULTS / (name + ".json")
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8")


def cell_id(lat, lon):
    # Индекс квадрата со стороной 0,25 градуса. Правая граница открыта.
    row = np.floor((lat + 90) * 4)
    col = np.floor((lon + 180) * 4)
    return row * 1440 + col


def preview(path):
    frame = pd.read_csv(path, nrows=100, encoding="utf-8", index_col=False)
    print(path.name, path.stat().st_size, "байт", frame.shape, frame.columns.tolist())
    return frame.head()


def make_grid(path, field, sample=False):
    cols = ["latitude", "longitude", field]
    if pd.read_csv(path, nrows=0).columns.tolist() != cols:
        raise ValueError(f"Неверные столбцы в {path.name}")
    size = 720 * 1440
    count = np.zeros(size, dtype="int64")
    total = np.zeros(size)
    unique = {key: set() for key in cols}
    missing = {key: 0 for key in cols}
    low, high = {}, {}
    n = 0
    for part in pd.read_csv(path, chunksize=1000000, dtype="float64",
                            nrows=200000 if sample else None, on_bad_lines="error"):
        if n == 0:
            part.head(200000).to_csv(INTERIM / f"sample_{field}.csv", index=False)
        n += len(part)
        for key in cols:
            s = part[key]
            missing[key] += int(s.isna().sum())
            unique[key].update(s.dropna().unique())
            low[key] = min(low.get(key, np.inf), s.min())
            high[key] = max(high.get(key, -np.inf), s.max())
        mask = (part.latitude.between(-90, 90, inclusive="left") &
                part.longitude.between(-180, 180, inclusive="left") &
                (part[field] >= 0) & np.isfinite(part[field]))
        good = part.loc[mask]
        ids = cell_id(good.latitude, good.longitude).to_numpy(dtype=int)
        count += np.bincount(ids, minlength=size)
        total += np.bincount(ids, weights=good[field], minlength=size)
        if n % 50000000 == 0:
            print(field, n, flush=True)
    ids = np.flatnonzero(count)
    grid = pd.DataFrame({"cell": ids, field: total[ids] / count[ids],
                         "n_" + field: count[ids]})
    profile = {"rows": n, "invalid": n - int(count.sum()), "cells": len(ids),
               "bytes": path.stat().st_size, "missing": missing, "min": low, "max": high,
               "unique": {key: len(unique[key]) for key in cols}}
    print(field, profile, flush=True)
    logging.info("%s %s", field, profile)
    return grid, profile


def build_maps(raw=RAW, sample=False):
    maps, profiles = [], {}
    for key, name in MAPS.items():
        grid, profiles[key] = make_grid(raw / name, key, sample)
        maps.append(grid)
    grid = maps[0].merge(maps[1], how="outer", on="cell", validate="1:1", indicator=True)
    profiles["join"] = grid["_merge"].value_counts().to_dict()
    grid = grid.drop(columns="_merge")
    suffix = "_sample" if sample else ""
    grid.to_parquet(INTERIM / f"grid{suffix}.parquet", index=False)
    save("maps" + suffix, profiles)
    return grid


def read_events(raw=RAW):
    parts = []
    for year in [2021, 2022, 2023]:
        path = raw / f"StormEvents_details-ftp_v1.0_d{year}_c20261119.csv.gz"
        part = pd.read_csv(path, usecols=FIELDS, encoding="cp1252",
                           encoding_errors="replace", low_memory=False)
        parts.append(part[FIELDS])
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    print(build_maps().describe())
