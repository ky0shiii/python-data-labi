import argparse
import io
import os
import sqlite3
from time import perf_counter
from statistics import median
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv
from src.config import ROOT, CLEAN, PROCESSED, RESULTS
from src.io_utils import save

QUERIES = [
    "SELECT COUNT(*) FROM events",
    """SELECT t.name, COUNT(*), AVG(c.ghi) FROM events e
       JOIN event_types t USING(type_id) JOIN locations l USING(location_id)
       JOIN cells c USING(cell) GROUP BY t.name ORDER BY t.name""",
    """SELECT event_id FROM events WHERE event_date >= '2023-06-01'
       AND event_date < '2023-06-08' ORDER BY event_id"""
]


def tables(df):
    types = df[["event_type"]].drop_duplicates().sort_values("event_type").reset_index(drop=True)
    types.insert(0, "type_id", types.index + 1)
    cells = df[["cell", "ghi", "wind_speed_100m", "n_ghi", "n_wind_speed_100m",
                "outlier"]].drop_duplicates().copy()
    cells["outlier"] = cells.outlier.astype(int)
    loc = df[["latitude", "longitude", "cell"]].drop_duplicates().reset_index(drop=True)
    loc.insert(0, "location_id", loc.index + 1)
    main = df.merge(types, validate="m:1").merge(loc, validate="m:1")
    main["date"] = main.date.dt.strftime("%Y-%m-%d")
    main = main[["event_id", "date", "type_id", "location_id", "text"]]
    assert len(main) == len(df) and cells.cell.is_unique
    return {"event_types": types, "cells": cells, "locations": loc, "events": main}


def timed(cursor, sql):
    times = []
    for i in range(4):
        t = perf_counter()
        cursor.execute(sql)
        rows = cursor.fetchall()
        if i:
            times.append(perf_counter() - t)
    return rows, median(times)


def load(conn, name, frames, copy=False):
    cur = conn.cursor()
    ddl = (ROOT / "sql" / f"schema_{name}.sql").read_text(encoding="utf-8")
    if name == "sqlite":
        cur.execute("PRAGMA foreign_keys = ON")
    else:
        cur.execute("CREATE SCHEMA IF NOT EXISTS weather_labs")
        cur.execute("SET search_path TO weather_labs")
    for table in reversed(frames):
        cur.execute("DROP TABLE IF EXISTS " + table)
    for statement in ddl.split(";"):
        if statement.strip():
            cur.execute(statement)
    conn.commit()
    start = perf_counter()
    for table, frame in frames.items():
        sql = "INSERT INTO " + table + " VALUES "
        if copy:
            stream = io.StringIO()
            frame.to_csv(stream, index=False, header=False, lineterminator="\n")
            stream.seek(0)
            cur.copy_expert(f"COPY {table} FROM STDIN WITH (FORMAT CSV)", stream)
        elif name == "sqlite":
            params = ",".join(["?"] * len(frame.columns))
            cur.executemany(sql + "(" + params + ")", frame.itertuples(index=False, name=None))
        else:
            execute_values(cur, sql + "%s", frame.itertuples(index=False, name=None), page_size=3000)
    conn.commit()
    elapsed = perf_counter() - start
    count, t0 = timed(cur, QUERIES[0])
    groups, t1 = timed(cur, QUERIES[1])
    dates, t2 = timed(cur, QUERIES[2])
    cur.execute("CREATE INDEX idx_date ON events(event_date)")
    conn.commit()
    indexed, t3 = timed(cur, QUERIES[2])
    assert dates == indexed and count[0][0] == len(frames["events"])
    if name == "sqlite":
        assert cur.execute("PRAGMA foreign_key_check").fetchall() == []
        size = (PROCESSED / "weather.sqlite").stat().st_size
        version = sqlite3.sqlite_version
    else:
        cur.execute("SELECT SUM(pg_total_relation_size(oid)) FROM pg_class WHERE relnamespace = 'weather_labs'::regnamespace AND relkind='r'")
        size = int(cur.fetchone()[0])
        cur.execute("SHOW server_version")
        version = cur.fetchone()[0]
    info = {"batch_s": elapsed, "mb": size / 1e6, "count": count[0][0], "groups": groups,
            "week": len(dates), "times": [t0, t1, t2, t3], "version": version}
    print(name, "COPY" if copy else "INSERT", elapsed, len(dates), count)
    return info


def run(postgres=False):
    frames = tables(pd.read_parquet(CLEAN))
    if postgres:
        load_dotenv(ROOT / ".env")
        conn = psycopg2.connect(dbname=os.environ["PGDATABASE"], connect_timeout=6)
        try:
            batch = load(conn, "postgres", frames)
            results = load(conn, "postgres", frames, True)
            assert batch["groups"] == results["groups"]
            results["copy_s"] = results["batch_s"]
            results["batch_s"] = batch["batch_s"]
            save("postgres", results)
        finally:
            conn.close()
    else:
        conn = sqlite3.connect(PROCESSED / "weather.sqlite")
        try:
            save("sqlite", load(conn, "sqlite", frames))
        finally:
            conn.close()
    pd.Series({k: len(v) for k, v in frames.items()}).to_csv(RESULTS / "db_counts.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--postgres", action="store_true", help="Пересоздать таблицы схемы weather_labs")
    run(parser.parse_args().postgres)
