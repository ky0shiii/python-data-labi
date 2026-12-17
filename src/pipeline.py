import argparse
import logging
from pathlib import Path
import pandas as pd
from src import cleaning as cl
from src.config import RAW, INTERIM, CLEAN, RESULTS, LOGS
from src.io_utils import build_maps, read_events, save


def prepare(raw=RAW, rebuild=False, sample=False):
    if not raw.is_dir():
        raise FileNotFoundError(f"Укажите папку с исходными CSV: {raw}")
    path = INTERIM / "grid.parquet"
    if rebuild or not path.exists():
        build_maps(raw)
    grid = pd.read_parquet(path)
    events = read_events(raw)
    if sample:
        events = events.head(200000)
    df = cl.join_maps(events, grid)
    nulls = df[["ghi", "wind_speed_100m"]].isna().any(axis=1)
    report = {"rows": len(events), "after": len(df), "no_coordinates": int(df.cell.isna().sum()),
              "unmatched": int(nulls.sum()), "ghi_missing": int(df.ghi.isna().sum()),
              "wind_missing": int(df.wind_speed_100m.isna().sum())}
    logging.info("Соединение: %s", report)
    if not sample:
        save("join", report)
        df.isna().mean().to_csv(RESULTS / "nulls.csv")
        nulls.groupby(df.EVENT_TYPE).mean().to_csv(RESULTS / "null_groups.csv")
        df.to_parquet(INTERIM / "joined.parquet", index=False)
    return df


def run(raw=RAW, output=CLEAN, rebuild=False, sample=False):
    df = prepare(raw, rebuild, sample)
    journal = [["join", len(df), int(df.ghi.notna().sum()), 0, len(df), len(df.columns)]]
    for func in cl.STEPS:
        df = cl.step(df, func, journal)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output, index=False)
    loaded = pd.read_parquet(output)
    loaded["text"] = loaded.text.astype(df.text.dtype)
    pd.testing.assert_frame_equal(df, loaded, check_exact=True)
    save("steps_sample" if sample else "steps", journal)
    print("Сохранено", output.name, df.shape)
    return df


if __name__ == "__main__":
    logging.basicConfig(filename=LOGS / "pipeline.log", level=logging.INFO,
                        format="%(asctime)s %(message)s", encoding="utf-8")
    parser = argparse.ArgumentParser(description="Сопоставление карт и событий")
    parser.add_argument("--input", type=Path, default=RAW, help="Каталог с исходными файлами")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sample", action="store_true", help="Первые 200 тысяч событий")
    parser.add_argument("--stage", choices=["all", "grid", "clean"], default="all")
    args = parser.parse_args()
    target = args.output or (INTERIM / "sample_clean.parquet" if args.sample else CLEAN)
    if target.resolve().is_relative_to(args.input.resolve()) or target.suffix != ".parquet":
        parser.error("Укажите .parquet вне исходного каталога")
    try:
        if args.stage == "grid":
            build_maps(args.input, args.sample)
        else:
            run(args.input, target, args.stage == "all" and not args.sample, args.sample)
    except (OSError, ValueError, KeyError) as error:
        logging.exception("Ошибка входных данных")
        parser.error(str(error))

