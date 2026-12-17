import pandas as pd
import pytest
from src.io_utils import cell_id, make_grid
from src.cleaning import flags, join_maps


def test_cell_edges():
    assert cell_id(-90, -180) == 0
    assert cell_id(0, -0.01) != cell_id(0, 0)
    assert cell_id(29.4, -95.43) == 687218
    assert cell_id(29.4, -95.43) == cell_id(29.499, -95.499)


def test_no_many_to_many():
    events = pd.DataFrame({"BEGIN_LAT": [29.4], "BEGIN_LON": [-95.43]})
    with pytest.raises(pd.errors.MergeError):
        join_maps(events, pd.DataFrame({"cell": [687218, 687218]}))


def test_anomaly_flags():
    a, b = flags(pd.Series([1] * 20 + [20]))
    assert a.sum() == b.sum() == (a & b).sum() == 1


def test_bad_files(tmp_path):
    path = tmp_path / "map.csv"
    with pytest.raises(FileNotFoundError):
        make_grid(path, "ghi")
    for content in ["wrong,header", "latitude,longitude,ghi\n1,2,broken"]:
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            make_grid(path, "ghi")
