from pathlib import Path

import numpy as np
import pytest

import suitespot
from suitespot.correlation import correlation_horizontal

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "Example"


def _write_folder(tmp_path, n=6, p=4, seed=0):
    rng = np.random.default_rng(seed)
    np.savetxt(tmp_path / "Periods.txt", np.array([[0.1, 0.5, 1.0, 2.0][:p]]))
    np.savetxt(tmp_path / "RotD50.txt", rng.uniform(0.01, 1, (n, p)))
    np.savetxt(tmp_path / "PSA_V.txt", rng.uniform(0.01, 1, (n, p)))
    np.savetxt(tmp_path / "EQID.txt", np.arange(n) // 2, fmt="%d")
    (tmp_path / "RSN.txt").write_text("\n".join(str(100 + i) for i in range(n)))
    vs30 = rng.uniform(200, 800, n)
    vs30[1] = -1
    np.savetxt(tmp_path / "soil-Vs30.txt", vs30)
    np.savetxt(tmp_path / "Magnitude.txt", rng.uniform(5, 8, n))
    return tmp_path


def test_database_from_folder_reads_and_caches(tmp_path):
    folder = _write_folder(tmp_path)
    db = suitespot.GroundMotionDatabase.from_folder(folder)
    assert db.n_records == 6
    assert set(db.spectra) == {"H", "V"}
    assert np.isnan(db.vs30[1])
    assert db.record_ids[0] == "100"
    assert "magnitude" in db.metadata
    assert (folder / ".suitespot_cache.npz").exists()
    again = suitespot.GroundMotionDatabase.from_folder(folder)
    assert np.array_equal(again.spectra["H"], db.spectra["H"])


def test_problem_excludes_unknown_vs30_and_matches_periods(tmp_path):
    db = suitespot.GroundMotionDatabase.from_folder(_write_folder(tmp_path), cache=False)
    comp = suitespot.Component.from_median("H", [0.11, 0.9], [0.3, 0.1], [0.5, 0.6])
    ts = suitespot.TargetSet((comp,), np.eye(2))
    with pytest.warns(UserWarning, match="not on the database grid"):   # 0.11 and 0.9 s go to the nearest periods
        p = suitespot.problem_from_database(db, ts, n_select=2, band_sigma=None)
    assert not p.valid[1]
    assert np.allclose(p.x[:, 0], np.log(db.spectra["H"][:, 0]))
    assert np.allclose(p.x[:, 1], np.log(db.spectra["H"][:, 2]))


def test_target_files_build_horizontal_vertical_set():
    ts = suitespot.TargetSet.from_files(
        EXAMPLE / "Inputs" / "InputSpectra_Horizontal.txt",
        EXAMPLE / "Inputs" / "InputSpectra_Vertical.txt",
    )
    assert [c.name for c in ts.components] == ["H", "V"]
    assert ts.correlation.shape == (42, 42)
    assert np.allclose(np.diag(ts.correlation), 1.0)
    assert ts.coordinate_weights[0] == 1.0 and ts.coordinate_weights[-1] == 10.0
    h_only = suitespot.TargetSet.from_files(EXAMPLE / "Inputs" / "InputSpectra_Horizontal.txt")
    assert np.allclose(h_only.correlation, correlation_horizontal(h_only.components[0].periods))


def test_device_selection():
    assert suitespot.select_device("cpu").platform == "cpu"
    assert suitespot.select_device("auto").platform in {"cpu", "gpu"}
    with pytest.raises(ValueError):
        suitespot.select_device("tpu-please")


def test_selection_table_rows(tmp_path):
    db = suitespot.GroundMotionDatabase.from_folder(_write_folder(tmp_path), cache=False)
    res = suitespot.OptimizeResult(records=np.array([0, 2]), log_scales=np.log([1.5, 0.5]), method="x",
                              seconds=0.0, iterations=0, pool_size=2, max_feasible_suite=2)
    rows = suitespot.selection_table(db, res)
    assert rows[0]["record_id"] == "100" and rows[1]["scale_factor"] == pytest.approx(0.5)
    path = suitespot.write_selection_csv(tmp_path / "out" / "suite.csv", db, res)
    assert path.read_text().splitlines()[0].startswith("slot,record_id")
