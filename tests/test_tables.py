"""Databases from tables, and target sets to and from files."""
import numpy as np
import pytest

import suitespot

from test_optimizers import synthetic_problem


def flat_table(n=6, seed=0):
    rng = np.random.default_rng(seed)
    table = {"RSN": np.arange(1, n + 1), "EQID": np.arange(n) // 2, "Vs30": rng.uniform(200, 800, n)}
    for t in (1.0, 0.1, 0.5):   # columns deliberately out of period order
        table[f"T{t:.3f}S"] = rng.uniform(0.01, 1.0, n)
        table[f"V{t:.3f}S"] = rng.uniform(0.01, 1.0, n)
    table["D5-95"] = rng.uniform(5, 40, n)
    table["Station"] = np.asarray([f"st{i}" for i in range(n)])
    table["T0.500S"][2] = -999.0
    table["D5-95"][3] = -999.0
    table["Vs30"][4] = -999.0
    return table


def check(db, table):
    assert db.n_records == 6
    assert np.allclose(db.periods, [0.1, 0.5, 1.0])
    assert np.allclose(db.spectra["H"][:, 0], table["T0.100S"])
    assert np.allclose(db.spectra["V"][:, 2], table["V1.000S"])
    assert np.isnan(db.spectra["H"][2, 1]) and np.isnan(db.scalars["Ds"][3]) and np.isnan(db.vs30[4])
    assert db.record_ids.tolist() == ["1", "2", "3", "4", "5", "6"]
    assert db.metadata["station"][5] == "st5"


def test_database_from_a_mapping_of_columns():
    table = flat_table()
    db = suitespot.GroundMotionDatabase.from_dataframe(
        table, {"H": r"T([0-9.]+)S", "V": {0.1: "V0.100S", 0.5: "V0.500S", 1.0: "V1.000S"}},
        event="EQID", record_id="RSN", vs30="Vs30", scalars={"Ds": "D5-95"}, metadata={"station": "Station"},
    )
    check(db, table)


def test_database_from_a_pandas_table():
    pd = pytest.importorskip("pandas")
    table = flat_table()
    db = suitespot.GroundMotionDatabase.from_dataframe(
        pd.DataFrame(table), {"H": r"T([0-9.]+)S", "V": r"V([0-9.]+)S"},
        event="EQID", record_id="RSN", vs30="Vs30", scalars={"Ds": "D5-95"}, metadata={"station": "Station"},
    )
    check(db, table)


def test_table_problem_drops_records_with_missing_values():
    db = suitespot.GroundMotionDatabase.from_dataframe(
        flat_table(), {"H": r"T([0-9.]+)S"}, event="EQID", vs30="Vs30", scalars={"Ds": "D5-95"},
    )
    ts = suitespot.TargetSet.independent([
        suitespot.Component("H", db.periods, np.log([0.3, 0.2, 0.1]), np.full(3, 0.5)),
        suitespot.Component("Ds", np.array([0.0]), np.log([15.0]), np.array([0.5]), 1.0, alpha=0.0),
    ])
    p = suitespot.problem_from_database(db, ts, n_select=2, band_sigma=None)
    assert p.valid.tolist() == [True, True, False, False, False, True]


def test_table_components_must_share_periods():
    table = flat_table()
    with pytest.raises(ValueError, match="periods"):
        suitespot.GroundMotionDatabase.from_dataframe(
            table, {"H": r"T([0-9.]+)S", "V": {0.1: "V0.100S", 0.5: "V0.500S"}}, event="EQID"
        )
    with pytest.raises(KeyError):
        suitespot.GroundMotionDatabase.from_dataframe(table, {"H": r"Sa([0-9.]+)"}, event="EQID")


def test_target_set_file_round_trip(tmp_path):
    ts = synthetic_problem().targets
    path = ts.to_json(tmp_path / "targets" / "hv.json")
    back = suitespot.TargetSet.from_json(path)
    assert [c.name for c in back.components] == ["H", "V"]
    for a, b in zip(ts.components, back.components):
        assert np.array_equal(a.periods, b.periods) and np.array_equal(a.mean_log, b.mean_log)
        assert np.array_equal(a.std_log, b.std_log) and a.weight == b.weight and a.alpha == b.alpha
    assert np.array_equal(ts.correlation, back.correlation)


def test_target_set_rejects_other_files():
    with pytest.raises(ValueError, match="target set"):
        suitespot.TargetSet.from_dict({"components": []})
