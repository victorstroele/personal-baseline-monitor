"""Tests of the pbdata loaders and of the experiment runners on SYNTHETIC fixtures.

Every fixture is generated here, inside pytest temporary folders, with file and folder names that contain
"synthetic". The fixtures mimic the formats ASSUMED by the loaders (see the ASSUMPTION lines in
src/pbdata); they say nothing about the real files. Nothing is written to results/.
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pbdata
from pbdata import baigutanova, common, generic_hr_csv, lifesnaps, lifesnaps_bson, runner, samsung_health

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
RESULTS = REPO / "results"
MOODS = ["ALERT", "HAPPY", "NEUTRAL", "RESTED/RELAXED", "SAD", "TENSE/ANXIOUS", "TIRED"]


# --------------------------------------------------------------------------------------------------
# synthetic fixtures (formats as assumed by the loaders)
# --------------------------------------------------------------------------------------------------

def write_synthetic_lifesnaps(root: Path, n_people=4, n_days=75, seed=1) -> Path:
    rng = np.random.default_rng(seed)
    d = root / "lifesnaps"
    (d / "csv_rais_anonymized").mkdir(parents=True)
    (d / "scored_surveys").mkdir()
    start = dt.date(2021, 5, 24)
    daily, hrv, stai = [], [], []
    for i in range(n_people):
        pid = f"{0x621e2e8e67b776a24055b500 + i:024x}"
        rhr0, rm0 = rng.normal(62, 5), rng.normal(45, 10)
        for k in range(n_days):
            day = start + dt.timedelta(days=k)
            mood = rng.choice(MOODS)
            row = {"id": pid, "date": day.isoformat(),
                   "rmssd": 0.0 if k % 17 == 5 else max(5, rng.normal(rm0, 6)),
                   "nremhr": rng.normal(rhr0 - 3, 2),
                   "resting_hr": 0.0 if k % 23 == 3 else rng.normal(rhr0, 1.5)}
            row.update({m: int(m == mood) if k % 4 else np.nan for m in MOODS})
            daily.append(row)
            if k % 11 == 7:
                continue  # night without 5-minute HRV
            night0 = dt.datetime.combine(day, dt.time(23, 0)) - dt.timedelta(days=1)
            for w in range(0, 7 * 12):
                hrv.append({"id": pid, "timestamp": (night0 + dt.timedelta(minutes=5 * w)).isoformat(),
                            "rmssd": max(3, rng.normal(rm0, 8)), "coverage": rng.uniform(0.6, 1.0),
                            "low_frequency": rng.uniform(100, 900), "high_frequency": rng.uniform(100, 900)})
            if k % 7 == 6:
                stai.append({"user_id": pid, "type": "stai", "submitdate": day.isoformat(),
                             "stai_stress": rng.normal(46, 6), "stai_stress_category": "Average"})
    pd.DataFrame(daily).to_csv(d / "csv_rais_anonymized" / "synthetic_daily_fitbit_sema_df_unprocessed.csv")
    pd.DataFrame({"id": [daily[0]["id"]], "date": [daily[0]["date"]], "hour": [0], "bpm": [60.0]}).to_csv(
        d / "csv_rais_anonymized" / "synthetic_hourly_fitbit_sema_df_unprocessed.csv")
    pd.DataFrame(hrv).to_csv(d / "synthetic_lifesnaps_hrv_details.csv", index=False)
    pd.DataFrame(stai).to_csv(d / "scored_surveys" / "synthetic_stai.csv")
    return d


def write_synthetic_baigutanova(root: Path, n_people=4, n_days=28, seed=2) -> Path:
    rng = np.random.default_rng(seed)
    d = root / "baigutanova"
    d.mkdir(parents=True)
    seoul = dt.timezone(dt.timedelta(hours=9))
    seg, diary, survey = [], [], []
    for i in range(n_people):
        dev = f"synthetic{i:03d}"
        rm0, hr0 = rng.normal(40, 8), rng.normal(75, 6)
        survey.append({"deviceId": dev, "age": int(rng.integers(21, 43)), "gender": "F" if i % 2 else "M",
                       "PHQ9": int(rng.integers(0, 15))})
        for k in range(n_days):
            day = dt.date(2021, 3, 1) + dt.timedelta(days=k)
            for m in range(8 * 60, 24 * 60, 5):  # 08:00 to 23:55 local, every 5 min
                if rng.random() < 0.3:
                    continue
                local = dt.datetime.combine(day, dt.time(m // 60, m % 60), tzinfo=seoul)
                ms = int(local.timestamp() * 1000)
                seg.append({"deviceId": dev, "ts_start": ms, "ts_end": ms + 300000,
                            "missingness_score": rng.uniform(0, 0.5), "HR": rng.normal(hr0, 8),
                            "ibi": 0.8, "sdnn": rng.normal(50, 10), "rmssd": max(3, rng.normal(rm0, 9))})
            diary.append({"userId": dev, "date": day.isoformat(), "go_to_bed_time": "23:30",
                          "sleep_duration": rng.normal(7, 1), "sleep_efficiency": rng.uniform(0.7, 0.98),
                          "waso": rng.uniform(0, 40)})
    seg = pd.DataFrame(seg)
    seg[seg.missingness_score <= 0.35].to_csv(d / "synthetic_sensor_hrv_filtered.csv", index=False)
    seg.to_csv(d / "synthetic_sensor_hrv.csv", index=False)
    pd.DataFrame(diary).to_csv(d / "synthetic_sleep_diary.csv", index=False)
    pd.DataFrame(survey).to_csv(d / "synthetic_survey.csv", index=False)
    return d


def write_synthetic_subject_a(root: Path, n_days=200, seed=3) -> Path:
    rng = np.random.default_rng(seed)
    d = root / "subject_a"
    d.mkdir(parents=True)
    t0 = dt.datetime(2024, 1, 1)
    rows = []
    for m in range(0, n_days * 24 * 60, 10):
        t = t0 + dt.timedelta(minutes=m)
        if (t.date() - t0.date()).days % 19 == 4:
            continue  # day not worn
        night = t.hour >= 23 or t.hour < 7
        rows.append({"date": t.strftime("%Y-%m-%d"), "time": t.strftime("%H:%M:%S"),
                     "heartRate": int(round(rng.normal(56 if night else 75, 4)))})
    pd.DataFrame(rows).to_csv(d / "synthetic_subject_a_hr.csv", index=False)
    return d


def write_synthetic_subject_b(root: Path, n_days=220, seed=4) -> Path:
    rng = np.random.default_rng(seed)
    d = root / "subject_b" / "samsunghealth_synthetic"
    hrv_dir = d / "jsons" / "com.samsung.health.hrv" / "0"
    hrv_dir.mkdir(parents=True)
    pre = "com.samsung.health.heart_rate."
    cols = ["create_sh_ver", "start_time", "heart_rate", "time_offset", "deviceuuid"]
    lines = ["com.samsung.shealth.tracker.heart_rate,6302014,3", ",".join(pre + c for c in cols) + ","]
    t0 = dt.datetime(2022, 1, 1, 3, 0)  # UTC
    for m in range(0, n_days * 24 * 60, 20):
        t = t0 + dt.timedelta(minutes=m)
        local_h = (t - dt.timedelta(hours=3)).hour
        hr = rng.normal(54 if (local_h >= 23 or local_h < 7) else 72, 4)
        lines.append(f"63010,{t.strftime('%Y-%m-%d %H:%M:%S.000')},{hr:.1f},UTC-0300,synthetic-device,")
    (d / "synthetic_com.samsung.shealth.tracker.heart_rate.20260101000000.csv").write_text("\n".join(lines) + "\n")
    for k in range(n_days):
        if k % 3 == 1:
            continue
        start = dt.datetime(2022, 1, 1, 4, 0, tzinfo=dt.timezone.utc) + dt.timedelta(days=k)  # 01:00 local
        wins = [{"start_time": int((start + dt.timedelta(seconds=30 * j)).timestamp() * 1000),
                 "rmssd": max(3, rng.normal(38, 7)), "heart_rate": 55.0} for j in range(60)]
        (hrv_dir / f"synthetic-{k:05d}.binning_data.json").write_text(json.dumps(wins))
    return root / "subject_b"


def _bson_encode(doc: dict) -> bytes:
    """Tiny BSON encoder for the fixture (string, ObjectId as bytes, double, int32, document)."""
    body = b""
    for k, v in doc.items():
        key = k.encode() + b"\x00"
        if isinstance(v, dict):
            body += b"\x03" + key + _bson_encode(v)
        elif isinstance(v, bytes) and len(v) == 12:
            body += b"\x07" + key + v
        elif isinstance(v, float):
            body += b"\x01" + key + struct.pack("<d", v)
        elif isinstance(v, int):
            body += b"\x10" + key + struct.pack("<i", v)
        else:
            s = str(v).encode() + b"\x00"
            body += b"\x02" + key + struct.pack("<i", len(s)) + s
    return struct.pack("<i", len(body) + 5) + body + b"\x00"


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("synthetic_data_root")
    write_synthetic_lifesnaps(root)
    write_synthetic_baigutanova(root)
    write_synthetic_subject_a(root)
    write_synthetic_subject_b(root)
    return root


def _results_snapshot():
    return sorted(str(p) for p in RESULTS.rglob("*")) if RESULTS.exists() else []


def _script(name):
    spec = importlib.util.spec_from_file_location(f"synthetic_test_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------------------------------
# loaders
# --------------------------------------------------------------------------------------------------

def _check_tidy(t, indicators):
    assert list(t.columns) == common.TIDY_COLUMNS
    assert set(indicators) <= set(t["indicator"].unique())
    assert not t.duplicated(["person_id", "period", "indicator"]).any()
    assert np.isfinite(t["value"]).all()
    assert (t["n_samples"] >= 1).all()
    assert all(isinstance(p, dt.date) for p in t["period"].head(20))


def test_lifesnaps_loader(synthetic_root):
    t = lifesnaps.load(synthetic_root / "lifesnaps")
    _check_tidy(t, [common.RESTING_HR, common.RMSSD, lifesnaps.RMSSD_DAILY])
    assert t["person_id"].nunique() == 4
    assert t[t.indicator == common.RESTING_HR]["value"].between(25, 150).all()  # zeros dropped
    assert t[t.indicator == lifesnaps.RMSSD_DAILY]["value"].gt(0).all()
    # 5-minute windows of a night (23:00 to 06:00) carry the date of the morning
    rm = t[t.indicator == common.RMSSD]
    assert rm["n_samples"].max() == 84
    first = rm.groupby("person_id")["period"].min().iloc[0]
    assert first == dt.date(2021, 5, 24)
    rep = lifesnaps.load_self_reports(synthetic_root / "lifesnaps")
    assert list(rep.columns) == common.REPORT_COLUMNS
    assert {"mood_tense_anxious", "mood_happy", "stai_state"} <= set(rep["item"])


def test_baigutanova_loader(synthetic_root):
    d = synthetic_root / "baigutanova"
    t = baigutanova.load(d)
    _check_tidy(t, [common.RMSSD, baigutanova.HR_LOW])
    assert t["person_id"].nunique() == 4
    assert t["period"].min() == dt.date(2021, 3, 1) and t["period"].max() == dt.date(2021, 3, 28)
    # only 09:00 to 23:00 local enters: at most 14 h x 12 segments
    assert t["n_samples"].max() <= 14 * 12
    raw = baigutanova.load(d, filtered=False)
    assert len(raw) == len(t)
    rep = baigutanova.load_self_reports(d, hrv_ids=t["person_id"].unique())
    assert {"diary_sleep_duration", "diary_sleep_efficiency"} <= set(rep["item"])
    assert "diary_go_to_bed_time" not in set(rep["item"])  # clock strings are skipped
    with pytest.raises(common.DataFormatError):
        baigutanova.load_self_reports(d, hrv_ids=["no-such-id"])


def test_subject_loaders(synthetic_root):
    a = generic_hr_csv.load(synthetic_root / "subject_a")
    _check_tidy(a, [common.RESTING_HR])
    assert a["value"].between(40, 70).all()  # nocturnal low percentile, not the daytime level
    b = samsung_health.load(synthetic_root / "subject_b")
    _check_tidy(b, [common.RESTING_HR, common.RMSSD])
    assert set(b["person_id"]) == {"B"}
    assert b[b.indicator == common.RESTING_HR]["value"].between(40, 70).all()
    assert b[b.indicator == common.RMSSD]["n_samples"].max() == 60


def test_loaders_fail_loudly(tmp_path):
    bad = tmp_path / "synthetic_bad"
    bad.mkdir()
    pd.DataFrame({"deviceId": ["x"], "start": [1.6e12], "foo": [1]}).to_csv(bad / "synthetic_sensor_hrv_filtered.csv")
    with pytest.raises(common.DataFormatError, match="RMSSD"):
        baigutanova.load(bad)
    pd.DataFrame({"deviceId": ["x"], "ts_start": [1.6e9], "rmssd": [30]}).to_csv(
        bad / "synthetic_sensor_hrv_filtered.csv")
    with pytest.raises(common.DataFormatError, match="MILLISECONDS"):
        baigutanova.load(bad)
    with pytest.raises(common.DataFormatError, match="Could not find"):
        lifesnaps.load(bad)
    pd.DataFrame({"when": ["2024-01-01"], "bpm": [60]}).to_csv(bad / "synthetic_hr.csv", index=False)
    with pytest.raises(common.DataFormatError, match="no column found for date"):
        generic_hr_csv.load(bad)


def test_inspect_modes(synthetic_root, capsys):
    for mod, name in ((lifesnaps, "lifesnaps"), (baigutanova, "baigutanova"), (generic_hr_csv, "subject_a"),
                      (samsung_health, "subject_b")):
        mod.main(["--data-dir", str(synthetic_root / name), "--inspect"])
        out = capsys.readouterr().out
        assert "file(s) under" in out and ("COLUMNS" in out or "columns after" in out)
    _script("inspect_data").main(["--data-dir", str(synthetic_root)])
    assert "DATASET subject_b" in capsys.readouterr().out


def test_lifesnaps_bson_export(tmp_path):
    d = tmp_path / "synthetic_lifesnaps_mongo"
    d.mkdir()
    oid = bytes.fromhex("621e2e8e67b776a24055b564")
    docs = [{"_id": bytes(12), "id": oid, "type": "Computed Temperature", "data": {"type": "SKIN", "x": 1.0}},
            {"_id": bytes(12), "id": oid, "type": "Heart Rate Variability Details",
             "data": {"timestamp": "2021-05-24T01:00:00", "rmssd": 41.5, "coverage": 0.9,
                      "low_frequency": 300.0, "high_frequency": 200.0}},
            {"_id": bytes(12), "id": oid, "type": "Heart Rate Variability Details",
             "data": {"timestamp": "2021-05-24T01:05:00", "rmssd": 39.0, "coverage": 1.0,
                      "low_frequency": 310.0, "high_frequency": 190.0}}]
    path = d / "synthetic_fitbit.bson"
    path.write_bytes(b"".join(_bson_encode(x) for x in docs))
    assert [lifesnaps_bson.doc_type(r) for r in lifesnaps_bson.iter_raw_documents(path)] == [
        "Computed Temperature", "Heart Rate Variability Details", "Heart Rate Variability Details"]
    out = d / "synthetic_lifesnaps_hrv_details.csv"
    assert lifesnaps_bson.export(path, out) == 2
    got = pd.read_csv(out)
    assert list(got.columns[:3]) == ["id", "timestamp", "rmssd"]
    assert got["id"].iloc[0] == "621e2e8e67b776a24055b564"
    s = lifesnaps.read_hrv_details(d)
    assert len(s) == 2 and s["local"].iloc[0] == pd.Timestamp("2021-05-24 01:00:00")
    with pytest.raises(lifesnaps_bson.BSONFormatError):
        lifesnaps_bson.export(path, d / "synthetic_none.csv", type_name="No Such Type")


def test_registry_and_guard(synthetic_root, tmp_path):
    assert set(pbdata.available(synthetic_root)) == set(pbdata.DATASETS)
    assert lifesnaps.RMSSD_DAILY == pbdata.RMSSD_DAILY and baigutanova.HR_LOW == pbdata.HR_LOW_DAYTIME
    assert runner.data_is_synthetic(synthetic_root)
    before = _results_snapshot()
    with pytest.raises(SystemExit, match="Refusing"):
        _script("count_coverage").main(["--data-dir", str(synthetic_root), "--out-dir", str(RESULTS / "synthetic_x")])
    assert _results_snapshot() == before


# --------------------------------------------------------------------------------------------------
# runners, end to end into temporary folders
# --------------------------------------------------------------------------------------------------

def _readme_ok(out: Path, *names):
    text = (out / "README.md").read_text()
    assert "SYNTHETIC TEST DATA" in text and "## Command" in text and "## Inputs" in text
    for n in names:
        assert (out / n).exists(), n
    return text


def test_count_coverage(synthetic_root, tmp_path):
    out = tmp_path / "synthetic_coverage"
    summ = _script("count_coverage").main(["--data-dir", str(synthetic_root), "--out-dir", str(out), "--save-tidy"])
    _readme_ok(out, "coverage_per_person.csv", "coverage_summary.csv", "tidy_subject_b.csv")
    per = pd.read_csv(out / "coverage_per_person.csv")
    assert {"n_valid_periods", "first_date", "last_date", "longest_gap_days"} <= set(per.columns)
    a = per[(per.dataset == "subject_a")].iloc[0]
    assert a.longest_gap_days >= 1  # every 19th day is missing
    assert {"n_people_ge_14", "n_people_ge_30", "n_people_ge_60"} <= set(summ.columns)
    ls = summ[(summ.dataset == "lifesnaps") & (summ.indicator == common.RESTING_HR)].iloc[0]
    assert ls.n_people == 4 and ls.n_people_ge_60 == 4


def test_run_e1(synthetic_root, tmp_path):
    out = tmp_path / "synthetic_e1"
    summ = _script("run_e1").main(["--data-dir", str(synthetic_root), "--out-dir", str(out), "--n-boot", "50"])
    _readme_ok(out, "e1_per_person.csv", "e1_summary.csv", "e1_within_person_spread.png",
               "e1_values_per_person_lifesnaps_resting_hr_bpm.png")
    multi = summ[summ.n_people > 1]
    assert multi["icc"].notna().all() and multi["icc_ci_low"].notna().all()
    assert summ[summ.dataset == "subject_b"]["icc"].isna().all()


def test_run_e2(synthetic_root, tmp_path):
    out = tmp_path / "synthetic_e2"
    summ = _script("run_e2").main(["--data-dir", str(synthetic_root), "--out-dir", str(out),
                                   "--datasets", "lifesnaps", "subject_a", "--magnitudes", "1", "6",
                                   "--durations", "1", "3", "--taus", "2.5", "3", "--seeds", "0", "1",
                                   "--n-boot", "50"])
    _readme_ok(out, "e2_person_level.csv", "e2_summary.csv", "e2_false_alerts_clean.csv", "e2_min_detectable.csv",
               "e2_tradeoff_lifesnaps_resting_hr_bpm.png", "e2_detection_by_source.png")
    assert {"fixed_baseline", "cumulative_baseline", "personal_w30_cusum"} <= set(summ["method"])
    assert "persistence_residual" in set(summ[summ.indicator == common.RESTING_HR]["method"])
    assert "persistence_residual" not in set(summ[summ.indicator == common.RMSSD]["method"])
    assert "population_threshold" in set(summ[summ.dataset == "lifesnaps"]["method"])
    assert "population_threshold" not in set(summ[summ.dataset == "subject_a"]["method"])
    main = summ[(summ.method == "personal_w30_cusum") & (summ.threshold == 3.0) & (summ.duration == 1)]
    big = main[main.magnitude == 6]["detection_rate_mean"].mean()
    small = main[main.magnitude == 1]["detection_rate_mean"].mean()
    assert big > small


def test_run_e3(synthetic_root, tmp_path):
    out = tmp_path / "synthetic_e3"
    summ = _script("run_e3").main(["--data-dir", str(synthetic_root), "--out-dir", str(out),
                                   "--histories", "7", "14", "21", "--magnitudes", "4", "--durations", "1",
                                   "--n-boot", "50"])
    _readme_ok(out, "e3_detection_summary.csv", "e3_false_alerts_summary.csv",
               "e3_history_baigutanova_rmssd_median_ms.png")
    assert set(summ["dataset"]) == {"lifesnaps", "baigutanova"}
    assert set(summ["history"]) == {7, 14, 21}


def test_run_e4(synthetic_root, tmp_path):
    out = tmp_path / "synthetic_e4"
    msum = _script("run_e4").main(["--data-dir", str(synthetic_root), "--out-dir", str(out), "--seeds", "0",
                                   "--n-positions", "2", "--magnitudes", "3", "--point-magnitudes", "6",
                                   "--point-durations", "1", "--n-boot", "50"])
    _readme_ok(out, "e4_monthly_alerts.csv", "e4_monthly_summary.csv", "e4_change_points.csv", "e4_steps.csv",
               "e4_steps_summary.csv", "e4_point_vs_regime_summary.csv", "e4_monthly_subject_b_resting_hr_bpm.png",
               "e4_steps_subject_a_resting_hr_bpm.png")
    assert {f"personal_w{w}_{r}" for w in (14, 30, 60) for r in ("none", "cusum", "ph")} <= set(msum["method"])
    steps = pd.read_csv(out / "e4_steps.csv")
    cusum = steps[(steps.method == "personal_w30_cusum") & (steps.kind == "step")]
    assert cusum["reanchored"].mean() > 0.5  # a 3 robust-SD step is followed by re-anchoring
    assert steps[steps.method == "personal_w30_none"]["reanchored"].sum() == 0


def test_run_e5(synthetic_root, tmp_path):
    out = tmp_path / "synthetic_e5"
    summ = _script("run_e5").main(["--data-dir", str(synthetic_root), "--out-dir", str(out), "--n-boot", "50",
                                   "--min-pairs", "5"])
    _readme_ok(out, "e5_person_level.csv", "e5_summary.csv", "e5_association_lifesnaps.png",
               "e5_alerted_difference_baigutanova.png")
    assert {"lifesnaps", "baigutanova"} == set(summ["dataset"])
    assert "7_periods_to_report" in set(summ[summ.item == "stai_state"]["pairing"])
    assert {"lag_+0", "lag_+1"} <= set(summ["pairing"])


def test_measure_device_cost(synthetic_root, tmp_path):
    out = tmp_path / "synthetic_e6"
    tidy = tmp_path / "synthetic_tidy_a.csv"
    generic_hr_csv.load(synthetic_root / "subject_a").to_csv(tidy, index=False)
    df = _script("measure_device_cost").main(["--tidy-csv", str(tidy), "--out-dir", str(out), "--device-label",
                                              "synthetic test container", "--repeat", "3", "--rounds", "1",
                                              "--windows", "30", "--regimes", "none", "cusum"])
    text = (out / "README.md").read_text()
    assert "NOT happen on Android" in text and "SYNTHETIC TEST INPUT" in text
    assert len(df) == 2 and (df["latency_median_us"] > 0).all() and (df["tracemalloc_peak_bytes"] > 0).all()
    meta = json.loads((out / "e6_device.json").read_text())
    assert meta["device"]["is_android"] is False
    with pytest.raises(SystemExit, match="synthetic"):
        _script("measure_device_cost").main(["--tidy-csv", str(tidy), "--out-dir", str(RESULTS / "synthetic_e6"),
                                             "--device-label", "x"])
    assert not (RESULTS / "synthetic_e6").exists()
