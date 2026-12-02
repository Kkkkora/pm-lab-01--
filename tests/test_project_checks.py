import shutil
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point

from project_plan import allocation, cpm, economics, estimates, load_plan, simulate
from ufa_analysis import compare, scale
from ufa_data import collect, deduplicate_cafes, feature, profile

ROOT = Path(__file__).resolve().parents[1]


def test_equal_scores_have_neutral_normalization():
    np.testing.assert_array_equal(scale(np.array([5.0, 5.0, 5.0])), [0.5, 0.5, 0.5])
    np.testing.assert_array_equal(scale(np.array([1.0, 2.0, 3.0])), [0.0, 0.5, 1.0])


def test_deduplication_keeps_nearby_cafe_on_other_floor():
    node = feature(Point(55.945, 54.725), osm_type="node", osm_id=17, name="Кофе", level="1")
    way = feature(Point(55.94505, 54.725), osm_type="way", osm_id=101, name=" кофе ", level="1")
    upstairs = feature(Point(55.94508, 54.725), osm_type="way", osm_id=102, name="Кофе", level="2")
    cleaned, duplicate_ids, duplicate_places = deduplicate_cafes([upstairs, node, way, node])
    assert [cafe["properties"]["osm_id"] for cafe in cleaned] == [17, 102]
    assert (duplicate_ids, duplicate_places) == (1, 1)


def test_fixed_snapshot_reproduces_rank_and_high_nodata(tmp_path):
    for name in ("data/processed/snapshot", "data/manual"):
        shutil.copytree(ROOT / name, tmp_path / name)
    collect(tmp_path)
    result = profile(tmp_path)
    assert (result["cafe_count"], result["stops_count"], result["candidate_count"]) == (394, 746, 7)
    ranking = compare(tmp_path)
    assert len(ranking) == 21
    assert [row["candidate_id"] for row in ranking[:4]] == ["B", "C", "E", "G"]
    dema = ranking[3]
    assert (dema["residents_est"], dema["grid_cells"], dema["cafes"]) == (7883, 152, 1)
    akvarin = next(row for row in ranking if row["candidate_id"] == "F" and row["scenario"] == "wide")
    assert (akvarin["nodata_cells"], akvarin["grid_cells"]) == (74, 405)
    relative = Path("data/processed/ranking.csv")
    assert (tmp_path / relative).read_bytes() == (ROOT / relative).read_bytes()


def test_cpm_waits_for_longer_predecessor_and_calculates_float():
    tasks = [
        {"id": "a", "deps": [], "days": 2},
        {"id": "b", "deps": [], "days": 4},
        {"id": "merge", "deps": ["a", "b"], "days": 1},
    ]
    rows, duration = cpm(tasks)
    assert duration == 5
    assert rows[2]["es"] == 4
    assert [row["float"] for row in rows] == [2, 0, 0]


def test_rebalancing_and_budget_use_same_work_packages():
    plan = load_plan(ROOT)
    rows, expected, _ = estimates(plan["tasks"])
    scheduled, duration = cpm(rows)
    unbalanced = allocation(plan, scheduled, original=True)
    balanced = allocation(plan, scheduled)
    assert duration == plan["target_days"] == 18
    assert unbalanced["TO"][0] > plan["capacity"]["TO"][0]
    assert all(
        hours <= cap
        for role in balanced
        for hours, cap in zip(balanced[role], plan["capacity"][role], strict=True)
    )
    assert sum(map(sum, balanced.values())) == pytest.approx(expected + sum(plan["management_hours"]))
    assert economics(plan, expected)["total"] == pytest.approx(113526)


def test_risk_responses_raise_probability_at_buffer():
    plan = load_plan(ROOT)
    result, impact, decisions = simulate(plan)
    repeated, _, _ = simulate(plan)
    assert len(result["after"]["days"]) == 10_000
    np.testing.assert_array_equal(result["after"]["days"], repeated["after"]["days"])
    assert result["before"]["buffer_pct"] < .60 < .80 < result["after"]["buffer_pct"]
    assert max(impact, key=impact.get) == "R1"
    assert min(decisions, key=lambda row: row["emv"])["fixed_hours"] == 4
