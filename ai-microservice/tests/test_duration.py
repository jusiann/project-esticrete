import numpy as np
import pandas as pd

from esticrete_ai.data import load_projects
from esticrete_ai.duration.features import build_features
from esticrete_ai.duration.score import area_bin_predictor, cross_validate, median_predictor


def test_features_have_no_year_and_keep_missing(projects_csv):
    p = load_projects(projects_csv)
    amenities = pd.DataFrame({"project_id": [1, 1, 2], "feature": ["Yüzme Havuzu", "Jeneratör", "Fitness"]})
    x = build_features(p, amenities)
    assert not any("year" in c for c in x.columns)
    assert x["amenity_count"].tolist() == [2.0, 1.0, 0.0]
    assert "log_land" not in x.columns
    assert x.loc[1, "is_public"] == 1.0


def test_cross_validate_keeps_groups_apart_and_scores():
    rng = np.random.default_rng(1)
    n = 300
    x = pd.DataFrame({"log_area": rng.normal(8, 1, n)})
    y = pd.Series(np.clip(np.round(x["log_area"] - 2 + rng.normal(0, 0.5, n)), 1, None))
    groups = pd.Series(rng.integers(0, 20, n))
    base = cross_validate(median_predictor, x, y, groups)
    binned = cross_validate(area_bin_predictor(), x, y, groups)
    assert binned.mae < base.mae
    assert len(base.fold_mae) == 15


def test_coverage_is_near_nominal_on_synthetic_data():
    from sklearn.linear_model import LinearRegression as LR

    from esticrete_ai.duration.score import coverage_by_province

    rng = np.random.default_rng(2)
    n = 600
    x = pd.DataFrame({"log_area": rng.normal(8, 1, n)})
    y = pd.Series(np.exp(0.5 * x["log_area"] - 2 + rng.normal(0, 0.4, n)).clip(lower=1))
    groups = pd.Series(rng.integers(0, 30, n))
    result = coverage_by_province(LR(), x, y, groups, repeats=1)
    assert 0.70 <= result[0.8]["coverage"] <= 0.92
    assert result[0.5]["mean_width"] < result[0.8]["mean_width"]


def test_unbiased_cohort_and_bounds():
    from esticrete_ai.duration.features import ObservationWindow, unbiased_cohort

    p = pd.DataFrame(
        {"start_year": [2017, 2020, 2025], "start_quarter": [1, 1, 1], "duration_quarters": [12, 6, 4]}
    )
    window = ObservationWindow(first_end=2019 * 4 + 2, last_end=2026 * 4 + 3)
    lower, upper = window.bounds(p)
    assert lower.tolist() == [10, 1, 1]
    assert unbiased_cohort(p, window, max_duration=20).tolist() == [False, True, False]


def test_security_spellings_are_one_amenity():
    from esticrete_ai.duration.features import canonical_amenities

    assert canonical_amenities(["Güvenlik", "güvenlik sistemleri", "Fitness"]) == [
        "Güvenlik Sistemleri",
        "Fitness",
    ]
    p = pd.DataFrame(
        {
            "project_id": [1, 2],
            "gross_area_m2": [5000, 6000],
            "unit_count": [30, 40],
            "block_count": [1, 2],
            "region": ["Ege", "Ege"],
            "start_quarter": [1, 2],
            "ownership": ["private", "private"],
        }
    )
    amenities = pd.DataFrame(
        {"project_id": [1, 2, 2], "feature": ["Güvenlik", "Güvenlik Sistemleri", "Güvenlik"]}
    )
    x = build_features(p, amenities)
    assert x["amenity_count"].tolist() == [1.0, 1.0]  # aynı özellik iki kez sayılmaz
