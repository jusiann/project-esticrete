import numpy as np
import pandas as pd
import pytest

from esticrete_ai.duration.features import build_features
from esticrete_ai.duration.model import DurationModel, lasso_pipeline, shapley_quarters, train_duration_model

REGIONS = ["Marmara", "Ege", "Akdeniz", "Karadeniz"]


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(5)
    n = 400
    area = np.exp(rng.normal(8.5, 0.8, n))
    projects = pd.DataFrame(
        {
            "project_id": np.arange(n),
            "gross_area_m2": area,
            "unit_count": np.where(rng.random(n) < 0.05, np.nan, np.round(area / 120)),
            "block_count": rng.integers(1, 5, n).astype(float),
            "region": rng.choice(REGIONS, n),
            "province": rng.integers(0, 25, n).astype(str),
            "start_quarter": rng.integers(1, 5, n),
            "ownership": "private",
            "duration_quarters": np.clip(
                np.round(np.exp(0.4 * np.log(area) - 1.6 + rng.normal(0, 0.4, n))), 1, None
            ),
        }
    )
    amenities = pd.DataFrame({"project_id": [0, 1, 1], "feature": ["Yüzme Havuzu", "Fitness", "Jeneratör"]})
    return projects, amenities


def test_model_matches_sklearn_pipeline(synthetic):
    projects, amenities = synthetic
    model = train_duration_model(projects, amenities)
    x = build_features(projects, amenities)
    reference = lasso_pipeline(0.01).fit(x, np.log(projects["duration_quarters"])).predict(x)
    assert np.allclose(model.predict_log(x), reference, atol=1e-9)


def test_save_load_roundtrip(tmp_path, synthetic):
    projects, amenities = synthetic
    model = train_duration_model(projects, amenities, metadata={"cohort": "test"})
    path = tmp_path / "duration.json"
    model.save(path)
    loaded = DurationModel.load(path)
    assert loaded == model
    x = build_features(projects, amenities)
    assert loaded.predict(x) == model.predict(x)


def test_predict_one_is_ordered_and_grows_with_area(synthetic):
    model = train_duration_model(*synthetic)
    small = model.predict_one(2000, 16, 1, "Ege")
    large = model.predict_one(60000, 500, 4, "Ege")
    for e in (small, large):
        assert e.interval_80[0] <= e.interval_50[0] <= e.quarters <= e.interval_50[1] <= e.interval_80[1]
    assert large.quarters > small.quarters
    assert model.predict_one(2000, None, None, "Ege", 2).quarters >= 1  # eksik girdi doldurulur


def test_shapley_quarters_split_the_difference_exactly():
    logs = [0.3, -0.2, 0.0, 0.1]
    shares = shapley_quarters(logs, ref=6.0)
    assert sum(shares) == pytest.approx(6.0 * (np.exp(sum(logs)) - 1))
    assert shares[0] > 0 > shares[1] and shares[2] == pytest.approx(0)
    assert shapley_quarters([0.4], ref=5.0) == pytest.approx([5.0 * (np.exp(0.4) - 1)])


def test_log_contributions_sum_to_the_prediction(synthetic):
    projects, amenities = synthetic
    model = train_duration_model(projects, amenities)
    x = build_features(projects.head(20), amenities)
    total = model.log_contributions(x).sum(axis=1) + model.intercept
    np.testing.assert_allclose(total, model.predict_log(x))
