"""Yerel gerçek veriyle sınama; veri yoksa atlanır. Yalnız toplu sayılar kontrol edilir."""

import pytest
from duration_ladder import training_window  # experiments/ (eski karar, kıyas satırı)

from esticrete_ai.data import load_features, load_projects
from esticrete_ai.settings import get_settings

settings = get_settings()
pytestmark = [
    pytest.mark.real_data,
    pytest.mark.skipif(not settings.projects_csv.exists(), reason="yerel veri yok"),
]


def test_residential_count_matches_problem_card():
    df = load_projects()
    assert len(df) == 1569
    assert df["province"].nunique() == 77
    assert (df["ownership"] == "public").sum() == 42


def test_training_window_count_matches_problem_card():
    assert len(training_window(load_projects())) == 851


def test_training_table_holds_only_residential_rows():
    """Eğitim tablosunda konut dışı satır yoktur; ham tablo documents/data/input/yapiradar/ altındadır."""
    assert len(load_projects(residential_only=False)) == 1569


def test_features_load():
    df = load_features()
    assert df["project_id"].nunique() > 0
