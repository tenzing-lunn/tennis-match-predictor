"""Guards against label leakage in mirror_features.

Each match appears twice: from the winner's side (target 1) and the loser's
side (target 0). If any feature differs between the two copies in a way that
does not depend on the players, the model can read the label from it.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from train import FEATURE_COLS, mirror_features  # noqa: E402

PAIRS = [
    ("winner_elo", "loser_elo", "elo_diff"),
    ("winner_rank", "loser_rank", "winner_rank_diff"),
    ("winner_age", "loser_age", "winner_age_diff"),
    ("winner_surface_winrate", "loser_surface_winrate", "winner_surface_winrate_diff"),
    ("h2h_winner_wins", "h2h_loser_wins", "h2h_diff"),
    ("days_rest_winner", "days_rest_loser", "days_rest_diff"),
]


def noise_features(n, seed=0):
    """Feature rows where nothing carries information about the winner."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "winner_elo": rng.normal(1500, 100, n), "loser_elo": rng.normal(1500, 100, n),
        "winner_rank": rng.integers(1, 500, n), "loser_rank": rng.integers(1, 500, n),
        "winner_age": rng.normal(26, 4, n), "loser_age": rng.normal(26, 4, n),
        "winner_form": rng.uniform(0, 1, n), "loser_form": rng.uniform(0, 1, n),
        "winner_fatigue": rng.uniform(0, 1, n), "loser_fatigue": rng.uniform(0, 1, n),
        "winner_surface_winrate": rng.uniform(0, 1, n),
        "loser_surface_winrate": rng.uniform(0, 1, n),
        "h2h_winner_wins": rng.integers(0, 6, n), "h2h_loser_wins": rng.integers(0, 6, n),
        "is_grand_slam": 0, "is_masters": 0, "is_other": 1, "best_of": 3,
        "days_rest_winner": rng.integers(1, 31, n), "days_rest_loser": rng.integers(1, 31, n),
    })
    for w, l, d in PAIRS:
        df[d] = df[w] - df[l]
    df["target"] = 1
    return df


def test_mirrored_diffs_match_swapped_values():
    m = mirror_features(noise_features(500))
    for w, l, d in PAIRS:
        np.testing.assert_array_equal(m[d].values, (m[w] - m[l]).values, err_msg=d)


def test_noise_cannot_be_predicted():
    df = noise_features(6000)
    full = pd.concat([df, mirror_features(df)], ignore_index=True)
    split = np.random.default_rng(1).uniform(size=len(df)) < 0.8
    train_mask = np.concatenate([split, split])  # keep both copies of a match together
    model = GradientBoostingClassifier(random_state=42)
    model.fit(full.loc[train_mask, FEATURE_COLS], full.loc[train_mask, "target"])
    test = full.loc[~train_mask]
    accuracy = (model.predict(test[FEATURE_COLS]) == test["target"]).mean()
    assert accuracy < 0.55, f"{accuracy:.1%} on pure noise means a feature leaks the label"
