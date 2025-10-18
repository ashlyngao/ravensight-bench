"""Tests for backtest splits."""

import pytest
import numpy as np
import pandas as pd
from bench.backtest import create_expanding_window_splits


def test_splits_deterministic():
    """Test that same seed produces identical splits."""
    df = pd.DataFrame({"demand": np.arange(150)})

    splits1 = create_expanding_window_splits(df, n_folds=5, horizon=7, seed=42)
    splits2 = create_expanding_window_splits(df, n_folds=5, horizon=7, seed=42)

    assert len(splits1) == len(splits2)

    for (train1, test1), (train2, test2) in zip(splits1, splits2):
        np.testing.assert_array_equal(train1, train2)
        np.testing.assert_array_equal(test1, test2)


def test_splits_different_seeds():
    """Test that different seeds can produce different behavior (deterministic)."""
    df = pd.DataFrame({"demand": np.arange(150)})

    splits1 = create_expanding_window_splits(df, n_folds=5, horizon=7, seed=42)
    splits2 = create_expanding_window_splits(df, n_folds=5, horizon=7, seed=99)

    # In current implementation, splits don't use randomness, so they'll be the same
    # But the API requires seed for future extensibility
    assert len(splits1) == len(splits2) == 5


def test_splits_expanding_window():
    """Test that training window expands correctly."""
    df = pd.DataFrame({"demand": np.arange(150)})

    splits = create_expanding_window_splits(df, n_folds=5, horizon=7, seed=42)

    assert len(splits) == 5

    # Check that training size increases
    train_sizes = [len(train) for train, _ in splits]
    assert train_sizes == sorted(train_sizes)  # Monotonically increasing

    # Check test size is always horizon
    for _, test in splits:
        assert len(test) == 7


def test_splits_no_overlap():
    """Test that test sets don't overlap."""
    df = pd.DataFrame({"demand": np.arange(150)})

    splits = create_expanding_window_splits(df, n_folds=5, horizon=7, seed=42)

    test_indices = [test for _, test in splits]

    # Check no overlaps between test sets
    for i, test_i in enumerate(test_indices):
        for j, test_j in enumerate(test_indices):
            if i != j:
                overlap = np.intersect1d(test_i, test_j)
                assert len(overlap) == 0, f"Test sets {i} and {j} overlap"


def test_splits_invalid_horizon():
    """Test that non-7 horizon raises error."""
    df = pd.DataFrame({"demand": np.arange(150)})

    with pytest.raises(ValueError, match="Horizon must be 7"):
        create_expanding_window_splits(df, n_folds=5, horizon=14, seed=42)


def test_splits_invalid_folds():
    """Test that folds < 3 raises error."""
    df = pd.DataFrame({"demand": np.arange(150)})

    with pytest.raises(ValueError, match="must be >= 3"):
        create_expanding_window_splits(df, n_folds=2, horizon=7, seed=42)


def test_splits_insufficient_data():
    """Test that insufficient data raises error."""
    df = pd.DataFrame({"demand": np.arange(50)})

    with pytest.raises(ValueError, match="Insufficient data"):
        create_expanding_window_splits(df, n_folds=8, horizon=7, seed=42)


def test_splits_train_test_continuity():
    """Test that test set immediately follows training set."""
    df = pd.DataFrame({"demand": np.arange(150)})

    splits = create_expanding_window_splits(df, n_folds=5, horizon=7, seed=42)

    for train, test in splits:
        # Test should start right after train ends
        assert test[0] == train[-1] + 1
        # Test indices should be consecutive
        assert list(test) == list(range(test[0], test[0] + 7))
