import pandas as pd
import pytest

from mp023.monitoring import psi


def test_psi_self_comparison_and_shift():
    reference = pd.Series(range(100))
    assert psi(reference, reference)["psi"] == pytest.approx(0)
    shifted = psi(reference, reference + 200)
    assert shifted["psi"] > 0
    assert shifted["effective_bins"] == 10
    assert sum(shifted["later_counts"]) == 100


def test_psi_counts_changes_around_constant_and_ignores_missing():
    reference = pd.Series([0.0, 0.0, None])
    later = pd.Series([-1.0, 0.0, 1.0, None])
    result = psi(reference, later)
    assert result["reference_counts"] == [0, 2, 0]
    assert result["later_counts"] == [1, 1, 1]
    assert result["reference_missing_or_nonfinite"] == 1
    assert result["later_missing_or_nonfinite"] == 1
    assert result["psi"] > 0
