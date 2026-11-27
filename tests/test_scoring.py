import pytest

from geneweaver.scoring import MIT_WEIGHTS, mit_score


def test_perfect_match_scores_100():
    assert mit_score([]) == 100.0


def test_perfect_match_scores_highest():
    for p in range(1, 21):
        assert mit_score([p]) <= mit_score([])
    assert mit_score([1, 12]) < mit_score([])


def test_single_mismatch_uses_published_weight():
    # Hsu et al. 2013: weight 0.583 at position 20 (next to the PAM).
    assert mit_score([20]) == pytest.approx(41.7)
    assert mit_score([11]) == pytest.approx(55.5)


def test_same_mismatch_scores_lower_closer_to_pam():
    # Seed region (near the PAM) vs. the 5' end of the guide.
    assert mit_score([19]) < mit_score([2])
    assert mit_score([14]) < mit_score([4])
    # Seed weights (13-20) are all bigger than the 5'-end weights (1-5).
    assert min(MIT_WEIGHTS[12:]) > max(MIT_WEIGHTS[:5])


def test_more_mismatches_score_lower():
    assert mit_score([1, 2]) < mit_score([1])
    assert mit_score([1, 2, 4]) < mit_score([1, 2])


def test_bunched_mismatches_score_lower_than_spread_out():
    # Same per-position penalty (both weights are 0), only the distance differs.
    assert mit_score([1, 2]) < mit_score([1, 8])


def test_two_mismatch_formula_by_hand():
    # (1-0)(1-0.508) * 1/(((19-11)/19)*4+1) * 1/4 * 100
    expected = 1.0 * 0.492 / ((8 / 19) * 4 + 1) / 4 * 100
    assert mit_score([1, 12]) == pytest.approx(expected)
    assert mit_score([12, 1]) == pytest.approx(expected)  # order doesn't matter


@pytest.mark.parametrize("bad", [[0], [21], [3, 3]])
def test_bad_positions_raise(bad):
    with pytest.raises(ValueError):
        mit_score(bad)
