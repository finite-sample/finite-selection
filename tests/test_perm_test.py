"""Randomization inference checked against small, explicit designs."""

from itertools import combinations, product

import numpy as np
import pytest

from finite_selection import inference, perm_test


def balanced_assignments():
    rows = []
    for selected in combinations(range(4), 2):
        row = np.full(4, 2)
        row[list(selected)] = 1
        rows.append(row)
    return np.array(rows)


def test_zero_tau_still_imputes_general_two_group_null():
    result = perm_test(
        [1.0, 2.0, 3.0, 4.0],
        [1, 1, 2, 2],
        [[2, 2, 1, 1]],
        contrast=(1.0, 1.0),
        alternative="greater",
    )
    np.testing.assert_allclose(result.stat_iter, [-5.0])
    assert result.p_value == pytest.approx(0.5)


def test_exact_distribution_requires_observed_assignment():
    with pytest.raises(ValueError, match="include z_obs"):
        perm_test([1.0, 2.0], [1, 2], [[2, 1]], exact=True)


def test_no_effect_rank_test_preserves_ties_when_contrast_is_scaled(monkeypatch):
    calls = []
    rankdata = inference.rankdata

    def count_ranks(values):
        calls.append(len(values))
        return rankdata(values)

    monkeypatch.setattr(inference, "rankdata", count_ranks)
    result = perm_test(
        [1.0, 3.0, 3.0, 3.0],
        [1, 1, 2, 2],
        balanced_assignments(),
        contrast=(0.1, -0.1),
        method="rank",
        alternative="less",
        exact=True,
    )
    assert calls == [4]
    np.testing.assert_allclose(result.stat_iter, [-0.1] * 3 + [0.1] * 3)
    assert result.p_value == pytest.approx(0.5)


def test_decimal_multigroup_contrast_under_no_effect():
    result = perm_test(
        [1.0, 2.0, 3.0],
        [1, 2, 3],
        [[1, 2, 3], [3, 2, 1]],
        contrast=(0.1, 0.2, -0.3),
        exact=True,
    )
    np.testing.assert_allclose(result.stat_iter, [-0.4, 0.4])
    assert result.p_value == 1.0


@pytest.mark.parametrize("tau", [0.0, 3.0])
@pytest.mark.parametrize("contrast", [(1.0, 1.0), (2.0, -1.0), (-1.0, 1.0)])
@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
def test_general_null_by_enumeration(tau, contrast, alternative):
    y1 = np.array([1.0, 4.0, 2.0, 8.0])
    y2 = (tau - contrast[0] * y1) / contrast[1]
    assignments = balanced_assignments()
    observed = assignments[0]
    y_obs = np.where(observed == 1, y1, y2)
    expected = np.array(
        [
            contrast[0] * y1[z == 1].mean() + contrast[1] * y2[z == 2].mean()
            for z in assignments
        ]
    )
    if alternative == "greater":
        extreme = expected >= expected[0] - 1e-12
    elif alternative == "less":
        extreme = expected <= expected[0] + 1e-12
    else:
        extreme = np.abs(expected - tau) >= abs(expected[0] - tau) - 1e-12
    result = perm_test(
        y_obs,
        observed,
        assignments,
        contrast=contrast,
        tau=tau,
        alternative=alternative,
        exact=True,
    )
    np.testing.assert_allclose(result.stat_iter, expected, atol=1e-12)
    assert result.stat_obs == pytest.approx(expected[0])
    assert result.p_value == pytest.approx(extreme.mean())


def test_monte_carlo_pvalue_includes_observed_statistic():
    result = perm_test(
        [4.0, 5.0, 1.0, 2.0],
        [1, 1, 2, 2],
        [[2, 2, 1, 1], [1, 2, 1, 2]],
        alternative="greater",
    )
    assert result.p_value == pytest.approx(1 / 3)


@pytest.mark.parametrize("scale", [1.0, 1e-14, 1e14])
def test_pvalue_does_not_depend_on_outcome_units(scale):
    result = perm_test(
        scale * np.array([4.0, 5.0, 1.0, 2.0]),
        [1, 1, 2, 2],
        balanced_assignments(),
        alternative="greater",
        exact=True,
    )
    assert result.p_value == pytest.approx(1 / 6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"contrast": (0.0, 1.0)},
        {"contrast": (float("nan"), -1.0)},
        {"tau": float("inf")},
        {"method": "other"},
        {"alternative": "other"},
        {"method": "rank", "tau": 1.0},
        {"method": "rank", "contrast": (1.0, 1.0)},
    ],
)
def test_rejects_unsupported_nulls_and_options(kwargs):
    with pytest.raises(ValueError, match=r"coefficient|finite|unsupported|no-effect"):
        perm_test([1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2], balanced_assignments(), **kwargs)


@pytest.mark.parametrize("alloc", [[], [[1, 2]], [[1, 1, 1, 1]], [[1, 1, 2, 3]]])
def test_rejects_invalid_reference_assignments(alloc):
    with pytest.raises(ValueError, match=r"assignments?|groups"):
        perm_test([1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2], alloc)


def test_multigroup_null_is_explicitly_no_effect():
    result = perm_test(
        [1.0, 2.0, 3.0],
        [1, 2, 3],
        [[1, 2, 3], [3, 2, 1]],
        contrast=(1.0, -1.0, 0.0),
        exact=True,
    )
    np.testing.assert_allclose(result.stat_iter, [-1.0, 1.0])
    assert result.p_value == 1.0
    with pytest.raises(ValueError, match="no-effect"):
        perm_test(
            [1.0, 2.0, 3.0],
            [1, 2, 3],
            [[1, 2, 3]],
            contrast=(1.0, 1.0, 1.0),
        )


@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
def test_exact_tail_matches_integer_counts_across_units_and_origins(alternative):
    draws = np.array(
        [[int(i in group) for i in range(8)] for group in combinations(range(8), 4)]
    )
    for y in (np.arange(1, 9), np.array([0, 1, 2, 3, 4, 5, 6, 8])):
        scores = y.sum() - 2 * (draws @ y)
        for i in range(len(draws)):
            if alternative == "greater":
                expected = np.mean(scores >= scores[i])
            elif alternative == "less":
                expected = np.mean(scores <= scores[i])
            else:
                expected = np.mean(abs(scores) >= abs(scores[i]))
            for values in (y * 0.1, y + 2**52):
                result = perm_test(
                    values, draws[i], draws, alternative=alternative, exact=True
                )
                assert result.p_value == expected


def test_ess_is_invariant_to_outcome_origins():
    draws = np.array(
        [[int(i in group) for i in range(8)] for group in combinations(range(8), 4)]
    )
    y = np.column_stack([np.arange(8), np.arange(8)[::-1] ** 2])
    designs = [draws, draws[::4]]
    expected = inference.ess_rand(designs, y)
    np.testing.assert_allclose(inference.ess_rand(designs, y + 2**52), expected)


def test_mixed_sign_integer_tail_keeps_small_real_differences():
    draws = np.array(
        [[int(i in group) for i in range(8)] for group in combinations(range(8), 4)]
    )
    y = np.array([2**50, 2**50, -(2**50), -(2**50), 0, 1, 2, 3])
    scores = abs(2 * (draws @ y) - y.sum())
    for i, observed in enumerate(scores):
        result = perm_test(y, draws[i], draws, exact=True)
        assert result.p_value == np.mean(scores >= observed)


def test_integer_comparison_handles_unequal_arms_and_reversed_contrast():
    # Reversing the coefficients makes the statistic twice the second
    # mean minus twice the first. Arm sizes vary across the four draws.
    draws = np.array([[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1], [1, 0, 0, 0]])
    result = perm_test(
        np.array([0, 1, 2, 9]) + 2**55,
        draws[0],
        draws,
        contrast=(-2.0, 2.0),
        alternative="greater",
        exact=True,
    )
    np.testing.assert_allclose(result.stat_iter, [8.0, 10.0, 16.0, -8.0])
    assert result.stat_obs == 8.0
    assert result.p_value == 0.75


def test_exact_tail_with_python_integers_beyond_uint64():
    draws = balanced_assignments()
    outcomes = np.array([2**100 + i for i in range(4)])
    result = perm_test(outcomes, draws[0], draws, exact=True)
    # Only the first split and its reversal separate the two lowest from the highest.
    assert result.p_value == 2 / 6
    np.testing.assert_array_equal(result.stat_iter, [-2, -1, 0, 0, 1, 2])


@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
def test_matched_pairs_tie_in_every_row_order(alternative):
    # Each pair splits across arms. Both receive exactly 0.1, 0.2 and -0.3.
    y = np.array([0.1, 0.2, -0.3, 0.1, -0.3, 0.2])
    draws = np.array(
        [[i, j, k, 3 - i, 3 - k, 3 - j] for i, j, k in product([1, 2], repeat=3)]
    )
    for observed in draws:
        result = perm_test(y, observed, draws, exact=True, alternative=alternative)
        assert result.p_value == 1.0


@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
def test_additive_null_keeps_distinct_tail_values(alternative):
    draws = balanced_assignments()
    # Only the two extreme splits put the two highest values together.
    observed = draws[-1] if alternative == "less" else draws[0]
    baseline = np.array([4, 3, 2, 1]) * 2.0**-20
    for tau in (0.0, 2.0**20):
        y = baseline + tau * (observed == 1)
        result = perm_test(
            y, observed, draws, tau=tau, exact=True, alternative=alternative
        )
        assert result.p_value == (2 if alternative == "two-sided" else 1) / 6
