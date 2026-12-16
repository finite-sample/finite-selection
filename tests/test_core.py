"""Allocation contracts checked independently of the R reference fixtures."""

import numpy as np
import pytest

from finite_selection import fsm, fsm_batch


@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize("s_function", ["dopt_average", "dopt_pc", "marginal_var_sum"])
def test_batch_spread_includes_one_prior_member(s_function, standardize):
    result = fsm_batch(
        np.array([20, 0, 10]),
        np.array([100]),
        np.array([1]),
        np.array([1, 2, 1]),
        s_function=s_function,
        standardize=standardize,
        ties="smallest",
        keep_criteria=True,
    )
    expected = np.array([3200, 5000, 4050], dtype=float)
    if standardize:
        expected /= np.var([100, 20, 0, 10], ddof=1)
    np.testing.assert_allclose(result.criteria[0], np.round(expected, 7))
    assert result.selected[0] == 1


@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize("s_function", ["dopt_average", "dopt_pc", "marginal_var_sum"])
def test_batch_spread_matches_direct_group_variation(s_function, standardize):
    past = np.array([[40, -30], [12, 18], [-6, 22]], dtype=float)
    x = np.array([[2, 8], [-3, 1], [7, -5], [10, 4], [-8, -7], [4, 12]])
    old_labels = np.array([10, 10, 30])
    order = np.array([10, 30, 50, 10, 50, 30])
    result = fsm_batch(
        x,
        past,
        old_labels,
        order,
        s_function=s_function,
        standardize=standardize,
        ties="smallest",
        keep_criteria=True,
    )
    combined = np.vstack([past, x])
    if standardize:
        combined = (combined - combined.mean(axis=0)) / combined.std(axis=0, ddof=1)
    if s_function == "dopt_pc":
        # Eigenvectors of the covariance independently define the PCA direction.
        _, vectors = np.linalg.eigh(np.cov(combined, rowvar=False))
        values = (combined - combined.mean(axis=0)) @ vectors[:, -1]
    else:
        values = combined.mean(axis=1)

    assigned = old_labels.tolist()
    rows = list(range(len(past)))
    available = list(range(len(x)))
    for stage, label in enumerate(order):
        group = [row for row, g in zip(rows, assigned, strict=True) if g == label]
        expected = []
        for candidate in available:
            members = [*group, candidate + len(past)]
            if s_function == "marginal_var_sum":
                score = combined[members].var(axis=0, ddof=1).sum() if group else 0
            else:
                scores = values[members]
                score = ((scores - scores.mean()) ** 2).sum()
            expected.append(round(float(score), 7))
        np.testing.assert_allclose(
            result.criteria[stage, available], expected, atol=1e-7
        )
        pick = available[int(np.argmax(expected))]
        assert result.selected[stage] == pick
        assert result.assignment[pick] == label
        available.remove(pick)
        assert np.isnan(result.criteria[stage + 1 :, pick]).all()
        assigned.append(label)
        rows.append(pick + len(past))
    np.testing.assert_array_equal(np.sort(result.selected), np.arange(len(x)))


@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize(
    "s_function",
    ["dopt_average", "dopt_pc", "marginal_var_sum", "max_pc", "min_pc"],
)
def test_empty_history_matches_fresh_allocation(s_function, standardize):
    x = np.array([[2, 8], [-3, 1], [7, -5], [10, 4], [-8, -7], [4, 12]])
    order = np.array([1, 2, 3, 1, 3, 2])
    kwargs = {
        "s_function": s_function,
        "standardize": standardize,
        "ties": "smallest",
        "keep_criteria": True,
    }
    fresh = fsm(x, order, **kwargs)
    batch = fsm_batch(x, np.empty((0, 2)), np.array([]), order, **kwargs)
    np.testing.assert_array_equal(batch.assignment, fresh.assignment)
    np.testing.assert_array_equal(batch.selected, fresh.selected)
    np.testing.assert_array_equal(batch.criteria, fresh.criteria)


@pytest.mark.parametrize("s_function", ["max_pc", "min_pc"])
def test_pc_extrema_keep_incoming_batch_projection(s_function):
    x = np.array([[-3, 0], [-1, 0.1], [1, -0.1], [3, 0]])
    past = np.array([[0, 1000], [1, -1000]])
    order = np.array([1, 2, 1, 2])
    kwargs = {
        "s_function": s_function,
        "standardize": False,
        "ties": "smallest",
        "keep_criteria": True,
    }
    fresh = fsm(x, order, **kwargs)
    batch = fsm_batch(x, past, np.array([1, 2]), order, **kwargs)
    np.testing.assert_array_equal(batch.selected, fresh.selected)
    np.testing.assert_array_equal(batch.criteria, fresh.criteria)


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("eps", [0, -1e-3, -np.inf, np.inf, np.nan])
def test_ridge_scale_must_be_finite_and_positive(batch, eps):
    x = np.array([0, 10, 20])
    order = np.array([1, 2, 1])
    allocate = fsm_batch if batch else fsm
    args = (x, np.array([30]), np.array([2]), order) if batch else (x, order)
    with pytest.raises(ValueError, match="eps must be finite and positive"):
        allocate(*args, eps=eps)


@pytest.mark.parametrize("batch", [False, True])
def test_invalid_tie_rule_is_rejected(batch):
    x = np.array([0, 10, 20])
    order = np.array([1, 2, 1])
    allocate = fsm_batch if batch else fsm
    args = (x, np.array([30]), np.array([2]), order) if batch else (x, order)
    with pytest.raises(ValueError, match="ties must be 'random' or 'smallest'"):
        allocate(*args, ties="typo")


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize(
    "order",
    [
        np.array([1, "1", 1, "1"], dtype=object),
        np.array([1, 2, 1, 2]),
        np.array(["control", "active", "control", "active"]),
    ],
)
def test_assignment_preserves_group_labels(batch, order):
    x = np.array([2, 8, -3, 7])
    kwargs = {"ties": "smallest", "keep_criteria": True}
    if batch:
        result = fsm_batch(x, np.array([10, -20]), order[:2], order, **kwargs)
    else:
        result = fsm(x, order, **kwargs)
    assert result.assignment.dtype == order.dtype
    np.testing.assert_array_equal(result.assignment[result.selected], order)
    assert [type(g) for g in result.assignment[result.selected].tolist()] == [
        type(g) for g in order.tolist()
    ]


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("s_function", ["dopt_average", "marginal_var_sum"])
@pytest.mark.parametrize("offset", [-1e10, 1e10])
def test_spread_is_invariant_to_large_common_offset(batch, s_function, offset):
    x = np.array([20.0, 0.0, 10.0])
    past = np.array([100.0])
    order = np.array([1, 2, 1])
    kwargs = {
        "s_function": s_function,
        "standardize": False,
        "q_initial": np.eye(2),
        "ties": "smallest",
        "keep_criteria": True,
    }
    if batch:
        reference = fsm_batch(x, past, np.array([1]), order, **kwargs)
        shifted = fsm_batch(x + offset, past + offset, np.array([1]), order, **kwargs)
        np.testing.assert_array_equal(shifted.criteria[0], [3200.0, 5000.0, 4050.0])
    else:
        reference = fsm(x, order, **kwargs)
        shifted = fsm(x + offset, order, **kwargs)
    np.testing.assert_allclose(shifted.criteria, reference.criteria, atol=1e-7)
    np.testing.assert_array_equal(shifted.selected, reference.selected)


@pytest.mark.parametrize("batch", [False, True])
def test_multivariate_marginal_variance_with_ties_and_large_offset(batch):
    # Equal candidates must retain their tie when the features are translated.
    x = np.array([[0, 0], [0, 0], [1, -3], [1, -3], [3, 2], [-5, 4]], dtype=float)
    offset = np.array([2.0**48, -(2.0**49)])
    order = np.array([1, 2, 1, 2, 1, 2])
    options = {
        "s_function": "marginal_var_sum",
        "standardize": False,
        "q_initial": np.eye(3),
        "keep_criteria": True,
        "ties": "smallest",
    }
    groups = {1: [], 2: []}
    if batch:
        past = np.array([[1.0, 1.0], [-3.0, -2.0], [0.0, -1.0]])
        old_labels = np.array([1, 1, 2])
        for row, label in zip(past, old_labels, strict=True):
            groups[label].append(row)
        fit = fsm_batch(x + offset, past + offset, old_labels, order, **options)
    else:
        fit = fsm(x + offset, order, **options)
    available = list(range(len(x)))
    for stage, label in enumerate(order):
        scores = []
        for u in available:
            rows = np.array([*groups[label], x[u]])
            score = rows.var(axis=0, ddof=1).sum() if len(rows) > 1 else 0.0
            scores.append(round(score, 7))
        np.testing.assert_allclose(
            fit.criteria[stage, available], scores, rtol=0, atol=0
        )
        chosen = available.pop(int(np.argmax(scores)))
        assert fit.selected[stage] == chosen
        groups[label].append(x[chosen])


@pytest.mark.parametrize("criterion", ["dopt", "aopt"])
def test_each_choice_maximizes_direct_information_gain(criterion):
    x = np.random.default_rng(42).normal(size=(12, 2))
    order = np.arange(len(x)) % 2
    design = np.column_stack([np.ones(len(x)), x])
    ridge = 1e-3 * design.T @ design / len(x)
    result = fsm(
        x,
        order,
        s_function=criterion,
        standardize=False,
        ties="smallest",
        pol_mat=np.eye(3),
        w_pol=np.ones(3),
    )
    for stage, chosen in enumerate(result.selected):
        previous = result.selected[:stage]
        members = previous[order[:stage] == order[stage]]
        gram = design[members].T @ design[members]
        if len(members) < 3:
            gram = gram / max(1, len(members)) + ridge
        candidates = np.setdiff1d(np.arange(len(x)), previous)
        gains = []
        for unit in candidates:
            updated = gram + np.outer(design[unit], design[unit])
            if criterion == "dopt":
                gains.append(np.linalg.slogdet(updated)[1])
            else:
                gains.append(-np.trace(np.linalg.inv(updated)))
        assert chosen == candidates[np.argmax(gains)]
