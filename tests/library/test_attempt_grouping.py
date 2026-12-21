"""attempt_grouping: "index" keeps the old positions, "factual" reads any batch layout."""

from types import SimpleNamespace

import pytest
import torch

from peal.adaptors.counterfactual_knowledge_distillation import CFKD
from peal.explainers.interfaces import ExplainerConfig
from peal.global_utils import group_indices_by_factual


def _layout(grouping, tracked_values, n_attempts):
    adaptor = SimpleNamespace(
        adaptor_config=SimpleNamespace(
            explainer=SimpleNamespace(attempt_grouping=grouping)
        )
    )
    n_entries = len(tracked_values["x_list"])
    return CFKD._attempt_layout(adaptor, tracked_values, n_entries, n_attempts)


def _blocked(n_samples, batch_size, n_attempts=2):
    """The order the explainer writes: per batch, one block per attempt."""
    order = []
    for start in range(0, n_samples, batch_size):
        batch = list(range(start, min(start + batch_size, n_samples)))
        for _ in range(n_attempts):
            order += batch
    x_list = [torch.full((3, 4, 4), float(s)) for s in order]
    y_list = [s % 2 for s in order]
    return order, {"x_list": x_list, "y_list": y_list}


def test_default_is_index():
    assert ExplainerConfig(explainer_type="SCE").attempt_grouping == "index"


@pytest.mark.parametrize("sequential", [False, True])
def test_index_mode_gives_the_old_positions(sequential):
    n, attempts = 6, 2
    y_list = [0, 1, 1, 0, 1, 1] + ([0] if sequential else [1]) + [1, 0, 0, 1, 1]
    tracked = {"x_list": [torch.zeros(1)] * (n * attempts), "y_list": y_list}
    num_factuals, index_of = _layout("index", tracked, attempts)
    assert num_factuals == n
    for i in range(n):
        for c in range(attempts):
            old = c * n + i if sequential else i * attempts + c
            assert index_of(i, c) == old


@pytest.mark.parametrize("n_samples,batch_size", [(8, 4), (10, 4), (12, 12), (5, 1)])
def test_factual_mode_pairs_the_attempts_of_one_sample(n_samples, batch_size):
    order, tracked = _blocked(n_samples, batch_size)
    num_factuals, index_of = _layout("factual", tracked, 2)
    assert num_factuals == n_samples
    for i in range(num_factuals):
        first, second = index_of(i, 0), index_of(i, 1)
        assert first != second
        assert order[first] == order[second]


def test_factual_mode_with_one_entry_per_sample():
    tracked = {"x_list": [torch.full((1,), float(s)) for s in range(4)]}
    num_factuals, index_of = _layout("factual", tracked, 2)
    assert num_factuals == 4
    assert [index_of(i, 1) for i in range(4)] == [-1, -1, -1, -1]


def test_group_indices_by_factual_keeps_attempt_order():
    order, tracked = _blocked(4, 2)
    assert group_indices_by_factual(tracked["x_list"]) == [
        [0, 2],
        [1, 3],
        [4, 6],
        [5, 7],
    ]


def test_unknown_grouping_is_rejected():
    with pytest.raises(ValueError):
        _layout("blocks", {"x_list": [torch.zeros(1)] * 4}, 2)
