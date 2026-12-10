# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from gateway import pooling


@pytest.mark.parametrize(("task", "fields"), [
    ("embed", {"data": np.linspace(-1, 1, 17, dtype=np.float32)}),
    ("token_embed", {"data": np.arange(22, dtype=np.float32).reshape(2, 11)}),
    ("token_embed", {"data": np.arange(18, dtype=np.float32).reshape(9, 2)}),
    ("token_embed", {"data": [[i, -i] for i in range(9)]}),
    ("plugin", {
        "dense": [0.5, -0.125, 0, 1, 2, 3, 4],
        "multivector": np.arange(10, dtype=np.float32).reshape(1, 10),
    }),
])
def test_pooling_serializes_large_items_in_bounded_blocks(monkeypatch, task, fields):
    sizes = []

    def count(values):
        if isinstance(values, list):
            return sum(count(value) for value in values)
        return 1

    def capture(values, **kwargs):
        if isinstance(values, list):
            sizes.append(count(values))
        if isinstance(values, dict):
            sizes.extend(count(values[key]) for key in fields.keys() & values.keys())
        return json.dumps(values, **kwargs)

    monkeypatch.setattr(pooling, "_POOLING_JSON_BLOCK_VALUES", 4, raising=False)
    monkeypatch.setattr(pooling, "json", SimpleNamespace(dumps=capture))
    result = fields if task == "plugin" else fields["data"]
    response = pooling._render_pooling_response(
        "fixture", task, [(0, result, 3)], {"prompt_tokens": 3, "total_tokens": 3},
    )
    expected = {
        name: value.tolist() if isinstance(value, np.ndarray) else value
        for name, value in fields.items()
    }
    assert json.loads(response.body)["data"] == [{"object": "pooling", "index": 0, **expected}]
    assert len(sizes) > 1
    assert max(sizes) <= 4


def test_pooling_checks_for_cancellation_inside_a_single_vector(monkeypatch):
    calls = 0

    def checkpoint():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise asyncio.CancelledError()

    monkeypatch.setattr(pooling, "_POOLING_JSON_BLOCK_VALUES", 4, raising=False)
    monkeypatch.setattr(pooling, "checkpoint", checkpoint)
    with pytest.raises(asyncio.CancelledError):
        pooling._render_pooling_response("fixture", "embed", [(0, np.arange(24), 1)], {})
