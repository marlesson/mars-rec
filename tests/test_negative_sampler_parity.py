"""Every negative-sampling dataset returns exactly the batches recorded before the refactor.

``tests/_fixtures/negative_sampler_golden.json`` was recorded from the original
per-class implementations (``python -m tests._fixtures.negative_sampler_cases``)
under a fixed seed. Matching it means the refactor kept every random draw, in
order, so training runs are unchanged. Regenerate it only for an intended
change in sampling.
"""

from __future__ import annotations

import json

import pytest

from tests._fixtures import negative_sampler_cases as C

with open(C.GOLDEN_PATH) as f:
    GOLDEN = json.load(f)


def test_every_case_is_recorded():
    assert sorted(GOLDEN) == sorted(C.CASES)


@pytest.mark.parametrize("name", sorted(C.CASES))
def test_batches_match_the_recording(name, tmp_path):
    assert C.record_case(name, str(tmp_path)) == GOLDEN[name]
