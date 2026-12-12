import copy
import math
import random

import pandas as pd
import pyarrow as pa
import pytest

from name_that_llm.classifier import ClassifierHead
from name_that_llm.encoder import EncoderLayer
from name_that_llm.evaluation import build_submission, evaluate


def test_evaluation_counts_each_response_without_updating_parameters():
    head = ClassifierHead(("z", "a"), [[0.0, 0.0], [0.0, 0.0]], [0.0, math.log(3)])
    model = (
        [[0.0, 0.0], [0.1, 0.2]],
        [EncoderLayer.initialize(2, 1, 4, random.Random(0))],
        head,
    )
    original = copy.deepcopy(model)
    result = evaluate([([1], "a"), ([1, 1], "z"), ([1], "a")], *model)
    assert (result.correct, result.count, result.accuracy) == (2, 3, 2 / 3)
    assert result.mean_loss == pytest.approx(-(2 * math.log(0.75) + math.log(0.25)) / 3)
    assert model == original
    with pytest.raises(ValueError, match="at least one"):
        evaluate([], *model)


def test_submission_preserves_sample_id_order_and_arrow_schema():
    schema = pa.schema(
        [("id", pa.string()), ("model", pa.large_string())],
        metadata={"competition": "name-that-llm"},
    )
    template = pa.Table.from_pydict(
        {"id": ["001", "002"], "model": ["", ""]}, schema=schema
    )
    output = build_submission(template, pd.Series(["z", "a"], index=["002", "001"]))
    assert output.schema.equals(template.schema, check_metadata=True)
    assert output.to_pydict() == {"id": ["001", "002"], "model": ["a", "z"]}


@pytest.mark.parametrize(
    "ids, labels",
    [
        (["001"], ["a"]),
        (["001", "003"], ["a", "b"]),
        (["001", "001"], ["a", "b"]),
        (["001", "002"], ["a", None]),
    ],
)
def test_submission_requires_one_prediction_for_every_sample_id(ids, labels):
    template = pa.table({"id": ["001", "002"], "model": ["x", "x"]})
    with pytest.raises(ValueError):
        build_submission(template, pd.Series(labels, index=ids))
