import copy
import math
import random
from dataclasses import fields

import pytest

from name_that_llm.classifier import ClassifierHead
from name_that_llm.embedding import initialize_embeddings
from name_that_llm.encoder import EncoderLayer
from name_that_llm.training import cross_entropy, score_tokens, train_step


def model():
    rng = random.Random(21)
    vocab = {"<PAD>": 0, "<UNK>": 1, "a": 2, "b": 3}
    embeddings = initialize_embeddings(vocab, d=4, seed=13)
    layers = [EncoderLayer.initialize(4, 2, 5, rng) for _ in range(2)]
    head = ClassifierHead.initialize(4, ("z", "a"), rng)
    return embeddings, layers, head


def test_cross_entropy_stays_finite_for_extreme_logits():
    assert cross_entropy({"z": 1000, "a": -1000}, "a") == 2000
    assert cross_entropy({"z": 1e20, "a": 1e20}, "z") == pytest.approx(math.log(2))


def parameter_rows(parameters):
    embeddings, layers, head = parameters

    def rows(values):
        if isinstance(values[0], float):
            yield values
        else:
            for group in values:
                yield from rows(group)

    yield from embeddings
    for layer in layers:
        for field in fields(layer):
            yield from rows(getattr(layer, field.name))
    yield from head.weights
    yield head.bias


def test_sgd_matches_central_differences_through_repeated_tokens_and_two_layers():
    parameters = model()
    trained = copy.deepcopy(parameters)
    ids = [2, 3, 2]

    def loss():
        return cross_entropy(score_tokens(ids, *parameters), "a")

    rate = 0.1
    assert train_step(ids, "a", *trained, learning_rate=rate) == loss()
    epsilon = 1e-5
    for before, after in zip(parameter_rows(parameters), parameter_rows(trained)):
        for i, original in enumerate(before):
            before[i] = original + epsilon
            plus = loss()
            before[i] = original - epsilon
            minus = loss()
            before[i] = original
            numerical = (plus - minus) / (2 * epsilon)
            observed = (original - after[i]) / rate
            assert observed == pytest.approx(numerical, abs=1e-9, rel=1e-5)


def test_learns_two_labels_using_the_same_inference_path():
    parameters = model()
    examples = [([2], "z"), ([3, 3], "a")]
    for _ in range(50):
        for ids, target in examples:
            train_step(ids, target, *parameters, learning_rate=0.1)
    for ids, target in examples:
        scores = score_tokens(ids, *parameters)
        assert max(scores, key=scores.get) == target
        assert cross_entropy(scores, target) < 0.2


@pytest.mark.parametrize(
    "ids, target, rate",
    [
        ([], "a", 0.1),
        ([0], "a", 0.1),
        ([4], "a", 0.1),
        ([2], "other", 0.1),
        ([2], "a", 0),
        ([2], "a", math.nan),
    ],
)
def test_invalid_example_leaves_parameters_intact(ids, target, rate):
    parameters = model()
    before = copy.deepcopy(parameters)
    with pytest.raises(ValueError):
        train_step(ids, target, *parameters, learning_rate=rate)
    assert parameters == before
