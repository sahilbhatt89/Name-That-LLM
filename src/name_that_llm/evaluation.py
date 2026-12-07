"""Held-out metrics and competition submission assembly."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import pandas as pd
import pyarrow as pa

from .classifier import ClassifierHead
from .encoder import EncoderLayer, Matrix
from .training import cross_entropy, score_tokens


@dataclass(frozen=True)
class Evaluation:
    mean_loss: float
    correct: int
    count: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.count


def evaluate(
    examples: Iterable[tuple[Sequence[int], str]],
    embeddings: Matrix,
    layers: Sequence[EncoderLayer],
    head: ClassifierHead,
) -> Evaluation:
    """Score each labeled response once using fixed model parameters."""
    loss = 0.0
    correct = count = 0
    for ids, target in examples:
        scores = score_tokens(ids, embeddings, layers, head)
        loss += cross_entropy(scores, target)
        correct += max(scores, key=scores.get) == target
        count += 1
    if not count:
        raise ValueError("Evaluation requires at least one labeled example")
    return Evaluation(loss / count, correct, count)


def build_submission(template: pa.Table, predictions: pd.Series) -> pa.Table:
    """Align a series of predicted labels indexed by test ID to the sample schema."""
    ids = pd.Index(template.column("id").to_pylist())
    if not ids.is_unique or not predictions.index.is_unique:
        raise ValueError("Submission IDs must be unique")
    if ids.hasnans or predictions.index.hasnans:
        raise ValueError("Submission IDs must be present")
    if len(ids) != len(predictions) or not ids.isin(predictions.index).all():
        raise ValueError("Prediction IDs must match the sample submission IDs")
    ordered = predictions.reindex(ids)
    if ordered.isna().any():
        raise ValueError("Every ID needs a predicted model label")
    field = template.schema.field("model")
    labels = pa.array(ordered, type=field.type)
    return template.set_column(template.schema.get_field_index("model"), field, labels)
