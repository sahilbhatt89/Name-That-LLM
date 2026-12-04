"""Layer normalization implemented with plain Python lists."""

import math

DEFAULT_EPSILON = 1e-5


def _standardize(row, epsilon):
    mean = sum(row) / len(row)
    variance = sum((value - mean) ** 2 for value in row) / len(row)
    denominator = math.sqrt(variance + epsilon)
    return [(value - mean) / denominator for value in row], denominator


def layer_norm(
    X: list[list[float]],
    gamma: list[float],
    beta: list[float],
    epsilon: float = DEFAULT_EPSILON,
) -> list[list[float]]:
    """Normalize each token across its features, then apply scale and shift.

    X has shape sequence_length x d_model. gamma and beta each contain
    d_model parameters shared across tokens. Initialize gamma to ones and
    beta to zeros once, then reuse them for subsequent inputs. This function
    performs the forward calculation only and does not update parameters.
    """
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")

    d_model = len(gamma)
    if d_model == 0 or len(beta) != d_model:
        raise ValueError("gamma and beta must have the same positive length")
    if any(len(row) != d_model for row in X):
        raise ValueError("Each input row must match the length of gamma and beta")

    output = []
    for row in X:
        normalized, _ = _standardize(row, epsilon)
        output.append([gamma[j] * normalized[j] + beta[j] for j in range(d_model)])

    return output
