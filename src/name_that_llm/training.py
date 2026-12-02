"""Cross-entropy and single-paragraph SGD for the plain-Python encoder."""

import math
from collections.abc import Mapping, Sequence

from .attention import _matmul
from .classifier import ClassifierHead, mean_pool
from .embedding import lookup_embeddings, position_vector
from .encoder import EncoderLayer, Matrix, _LayerActivations, encoder_stack
from .normalization import DEFAULT_EPSILON, _standardize
from .residual import residual_add

# Pairs of parameter rows and their gradients, applied after backpropagation.
Updates = list[tuple[list[float], list[float]]]


def _loss_and_gradient(scores: Mapping[str, float], target: str):
    if target not in scores:
        raise ValueError(f"Unknown target label: {target!r}")
    maximum = max(scores.values())
    shifted = [value - maximum for value in scores.values()]
    exponentials = [math.exp(value) for value in shifted]
    total = sum(exponentials)
    gradient = [
        value / total - (label == target)
        for label, value in zip(scores, exponentials, strict=True)
    ]
    loss = math.log(total) - (scores[target] - maximum)
    return loss, gradient


def cross_entropy(scores: Mapping[str, float], target: str) -> float:
    """Return the negative log probability of the target given raw label scores."""
    loss, _ = _loss_and_gradient(scores, target)
    return loss


def _positioned_inputs(token_ids: Sequence[int], embeddings: Matrix) -> Matrix:
    if not token_ids or 0 in token_ids:
        raise ValueError("Supply a nonempty sequence without <PAD> tokens")
    vectors = lookup_embeddings(token_ids, embeddings)
    positions = [position_vector(i, len(vectors[0])) for i in range(len(vectors))]
    return residual_add(vectors, positions)


def score_tokens(
    token_ids: Sequence[int],
    embeddings: Matrix,
    layers: Sequence[EncoderLayer],
    head: ClassifierHead,
) -> dict[str, float]:
    """Score one unpadded paragraph using the current parameters."""
    contextual, _ = encoder_stack(_positioned_inputs(token_ids, embeddings), layers)
    return head.forward(mean_pool(contextual))


def _transpose(matrix):
    return list(zip(*matrix))


def _projection_backward(inputs, weights, upstream, updates):
    # For Y = X W, dW = Xᵀ dY and dX = dY Wᵀ.
    updates.extend(zip(weights, _matmul(_transpose(inputs), upstream), strict=True))
    return _matmul(upstream, _transpose(weights))


def _norm_backward(inputs, gamma, beta, upstream, updates):
    width = len(gamma)
    d_gamma = [0.0] * width
    d_beta = [0.0] * width
    result = []
    for row, gradient in zip(inputs, upstream, strict=True):
        normalized, denominator = _standardize(row, DEFAULT_EPSILON)
        scaled = [g * scale for g, scale in zip(gradient, gamma)]
        mean = sum(scaled) / width
        correlation = sum(g * x for g, x in zip(scaled, normalized)) / width
        result.append(
            [
                (g - mean - x * correlation) / denominator
                for g, x in zip(scaled, normalized)
            ]
        )
        for j in range(width):
            d_gamma[j] += gradient[j] * normalized[j]
            d_beta[j] += gradient[j]
    updates.extend([(gamma, d_gamma), (beta, d_beta)])
    return result


def _attention_backward(layer, cache, upstream, updates):
    inputs = cache.inputs
    d_joined = _matmul(upstream, _transpose(layer.W_O))
    # The residual path contributes the upstream gradient directly to the input.
    d_inputs = upstream
    offset = 0
    for w_q, w_k, w_v, weights in zip(
        layer.W_Q_heads,
        layer.W_K_heads,
        layer.W_V_heads,
        cache.attention_weights,
        strict=True,
    ):
        query = _matmul(inputs, w_q)
        key = _matmul(inputs, w_k)
        value = _matmul(inputs, w_v)
        stop = offset + len(w_v[0])
        d_head = [row[offset:stop] for row in d_joined]
        head_output = _matmul(weights, value)
        d_output_weights = _matmul(_transpose(head_output), upstream)
        updates.extend(zip(layer.W_O[offset:stop], d_output_weights, strict=True))
        offset = stop

        d_value = _matmul(_transpose(weights), d_head)
        d_weights = _matmul(d_head, _transpose(value))
        scale = math.sqrt(len(w_q[0]))
        d_scores = []
        for probabilities, gradient in zip(weights, d_weights):
            # Differentiate the row softmax and the query-key scaling.
            average = sum(p * g for p, g in zip(probabilities, gradient))
            d_scores.append(
                [p * (g - average) / scale for p, g in zip(probabilities, gradient)]
            )
        d_query = _matmul(d_scores, key)
        d_key = _matmul(_transpose(d_scores), query)
        for projection, gradient in ((w_q, d_query), (w_k, d_key), (w_v, d_value)):
            contribution = _projection_backward(inputs, projection, gradient, updates)
            d_inputs = residual_add(d_inputs, contribution)
    return d_inputs


def _layer_backward(
    layer: EncoderLayer, cache: _LayerActivations, upstream: Matrix, updates: Updates
) -> Matrix:
    d_residual = _norm_backward(
        cache.ff_residual, layer.ff_gamma, layer.ff_beta, upstream, updates
    )
    updates.append((layer.b_2, [sum(column) for column in zip(*d_residual)]))
    d_relu = _projection_backward(cache.relu, layer.W_2, d_residual, updates)
    d_pre_relu = [
        [g if activation > 0 else 0.0 for activation, g in zip(row, gradients)]
        for row, gradients in zip(cache.relu, d_relu)
    ]
    updates.append((layer.b_1, [sum(column) for column in zip(*d_pre_relu)]))
    d_hidden = _projection_backward(cache.hidden, layer.W_1, d_pre_relu, updates)
    d_attention = _norm_backward(
        cache.attention_residual,
        layer.attention_gamma,
        layer.attention_beta,
        residual_add(d_residual, d_hidden),
        updates,
    )
    return _attention_backward(layer, cache, d_attention, updates)


def train_step(
    token_ids: Sequence[int],
    target: str,
    embeddings: Matrix,
    layers: Sequence[EncoderLayer],
    head: ClassifierHead,
    *,
    learning_rate: float,
) -> float:
    """Update all trainable parameters in place and return the pre-update loss."""
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not layers:
        raise ValueError("The encoder needs at least one layer")
    contextual = _positioned_inputs(token_ids, embeddings)
    caches = []
    for layer in layers:
        contextual, cache = layer._forward_with_cache(contextual)
        caches.append(cache)

    paragraph = mean_pool(contextual)
    loss, d_logits = _loss_and_gradient(head.forward(paragraph), target)
    updates: Updates = [(head.bias, d_logits)]
    for row, gradient in zip(head.weights, d_logits, strict=True):
        updates.append((row, [gradient * feature for feature in paragraph]))
    d_paragraph = _matmul([d_logits], head.weights)[0]
    upstream = [[g / len(token_ids) for g in d_paragraph]] * len(token_ids)
    for layer, cache in reversed(list(zip(layers, caches, strict=True))):
        upstream = _layer_backward(layer, cache, upstream, updates)
    # Each occurrence contributes to its token's shared embedding row.
    for token_id, gradient in zip(token_ids, upstream, strict=True):
        updates.append((embeddings[token_id], gradient))

    for parameter, gradient in updates:
        for i, value in enumerate(gradient):
            parameter[i] -= learning_rate * value
    return loss
