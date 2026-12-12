# Name That LLM

Given a paragraph of text, which LLM wrote it? This project builds the Transformer
encoder from *Attention Is All You Need* in plain Python and uses its output for multiclass text attribution.
The forward pass produces one raw score per candidate model. The training step
uses the known author label to update the token embeddings, encoder, and
classification head. The walkthrough selects an epoch on validation prompts,
measures attribution accuracy on held-out prompts, and exports competition predictions.

## Set up and run the walkthrough

1. From the repository root, create a Python 3.11+ environment and install the project.

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -e '.[dev,notebooks]'
   ```

2. Place the supplied competition files in `data/raw/`. Git ignores these files.
   The notebook reads the two CSVs. The Parquet file defines the competition submission format.

   | File | Rows | Columns |
   | --- | ---: | --- |
   | `train.csv` | 2,699 | `id`, `prompt_id`, `text`, `model` |
   | `test.csv` | 3 | `id`, `text` |
   | `sample_submission.parquet` | 3 | `id`, `model` |

3. Open the notebook and run all cells in order using the project environment.

   ```sh
   jupyter lab notebooks/UnderstandingDataset.ipynb
   ```

   The notebook inspects the data, counts examples per model, and splits the
   labeled responses by prompt. It then traces
   `Hello, world!` through a two-layer encoder and prints a score for each model
   in the training partition. The training loop fits a copy of those parameters
   for two epochs, using up to 32 tokens per response. The final cells evaluate
   the selected epoch and write `data/processed/submission.parquet`.
   The package example below also runs without competition data.

## Prepare the training, validation, and local test partitions

1. Pass the labeled CSV's `prompt_id` column to `assign_prompt_splits` in
   `src/name_that_llm/dataset.py`. It shuffles the sorted unique prompts with
   seed 42, reserves 10% each for validation and local testing, and assigns the
   remaining prompts to training. Every response to a given prompt receives
   the same split. Reordering the CSV rows preserves prompt membership.
2. Select rows using the returned `split` series. The notebook creates
   `training_rows`, `validation_rows`, and `local_test_rows` in memory.
   The competition `test.csv` stays separate for final predictions.
3. Build the vocabulary from `training_rows["text"]`. Reuse it to encode
   held-out text so new tokens map to `<UNK>`. Sort the training model names
   once and use that order for both target IDs and classifier scores.

With the supplied labeled CSV and seed 42, the partitions are:

| Partition | Prompts | Responses | Model labels |
| --- | ---: | ---: | ---: |
| Training | 120 | 2,159 | 18 |
| Validation | 15 | 270 | 18 |
| Local test | 15 | 270 | 18 |

## How a paragraph gets a score

| Step | Calculation in the walkthrough | Package code in `src/name_that_llm/` |
| ---: | --- | --- |
| 1 | Split text into words and punctuation, preserving case. Build a vocabulary once, reserve IDs for `<PAD>` and `<UNK>`, and map each token to its ID. The example has four tokens. | `tokenizer.py` |
| 2 | Look up an eight-feature embedding for each ID. Add a sinusoidal position vector to each row so the encoder can distinguish token order. | `embedding.py` |
| 3 | Project the input into queries, keys, and values. Divide query–key dot products by the square root of the key width, apply row-wise softmax, then take a weighted sum of values for each token. | `attention.py` |
| 4 | Run two attention heads with independent projections, concatenate their results, and project back to eight features per token. | `attention.py` |
| 5 | Add the input to the attention output. Normalize each token across its features and apply the attention sublayer's scale and shift. | `residual.py`, `normalization.py` |
| 6 | Apply an affine projection from 8 to 32 features, ReLU, and a projection back to 8. Add the sublayer input and apply a second layer normalization with its own parameters. | `feed_forward.py`, `residual.py`, `normalization.py` |
| 7 | Verify that one encoder layer reproduces steps 4–6. Pass its output through a second independently initialized layer. The stack returns a 4 × 8 matrix and the attention weights for each layer and head. | `encoder.py` |
| 8 | Average each feature across the four token rows. This gives one eight-feature vector for the paragraph. | `classifier.py` |
| 9 | For each model label, take the dot product of its weight vector with the paragraph vector and add its bias. The label with the highest raw score (logit) is the forward-pass prediction. | `classifier.py` |

## Run a forward pass without the dataset

Run this example in the activated environment. Initialize the parameters once
and reuse the same vocabulary, embeddings, encoder layers, and head for each
paragraph. Supply one unpadded paragraph containing at least one token per call.

```python
import random

from name_that_llm.classifier import ClassifierHead, mean_pool
from name_that_llm.embedding import initialize_embeddings, lookup_embeddings, position_vector
from name_that_llm.encoder import EncoderLayer, encoder_stack
from name_that_llm.residual import residual_add
from name_that_llm.tokenizer import build_vocab, encode

training_texts = ["Hello, world!", "Hello again."]
labels = ["model-a", "model-b"]
d_model = 8
vocab = build_vocab(training_texts)
embeddings = initialize_embeddings(vocab, d=d_model, seed=42)
rng = random.Random(43)
layers = [EncoderLayer.initialize(d_model, 2, 32, rng) for _ in range(2)]
head = ClassifierHead.initialize(d_model, labels, rng)

token_ids = encode("Hello, spaceship!", vocab)  # spaceship maps to <UNK>
vectors = lookup_embeddings(token_ids, embeddings)
positions = [position_vector(i, d_model) for i in range(len(vectors))]
contextual, _ = encoder_stack(residual_add(vectors, positions), layers)
scores = head.forward(mean_pool(contextual))
print(scores)
print("Highest-scoring label (untrained):", max(scores, key=scores.get))
```

## Train on a labeled paragraph

Continue the example above with the first training paragraph and its example
label. One call to `train_step` computes cross-entropy, backpropagates through
both encoder layers, and applies an SGD update in place. It returns the loss
from the forward pass that produced the gradients.

```python
from name_that_llm.training import cross_entropy, score_tokens, train_step

ids = encode(training_texts[0], vocab)
target = "model-a"
before = train_step(ids, target, embeddings, layers, head, learning_rate=0.01)
after = cross_entropy(score_tokens(ids, embeddings, layers, head), target)
print(f"Training example loss: {before:.4f} -> {after:.4f}")
```

In the notebook, each epoch visits every training response once in shuffled
order. The 32-token limit keeps attention affordable in plain Python. Use the
same token limit when scoring text with the notebook's trained parameters.

## Verify the implementation

```sh
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

## Repository layout

```text
data/raw/             Original competition files
data/processed/       Derived datasets
models/               Trained model artifacts
notebooks/            Dataset exploration and Transformer walkthrough
reports/              Evaluation results and figures
src/name_that_llm/    Reusable components
tests/                Automated checks
```

## Evaluation and submission

After each epoch, the notebook measures mean cross-entropy and accuracy on the
270 validation responses. It keeps the embeddings, encoder, and classifier from
the epoch with the lowest validation cross-entropy, keeping the earlier epoch on a tie.
It uses that snapshot once on the 270 local test responses, then assigns the
highest-scoring model label to each competition response. The export aligns the
labels by ID and preserves the sample Parquet schema and row order.
