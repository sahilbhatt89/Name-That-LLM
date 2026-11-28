"""Training, validation, and local test assignments for the labeled responses."""

import random

import pandas as pd


def assign_prompt_splits(prompt_ids: pd.Series, seed: int = 42) -> pd.Series:
    """Assign whole prompts to 80/10/10 splits, preserving the input row index.

    Each holdout gets the nearest whole number to 10% of prompts (at least one).
    Sorting before the seeded shuffle makes membership independent of row order.
    """
    if prompt_ids.isna().any():
        raise ValueError("Every response needs a prompt_id")
    prompts = sorted(prompt_ids.unique())
    if len(prompts) < 3:
        raise ValueError("At least three distinct prompts are needed for three splits")
    random.Random(seed).shuffle(prompts)
    holdout = max(1, (len(prompts) + 5) // 10)
    assignments = dict.fromkeys(prompts, "train")
    assignments.update(dict.fromkeys(prompts[:holdout], "validation"))
    assignments.update(dict.fromkeys(prompts[holdout : 2 * holdout], "local_test"))
    return prompt_ids.map(assignments).rename("split")
