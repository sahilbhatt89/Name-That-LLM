import pandas as pd
import pytest

from name_that_llm.dataset import assign_prompt_splits


def test_split_preserves_rows_and_keeps_each_prompt_in_one_partition():
    prompts = pd.Series([f"p{i}" for i in range(20) for _ in range(1 + i % 3)])
    shuffled = prompts.sample(frac=1, random_state=7)
    splits = assign_prompt_splits(shuffled)

    assert splits.index.equals(shuffled.index)
    assert splits.groupby(shuffled).nunique().eq(1).all()
    assert shuffled.groupby(splits).nunique().to_dict() == {
        "train": 16,
        "validation": 2,
        "local_test": 2,
    }
    pd.testing.assert_series_equal(splits.sort_index(), assign_prompt_splits(prompts))
    assert not splits.equals(assign_prompt_splits(shuffled, seed=12))


def test_three_prompts_make_three_nonempty_splits():
    assert set(assign_prompt_splits(pd.Series(["a", "b", "c"]))) == {
        "train",
        "validation",
        "local_test",
    }


@pytest.mark.parametrize("prompts", [["a", "a", "b"], ["a", "b", "c", None]])
def test_unassignable_prompts_raise(prompts):
    with pytest.raises(ValueError):
        assign_prompt_splits(pd.Series(prompts))
