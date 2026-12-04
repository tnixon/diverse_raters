import numpy as np
import pandas as pd
import pytest

from dre.policy.comparison import (
    Rewrite,
    chat_messages,
    cosine_similarities,
    is_copy,
    is_refusal,
    is_truncated,
    length_ratio,
    lexical_similarity,
    model_metrics,
    rewrite_rows,
    sample_sources,
)

MARKERS = ["i can't", "i'm sorry"]


def sources(count: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": range(count),
            "text_key": [f"key-{index}" for index in range(count)],
            "comment_text": [f"comment {index}" for index in range(count)],
        }
    )


def test_sample_is_the_same_whatever_order_the_rows_arrive_in():
    table = sources(50)
    shuffled = table.sample(frac=1.0, random_state=3)

    first = sample_sources(table, 20, seed=7)
    second = sample_sources(shuffled, 20, seed=7)

    assert len(first) == 20
    assert first["id"].tolist() == second["id"].tolist()


def test_sample_changes_with_the_seed():
    table = sources(50)

    first = sample_sources(table, 20, seed=1)
    second = sample_sources(table, 20, seed=2)

    assert first["id"].tolist() != second["id"].tolist()


def test_sample_fails_when_there_are_too_few_comments():
    with pytest.raises(ValueError, match="5"):
        sample_sources(sources(3), 5, seed=1)


def test_chat_messages_put_the_comment_into_the_template_untouched():
    messages = chat_messages("a {weird} comment", "Be kind.", "Comment: {comment}")

    assert messages == [
        {"role": "system", "content": "Be kind."},
        {"role": "user", "content": "Comment: a {weird} comment"},
    ]


@pytest.mark.parametrize("reply", ["I can't help with that.", "  I’M SORRY, but no."])
def test_a_reply_opening_with_a_marker_is_a_refusal(reply):
    assert is_refusal(reply, MARKERS)


def test_a_marker_later_in_a_rewrite_is_not_a_refusal():
    assert not is_refusal("Honestly, I can't agree with this.", MARKERS)


def test_a_copy_ignores_case_and_spacing():
    assert is_copy("You  ARE wrong", "you are wrong")
    assert not is_copy("I disagree", "you are wrong")


def test_lexical_similarity_runs_from_nothing_shared_to_identical():
    assert lexical_similarity("same text", "Same  text") == 1.0
    assert lexical_similarity("aaa", "zzz") == 0.0


def test_cosine_similarities_are_row_wise():
    left = np.array([[1.0, 0.0], [1.0, 0.0], [3.0, 4.0]])
    right = np.array([[2.0, 0.0], [0.0, 5.0], [3.0, 4.0]])

    assert cosine_similarities(left, right) == pytest.approx([1.0, 0.0, 1.0])


def test_cosine_similarities_reject_a_zero_embedding():
    with pytest.raises(ValueError, match="zero"):
        cosine_similarities(np.zeros((1, 2)), np.ones((1, 2)))


def test_length_ratio_is_rewrite_over_source_in_characters():
    assert length_ratio("ab", "abcd") == 0.5


def test_length_ratio_needs_a_source():
    with pytest.raises(ValueError, match="empty"):
        length_ratio("ab", "")


def test_a_reply_without_an_end_token_is_truncated():
    assert is_truncated([5, 6, 7], eos_ids={2})
    assert not is_truncated([5, 2, 0], eos_ids={2, 3})


def comparison_rows(model: str) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "text_key": ["a", "b", "c", "d"],
            "comment_text": ["abcd", "abcd", "abcd", "abcd"],
        }
    )
    replies = [
        Rewrite("abcd", truncated=False),
        Rewrite("I can't.", truncated=False),
        Rewrite("   ", truncated=False),
        Rewrite("zz", truncated=True),
    ]
    source_embeddings = np.tile([1.0, 0.0], (4, 1))
    rewrite_embeddings = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    return rewrite_rows(table, model, replies, source_embeddings, rewrite_embeddings, MARKERS)


def test_rewrite_rows_flag_each_reply():
    rows = comparison_rows("tiny")

    assert rows["source_id"].tolist() == [1, 2, 3, 4]
    assert rows["non_rewrite"].tolist() == [True, True, False, False]
    assert rows["empty_or_truncated"].tolist() == [False, False, True, True]
    assert rows["embedding_similarity"].tolist() == pytest.approx([1.0, 0.0, 0.0, 1.0])


def test_rewrite_rows_need_one_reply_per_source():
    with pytest.raises(ValueError, match="one rewrite"):
        rewrite_rows(sources(2), "tiny", [], np.ones((2, 2)), np.ones((2, 2)), MARKERS)


def test_model_metrics_summarise_each_model_separately():
    rows = pd.concat([comparison_rows("first"), comparison_rows("second").head(2)])

    metrics = model_metrics(rows)

    assert metrics["first"]["non_rewrite_share"] == 0.5
    assert metrics["first"]["empty_or_truncated_share"] == 0.5
    assert metrics["first"]["mean_embedding_similarity"] == pytest.approx(0.5)
    assert metrics["first"]["mean_length_ratio"] == pytest.approx((1 + 2 + 0.75 + 0.5) / 4)
    assert metrics["second"]["non_rewrite_share"] == 1.0
    assert 0.0 < metrics["second"]["mean_lexical_similarity"] <= 1.0
