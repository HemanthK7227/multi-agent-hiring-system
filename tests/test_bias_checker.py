import pytest

from src.schemas import BiasReview


def test_bias_review_clear():
    review = BiasReview(flagged=False)
    assert review.flagged is False
    assert review.concerns == []
    assert review.suggested_rewrite is None


def test_bias_review_flagged_with_concerns():
    review = BiasReview(
        flagged=True,
        concerns=["Asks about marital status"],
        suggested_rewrite="Ask about availability for the role's schedule instead.",
    )
    assert review.flagged is True
    assert len(review.concerns) == 1


def test_check_for_bias_rejects_empty_text():
    from src.agents.bias_checker import check_for_bias
    with pytest.raises(ValueError):
        check_for_bias(client=None, model="gpt-4o-mini", label="test", text="   ")
