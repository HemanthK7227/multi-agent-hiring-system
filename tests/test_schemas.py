import pytest
from pydantic import ValidationError

from src.schemas import (
    Evaluation,
    FinalRecommendation,
    InterviewQuestions,
    ResumeReview,
)


def test_resume_review_valid():
    review = ResumeReview(
        candidate_name="Jane Doe", years_experience=4, key_skills=["Python"],
        strengths=["Strong backend experience"], gaps=["No ML experience"], fit_score=85,
    )
    assert review.fit_score == 85


def test_resume_review_rejects_out_of_range_score():
    with pytest.raises(ValidationError):
        ResumeReview(
            candidate_name="Jane Doe", years_experience=4, key_skills=[],
            strengths=[], gaps=[], fit_score=150,
        )


def test_interview_questions_requires_at_least_one_of_each():
    with pytest.raises(ValidationError):
        InterviewQuestions(technical_questions=[], behavioral_questions=["Q1"], rationale="r")


def test_evaluation_score_bounds():
    with pytest.raises(ValidationError):
        Evaluation(technical_score=-5, communication_score=50, culture_fit_score=50, notes="")


def test_final_recommendation_rejects_invalid_decision():
    with pytest.raises(ValidationError):
        FinalRecommendation(decision="maybe", summary="unsure", risks=[])


def test_final_recommendation_accepts_valid_decision():
    rec = FinalRecommendation(decision="advance", summary="Strong candidate", risks=[])
    assert rec.decision == "advance"
