"""Agent 1: reviews a resume against a job description and produces a
structured ResumeReview."""
import logging

from openai import APIError, OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..schemas import ResumeReview

logger = logging.getLogger("hiring_system.resume_reviewer")

SYSTEM_PROMPT = """You are a resume screening specialist. Compare the resume
against the job description and produce a structured, honest assessment.
Score fit_score 0-100 based on how well experience/skills match the role."""


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(APIError),
    reraise=True,
)
def review_resume(client: OpenAI, model: str, resume_text: str, job_description: str) -> ResumeReview:
    if not resume_text.strip() or not job_description.strip():
        raise ValueError("resume_text and job_description must be non-empty")

    response = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Job description:\n{job_description}\n\nResume:\n{resume_text}"},
        ],
        response_format=ResumeReview,
    )
    review = response.choices[0].message.parsed
    logger.info("Resume review for %s: fit_score=%d", review.candidate_name, review.fit_score)
    return review
