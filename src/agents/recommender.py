"""Agent 4: synthesizes the resume review + evaluation into a final
hire/no-hire recommendation."""
import logging

from openai import APIError, OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..schemas import Evaluation, FinalRecommendation, ResumeReview

logger = logging.getLogger("hiring_system.recommender")

SYSTEM_PROMPT = """You are a hiring committee chair. Given the resume review
and interview evaluation, make a final recommendation: "advance", "reject",
or "hold". Justify it concisely and flag any risks the hiring manager
should know about."""


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(APIError),
    reraise=True,
)
def recommend(client: OpenAI, model: str, review: ResumeReview, evaluation: Evaluation) -> FinalRecommendation:
    response = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Resume review:\n{review.model_dump_json(indent=2)}\n\n"
                f"Interview evaluation:\n{evaluation.model_dump_json(indent=2)}"
            )},
        ],
        response_format=FinalRecommendation,
    )
    result = response.choices[0].message.parsed
    logger.info("Final recommendation: %s", result.decision)
    return result
