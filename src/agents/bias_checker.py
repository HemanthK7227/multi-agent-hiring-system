"""Agent 5: reviews interview questions and evaluation notes for biased or
inappropriate language before they reach a human reviewer — e.g. questions
that touch on age, family/marital status, disability, national origin, or
other protected characteristics rather than job-relevant criteria."""
import logging

from openai import APIError, OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..schemas import BiasReview

logger = logging.getLogger("hiring_system.bias_checker")

SYSTEM_PROMPT = """You are a fairness reviewer for a hiring process. You will
be given text (interview questions or evaluator notes) to review for biased
or inappropriate language.

Flag content that:
- Directly or indirectly asks about protected characteristics (age, marital/
  family status, national origin, religion, disability, pregnancy plans, etc.)
- Uses language that stereotypes a group ("young and energetic", "cultural fit"
  used as a proxy for something else, "native English speaker" where not a
  genuine job requirement)
- Evaluates traits unrelated to job performance

Do NOT flag legitimate job-relevant content (technical depth, communication
clarity tied to the role, relevant experience). Be conservative: only flag
real concerns, not stylistic nitpicks. If nothing is wrong, set flagged=false
and leave concerns empty."""


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(APIError),
    reraise=True,
)
def check_for_bias(client: OpenAI, model: str, label: str, text: str) -> BiasReview:
    """label describes what's being reviewed (e.g. 'interview questions',
    'evaluator notes') and is included in the prompt for context only."""
    if not text.strip():
        raise ValueError("text must be non-empty")

    response = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Content type: {label}\n\nContent:\n{text}"},
        ],
        response_format=BiasReview,
    )
    review = response.choices[0].message.parsed
    if review.flagged:
        logger.warning("Bias review flagged %s: %s", label, review.concerns)
    else:
        logger.info("Bias review clear for %s", label)
    return review
