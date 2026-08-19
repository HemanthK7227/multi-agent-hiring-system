"""Agent 3: scores simulated/transcribed interview answers against the
questions that were asked."""
import logging

from openai import APIError, OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..schemas import Evaluation, InterviewQuestions

logger = logging.getLogger("hiring_system.evaluator")

SYSTEM_PROMPT = """You are an interview evaluator. Given the questions asked
and the candidate's answers, score technical depth, communication clarity,
and culture fit (0-100 each), with brief supporting notes. Be critical, not
generous — vague or evasive answers should score low."""


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(APIError),
    reraise=True,
)
def evaluate_interview(client: OpenAI, model: str, questions: InterviewQuestions, answers_transcript: str) -> Evaluation:
    if not answers_transcript.strip():
        raise ValueError("answers_transcript must be non-empty")

    response = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Questions asked:\n{questions.model_dump_json(indent=2)}\n\n"
                f"Interview transcript:\n{answers_transcript}"
            )},
        ],
        response_format=Evaluation,
    )
    evaluation = response.choices[0].message.parsed
    logger.info("Evaluation: technical=%d communication=%d culture_fit=%d",
                evaluation.technical_score, evaluation.communication_score, evaluation.culture_fit_score)
    return evaluation
