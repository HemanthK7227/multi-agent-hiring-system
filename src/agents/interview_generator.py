"""Agent 2: generates targeted interview questions based on the resume
review's identified strengths and gaps."""
import logging

from openai import APIError, OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..schemas import InterviewQuestions, ResumeReview

logger = logging.getLogger("hiring_system.interview_generator")

SYSTEM_PROMPT = """You are an interview question designer. Given a resume
review (strengths and gaps), write technical questions that probe the
candidate's real depth in claimed skills, and behavioral questions that
probe the identified gaps and risk areas."""


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(APIError),
    reraise=True,
)
def generate_questions(client: OpenAI, model: str, review: ResumeReview, job_description: str) -> InterviewQuestions:
    response = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Job description:\n{job_description}\n\n"
                f"Resume review:\n{review.model_dump_json(indent=2)}"
            )},
        ],
        response_format=InterviewQuestions,
    )
    questions = response.choices[0].message.parsed
    logger.info("Generated %d technical + %d behavioral question(s)",
                len(questions.technical_questions), len(questions.behavioral_questions))
    return questions
