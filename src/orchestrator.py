"""Runs the agents in sequence, passing structured output from each stage
into the next — this is the 'multi-agent communication' part. A bias-check
agent runs after question generation and after evaluation, so biased
language is flagged before it reaches a human reviewer rather than after."""
import logging

from openai import OpenAI

from .agents.bias_checker import check_for_bias
from .agents.evaluator import evaluate_interview
from .agents.interview_generator import generate_questions
from .agents.recommender import recommend
from .agents.resume_reviewer import review_resume
from .config import Config

logger = logging.getLogger("hiring_system.orchestrator")


class HiringPipeline:
    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(api_key=config.openai_api_key)

    def run(self, resume_text: str, job_description: str, interview_transcript: str) -> dict:
        logger.info("Stage 1/5: reviewing resume")
        review = review_resume(self.client, self.config.openai_model, resume_text, job_description)

        logger.info("Stage 2/5: generating interview questions")
        questions = generate_questions(self.client, self.config.openai_model, review, job_description)

        logger.info("Stage 3/5: bias-checking interview questions")
        questions_text = "\n".join(questions.technical_questions + questions.behavioral_questions)
        questions_bias_review = check_for_bias(
            self.client, self.config.openai_model, "interview questions", questions_text
        )

        logger.info("Stage 4/5: evaluating interview")
        evaluation = evaluate_interview(self.client, self.config.openai_model, questions, interview_transcript)

        logger.info("Stage 4.5/5: bias-checking evaluation notes")
        evaluation_bias_review = check_for_bias(
            self.client, self.config.openai_model, "evaluator notes", evaluation.notes
        )

        logger.info("Stage 5/5: final recommendation")
        final = recommend(self.client, self.config.openai_model, review, evaluation)

        return {
            "resume_review": review,
            "interview_questions": questions,
            "questions_bias_review": questions_bias_review,
            "evaluation": evaluation,
            "evaluation_bias_review": evaluation_bias_review,
            "final_recommendation": final,
        }
