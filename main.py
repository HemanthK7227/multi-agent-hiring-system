"""CLI runner for the Multi-Agent Hiring System.

Since this pipeline stops to generate interview questions before an
interview happens, this demo runs it end-to-end using a sample transcript.
Swap sample_data/ for your own resume/JD/transcript, or pass paths via CLI flags.
"""
import argparse
import logging
import sys

from dotenv import load_dotenv
from rich.console import Console

from src.config import Config, ConfigError
from src.logging_config import setup_logging
from src.orchestrator import HiringPipeline

console = Console()

SAMPLE_TRANSCRIPT = """
Q: Tell me about the microservices migration you led.
A: We broke the monolith into 6 services around domain boundaries -
   payments, users, notifications, etc. Biggest challenge was data
   consistency across services; we used event sourcing for that.
Q: How do you approach mentoring junior engineers?
A: Weekly 1:1s, pairing on hard problems, and I try to let them own small
   features end-to-end rather than just reviewing their PRs.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-Agent Hiring System")
    parser.add_argument("--resume", default="sample_data/resume.txt", help="Path to resume text file")
    parser.add_argument("--job-description", default="sample_data/job_description.txt",
                         help="Path to job description text file")
    parser.add_argument("--transcript", default=None,
                         help="Path to interview transcript text file (uses a sample transcript if omitted)")
    parser.add_argument("--quiet", action="store_true", help="Suppress info-level logging")
    return parser.parse_args()


def read_file(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        console.print(f"[bold red]File not found:[/bold red] {path}")
        sys.exit(1)


def main() -> int:
    load_dotenv()
    args = parse_args()
    setup_logging(level=logging.WARNING if args.quiet else logging.INFO)

    try:
        config = Config.load()
    except ConfigError as exc:
        console.print(f"[bold red]Configuration error:[/bold red] {exc}")
        return 1

    resume_text = read_file(args.resume)
    job_description = read_file(args.job_description)
    transcript = read_file(args.transcript) if args.transcript else SAMPLE_TRANSCRIPT

    pipeline = HiringPipeline(config)

    try:
        result = pipeline.run(resume_text, job_description, transcript)
    except Exception as exc:  # noqa: BLE001 — intentional: outermost pipeline
        # boundary, surfaces any of the 4 agents' failures cleanly rather than a traceback
        console.print(f"[bold red]Pipeline error:[/bold red] {exc}")
        return 1

    console.print("[bold cyan]Resume Review[/bold cyan]")
    console.print(result["resume_review"].model_dump_json(indent=2))

    console.print("\n[bold cyan]Interview Questions[/bold cyan]")
    console.print(result["interview_questions"].model_dump_json(indent=2))

    console.print("\n[bold cyan]Bias Review — Interview Questions[/bold cyan]")
    console.print(result["questions_bias_review"].model_dump_json(indent=2))

    console.print("\n[bold cyan]Evaluation[/bold cyan]")
    console.print(result["evaluation"].model_dump_json(indent=2))

    console.print("\n[bold cyan]Bias Review — Evaluator Notes[/bold cyan]")
    console.print(result["evaluation_bias_review"].model_dump_json(indent=2))

    console.print("\n[bold green]Final Recommendation[/bold green]")
    console.print(result["final_recommendation"].model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
