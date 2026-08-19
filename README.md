# 🤝 Multi-Agent Hiring System

Four specialized agents that pass structured output to one another to take
a candidate from resume to final recommendation — inspired by
[AI Recruitment Agent](https://github.com/Ancastal/AI-Recruitment-Agent) and
the recruitment example in [Awesome LLM Apps](https://github.com/Shubhamsaboo/awesome-llm-apps).

## How it works

```
resume + job description
   → Agent 1: Resume Reviewer      → ResumeReview (fit score, strengths, gaps)
   → Agent 2: Interview Generator  → InterviewQuestions (targets the gaps)
   → Agent 3: Bias Checker         → BiasReview (flags biased/inappropriate questions)
   → Agent 4: Evaluator            → Evaluation (scores an interview transcript)
   → Agent 5: Bias Checker (again) → BiasReview (flags biased evaluator notes)
   → Agent 6: Recommender          → FinalRecommendation (advance/reject/hold)
```

Note the bias checker (`src/agents/bias_checker.py`) runs **twice** — once
over the generated interview questions, once over the evaluator's notes —
since bias can creep in at either the question-writing stage or the
scoring stage.

Each agent has **one job** and communicates through a typed **pydantic
schema** (`src/schemas.py`) rather than free-text — this is what makes the
pipeline reliable: Agent 2 can't misinterpret Agent 1's output because it's
validated JSON, not a paragraph it has to re-parse. The bias checker's
`BiasReview` schema forces a boolean `flagged` field plus a list of specific
concerns, rather than a vague paragraph a downstream reader might skim past.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# fill in OPENAI_API_KEY
```

## Usage

```bash
python main.py
```

Uses the sample resume/job description/transcript in `sample_data/` by
default — replace those files with real candidate data to use it for
actual screening.

## Project structure

```
multi-agent-hiring-system/
├── main.py                        # runs the full pipeline
├── sample_data/                   # example resume, JD, transcript
├── src/
│   ├── schemas.py                  # shared pydantic contracts between agents
│   ├── orchestrator.py             # runs the agents in sequence
│   └── agents/
│       ├── resume_reviewer.py       # Agent 1
│       ├── interview_generator.py   # Agent 2
│       ├── bias_checker.py           # Agents 3 & 5 (questions + notes)
│       ├── evaluator.py              # Agent 4
│       └── recommender.py            # Agent 6
├── requirements.txt
└── .env.example
```

## Extending this project

- Replace the sequential orchestrator with **LangGraph** for conditional
  routing (e.g. skip straight to "reject" if `fit_score < 40`, or loop back
  to Agent 2 for a second interview round if `evaluation` is borderline).
- Wire `BiasReview.flagged` into the orchestrator's control flow — right
  now flagged reviews are surfaced but don't block the pipeline; you could
  halt and require human sign-off before Agent 6 runs when either bias
  check comes back flagged.
- Swap `sample_data/` for a real ATS integration (Greenhouse/Lever API) so
  resumes flow in automatically.

## Skills demonstrated
Multi-agent systems · structured agent-to-agent communication · workflow design · pipeline orchestration · fairness/bias review
