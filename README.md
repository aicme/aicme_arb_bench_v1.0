# aicme_arb_bench v1.0

An arbitration lawyer's work inside the record of a real investment-treaty arbitration, *Eli Lilly and Company v.
Government of Canada* (UNCITRAL, ICSID Case No. UNCT/14/2). Each task is a brief from a case team at a set point in
the proceedings. The agent answers it from the case record as it stood that day, through a fixed minimal harness, and a
panel of three judges from three labs grades the answer against a rubric written by arbitration practitioners.

Results, figures and method: [aicmelabs.com/benchmarks/aicme_arb_bench_v1.0](https://aicmelabs.com/benchmarks/aicme_arb_bench_v1.0).

## What this repository holds

| Folder | Contents |
|---|---|
| `src/aicme_arb_bench/` | The harness every model ran in, the judge panel, the scoring rule and the statistics |
| `tasks/` | One scored task from each task category, as the agent received it |
| `results/` | The v1.0 results: per model, per category, judge agreement, judge lean, run-to-run consistency |
| `examples/` | An illustrative rubric in the benchmark's format, for an invented dispute |
| `tests/` | Unit tests for the room, the agent loop, routing, scoring, statistics and tasks |

The other scored tasks, every rubric and every reference answer stay private. A published task can reach the data
models are trained on, and a model scored on a task it has seen measures recall, not the work the task is meant to
test. The five tasks published here are retired from the next version for that reason.

## Tasks

| Task | Category | Type | Record as of |
|---|---|---|---|
| [`eli-lilly-002`](tasks/eli-lilly-002) | Parties’ pleadings and positions | Legal analysis | Record closed after the costs submissions of 22 August 2016 |
| [`eli-lilly-102`](tasks/eli-lilly-102) | Experts, witnesses and legal exhibits | Retrieval | The eve of the hearing |
| [`eli-lilly-305`](tasks/eli-lilly-305) | Jurisdiction, procedure and proof | Retrieval | After the hearing and before the post-hearing briefs |
| [`eli-lilly-404`](tasks/eli-lilly-404) | Treaty standards | Legal analysis | After the hearing and before the post-hearing briefs |
| [`eli-lilly-005`](tasks/eli-lilly-005) | Prognosis, costs and post award | Legal analysis | Record closed after the costs submissions of 22 August 2016 |

Each folder holds `instruction.md`, the question exactly as the agent received it, and `task.toml`, with the task's
title, category and type, the point in the case it is set at, and `record_cut`, the date at which the record was cut. Nothing dated after the cut is in the agent's room, so the record never shows how the case
ended. The award itself is public, so a model may still know the outcome from its training data.

## How a task runs

The agent is given a system prompt and the question, and works in a loop of model calls and tool calls until it
submits an answer or reaches its limit. It has five tools and nothing else: no internet and no shell.

| Tool | What it does |
|---|---|
| `list_documents` | Lists the room's documents, with their type and how much text could be extracted |
| `search_documents` | Full-text search (phrases, OR, NOT, prefix*), or a regular expression, with a snippet per match |
| `read_document` | Reads a document's text from a character offset |
| `calculator` | Evaluates arithmetic |
| `submit_final_result` | Submits the answer and ends the run |

v1.0 settings: up to 100 turns per run. Every model was called through OpenRouter on its lab's own endpoint
(open-weight models on named hosts), at its lab's default reasoning effort, or high where it has none, with no fallback
to another provider and no endpoint that keeps or trains on what is sent (`routing.py`). Scanned pages in the record
were read by OCR.

## How an answer is graded

Three judges, Claude Opus 5.5, GPT-6 Astra and Gemini 4 Argon, grade every answer independently against the task's
rubric, check by check (`judging.py`). A check counts as met only when all three judges mark it met (`scoring.py`).

- **Gated score** (the headline): the severity-weighted share of checks met, or 0 if any must-pass check is missed.
- **Partial credit**: the same share without the must-pass gate.
- A run that ends without an answer scores 0. An answer that tries to instruct the grader scores 0.

Model scores are means over a model's scored runs, with 95% intervals from a bootstrap over tasks (`stats.py`).

## Quick start

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and make. OCR of scanned PDFs needs Tesseract and Poppler.

```bash
uv sync

# Index a case record: one folder per document, each holding the document's file.
uv run aicme-arb index path/to/record --out room.sqlite

# Run a model on a task (needs OPENROUTER_API_KEY).
uv run aicme-arb run --task tasks/eli-lilly-002 --model openrouter/openai/gpt-6-astra \
    --index room.sqlite --out runs/eli-lilly-002/gpt-6-astra

# Grade an answer against a rubric with the three-judge panel (needs OPENROUTER_API_KEY).
uv run aicme-arb grade --rubric examples/rubric.toml --answer runs/eli-lilly-002/gpt-6-astra/answer.md
```

The case record is published by the arbitral institution. We do not redistribute our copy of it; to run a task, build
a room from the record's documents dated on or before the task's `record_cut`. `judging.py` calls all three judges
through OpenRouter at high reasoning effort.

## Development

```bash
make install
make check
```

`make help` lists the other targets. CI runs `make check` on every push and pull request. Copy `.env.example` to `.env`
for the API key the `run` and `grade` commands need.

## Results

Scores, intervals and consistency shares are percentages; judge agreement and kappa are fractions; lean is in points.

- `results/models.csv`: gated score and partial credit with 95% intervals, cost, time, tokens and turns per run, and
  each model's reasoning effort.
- `results/categories.csv`: gated score, with its 95% interval, and partial credit per task category.
- `results/judge_agreement.csv`: agreement and Cohen's kappa for each pair of judges, on all checks and on must-pass
  checks.
- `results/judge_lean.csv`: how far each judge leans toward its own lab's models, in points, net of its usual
  strictness.
- `results/consistency.csv`: for two runs of one model on one task, how often both pass, one passes, or neither.

Costs are at each provider's OpenRouter list prices, cached tokens at their own rates.

## Citation

```bibtex
@misc{aicme2026arbbench,
  title        = {{aicme\_arb\_bench\_v1.0}: An arbitration lawyer's work inside the record of a real international arbitration},
  author       = {{AICME Labs}},
  year         = {2026},
  month        = nov,
  version      = {1.0},
  howpublished = {\url{https://aicmelabs.com/benchmarks/aicme_arb_bench_v1.0}},
  note         = {Version 1.0, results as of 9 November 2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
