# Article Rectification Solution

## Goal

The project corrects factual errors in AI-generated articles by comparing each
draft with its mapped source article. It aims to change only unsupported or
contradicted facts and preserve the rest of the draft.

## LLM configuration

The rectifier uses LiteLLM with the provider configured in `.env`:

```dotenv
LLM_API_KEY=your-provider-api-key
LLM_API_BASE=https://recllm.brahmastra.tech/
LLM_MODEL_NAME=openai/gpt-oss-120b
LLM_REASONING_EFFORT=medium
```

Keep the real API key in `.env`; do not commit or paste it into source files.
These settings use the assignment's LiteLLM proxy. To use another provider,
change the API base and model identifier to match that provider's API key.

## Processing flow

1. `rectifier.py` loads article paths from `article_mapping.json`.
2. `rectification_system.py` checks the draft section by section against the
   source and requests minimal, evidence-backed patch data while retaining
   original line positions.
3. `patch_engine.py` checks the response schema, exact source evidence, target
   spans, and replacement wording against the source. It applies accepted
   patches without rewriting unrelated article text. Dataset annotation blocks
   are removed before prompting and before saving.
4. A separate critic pass rejects unsupported, stylistic, or unnecessarily
   broad edits. A whole sentence may be replaced when it is substantially
   false; accurate neighboring sentences are preserved. A critic failure is
   reported and the source-validated pass-one edits are retained.
5. Successful results are saved under `rectified_articles/`. If an article
   fails, batch processing reports the failure and saves its original AI text
   as a fallback. The command succeeds when every output file was written and
   exits non-zero only if a required output cannot be saved. Reads and writes
   preserve source line endings.

## Setup and commands

Install the declared dependencies and configure `.env`:

```powershell
python -m pip install -r requirements.txt
python budget_checker.py
python rectifier.py test --count 5
python rectifier.py rectify-all
```

Batch processing uses up to three workers. The submission command must finish
with 104 output files and a zero exit status. Review reported failures and
fallback files rather than treating a complete output directory alone as proof
that all articles were rectified.

Submit `env.example`, not `.env`. Exclude `venv/`, `__pycache__/`,
`usage.sqlite3`, and `.git/` from any submission archive.

`budget_checker.py` queries the assignment proxy's account budget. With another
provider, it reports successful calls recorded locally in `usage.sqlite3` and
an estimated cost when LiteLLM has pricing metadata; that estimate is not the
provider's account-wide balance.

## Evaluation

The ten provided reference articles are useful for iterative checks. The
evaluation helper's default command, `python evaluate.py`, reads saved outputs
without calling the model. Use `python evaluate.py --run-model` to regenerate
and overwrite those outputs before scoring. The reported word-span precision
and recall are approximate position-overlap metrics, not semantic judgments
about whether the same fact was corrected. Inspect diffs and source evidence
alongside the scores. Local copies in `reference_articles/` are evaluation
fixtures and are intentionally excluded from Git and submission packages.

## Main files

- `rectifier.py`: command-line interface, article mapping, and batch handling.
- `rectification_system.py`: LLM prompts, API calls, critic review, and usage
  recording.
- `patch_engine.py`: response validation and deterministic text patching.
- `evaluate.py`: comparison with reference articles.
- `usage_tracker.py` and `budget_checker.py`: local token and estimated-cost
  tracking.
