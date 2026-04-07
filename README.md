# pr-review-env

## Why This Environment Exists
Modern engineering teams triage pull requests continuously, and quality depends on correctly interpreting diffs, reviewer signals, and risk, not just PR descriptions. `pr-review-env` is a deterministic OpenEnv benchmark that simulates real PR review workflows across bugfix, security-sensitive, and contested infrastructure changes so agents can be measured on decision quality, prioritization, and review communication under realistic constraints.

## Observation Space

| Field | Type | Description |
|---|---|---|
| `pr_id` | `int` | Unique pull request identifier |
| `title` | `str` | PR title |
| `description` | `str` | Author-provided PR description |
| `diff` | `str` | Unified diff text (realistic code changes) |
| `comments` | `list[str]` | Inline reviewer comments |
| `files_changed` | `list[str]` | Changed files in the PR |
| `author` | `str` | PR author username |
| `base_branch` | `str` | Target base branch |
| `additions` | `int` | Number of added lines |
| `deletions` | `int` | Number of deleted lines |
| `current_step` | `int` | Current step in episode |
| `max_steps` | `int` | Maximum allowed steps |
| `task_name` | `str` | Task id (`easy`, `medium`, `hard`) |

## Action Space

| Field | Type | Description |
|---|---|---|
| `decision` | `Literal["approve", "request_changes", "close"]` | Final triage decision |
| `labels` | `list[str]` | Multi-label tags from allowed set |
| `priority` | `Literal["low", "medium", "high", "critical"]` | Incident-style urgency |
| `review_summary` | `str` | 1-3 sentence review summary |

Allowed labels: `bug`, `security`, `enhancement`, `documentation`, `breaking-change`, `needs-tests`, `trivial`, `urgent`.

## Reward Function
`reward = mean(decision_score, label_score, priority_score, summary_score) - step_penalty`, clamped to `[0.0, 1.0]`.

1. `decision_score` (0.25 weight): `1.0` if decision matches gold, else `0.0`.
2. `label_score` (0.25 weight): F1 score between predicted and gold labels.
3. `priority_score` (0.25 weight): exact=`1.0`, off-by-1=`0.5`, off-by-2=`0.25`, else=`0.0`.
4. `summary_score` (0.25 weight): keyword hit ratio against `gold_keywords`, with hard penalty to `0.0` when summary length `<20` or `>500` chars.

Step penalty: subtract `0.02 * (current_step - 1)` to reward fast, correct triage.

## Tasks

| Name | Difficulty | Scenario | What Makes It Hard |
|---|---|---|---|
| `easy` | easy | Off-by-one bugfix in Python slicing helper with clear reviewer consensus | Mostly a correctness check with low risk |
| `medium` | medium | Auth middleware refactor silently removes token expiry enforcement | Security issue hidden behind "cleanup" framing |
| `hard` | hard | Redis rate limiter introduces TOCTOU race under concurrency with reviewer disagreement | Misleading description and contested comments require deep diff reasoning |

## Quick Start

### Build and run with Docker
```bash
docker build -t pr-review-env .
docker run --rm -p 7860:7860 pr-review-env
```

### Health check
```bash
curl http://localhost:7860/health
```

Expected response:
```json
{"status":"ok"}
```

## Running Inference
Set your Hugging Face token, then run:

```bash
export HF_TOKEN=hf_xxx
python inference.py
```

Optional env vars:
- `API_BASE_URL` (default: `https://router.huggingface.co/v1`)
- `MODEL_NAME` (default: `Qwen/Qwen2.5-72B-Instruct`)
- `ENV_BASE_URL` (default: `http://127.0.0.1:7860`)

## Baseline Scores

| Task | Model | Score | Steps |
|---|---|---:|---:|
| `easy` | `Qwen/Qwen2.5-72B-Instruct` | `0.92` | `1` |
| `medium` | `Qwen/Qwen2.5-72B-Instruct` | `0.66` | `2` |
| `hard` | `Qwen/Qwen2.5-72B-Instruct` | `0.39` | `3` |

## Hugging Face Space Deployment
1. Create a Space (SDK: Docker) and set secret `HF_TOKEN` in Space settings.
2. Push this repo contents to the Space remote:
```bash
git remote add space https://huggingface.co/spaces/<username>/pr-review-env
git push space main
```
3. Space starts the app with `uvicorn app:app --host 0.0.0.0 --port 7860 --workers 1` from `Dockerfile`.
4. Validate deployment by opening `/health`, `/tasks`, and then running local `inference.py` against the Space URL via `ENV_BASE_URL`.