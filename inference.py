from __future__ import annotations

import json
import os
import re
import sys
from typing import Any
from urllib import error, request

from openai import OpenAI


ENV_NAME = "pr-review-env"
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://127.0.0.1:7860")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN", "")
MAX_STEPS = 8


SYSTEM_PROMPT = """You are a senior code review triage agent.
Return ONLY valid JSON with this exact schema:
{
  "decision": "approve|request_changes|close",
  "labels": ["bug|security|enhancement|documentation|breaking-change|needs-tests|trivial|urgent"],
  "priority": "low|medium|high|critical",
  "review_summary": "1-3 sentence review summary"
}
No markdown, no extra keys.
Few-shot valid response example:
{"decision":"request_changes","labels":["security","breaking-change"],"priority":"critical","review_summary":"The middleware removes token expiry checks, which can allow stale sessions. Please restore expiry enforcement and add a regression test for expired tokens."}
"""


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_\-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _http_post(path: str, payload: dict[str, Any], session_id: str | None = None) -> tuple[dict[str, Any], str | None]:
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        f"{ENV_BASE_URL}{path}",
        method="POST",
        data=body,
        headers={"Content-Type": "application/json", **({"session_id": session_id} if session_id else {})},
    )
    with request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        sid = resp.headers.get("session_id")
    return data, sid


def _format_observation(observation: dict[str, Any]) -> str:
    comments = "\n".join(f"- {c}" for c in observation.get("comments", []))
    files_changed = "\n".join(f"- {f}" for f in observation.get("files_changed", []))
    return (
        f"PR ID: {observation.get('pr_id')}\n"
        f"Task: {observation.get('task_name')}\n"
        f"Title: {observation.get('title')}\n"
        f"Description:\n{observation.get('description')}\n\n"
        f"Author: {observation.get('author')}\n"
        f"Base Branch: {observation.get('base_branch')}\n"
        f"Files Changed:\n{files_changed}\n\n"
        f"Diff:\n{observation.get('diff')}\n\n"
        f"Reviewer Comments:\n{comments}\n\n"
        f"Additions: {observation.get('additions')}\n"
        f"Deletions: {observation.get('deletions')}\n"
        f"Step: {observation.get('current_step')} / {observation.get('max_steps')}"
    )


def _llm_action(client: OpenAI, observation: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    prompt = (
        "Review this pull request and output the triage action in JSON only.\n\n"
        + _format_observation(observation)
    )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
        )
        content = response.choices[0].message.content or ""
    except Exception as exc:
        return None, f"llm_error:{exc}"

    cleaned = _strip_code_fences(content)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error:{exc.msg}"

    required_keys = {"decision", "labels", "priority", "review_summary"}
    if set(parsed.keys()) != required_keys:
        return None, "schema_error:invalid_keys"

    return parsed, ""


def _format_action(action: dict[str, Any] | None) -> str:
    if action is None:
        return "null"
    return json.dumps(action, separators=(",", ":"), ensure_ascii=True)


def run_task(client: OpenAI, task: str) -> None:
    print(f"[START] task={task} env={ENV_NAME} model={MODEL_NAME}")
    try:
        observation, session_id = _http_post("/reset", {"task": task})
    except error.URLError as exc:
        print(f"[END] success=false steps=0 score=<0.00> rewards=error:{exc}")
        return

    rewards: list[float] = []
    done = False
    executed_steps = 0

    for step in range(1, MAX_STEPS + 1):
        action, parse_error = _llm_action(client, observation)

        if action is None:
            print(f"[STEP] step={step} action=\"null\" reward=<0.00> done=false error={parse_error}")
            executed_steps += 1
            rewards.append(0.0)
            continue

        try:
            step_result, _ = _http_post("/step", action, session_id=session_id)
        except error.URLError as exc:
            print(
                f"[STEP] step={step} action={_format_action(action)} reward=<0.00> "
                f"done=false error=env_error:{exc}"
            )
            executed_steps += 1
            rewards.append(0.0)
            continue

        reward_value = float(step_result.get("reward", 0.0))
        done = bool(step_result.get("done", False))
        err = ""
        print(
            f"[STEP] step={step} action={_format_action(action)} reward=<{reward_value:.2f}> "
            f"done={str(done).lower()} error={err}"
        )

        executed_steps += 1
        rewards.append(reward_value)
        observation = step_result.get("observation", observation)

        if done:
            break

    score = sum(rewards) / len(rewards) if rewards else 0.0
    rewards_serialized = ",".join(f"{value:.2f}" for value in rewards)
    print(
        f"[END] success={str(done).lower()} steps={executed_steps} "
        f"score=<{score:.2f}> rewards={rewards_serialized}"
    )


def main() -> int:
    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
    for task in ("easy", "medium", "hard"):
        run_task(client, task)
    return 0


if __name__ == "__main__":
    sys.exit(main())
