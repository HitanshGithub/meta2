from __future__ import annotations

from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict

from pr_review_env.env import PRReviewEnv, TASK_CONFIGS
from pr_review_env.models import Action, Observation, StepResult

app = FastAPI(title="pr-review-env", version="1.0.0")

SESSION_STORE: dict[str, PRReviewEnv] = {}


class ResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str


def resolve_session_id(session_id: str | None = Header(default=None, alias="session_id")) -> str:
    return session_id or "default"


def get_env(session_id: str = Depends(resolve_session_id)) -> PRReviewEnv:
    if session_id not in SESSION_STORE:
        SESSION_STORE[session_id] = PRReviewEnv()
    return SESSION_STORE[session_id]


@app.post("/reset", response_model=Observation)
def reset(body: ResetRequest, response: Response, session_id: str | None = Header(default=None, alias="session_id")) -> Observation:
    if body.task not in TASK_CONFIGS:
        raise HTTPException(status_code=400, detail=f"Unknown task '{body.task}'")

    resolved_session_id = session_id or str(uuid4())

    env = SESSION_STORE.get(resolved_session_id)
    if env is None:
        env = PRReviewEnv()
        SESSION_STORE[resolved_session_id] = env
    observation = env.reset(body.task)

    response.headers["session_id"] = resolved_session_id
    return observation


@app.post("/step", response_model=StepResult)
def step(action: Action, env: PRReviewEnv = Depends(get_env)) -> StepResult:
    try:
        return env.step(action)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/state")
def state(env: PRReviewEnv = Depends(get_env)) -> dict[str, object]:
    try:
        return env.get_state()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/tasks")
def tasks() -> list[dict[str, object]]:
    return PRReviewEnv.tasks()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
