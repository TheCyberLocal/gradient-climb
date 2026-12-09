"""Local playable browser demonstration backed by the authoritative simulator."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .policy import LinearPolicy
from .simulation import VectorHillEnv

PACKAGE = Path(__file__).parent
DEFAULT_MODEL = PACKAGE / "models" / "final.json"
WEB = PACKAGE / "web"
CHALLENGES = {
    "sunrise": {"name": "Sunrise Run", "terrain": "rolling", "seed": 40001, "difficulty": "Easy"},
    "ridge": {"name": "Broken Ridge", "terrain": "rough", "seed": 40002, "difficulty": "Medium"},
    "summit": {"name": "Summit Trial", "terrain": "alpine", "seed": 40003, "difficulty": "Hard"},
}


@dataclass
class Session:
    env: VectorHillEnv
    course_id: str
    result: dict | None = None


class StartRequest(BaseModel):
    course_id: str


class StepRequest(BaseModel):
    session_id: str
    action: int = Field(ge=0, le=3)


def _replay(policy: LinearPolicy, challenge: dict) -> dict:
    env = VectorHillEnv(
        num_envs=1, seed=challenge["seed"], terrain=challenge["terrain"], auto_reset=False
    )
    observations, _ = env.reset(challenge["seed"])
    frames = [env.state(samples=72)]
    result = None
    for index in range(env.max_steps):
        action = int(policy.act(observations)[0])
        observations, _, _, _, info = env.step(np.array([action]))
        if index % 3 == 2 or info["episodes"]:
            frames.append(env.state(samples=72))
        if info["episodes"]:
            result = info["episodes"][0]
            break
    if result is None:
        raise RuntimeError("Model replay failed to terminate")
    return {"frames": frames, "result": result}


def create_app(model_path: Path | None = None) -> FastAPI:
    model_path = model_path or DEFAULT_MODEL
    policy = LinearPolicy.load(model_path)
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    app = FastAPI(title="GradientClimb", version="1.0.0")
    sessions: dict[str, Session] = {}
    replay_cache: dict[str, dict] = {}

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    @app.get("/style.css")
    def style():
        return FileResponse(WEB / "style.css", media_type="text/css")

    @app.get("/app.js")
    def script():
        return FileResponse(WEB / "app.js", media_type="text/javascript")

    @app.get("/research")
    def research():
        return FileResponse(WEB / "research.html")

    @app.get("/api/challenges")
    def challenges():
        return {"courses": CHALLENGES, "model_sha256": model_sha}

    @app.post("/api/start")
    def start(request: StartRequest):
        if request.course_id not in CHALLENGES:
            raise HTTPException(404, "Unknown course")
        challenge = CHALLENGES[request.course_id]
        if request.course_id not in replay_cache:
            replay_cache[request.course_id] = _replay(policy, challenge)
        env = VectorHillEnv(
            num_envs=1, seed=challenge["seed"], terrain=challenge["terrain"], auto_reset=False
        )
        env.reset(challenge["seed"])
        session_id = str(uuid.uuid4())
        if len(sessions) >= 32:
            sessions.pop(next(iter(sessions)))
        sessions[session_id] = Session(env, request.course_id)
        return {
            "session_id": session_id,
            "course": challenge,
            "human": env.state(samples=72),
            "model": replay_cache[request.course_id],
            "model_sha256": model_sha,
            "information_note": (
                "The model receives exact numerical motion, contact, fuel, and terrain samples "
                "up to 16 m ahead. People see rendered terrain and a speed/fuel display."
            ),
        }

    @app.post("/api/step")
    def step(request: StepRequest):
        session = sessions.get(request.session_id)
        if session is None:
            raise HTTPException(404, "Session expired; start again")
        if session.result is None:
            _, _, _, _, info = session.env.step(np.array([request.action]))
            if info["episodes"]:
                session.result = info["episodes"][0]
        return {"human": session.env.state(samples=72), "result": session.result}

    return app
