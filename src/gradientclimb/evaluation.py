"""Independent seeded evaluation and descriptive statistics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .simulation import VectorHillEnv


def evaluate(policy, seeds: Sequence[int], terrain: str, max_steps: int = 1000) -> list[dict]:
    if not seeds:
        raise ValueError("At least one seed is required")
    env = VectorHillEnv(num_envs=len(seeds), terrain=terrain, max_steps=max_steps)
    observations, _ = env.reset(list(seeds))
    records: dict[int, dict] = {}
    for _ in range(max_steps):
        observations, _, _, _, info = env.step(policy.act(observations))
        for episode in info["episodes"]:
            index = episode["env_index"]
            if index not in records:
                records[index] = {"seed": int(seeds[index]), "terrain": terrain, **episode}
        if len(records) == len(seeds):
            break
    if len(records) != len(seeds):
        raise RuntimeError("Evaluation did not terminate every course")
    return [records[index] for index in range(len(seeds))]


def summarize(rows: list[dict]) -> dict:
    scores = np.asarray([row["score"] for row in rows])
    distances = np.asarray([row["distance"] for row in rows])
    return {
        "n": len(rows),
        "mean_score": round(float(scores.mean()), 3),
        "median_score": round(float(np.median(scores)), 3),
        "score_sd": round(float(scores.std(ddof=1)) if len(scores) > 1 else 0.0, 3),
        "mean_distance": round(float(distances.mean()), 3),
        "median_distance": round(float(np.median(distances)), 3),
        "completion_rate": round(sum(row["success"] for row in rows) / len(rows), 3),
        "mean_completion_seconds": round(
            float(np.mean([row["seconds"] for row in rows if row["success"]])), 3
        )
        if any(row["success"] for row in rows)
        else None,
    }
