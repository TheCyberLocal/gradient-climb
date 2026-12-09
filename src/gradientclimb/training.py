"""Bounded, cold-start cross-entropy search with recorded resource costs."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import psutil

from .evaluation import evaluate, summarize
from .policy import LinearPolicy
from .simulation import FEATURE_NAMES, SIMULATOR_VERSION, VectorHillEnv


def _population_scores(
    candidates: np.ndarray, seeds: list[int], terrain: str, deadline: float, max_steps: int
) -> tuple[np.ndarray | None, int, int]:
    count = len(candidates)
    env = VectorHillEnv(num_envs=count * len(seeds), terrain=terrain, max_steps=max_steps)
    observations, _ = env.reset(seeds * count)
    weights = np.repeat(candidates, len(seeds), axis=0)
    scores = np.zeros(count * len(seeds))
    finished = np.zeros(len(scores), dtype=bool)
    interactions = episodes = 0
    for _ in range(max_steps):
        if time.monotonic() >= deadline:
            return None, interactions, episodes
        frame = observations[:, -len(FEATURE_NAMES) :]
        actions = np.einsum("ni,nij->nj", frame, weights[:, :-1]) + weights[:, -1]
        observations, _, _, _, info = env.step(actions.argmax(axis=1))
        interactions += len(scores)
        for episode in info["episodes"]:
            index = episode["env_index"]
            if not finished[index]:
                finished[index] = True
                scores[index] = episode["score"]
                episodes += 1
        if finished.all():
            return scores.reshape(count, len(seeds)).mean(axis=1), interactions, episodes
    raise RuntimeError("Training courses did not terminate")


def train(
    output_dir: Path,
    *,
    seed: int,
    seconds: float,
    max_generations: int,
    population: int = 20,
    train_seeds: tuple[int, ...] = (101, 202),
    validation_seeds: tuple[int, ...] = (30001, 30002, 30003, 30004, 30005, 30006),
    terrain: str = "rolling",
    max_steps: int = 1000,
) -> dict:
    """Run one independent search; select checkpoints only on validation seeds."""
    if seconds <= 0 or max_generations < 1 or population < 6:
        raise ValueError("Invalid bounded training protocol")
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    process = psutil.Process()
    cpu_start = process.cpu_times()
    start = time.monotonic()
    deadline = start + seconds
    mean = np.zeros((len(FEATURE_NAMES) + 1, 4), dtype=np.float32)
    std = np.full_like(mean, 0.45)
    champion = LinearPolicy(mean.copy())
    best_validation = float("-inf")
    interactions = episodes = 0
    peak_rss = process.memory_info().rss
    curve = []
    for generation in range(1, max_generations + 1):
        if time.monotonic() >= deadline:
            break
        candidates = mean + rng.normal(size=(population, *mean.shape)).astype(np.float32) * std
        candidates[0] = champion.weights
        candidates[1] = mean
        # Training seeds vary by independent run but remain common across candidates.
        course_seeds = [seed * 10000 + value for value in train_seeds]
        scores, used, completed = _population_scores(
            candidates, course_seeds, terrain, deadline, max_steps
        )
        interactions += used
        episodes += completed
        peak_rss = max(peak_rss, process.memory_info().rss)
        if scores is None:
            break
        elite = np.argsort(scores)[-max(2, population // 5) :]
        mean = (0.35 * mean + 0.65 * candidates[elite].mean(axis=0)).astype(np.float32)
        std = np.maximum(0.035, 0.35 * std + 0.65 * candidates[elite].std(axis=0))
        candidate = LinearPolicy(candidates[int(scores.argmax())])
        # This offline validation is part of model selection, never final qualification.
        if time.monotonic() >= deadline:
            break
        validation = evaluate(candidate, validation_seeds, terrain, max_steps)
        validation_summary = summarize(validation)
        if validation_summary["mean_score"] > best_validation:
            best_validation = validation_summary["mean_score"]
            champion = candidate
            champion.save(output_dir / "selected.json")
        curve.append(
            {
                "generation": generation,
                "wall_seconds": round(time.monotonic() - start, 3),
                "training_interactions": interactions,
                "training_episodes": episodes,
                "population_mean_score": round(float(scores.mean()), 3),
                "population_best_score": round(float(scores.max()), 3),
                "validation_mean_score": validation_summary["mean_score"],
                "validation_completion_rate": validation_summary["completion_rate"],
                "selected_mean_score": best_validation,
            }
        )
        (output_dir / "curve.json").write_text(json.dumps(curve, indent=2) + "\n")
    elapsed = time.monotonic() - start
    cpu_end = process.cpu_times()
    if not curve:
        champion.save(output_dir / "selected.json")
    result = {
        "seed": seed,
        "simulator_version": SIMULATOR_VERSION,
        "config": {
            "algorithm": "linear_cem",
            "seconds": seconds,
            "max_generations": max_generations,
            "population": population,
            "train_seeds": [seed * 10000 + value for value in train_seeds],
            "validation_seeds": list(validation_seeds),
            "terrain": terrain,
            "max_steps": max_steps,
        },
        "wall_seconds": round(elapsed, 3),
        "cpu_seconds": round(
            (cpu_end.user + cpu_end.system) - (cpu_start.user + cpu_start.system), 3
        ),
        "peak_process_rss_bytes": peak_rss,
        "training_interactions": interactions,
        "training_episodes": episodes,
        "completed_generations": len(curve),
        "curve": curve,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_logical": os.cpu_count(),
            "numpy": np.__version__,
            "psutil": psutil.__version__,
        },
    }
    (output_dir / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
