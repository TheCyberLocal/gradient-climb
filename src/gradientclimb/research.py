"""Freeze qualification evidence and reconstruct the project-level research report."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
import shutil
from pathlib import Path

import numpy as np

from .demo import DEFAULT_MODEL, WEB
from .evaluation import evaluate, summarize
from .policy import AlwaysGasPolicy, LinearPolicy, RandomPolicy, SpeedGovernorPolicy
from .simulation import SIMULATOR_VERSION

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "research" / "evidence"
TERRAINS = {"rolling": 50000, "rough": 60000, "alpine": 70000}
CONTROLLERS = ("model", "random", "always-gas", "governor")
ORIGIN_REVISION = "f4780154b72b353b7a9859c5d46cb29f6bba43eb"


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _source_fingerprint(lock: dict) -> str:
    fingerprints = {}
    for name in lock["files"]:
        fingerprints[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    if fingerprints != lock["files"]:
        raise ValueError("Experiment source changed after the training lock")
    return hashlib.sha256(
        json.dumps(fingerprints, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _policy(name: str, model: LinearPolicy, seed: int):
    return {
        "model": lambda: model,
        "random": lambda: RandomPolicy(seed),
        "always-gas": AlwaysGasPolicy,
        "governor": SpeedGovernorPolicy,
    }[name]()


def _select(runs: list[dict]) -> dict:
    return min(runs, key=lambda run: (-run["curve"][-1]["selected_mean_score"], run["seed"]))


def _thresholds(runs: list[dict]) -> dict:
    return {
        str(run["seed"]): {
            str(threshold): next(
                (
                    {
                        "generation": row["generation"],
                        "wall_seconds": row["wall_seconds"],
                        "training_interactions": row["training_interactions"],
                    }
                    for row in run["curve"]
                    if row["selected_mean_score"] >= threshold
                ),
                None,
            )
            for threshold in (500, 1000)
        }
        for run in runs
    }


def _criteria(runs: list[dict], results: dict) -> dict:
    learning = (
        sum(
            run["curve"][-1]["selected_mean_score"] >= 500
            and run["curve"][-1]["selected_mean_score"] - run["curve"][0]["selected_mean_score"]
            >= 100
            for run in runs
        )
        >= 2
    )
    model = {terrain: results[terrain]["model"]["summary"] for terrain in TERRAINS}
    return {
        "learning": bool(learning),
        "rolling_competence": bool(
            model["rolling"]["median_distance"] >= 150
            and model["rolling"]["completion_rate"] >= 0.25
        ),
        "generalization": bool(
            model["rough"]["median_distance"] >= 100 and model["alpine"]["median_distance"] >= 75
        ),
        "baseline_advantage": bool(
            all(
                model["rolling"]["mean_score"]
                > results["rolling"][baseline]["summary"]["mean_score"]
                for baseline in CONTROLLERS
                if baseline != "model"
            )
        ),
    }


def qualify(evidence: Path = EVIDENCE, model_path: Path = DEFAULT_MODEL) -> dict:
    """Use the locked selection rule and evaluate untouched seeds exactly once."""
    record_path = evidence / "qualification.json"
    if record_path.exists():
        raise FileExistsError("Qualification already exists; preserve the original record")
    lock = _json(evidence / "source-lock.json")
    fingerprint = _source_fingerprint(lock)
    if fingerprint != lock["source_fingerprint"]:
        raise ValueError("Source fingerprint mismatch")
    runs = [_json(evidence / "final-runs" / f"seed-{seed}" / "run.json") for seed in (11, 29, 47)]
    if any(not run["curve"] for run in runs):
        raise ValueError("A final run had no complete generation")
    selected = _select(runs)
    selected_path = evidence / "final-runs" / f"seed-{selected['seed']}" / "selected.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(selected_path, model_path)
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model = LinearPolicy.load(model_path)
    results = {}
    for terrain, first_seed in TERRAINS.items():
        seeds = list(range(first_seed, first_seed + 24))
        results[terrain] = {}
        for controller in CONTROLLERS:
            rows = evaluate(_policy(controller, model, first_seed), seeds, terrain)
            results[terrain][controller] = {"rows": rows, "summary": summarize(rows)}
    criteria = _criteria(runs, results)
    final_scores = [run["curve"][-1]["selected_mean_score"] for run in runs]
    record = {
        "certification_type": "project-level research qualification; no external accreditation",
        "origin_revision": ORIGIN_REVISION,
        "source_fingerprint": fingerprint,
        "simulator_version": SIMULATOR_VERSION,
        "model": {
            "path": str(model_path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": model_sha,
            "selected_training_seed": selected["seed"],
            "selection_validation_mean_score": selected["curve"][-1]["selected_mean_score"],
        },
        "protocol": "research/protocol.md",
        "pilot": _json(evidence / "pilot" / "run.json"),
        "runs": runs,
        "run_validation_mean": round(float(np.mean(final_scores)), 3),
        "run_validation_sample_sd": round(float(np.std(final_scores, ddof=1)), 3),
        "time_to_validation_threshold": _thresholds(runs),
        "results": results,
        "criteria": criteria,
        "all_research_targets_met": all(criteria.values()),
        "human_observations": {
            "participant_count": 0,
            "attempts": 0,
            "limitation": "No controlled human study was conducted; the demo supports individual challenges.",
        },
        "limitations": [
            "One compact linear controller and one vehicle profile were studied.",
            "Training used rolling terrain; rough and alpine are distribution shifts.",
            "Wall-clock budgets can complete different generation counts on other hardware.",
            "The model receives exact simulator telemetry and 16 m terrain lookahead; humans use the render.",
            "No population-level human superiority claim is supported.",
            "Project-level certification verifies the declared protocol and evidence, not external review.",
        ],
    }
    _write(record_path, record)
    build_report(evidence)
    return record


def verify(evidence: Path = EVIDENCE, *, replay: bool = False) -> dict:
    record = _json(evidence / "qualification.json")
    lock = _json(evidence / "source-lock.json")
    if _source_fingerprint(lock) != record["source_fingerprint"]:
        raise ValueError("Source fingerprint mismatch")
    model_path = ROOT / record["model"]["path"]
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != record["model"]["sha256"]:
        raise ValueError("Frozen model checksum mismatch")
    runs = record["runs"]
    if _select(runs)["seed"] != record["model"]["selected_training_seed"]:
        raise ValueError("Selection does not match validation ranking")
    for terrain, controllers in record["results"].items():
        for controller, data in controllers.items():
            if summarize(data["rows"]) != data["summary"]:
                raise ValueError(f"Statistics mismatch: {terrain}/{controller}")
    if _criteria(runs, record["results"]) != record["criteria"]:
        raise ValueError("Declared criteria do not match raw evidence")
    if replay:
        model = LinearPolicy.load(model_path)
        for terrain, first_seed in TERRAINS.items():
            seeds = list(range(first_seed, first_seed + 24))
            for controller in CONTROLLERS:
                expected = record["results"][terrain][controller]["rows"]
                actual = evaluate(_policy(controller, model, first_seed), seeds, terrain)
                if actual != expected:
                    raise ValueError(f"Replay mismatch: {terrain}/{controller}")
    return {
        "valid": True,
        "replayed": replay,
        "model_sha256": record["model"]["sha256"],
        "criteria": record["criteria"],
    }


def _svg_curve(runs: list[dict]) -> str:
    colors = ("#c4eb78", "#ffad72", "#86c8eb")
    width, height = 850, 400
    max_x = max(row["wall_seconds"] for run in runs for row in run["curve"])
    max_y = max(1000, max(row["selected_mean_score"] for run in runs for row in run["curve"]))
    grid = "".join(
        f'<line x1="65" x2="820" y1="{340 - y * 280 / max_y:.1f}" '
        f'y2="{340 - y * 280 / max_y:.1f}" stroke="#395463"/>'
        f'<text x="12" y="{345 - y * 280 / max_y:.1f}" fill="#a9bcc5" font-size="14">{y}</text>'
        for y in (0, 500, 1000)
    )
    lines = []
    for run, color in zip(runs, colors):
        points = " ".join(
            f"{65 + row['wall_seconds'] * 755 / max_x:.1f},{340 - row['selected_mean_score'] * 280 / max_y:.1f}"
            for row in run["curve"]
        )
        lines.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" '
            f'stroke-width="4" stroke-linejoin="round"/>'
        )
    legend = "".join(
        f'<circle cx="{80 + i * 145}" cy="375" r="6" fill="{color}"/>'
        f'<text x="{95 + i * 145}" y="380" fill="#e9efe8" font-size="15">seed {run["seed"]}</text>'
        for i, (run, color) in enumerate(zip(runs, colors))
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="Validation learning curves for three independent runs">'
        f'<rect width="{width}" height="{height}" fill="#172936"/>{grid}'
        '<line x1="65" x2="820" y1="340" y2="340" stroke="#9bb3bd"/>'
        + "".join(lines)
        + legend
        + "</svg>"
    )


def _svg_performance(results: dict) -> str:
    colors = {
        "model": "#c4eb78",
        "random": "#8094a4",
        "always-gas": "#ffad72",
        "governor": "#86c8eb",
    }
    bars = []
    for row_index, (terrain, controllers) in enumerate(results.items()):
        for col_index, controller in enumerate(CONTROLLERS):
            y = 52 + row_index * 126 + col_index * 27
            distance = controllers[controller]["summary"]["median_distance"]
            bars.append(
                f'<text x="13" y="{y + 13}" fill="#dce8e3" font-size="13">'
                f"{html.escape(terrain)} / {html.escape(controller)}</text>"
                f'<rect x="210" y="{y}" width="{distance * 1.85:.1f}" height="18" '
                f'fill="{colors[controller]}" rx="4"/>'
                f'<text x="{220 + distance * 1.85:.1f}" y="{y + 14}" '
                f'fill="#dce8e3" font-size="13">{distance:.1f} m</text>'
            )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 450" '
        'role="img" aria-label="Held-out median distance by controller and terrain">'
        '<rect width="850" height="450" fill="#172936"/>' + "".join(bars) + "</svg>"
    )


def build_report(evidence: Path = EVIDENCE) -> None:
    """Regenerate figures and narrative from raw records after integrity checks."""
    record = _json(evidence / "qualification.json")
    verify(evidence)
    figures = ROOT / "research" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (figures / "learning.svg").write_text(_svg_curve(record["runs"]), encoding="utf-8")
    (figures / "performance.svg").write_text(_svg_performance(record["results"]), encoding="utf-8")
    table = []
    for terrain, controllers in record["results"].items():
        for name, data in controllers.items():
            summary = data["summary"]
            table.append(
                f"| {terrain} | {name} | {summary['median_distance']:.1f} | "
                f"{summary['completion_rate']:.0%} | {summary['mean_score']:.1f} | "
                f"{summary['score_sd']:.1f} |"
            )
    run_table = [
        f"| {run['seed']} | {run['completed_generations']} | {run['wall_seconds']:.1f} | "
        f"{run['cpu_seconds']:.1f} | {run['peak_process_rss_bytes'] / 1048576:.1f} | "
        f"{run['training_interactions']:,} | "
        f"{run['training_episodes']:,} | "
        f"{run['curve'][-1]['selected_mean_score']:.1f} |"
        for run in record["runs"]
    ]
    threshold_rows = []
    for run in record["runs"]:
        for threshold in ("500", "1000"):
            crossing = record["time_to_validation_threshold"][str(run["seed"])][threshold]
            generation = crossing["generation"] if crossing else "Not reached"
            wall = f"{crossing['wall_seconds']:.1f}" if crossing else "—"
            interactions = f"{crossing['training_interactions']:,}" if crossing else "—"
            threshold_rows.append(
                f"| {run['seed']} | {threshold} | {generation} | {wall} | {interactions} |"
            )
    criteria = [
        f"| {name.replace('_', ' ').title()} | {'PASS' if passed else 'FAIL'} |"
        for name, passed in record["criteria"].items()
    ]
    model = record["results"]["rolling"]["model"]["summary"]
    abstract = (
        "Three independent, cold-start linear controllers were trained by bounded "
        "cross-entropy search in an original terrain simulator. The selected model "
        f"reached a {model['median_distance']:.1f} m median and "
        f"{model['completion_rate']:.0%} completion on 24 held-out rolling courses. "
        "The qualification below reports both successes and failed preregistered targets. "
        "No controlled human performance sample was collected."
    )
    report = f"""# GradientClimb — final research report

## Abstract

{abstract}

## Objectives and hypotheses

We asked whether a vehicle controller could learn competent driving within a short,
measured CPU budget, whether learning progressed across independent runs, and whether
the selected model generalized beyond its rolling-terrain training distribution.
The four frozen qualification targets are in [the protocol](protocol.md).

## Independent simulator

GradientClimb uses an original two-contact spring and friction vehicle over deterministic
procedural heightfields with hills, slopes, launch lips and rock-like bumps. Actions are
coast, accelerate, brake, or both. Each action lasts 0.06 s. A course ends at 300 m,
on crash, fuel exhaustion, reversal, stall, or the 60 s time limit. The same Python
simulation runs training, qualification and human play. A finish scores at least
2,000 points; an incomplete run scores at most 1,000.

## Method and experimental conditions

One seed-7 pilot with a 20-second cap checked throughput and excluded its weights from selection.
The fixed final campaign used three independent CEM seeds, 20 candidates per generation,
two rolling training courses per candidate, a 90-second/20-generation maximum per run,
and six fixed validation courses for selection. A linear policy sees 24 exact simulator
features including velocity, pitch, contact, fuel and five terrain lookahead samples.
The earlier PPO, checkpoint and screen-control machinery was reviewed and removed:
for this short CPU-only campaign, vectorized CEM searched a compact controller
without a heavy training runtime, and its JSON weights can run in the browser-backed
demonstration without PyTorch.
The final run was selected by mean validation score before held-out qualification.
Its frozen model SHA-256 is `{record["model"]["sha256"]}`.

## Learning efficiency and resources

| Seed | Generations | Wall s | Process CPU s | Peak RSS MiB | Training interactions | Episodes | Selected validation score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(run_table)}

The selected validation means across runs averaged **{record["run_validation_mean"]:.1f}**
points with **{record["run_validation_sample_sd"]:.1f}** sample standard deviation.
Threshold timing is recorded at the first validation point crossing the target;
values between validation points are unknown.

| Seed | Validation score threshold | Generation | Wall s | Training interactions |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(threshold_rows)}

Full curves and machine details are in [the raw qualification record](evidence/qualification.json).
Wall and CPU seconds are separate from environment interactions.
Interaction counts include simulator steps after some batch members auto-reset;
episode counts include only the first scored candidate episode per member.

![Selected validation score by elapsed time](figures/learning.svg)

## Independent held-out qualification

Each controller ran 24 untouched seeds on each terrain. Random actions, always-gas
and a simple 10 m/s speed governor are transparent baselines. Score SD is across
the 24 evaluation courses; it is not uncertainty across training runs.
Distance is the position at the first step crossing 300 m, so a finished
course can record slight endpoint overshoot. The score caps progress at 300 m.

| Terrain | Controller | Median distance m | Finish rate | Mean score | Score SD |
| --- | --- | ---: | ---: | ---: | ---: |
{chr(10).join(table)}

![Held-out median distance](figures/performance.svg)

## Qualification against preregistered targets

| Target | Outcome |
| --- | --- |
{chr(10).join(criteria)}

**Project-level research certification:** the source, model, raw episode results,
statistics, selection and declared criteria passed integrity reconstruction.
Research targets that show FAIL remain failed. This is not external scientific
accreditation. The exact machine and library versions are in each run record.

## Human-agent comparison

![Original simulator frame from the selected model on demonstration seed 40001](figures/model-run.png)

[Watch the model's representative course replay](figures/model-run.gif).

The [playable local demonstration](../README.md#play-against-the-model) lets a
person select one of three fixed courses, watch the selected model and race under
the same physics, action limits, start, scoring and termination. The human sees
rendered terrain, speed and fuel; the model gets numerical state and lookahead up
to 16 m. No participants or attempts were sampled for this report, so no broad
human superiority conclusion is justified.

## Limitations and conclusion

The model is linear, the vehicle profile is fixed, and training terrain is rolling.
The three held-out terrain families test a defined distribution shift, not universal
driving ability. Wall-limited training can produce different generation counts on
other hardware. The original simulator is a research and playable environment,
not a calibrated vehicle or a commercial game.

The bounded experiment is complete. The model and raw evidence are frozen;
the qualification above, including any failed targets, is the definitive result.
"""
    (ROOT / "research" / "final-report.md").write_text(report, encoding="utf-8")
    body = _render_markdown(report)
    html_page = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1"><title>GradientClimb research report</title>'
        "<style>body{background:#101b25;color:#e9efe8;font:16px/1.65 system-ui;max-width:1080px;"
        "margin:auto;padding:30px}h1{font-size:clamp(42px,6vw,76px);letter-spacing:-.05em}"
        "h1,h2,h3{color:#c4eb78;line-height:1.15}h2{margin-top:65px;font-size:32px}"
        "p{max-width:78ch}a{color:#b9dffe}figure{margin:30px 0}img{max-width:100%;"
        "border:1px solid #345064;border-radius:14px}figcaption{color:#aebfc4;font-size:14px}"
        ".table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;min-width:700px}"
        "th,td{padding:11px;text-align:left;border-bottom:1px solid #345064}th{color:#c4eb78}"
        "code{color:#ffbe8d}main{padding-bottom:80px}</style><main>" + body + "</main></html>"
    )
    (ROOT / "research" / "final-report.html").write_text(html_page, encoding="utf-8")
    standalone = html_page.replace("<main>", '<main><p><a href="/">← Back to the race</a></p>', 1)
    for name, mime in (
        ("learning.svg", "image/svg+xml"),
        ("performance.svg", "image/svg+xml"),
        ("model-run.png", "image/png"),
        ("model-run.gif", "image/gif"),
    ):
        asset = figures / name
        if asset.exists():
            data = "data:" + mime + ";base64," + base64.b64encode(asset.read_bytes()).decode()
            standalone = standalone.replace(f'src="figures/{name}"', f'src="{data}"')
            standalone = standalone.replace(f'href="figures/{name}"', f'href="{data}"')
    source_url = "https://github.com/TheCyberLocal/gradient-climb/blob/main/"
    standalone = standalone.replace(
        'href="protocol.md"', f'href="{source_url}research/protocol.md"'
    )
    standalone = standalone.replace(
        'href="evidence/qualification.json"',
        f'href="{source_url}research/evidence/qualification.json"',
    )
    standalone = standalone.replace('href="../README.md#play-against-the-model"', 'href="/"')
    (WEB / "research.html").write_text(standalone, encoding="utf-8")


def _render_markdown(source: str) -> str:
    def inline(value: str) -> str:
        value = html.escape(value)
        value = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', value)
        value = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", value)
        return re.sub(chr(96) + r"([^" + chr(96) + r"]+)" + chr(96), r"<code>\1</code>", value)

    lines = source.splitlines()
    pieces = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        if line.startswith("#"):
            level = min(3, len(line) - len(line.lstrip("#")))
            pieces.append(f"<h{level}>{inline(line.lstrip('# ').strip())}</h{level}>")
            index += 1
            continue
        image_match = re.fullmatch(r"!\[([^\]]+)\]\(([^)]+)\)", line)
        if image_match:
            alt, path = image_match.groups()
            pieces.append(
                f'<figure><img src="{html.escape(path)}" alt="{html.escape(alt)}">'
                f"<figcaption>{html.escape(alt)}</figcaption></figure>"
            )
            index += 1
            continue
        if line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].startswith("|"):
                row = [cell.strip() for cell in lines[index].strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", cell) for cell in row):
                    rows.append(row)
                index += 1
            head, *body = rows
            table = '<div class="table-wrap"><table><thead><tr>'
            table += "".join(f"<th>{inline(cell)}</th>" for cell in head) + "</tr></thead><tbody>"
            table += "".join(
                "<tr>" + "".join(f"<td>{inline(cell)}</td>" for cell in row) + "</tr>"
                for row in body
            )
            pieces.append(table + "</tbody></table></div>")
            continue
        paragraph = []
        while (
            index < len(lines)
            and lines[index].strip()
            and not lines[index].startswith(("#", "|", "!["))
        ):
            paragraph.append(lines[index].strip())
            index += 1
        pieces.append(f"<p>{inline(' '.join(paragraph))}</p>")
    return "\n".join(pieces)
