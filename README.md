# GradientClimb

**GradientClimb is an experimental AI training project investigating learning
efficiency, adaptive vehicle control, and human-agent performance in an independently
developed terrain-based racing simulator.**

This is a completed, bounded project. It contains one original physics engine, a
frozen trained model, three independent training runs, held-out qualification,
and a browser game where people can race the model on the same fixed courses.
It has no dependency on, interaction with, or affiliation to a commercial game.
Its terrain, vehicle drawing, code and demonstration visuals are original.

![Model driving in the original simulator](research/figures/model-run.png)

## Findings

The final model was selected by six validation courses after three cold-start
cross-entropy training runs (maximum 90 seconds each). On 24 held-out rolling
courses it finished **79%**, with a **300.2 m** median distance. It beat random,
always-gas and a speed governor on mean score. Generalization **failed** its
preregistered target: the model's median distance was **27.7 m** on rough terrain
and **14.6 m** on alpine terrain, with no finishes in either set. No controlled
human study was conducted and no population-wide human comparison is claimed.

| Held-out terrain | Model median distance | Finish rate | Mean score |
| --- | ---: | ---: | ---: |
| Rolling | 300.2 m | 79% | 1801.3 |
| Rough | 27.7 m | 0% | 100.6 |
| Alpine | 14.6 m | 0% | 42.9 |

Read the [final report](research/final-report.md), [frozen protocol](research/protocol.md),
and [certification record](research/certification.md). Raw episode results, training
curves, resource records, and source/model hashes are in
[`research/evidence`](research/evidence).

## Play against the model

Python 3.11+ is required. From a fresh checkout:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\gradientclimb demo
```

Open **http://127.0.0.1:8765**. Choose Sunrise Run, Broken Ridge, or Summit
Trial. The model replay begins; your timer waits for your first action. Hold
**→/D** to accelerate and **←/A** to brake, or use the on-screen pedals.
Restart for another attempt. The comparison uses the same physics, action set,
seed, starting state, 60-second cap and scoring. The model receives exact
numerical state and terrain samples up to 16 m ahead; players see the rendered
terrain, speed and fuel. The two information sources differ and are disclosed
in the game.

On macOS or Linux, use `.venv/bin/python` and `.venv/bin/gradientclimb`.
For a portable dependency install without the workstation lock, run
`python -m pip install -e .`.

## Verify or reproduce

```powershell
.venv\Scripts\gradientclimb verify --replay
.venv\Scripts\gradientclimb report
.venv\Scripts\gradientclimb evaluate --baseline model --terrain rolling --seed-start 50000 --episodes 24
.venv\Scripts\python -m pytest -q
```

`verify --replay` recomputes all 288 held-out controller/course episodes and
compares them with the frozen raw records. `report` reconstructs statistics,
figures and the final report from those records. The finite training commands
are in [the protocol](research/protocol.md); wall limits may yield different
generation counts on different hardware. Exact evaluation and model inference
are deterministic for fixed simulator, model, terrain and seed.

The released model is
[`src/gradientclimb/models/final.json`](src/gradientclimb/models/final.json),
a portable JSON linear policy with SHA-256
`2044515d5b1748bc04296d4273a076bff3f10f6b415ebe75a4ba63c7ea9f2686`.
No training or private workstation artifact is needed to play.

## Project map

- `src/gradientclimb/simulation/hill.py` — authoritative batched and interactive physics
- `src/gradientclimb/training.py` — bounded linear CEM search and resource accounting
- `src/gradientclimb/evaluation.py` — seeded episodes and statistics
- `src/gradientclimb/demo.py`, `web/` — local playable browser experience
- `src/gradientclimb/research.py` — qualification, integrity checks and report generation
- `research/` — final protocol, evidence, figures, report and certificate
- `tests/` — deterministic physics and end-to-end browser API checks

## Research and release boundary

The certification is **project-level research certification**, not external
scientific accreditation. Three of four declared research targets passed; the
terrain generalization target failed. Historical revisions and the former
research direction remain in Git history, while this release's active tree
contains only the independent experiment. Publication to the remote repository
follows the reviewed `dev` → `main` release gates in
[CONTRIBUTING.md](CONTRIBUTING.md).

MIT license. © 2026 GradientClimb contributors.
