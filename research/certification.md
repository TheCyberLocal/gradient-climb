# GradientClimb 1.0 — project research qualification record

**Decision:** The bounded experiment is concluded and its evidence integrity is
certified at the project level. Three of four preregistered research targets
passed. The generalization target **failed**. This record is not external
scientific accreditation and does not establish broad human superiority.

## Identity and freeze

| Item | Frozen value |
| --- | --- |
| Historical source revision before repositioning | `f4780154b72b353b7a9859c5d46cb29f6bba43eb` |
| Experimental source fingerprint | `aaf5ba5be4b504cfdd7ee9a215fb7834b3bca200d443852b759ef3c935fde73a` |
| Fingerprinted files | `research/evidence/source-lock.json` (protocol, package configuration, simulation, policy, training and evaluation source) |
| Simulator version | `gradientclimb-1.0.0` |
| Final model | `src/gradientclimb/models/final.json`, selected run seed 47 |
| Final model SHA-256 | `2044515d5b1748bc04296d4273a076bff3f10f6b415ebe75a4ba63c7ea9f2686` |
| Frozen protocol | [protocol.md](protocol.md) |
| Raw results and calculated statistics | [qualification.json](evidence/qualification.json) |

The source fingerprint was recorded before final training and verified before
qualification. The original Git repository and its cycle tags retain historical
revisions outside this active source tree. A separate release receipt must bind
the eventual published Git revision and archive checksum.

## Training conditions

- Method: cold-start linear categorical policy optimized by cross-entropy search.
  Four joint actions: coast, accelerate, brake, both. Twenty candidates per
  generation, top four for the distribution update.
- Final run seeds: **11, 29, 47**. Each had a maximum of **90 monotonic wall
  seconds** and **20 complete generations**. Rolling training seeds were
  seed × 10,000 + 101 and + 202; validation seeds were **30001–30006**.
- Pilot: seed 7, a 20-second cap, four generations of 12 candidates; excluded
  from final selection and final qualification.
- Hardware: Intel Core i9-14900HX workstation, 32 logical CPUs, about 64 GiB
  physical RAM. The experiment ran on CPU; no GPU training was used. The CPU
  model and RAM were read from the same workstation after the campaign; each
  run independently recorded its platform, logical CPU count, CPU time and
  peak process memory.
- Software recorded by the runs: Windows 11, Python 3.13.5, NumPy 2.5.5,
  psutil 7.2.2; exact resolved dependencies in
  [requirements-lock.txt](../requirements-lock.txt).

| Run seed | Complete generations | Wall s | CPU s | Peak RSS MiB | Candidate interactions | Scored candidate episodes | Selected validation mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 20 | 54.451 | 53.2 | 37.0 | 590,240 | 800 | 1669.810 |
| 29 | 20 | 58.190 | 54.6 | 41.1 | 470,560 | 800 | 1769.383 |
| 47 | 11 | 90.003 | 82.3 | 40.9 | 450,120 | 447 | 2173.833 |

The selected validation means averaged **1871.0** points across runs, with
**266.9** sample standard deviation. First recorded validation crossings of
500 and 1,000 points occurred at generation 1 (3.5 s) for seed 11, generation 1
(2.2 s) for seed 29, and generation 4 (30.3 s) for seed 47. These are
interval-observed thresholds; the exact crossing instant is unknown.
Interaction counts include batch steps after early member resets. Episode
counts are first scored candidate episodes, not every auto-reset episode.

## Independent final evaluation

The selected seed-47 checkpoint was frozen before a single qualification on
rolling seeds **50000–50023**, rough seeds **60000–60023**, and alpine seeds
**70000–70023**. The random, always-gas and 10 m/s governor baselines ran on
the same seeds. Each controller used the same vehicle, physics, actions,
scoring, 300 m finish and 1,000-step limit. All **288** raw episode records
and their summary statistics are in [qualification.json](evidence/qualification.json).
The [final report](final-report.md) gives the full comparison table and charts.

| Declared target | Result | Evidence |
| --- | --- | --- |
| At least two runs improve by 100 validation points and reach 500 | **PASS** | 3/3 runs |
| Rolling median ≥150 m and finish rate ≥25% | **PASS** | 300.2 m; 79% |
| Rough median ≥100 m and alpine median ≥75 m | **FAIL** | 27.7 m; 14.6 m |
| Model mean rolling score exceeds each baseline | **PASS** | 1801.3 vs 102.5, 156.2, 690.1 |

The model did not finish any of 24 held-out rough or 24 held-out alpine
courses. Finished distance may slightly exceed 300 m because the terminal
position is captured at the first decision step crossing the line; score
progress is capped at 300 m.

## Reconstruction and limitations

`gradientclimb verify --replay` checked the source fingerprint, model
checksum, selection rule, statistics and all 288 deterministic episode
replays. `gradientclimb report` regenerated the report and figures from
the frozen raw record. In a fresh Python 3.13 environment, the lockfile and
editable package installed, eight automated tests passed, Ruff lint and
format checks passed, and source compilation passed. The browser demo was
also exercised with course selection, model replay, controls, restart, score
comparison and the research report. Remote exact-revision CI and publication
are separate release gates.

To reproduce locally, follow [README.md](../README.md) and the
[protocol](protocol.md). Independent wall-limited retraining can complete
different generation counts on different hardware, while model inference and
seeded evaluation are deterministic with this source and model.

No controlled human participants or attempts were collected. The playable
challenge permits personal comparisons only. The model observes exact
numerical dynamics and terrain lookahead, whereas humans see the rendered
scene. One compact linear policy and one vehicle profile were studied.
Generalization to the two harder terrain distributions was poor. The
certificate attests honest protocol execution and evidence integrity,
including the failed hypothesis.
