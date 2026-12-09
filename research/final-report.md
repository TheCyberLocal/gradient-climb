# GradientClimb — final research report

## Abstract

Three independent, cold-start linear controllers were trained by bounded cross-entropy search in an original terrain simulator. The selected model reached a 300.2 m median and 79% completion on 24 held-out rolling courses. The qualification below reports both successes and failed preregistered targets. No controlled human performance sample was collected.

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
Its frozen model SHA-256 is `2044515d5b1748bc04296d4273a076bff3f10f6b415ebe75a4ba63c7ea9f2686`.

## Learning efficiency and resources

| Seed | Generations | Wall s | Process CPU s | Peak RSS MiB | Training interactions | Episodes | Selected validation score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 20 | 54.5 | 53.2 | 37.0 | 590,240 | 800 | 1669.8 |
| 29 | 20 | 58.2 | 54.6 | 41.1 | 470,560 | 800 | 1769.4 |
| 47 | 11 | 90.0 | 82.3 | 40.9 | 450,120 | 447 | 2173.8 |

The selected validation means across runs averaged **1871.0**
points with **266.9** sample standard deviation.
Threshold timing is recorded at the first validation point crossing the target;
values between validation points are unknown.

| Seed | Validation score threshold | Generation | Wall s | Training interactions |
| --- | ---: | ---: | ---: | ---: |
| 11 | 500 | 1 | 3.5 | 40,000 |
| 11 | 1000 | 1 | 3.5 | 40,000 |
| 29 | 500 | 1 | 2.2 | 30,680 |
| 29 | 1000 | 1 | 2.2 | 30,680 |
| 47 | 500 | 4 | 30.3 | 160,000 |
| 47 | 1000 | 4 | 30.3 | 160,000 |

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
| rolling | model | 300.2 | 79% | 1801.3 | 748.2 |
| rolling | random | 26.9 | 0% | 102.5 | 63.3 |
| rolling | always-gas | 42.5 | 0% | 156.2 | 60.2 |
| rolling | governor | 127.1 | 17% | 690.1 | 735.4 |
| rough | model | 27.7 | 0% | 100.6 | 64.3 |
| rough | random | 19.0 | 0% | 68.3 | 38.6 |
| rough | always-gas | 20.5 | 0% | 74.1 | 19.0 |
| rough | governor | 19.1 | 0% | 76.6 | 28.5 |
| alpine | model | 14.6 | 0% | 42.9 | 35.7 |
| alpine | random | 11.8 | 0% | 41.6 | 18.2 |
| alpine | always-gas | 18.7 | 0% | 61.3 | 16.5 |
| alpine | governor | 19.0 | 0% | 64.2 | 17.5 |

![Held-out median distance](figures/performance.svg)

## Qualification against preregistered targets

| Target | Outcome |
| --- | --- |
| Learning | PASS |
| Rolling Competence | PASS |
| Generalization | FAIL |
| Baseline Advantage | PASS |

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
