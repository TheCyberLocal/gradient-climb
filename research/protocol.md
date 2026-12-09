# Frozen experimental protocol — GradientClimb 1.0

Registered after one 20-second, four-generation pilot with seed 7 and before final training.
The pilot measured feasibility and is excluded from final model selection. The final campaign
uses the source fingerprint recorded in the certification record. Any later mechanics or
selection-rule change invalidates the campaign and requires a new version.

## Question and objective

Can cold-start cross-entropy search learn a four-action linear vehicle controller within a
short, bounded CPU budget? The objective is the simulator's course score: up to 1,000 points
for progress to 300 m, then a 1,000-point completion award and up to 500 speed points.
A finish always outranks an incomplete course. The decision interval is 0.06 seconds;
episodes end on finish, crash, fuel exhaustion, reversal, stall, or 1,000 decisions.

## Training and selection

Three independent random initialization seeds: **11, 29, 47**. Each run uses a maximum
of **90 wall-clock seconds** and **20 complete generations**, whichever occurs first.
Each generation samples 20 linear policies. Candidate score is mean course score on
two rolling-terrain seeds derived from the run seed (seed × 10,000 + 101/202).
The top four candidates update the search mean and variance. The generation's best
candidate is evaluated on the six fixed rolling validation seeds **30001–30006**.
The checkpoint with the greatest mean validation score is selected within each run.
The final model is the run checkpoint with the greatest mean validation score.
Tie-break: lower run seed. Validation is charged to elapsed wall time but not counted
as training interactions. Pilot settings were not reused as a selected checkpoint.

Training resource measurements: monotonic wall time, process CPU seconds, peak
process resident memory sampled each generation, candidate environment interactions,
completed candidate episodes, complete generations, and validation learning curve.
The earliest recorded generation passing each declared threshold is reported;
wall times between validation points remain unknown.

## Independent qualification

After selection, freeze and SHA-256 hash the model. Evaluate once on 24 previously
unused rolling seeds **50000–50023**, 24 rough seeds **60000–60023**, and 24 alpine
seeds **70000–70023**. Compare the final model with independently seeded random
actions, always accelerating, and a transparent 10 m/s speed governor on the exact
same seeds and physics. Report every episode, arithmetic mean, median, sample
standard deviation, completion fraction, and mean time among finishes. Do not use
qualification results for selection or tuning.

Qualification targets, declared before final training:

1. **Learning:** at least two of three final runs improve their own first recorded
   validation score by at least 100 points and reach 500 mean validation points.
2. **Rolling competence:** final model reaches at least 150 m median distance and
   finishes at least 25% of held-out rolling courses.
3. **Generalization:** final model reaches at least 100 m median on held-out rough
   terrain and at least 75 m median on held-out alpine terrain.
4. **Baseline advantage:** final model exceeds each baseline's mean score on the
   rolling held-out set.

These are project research targets, not claims of human superiority. A failed target
is recorded as a failed hypothesis; it does not trigger extra training or evaluation.
No formal human sample is planned. The public challenge permits individual comparisons
on separate fixed demonstration seeds **40001–40003** with the same course and actions.

## Reproduction

Use Python 3.11+ and the locked dependency set in `requirements-lock.txt`.
Run `gradientclimb train --output <dir> --seed <seed> --seconds 90 --generations 20
--population 20` for each seed. A wall-clock stop can yield fewer generations on
different hardware. Reconstruct the certified statistics from the packaged raw
JSON records and `gradientclimb report`. Exact model inference and evaluation
are deterministic under the stated simulator, model, terrain, and course seeds.
