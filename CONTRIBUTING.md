# Contributing and release control

GradientClimb 1.0 is a concluded experiment. Fixes must preserve the frozen
qualification record. A change to physics, scoring, observations, training,
selection or evaluation is a new scientific version and cannot inherit the
1.0 certificate or model checksum.

For ordinary fixes, run `python -m pytest -q`, `ruff check src tests`,
`ruff format --check src tests`, `gradientclimb verify --replay`, and a clean
install from the lockfile. Keep raw evidence and negative results intact.

The repository's release process is: develop on `dev`; review a clean,
tested candidate; obtain green `validate` CI at the exact dev revision;
verify `main` ancestry; fast-forward to `main` without force or protection
bypass; verify remote main and its CI; then create an annotated version tag
and separate release receipt. Local release packages may be prepared for
review before these publication gates. Do not publish a model or claim
human superiority beyond the certified evidence.
