# Decisions and assumptions

One entry per choice: what, why, and any number used. Status: **decided** or **open**.
Much of this goes straight into the report.

## Repo and workflow

- **Keep the fork with the full course layout** (decided). The course commands and sbatch
  scripts assume paths relative to `practicals/`. Also makes it easy to pull upstream fixes
  and Assignment 2.
- **Open `practicals/` as the VS Code workspace** (decided). All commands run from here.
- **Agent use by difficulty** (decided): I write the easy parts, draft the medium ones,
  and do the hard ones step by step with Claude. Rules in `../CLAUDE.md`.

## Data

- **Validation fraction** (open): spec suggests `0.01` (~5,000 docs). Need two sentences
  of justification for the report.
- **Split seed** (open): spec suggests `0`.

## Training setup

- **Cluster and GPU** (open): course default is one RTX 2080 Ti on GSC (6 h limit).
  Option: other cluster with A40 48 GB, expected roughly 2–3× faster in float32.
  Use 1 GPU per run; with 2 GPUs, run baseline and variant in parallel.
- **Precision** (leaning float32): matches the course default. bfloat16 autocast would be
  much faster on A40/H100, with a quality difference expected within run-to-run noise.
  Must pass `--precision` explicitly: the trainer defaults to bfloat16 on capable GPUs.
- **Same GPU type and precision for both runs** (decided). Otherwise hardware or rounding
  differences mix into the ablation result.

## Assumptions

- Results on different GPUs agree statistically, not bit-for-bit (different kernels,
  non-deterministic atomics in backward). Differences grow over 30k steps.
- A small modification (e.g. SiLU → GELU) may change bits per byte by less than
  seed-to-seed noise. Check with a second laptop-config seed if the gap is small.

## Modification

- (open) Choice, expected effect and reason, change in parameter count or compute.

## Test thresholds

- (open) For each threshold a test uses (e.g. "loss drops by at least X"), record the
  number and why it was chosen.
