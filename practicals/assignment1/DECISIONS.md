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

- **Validation fraction `0.0125`** (decided). Result (`data/a1/splits/split.json`):
  541,041 input documents, 0 duplicates removed, train 534,127 docs (1.59 GB),
  validation 6,914 docs (21.2 MB) = 1.28% of documents, disjoint. Laptop subsets:
  710 train docs (2 MiB cap), 26 val docs (64 KiB cap). Reason for this
  exact value: about 0.5%–2% is a sensible range (below it the estimate gets noisier,
  above it evaluation costs more time and training data); 1.25% is the midpoint.
  Why so much smaller than the usual 80/20 or 90/10: those come from small datasets.
  What matters is the absolute size of the validation set, and here 1% is already
  thousands of documents and millions of scored tokens.
  Supporting arguments:
  - Both models are scored on the same documents, so per-document difficulty cancels out
    in the comparison; a few thousand documents give a stable difference.
  - The full validation set is scored ~31 times per run. Rough estimate: ~10% extra time
    at 1.25% (vs. ~8% at 1%, ~40% at 5%).
  - The training budget (500M tokens) already repeats some training data; a larger
    validation share would increase that repetition.
  - Grading uses a separate held-out set, so validation only selects `best.pt` and
    compares the two runs; it doesn't have to be the final test.
- **Split seed `666`** (decided): chosen once before seeing any split, not tuned.
  Only decides which documents go to validation. The training seed (`seed: 0` in the
  configs) is separate and stays the same for both runs.
- **Validation stays FineWeb** (decided). It selects `best.pt`; choosing checkpoints on
  test-like data would blur validation and test.
- **Optional extra evaluation** (open): the grading set is reportedly not FineWeb. After
  training, score both `best.pt` on a few MB of non-FineWeb text (e.g. Wikipedia,
  Gutenberg) with `tools.py evaluate CHECKPOINT --text FILE` to see whether the
  modification's effect holds under a distribution shift.
- **Split command**: `sbatch assignment1/prepare.sbatch data/raw/training-data.txt data/a1 0.0125 666`
  (job 10633, cluster copy of the script with the GSC account/partition lines removed).

- **Data preparation on local disk** (decided, workaround): on the cluster's NFS `/home`
  the data tools finish their work but crash while deleting their temp folder
  (`OSError: Directory not empty`, NFS keeps deleted-but-open files as `.nfs*`). The split
  (job 10633) completed before the crash. Tokenizer and encoding were run in an interactive
  job with output on the compute node's `/mnt/local`, then copied to `data/a1/`.
  Same commands as `prepare.sbatch`, same results; only the location differs.
- **Tokenizer**: 4,096 tokens, trained on the train split (helper samples up to 32 MiB).
  `tokenizer.json` is 141 KB.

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
