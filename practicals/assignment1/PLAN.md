# Assignment 1 plan

Deadline **Sun 13 Dec 2026, 23:59**. Interview 16–18 Dec. Tick items as they're done.

## 0. Setup
- [ ] Add `upstream` remote, create branch `assignment1`
- [ ] Create `.venv`, install requirements
- [ ] Download raw data to `data/raw/` (~1.5 GiB)

## 1. Data and tokenizer
- [ ] Split documents (`split-data`), check counts in `split.json`, check no overlap
- [ ] Train tokenizer (vocab 4096), try `tokenize` on a sentence
- [ ] Encode laptop data → `data/a1/laptop`

## 2. Implement the TODOs (one at a time)
- [ ] `make_targets` (easy, I write)
- [ ] `Block.forward` (easy, I write)
- [ ] `Attention.forward` (hard, step by step together)
- [ ] `GPT.forward` (medium, I draft)
- [ ] `train_step` (medium, I draft)
- [ ] Supplied tests pass
- [ ] Overfit check: 1 layer, width 16, 2 heads, context 8, one fixed batch, 100 updates → loss clearly drops

## 3. Laptop run
- [ ] `laptop.json` run: loss decreases, look at metrics and a generated sample

## 4. Final baseline
- [ ] Decide cluster, GPU and precision (see DECISIONS.md)
- [ ] Encode final data → `data/a1/final`, copy to cluster
- [ ] Short timing test on the GPU
- [ ] Train `runs/a1-baseline`; last line of `metrics.jsonl`: `step: 30518`, `tokens: 500006912`

## 5. Modification
- [ ] Choose it, write down the expected effect *before* training
- [ ] Implement and test it on the laptop config
- [ ] Train `runs/a1-variant` (same GPU type, precision, seed, data)

## 6. Tests, comparison, hand-in
- [ ] Three tests in `test_student.py`, each with: bug it catches, what it misses
- [ ] Bug demo for one test: bug diff, failing output, fix, passing output
- [ ] `plot-runs` comparison plot, best validation bits per byte for both runs
- [ ] Package, upload, verify (`submission.md`); commit `a1-receipt.json`
- [ ] Report (≤ 2 pages): plots, results table, split info, expected vs. actual effect, agent use
- [ ] Root `README.md`: how to run, HF link + full revision ID
- [ ] Email GitHub link; give both instructors access

## 7. Interview prep
- [ ] Script: one update on a tiny CPU batch (inputs, targets, logits, loss, one param's grad and value before and after)
- [ ] Can explain: split, targets, one test + bug, zero_grad, clipping, AdamW, ablation result
