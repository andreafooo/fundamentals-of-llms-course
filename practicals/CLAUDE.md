# CLAUDE.md

## Project

Fork of a university LLM course repo. I'm doing **Assignment 1**: implement and pre-train a
small GPT (~28M params, 500M tokens), train one modified variant, compare them, and hand in a
GitHub repo + Hugging Face models. Deadline **Sun 13 Dec 2026**, interview 16–18 Dec.

- Spec: `assignment1/assignment.md` (source of truth), `assignment1/submission.md`, `setup.md`
- Progress: `assignment1/PLAN.md`. Update it when a step is done.
- Choices and numbers: `assignment1/DECISIONS.md`. Log every decision there.

## Goal: I want to learn, not just finish

I must review this code, present it and defend it in an interview. So:

1. **One chunk at a time.** One function or step per turn, then stop and wait for me.
2. **Explain first.** Briefly give the options, recommend one, say why.
3. **Show a tiny example**: shapes or small concrete tensor values for what the code does.
4. **Keep it simple.** Plainest code that meets the spec. No extra abstractions.
5. **Optimizations: suggest, don't implement.** I'm interested, so mention worthwhile ones
   (what, expected gain, cost in complexity), but only implement after I say yes.
6. **State assumptions and thresholds** (e.g. "loss should drop below X because ...") in the
   reply, and add lasting ones to `DECISIONS.md`.
7. **Who writes what (by difficulty):**
   - Easy (`make_targets`, `Block.forward`): I write it, you review and give hints, not solutions.
   - Medium (`GPT.forward`, `train_step`, tests): I draft, you review; help more if I'm stuck.
   - Hard (`Attention.forward`, the modification): we go step by step, you may write code,
     then I explain it back before we move on.
8. **Nothing is done until its test or check passes.** Show the command and the output.

## Boundaries

- Edit only `assignment1/code/model.py`, `assignment1/code/train.py`,
  `assignment1/tests/test_student.py`, plus docs/report files. Don't modify `helpers/`
  or `components.py`. If you think a change there is needed, ask first.
- Keep the supplied interfaces working (they're reused in Assignment 2).
- Never commit `data/`, `runs/`, `.venv/` or checkpoints (already in `.gitignore`).
- Don't push or run cluster jobs without asking.
- Out of scope per spec: distributed training, gradient accumulation, own tokenizer, big sweeps.

## Commands (run from `practicals/` with `.venv` active)

```sh
source .venv/bin/activate
uv pip install -r assignment1/code/requirements.txt
python -m pytest assignment1/tests -q
python assignment1/code/train.py --config assignment1/configs/laptop.json \
  --data data/a1/laptop --out runs/laptop-NAME --device cpu
python assignment1/code/tools.py --help        # split-data, train-tokenizer, prepare, plot-runs, ...
```

Each training run needs a **new** `--out` directory.

## Git

- `origin` = my fork (push here). `upstream` = course repo (fetch only).
- Work on branch `assignment1`; keep `main` as a clean copy of upstream.
