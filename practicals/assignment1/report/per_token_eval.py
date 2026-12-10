"""Per-token validation losses for the power-mean ablation.

Scores the validation tokens with each checkpoint, using the same non-overlapping
windows as the supplied evaluator, so both models are compared on identical tokens.
Prints (1) the loss under several aggregators and (2) mean loss per difficulty decile.

  python assignment1/report/per_token_eval.py --data data/a1/laptop \
      --run baseline=runs/laptop-baseline --run p2=runs/laptop-p2 --out runs/per-token-laptop

Append @T to a run to divide its logits by temperature T (default 1.0), e.g.
  --run base_T1.2=runs/laptop-baseline@1.2
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from model import Config, GPT                       # noqa: E402
from helpers.infrastructure import load_data         # noqa: E402


@torch.no_grad()
def per_token_losses(model, ids, device, temperature=1.0, batch_size=8):
    """Return per-target (losses, target_ids, entropy, top1_correct), in validation order."""
    model.eval()
    context = model.config.context
    starts = range(0, len(ids) - 1, context)          # same windows as the supplied evaluator
    losses, targets, entropies, top1 = [], [], [], []
    for offset in range(0, len(starts), batch_size):
        rows = starts[offset:offset + batch_size]
        x = np.zeros((len(rows), context), dtype=np.int64)
        y = np.full_like(x, -100)
        for row, start in enumerate(rows):
            window = np.asarray(ids[start:start + context + 1], dtype=np.int64)
            x[row, :len(window) - 1], y[row, :len(window) - 1] = window[:-1], window[1:]
        logits, _ = model(torch.from_numpy(x).to(device))
        y = torch.from_numpy(y).to(device).flatten()
        flat = logits.float().flatten(0, 1) / temperature         # [N, V]; T > 1 flattens
        loss = F.cross_entropy(flat, y, reduction="none")
        log_probs = flat.log_softmax(-1)
        entropy = -(log_probs.exp() * log_probs).sum(-1)          # spread of the prediction (nats)
        correct = flat.argmax(-1) == y                            # would greedy decoding pick it?
        keep = y != -100
        losses.append(loss[keep].cpu().numpy())
        targets.append(y[keep].cpu().numpy())
        entropies.append(entropy[keep].cpu().numpy())
        top1.append(correct[keep].cpu().numpy())
    return tuple(np.concatenate(part) for part in (losses, targets, entropies, top1))


def decile_of(difficulty):
    """Decile index 0 (easiest) .. 9 (hardest) for each token."""
    edges = np.percentile(difficulty, np.arange(0, 101, 10))
    return np.clip(np.searchsorted(edges, difficulty, side="right") - 1, 0, 9)


def power_mean(values, p):
    return float(np.mean(np.maximum(values, 1e-6) ** p) ** (1 / p))


def plot_decile_differences(results, bucket, path):
    """Paired difference (model − reference) in mean loss per difficulty decile, ±1.96 SE."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(results)
    reference = results[names[0]]
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # fixed categorical order
    deciles = np.arange(10)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    ax.axhline(0, color="#9c9c9c", linewidth=1)
    for name, color in zip(names[1:], colors):
        diff = results[name] - reference                          # same tokens, so paired
        mean = np.array([diff[bucket == d].mean() for d in deciles])
        se = np.array([diff[bucket == d].std(ddof=1) / np.sqrt((bucket == d).sum()) for d in deciles])
        ax.fill_between(deciles, mean - 1.96 * se, mean + 1.96 * se, color=color, alpha=0.15, linewidth=0)
        ax.plot(deciles, mean, color=color, linewidth=2, marker="o", markersize=5, label=name)
        ax.annotate(name, (deciles[-1], mean[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color="#333333")
    ax.set_xticks(deciles)
    ax.set_xlabel("token difficulty decile (0 = easiest, by mean loss of all models)")
    ax.set_ylabel(f"loss − {names[0]} loss (nats)")
    ax.set_title("Per-token loss difference vs. baseline, by difficulty", fontsize=10, loc="left")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"saved plot to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="prepared data dir with val.bin and meta.json")
    parser.add_argument("--run", action="append", required=True, help="NAME=RUN_DIR[@T]; the first is the reference")
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    _, arrays, byte_lengths = load_data(args.data)
    results, entropies, top1s = {}, {}, {}
    for item in args.run:
        name, spec = item.split("=", 1)
        run_dir, _, temp = spec.partition("@")
        temperature = float(temp) if temp else 1.0
        saved = torch.load(Path(run_dir) / args.checkpoint, map_location="cpu", weights_only=False)
        model = GPT(Config(**saved["model_config"])).to(args.device)
        model.load_state_dict(saved["model"])
        losses, targets, entropy, top1 = per_token_losses(model, arrays["val"], args.device, temperature)
        bpb = losses.sum() / byte_lengths[targets].sum() / math.log(2)
        print(f"{name}: step {saved['step']}, loss_power {saved['model_config'].get('loss_power', 1.0)}, T {temperature}, "
              f"{len(losses)} tokens, mean loss {losses.mean():.4f}, bpb {bpb:.4f}")
        results[name], entropies[name], top1s[name] = losses, entropy, top1
    names = list(results)
    assert len({len(v) for v in results.values()}) == 1, "models must score the same tokens"

    # (1) aggregators: lower is better for every column
    print("\nmodel       M_0.5    M_1     M_2    p90     p99   share p_target<0.01")
    for name, L in results.items():
        print(f"{name:10s} {power_mean(L, 0.5):6.3f} {L.mean():6.3f} {power_mean(L, 2):6.3f} "
              f"{np.percentile(L, 90):6.3f} {np.percentile(L, 99):6.3f}   {np.mean(L > math.log(100)):.4f}")

    # (2) deciles of difficulty; reference model's loss, and the average over all models (less biased)
    reference_bucket = decile_of(results[names[0]])
    mean_bucket = decile_of(np.mean([results[n] for n in names], axis=0))   # used by (3) and the plot
    for label, bucket in [(f"by {names[0]} loss", reference_bucket), ("by mean loss of all models", mean_bucket)]:
        print(f"\nmean loss per decile ({label}; 0 = easiest)")
        print("decile " + " ".join(f"{n:>10s}" for n in names))
        for d in range(10):
            mask = bucket == d
            print(f"{d:6d} " + " ".join(f"{results[n][mask].mean():10.4f}" for n in names))

    # (3) how sure and how often right, per mean-loss decile: entropy matters for sampling,
    #     top-1 accuracy for greedy decoding
    print("\nper decile (by mean loss): entropy of prediction (nats) | top-1 accuracy")
    print("decile " + " ".join(f"{n:>9s}" for n in names) + "  |" + " ".join(f"{n:>9s}" for n in names))
    for d in range(10):
        mask = mean_bucket == d
        print(f"{d:6d} " + " ".join(f"{entropies[n][mask].mean():9.3f}" for n in names) + "  |"
              + " ".join(f"{top1s[n][mask].mean():9.3f}" for n in names))
    print("all    " + " ".join(f"{entropies[n].mean():9.3f}" for n in names) + "  |"
          + " ".join(f"{top1s[n].mean():9.3f}" for n in names))

    args.out.mkdir(parents=True, exist_ok=True)
    plot_decile_differences(results, mean_bucket, args.out / "decile_difference.png")
    np.savez_compressed(args.out / "per_token_losses.npz", **results,
                        **{f"{n}_entropy": v for n, v in entropies.items()},
                        **{f"{n}_top1": v for n, v in top1s.items()})
    (args.out / "runs.json").write_text(json.dumps(dict(r.split("=", 1) for r in args.run), indent=2))
    print(f"\nsaved per-token losses to {args.out / 'per_token_losses.npz'}")


if __name__ == "__main__":
    main()
