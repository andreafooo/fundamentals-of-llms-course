"""Implement target construction and one optimizer update, then run the trainer."""
import argparse

import torch

import model

from helpers.infrastructure import parse_args, run_training


def make_targets(windows):
    """TODO 4: split integer windows [B, T+1] into inputs and next-token targets.

    Return two integer tensors [B, T] on the same device, preserving the
    original token order. See assignment.md for the next-token objective.
    """

    inputs = windows[:, :-1]   # [B, T]: every token except the last
    targets = windows[:, 1:]   # [B, T]: every token except the first
    return inputs, targets


def train_step(model, optimizer, x, y, precision_context):
    """TODO 5: perform one optimizer update; return (loss, grad_norm) as floats.

    Enter training mode and clear old gradients. Within precision_context,
    run the model and obtain its loss. Reject a nonfinite loss. Backpropagate,
    clip the total gradient norm to 1.0 (reject nonfinite gradients), then
    update the parameters. grad_norm is the value returned by clip_grad_norm_:
    the total norm before clipping. The supplied caller sets the learning rate.
    precision_context is a context manager, including on CPU.
    """

    model.train()
    optimizer.zero_grad(set_to_none=True)

    # 2) forward pass under the precision context (e.g. bf16 autocast, or a no-op on CPU)
    with precision_context:
        _, loss = model(x, y)

    # 3) reject a nonfinite loss before doing anything with it
    if not torch.isfinite(loss):
        raise RuntimeError(f"nonfinite loss: {loss.item()}")

    # 4) backpropagate (outside the context)
    loss.backward()

    # 5) clip total grad norm to 1.0; returns the norm BEFORE clipping
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    if not torch.isfinite(grad_norm):
        raise RuntimeError(f"nonfinite gradient norm: {grad_norm.item()}")

    # 6) update parameters
    optimizer.step()

    return loss.item(), grad_norm.item()




if __name__ == "__main__":
    # Ablation flag, handled here because the supplied parser rejects unknown options.
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--loss-power", type=float, default=1.0)
    own, rest = extra.parse_known_args()
    model.LOSS_POWER = own.loss_power
    run_training(parse_args(rest), make_targets, train_step)
