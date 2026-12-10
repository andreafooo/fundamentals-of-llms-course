from contextlib import nullcontext
from pathlib import Path
import torch
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code")) 
from model import Config, GPT
from train import make_targets, train_step

"""Add three tests here. See ../assignment.md.

Test model or training behaviour. Tests can also cover the tokenizer.
Explain the expected answer and the mistake each test catches in your report.
"""

def test_overfits_one_batch():
    """A correct model + update must memorize 2 fixed sequences.

    Catches: wrong target shift, missing backward/step, broken zero_grad, no learning.
    Misses: a leaky causal mask (seeing the future makes memorizing even easier).
    """
    torch.manual_seed(666)
    model = GPT(Config(vocab_size=32, context=8, layers=1, heads=2, width=16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2) # high learning rate so something happens in the small test
    x, y = make_targets(torch.randint(32, (2, 9)))     # [2, 8] each

    losses = [train_step(model, optimizer, x, y, nullcontext())[0] for _ in range(100)]
    print(f"first loss {losses[0]:.3f}, last loss {losses[-1]:.3f}")

    assert abs(losses[0] - math.log(32)) < 0.3   # untrained ≈ uniform guessing
    assert losses[-1] < 0.1                      # measured ≈ 0.007 (3 seeds)

