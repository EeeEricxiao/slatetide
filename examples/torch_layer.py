"""Differentiate a display objective through a small contextual network."""

import torch
from torch import nn

from slatetide.torch import exposure


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    # A deterministic teaching problem with known utilities. Both the
    # requests and the item descriptors are synthetic, with no click log.
    x = torch.randn(64, 4, dtype=torch.float64)
    items = torch.randn(4, 12, dtype=torch.float64)
    effect = torch.randn(3, 12, dtype=torch.float64)
    utility = torch.sigmoid((x @ items)[:, None, :] + effect)
    net = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 36)).double()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.02)

    def value(scores):
        m = exposure(scores, budget=3, floor=0.05)
        return (m * utility).sum(dim=-1).mean()

    def objective():
        return value(net(x).view(-1, 3, 12))

    # Solving from the true utility gives a ceiling at this budget.
    ceiling = value(utility).item()
    initial = objective().item()
    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        (-objective()).backward()
        optimizer.step()
    final = objective().item()
    print(f"Training utility per slot, {initial:.4f} -> {final:.4f}, ceiling {ceiling:.4f}")
    if not initial < final <= ceiling + 1e-10:
        raise ArithmeticError("unexpected training trajectory")


if __name__ == "__main__":
    main()
