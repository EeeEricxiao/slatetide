"""Reserve a share of expected placements for two of the six posters."""

import csv
from pathlib import Path

import numpy as np

from slatetide import allocate


def main():
    with Path(__file__).with_name("posters.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    items = np.array([r["item"] for r in rows])
    scores = np.array([[float(r[f"score{j}"]) for r in rows] for j in (1, 2, 3)])
    credit = np.isin(items, ["Echo", "Fold"])
    print("Minimum      Share      Score     Price      Gap      Chi²")
    for minimum in [0, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        result = allocate(scores, 3, credit=credit, minimum=minimum)
        assert result.credit >= minimum - 2e-12
        print(
            f"{minimum:7.1%}   {result.credit:8.2%}   {result.score:8.4f}  "
            f"{result.price:8.3f}  {result.gap:8.2g}  {result.joint_divergence():7.4f}"
        )
    print(f"Maximum attainable share: {result.maximum:.2%}")
    print("Three draws at the final target and their mixture probabilities")
    actions = result.sample(3, rng=73)
    for a, w in zip(actions, result.ratio(actions), strict=True):
        print(" / ".join(items[a]), f"{w / result.low.slates:.4%}")


if __name__ == "__main__":
    main()
