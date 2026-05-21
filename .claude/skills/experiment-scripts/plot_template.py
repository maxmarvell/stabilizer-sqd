"""<one-line figure description>.

<What this figure shows and which run output(s) it reads.>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scilib.plotting import (
    apply_style,
    plot_band,
    save_figure,
    WONG_BLUE,
    WONG_VERMILION,
)

apply_style()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Path to results.npz")
    p.add_argument("-o", "--output", type=Path,
                   default=Path(__file__).with_name("figure"),
                   help="Output figure stem (no extension). PDF+SVG+PNG written.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data = np.load(args.input)

    fig, ax = plt.subplots(figsize=(6, 4.5))

    # TODO: plotting body. Example:
    # x = data["distances"]
    # plot_band(ax, x, data["means"], np.sqrt(data["variances"]),
    #           color=WONG_BLUE, label="Number-conserving", marker="s")

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.minorticks_on()
    ax.legend(loc="upper right", frameon=True)

    save_figure(fig, args.output)


if __name__ == "__main__":
    main()
