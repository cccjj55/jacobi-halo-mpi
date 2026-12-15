"""Render three snapshots exported by ./build/plate build/fields.csv."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
fields = np.loadtxt(root / "build/fields.csv", delimiter=",").reshape(3, 65, 65)
fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.9), facecolor="#0E1A2A")
fig.subplots_adjust(left=.028, right=.93, bottom=.13, top=.755, wspace=.12)
fig.text(.037, .90, "Plate cooling   /   Fixed edges", color="white", size=20, weight="bold")
fig.text(.037, .82, "65 × 65 grid    •    5-point diffusion stencil    •    normalized temperature excess",
         color="#B3C7E1", size=12)
for step, ax, field in zip([0, 500, 1000], axes, fields):
    img = ax.imshow(field, cmap="inferno", vmin=0, vmax=1, interpolation="nearest")
    ax.axis("off")
    ax.text(.5, -.11, f"Step {step:,}    /    center {field[32, 32]:.3f}",
            transform=ax.transAxes, color="#E9F5FE", ha="center", size=12)
bar = fig.colorbar(img, cax=fig.add_axes([.941, .13, .012, .625]))
bar.ax.tick_params(colors="white", length=0, pad=6)
bar.outline.set_visible(False)
fig.savefig(root / "docs/plate.png", dpi=135)
