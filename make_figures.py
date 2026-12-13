# Geethanjali Ravichandra
# December 13, 2026
# CS 7170 Advanced Perception - Final Project (main study)
#
# make_figures.py
# Makes the figures for the slides and report from main_study.py's output:
#   1. mean_lmse.png      - mean held-out LMSE of every method
#   2. depth_vs_combined.png - per object, how much the depth rule beats
#                              (or loses to) Combined
#   3. examples.png       - a few objects where depth helps and where it hurts
# Every image uses the settings that object was actually tested with.
#
# Run: python make_figures.py   (after main_study.py)

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geometry import load_geometry
from geometry_rules import decompose_with_geometry
from intrinsic import decompose
from io_utils import load_mit_object, to_display

DATA = "mit_data/MIT-intrinsic/data"
RES = "results/main_study"
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"


def load_scores():
    """Per-object held-out scores and the method names, from lmse_2fold.csv."""
    rows = list(csv.DictReader(open(os.path.join(RES, "lmse_2fold.csv"))))
    methods = [k for k in rows[0] if k != "object"]
    per_obj = {r["object"]: {m: float(r[m]) for m in methods} for r in rows if r["object"] != "MEAN"}
    return per_obj, methods


def clean_axes(ax):
    """Light grid, no top/right borders."""
    ax.grid(axis="x", alpha=0.25)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def mean_chart(per_obj, methods):
    """Horizontal bars of mean held-out LMSE, best at the top."""
    means = {m: np.mean([per_obj[o][m] for o in per_obj]) for m in methods}
    order = sorted(methods, key=means.get, reverse=True)  # barh draws bottom-up
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(order, [means[m] for m in order], color=BLUE, height=0.6)
    for i, m in enumerate(order):
        ax.text(means[m] + 0.0004, i, f"{means[m]:.4f}", va="center", fontsize=9, color=INK)
    ax.set_xlabel("Mean LMSE on held-out objects (lower is better)", fontsize=9)
    ax.set_xlim(0, max(means.values()) * 1.18)
    ax.tick_params(labelsize=9)
    clean_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "mean_lmse.png"), dpi=180)
    plt.close(fig)


def difference_chart(per_obj):
    """Per object: Combined LMSE minus depth-rule LMSE (positive = depth better)."""
    d, c = "Depth (proposal rule)", "Combined"
    diffs = {o: per_obj[o][c] - per_obj[o][d] for o in per_obj}
    order = sorted(diffs, key=diffs.get)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    colors = [BLUE if diffs[o] > 0 else ORANGE if diffs[o] < 0 else MUTED for o in order]
    ax.barh(order, [diffs[o] for o in order], color=colors, height=0.65)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_xlabel("LMSE of Combined minus LMSE of depth rule\n(right = depth rule better, left = worse)", fontsize=9)
    ax.tick_params(labelsize=8)
    clean_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "depth_vs_combined.png"), dpi=180)
    plt.close(fig)


def example_grid(per_obj, used, objects):
    """Input, normals, and shading from the color cue, Combined and the depth rule."""
    cols = ["Input", "Surface\ndirections", "True\nshading", "Shading:\ncolor cue",
            "Shading:\nCombined", "Shading:\ndepth rule"]
    fig, axes = plt.subplots(len(objects), len(cols), figsize=(12, 2.2 * len(objects)), squeeze=False)
    for r, name in enumerate(objects):
        o = load_mit_object(DATA, name)
        img, mask = o["image"], o["mask"]
        _, n = load_geometry("depth_cache", name, 2.0)
        s_col = decompose(img, "color", mask, **used["Color cue"][name])[0]
        s_com = decompose(img, "combined", mask, **used["Combined"][name])[0]
        s_dep = decompose_with_geometry(img, n, mask, retinex_fallback=False, **used["Depth (proposal rule)"][name])[0]
        ims = [to_display(img, mask), (n * [1, -1, -1] + 1) / 2 * mask[:, :, None], to_display(o["shading"], mask),
               to_display(s_col, mask), to_display(s_com, mask), to_display(s_dep, mask)]
        scores = ["", "", "", per_obj[name]["Color cue"], per_obj[name]["Combined"], per_obj[name]["Depth (proposal rule)"]]
        for c, (im, sc) in enumerate(zip(ims, scores)):
            ax = axes[r][c]
            ax.imshow(np.clip(im, 0, 1), cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if sc != "":
                ax.set_xlabel(f"{sc:.4f}", fontsize=10)
            if r == 0:
                ax.set_title(cols[c], fontsize=11)
            if c == 0:
                ax.set_ylabel(name, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "examples.png"), dpi=150)
    plt.close(fig)


def main():
    """Make all three figures."""
    per_obj, methods = load_scores()
    used = json.load(open(os.path.join(RES, "settings_used.json")))
    mean_chart(per_obj, methods)
    difference_chart(per_obj)
    example_grid(per_obj, used, ["box", "teabag1", "cup1"])  # depth helps, color cue fails, depth hurts
    print(f"Saved figures to {RES}/")


if __name__ == "__main__":
    main()
