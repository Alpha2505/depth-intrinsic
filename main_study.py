# Geethanjali Ravichandra
# December 13, 2026
# CS 7170 Advanced Perception - Final Project (main study)
#
# main_study.py
# Runs every method on all 20 MIT objects and scores them fairly with a
# 2-fold split: the objects are split into two halves, the settings of each
# method are tuned on one half and tested on the other, and then the halves
# swap. So every object is scored once, with settings that were picked
# without looking at it.
#
# Methods: Retinex, color cue, hue/saturation rule, Combined (no depth),
# grid-tile (no depth, local thresholds), and the two depth rules.
#
# Run: python depth.py --objects <all 20>   (once, fills depth_cache/)
#      python main_study.py
# Output: results/main_study/ (per-object scores, chosen settings, sweep)

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from geometry import load_geometry
from geometry_rules import decompose_grid_tile, decompose_with_geometry
from intrinsic import decompose
from io_utils import list_mit_objects, load_mit_object
from metrics import lmse

DATA = "mit_data/MIT-intrinsic/data"
CACHE = "depth_cache"
BLUR = 2.0  # depth blur before normals, same as the pilot


def grid(**options):
    """Every combination of the given setting values, as a list of dicts."""
    keys = list(options)
    return [dict(zip(keys, values)) for values in itertools.product(*options.values())]


# each method: (function that runs it, list of settings to try)
METHODS = {
    "Retinex": (lambda o, n, p: decompose(o["image"], "retinex", o["mask"], **p),
                grid(retinex_threshold=[0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])),
    "Color cue": (lambda o, n, p: decompose(o["image"], "color", o["mask"], **p),
                  grid(color_threshold=[0.5, 0.75, 1.0, 1.5, 2.0, 3.0])),
    "Hue/sat": (lambda o, n, p: decompose(o["image"], "huesat", o["mask"], **p),
                grid(hue_threshold=[3, 5, 10, 20, 40], sat_threshold=[0.005, 0.01, 0.02, 0.05, 0.1])),
    "Combined": (lambda o, n, p: decompose(o["image"], "combined", o["mask"], **p),
                 grid(color_threshold=[0.75, 1.0, 1.5, 2.0], retinex_threshold=[0.3, 0.5, 0.7, 1.0, 1.5])),
    "Grid-tile": (lambda o, n, p: decompose_grid_tile(o["image"], o["mask"], **p),
                  grid(color_threshold=[0.75, 1.0, 1.5, 2.0], percentile=[90, 95, 98, 99], edge_threshold=[0.05, 0.1, 0.2, 0.4])),
    "Depth (proposal rule)": (lambda o, n, p: decompose_with_geometry(o["image"], n, o["mask"], retinex_fallback=False, **p),
                              grid(color_threshold=[0.75, 1.0, 1.5, 2.0], edge_threshold=[0.3, 0.5, 0.7, 1.0, 1.5], normal_threshold=[0.02, 0.03, 0.05, 0.1])),
    "Depth (pilot rule)": (lambda o, n, p: decompose_with_geometry(o["image"], n, o["mask"], retinex_fallback=True, retinex_threshold=0.3, **p),
                           grid(color_threshold=[0.75, 1.0, 1.5, 2.0], edge_threshold=[0.08, 0.12, 0.2, 0.25], normal_threshold=[0.02, 0.03, 0.05, 0.1])),
}


def score_object(name):
    """LMSE of every method and every setting on one object."""
    obj = load_mit_object(DATA, name)
    _, normals = load_geometry(CACHE, name, BLUR)
    out = {}
    for method, (run, settings) in METHODS.items():
        scores = []
        for p in settings:
            s, r, _ = run(obj, normals, p)
            scores.append(lmse(obj["shading"], obj["reflectance"], s, r, obj["mask"]))
        out[method] = scores
    return name, out


def main():
    """Score everything, do the 2-fold tuning, and save the tables."""
    parser = argparse.ArgumentParser(description="2-fold evaluation of all methods on MIT")
    parser.add_argument("--out", default="results/main_study")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    names = list_mit_objects(DATA)
    folds = [names[0::2], names[1::2]]  # alternate objects in alphabetical order
    print(f"{len(names)} objects; fold A: {', '.join(folds[0])}\n            fold B: {', '.join(folds[1])}")

    # 1. score every setting of every method on every object (in parallel)
    with ProcessPoolExecutor(args.workers) as pool:
        all_scores = dict(pool.map(score_object, names))

    # 2. 2-fold: pick each method's best setting on one half, test on the other
    test_scores = {m: {} for m in METHODS}
    chosen = {m: [] for m in METHODS}
    used = {m: {} for m in METHODS}  # object -> settings it was tested with
    for k, test in enumerate(folds):
        train = folds[1 - k]
        for m, (_, settings) in METHODS.items():
            train_mean = [np.mean([all_scores[n][m][i] for n in train]) for i in range(len(settings))]
            best = int(np.argmin(train_mean))
            chosen[m].append((f"tuned on fold {'AB'[1 - k]}", settings[best], train_mean[best]))
            for n in test:
                test_scores[m][n] = all_scores[n][m][best]
                used[m][n] = settings[best]

    # 3. save and print the results
    methods = list(METHODS)
    with open(os.path.join(args.out, "lmse_2fold.csv"), "w") as f:
        f.write("object," + ",".join(methods) + "\n")
        for n in names:
            f.write(n + "," + ",".join(f"{test_scores[m][n]:.4f}" for m in methods) + "\n")
        f.write("MEAN," + ",".join(f"{np.mean(list(test_scores[m].values())):.4f}" for m in methods) + "\n")

    with open(os.path.join(args.out, "chosen_settings.txt"), "w") as f:
        for m in methods:
            for label, p, train_err in chosen[m]:
                f.write(f"{m:22s} {label}: {p}  (train LMSE {train_err:.4f})\n")

    # settings each object was tested with (make_figures.py uses these)
    with open(os.path.join(args.out, "settings_used.json"), "w") as f:
        json.dump(used, f, indent=1)

    # full sweep: mean over all 20 objects for every setting (for plots, not for picking)
    with open(os.path.join(args.out, "sweep_all_objects.csv"), "w") as f:
        f.write("method,settings,mean_lmse\n")
        for m, (_, settings) in METHODS.items():
            for i, p in enumerate(settings):
                f.write(f'{m},"{p}",{np.mean([all_scores[n][m][i] for n in names]):.4f}\n')

    print("\nMean LMSE on held-out objects (2-fold, lower is better):")
    for m in sorted(methods, key=lambda m: np.mean(list(test_scores[m].values()))):
        wins = sum(test_scores[m][n] <= min(test_scores[x][n] for x in methods) for n in names)
        print(f"  {m:22s} {np.mean(list(test_scores[m].values())):.4f}   best on {wins} objects")
    print(f"\nSaved to {args.out}/")


if __name__ == "__main__":
    main()
