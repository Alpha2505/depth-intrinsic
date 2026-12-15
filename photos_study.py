# Geethanjali Ravichandra
# December 14, 2026
# CS 7170 Advanced Perception - Final Project
#
# photos_study.py
# Runs the methods on our own photos, where there is no ground truth, so the
# results are only for looking at. For each photo it runs Depth Anything 3,
# computes surface normals, and splits the photo into reflectance and shading
# with the color cue, the hue/saturation rule, Combined and the depth rule.
# Each method uses the settings that worked best on all 20 MIT objects
# (from results/main_study/sweep_all_objects.csv).
#
# Phone JPEGs are not linear, so load_photo() undoes the sRGB curve first.
# That is only an approximation, because phones also apply their own tone
# curve.
#
# Run: python photos_study.py   (photos in photos/, after main_study.py)

import argparse
import ast
import csv
import os

import numpy as np

from depth import load_model, predict_depth
from geometry import depth_to_normals
from geometry_rules import decompose_with_geometry
from intrinsic import decompose
from io_utils import load_photo, save_comparison, save_grid, save_image, to_display

EXTENSIONS = (".jpg", ".jpeg", ".png")
METHODS = ["Color cue", "Hue/sat", "Combined", "Depth (proposal rule)"]


def best_settings(sweep_csv):
    """Best setting of each method over all 20 MIT objects."""
    best = {}
    for row in csv.DictReader(open(sweep_csv)):
        m, err = row["method"], float(row["mean_lmse"])
        if m in METHODS and (m not in best or err < best[m][1]):
            best[m] = (ast.literal_eval(row["settings"]), err)
    return {m: p for m, (p, _) in best.items()}


def run_methods(image, normals, settings):
    """(shading, reflectance, edges) from every method for one photo."""
    return {
        "Color cue": decompose(image, "color", **settings["Color cue"]),
        "Hue/sat": decompose(image, "huesat", **settings["Hue/sat"]),
        "Combined": decompose(image, "combined", **settings["Combined"]),
        "Depth rule": decompose_with_geometry(image, normals, retinex_fallback=False,
                                              **settings["Depth (proposal rule)"]),
    }


def main():
    """Run every method on every photo and save the figures."""
    parser = argparse.ArgumentParser(description="Run the methods on our own photos")
    parser.add_argument("--photos", default="photos")
    parser.add_argument("--out", default="results/photos")
    parser.add_argument("--sweep", default="results/main_study/sweep_all_objects.csv")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    settings = best_settings(args.sweep)
    for m, p in settings.items():
        print(f"{m:22s} {p}")

    model = load_model()
    overview = []
    names = sorted(f for f in os.listdir(args.photos) if f.lower().endswith(EXTENSIONS))
    for fname in names:
        # depth, normals and every method for this photo
        name = os.path.splitext(fname)[0].replace(" ", "_")
        image = load_photo(os.path.join(args.photos, fname))
        depth, K = predict_depth(model, image)
        normals = depth_to_normals(depth, K, blur_sigma=2.0)
        results = run_methods(image, normals, settings)

        # one detailed figure per photo (reflectance and shading for every method)
        save_comparison(os.path.join(args.out, f"{name}_methods.png"), image, results, title=name)
        save_image(os.path.join(args.out, f"{name}_normals.png"), (normals * [1, -1, -1] + 1) / 2)

        # one row per photo for the overview figure
        overview.append([to_display(image), (normals * [1, -1, -1] + 1) / 2,
                         to_display(results["Color cue"][0]), to_display(results["Combined"][0]),
                         to_display(results["Depth rule"][0]), to_display(results["Depth rule"][1])])
        print(f"Done: {fname}")

    save_grid(os.path.join(args.out, "overview.png"), overview, [os.path.splitext(f)[0] for f in names],
              ["Input", "Surface directions", "Shading: color cue", "Shading: Combined",
               "Shading: depth rule", "Reflectance: depth rule"])
    print(f"Saved to {args.out}/")


if __name__ == "__main__":
    main()
