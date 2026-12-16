# Final Project: Does Predicted Depth Help Separate Shading from Reflectance?

**Team:** Geethanjali Ravichandra, Bhavya Teja Vejandla
**Course:** CS 7170 Advanced Perception
**Date:** December 2026
**OS:** macOS 26.6.2 on an Apple M4 MacBook (Python 3.14; Depth Anything 3 runs on the Mac GPU through PyTorch MPS, or on the CPU)
**Time travel days:** None (the final project deadline is hard)

## What this project does

We split an image into **reflectance** (the surface color) and **shading** (the lighting),
assuming `image = reflectance * shading`. Following Tappen, Freeman and Adelson (NIPS 2002), we
take the log of the image, label every image derivative as a reflectance edge or a shading edge,
rebuild the shading from the shading edges with a Poisson solver, and get reflectance = image / shading.

In Project 2 our best labeling rule was the **color cue** (an edge is reflectance if the color
changes across it). It fails on print that changes brightness but not color, like the text on
the MIT tea bags. For the final project we add a **depth cue** from Depth Anything 3 (DA3-BASE,
pretrained, inference only): an edge is reflectance if the color changes, or if it is strong and
the predicted surface is flat there. A strong edge on a curved surface stays shading.

### Methods compared

| Method | Rule for "reflectance edge" |
|---|---|
| Retinex | edge strength above a threshold |
| Color cue | color direction changes across the edge |
| Hue/saturation | hue or saturation changes enough (simpler chromatic rule suggested by the professor) |
| Combined (no depth) | color cue OR Retinex |
| Grid-tile (no depth) | color cue OR Retinex with a separate threshold in each 32x32 block |
| Depth (proposal rule) | color cue OR (strong edge AND flat surface) |
| Depth (pilot rule) | color cue OR Retinex OR (weaker edge AND flat surface) |

Everything is scored with LMSE (Grosse et al., ICCV 2009) on the 20 objects of the MIT Intrinsic
Images dataset. Settings are tuned with a **2-fold split**: tune on 10 objects, test on the other
10, then swap, so every object is scored with settings that never saw it.

## Results (MIT, 20 objects, held-out mean LMSE, lower is better)

| Method | Mean LMSE |
|---|---|
| Depth (proposal rule) | 0.0272 |
| Combined (no depth) | 0.0274 |
| Color cue | 0.0313 |
| Grid-tile | 0.0315 |
| Hue/saturation | 0.0321 |
| Depth (pilot rule) | 0.0357 |
| Retinex | 0.0377 |

The depth rule and Combined are about tied on average; the depth rule is better than Combined on
12 objects, worse on 4 and tied on 4. Both clearly beat the color cue, mostly by fixing the
printed tea bags. We also ran the methods on three of our own photos (no ground truth).

## Files

| File | What's in it |
|---|---|
| `intrinsic.py` | Log derivatives, Retinex / color cue / hue-saturation / Combined rules, Poisson reconstruction, `decompose()` |
| `depth.py` | Runs Depth Anything 3 and caches depth + camera intrinsics in `depth_cache/` |
| `geometry.py` | Surface normals from depth, and the angle between neighboring normals ("is the surface flat here") |
| `geometry_rules.py` | The two depth rules and the grid-tile control |
| `main_study.py` | Every method on all 20 objects with the 2-fold split |
| `make_figures.py` | Figures from the main-study results |
| `photos_study.py` | Runs the methods on our own photos in `photos/` |
| `metrics.py` | LMSE error metric |
| `io_utils.py` | Loading MIT data and photos, sRGB/linear conversion, saving figures |
| `geometry_test.py` | Synthetic sanity check of the depth rule (uses the true depth) |
| `geometry_mit_test.py` | Pilot-study run on 5 objects |
| `synthetic.py`, `evaluate_mit.py` | Project 2 scripts (synthetic scenes, original MIT evaluation), kept as a check |
| `requirements.txt` | Python packages |

## Setup

Nothing needs compiling; everything is Python.

Depth Anything 3 is not on pip, so it is cloned into `third_party/`. We use Python 3.14
(PyTorch and DA3's dependencies have wheels for it). `requirements.txt` only lists what DA3
needs for inference; its 3D export tools (xformers, open3d, pycolmap) are not needed.

```bash
/opt/homebrew/bin/python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
git clone --depth 1 https://github.com/ByteDance-Seed/Depth-Anything-3.git third_party/Depth-Anything-3
```

The DA3-BASE weights (`depth-anything/da3-base` on Hugging Face) download automatically the first
time `depth.py` runs.

MIT Intrinsic Images dataset: http://www.cs.toronto.edu/~rgrosse/intrinsic/downloads.html
(`intrinsic-data.tar.gz`, about 100 MB). Unzip it so the objects are in
`mit_data/MIT-intrinsic/data/` (one folder per object with `diffuse.png`, `shading.png`,
`reflectance.png` and `mask.png`).

`.venv/`, `third_party/`, `mit_data/`, `depth_cache/`, `photos/` and `results/` are not in the repo.

## How to run

```bash
.venv/bin/python depth.py --objects $(ls mit_data/MIT-intrinsic/data)   # depth for all 20 objects (seconds)
.venv/bin/python main_study.py      # 2-fold evaluation of every method -> results/main_study/ (about 1 min)
.venv/bin/python make_figures.py    # charts and example images -> results/main_study/
.venv/bin/python photos_study.py    # our own photos in photos/ -> results/photos/
```

Optional checks:

```bash
.venv/bin/python geometry.py           # normals for 5 objects -> results/pilot/geometry.png
.venv/bin/python geometry_test.py      # synthetic sanity check of the depth rule
.venv/bin/python geometry_mit_test.py  # pilot run on 5 objects -> results/geometry_mit/
.venv/bin/python synthetic.py          # Project 2 synthetic scenes
```

## Not done

- ISD (illuminant spectral direction) cue from the professor's network: left for future work, because it needs access to the network weights and more setup time than we had.
