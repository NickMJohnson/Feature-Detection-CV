# Feature Detection and Matching - Project for Computer Vision @ Cornell

Implementation of a Harris corner detector and MOPS (Multi-Scale Oriented Patches) feature matching pipeline in Python.

## Overview

The pipeline takes two images as input and produces a set of matched keypoints between them:

1. **Harris Corner Detection** — Computes per-pixel corner strength using Sobel gradients and a Gaussian-weighted Harris matrix. Scores are thresholded and reduced to local maxima in a 7×7 neighborhood.
2. **MOPS Descriptors** — For each keypoint, extracts a normalized 8×8 patch sampled from a 40×40 rotated window aligned to the gradient orientation.
3. **Ratio Test Matching** — Matches descriptors across image pairs using SSD distance with Lowe's ratio test to filter ambiguous matches.

## Files

| File | Description |
|------|-------------|
| `feature_detection.py` | Core implementation: Harris scoring, corner detection, MOPS descriptors, ratio-test matching |
| `transformations.py` | 2D affine transformation helpers (rotation, translation, scaling matrices) |
| `plot_matches.py` | Visualization utilities for drawing keypoints and match lines |
| `visualize_correspondence.ipynb` | Jupyter notebook for interactive visualization |
| `tests.py` | Unit tests |
| `resources/` | Test image datasets with ground-truth homographies (bikes, wall, graf, leuven, yosemite) |

## Datasets

Each subdirectory under `resources/` contains a sequence of images and ground-truth homography files (`H1toNp`) for evaluating match quality under viewpoint, blur, and lighting changes.

## Dependencies

```
numpy
scipy
opencv-python (cv2)
matplotlib
```

## Usage

Run the Jupyter notebook for interactive visualization:

```bash
jupyter notebook visualize_correspondence.ipynb
```
