# Voxel-based classification (TBA4256 final project)

Classify an airborne laser-scanning tile into terrain, buildings and trees. Points are grouped into fixed-size voxels, the voxels are clustered with k-means, and each cluster is named from geometric features and from the echo counts stored in the LAS file.

The Assignment 1 reference is used to choose evaluation objects and to score the result. It is not used to name the clusters.

## Data

The pipeline is written for the tile `32-1-510-215-63.las` (central Trondheim, UTM zone 32N, about 800 m by 600 m, about 21.6 million points).

Place the file here before running (it is git-ignored):

```text
data/32-1-510-215-63.las
```

Labels from Assignment 1 are stored in the extra-bytes field `class`:

| Value | Meaning        |
| ----- | -------------- |
| 1     | low vegetation |
| 2     | terrain        |
| 5     | building       |
| 8     | tree           |

The reference was built from height above ground and an excess-green colour index. Poles, masts, boats and playground equipment above 2.5 m can be labelled building, and the river surface is labelled terrain. The classifier does not read those quantities when it names a cluster. Feature set c does, and the summary marks that comparison as circular.

## Install

Verified on macOS arm64 with Python 3.15 (Python 3.11 or 3.12 also matches the package list).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py --config configs/default.yml
python scripts/run_experiments.py
python scripts/run_final_round.py
python scripts/run_echo_naming.py
python scripts/make_figures.py
python scripts/select_eval_objects.py
python scripts/export_for_cloudcompare.py
```

`main.py` runs the kept configuration and writes:

- `results/classified.las` — every point, with the predicted class
- `results/results_summary.md` — the numbers used in the report
- `results/run_meta.json` — voxel size, feature set and the object scores
- `results/confusion_objects.csv`, `results/confusion_objects_balanced.csv`, `results/confusion_tile.csv`
- `results/cluster_means.csv` — the naming-feature means
- `results/mappings/main_1.0_b+echo.yml` — the cluster names from this run
- `figures/*.png`

In CloudCompare, open `results/classified.las` and colour by `pred`. The fields are `pred` (predicted class, same codes as above, or 0 for other), `class` (the Assignment 1 reference), `cluster` (k-means id) and `correct` (1 when `pred` equals `class`).

## Parameters

`configs/default.yml` is the configuration the pipeline runs. The kept configuration is 1.0 m voxels, k = 8, a 20 m relative-height radius, feature set b+echo, and the `multi_return_frac` naming rule.

| Step | What is set or varied | Role |
| --- | --- | --- |
| Voxelization | size 0.5, 1.0 or 2.0 m; grid or octree; at least 5 points | One sample per occupied cell |
| Features | set a, b, c, b+echo or b+ms | What k-means sees |
| Relative height | radius 20, 40 or 80 m on a 1 m minimum-z raster | Separate ground from roofs |
| k-means | k = 4, 8, 12 or 16; 300 000 voxels; seed 42 | Group the valid voxels |
| Naming | geometric means, and `multi_return_frac` when echo naming is on | Give every cluster a class |
| Evaluation | 20 buildings, 20 trees, 20 terrain rectangles | Score without using the reference to name clusters |

Clustering features in the kept run are linearity, planarity, scattering, omnivariance, anisotropy, eigenentropy, sum_eigen, change_curvature, slope, residual, std_plane, z_range, density_ratio, h_rel, multi_return_frac and nonlast_frac. `multi_return_frac` is the share of points in the voxel with more than one return. `nonlast_frac` is the share that are not the last return. Sum of eigenvalues, omnivariance and the plane residual are log-transformed before the z-score. The echo fractions are not.

Relative height is the voxel centroid z minus the lowest z within `height_radius_m`. That minimum comes from a 1 m minimum-z raster. Before the minimum filter, a cell more than 1.5 m below the median of its finite 3×3 neighbours is replaced by that median. Empty cells stay out of the minimum. Z-range and the 3D/2D density ratio use a vertical cylinder of 3 m.

High and low, for naming, are the two sides of the largest gap in the sorted cluster means. A gap smaller than a fifth of the range is not used. The first matching rule wins:

1. Low relative height and low slope names terrain.
2. A high `multi_return_frac` names a tree. This rule uses the same gap as the other naming features. It does not use the reference composition.
3. High scattering or high omnivariance names a tree.
4. Low vegetation is used only when relative height is low, the slope is not high, scattering is not low and planarity is not high.
5. Every remaining cluster is a building.

A slope near 0.31 rad (18°) is described as a roof pitch. The reason text calls a surface a wall only at 45° or steeper. High linearity adds a note that a 1 m roof voxel is often linear along the scan lines. No cluster is left as other. The rules are also written in `configs/cluster_mapping.yml`. Each run writes the mapping it actually produced under `results/mappings/`.

The evaluation objects are 20 buildings (footprint 50–5000 m²), 20 trees (5–200 m²) and 20 terrain rectangles (10 m by 10 m, at least 90% reference terrain and 20 points/m²), drawn with seed 42. The point-based score weights each point equally, so a large building counts more than a tree. The balanced score draws the same number of points from every object. A second set of 20 objects per class, seed 7, lies at least 30 m from those 60 objects and is used only to choose among later variants. The original 60 objects are then the test set.

## Experiments

`scripts/run_experiments.py` writes one YAML file per run under `configs/experiments/`. Set c is not eligible, because it uses the reference height and colour.

- E1 voxel size 0.5, 1.0 and 2.0 m. A tie keeps 1.0 m.
- E2 feature set a (eigenvalues only), b (the geometric set) and c (adds reference height and ExG).
- E3 number of clusters k = 4, 8, 12 and 16.
- E4a eigen features from the voxel plus its 26 neighbours, against voxel-only features. E4b compares an octree with the fixed grid.
- E5 relative-height radius 20, 40 and 80 m.
- Final round: echo features, one pass of 26-neighbour label smoothing, eigen features from the 2 m parent voxel, and naming by `multi_return_frac`. A more complex variant replaces a simpler one only when the gain in object-balanced macro-F1 on the tuning set is at least 0.02.

## Outputs

`results/`, `figures/` and `configs/experiments/` are produced by the commands above. They are git-ignored. A fresh clone contains the program and this documentation; run the commands above to recreate the tables and figures.

## Credits

IO and DTM code adapted from the author's Assignment 2 repository [3d-digital-modeling-a02](https://github.com/vetlefrigstad/3d-digital-modeling-a02). That repository is not imported at runtime.

The Assignment 2 code, and this DTM, descend from the example code by Gefei Kong in the TBA4256 course repository [3D-digital-modeling-NTNU](https://github.com/Alessiacosmos/3D-digital-modeling-NTNU) (`02-tree_trunk_det/`, MIT licence, copyright 2021–2024 Gefei Kong and Hongchao Fan).

## Licence

MIT. See [LICENSE](LICENSE). The original copyright line is unchanged.
