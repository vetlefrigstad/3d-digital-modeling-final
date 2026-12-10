# Voxel-based classification (TBA4256 final project)

Classify an airborne laser-scanning tile into terrain, buildings and trees. Points are grouped into fixed-size voxels. Each voxel gets geometric features from its own covariance and from a horizontal neighbourhood. k-means finds the groups. The groups are named afterwards from those geometric features, not from the reference labels.

The reference comes from Assignment 1 and is used only to choose evaluation objects and to score the result.

## Data

The pipeline reads `32-1-510-215-63.las` (central Trondheim, UTM zone 32N, about 800 m by 600 m, about 21.6 million points).

Place the file here before running. It is git-ignored:

```text
data/32-1-510-215-63.las
```

Labels from Assignment 1 are in the extra-bytes field `class`:

| Value | Meaning        |
| ----- | -------------- |
| 1     | low vegetation |
| 2     | terrain        |
| 5     | building       |
| 8     | tree           |

The reference was built from height above ground and an excess-green colour index. The main classifier does not use those quantities. An extra feature set does, and the summary marks that comparison as circular.

## Install

Verified on macOS arm64 with Python 3.15.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py --config configs/default.yml
python scripts/run_experiments.py
python scripts/make_figures.py
python scripts/select_eval_objects.py
python scripts/export_for_cloudcompare.py
```

`main.py` voxelises the tile, classifies it, writes the scores and writes `results/classified.las`. `scripts/run_experiments.py` compares voxel sizes (E1: 0.5, 1.0 and 2.0 m) and feature sets (E2), then redraws the main result at the voxel size with the best macro-F1. A tie keeps 1.0 m. The chosen size is written back to `configs/default.yml`.

In CloudCompare, open `results/classified.las` and colour by `pred`. The fields are:

| Field     | Meaning                                      |
| --------- | -------------------------------------------- |
| `pred`    | predicted class, using the same codes as above, or 0 for other |
| `class`   | Assignment 1 reference                       |
| `cluster` | k-means cluster id                           |
| `correct` | 1 when `pred` equals `class`                 |

## Parameters

`configs/default.yml` is the run that the report uses.

Neighbourhood radii are in metres and do not change with the voxel size. Relative height is `z` minus the lowest `z` within `height_radius_m` (40 m), from a minimum filter on a 1 m raster. A 1 m column under a roof has no returns, so it cannot see the ground. Z-range and the 3D/2D density ratio use a vertical cylinder of `cylinder_radius_m` (3 m). The sphere count is summed on 1 m bins.

k-means is fit on 300 000 valid voxels (seed 42) and the rest are labelled with `predict`. Voxels with fewer than 5 points copy the nearest valid voxel, so every point receives a label.

The naming rules are described in `configs/cluster_mapping.yml`. Each run writes the actual mapping to `results/mappings/`. The summary states which features were used for clustering and which were used for naming.

Terrain rectangles must contain at least 90% reference terrain and at least 20 points/m². That density requirement keeps the river surface out of the 20 rectangles. The river is still reference terrain, which the summary discusses.

## Outputs

`results/results_summary.md` has the parameters, the mappings, the scores and the experiment table. `figures/` has the report figures. Both are produced by the commands above. Point clouds, `.npz` caches and `results/classified.las` are git-ignored.

## Result

E1 selects 1.0 m voxels. Macro-F1 on the 20 objects of each class is 0.353 at 0.5 m, 0.459 at 1.0 m and 0.456 at 2.0 m. The reported method is feature set b at 1.0 m. Object accuracy is 0.510. Building precision is 0.957 and building recall is 0.510: elevated voxels that are only weakly planar stay in the class "other". Set a, the eight eigen features alone, drops to macro-F1 0.160 and names no building cluster. Set c reaches 0.498, but it adds height above the reference terrain and ExG. Those two quantities also built the reference, so set c is not the main result.

## Credits

IO and DTM code adapted from the author's Assignment 2 repository [3d-digital-modeling-a02](https://github.com/vetlefrigstad/3d-digital-modeling-a02). That repository is not imported at runtime.

The Assignment 2 code, and this DTM, descend from the example code by Gefei Kong in the TBA4256 course repository [3D-digital-modeling-NTNU](https://github.com/Alessiacosmos/3D-digital-modeling-NTNU) (`02-tree_trunk_det/`, MIT licence, copyright 2021–2024 Gefei Kong and Hongchao Fan).

## Licence

MIT. See [LICENSE](LICENSE). The original copyright line is unchanged.
