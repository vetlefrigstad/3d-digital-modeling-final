# Voxel-based classification (TBA4256 final project)

Classify an airborne laser-scanning tile into terrain, buildings and trees. The reported map uses 1.0 m voxels, k-means with k = 8, and a relative height taken over 20 m. Points are grouped into fixed-size voxels. Each voxel gets geometric features from its own covariance and from a horizontal neighbourhood. The groups are named afterwards from those geometric features, not from the reference labels. Every cluster is named terrain, building, tree, or low vegetation when that is clear.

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

`main.py` voxelises the tile, classifies it, writes the scores and writes `results/classified.las`. `scripts/run_experiments.py` runs the comparisons below on the same 20 objects of each class (seed 42). The reported map is the geometric variant with the best macro-F1 on terrain, building and tree. A tie in E1 keeps 1.0 m. The chosen settings are written back to `configs/default.yml`. Set c is not eligible, because it uses the reference height and colour.

| Experiment | What changes |
| ---------- | ------------ |
| E1 | voxel size 0.5, 1.0 and 2.0 m |
| E2 | feature set a (eigen only), b (geometric, the main set) and c (adds reference height and ExG) |
| E3 | number of clusters k = 4, 8, 12, 16 |
| E4a | eigen features from the voxel plus its 26 neighbours, against voxel-only features |
| E4b | octree against the fixed grid |
| E5 | relative-height radius 20, 40 and 80 m |

In CloudCompare, open `results/classified.las` and colour by `pred`. The fields are:

| Field     | Meaning                                      |
| --------- | -------------------------------------------- |
| `pred`    | predicted class, using the same codes as above, or 0 for other |
| `class`   | Assignment 1 reference                       |
| `cluster` | k-means cluster id                           |
| `correct` | 1 when `pred` equals `class`                 |

## Parameters

`configs/default.yml` is the run that the report uses: 1.0 m voxels, k = 8, feature set b, and a relative-height radius of 20 m.

Neighbourhood radii are in metres and do not change with the voxel size. Relative height is `z` minus the lowest `z` within `height_radius_m` (20 m). That minimum comes from a 1 m minimum-z raster. Before the minimum filter, a cell more than 1.5 m below the median of its finite 3×3 neighbours is replaced by that median, so scattered low outliers do not pull the ground down. Empty cells stay out of the minimum. A 1 m column under a roof has no returns, so it cannot see the ground. Z-range and the 3D/2D density ratio use a vertical cylinder of `cylinder_radius_m` (3 m). The sphere count is summed on 1 m bins.

k-means is fit on 300 000 valid voxels (seed 42) and the rest are labelled with `predict`. Voxels with fewer than 5 points copy the nearest valid voxel, so every point receives a label.

Clusters are named from their geometric means only. The first matching rule wins: low relative height and low slope is terrain; high scattering or omnivariance, relative to the other clusters, is tree; low vegetation is used only when a low cluster is clearly rougher than terrain; everything else elevated is a building. Linearity is one of the naming features, because scan lines make many 1 m roof voxels linear rather than planar. A slope of about 0.31 rad (18°) is a roof pitch. The reason text calls a surface a wall only at 45° or steeper. No cluster is left as "other". The rules are written in `configs/cluster_mapping.yml`. Each run writes the actual mapping to `results/mappings/`. The summary states which features were used for clustering and which were used for naming.

Terrain rectangles must contain at least 90% reference terrain and at least 20 points/m². That density requirement keeps the river surface out of the 20 rectangles. The river is still reference terrain, which the summary discusses.

## Outputs

`results/results_summary.md` has the parameters, the mappings, the scores and the experiment table. `figures/` has the report figures. Both are produced by the commands above. Point clouds, `.npz` caches and `results/classified.las` are git-ignored.

## Result

The reported map uses 1.0 m voxels, k = 8, feature set b and a 20 m relative-height radius on the robust minimum-z raster. Object macro-F1 is 0.545 and object accuracy is 0.740. Building recall is 0.755. A balanced score that draws the same number of points from each object has macro-F1 0.730. E1 kept 1.0 m. E5 then chose 20 m over 40 m (macro-F1 0.522) and 80 m (0.517). E3 is best at k = 8. The 26-neighbour features (E4a) and the octree (E4b) did not beat the fixed 1.0 m grid. Set c reaches 0.561 and is not the main result, because it uses height above the reference terrain and ExG. The previous run, which could leave clusters as "other" and used a raw 40 m minimum, had object macro-F1 0.459.

## Credits

IO and DTM code adapted from the author's Assignment 2 repository [3d-digital-modeling-a02](https://github.com/vetlefrigstad/3d-digital-modeling-a02). That repository is not imported at runtime.

The Assignment 2 code, and this DTM, descend from the example code by Gefei Kong in the TBA4256 course repository [3D-digital-modeling-NTNU](https://github.com/Alessiacosmos/3D-digital-modeling-NTNU) (`02-tree_trunk_det/`, MIT licence, copyright 2021–2024 Gefei Kong and Hongchao Fan).

## Licence

MIT. See [LICENSE](LICENSE). The original copyright line is unchanged.
