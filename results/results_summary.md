# Results summary

Public repository: https://github.com/vetlefrigstad/3d-digital-modeling-final

## Data

The tile is `32-1-510-215-63.las` (LAS 1.2, point format 3), central Trondheim, UTM zone 32N. This run used 21636394 points. Reference counts in the extra-bytes field `class`: {1: 1897509, 2: 9225420, 5: 7349616, 8: 3163849}.

The Assignment 1 reference was built from height above ground and an excess-green threshold. Poles, masts, boats and playground equipment above 2.5 m can be labelled building, and the river surface is labelled terrain. The main classifier therefore uses geometric features only.

The run covers the whole tile.

## Parameters

Voxel size 1.0 m was selected from E1 by macro-F1 of terrain, building and tree. A numerical tie keeps 1.0 m. Voxels with fewer than 5 points are sparse and receive the label of the nearest valid centroid, so every point has a prediction.

Relative height is the voxel centroid z minus the minimum z inside 40 m, from a minimum filter on a 1 m minimum-z raster. Empty raster cells are +inf and do not win the minimum. A 1 m column under a roof has no laser returns, so a column feature would make a flat roof look like terrain. The wider window still sees the street.

2D z-range is the maximum z minus the minimum z inside a vertical cylinder of radius 3 m, again on the 1 m raster. The 3D/2D density ratio is the number of points in a sphere of that radius divided by the number of points in the vertical cylinder. The sphere count is a sum over 1 m bins, not an exact point query.

Terrain rectangles must be at least 90% reference terrain and at least 20 points/m², so the river surface is not selected.

k-means (k = 8, `n_init` = 10, seed 42) is fit on 300000 valid voxels, or on all of them if fewer are valid, and the remaining voxels are assigned with `predict`.

## Features used for clustering and for naming

Clustering features for the main run (set b): linearity, planarity, scattering, omnivariance, anisotropy, eigenentropy, sum_eigen, change_curvature, slope, residual, std_plane, z_range, density_ratio, h_rel.

Naming features, the same in E1 and in E2a–c: planarity, scattering, omnivariance, slope, h_rel, z_range, density_ratio. High and low are the two sides of the largest gap in the sorted cluster means. A fixed quantile cut through the elevated group, because tree crowns sit slightly above roofs, and left the roof cluster unnamed. The gap follows the break between ground and everything above it. A feature with no gap of at least a fifth of its range is not used as high or low. Height above the reference DTM and ExG are not naming features. In E2c they change the clusters only.

Sum of eigenvalues, omnivariance and the plane residual are log-transformed before the z-score. The other clustering features are z-scored as they are.

## Cluster mapping

| cluster | class | voxels | reason |
| --- | --- | --- | --- |
| 0 | building | 152572 | high planarity (0.726), steep slope (0.308 rad) and high z-range (12.7 m) → building wall |
| 1 | tree | 108797 | high scattering (0.111) or omnivariance (0.0386) and low planarity (0.411) → tree |
| 2 | other | 77991 | no geometric rule matched → other |
| 3 | tree | 37536 | high scattering (0.295) or omnivariance (0.054) and low planarity (0.309) → tree |
| 4 | other | 102870 | no geometric rule matched → other |
| 5 | other | 69660 | no geometric rule matched → other |
| 6 | other | 40757 | no geometric rule matched → other |
| 7 | terrain | 191814 | high planarity (0.785), low slope (0.0598 rad) and low relative height (6.85 m) → terrain |

Naming-feature means:

| cluster | class | planarity | scattering | omnivariance | slope | h_rel | z_range | density_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | building | 0.726 | 0.011 | 0.016 | 0.308 | 14.982 | 12.665 | 0.660 |
| 1 | tree | 0.411 | 0.111 | 0.039 | 0.702 | 15.455 | 13.678 | 0.498 |
| 2 | other | 0.296 | 0.009 | 0.010 | 0.303 | 10.774 | 7.444 | 0.707 |
| 3 | tree | 0.309 | 0.295 | 0.054 | 0.786 | 16.473 | 14.419 | 0.481 |
| 4 | other | 0.293 | 0.027 | 0.019 | 0.996 | 16.433 | 16.190 | 0.339 |
| 5 | other | 0.085 | 0.006 | 0.005 | 0.563 | 15.631 | 12.693 | 0.500 |
| 6 | other | 0.349 | 0.040 | 0.007 | 0.535 | 15.044 | 14.671 | 0.362 |
| 7 | terrain | 0.785 | 0.003 | 0.012 | 0.060 | 6.846 | 3.595 | 0.930 |

Reference composition of each cluster after naming. This table was not used to choose the names.

| cluster | name | low vegetation | terrain | building | tree |
| --- | --- | --- | --- | --- | --- |
| 0 | building | 12495 | 47753 | 87700 | 4624 |
| 1 | tree | 7743 | 13596 | 22058 | 65400 |
| 2 | other | 8958 | 33379 | 32448 | 3206 |
| 3 | tree | 1720 | 3032 | 4977 | 27807 |
| 4 | other | 3067 | 10461 | 42590 | 46752 |
| 5 | other | 2865 | 12404 | 43783 | 10608 |
| 6 | other | 2429 | 4860 | 9908 | 23560 |
| 7 | terrain | 25944 | 144549 | 21246 | 75 |

## Evaluation objects

Twenty objects were requested for each class. Buildings and trees are 8-connected components on a 1 m raster. A cell is on when it holds at least three points of the class and those points are at least half of the cell. The target footprint is 50–5000 m² for buildings and 5–200 m² for trees. If fewer than 20 components fall in that band, the area limits are relaxed and the relaxation is recorded here. Terrain objects are 10 m squares. Objects are spread with farthest-point sampling (seed 42).

- Buildings: 232 components; area 50–5000 m² (113 components)
- Trees: 654 components; area 5–200 m² (450 components)
- Terrain: terrain fraction ≥ 0.90 and density ≥ 20 points/m² (628 rectangles)

The object list is `results/eval_objects.csv`.

## Scores on the selected objects

Overall accuracy 0.510. Macro-F1 0.459. Points inside the objects: 1441434.

| class | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| terrain | 0.384 | 0.464 | 0.420 | 148534 |
| building | 0.957 | 0.510 | 0.666 | 1227532 |
| tree | 0.183 | 0.704 | 0.290 | 57404 |

| reference \ predicted | other | low vegetation | terrain | building | tree |
| --- | --- | --- | --- | --- | --- |
| other | 0 | 0 | 0 | 0 | 0 |
| low vegetation | 2519 | 0 | 804 | 3137 | 1504 |
| terrain | 37545 | 0 | 68895 | 23476 | 18618 |
| building | 331241 | 0 | 109606 | 626362 | 160323 |
| tree | 15221 | 0 | 100 | 1674 | 40409 |

The largest off-diagonal count on the selected objects is reference building predicted as other (331241 points).

## Scores on the whole point set

Overall accuracy 0.548. Macro-F1 0.623. This is a secondary result. The 20 objects are the evaluation the assignment asks for.

| class | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| terrain | 0.759 | 0.664 | 0.708 | 9225420 |
| building | 0.611 | 0.492 | 0.545 | 7349616 |
| tree | 0.566 | 0.672 | 0.615 | 3163849 |

| reference \ predicted | other | low vegetation | terrain | building | tree |
| --- | --- | --- | --- | --- | --- |
| other | 0 | 0 | 0 | 0 | 0 |
| low vegetation | 227032 | 0 | 997414 | 419641 | 253422 |
| terrain | 833821 | 0 | 6127072 | 1775381 | 489146 |
| building | 1905873 | 0 | 944657 | 3614733 | 884353 |
| tree | 931828 | 0 | 2764 | 104391 | 2124866 |

## Experiments

| run | voxel m | set | valid voxels | runtime s | precision terrain | recall terrain | precision building | recall building | precision tree | recall tree | macro-F1 | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1_0.5_b | 0.5 | b | 1876380 | 21.0 | 0.252 | 0.294 | 0.911 | 0.352 | 0.198 | 0.474 | 0.353 | 0.349 |
| E1_1.0_b | 1.0 | b | 781997 | 15.4 | 0.384 | 0.464 | 0.957 | 0.510 | 0.183 | 0.704 | 0.459 | 0.510 |
| E1_2.0_b | 2.0 | b | 246485 | 14.6 | 0.372 | 0.483 | 0.964 | 0.486 | 0.184 | 0.842 | 0.456 | 0.497 |
| E2_1.0_a | 1.0 | a | 781997 | 15.5 | 0.124 | 0.532 | 0.000 | 0.000 | 0.170 | 0.754 | 0.160 | 0.085 |
| E2_1.0_b | 1.0 | b | 781997 | 15.4 | 0.384 | 0.464 | 0.957 | 0.510 | 0.183 | 0.704 | 0.459 | 0.510 |
| E2_1.0_c | 1.0 | c | 781997 | 16.4 | 0.369 | 0.707 | 0.999 | 0.532 | 0.202 | 0.720 | 0.498 | 0.555 |

E1 compared voxel sizes with feature set b and k = 8. Macro-F1 on the selected objects was 0.5 m macro-F1 0.353, 1.0 m macro-F1 0.459, 2.0 m macro-F1 0.456. The chosen size is 1.0 m. A tie in macro-F1 keeps 1.0 m. E2 used the chosen voxel size. set a macro-F1 0.160 (accuracy 0.085), set b macro-F1 0.459 (accuracy 0.510), set c macro-F1 0.498 (accuracy 0.555). Set c adds height above the reference terrain and ExG. Those quantities also built the reference, so a higher score for set c is not taken as the main method.

## Typical errors

- Roof against terrain. Error 60%. Building voxels 2282 (25% called terrain, 32% called other), tree voxels 1692, terrain voxels 2320, mean elevation 21.3 m, mean roof-candidate height 20.1 m.
- Edge of tree and building. Error 77%. Building voxels 7325 (0% called terrain, 69% called other), tree voxels 445, terrain voxels 3430, mean elevation 19.7 m, mean roof-candidate height 22.8 m. Tree and building returns meet in the same window.
- Low reference-building returns. Error 51%. Building voxels 71 (0% called terrain, 80% called other), tree voxels 748, terrain voxels 2031, mean elevation 7.6 m, mean roof-candidate height 5.8 m.
- River and low ground. Error 61%. Building voxels 0 (0% called terrain, 0% called other), tree voxels 0, terrain voxels 1545, mean elevation 0.3 m, mean roof-candidate height not available. The lowest ground is where the river surface was labelled terrain in the reference.

Flat roofs are separated from terrain by relative height, not by the 3 m z-range, because a wide roof is locally flat. Tree edges and building walls can share a voxel. Cars, poles and boats can be reference buildings because of how Assignment 1 was labelled. The river remains reference terrain even when it is not selected as an evaluation rectangle.

## Runtime

Voxel features for the main size took 13.5 s (this is the original compute time, including when it was loaded from the cache). Classification took 3.8 s. The experiment row `runtime_s` is the sum of those two and does not include figure drawing or writing the LAS file.

## Circularity

Feature set c adds height above a DTM built from reference class 2, and mean ExG from the 8-bit colour (`2G - R - B` after shifting the uint16 channels down by 8 bits). The reference itself used height above ground and ExG. Set c is an extra comparison. The reported classification uses set b.

## Reproducing the run

`python main.py --config configs/default.yml` repeats the main classification. `python scripts/run_experiments.py` repeats E1 and E2. The voxel caches and the point cache are local and git-ignored.
