# Results summary

Public repository: https://github.com/vetlefrigstad/3d-digital-modeling-final

The published map is 1.0 m voxels, k = 8, a 20 m relative-height radius and feature set b+echo with multi_return_frac used in the naming rules. Figures 03–10, figure 13 and `results/classified.las` are this map. Figures 11–12 remain the earlier E1–E5 comparison.

## Data

The tile is `32-1-510-215-63.las` (LAS 1.2, point format 3), central Trondheim, UTM zone 32N. This run used 21636394 points. Reference counts in the extra-bytes field `class`: {1: 1897509, 2: 9225420, 5: 7349616, 8: 3163849}.

The Assignment 1 reference was built from height above ground and an excess-green threshold. Poles, masts, boats and playground equipment above 2.5 m can be labelled building, and the river surface is labelled terrain. The main classifier therefore uses geometric features only.

The run covers the whole tile.

## Parameters

Voxel size 1.0 m was selected from E1 by macro-F1 of terrain, building and tree. A numerical tie keeps 1.0 m. Voxels with fewer than 5 points are sparse and receive the label of the nearest valid centroid, so every point has a prediction.

Relative height is the voxel centroid z minus the minimum z inside 20 m, from a minimum filter on a 1 m minimum-z raster. Before that filter, a cell more than 1.5 m below the median of its finite 3×3 neighbours is replaced by that median. Empty raster cells are +inf and do not win the minimum. A 1 m column under a roof has no laser returns, so a column feature would make a flat roof look like terrain. The wider window still sees the street. On the voxels named terrain, mean relative height was 3.54 m with the raw minimum and 2.06 m after replacing cells more than 1.5 m below their 3×3 median (6800 cells replaced, 190897 terrain voxels). The 3×3 median removes scattered pits. It does not remove the river, which is wider than 3 m, so a 20 m window that reaches the river still keeps terrain a few metres above that minimum.

2D z-range is the maximum z minus the minimum z inside a vertical cylinder of radius 3 m, again on the 1 m raster. The 3D/2D density ratio is the number of points in a sphere of that radius divided by the number of points in the vertical cylinder. The sphere count is a sum over 1 m bins, not an exact point query.

Terrain rectangles must be at least 90% reference terrain and at least 20 points/m², so the river surface is not selected.

k-means (k = 8, `n_init` = 10, seed 42) is fit on 300000 valid voxels, or on all of them if fewer are valid, and the remaining voxels are assigned with `predict`.

## Features used for clustering and for naming

Clustering features for the main run (set b+echo): linearity, planarity, scattering, omnivariance, anisotropy, eigenentropy, sum_eigen, change_curvature, slope, residual, std_plane, z_range, density_ratio, h_rel, multi_return_frac, nonlast_frac.

Naming features for the published map: linearity, planarity, scattering, omnivariance, slope, h_rel, z_range, density_ratio, multi_return_frac. Earlier experiments did not use multi_return_frac to name clusters. High and low are the two sides of the largest gap in the sorted cluster means. A feature with no gap of at least a fifth of its range is not used as high or low. The order is fixed: low relative height and low slope names terrain; a high multi_return_frac, on the large-gap split, names a tree; high scattering or omnivariance names a tree; low vegetation is used only when a low cluster is clearly rough and not steep; every other cluster is a building. A slope near 0.31 rad (18°) is described as a roof pitch. A wall requires a slope of at least 45°. Linearity is included because a 1 m roof voxel is often linear along the scan lines rather than planar. Height above the reference DTM and ExG are not naming features. In E2c they change the clusters only. No cluster is left as other.

Sum of eigenvalues, omnivariance and the plane residual are log-transformed before the z-score. The other clustering features are z-scored as they are.

## Cluster mapping

| cluster | class | voxels | reason |
| --- | --- | --- | --- |
| 0 | building | 93231 | high linearity (0.625), which on a 1 m roof voxel comes from the scan lines rather than from a thin object; relative height 9.01 m, steep slope 0.901 rad (52°) → building wall |
| 1 | tree | 77523 | high multi_return_frac (0.814) relative to the other clusters → tree |
| 2 | building | 90883 | high linearity (0.828), which on a 1 m roof voxel comes from the scan lines rather than from a thin object; relative height 8.89 m, slope 0.426 rad (24°) is a roof pitch, not a wall → building roof |
| 3 | tree | 63319 | high multi_return_frac (0.856) relative to the other clusters → tree |
| 4 | building | 157462 | relative height 10.2 m, slope 0.287 rad (16°) is a roof pitch, not a wall → building roof |
| 5 | tree | 41491 | high scattering (0.284) or omnivariance (0.0533) relative to the other clusters → tree |
| 6 | terrain | 190897 | low relative height (2.06 m) and low slope (0.0535 rad) → terrain |
| 7 | tree | 67191 | high scattering (0.0996) or omnivariance (0.0382) relative to the other clusters → tree |

Naming-feature means:



| cluster | class | linearity | planarity | scattering | omnivariance | slope | h_rel | z_range | density_ratio | multi_return_frac |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | building | 0.625 | 0.357 | 0.018 | 0.015 | 0.901 | 9.007 | 14.669 | 0.358 | 0.352 |
| 1 | tree | 0.595 | 0.318 | 0.087 | 0.032 | 0.788 | 13.035 | 16.469 | 0.361 | 0.814 |
| 2 | building | 0.828 | 0.166 | 0.006 | 0.006 | 0.426 | 8.895 | 9.115 | 0.659 | 0.141 |
| 3 | tree | 0.773 | 0.203 | 0.024 | 0.008 | 0.600 | 11.179 | 14.882 | 0.330 | 0.856 |
| 4 | building | 0.278 | 0.713 | 0.008 | 0.015 | 0.287 | 10.235 | 11.343 | 0.696 | 0.088 |
| 5 | tree | 0.405 | 0.311 | 0.284 | 0.053 | 0.790 | 12.113 | 14.290 | 0.472 | 0.534 |
| 6 | terrain | 0.225 | 0.771 | 0.003 | 0.011 | 0.053 | 2.063 | 3.525 | 0.930 | 0.013 |
| 7 | tree | 0.415 | 0.486 | 0.100 | 0.038 | 0.619 | 9.148 | 10.402 | 0.628 | 0.177 |



Per-cluster mean multi_return_frac for +echo. The class column is the name given without the echo rule, so it can be compared with the mapping above when the rule changes a name.



| cluster | +echo class | multi_return_frac |
| --- | --- | ---: |
| 0 | building | 0.352 |
| 1 | tree | 0.814 |
| 2 | building | 0.141 |
| 3 | building | 0.856 |
| 4 | building | 0.088 |
| 5 | tree | 0.534 |
| 6 | terrain | 0.013 |
| 7 | tree | 0.177 |



multi_return_frac is a naming feature in this run.



Reference composition of each cluster after naming. This table was not used to choose the names.



| cluster | name | low vegetation | terrain | building | tree |
| --- | --- | --- | --- | --- | --- |
| 0 | building | 7526 | 19913 | 48346 | 17446 |
| 1 | tree | 1534 | 1297 | 4608 | 70084 |
| 2 | building | 6340 | 28217 | 53558 | 2768 |
| 3 | tree | 2224 | 4356 | 17113 | 39626 |
| 4 | building | 11398 | 45829 | 98761 | 1474 |
| 5 | tree | 1763 | 3008 | 5160 | 31560 |
| 6 | terrain | 26145 | 151634 | 13066 | 52 |
| 7 | tree | 8291 | 15780 | 24098 | 19022 |

## Evaluation objects

Twenty objects were requested for each class. Buildings and trees are 8-connected components on a 1 m raster. A cell is on when it holds at least three points of the class and those points are at least half of the cell. The target footprint is 50–5000 m² for buildings and 5–200 m² for trees. If fewer than 20 components fall in that band, the area limits are relaxed and the relaxation is recorded here. Terrain objects are 10 m squares. Objects are spread with farthest-point sampling (seed 42).

- Buildings: 232 components; area 50–5000 m² (113 components)
- Trees: 654 components; area 5–200 m² (450 components)
- Terrain: terrain fraction ≥ 0.90 and density ≥ 20 points/m² (628 rectangles)

The object list is `results/eval_objects.csv`.

## Scores on the selected objects

Overall accuracy 0.743. Macro-F1 0.546. Points inside the objects: 1441434.



| class | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| terrain | 0.519 | 0.475 | 0.496 | 148534 |
| building | 0.935 | 0.773 | 0.846 | 1227532 |
| tree | 0.178 | 0.897 | 0.296 | 57404 |



| reference \ predicted | other | low vegetation | terrain | building | tree |
| --- | --- | --- | --- | --- | --- |
| other | 0 | 0 | 0 | 0 | 0 |
| low vegetation | 0 | 0 | 752 | 5201 | 2011 |
| terrain | 0 | 0 | 70602 | 55093 | 22839 |
| building | 0 | 0 | 64673 | 949033 | 213826 |
| tree | 0 | 0 | 24 | 5860 | 51520 |



The largest off-diagonal count on the selected objects is reference building predicted as tree (213826 points).

## Before and after the naming and height changes

The baseline column is the published set-b map (1.0 m, k = 8, radius 20 m, no echo features). The kept column is the map in the tables above.

|  | baseline | kept |
| --- | ---: | ---: |
| object macro-F1 | 0.545 | 0.546 |
| object accuracy | 0.740 | 0.743 |
| balanced macro-F1 | 0.730 | 0.772 |
| balanced accuracy | 0.725 | 0.757 |
| tile accuracy | 0.723 | 0.679 |
| tile macro-F1 | 0.725 | 0.708 |
| terrain F1 | 0.500 | 0.496 |
| building F1 | 0.842 | 0.846 |
| tree F1 | 0.294 | 0.296 |

## Balanced object scores

Point-based scores above give a large building more weight than a tree. This secondary score gives every selected object the same number of points.



Each of the 60 objects contributes 392 randomly drawn points (seed 42, without replacement). Overall accuracy 0.757. Macro-F1 0.772. Points in the sample: 23520.



| class | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| terrain | 0.864 | 0.784 | 0.822 | 8935 |
| building | 0.661 | 0.713 | 0.686 | 7370 |
| tree | 0.743 | 0.887 | 0.809 | 6252 |



| reference \ predicted | other | low vegetation | terrain | building | tree |
| --- | --- | --- | --- | --- | --- |
| other | 0 | 0 | 0 | 0 | 0 |
| low vegetation | 0 | 0 | 66 | 625 | 272 |
| terrain | 0 | 0 | 7001 | 1367 | 567 |
| building | 0 | 0 | 1036 | 5255 | 1079 |
| tree | 0 | 0 | 1 | 703 | 5548 |

## Scores on the whole point set

Overall accuracy 0.679. Macro-F1 0.708. This is a secondary result. The 20 objects are the evaluation the assignment asks for.



| class | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| terrain | 0.799 | 0.682 | 0.736 | 9225420 |
| building | 0.636 | 0.748 | 0.688 | 7349616 |
| tree | 0.566 | 0.916 | 0.699 | 3163849 |



| reference \ predicted | other | low vegetation | terrain | building | tree |
| --- | --- | --- | --- | --- | --- |
| other | 0 | 0 | 0 | 0 | 0 |
| low vegetation | 0 | 0 | 993488 | 575328 | 328693 |
| terrain | 0 | 0 | 6288525 | 2305280 | 631615 |
| building | 0 | 0 | 583923 | 5500267 | 1265426 |
| tree | 0 | 0 | 2190 | 263529 | 2898130 |

## Experiments

| run | voxel m | set | valid voxels | runtime s | precision terrain | recall terrain | precision building | recall building | precision tree | recall tree | macro-F1 | accuracy | balanced macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1_0.5_b | 0.5 | b | 1876380 | 28.0 | 0.224 | 0.531 | 0.882 | 0.766 | 0.285 | 0.112 | 0.432 | 0.712 | 0.491 |
| E1_1.0_b | 1.0 | b | 781997 | 23.0 | 0.397 | 0.467 | 0.920 | 0.784 | 0.183 | 0.707 | 0.522 | 0.744 | 0.722 |
| E1_2.0_b | 2.0 | b | 246485 | 21.0 | 0.283 | 0.586 | 0.936 | 0.661 | 0.181 | 0.842 | 0.485 | 0.657 | 0.724 |
| E2_1.0_a | 1.0 | a | 781997 | 22.7 | 0.124 | 0.532 | 0.884 | 0.395 | 0.170 | 0.754 | 0.342 | 0.421 | 0.609 |
| E2_1.0_b | 1.0 | b | 781997 | 23.0 | 0.397 | 0.467 | 0.920 | 0.784 | 0.183 | 0.707 | 0.522 | 0.744 | 0.722 |
| E2_1.0_c | 1.0 | c | 781997 | 23.8 | 0.528 | 0.466 | 0.923 | 0.831 | 0.200 | 0.715 | 0.561 | 0.784 | 0.739 |
| E3_1.0_k4 | 1.0 | k4 | 781997 | 22.2 | 0.127 | 0.614 | 0.860 | 0.444 | 0.238 | 0.383 | 0.363 | 0.456 | 0.534 |
| E3_1.0_k8 | 1.0 | k8 | 781997 | 23.0 | 0.397 | 0.467 | 0.920 | 0.784 | 0.183 | 0.707 | 0.522 | 0.744 | 0.722 |
| E3_1.0_k12 | 1.0 | k12 | 781997 | 23.8 | 0.163 | 0.936 | 0.981 | 0.470 | 0.000 | 0.000 | 0.304 | 0.497 | 0.367 |
| E3_1.0_k16 | 1.0 | k16 | 781997 | 25.5 | 0.000 | 0.000 | 0.854 | 0.991 | 0.281 | 0.077 | 0.346 | 0.847 | 0.197 |
| E4a_1.0_b26 | 1.0 | b+26 | 781997 | 22.9 | 0.308 | 0.435 | 0.889 | 0.870 | 0.448 | 0.238 | 0.517 | 0.795 | 0.546 |
| E5_1.0_h20 | 1.0 | h20 | 781997 | 17.0 | 0.401 | 0.666 | 0.950 | 0.755 | 0.186 | 0.705 | 0.545 | 0.740 | 0.730 |
| E5_1.0_h40 | 1.0 | h40 | 781997 | 23.1 | 0.397 | 0.467 | 0.920 | 0.784 | 0.183 | 0.707 | 0.522 | 0.744 | 0.722 |
| E5_1.0_h80 | 1.0 | h80 | 781997 | 49.8 | 0.381 | 0.462 | 0.920 | 0.778 | 0.183 | 0.706 | 0.517 | 0.739 | 0.716 |
| E4b_1.0_octree | 1.0 | octree | 1167049 | 24.1 | 0.274 | 0.502 | 0.917 | 0.748 | 0.217 | 0.634 | 0.501 | 0.714 | 0.701 |

E1 compared voxel sizes with feature set b and k = 8. Macro-F1 on the selected objects was 0.5 m macro-F1 0.432, 1.0 m macro-F1 0.522, 2.0 m macro-F1 0.485. The chosen size is 1.0 m. A tie in macro-F1 keeps 1.0 m.

E2 used the chosen voxel size. set a macro-F1 0.342 (accuracy 0.421), set b macro-F1 0.522 (accuracy 0.744), set c macro-F1 0.561 (accuracy 0.784). Set c adds height above the reference terrain and ExG. Those quantities also built the reference, so a higher score for set c is not taken as the main method.

E3 changed only k, with the new naming rule and the E1 voxel size. E3_1.0_k4 macro-F1 0.363, E3_1.0_k8 macro-F1 0.522, E3_1.0_k12 macro-F1 0.304, E3_1.0_k16 macro-F1 0.346.

E4a replaced the voxel eigen features with the same features computed from the voxel plus its 26 neighbours. E4a_1.0_b26 macro-F1 0.517.

E5 changed the radius of the relative-height minimum. E5_1.0_h20 macro-F1 0.545, E5_1.0_h40 macro-F1 0.522, E5_1.0_h80 macro-F1 0.517.

E4b replaced the fixed grid with an octree that splits a voxel into eight while it has more than max_points points and stays above min_size. E4b_1.0_octree macro-F1 0.501.

The reported map is the geometric run with the highest object macro-F1. Set c can score higher, and it is not eligible, because it uses the reference DTM and ExG.

Voxel size, k, the eigen-feature variant and the height radius were chosen by macro-F1 on the same 20 objects that are reported, so those scores are somewhat optimistic.

## Typical errors

- Roof against terrain. Error 35%. Building voxels 5965 (21% called terrain, 0% called other), tree voxels 0, terrain voxels 686, mean elevation 24.2 m, mean roof-candidate height 13.9 m.
- Edge of tree and building. Error 64%. Building voxels 116 (0% called terrain, 0% called other), tree voxels 488, terrain voxels 1378, mean elevation 7.1 m, mean roof-candidate height 24.4 m. Tree and building returns meet in the same window.
- Low reference-building returns. Error 25%. Building voxels 37 (0% called terrain, 0% called other), tree voxels 0, terrain voxels 6987, mean elevation 0.9 m, mean roof-candidate height 4.2 m.
- River and low ground. Error 44%. Building voxels 0 (0% called terrain, 0% called other), tree voxels 0, terrain voxels 1545, mean elevation 0.3 m, mean roof-candidate height not available. The lowest ground is where the river surface was labelled terrain in the reference.

Flat roofs are separated from terrain by relative height, not by the 3 m z-range, because a wide roof is locally flat. Tree edges and building walls can share a voxel. Cars, poles and boats can be reference buildings because of how Assignment 1 was labelled. The river remains reference terrain even when it is not selected as an evaluation rectangle.

## Runtime

Voxel features for the main size took 14.8 s (this is the original compute time, including when it was loaded from the cache). Classification took 2.5 s. The experiment row `runtime_s` is the sum of those two and does not include figure drawing or writing the LAS file.

## Circularity

Feature set c adds height above a DTM built from reference class 2, and mean ExG from the 8-bit colour (`2G - R - B` after shifting the uint16 channels down by 8 bits). The reference itself used height above ground and ExG. Set c is an extra comparison. The reported classification uses set b.

## Reproducing the run

`python main.py --config configs/default.yml` repeats the main classification. `python scripts/run_experiments.py` repeats E1, E2, E3, E4a, E5 and E4b. The voxel caches and the point cache are local and git-ignored. Gaussian mixture was not run.

## Final round: tuning set and held-out test

The 60 objects in `results/eval_objects.csv` are the test set and were not used to choose the configuration in this round. A tuning set of 20 buildings, 20 trees and 20 terrain rectangles was drawn with seed 7, the same size, purity and density rules, and farthest-point sampling. A candidate was dropped when its centroid lay within 30 m of a test footprint, or when the two footprints overlapped. The list is `results/tuning_objects.csv`. Selection notes: buildings 232 components; area 50–5000 m² (42 components); excluded 148 within 30 m; trees 654 components; area 5–200 m² (168 components); excluded 402 within 30 m; terrain terrain fraction ≥ 0.90 and density ≥ 20 points/m² (628 rectangles, 270 beyond 30 m).

The final configuration is chosen on the tuning set by object-balanced macro-F1. A more complex variant replaces a simpler one only when the gain is at least 0.02. Set c stays out of the choice because it uses the reference height and ExG. Voxel size, k, the height radius and the earlier feature variants had already been chosen on the objects that are now the test set, so those published scores are somewhat optimistic. The numbers below were not used to pick those earlier settings. The test column is filled only for the published baseline and for the configuration this round keeps.

`return_number` and `number_of_returns` both take values 1 through 6 (about 3.65 million points have more than one return, and about 1.99 million are not the last return). Set b+echo adds `multi_return_frac` and `nonlast_frac` to the geometric features. The published map also names a cluster tree when its mean `multi_return_frac` is on the high side of the largest gap. That rule does not use the reference. Smoothing is one pass over the 26 occupied neighbours: a voxel changes class only when at least 14 of those neighbours agree on a different class. Multiscale adds the eight eigen features of the 2 m voxel that contains each 1 m voxel.

The macro-F1 values in this table give every object the same weight (392 points were drawn from each test object; the tuning draw uses the same rule and seed 42).

| variant | tuning macro-F1 | test macro-F1 |
| --- | ---: | ---: |
| baseline | 0.740 | 0.730 |
| +echo | 0.761 | — |
| +echo+echonaming | 0.781 | 0.772 |
| +smoothing | 0.751 | — |
| +echo+smoothing | 0.776 | — |
| +multiscale | 0.739 | — |
| E5_1.0_h20 | 0.740 | 0.730 |
| E1_0.5_b | 0.526 | — |
| E1_1.0_b | 0.725 | — |
| E2_1.0_a | 0.623 | — |
| E2_1.0_b | 0.725 | — |
| E2_1.0_c | 0.735 | — |
| E3_1.0_k4 | 0.553 | — |
| E3_1.0_k8 | 0.725 | — |
| E3_1.0_k12 | 0.382 | — |
| E3_1.0_k16 | 0.219 | — |
| E4a_1.0_b26 | 0.582 | — |
| E5_1.0_h40 | 0.725 | — |
| E1_2.0_b | 0.743 | — |
| E5_1.0_h80 | 0.711 | — |
| E4b_1.0_octree | 0.717 | — |

The highest tuning score is +echo+smoothing at 0.776. The kept method is +echo because its tuning object-balanced macro-F1 (0.761) beats every simpler eligible variant by at least 0.02. On the test set, object-balanced macro-F1 is 0.754 and point-based macro-F1 is 0.547. The published baseline remains 1.0 m, k = 8, radius 20 m and set b, with test object-balanced macro-F1 0.730.

Point-based macro-F1, which weights objects by how many points they contain: baseline tuning 0.605, baseline test 0.545; chosen tuning 0.622, chosen test 0.547.

+echo+echonaming has tuning object-balanced macro-F1 0.781, against 0.761 for +echo. The gain is at least 0.02, so echo naming is kept. Its test object-balanced macro-F1 is 0.772 and its point-based macro-F1 is 0.546. Gains of about 0.02 are close to sampling noise, so improvements of that size are small.

Figure `figures/13_before_after.png` shows the set-b baseline on the left and the kept configuration on the right. Figures 03–10 and `results/classified.las` are the kept configuration. Figures 11–12 remain the E1–E5 comparison.
