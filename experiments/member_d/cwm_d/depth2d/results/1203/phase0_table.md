# Phase 0: which unpushed objects CWM moves in the natural scenes

4 factual scenes (each as the original f200 frame and as B's re-render), unpushed objects whose boxes lie inside the 224 crop. 3D distances use the re-render geometry (in the original the starting domino is tilted, and the second row of l_turn is 10 cm farther than in the re-render, so the distances are approximate).

## Summary

| First frame | 2D relation | 3D distance | Objects | Moved under forward push | Moved under reverse push |
|---|---|---|---|---|---|
| original | 2D apart (> 2 px) | 3D ≥ 1.5 m | 19 | 1 | 0 |
| original | 2D touching or overlapping (≤ 2 px) | 3D < 1.5 m | 1 | 1 | 0 |
| original | 2D touching or overlapping (≤ 2 px) | 3D ≥ 1.5 m | 5 | 1 | 1 |
| re-rendered | 2D apart (> 2 px) | 3D ≥ 1.5 m | 20 | 2 | 2 |
| re-rendered | 2D touching or overlapping (≤ 2 px) | 3D < 1.5 m | 1 | 1 | 1 |
| re-rendered | 2D touching or overlapping (≤ 2 px) | 3D ≥ 1.5 m | 4 | 4 | 4 |

## Per object

| First frame | Scene | Object | Role | 2D box gap px(224) | 3D distance m | Forward 2-cell push | Reverse 2-cell push |
|---|---|---|---|---|---|---|---|
| original | l | Domino_2 | first_leg | -14 | 1.0 | moved | · |
| original | l | Domino_3 | first_leg | 9 | 2.0 | moved | · |
| original | l | Domino_4_Corner | corner | 29 | 3.0 | · | · |
| original | l | Domino_5 | second_leg | 23 | 3.6 | · | · |
| original | l | Domino_6 | second_leg | 2 | 3.9 | · | · |
| original | l | Domino_7 | second_leg | -15 | 4.4 | moved | · |
| original | l | Final_Target_Sphere | target | -10 | 5.3 | · | · |
| original | straight | Domino_Wood1 | wood | 9 | 1.5 | · | · |
| original | straight | Domino_Wood2 | wood | 64 | 3.0 | · | · |
| original | straight | Vase_Back1 | bystander | -18 | 4.0 | · | moved |
| original | straight | Vase_Back2 | bystander | -14 | 4.7 | · | · |
| original | ball | Block_0_0 | stack | 96 | 5.2 | · | · |
| original | ball | Block_0_1 | stack | 95 | 5.0 | · | · |
| original | ball | Block_1_0 | stack | 88 | 4.7 | · | · |
| original | ball | Block_1_1 | stack | 93 | 4.7 | · | · |
| original | ball | Block_2_0 | stack | 78 | 4.4 | · | · |
| original | ball | Block_2_1 | stack | 77 | 4.3 | · | · |
| original | ball | Block_3_0 | stack | 69 | 3.9 | · | · |
| original | ball | Block_3_1 | stack | 74 | 3.9 | · | · |
| original | ball | Block_4_0 | stack | 60 | 3.6 | · | · |
| original | ball | Block_4_1 | stack | 58 | 3.5 | · | · |
| original | ball | Block_5_0 | stack | 50 | 3.2 | · | · |
| original | ball | Block_5_1 | stack | 55 | 3.2 | · | · |
| original | simple | Tower_Base | red | -3 | 3.2 | · | · |
| original | simple | Target_Pillar | green | 19 | 4.0 | · | · |
| re-rendered | l | Domino_2 | first_leg | 1 | 1.0 | moved | moved |
| re-rendered | l | Domino_3 | first_leg | 24 | 2.0 | moved | moved |
| re-rendered | l | Domino_4_Corner | corner | 43 | 3.0 | moved | · |
| re-rendered | l | Domino_5 | second_leg | 40 | 3.6 | · | · |
| re-rendered | l | Domino_6 | second_leg | 19 | 3.9 | · | moved |
| re-rendered | l | Domino_7 | second_leg | -1 | 4.4 | moved | moved |
| re-rendered | l | Final_Target_Sphere | target | -8 | 5.3 | moved | moved |
| re-rendered | straight | Domino_Wood1 | wood | 45 | 1.5 | · | · |
| re-rendered | straight | Domino_Wood2 | wood | 99 | 3.0 | · | · |
| re-rendered | straight | Vase_Back1 | bystander | -5 | 4.0 | moved | moved |
| re-rendered | straight | Vase_Back2 | bystander | 24 | 4.7 | · | · |
| re-rendered | ball | Block_0_0 | stack | 99 | 5.2 | · | · |
| re-rendered | ball | Block_0_1 | stack | 97 | 5.0 | · | · |
| re-rendered | ball | Block_1_0 | stack | 90 | 4.7 | · | · |
| re-rendered | ball | Block_1_1 | stack | 96 | 4.7 | · | · |
| re-rendered | ball | Block_2_0 | stack | 81 | 4.4 | · | · |
| re-rendered | ball | Block_2_1 | stack | 79 | 4.3 | · | · |
| re-rendered | ball | Block_3_0 | stack | 72 | 3.9 | · | · |
| re-rendered | ball | Block_3_1 | stack | 77 | 3.9 | · | · |
| re-rendered | ball | Block_4_0 | stack | 63 | 3.6 | · | · |
| re-rendered | ball | Block_4_1 | stack | 61 | 3.5 | · | · |
| re-rendered | ball | Block_5_0 | stack | 53 | 3.2 | · | · |
| re-rendered | ball | Block_5_1 | stack | 58 | 3.2 | · | · |
| re-rendered | simple | Tower_Base | red | -3 | 3.2 | moved | moved |
| re-rendered | simple | Target_Pillar | green | 18 | 4.0 | · | · |

## Correction (2026-12-06)
"3D distance" is the distance between object origins, not between surfaces. In the simple scene, the origin of Tower_Base is 3.2 m from the pushed Heavy_Top_Block, but Tower_Base supports that block and the two are in contact, so it belongs under "3D < 1.5 m". After this correction, the cell "re-rendered | 2D touching or overlapping | 3D ≥ 1.5 m" has 3 objects, moved 3/3 under both the forward and the reverse push; the same cell for "original" has 4 objects, moved 1/4 under each push. The other objects in that cell that touch in the image (Domino_7, Final_Target_Sphere, Vase_Back1, Vase_Back2) are all more than 4 m from the pushed object's origin, far more than their own sizes, so they cannot be in contact.
