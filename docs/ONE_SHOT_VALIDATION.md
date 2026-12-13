# Full-trajectory validation of the released one-shot sphere model

The paired evaluation used the same 42,000-update checkpoints, predicted poses, contact patches and static equilibrium shifts. In the original decoder the network could add a three-component force to a finger with zero geometric load. The revised decoder sets that correction to zero on that finger when all three geometric force components are exactly zero. Each arm applies its own force and moment projection and computes the finger surfaces from its final loads. SOFA forces were used for evaluation only.

## Force and shape over eight validation trajectories

Each seed has 10,400 finger-frame observations (eight conditions, frames 1–650, two fingers). Force error is the Euclidean norm of the difference between the predicted and SOFA world-frame force vectors on the sphere. The noncontact subset contains 5,150 observations with SOFA resultant at or below 1 µN. False force is the mean predicted magnitude on that entire subset. The loaded hold metric uses frames 451–650 and SOFA resultant above 1 µN. Entries show original → revised.

| Seed | Full force error (mN) | Noncontact force (mN) | False positives / 5,150 | Loaded hold vector error (mN) | Near-contact node error (µm) | All finger surface nodes, all frames (µm) |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 11.878 → 1.314 | 21.004 → 0.050 | 2,671 → 37 | 0.464 → 0.464 | 37.55 → 36.62 | 99.69 → 143.70 |
| 23 | 9.481 → 1.059 | 16.769 → 0.051 | 2,233 → 81 | 0.635 → 0.635 | 56.19 → 55.44 | 107.05 → 148.68 |
| 47 | 10.893 → 1.661 | 18.447 → 0.038 | 2,676 → 43 | 0.595 → 0.595 | 51.71 → 51.34 | 103.12 → 148.10 |
| Equal-seed mean | 10.751 → 1.344 | 18.740 → 0.047 | 2,526.7 → 53.7 | 0.565 → 0.565 | 48.48 → 47.80 | 103.29 → 146.83 |

The revised model retained all eight grasp outcomes per seed. Near-contact error averages node distances within 3 mm of the reference object on finger-frames with a reference node within 0.1 mm. The all-surface metric includes all 7,104 surface nodes of each finger. The original and revised surfaces coincide where the load is unchanged. At a suppressed load the linear and quadratic displacements vanish, yielding the translated unloaded sag shape on the decoder's movable nodes. The all-surface reconstruction was checked against independently decoded near-node errors.

## Initial settling and missed contacts

During frames 1–100 all 1,600 reference finger-frames were unloaded. The original predictions averaged 60.56, 51.67 and 55.61 mN in this interval for seeds 11, 23 and 47. The revised predictions were zero. This interval accounted for 89.8%, 96.0% and 93.8% of the reduction in summed noncontact force. Its mean all-surface error increased from 542.78 to 842.38 µm across seeds. During frames 101–650 it decreased from 23.38 to 20.37 µm. This pattern is consistent with position supervision rewarding a fictitious force that partly compensates for using an already settled unloaded finger shape during initial settling.

For real loads in (1, 100] µN, the number detected fell from 18/18 in each seed to 1/18, 6/18 and 1/18. A detection requires predicted magnitude above 1 µN. For real loads above 1 mN, the rule introduced 155, 266 and 149 missed contacts out of 4,897 per seed. In the left finger of `d31_m150_c01`, the rule removed all 100 false positives during frames 219–318, while also suppressing the weak preceding contact and the 65.7 µN recontact at frame 319.

The largest suppressed load occurred on the right finger of `d31_m150_c04` at frame 201 (seed 23). SOFA recorded a single loaded sphere sample (1026) against triangle 5302, with a resultant of 8.65 mN. The predicted sphere center was displaced by −233 µm along the closing axis. The closest unloaded finger node was approximately 0.1 µm outside the predicted sphere. Replacing only the center with the recorded value moved the node 232 µm inside the sphere and raised the geometric load from 0 to 6.99 mN. The recorded center was used only in this diagnostic.

Across the three seeds there were 570 seed–finger–frame observations with SOFA load above 1 mN and zero geometric load. Using the recorded center restored a geometric load above 1 µN in 451 (79.1%) and above 1 mN in 300 (52.6%). Among the remaining 119 observations, the unloaded finger triangles intersected the analytic sphere in 42. In the other 77 their closest gap was positive and within SOFA's 50 µm contact distance. These are geometric diagnostics on the sag shape. SOFA uses sphere samples against moving finger triangles. Neither proximity test alone predicts the reference load.

## Training duration

At each checkpoint we replayed the original additive decoder at the same 65 frames per validation condition (1, 11, …, 641). The 521 unloaded finger-frames in this subsample give the following mean predicted forces in mN.

| Seed | 4,200 updates | 14,000 | 28,000 | 42,000 |
|---|---:|---:|---:|---:|
| 11 | 15.76 | 23.08 | 23.23 | 24.08 |
| 23 | 17.79 | 13.33 | 14.22 | 19.53 |
| 47 | 15.50 | 22.17 | 23.00 | 21.29 |

All three seeds already showed substantial noncontact loads at 4,200 updates. Their final values exceeded their initial values, with intermediate decreases in two seeds. The separately trained 4,200-update transient model used a different contact law, unloaded sag profile and right-hand gate. Its 0.559 mN full-validation noncontact average cannot isolate the effect of training duration.

These are paired results on a previously examined validation split. The revised inference rule was selected using validation. Previously published test and friction-holdout measurements describe the original model. The revised model has no new holdout measurement.
