# Tasks and trajectory data

This robot learning study trains control policies from scripted trajectories. The robot is a seven-joint Panda arm from MuJoCo Menagerie. Both tasks use the same Cartesian tool controller and physics timestep. The model is reduced to compact collision geometry for consistent native and browser simulation.

## Pushing and insertion

Pushing starts with a T-shaped object and a target pose on the table. Success requires both position and yaw error to satisfy their tolerances. The tool approaches behind the object and pushes toward the target. The target and initial object pose vary between episodes.

Insertion holds a cylindrical peg at the tool and moves it into a square opening formed by collision walls. The fixture position varies. Success requires sufficient depth with bounded lateral and angular error. Contact forces are recorded rather than replacing contact with a geometric animation.

The shared-workspace condition adds a capsule arm and hand to pushing. Scripted paths reach, pass through or pause near the work. Human geometry is procedural. No human scan or motion-capture dataset is used.

Task constants are defined in `cobot/tasks.py`. Scene geometry is in `assets/push.xml` and `assets/insert.xml`. [Safety](safety.md) describes the separation model and its assumptions.

## Privileged scripted experts

The controllers read simulator state, including object and fixture poses. They are scripted experts, not recordings of people. Their demonstrations vary the approach side and speed. Smooth action noise creates variation within each strategy.

For pushing, the expert first moves to a side-dependent approach position, aligns behind the stem, lowers the pusher, and steers the block. For insertion, it approaches from either lateral side, aligns above the opening, and descends. Only successful trajectories enter training. The result report includes attempted and discarded episodes.

This is learning from demonstration using synthetic labels. It supports a controlled comparison of imitation learning methods. It does not measure how many human demonstrations a physical robot would need.

## Stored observations and actions

State observations contain tool position, object position, target position and a sine/cosine yaw representation. They also contain arm joint positions and velocities, followed by the preceding normalized Cartesian command. Actions are bounded Cartesian increments interpreted by the shared low-level controller.

A two-observation history is constructed during training. At episode start the current observation is repeated. Action chunks are padded by repeating the last action at an episode boundary. They never cross into another trajectory.

Pushing also includes a fixed-camera RGB image. Mild color and lighting randomization is independent of physical initial-state sampling. This visual domain randomization varies appearance while preserving the task labels. The camera policy receives images and proprioception, meaning the arm's own joint state and previous command. Privileged object and goal coordinates are not fed to its image encoder.

## Reusable format and splits

The trajectories are exported with the official [LeRobot dataset writer](https://huggingface.co/docs/lerobot/lerobot-dataset-v3). State and action arrays are stored with episode metadata in Parquet. Camera frames use the format's image feature. The official reader is tested for exact state/action round trips.

The dataset-format package is isolated from its unrelated training dependencies. This project uses its writer and reader only. The policies and experiments are implemented in the `cobot` package.

The smaller training sets are prefixes of the ordered successful trajectories. Their episode indices are stored in `subsets.json`. Validation, conformal calibration and evaluation use disjoint seed pools. Practice and adaptation have separate pools. Hash checks detect changes to the frozen files.

The dataset cards are [pushing](../data/cards/push.md) and [insertion](../data/cards/insert.md). Commands in [reproduction](reproduce.md) regenerate the raw trajectories and reusable exports. The raw datasets are kept outside the small source distribution.

## Expert corrections under command noise

The noisy-expert study adds isotropic Gaussian noise to each executed pushing command. The expert sees the resulting state and supplies the next correction. Training targets are the intended expert commands before the added noise. Applied commands are also stored so that the disturbance can be checked independently.

This uses the data-collection principle of [DART](https://proceedings.mlr.press/v78/laskey17a.html). Noise strength is selected on validation rollouts from a fixed grid. It does not implement DART's iterative covariance estimate. The original controller, task endpoints and training update count are unchanged. Successful trajectories form nested training subsets, and all collection failures remain in the attempt record.

## Training on recoveries

Command noise is the standard deviation in normalized action units. It perturbs commands during demonstration collection; the learned policy still targets the clean expert corrections. It is distinct from observation noise during evaluation and from the random input of a generative sampler.

In the table, `nominal` uses ordinary task dynamics. `barrier` and `path` add the corresponding separation filter. `actuator_delay_ms` delays applied commands. `state_noise_std_m` perturbs observed positions. Mass, friction and size entries multiply their nominal values; a multiplier of one leaves that property unchanged. Each row changes only its named evaluation condition.

<!-- noisy-results:start -->
| Expert command noise | Accepted trajectories | Attempts | Discarded attempts |
|---:|---:|---:|---:|
| 0.05 | 200 | 206 | 6 |
| 0.15 | 200 | 210 | 10 |
| 0.3 | 200 | 229 | 29 |

| Trajectories | Command noise | Mean validation completion | Nominal validation completion | Selected |
|---:|---:|---:|---:|---|
| 50 | 0.05 | 78.9% | 83.3% | No |
| 50 | 0.15 | 82.2% | 88.9% | No |
| 50 | 0.3 | 83.0% | 88.9% | Yes |
| 200 | 0.05 | 81.5% | 88.9% | No |
| 200 | 0.15 | 90.2% | 96.7% | Yes |
| 200 | 0.3 | 89.6% | 97.8% | No |

Validation scores average the declared nominal and perturbation conditions. They select one noise level per trajectory count before frozen evaluation.

| Trajectories | Evaluation condition | Original completion | Noisy-expert completion | Paired change |
|---:|---|---:|---:|---:|
| 50 | nominal | 75.0% [69.7, 80.3] | 91.7% [86.7, 95.7] | 16.7 pp [11.3, 22.0] |
| 50 | barrier | 18.7% [12.7, 25.3] | 25.3% [20.0, 31.0] | 6.7 pp [-1.0, 15.0] |
| 50 | path | 63.3% [57.0, 70.0] | 81.7% [75.3, 88.0] | 18.3 pp [9.3, 26.7] |
| 50 | actuator_delay_ms-50 | 65.7% [53.7, 75.7] | 90.3% [85.7, 94.3] | 24.7 pp [11.7, 39.0] |
| 50 | actuator_delay_ms-100 | 40.7% [33.3, 47.7] | 88.0% [83.0, 92.7] | 47.3 pp [39.7, 56.0] |
| 50 | actuator_delay_ms-200 | 29.7% [23.0, 36.0] | 85.7% [80.3, 91.0] | 56.0 pp [46.7, 66.0] |
| 50 | state_noise_std_m-0.002 | 76.7% [70.0, 82.3] | 90.3% [86.3, 94.0] | 13.7 pp [8.3, 19.3] |
| 50 | state_noise_std_m-0.005 | 68.3% [62.0, 75.0] | 86.3% [81.0, 91.0] | 18.0 pp [11.7, 25.0] |
| 50 | state_noise_std_m-0.01 | 40.3% [30.0, 49.7] | 64.3% [57.7, 71.0] | 24.0 pp [11.3, 38.3] |
| 50 | friction_multiplier-0.25 | 73.3% [67.0, 80.3] | 90.0% [85.3, 94.0] | 16.7 pp [10.0, 23.7] |
| 50 | friction_multiplier-0.5 | 75.0% [68.7, 81.0] | 91.3% [85.7, 95.7] | 16.3 pp [11.0, 21.3] |
| 50 | friction_multiplier-1.5 | 75.0% [68.7, 80.7] | 92.0% [87.3, 95.7] | 17.0 pp [12.0, 22.0] |
| 50 | mass_multiplier-0.5 | 75.0% [69.3, 80.7] | 91.3% [85.7, 95.7] | 16.3 pp [11.0, 21.7] |
| 50 | mass_multiplier-1.5 | 75.0% [68.7, 81.0] | 92.0% [87.3, 96.0] | 17.0 pp [12.0, 22.3] |
| 50 | mass_multiplier-2.0 | 75.3% [69.3, 81.0] | 91.0% [86.3, 95.0] | 15.7 pp [10.7, 20.7] |
| 50 | size_multiplier-0.85 | 64.3% [56.7, 71.7] | 76.3% [69.3, 83.3] | 12.0 pp [2.7, 23.3] |
| 50 | size_multiplier-1.15 | 51.3% [45.0, 57.7] | 63.3% [57.7, 69.0] | 12.0 pp [6.3, 17.7] |
| 50 | size_multiplier-1.3 | 28.3% [21.0, 35.3] | 37.7% [31.7, 43.7] | 9.3 pp [3.3, 15.3] |
| 200 | nominal | 76.3% [66.3, 84.7] | 94.0% [91.0, 96.7] | 17.7 pp [9.7, 26.7] |
| 200 | barrier | 18.7% [14.0, 23.7] | 25.0% [18.0, 32.0] | 6.3 pp [-1.7, 14.0] |
| 200 | path | 63.0% [56.7, 69.3] | 84.3% [80.0, 88.3] | 21.3 pp [14.7, 28.0] |
| 200 | actuator_delay_ms-50 | 67.3% [58.7, 76.0] | 95.0% [92.0, 97.3] | 27.7 pp [19.7, 35.3] |
| 200 | actuator_delay_ms-100 | 52.7% [44.7, 61.0] | 93.0% [89.7, 96.0] | 40.3 pp [33.0, 48.3] |
| 200 | actuator_delay_ms-200 | 32.3% [26.3, 38.7] | 86.7% [82.7, 90.7] | 54.3 pp [47.7, 60.7] |
| 200 | state_noise_std_m-0.002 | 74.7% [67.7, 82.0] | 93.3% [90.3, 96.0] | 18.7 pp [12.0, 25.3] |
| 200 | state_noise_std_m-0.005 | 63.3% [54.3, 73.3] | 86.7% [82.7, 90.3] | 23.3 pp [12.7, 33.3] |
| 200 | state_noise_std_m-0.01 | 32.3% [25.7, 39.7] | 58.0% [49.3, 67.7] | 25.7 pp [18.0, 33.7] |
| 200 | friction_multiplier-0.25 | 72.3% [63.0, 80.3] | 92.7% [89.7, 95.3] | 20.3 pp [13.0, 29.0] |
| 200 | friction_multiplier-0.5 | 74.7% [64.7, 82.7] | 93.7% [90.7, 96.3] | 19.0 pp [11.3, 28.0] |
| 200 | friction_multiplier-1.5 | 73.0% [63.7, 81.0] | 94.3% [91.7, 96.7] | 21.3 pp [13.3, 30.3] |
| 200 | mass_multiplier-0.5 | 75.7% [66.0, 83.7] | 94.0% [91.0, 96.7] | 18.3 pp [10.7, 27.0] |
| 200 | mass_multiplier-1.5 | 75.7% [65.3, 84.3] | 93.0% [90.0, 95.7] | 17.3 pp [9.0, 26.7] |
| 200 | mass_multiplier-2.0 | 75.3% [65.3, 83.7] | 93.0% [90.0, 95.7] | 17.7 pp [9.7, 27.0] |
| 200 | size_multiplier-0.85 | 61.0% [54.7, 67.0] | 66.7% [61.3, 72.0] | 5.7 pp [0.0, 11.3] |
| 200 | size_multiplier-1.15 | 53.7% [46.3, 60.7] | 67.0% [61.0, 72.3] | 13.3 pp [7.7, 19.3] |
| 200 | size_multiplier-1.3 | 26.3% [19.7, 33.0] | 40.0% [34.3, 45.7] | 13.7 pp [6.7, 21.7] |

All frozen estimates use three training seeds, 100 paired episodes per seed and hierarchical 95% intervals. The nominal row reports the cost, if any, in ordinary conditions. Each perturbation is evaluated separately.

| Trajectories / filter | Original violations by 15 s | Noisy-expert violations by 15 s | Original moving violations by 15 s | Noisy-expert moving violations by 15 s | Original completion by 25 s | Noisy-expert completion by 25 s |
|---|---:|---:|---:|---:|---:|---:|
| 50 / barrier | 3.3% [1.3, 5.7] | 2.7% [1.0, 4.7] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 64.0% [50.0, 80.3] | 67.0% [60.7, 73.3] |
| 50 / path | 24.7% [19.3, 30.0] | 24.7% [20.0, 29.7] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 70.3% [64.0, 76.7] | 91.0% [86.0, 95.3] |
| 200 / barrier | 4.7% [2.0, 8.3] | 2.3% [0.3, 5.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 60.0% [51.3, 68.0] | 77.7% [69.7, 86.0] |
| 200 / path | 31.0% [23.7, 38.7] | 23.7% [19.0, 28.3] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 69.0% [60.3, 76.7] | 94.0% [91.3, 96.3] |

All 18 training runs used 1068.0 seconds of timed updates on NVIDIA GeForce GTX 1650 Ti with Max-Q Design. Collection used 565.6 seconds summed across workers and all attempts.

![Paired recovery-training comparisons](../results/figures/noisy-experts.png)
<!-- noisy-results:end -->
