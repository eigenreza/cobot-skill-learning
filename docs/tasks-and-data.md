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
