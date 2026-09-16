# Peg insertion dataset

A held peg is aligned with a randomized fixture and lowered into its opening. The data contains state observations.

The trajectories come from a privileged scripted controller in MuJoCo. Approach side, speed and smooth command noise vary between episodes. Only trajectories that meet the task success predicate are retained. They contain no human recordings or personal information.

The official LeRobot writer stores state/action arrays and episode metadata. The `observation.state` feature follows the order defined in `cobot/env.py`. The `action` feature is a normalized Cartesian command. Smaller training sets use the ordered episode indices in `subsets.json`.

Generation and conversion commands are documented in [reproduction](../../docs/reproduce.md). The [task description](../../docs/tasks-and-data.md) defines the controller, splits and success conditions. Dataset counts and expert acceptance rates are derived from the generation manifests.

The dataset supports controlled robot learning experiments. It does not represent the variation of human teleoperation or physical contact sensing. Discarding unsuccessful expert trajectories changes the distribution of the retained data.

Dataset contents use the project's [MIT license](../../LICENSE). The depicted Panda model retains its upstream Apache-2.0 license. See [data notices](../../DATA_NOTICE.md).
