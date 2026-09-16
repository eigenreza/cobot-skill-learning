# Data and model notices

Task trajectories are recorded from scripted controllers in MuJoCo. They contain no personal data. The generated state/action records and project policy weights use the project MIT license.

The Panda collision model comes from MuJoCo Menagerie and retains Apache-2.0. Its license is preserved in `assets/robot/LICENSE`. Rendered images depict that model and procedural task geometry.

The camera encoder uses the Apache-2.0 checkpoint `timm/mobilenetv3_small_100.lamb_in1k`. Its source revision and weight hash are recorded with image features. Learned heads and encoder refinements retain that upstream notice.

Raw trajectories and training checkpoints are regenerated with the task runner. Compact measurements and exported browser policies are included with the source. [Third-party notices](THIRD_PARTY.md) identify the software and model licenses.
