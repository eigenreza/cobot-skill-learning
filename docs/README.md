# Technical guide

The project connects imitation learning to a measured control loop in MuJoCo. Start with the [repository overview](../README.md) for the results. Use this guide to find the assumptions, equations and code behind a comparison.

## Read by question

| Question | Document | Implementation |
|---|---|---|
| What does the policy observe, command and count as success? | [Tasks and data](tasks-and-data.md) | [Environment](../cobot/env.py), [task predicates](../cobot/tasks.py), [datasets](../cobot/datasets.py) |
| What distinguishes BC, ACT, Diffusion, Flow and the student? | [Generative policies](generative-policies.md) | [Policies](../cobot/policies.py), [solvers](../cobot/solvers.py), [distillation](../cobot/distillation.py) |
| What changes during practice or helper correction? | [Self-improvement](self-improvement.md) | [Residual practice](../cobot/practice.py), [noise actor](../cobot/noise_practice.py), [helper learning](../cobot/help_seeking.py) |
| How does inference delay affect the action queue? | [Real-time execution](real-time-execution.md) | [Scheduler](../cobot/execution.py), [prefix guidance](../cobot/realtime.py) |
| What is calibrated, and what does a failure alarm mean? | [Failure prediction](failure-prediction.md) | [Monitor](../cobot/monitoring.py) |
| Which distance is constrained, and under which assumptions? | [Safety](safety.md) | [Capsule geometry](../cobot/safety_geometry.py), [projection](../cobot/safety.py), [path filter](../cobot/path_safety.py) |
| How are confidence intervals and paired differences computed? | [Evaluation](evaluation.md) | [Metrics](../cobot/metrics.py), [reporting](../cobot/reporting.py), [extension summaries](../cobot/extension_summaries.py) |
| Which computations run in the browser or as integers? | [Deployment](deployment.md) | [Export](../cobot/export.py), [integer graph](../cobot/integer_graph.py), [live loop](../web/src/Live.tsx), [C++ loop](../cpp/control_loop.cpp) |
| How can the recorded results or full experiments be repeated? | [Reproduction](reproduce.md) | [Task runner](../cobot/cli.py), [experiment configs](../configs/) |

## Keep the experimental comparisons distinct

The standard learning curves compare state-input policies across demonstration counts. The delay study uses a separately trained longer-chunk Flow policy. The one-step student is another trained model. Solver comparisons change numerical integration of a fixed generator. These distinctions determine which baseline belongs in a paired comparison.

Recovery-data training changes the demonstrations. Residual practice changes an added action correction. Noise-space practice changes the generator's initial noise. Helper correction changes the supervised training set and policy weights. Each procedure has its own selection records and frozen comparisons.

Camera models replace privileged object and goal coordinates with visual features, while retaining robot proprioception. Their results and recordings belong to the camera conditions. The live browser executes state-input models. The [model manifest](../web/public/models/available.json) identifies the graph, checkpoint hash, prediction horizon and executed prefix for each live option.

## Follow a result to its evidence

The [result index](../results/README.md) explains the compact records and generated summaries. Each main summary cell has source identifiers for its training-seed records. Extension records include their validation choices and evaluation episodes. Headline rows retain their source identifiers in the summary.

For a numerical comparison, read its condition and input type before its metric. Then check the eligible episode count and whether the interval describes task outcomes, paired differences or repeated timing calls. The [evaluation protocol](evaluation.md#statistics-and-uncertainty) specifies these statistics.

The [references](references.md) explain which parts of each cited method are used. [Third-party notices](../THIRD_PARTY.md) cover software and asset licenses.
