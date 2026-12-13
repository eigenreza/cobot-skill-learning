# cobot-skill-learning

This project trains a Panda arm to push a T-shaped block and insert a peg in MuJoCo, then runs selected policies in your browser. The experiments measure how demonstration data and action-chunk execution affect success, including improved pushing from training on recovery states.

**[Open the live workspace](https://eigenreza.github.io/cobot-skill-learning/)** · [About, controls and guided experiments](https://eigenreza.github.io/cobot-skill-learning/?view=how)

On a laptop, drag the task object, add inference delay or move a person into the workspace. The physics and trained policy run on your device. On a phone, the site shows recorded episodes and the same result pages.

![A learned policy moves the arm while a hand enters the shared workspace.](web/public/media/live.gif)

## The question

How much expert data does a precise skill need, and what changes when the policy learns from practice, runs with a delay, or shares its workspace with a person?

## Key results

These are separate controlled comparisons. Each row identifies its policy and conditions; the results do not describe one combined controller. An action chunk is a sequence of future tool commands. ACT means Action Chunking with Transformers. Flow and Diffusion generate chunks from noise.

<!-- findings:start -->
| Capability | Measured result (95% intervals) |
|---|---|
| Learning from few demonstrations | From 50 demonstrations, ACT completes 91.0% [87.0, 94.3] of pushes and Diffusion 99.7% [98.7, 100.0] of insertions; Diffusion reaches 98.7% [97.0, 99.7] from 25. |
| Fast generation | Euler Flow completes 99.0% [97.3, 100.0] of insertions with 2 network calls per chunk versus 99.3% [98.0, 100.0] with 8 (paired difference -0.3 pp [-2.0, 1.3]) at median chunk latencies of 0.53 ms [0.45, 0.56] and 2.19 ms [2.12, 2.22] on Intel Core i7-1165G7. |
| Small integer models | On deployment evaluation episodes, INT8 Flow completes 98.3% [96.3, 99.7] of insertions versus float 99.3% [98.0, 100.0] (paired difference -1.0 pp [-2.7, 0.7]), and 79.3% [73.0, 85.7] of pushes versus 75.3% [69.0, 81.3] (paired difference 4.0 pp [-2.7, 10.7]). |
| Tolerance to delay | Insertion success stays within five percentage points of each scheme's own zero-delay level up to 300 ms [300, 300] with real-time chunking, versus 50 ms [0, 50] when waiting for each new chunk. |
| Knowing when it is failing | The monitor flags 89.6% [80.7, 97.3] of failed pushes a median 7.4 s [5.8, 8.8] before timeout, with false alarms in 13.5% [7.5, 19.7] of successful episodes. |
| Sharing the workspace with a person | By 15 s, Barrier reduces any separation violation from 81.3% [76.7, 85.7] to 3.3% [1.3, 5.7]. Completion changes from 75.0% [69.7, 80.3] to 18.7% [12.7, 25.3]. Classic, Barrier and Along path each record 0.0% [0.0, 0.0] violations while moving, versus 81.3% [76.7, 85.7] without a filter. Remaining violations occur at tool speeds at or below 1 cm/s. This sampled tool-speed measure is not a continuous-motion guarantee. |
| Recovery from noisy demonstrations | With 50 noise-injected demonstrations, Flow completes 91.7% [86.7, 95.7] of ordinary pushes (paired change 16.7 pp [11.3, 22.0] from original Flow). With 100 ms actuator delay, it completes 88.0% [83.0, 92.7] (paired change 47.3 pp [39.7, 56.0]). |
| Browser equals Python | The largest observed browser-to-Python action difference is 1.34e-06 across 18 live FP32 graphs in normalized action units. |
<!-- findings:end -->

Brackets show confidence-interval endpoints; pp means percentage points. Task-performance intervals resample training seeds and episodes, preserving episode matches for paired differences. Latency intervals resample recorded calls on one CPU thread from one trained checkpoint. Browser parity is an observed maximum. The [result index](results/README.md) links each comparison to its records and explains their fields.

The recovery-data comparison follows [Laskey et al., DART (CoRL 2017)](https://proceedings.mlr.press/v78/laskey17a.html). It is an ablation over fixed isotropic noise levels, not DART's iterative noise optimization.

## Reading the results

The tables report frozen simulation evaluations: the episode seeds and tested settings are fixed before results are inspected. A trajectory is one successful scripted-expert demonstration; an evaluation episode is one task attempt. Training seeds identify independently trained models. The [protocol settings](results/settings.json) give the seed count, episodes per seed and bootstrap settings.

Success means reaching the task-specific pose tolerances before timeout. Completion in the supplementary tables means the same event, with the stated time limit. Compare methods within the same task, input type, demonstration count and execution condition. The learning curve measures native policies; the INT8 comparison uses its own matched exported-float reference.

A paired interval describes the difference on matched episodes. An interval excluding zero supports a directional difference under the stated bootstrap protocol. An interval containing zero does not establish equal performance. Conditional metrics use their eligible episodes: failures for detection, successes for false alarms, and caught failures for lead time. The [evaluation protocol](docs/evaluation.md) defines these denominators.

The Speed study delays a new action chunk; the Robustness study delays executed commands. Timed model calls, browser frame rate and control rate are separate measurements. Delay tolerance is relative to each scheduler's own zero-delay success and ends at the largest tested qualifying delay. It is not an estimate beyond the tested grid.

## How it works

Scripted controllers use privileged simulator state to collect varied successful demonstrations. The policies learn from those recorded observations and commands. Training, validation, monitor calibration and frozen evaluation use separate seed pools. LeRobot supplies the dataset reader and writer; the policy implementations and experiments are in this repository's PyTorch package.

| Policy | Learned mapping | Action generation |
|---|---|---|
| Baseline (BC) | Behavior cloning fits the expert's next command with squared error. | A multilayer perceptron predicts one command. |
| ACT | A conditional variational transformer reconstructs expert action chunks. | The decoder predicts a chunk with its latent fixed at zero. |
| Diffusion | A conditional network learns a velocity target on a noisy action path. | An ordinary differential equation (ODE) solver follows the learned field from noise to actions. |
| Flow | A network learns the velocity along straight paths from noise to expert actions. | An ODE solver integrates the learned field into an action chunk. |
| One-step | A student learns endpoint and consistency targets from a selected Flow teacher. | One network call predicts the chunk from noise. |

Diffusion and Flow use the same conditional network architecture and observation history. The [method derivation](docs/generative-policies.md) specifies the objectives, sampler equations and differences from the cited reference implementations. A solver step advances action generation; a control tick executes a command in simulated time.

After a chunk is generated, the controller executes a prefix and replans from fresh observations. The diagram separates offline learning from the online feedback loop.

```mermaid
flowchart LR
    A[Expert trajectories] --> B[Train and select policies]
    B --> C[Frozen evaluation]
    B --> D[ONNX export]
    D --> E[Policy predicts a chunk]
    J[Simulator observations] --> E
    E --> F[Action scheduler]
    F --> G[Optional monitor intervention]
    G --> H[Optional separation filter]
    H --> I[MuJoCo physics]
    I --> J
```

The browser runs MuJoCo WebAssembly and ONNX Runtime locally. It observes tool, object and goal poses, joint position and velocity, and the preceding command. The policy uses current and previous observations. The scheduler decides which command is available at each control tick. The loop targets 20 Hz; actual control and frame rates are displayed separately and depend on the device. Model weights remain fixed while you interact.

The monitor compares observation novelty and sampled action disagreement with calibrated thresholds. If enabled, a sustained alarm slows the arm and then hands the episode to a scripted helper. The separation filter modifies commands before physics executes them, under the [stated geometry, motion and tracking assumptions](docs/safety.md). A displayed bubble alone does not enable filtering. Proposed path lines show commands before contact and safety edits, rather than guaranteed trajectories.

Recovery-data collection, residual practice, noise-space practice, helper corrections and one-step distillation are separate offline studies, not required stages of every policy. The live helper does not add training data or update weights. Camera-input policies are evaluated separately and shown in recorded rollouts; the live workspace uses state input and floating-point models.

## Study guide

| Comparison | What changes | Where to read it |
|---|---|---|
| Data efficiency | Demonstration count and policy family, with matched task episodes | [Learning curves and per-seed outcomes](docs/evaluation.md#success-across-data-counts) |
| Generation cost | Solver, integration count or a distilled student | [Generative policies](docs/generative-policies.md), [timing records](results/timing/summary.json) |
| Inference delay | Wait, Switch, Ensemble or Real-time chunking on the longer-chunk Flow policy | [Execution and delay](docs/real-time-execution.md) |
| Practice and help | A residual actor, a noise actor or supervised helper corrections | [Separate learning procedures](docs/self-improvement.md) |
| Recovery data | Expert commands are perturbed during collection; labels remain the expert's intended corrections | [Noisy-expert comparisons](docs/tasks-and-data.md#training-on-recoveries) |
| Failure monitoring | Feature novelty and action disagreement, calibrated on successful episodes | [Scores, calibration and endpoints](docs/failure-prediction.md) |
| Shared workspace | Unfiltered motion, speed scaling, barrier projection or path-preserving braking | [Separation methods and results](docs/safety.md) |
| Camera input | Visual encoder and training recipe, with a matched camera-shift sweep | [Camera policies](docs/generative-policies.md#computer-vision) |
| Deployment arithmetic | ONNX INT8 quantization or a separate integer-arithmetic emulator | [Export and integer computation](docs/deployment.md) |

The [technical guide](docs/README.md) maps these studies to implementation modules. The [interactive guide](https://eigenreza.github.io/cobot-skill-learning/?view=how#experiments) opens controlled examples and explains what to inspect. Interactive attempts use one exported checkpoint and your chosen disturbances; aggregate tables use the frozen evaluation protocol.

## Measured task success

This table compares state-input policies trained on the same demonstration count. The generative policies use the standard Euler sampler; the solver sweep varies that sampler separately. The [evaluation notes](docs/evaluation.md) define conditional metrics, paired comparisons and the minimum sample rule.

<!-- results:start -->
| Task | Policy | Trajectories | Success, 95% interval |
|---|---|---:|---:|
| Insert | BC | 50 | 12.3% [1.3, 21.0] |
| Insert | ACT | 50 | 22.3% [7.3, 36.7] |
| Insert | Diffusion | 50 | 99.7% [98.7, 100.0] |
| Insert | Flow | 50 | 99.3% [98.0, 100.0] |
| Push | BC | 50 | 43.3% [24.3, 59.0] |
| Push | ACT | 50 | 91.0% [87.0, 94.3] |
| Push | Diffusion | 50 | 66.3% [57.3, 74.3] |
| Push | Flow | 50 | 75.0% [69.7, 80.3] |
<!-- results:end -->

![Task success across demonstration counts, with 95% intervals for each policy family.](results/figures/learning.png)

The [full data-count table](docs/evaluation.md#success-across-data-counts) includes every count and the outcomes for each training seed.

## Reproduce

Use Python 3.11 and Node 24. The pinned environment is recorded in `requirements.lock` and `web/package-lock.json`. These commands use CPU wheels for checks and inference. The full instructions cover Windows, Linux and free Kaggle GPU sessions.

On Windows:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install pip==26.3
.venv\Scripts\python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu --no-deps
.venv\Scripts\python -m pip install -r requirements.lock
.venv\Scripts\python -m pip install --no-deps --target .cache/lerobot -r requirements-format.txt
.venv\Scripts\python -m pip install --no-deps -e .
./run.ps1 test
./run.ps1 report --check
npm --prefix web ci
npm --prefix web run build
npm --prefix web run preview
```

On Linux:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install pip==26.3
.venv/bin/python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu --no-deps
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-deps --target .cache/lerobot -r requirements-format.txt
.venv/bin/python -m pip install --no-deps -e .
sh run.sh test
sh run.sh report --check
npm --prefix web ci
npm --prefix web run build
npm --prefix web run preview
```

Run these commands from the repository root. The preview prints the address of the local site and stays running until you stop it. The checkout includes the deployed ONNX models and compact evaluation records, so previewing the site and checking tables require no training.

Rebuild summaries with `sh run.sh report` or `./run.ps1 report`. The [reproduction guide](docs/reproduce.md#choose-a-reproduction-level) separates record verification, local inference and retraining. Raw trajectories and optimizer checkpoints are regenerated by the training workflow. GPU training uses a laptop or free Kaggle sessions; CPU checks and report generation need neither. [Timing records](results/timing/summary.json) name the measured hardware and conditions.

## Tests

Unit testing covers task success, the official dataset round trip, solver equations, action scheduling, monitor calibration, and the conditional separation guarantee. It also runs a small training-to-rollout integration test. Export checks compare PyTorch, ONNX and browser observations and outputs.

Web checks cover keyboard operation, reduced motion, phone layouts, accessibility and the initial download budget. A headless browser executes the learned policy and checks that the arm moves. CI runs CPU checks and verifies that the release files match the signed content audit.

## Repository layout

| Path | Contents |
|---|---|
| `cobot/` | Simulation, training, evaluation, export and report commands |
| `configs/` | Frozen seeds, experiment conditions and recording settings |
| `assets/` | Robot meshes and task scenes |
| `data/cards/` | Dataset provenance and acceptance rules |
| [`results/`](results/README.md) | Episode records, summaries and instructions for tracing a result |
| `web/` | React interface, WebAssembly physics and ONNX models |
| `cpp/` | Fixed-rate ONNX Runtime control loop |
| [`docs/`](docs/README.md) | Technical reading guide, methods and reproduction |
| `tests/` | Numerical and integration checks |

## License

Project source: [MIT](LICENSE). Data and learned weights: [data notice](DATA_NOTICE.md). Third-party models and libraries retain [their own licenses](THIRD_PARTY.md).

Author: Reza Azad Gholami.
