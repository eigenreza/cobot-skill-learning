# cobot-skill-learning

A simulated collaborative robot arm learns precise manipulation skills from a few dozen demonstrations and runs them in real time in your browser. A failure monitor and a separation filter make it aware of its own mistakes and of a person reaching into its workspace.

**Live site:** https://eigenreza.github.io/cobot-skill-learning/

![A learned policy moves the arm while a hand enters the shared workspace.](web/public/media/live.gif)

## Key results

<!-- findings:start -->
| Capability | Measured result (95% intervals) |
|---|---|
| Learning from few demonstrations | From 50 demonstrations, ACT completes 91.0% [87.0, 94.3] of pushes and Diffusion 99.7% [98.7, 100.0] of insertions; Diffusion reaches 98.7% [97.0, 99.7] from 25. |
| Fast generation | Euler Flow completes 99.0% [97.3, 100.0] of insertions with 2 network calls per chunk versus 99.3% [98.0, 100.0] with 8 (paired difference -0.3 pp [-2.0, 1.3]) at median chunk latencies of 0.53 ms [0.45, 0.56] and 2.19 ms [2.12, 2.22] on Intel Core i7-1165G7. |
| Small integer models | On deployment evaluation episodes, INT8 Flow completes 98.3% [96.3, 99.7] of insertions versus float 99.3% [98.0, 100.0] (paired difference -1.0 pp [-2.7, 0.7]), and 79.3% [73.0, 85.7] of pushes versus 75.3% [69.0, 81.3] (paired difference 4.0 pp [-2.7, 10.7]). |
| Tolerance to delay | Insertion success stays within five percentage points of each scheme's own zero-delay level up to 300 ms [300, 300] with real-time chunking, versus 50 ms [0, 50] when waiting for each new chunk. |
| Knowing when it is failing | The monitor flags 89.6% [80.7, 97.3] of failed pushes a median 7.4 s [5.8, 8.8] before timeout, with false alarms in 13.5% [7.5, 19.7] of successful episodes. |
| Sharing the workspace with a person | The barrier filter reduces episodes with a separation violation from 81% [77, 86] to 3% [1, 6], while completion falls from 75% [70, 80] to 19% [13, 25] (classic speed scaling: 28% [22, 33] violations and 64% [56, 71] completion). |
| Browser equals Python | The largest observed browser-to-Python action difference is 1.34e-06 across 16 live FP32 graphs in normalized action units. |
<!-- findings:end -->

Intervals resample training seeds and episodes; paired differences preserve matching episodes. Latency intervals resample recorded calls on one CPU thread from one trained checkpoint. Here pp means percentage points. Browser parity is an observed maximum.

## The question

How much expert data does a precise skill need, and what changes when the policy learns from practice, runs with a delay, or shares its workspace with a person?

## How it works

Scripted experts produce varied successful trajectories in MuJoCo. Behavior cloning and ACT learn commands directly. Diffusion and Flow generate action chunks from noise. A one-step student learns to approximate a selected Flow teacher.

```mermaid
flowchart LR
    A[Expert trajectories] --> B[Imitation policies]
    B --> C[Practice and helper corrections]
    B --> D[One-step distillation]
    B --> E[ONNX export]
    C --> E
    D --> E
    E --> F[Browser control]
    F --> G[Failure monitor]
    F --> H[Separation filter]
    G --> I[MuJoCo physics]
    H --> I
    I --> F
```

The browser runs MuJoCo WebAssembly and ONNX Runtime locally. You can move the task object, push the arm, or bring a hand into its path. The monitor compares observation novelty and action disagreement with calibrated thresholds. The barrier filter changes commands to preserve predicted separation under stated assumptions.

The tasks are pushing a T-shaped block into a target and inserting a peg into a tight fixture. Camera-input policies are evaluated separately and shown in recorded rollouts. The live workspace uses state input.

## Measured task success

Intervals resample training seeds, then evaluation episodes. The [evaluation notes](docs/evaluation.md) define conditional metrics, paired comparisons and the minimum sample rule. The interactive site also shows practice, delay, monitoring, safety and perturbation results.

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

Rebuild summaries from the small episode records with `sh run.sh report` or `./run.ps1 report`. Generate data, train models and repeat the evaluations using [the reproduction guide](docs/reproduce.md). Training uses a laptop GPU. CPU tests and result generation do not require a GPU. [Timing records](results/timing/summary.json) name the hardware and measurement conditions.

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
| `results/` | Compact episode records and generated summaries |
| `web/` | React interface, WebAssembly physics and ONNX models |
| `cpp/` | Fixed-rate ONNX Runtime control loop |
| `docs/` | Methods, equations, references and reproduction |
| `tests/` | Numerical and integration checks |

## Limits and further work

All results come from simulation with scripted experts; real-robot evaluation is further work. Camera-input policies and the one-step student are weaker than the state-input policies. Reinforcement-learning practice does not establish a gain. The separation filter's guarantee holds only under stated assumptions; it is not a certified safety function.

## License

Project source: [MIT](LICENSE). Data and learned weights: [data notice](DATA_NOTICE.md). Third-party models and libraries retain [their own licenses](THIRD_PARTY.md).

Author: Reza Azad Gholami.
