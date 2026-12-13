# Reproducing the experiments

The task runner generates trajectories and trains policies. It evaluates each fixed condition on held-out episodes. The compact result records can rebuild the figures without repeating training. Full training uses a personal CUDA GPU. Tests and inference also run on a CPU. The training commands use one GPU and do not use an HPC scheduler.

## Choose a reproduction level

| Goal | Inputs already in the checkout | Work required |
|---|---|---|
| Inspect methods and results | Documentation, compact records and figures | Read the [technical guide](README.md) and [result index](../results/README.md). |
| Recompute reported tables | Compact episodes and timing calls | Install Python dependencies, then run the checks below. No training is needed. |
| Run the interactive site locally | Exported ONNX graphs, physical scenes and recordings | Install the JavaScript dependencies, build, then preview. No Python or training is needed for this path. |
| Repeat training and evaluation | Configurations, frozen seeds and source code | Generate trajectories, train checkpoints, evaluate and collect the outputs in the order below. |

Run all commands from the repository root. `./run.ps1` selects the Windows environment's Python, and `sh run.sh` selects the Linux environment's Python. Commands that rebuild reports write derived files; their `--check` forms only compare them with recomputed values.

## Windows environment

Use Python 3.11 and Node.js 24. Create an isolated Python environment from the repository root:

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install pip==26.3
.venv/Scripts/python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements.lock
.venv/Scripts/python.exe -m pip install --no-deps --target .cache/lerobot -r requirements-format.txt
.venv/Scripts/python.exe -m pip install --no-deps -e .
npm --prefix web ci
./run.ps1 verify-splits
./run.ps1 test
```

The separate format install isolates the pinned LeRobot reader and writer. Its full training stack is not installed. Other dependencies are pinned in the main lock file.

## Linux environment

Install Python 3.11, Node.js 24 and system OpenGL libraries. Headless rendering needs EGL or OSMesa. Then run:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install pip==26.3
.venv/bin/python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-deps --target .cache/lerobot -r requirements-format.txt
.venv/bin/python -m pip install --no-deps -e .
npm --prefix web ci
export MUJOCO_GL=egl
sh run.sh verify-splits
sh run.sh test
```

These commands select the [official CUDA 12.8 builds](https://pytorch.org/get-started/previous-versions/#v291), matching the measured laptop environment. For CPU-only checks, replace `cu128` with `cpu` in the wheel index. The lock accepts the same package versions with either CPU or CUDA builds.

## Verify the committed results

After installing the Python environment, run:

```powershell
./run.ps1 verify-splits
./run.ps1 test
./run.ps1 audit-records --complete
./run.ps1 report --check
./run.ps1 figures --check
./run.ps1 timing-report --check
./run.ps1 check-assets --complete
```

On Linux, use `sh run.sh` for each line. These checks use committed records and exported models. They do not need the original training checkpoints. A successful result check verifies the displayed statistics against those records; repeating training is a separate operation.

The signed inventory can be checked on an unmodified checkout with `verify-audit`. It describes the released file bytes, so local source edits invalidate that signature even when their behavior is correct.

## Data and training

The following commands use PowerShell. On Linux, replace `./run.ps1` with `sh run.sh`.

```powershell
./run.ps1 data push --count 200 --images
./run.ps1 data insert --count 200
./run.ps1 convert-data push
./run.ps1 convert-data insert
./run.ps1 image-features --device cuda
./run.ps1 train-matrix --max-hours 10
./run.ps1 evaluate-matrix --workers 1 --max-hours 16
```

The matrix is restartable from saved optimizer state and random generators. Time limits stop between configurations. Repeating the command resumes incomplete training. Evaluate only completed checkpoints. Choose evaluation workers to fit physical-core and memory limits.

Raw trajectories are written under `data/raw/`, reusable LeRobot data under `data/work/`, fitted weights under `checkpoints/` and uncollected evaluations under `runs/`. These generated directories are excluded from version control. Keep them until the corresponding collection, export and recording commands finish.

[Training records](../results/training.json) list the measured duration, hardware, network dimensions and optimizer settings for every main run. The durations cover training steps and device synchronization, excluding setup and data loading. Numerical-code and dataset hashes identify the inputs used for each checkpoint.

A single condition can be run directly:

```powershell
./run.ps1 train push flow --count 50 --seed 401 --steps 10000 --device cuda
./run.ps1 evaluate checkpoints/push/flow-50-401/last.pt --split validation --episodes 100
```

## Supplementary experiments

The calibration command covers every fifty-trajectory Flow model. It uses separate configurations for the evaluated monitor and helper corrections. The matrix files specify the solver, execution and perturbation conditions.

```powershell
./run.ps1 calibrate-studies
./run.ps1 studies configs/supplementary_matrix.json --validation-only --workers 2 --max-hours 30
./run.ps1 train-studies --max-hours 12
./run.ps1 studies configs/supplementary_matrix.json --workers 2 --max-hours 30
./run.ps1 evaluate-derived --workers 1 --max-hours 30
```

Validation-only execution supplies teacher selection before student training. Supplementary training follows `configs/selected_settings.json`, including the longer chunks and validation-selected practice checkpoints. The insertion student uses CUDA, matching its recorded random streams; the pushing student uses CPU. Camera refinement uses CUDA. Repeat bounded commands until every condition is complete.

[Supplementary training records](../results/study-training.json) retain final configurations, optimizer settings and checkpoint hashes. They include the initial image-policy training and its encoder refinement separately. Resume an interrupted individual condition with its saved checkpoint and matching parameters.

Mode coverage uses the pushing teacher selected by validation and its student:

```powershell
foreach ($seed in 401, 809, 1601) {
    ./run.ps1 mode-coverage "checkpoints/main/push/state-flow-200-$seed/last.pt" "runs/modes/push-flow-$seed-1.json" --steps 1
    ./run.ps1 mode-coverage "checkpoints/main/push/state-flow-200-$seed/last.pt" "runs/modes/push-flow-$seed-8.json" --steps 8
    ./run.ps1 mode-coverage "checkpoints/studies/student/push-$seed/last.pt" "runs/modes/push-student-$seed-1.json" --steps 1
}
```

Kaggle's free GPU notebooks can run the same package in an isolated Python 3.11 environment. GPU availability and quota depend on the account. Use the pinned environment for direct comparisons. Copy outputs before a session ends so that a later session can resume from a saved checkpoint. The original state-policy runs used the laptop environment identified in their records. The camera extension records its laptop and Kaggle training segments separately.

## Further studies

The `study` command runs a complete fixed protocol, including validation-only selection and its frozen evaluation. Run these commands in order after the main and supplementary checkpoints exist:

```powershell
./run.ps1 study safety --workers 3
./run.ps1 collect-path-results runs/extensions/safety
./run.ps1 study noise --workers 3
./run.ps1 collect-extension noise runs/extensions/noise
./run.ps1 study noisy --workers 3 --device cuda
./run.ps1 collect-extension noisy runs/extensions/noisy
./run.ps1 study camera --workers 3 --device cuda
./run.ps1 collect-extension camera runs/extensions/camera
./run.ps1 study integer --workers 2 --device cpu
./run.ps1 collect-extension integer runs/extensions/integer
./run.ps1 report
```

Safety, noise-space practice and integer arithmetic use CPU workers. Noisy-expert and camera training use the selected device, then CPU evaluation workers. Each command saves training checkpoints, completed episodes, the selection record and source hashes. Repeat the same command after interruption; changing a scientific setting requires a separate output folder. The noisy-expert safety cells read the completed safety study from the sibling `safety` folder. With `--folder`, preserve that relationship.

The fixed settings are in `configs/path_safety.json`, `noise_practice.json`, `noisy_experts.json`, `camera_recipe.json`, `camera_budget.json` and `integer_arithmetic.json`. Noise-space practice spends 2,000 episodes per training seed. Camera training visits the complete data for 2,000 epochs per seed and selects one shared epoch from 100, 500, 1,000 and 2,000. All seeds follow the same 2,000-epoch cosine learning-rate schedule.

These are substantial training runs. Time a small sample on the intended hardware first. The camera command uses one GPU sequentially. On a free GPU notebook, `train-camera` can instead train individual seeds with `--max-steps 970000` and resume from each saved optimizer, scaler, EMA and random state. Use `configs/camera_recipe.json` unchanged. All seeds must reach the identical cap before validation. Keep the same pinned software and transfer all checkpoint files before the session ends.

Result collection retains training costs and every declared evaluation condition. `report` rebuilds the tables from the compact records without training or access to checkpoints. `audit-records --complete` requires all five studies.

## Export and native timing

```powershell
foreach ($task in "push", "insert") {
    foreach ($seed in 401, 809, 1601) {
        ./run.ps1 deployment-check "checkpoints/main/$task/state-flow-50-$seed/last.pt" "runs/deployment/$task-flow-$seed"
        ./run.ps1 deployment-check "checkpoints/studies/student/$task-$seed/last.pt" "runs/deployment/$task-student-$seed"
    }
}
```

Build `cpp/control_loop.cpp` with a C++17 compiler and the pinned ONNX Runtime C++ package. CMake accepts `ONNXRUNTIME_ROOT` pointing to its headers and library. Keep the runtime shared library beside the executable on Windows. For timing, repeat `deployment-check --timing --executable` on each task and model family at training seed 401. The completed accuracy records are reused. The executable adds fixed-period timing.


## Rebuild results and recordings

```powershell
./run.ps1 report
./run.ps1 figures
./run.ps1 report --check
./run.ps1 audit-records --complete
./run.ps1 figures --check
./run.ps1 timing-report
./run.ps1 timing-report --check
./run.ps1 check-assets --complete
```

The report, figure and timing-report commands use committed compact records. Timing statistics are recomputed from the saved per-call durations. `collect-timing` imports native and browser measurements after a repeated timing experiment. `collect-results` imports completed raw evaluations into those records after repeating experiments. Exports require the corresponding checkpoints. After repeating training, rebuild the browser assets:

```powershell
./run.ps1 export-browser
./run.ps1 site-models
./run.ps1 policy-fixtures
./run.ps1 posters
```

The browser model manifest records each file's size and hash. Its practice entries also distinguish the spent budget from the selected checkpoint.

`configs/recordings.json` specifies each illustrative episode, including its checkpoint, seed and selection rule. Record one with `record`, adding `--kind monitor --calibration` or `--kind safety --mode barrier` as specified. Standard recordings call the same rollout functions as evaluation and capture a frame at each control step. The camera extension instead replays its saved frozen action trace, using the procedure below.

```powershell
./run.ps1 record checkpoints/main/push/state-flow-50-401/last.pt web/public/media/push-flow-50.mp4 --seed 30000
./run.ps1 time-solvers checkpoints/main/push/state-flow-50-401/last.pt runs/solver-timing/push-flow-401.json --load "No project training or rollout evaluation"
./run.ps1 collect-timing
./run.ps1 timing-report
```

Repeat sampler timing for Flow and Diffusion on both tasks, using fifty-trajectory models, and for both students. Include the selected two-hundred-trajectory pushing teacher as `runs/solver-timing/push-teacher-401.json`. All timing uses training seed 401. Matching teacher and student records are required for the reported speedup.

Final timing should run after project training and rollout evaluation stop. Keep the hardware, runtime version and background-load label with each report. The browser timing command records model and input hashes.

## Local site and checks

```powershell
npm --prefix web ci
npm --prefix web run build
npm --prefix web run preview
```

The preview prints its local address. Open it in a browser. `web/scripts/check-live.mjs` runs the headless movement and accessibility checks. Set `CHROME_PATH` to a local Chrome executable and `SITE_URL` to the preview address. `web/scripts/time-browser.mjs` records repeated browser inference calls. `web/scripts/check-parity.mjs` checks distributed policy outputs against Python on matching recorded state sequences. `web/scripts/check-site.mjs` starts its own preview and runs the combined browser checks. From the `web` directory, run that script after building. Return to the repository root, then collect its measured numerical agreement:

```powershell
./run.ps1 collect-browser-parity
./run.ps1 report
./run.ps1 check-assets --complete
```

The parity collection binds every live action graph and the reference fixture by hash. After repeating experiments, run `collect-results`, `collect-timing`, `report` and `figures` to refresh their public records and derived views.

GitHub Actions supplies the CI/CD workflows: continuous integration checks the source, and continuous delivery builds the static site. Publication requires the repository variable `PUBLISH_SITE` to equal `enabled`.

CI runs CPU checks, the dataset round trip and small training integration test. It builds the site and checks accessibility, transfer size and live motion. The signed file inventory verifies that the release tree matches its completed content audit. It uses no secret in CI.

## Interpretation

Checkpoint and seed hashes identify the measured setup. Camera rendering can differ slightly between executions, so fixed seeds do not guarantee bitwise identical image-policy trajectories. Compact episode records support exact table and figure regeneration. The project reports simulation results with scripted data. Sim-to-real transfer would require physical sensing, actuation and safety validation.

## Path-consistent separation comparison

Run the fixed validation grid, then its selected frozen comparison. The command resumes saved episode records and verifies the original primary outcomes against the existing safety study.

```powershell
./run.ps1 study safety --folder runs/path-safety --workers 3 --device cpu
./run.ps1 collect-path-results runs/path-safety
./run.ps1 report
./run.ps1 figures
./run.ps1 record-extension path checkpoints/main/push/state-flow-50-401/last.pt web/public/media/push-safety-path.mp4 --seed 30000
./run.ps1 posters
```

The comparison uses the three original training checkpoints. Its compact records are included, so regenerating tables and figures does not require rerunning the experiment. The primary 15-second outcomes and secondary 25-second completion are reported together in [Safety](safety.md).

## Practice in the generator's input noise

The fixed study trains three noise actors, selects checkpoints on validation and evaluates each selected checkpoint once on the frozen split. Collection requires the entire study to finish.

```powershell
./run.ps1 study noise --folder runs/noise-practice --workers 3 --device cpu
./run.ps1 collect-extension noise runs/noise-practice
./run.ps1 report
./run.ps1 figures
```

`export-noise-actor` exports a selected actor without changing its frozen generator. The live practiced policy is replaced only when the paired success interval establishes an improvement.

## Export the recovery-trained live option

After the noisy-demonstration study is collected, stage its validation-selected model. Staging checks its frozen model hash and the paired promotion criterion. It uses the fixed representative training seed, without selecting a seed from evaluation outcomes.

```powershell
./run.ps1 stage-noisy-live runs/extensions/noisy
./run.ps1 export-browser
./run.ps1 policy-fixtures
```

The export adds the FP32 noisy-trained Flow graph and its real-time chunking variant. Existing model files retain their checkpoint identities. The calibrated failure monitor remains specific to ordinary Flow; its thresholds are not reused for the recovery-trained policy. Run the browser numerical checks and collect their result before generating the final report. The live option serves FP32, so it does not use the integer-arithmetic emulator.

## Record the camera comparison

For the selected camera epoch, use `record-extension camera` with the seed-401 epoch checkpoint and fixed episode seed 30000 in `configs/recordings.json`. Pass its raw frozen evaluation file with `--source-record runs/extensions/camera/evaluation/<epoch>-401-0.json`. The camera clip replays the commands saved during that evaluated episode. The complete tool path and primary outcome are checked against the frozen record. It makes no new policy predictions. Then `posters` extracts preview images.
