# Evaluation protocol

The experiments compare policies on matched scenes and random seeds. Training, validation, calibration, practice and evaluation use separate seed pools. Their files and hashes are checked before experiments run.

## Experiment design

A condition fixes the task, policy family, training count, observation type and inference settings. Main conditions contain independently trained seeds. Every seed is evaluated on the same frozen episode initializations. Smaller trajectory sets are nested subsets of the larger sets.

Validation selects teacher counts, distillation settings, practice checkpoints, the monitor rule and camera refinement. It also selects the executed prefix for the longer-chunk policy and checks whether quantization stays within the declared success margin. Final evaluation is reported independently. Each final solver, delay and perturbation condition is fixed before its frozen evaluation outcomes are inspected. The complete planned conditions and selected settings are stored in the configuration files. The common fifty-trajectory capability endpoints are ACT on Push and Diffusion on Insert; complete learning curves accompany them.

A successful push satisfies both position and orientation tolerances. Successful insertion satisfies lateral alignment, depth and tilt tolerances. Episodes end at success or the fixed task timeout. The definitions are executable predicates in [tasks.py](../cobot/tasks.py) and have boundary tests. [Recorded settings](../results/settings.json) give the tolerances and time limits alongside the seed and bootstrap counts.

Success and completion name the same task predicate. An extended completion endpoint explicitly changes the time limit. The count of training trajectories, number of training seeds and number of evaluation episodes are separate quantities. The main table pools the stated evaluation episodes across independently trained seeds.

The native policy evaluation and exported-float deployment evaluation have separate records. INT8 differences use the deployment float reference. Solver differences use matching numerical-integration conditions. The [result index](../results/README.md) explains how to recover the exact source records from each cell identifier.

## Measurements

| Measurement | Definition |
|---|---|
| Success | Fraction of episodes satisfying the task predicate. |
| Time to success | Elapsed simulated time, among successful episodes. |
| Smoothness | Mean squared norm of the third finite difference of tool position, divided by the sixth power of the control period. |
| Failure detection | Fraction of failed episodes alarmed before timeout. |
| Lead time | Time from the first alarm to timeout, among caught failures. |
| False alarms | Fraction of successful episodes containing an alarm. |
| Separation | Minimum capsule clearance measured at control boundaries. |
| Violation | An episode containing clearance below the protected distance. |
| Delay tolerance | Largest tested delay with success within five percentage points of the same scheme at zero delay. |

Squared jerk has units of squared meters per sixth power of seconds. It is sensitive to contact and control discretization. All compared conditions use the same discretization.

## Statistics and uncertainty

Success and mean episode measurements use a hierarchical bootstrap. Each resample first draws training seeds with replacement, then draws episodes within each selected seed. Percentile endpoints form the reported confidence interval. The bootstrap count and random seed are recorded with each result.

Lead time uses the same hierarchy with the median as its statistic. Conditional measurements retain missing values for ineligible episodes. A cell with fewer than the required minimum number of eligible episodes is labeled "too few". It is not replaced by zero.

Cumulative helper interventions use a bootstrap over complete training runs. The sequence within a learning run stays intact because later episodes depend on earlier updates. Horizontal error bars show the interval for the mean cumulative count. The initial checkpoint has a known count of zero.

Delay-tolerance intervals resample the same episode identities across all delays within each sampled training seed. Each resample recomputes the largest qualifying tested delay. The procedure does not impose a monotone curve.

A paired difference subtracts outcomes for matching training and episode seeds before resampling. A difference is called clear only if its confidence interval excludes zero. These intervals describe uncertainty in this experimental setup. They do not establish transfer to a physical robot or to another task distribution.

All reported comparisons are retained. There is no adjustment for multiple comparisons, so isolated intervals among many conditions should be interpreted accordingly. A bootstrap interval at a boundary can have zero width when every observed outcome agrees.

## Runtime timing

Inference measurements warm the runtime, then record repeated calls on fixed inputs. Comparisons keep the model, input sequence, backend and thread count explicit. The recorded CPU and browser hardware are named. Background-load measurements are identified separately from idle measurements.

Student speedup is the matching teacher's median latency divided by the student's median latency. The ratio uses the validation-selected teacher, including its training-data count. Teacher and student call blocks are resampled independently before recomputing the ratio. These intervals describe repeated calls from one trained pair, rather than variation across training seeds.

Latency percentiles use a circular-block bootstrap over consecutive calls. This preserves short runs of correlated timing variation. The largest recorded latency is an observed maximum, not a bound on all future calls. The C++ report also gives start-time lateness and consecutive start intervals relative to the requested period.

## Reproducibility

Small episode records retain seeds, measurements and provenance hashes. Derived tables and site data are produced from these records by the task runner. Consistency tests compare the rendered result blocks with their source data. Recorded clips illustrate specified episodes and are not substituted for the aggregate evaluation.

## Success across data counts

All state-input policy families use the same frozen evaluation episodes. The three seed columns count completed episodes out of evaluated episodes.

<!-- results:start -->
| Task | Policy | Trajectories | Success, 95% interval | Seed 401 | Seed 809 | Seed 1601 |
|---|---|---:|---:|---:|---:|---:|
| Insert | BC | 10 | 6.7% [2.3, 13.3] | 4 / 100 | 3 / 100 | 13 / 100 |
| Insert | BC | 25 | 5.7% [3.0, 8.7] | 4 / 100 | 7 / 100 | 6 / 100 |
| Insert | BC | 50 | 12.3% [1.3, 21.0] | 1 / 100 | 18 / 100 | 18 / 100 |
| Insert | BC | 100 | 6.7% [0.0, 13.7] | 13 / 100 | 0 / 100 | 7 / 100 |
| Insert | BC | 200 | 13.7% [3.3, 22.3] | 18 / 100 | 20 / 100 | 3 / 100 |
| Insert | ACT | 10 | 12.0% [6.0, 18.0] | 6 / 100 | 15 / 100 | 15 / 100 |
| Insert | ACT | 25 | 40.0% [34.0, 46.3] | 39 / 100 | 43 / 100 | 38 / 100 |
| Insert | ACT | 50 | 22.3% [7.3, 36.7] | 23 / 100 | 7 / 100 | 37 / 100 |
| Insert | ACT | 100 | 24.7% [18.3, 30.7] | 26 / 100 | 28 / 100 | 20 / 100 |
| Insert | ACT | 200 | 27.7% [19.7, 35.7] | 30 / 100 | 33 / 100 | 20 / 100 |
| Insert | Diffusion | 10 | 69.3% [58.7, 80.7] | 67 / 100 | 81 / 100 | 60 / 100 |
| Insert | Diffusion | 25 | 98.7% [97.0, 99.7] | 99 / 100 | 98 / 100 | 99 / 100 |
| Insert | Diffusion | 50 | 99.7% [98.7, 100.0] | 100 / 100 | 99 / 100 | 100 / 100 |
| Insert | Diffusion | 100 | 99.0% [96.7, 100.0] | 100 / 100 | 97 / 100 | 100 / 100 |
| Insert | Diffusion | 200 | 98.3% [96.3, 100.0] | 98 / 100 | 97 / 100 | 100 / 100 |
| Insert | Flow | 10 | 49.0% [43.0, 54.7] | 49 / 100 | 48 / 100 | 50 / 100 |
| Insert | Flow | 25 | 98.3% [96.3, 99.7] | 97 / 100 | 99 / 100 | 99 / 100 |
| Insert | Flow | 50 | 99.3% [98.0, 100.0] | 99 / 100 | 99 / 100 | 100 / 100 |
| Insert | Flow | 100 | 99.7% [98.7, 100.0] | 100 / 100 | 99 / 100 | 100 / 100 |
| Insert | Flow | 200 | 100.0% [100.0, 100.0] | 100 / 100 | 100 / 100 | 100 / 100 |
| Push | BC | 10 | 8.0% [3.7, 12.7] | 11 / 100 | 4 / 100 | 9 / 100 |
| Push | BC | 25 | 29.0% [16.3, 42.0] | 42 / 100 | 29 / 100 | 16 / 100 |
| Push | BC | 50 | 43.3% [24.3, 59.0] | 49 / 100 | 58 / 100 | 23 / 100 |
| Push | BC | 100 | 58.0% [47.3, 69.0] | 69 / 100 | 48 / 100 | 57 / 100 |
| Push | BC | 200 | 52.7% [42.3, 63.0] | 62 / 100 | 52 / 100 | 44 / 100 |
| Push | ACT | 10 | 35.7% [25.3, 46.7] | 35 / 100 | 26 / 100 | 46 / 100 |
| Push | ACT | 25 | 85.3% [77.3, 91.7] | 90 / 100 | 78 / 100 | 88 / 100 |
| Push | ACT | 50 | 91.0% [87.0, 94.3] | 90 / 100 | 93 / 100 | 90 / 100 |
| Push | ACT | 100 | 89.0% [82.3, 94.7] | 90 / 100 | 83 / 100 | 94 / 100 |
| Push | ACT | 200 | 57.0% [28.7, 83.3] | 84 / 100 | 28 / 100 | 59 / 100 |
| Push | Diffusion | 10 | 28.7% [22.7, 36.0] | 26 / 100 | 34 / 100 | 26 / 100 |
| Push | Diffusion | 25 | 74.3% [66.0, 82.0] | 66 / 100 | 79 / 100 | 78 / 100 |
| Push | Diffusion | 50 | 66.3% [57.3, 74.3] | 72 / 100 | 58 / 100 | 69 / 100 |
| Push | Diffusion | 100 | 60.7% [46.7, 71.7] | 68 / 100 | 46 / 100 | 68 / 100 |
| Push | Diffusion | 200 | 67.0% [59.7, 74.3] | 73 / 100 | 62 / 100 | 66 / 100 |
| Push | Flow | 10 | 27.3% [20.7, 34.3] | 28 / 100 | 32 / 100 | 22 / 100 |
| Push | Flow | 25 | 80.3% [71.3, 88.7] | 72 / 100 | 81 / 100 | 88 / 100 |
| Push | Flow | 50 | 75.0% [69.7, 80.3] | 73 / 100 | 74 / 100 | 78 / 100 |
| Push | Flow | 100 | 75.7% [69.7, 81.3] | 73 / 100 | 74 / 100 | 80 / 100 |
| Push | Flow | 200 | 76.3% [66.3, 84.7] | 83 / 100 | 80 / 100 | 66 / 100 |
<!-- results:end -->

<!-- variation:start -->
ACT varies strongly across training seeds at 200 push trajectories (95% interval 28.7 to 83.3%), so data-count comparisons use the stated intervals.
<!-- variation:end -->

## Additional fixed studies

Records in `results/extensions/` retain the validation choices and their frozen comparisons. These studies use the same training seeds and episode split as the main results. Validation uses a fixed prefix of the reserved validation seeds. Final settings use the full frozen evaluation set. The report recomputes every choice from validation records and rejects incomplete or mismatched episode groups.

The path-filter study preserves the original completion and violation endpoints. Its secondary outcomes are violations while the tool moves faster than 1 cm/s and completion by 25 s. The extended endpoint continues the original episode. It does not replace the 15 s primary outcome. All original baseline episode outcomes must agree exactly with the existing records.

The recovery-data study compares each selected noise level with the original policy at the same trajectory count. The camera study compares the spatial encoder with the trainable MobileNet condition at the same data count. Integer emulation uses the original two-step Flow insertion and ACT pushing endpoints. Existing identical frozen cells are reused. Missing conditions are evaluated once after validation selection.

A paired interval for conditional task-time change includes only episodes successful under both compared settings. Nominal costs, failed validation margins and unfavorable perturbation outcomes remain in their study tables. A gain enters the headline results only when its paired interval excludes zero in the stated direction.

## Recovery-data perturbations

The noise-injected demonstration comparison covers both declared trajectory counts. The noise level maximizes average validation completion over nominal and predeclared perturbed conditions. Ties favor nominal completion, then the smaller noise level. Frozen evaluation includes ordinary conditions, every actuator-delay, state-noise, friction, mass and size setting, and both Barrier and Along-path safety cells. The [complete table](tasks-and-data.md#training-on-recoveries) retains every condition.

The lead actuator-delay comparison delays executed commands after generation. It differs from the inference-delay scheduling study and the live inference-delay control. A live noisy-trained Flow option uses the fixed representative training seed and floating-point export after numerical checks. The initial Push policy changes only if a paired frozen comparison clearly favors the selected noisy model over ACT.
