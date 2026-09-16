# Executing action chunks under delay

A chunk predicts actions for future control ticks. Inference may finish after some of those ticks have passed. Asynchronous inference lets the controller keep executing while the next prediction is computed. The scheduler records which actions are committed and aligns each returned chunk with control time.

## Execution schemes

| Scheme | Behavior while inference runs | Behavior when a chunk arrives |
|---|---|---|
| Wait | Hold zero motion. | Start the returned chunk from its beginning. |
| Switch | Continue the available chunk. | Align the returned actions with elapsed control ticks. |
| Ensemble | Continue available predictions. | Average aligned predictions with age-dependent weights. |
| Real-time chunking | Continue committed actions. | Use a guided chunk consistent with the committed prefix. |

The simulation injects delay in whole control ticks, rounding upward. Delays can exceed the available prediction horizon. An empty action queue holds zero motion and records an underflow. It never silently repeats an expired command.

## Real-time chunking

[Real-time chunking](references.md#real-time-chunking) generates a continuation while earlier actions execute. Its inpainting step conditions a sample on the prefix already committed to the robot. Soft weights decrease across the uncommitted part of the preceding plan.

For a Flow sample $x$ at integration time $t$, the estimated clean endpoint is $D=x+(1-t)v_\theta(o,x,t)$. Let $p$ be the preceding plan and $w$ the prefix weights. The endpoint error is $e=w\odot(p-D)$. Guidance adds

$$g=e+(1-t)J_v^\top e,$$

where $J_v$ is the derivative of the velocity field with respect to its noisy action input. A bounded schedule scales $g$ before each integration step. The final sample is clamped to the exact committed prefix.

The derivative is evaluated explicitly for the multilayer perceptron. Tests compare it with automatic differentiation and check exported ONNX outputs. This permits the same guidance in the browser without an automatic-differentiation runtime.

## What is measured

The delay study uses Flow trained on fifty trajectories per task. Each chunk predicts sixteen actions, with four executed before replanning at twenty control ticks per second. Validation selects the executed prefix. The ordinary learning and monitoring policies use eight-action chunks; the live page identifies the longer policy as Flow (long chunks).

Delay tolerance is the largest tested delay whose aggregate success is within five percentage points of that scheme's own zero-delay success. Each tolerance is shown beside its zero-delay baseline. The interval resamples training seeds and matching episode identities across all delays, then recomputes the endpoint. Values are limited to the tested grid, and the complete curves remain visible.

Each execution scheme uses matched initial conditions and policy noise. Success measures whether the task finishes before its time limit. Mean squared tool jerk measures abrupt changes in motion. Time to success excludes failed episodes. Underflow counts expose delays longer than the available plan.

The native experiment injects a specified delay independently of computation speed. The browser combines actual inference time with the visitor's delay setting. Its wall-clock behavior therefore depends on the visitor's device. The browser reports its achieved control rate and slows the simulation evenly when it cannot keep up.

Real-time systems must account for computation and scheduling deadlines. A control tick here is not a hard real-time guarantee. The separate [C++ loop](deployment.md) measures scheduling jitter on a general-purpose operating system.
