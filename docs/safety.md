# Motion near a person

The shared-workspace task adds a moving capsule model of an arm and hand. Speed and separation monitoring adjusts motion when a person is near. A separation filter modifies the learned command before it reaches the robot. The comparison measures task completion and the distance cost of each filter.

## Geometry and commands

Each robot collision geometry is enclosed in a capsule. Mesh capsules contain every vertex. A capsule is a line segment expanded by a radius. The distance between two capsules is the distance between their closest segment points minus their radii.

A normalized command $u$ describes Cartesian tool motion. Inverse kinematics maps it to joint targets. Local endpoint Jacobians give an affine approximation $p_i(\tau)=p_i+\tau B_i u$ for each capsule endpoint $p_i$. The matrix $B_i$ maps the tool command to endpoint velocity.

The human's scripted motion and dragged target obey a speed bound. The test separately records departures of actual robot motion from the endpoint prediction.

## A sampled separation barrier

Let $n$ be the unit vector from the closest human point toward the closest robot point. For a human segment with endpoints $q_j$, define $b=\max_j n^\top q_j$. Let $R$ be the sum of capsule radii, $d$ the protected distance, $e$ an endpoint error bound and $v_h$ the human speed bound.

For prediction horizon $H$, require every robot endpoint to satisfy

$$n^\top(p_i+HB_i u)-b\ge R+d+e+Hv_h.$$

This is linear in $u$. All capsule pairs contribute constraints. A quadratic program chooses the closest feasible command to the nominal policy action:

$$\min_u\frac12\|u-u_{\mathrm{nominal}}\|^2\quad\text{subject to }Au\ge c,\;-1\le u_j\le1.$$

This uses the constrained-input principle of [control barrier functions](references.md#safety-filtering). The prediction and supporting-plane argument are specific to this implementation. The [motion-aware separation study](references.md#safety-filtering) motivates the comparison, but its acceleration controller and standards-compliance claims are not reproduced.

## Braking along the policy command

The path filter scales the nominal command by one number, $s$, between zero and one. It preserves the command direction while reducing speed. This follows the motivation of [path-consistent filtering](references.md#safety-filtering), with a scalar construction specific to the endpoint model here. It does not implement the paper's trajectory planner or reachability analysis.

Write $q_i=A_i u_{\mathrm{nominal}}$ for constraint row $i$. The scalar must satisfy $s q_i\ge c_i$. Positive $q_i$ gives a lower bound on $s$; negative $q_i$ gives an upper bound. A zero coefficient with a positive bound is infeasible. Intersect these bounds with $[0,1]$ and choose the largest feasible value.

If that interval is empty, the command is zero and the step is marked infeasible. Below the fixed emergency distance, the existing barrier projection may instead change direction. Its invocations are counted, including attempts that cannot produce a feasible command. This exception is not path-preserving.

A sustained filtered stop invalidates the queued actions and any unfinished inference. The next chunk uses the current observation. Validation selects the stop duration and prediction horizon before the frozen comparison. This refresh acts on command chunks; it does not retime a continuous planned trajectory.

## Conditional guarantee

Assume the initial supporting-plane separation exceeds $R+d+e$. Assume affine predicted endpoint motion over the horizon, actual endpoint error at most $e$, and human endpoint speed at most $v_h$. If a barrier command or a scaled path command satisfies the constraints, linear interpolation keeps the predicted supporting-plane distance above the required margin throughout the horizon.

Every segment point is a convex combination of its endpoints. Therefore the endpoint constraints bound the entire robot segment. The human speed bound and endpoint error allowance preserve at least distance $d$ between the expanded capsules. This is a conditional geometric argument, not an unconditional guarantee for contact simulation.

The controller executes only the first control period before recomputing. The actual robot is nonlinear, so the experiment records prediction-error exceedances and infeasible steps. A forceful external push can violate the assumed error bound. A zero command on infeasibility has no separation certificate. It cannot prevent an approaching person from closing the distance. Emergency retreat also has no certificate when the initial margin is already violated.

## Implementations and baselines

Quadratic programming finds the closest feasible command. Python solves the projection with OSQP and checks the returned residual. The browser uses a small dual-coordinate solver with an active-set fallback. Native and browser fixtures compare their feasible outputs. Solver failure commands zero motion and is reported explicitly.

The classic filter scales the nominal speed linearly with measured clearance after subtracting a reaction allowance. It cannot steer away from the person. The unfiltered condition executes the policy command directly. A barrier command can retreat faster than the nominal action, so its displayed speed ratio can exceed unity.

The random-state guarantee test includes adverse human motion and endpoint error within the declared assumptions. A separate containment test checks all mesh vertices. Rollout results retain the original task-time limit and measure capsule distance at control boundaries. They report protected-distance violations, task time, infeasible steps and prediction-error exceedances.

Two secondary outcomes accompany the primary results. A moving violation occurs when either boundary of a control interval violates the distance and measured tool displacement per second exceeds the fixed moving threshold. This is a sampled measurement; it does not certify continuous motion or all robot-link speeds. Extended completion continues the same failed episode to the longer limit, without resetting it. Later success does not change primary failure, and later distance changes do not enter the primary metrics. All filters use the same definitions.

This is a simulation study of a separation method, not a certified safety function. Capsule distances are conservative geometric measurements and are not a human injury model.

## Direction-preserving comparison

<!-- path-results:start -->
| Filter | Completion by 15 s | Any separation violation by 15 s | Violation while moving by 15 s | Completion by 25 s |
|---|---:|---:|---:|---:|
| None | 75.0% [69.7, 80.3] | 81.3% [76.7, 85.7] | 81.3% [76.7, 85.7] | 75.0% [69.7, 80.3] |
| Classic | 63.7% [55.7, 70.7] | 28.0% [22.3, 33.3] | 0.0% [0.0, 0.0] | 68.3% [61.3, 74.7] |
| Barrier | 18.7% [12.7, 25.3] | 3.3% [1.3, 5.7] | 0.0% [0.0, 0.0] | 64.0% [50.0, 80.3] |
| Along path | 63.3% [57.0, 70.0] | 24.7% [19.3, 30.0] | 0.0% [0.0, 0.0] | 70.3% [64.0, 76.7] |

Every estimate uses three training seeds, 100 episodes per seed and a hierarchical 95% confidence interval. Moving violations use measured tool speed above 1 cm/s. The extended endpoint continues the same episode without a reset.

| Filter | Minimum distance (m) | Time among 15 s successes (s) | Infeasible steps | Prediction-error steps | Emergency steps | Replans |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.007 [0.002, 0.012] | 7.8 [7.5, 8.1] | 0.0 [0.0, 0.0] | 1.5 [0.0, 3.2] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Classic | 0.063 [0.058, 0.069] | 12.1 [11.9, 12.4] | 0.0 [0.0, 0.0] | 2.7 [0.3, 4.9] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Barrier | 0.108 [0.103, 0.112] | 13.3 [12.9, 13.6] | 3.4 [1.6, 5.6] | 1.4 [0.6, 2.4] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Along path | 0.077 [0.071, 0.084] | 12.6 [12.5, 12.8] | 96.1 [92.8, 99.4] | 1.2 [0.2, 2.7] | 8.5 [5.1, 12.6] | 9.1 [8.7, 9.4] |

Validation selected a 0.5 s prediction horizon and replanning after 0.5 s stopped. The emergency distance is 0.01 m. The live default remains Barrier. No observed moving violations does not establish a continuous-motion safety guarantee.

Along-path braking changes 15 s completion by 44.7 pp [38.0, 51.0] and separation violations by 21.3 pp [15.7, 26.7] relative to Barrier. These are paired 95% intervals.

![Primary and secondary safety comparisons](../results/figures/path-safety.png)
<!-- path-results:end -->
