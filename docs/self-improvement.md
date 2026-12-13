# Learning through practice and corrections

Practice begins with a trained Flow policy. Residual control, noise steering and helper corrections use the same initial policy and separate practice seeds. Their final skill is measured on the same untouched evaluation episodes.

## What each procedure learns

| Procedure | Learned quantity | What stays fixed | Evaluation axis |
|---|---|---|---|
| Residual practice | An additive correction to the generated action chunk | Base Flow weights | Practice episodes spent |
| Noise-space practice | The noise input of the Flow sampler | Base Flow weights | Practice episodes spent |
| Helper corrections | The policy fitted to original and corrective labels | Scripted helper and collection rule | Helper interventions and labeled actions |
| Recovery demonstrations | The policy fitted to clean labels at disturbed expert states | Expert controller and training recipe | Accepted demonstrations |

Recovery demonstrations belong to the [data-collection study](tasks-and-data.md#expert-corrections-under-command-noise). The other procedures start from an already trained imitation policy. A practice budget counts all episodes spent, while the selected checkpoint can come from an earlier budget. Repeated selections therefore need not represent additional frozen evaluations.

The live Practiced option uses the checkpoint selected by residual practice. The noise-space actor has its own results and is not that live option. Browser interaction does not perform reinforcement learning or collect training labels.

## Residual reinforcement learning

A residual is a correction added to an existing controller. The base Flow policy stays frozen. A small actor receives normalized observation history and the base action chunk. It proposes a bounded Cartesian correction, shared across the chunk and clipped with the resulting commands.

This follows [residual reinforcement learning](references.md#residual-practice). Here the base is a learned generative policy. A Gaussian residual actor is trained with [proximal policy optimization](references.md#residual-practice), a reinforcement learning method that limits changes to the action distribution. A separate value network estimates future reward. Evaluation uses the actor's mean.

Let $r=\pi_\theta(u\mid s)/\pi_{\mathrm{old}}(u\mid s)$ be the probability ratio for a sampled residual $u$ at state $s$. Let $A$ estimate how much better that action was than expected. The clipped actor objective maximizes

$$\mathbb E\left[\min\left(rA,\operatorname{clip}(r,1-\epsilon,1+\epsilon)A\right)\right].$$

Here $\epsilon$ limits the preferred change. Generalized advantage estimation combines temporal-difference errors with geometrically decreasing weights. The finite episode has zero continuation value at success or timeout. An approximate divergence threshold ends an update early if the policy moves too far.

The task reward is success plus potential shaping. If $\Phi(s)$ describes geometric progress and $\gamma$ is the discount, the shaping term is $\gamma\Phi(s')-\Phi(s)$. Terminal potential is zero. Pushing uses object distance, heading error and approach position. Insertion uses tool distance to the aligned insertion target. Training settings record the coefficients.

Nominal practice bounds each normalized command correction by 0.05. Its learning rate is 0.00003. A coefficient of 0.1 penalizes the mean squared normalized residual, alongside the actor and value losses. The selected settings and optimizer parameters are recorded with the training results.

At each fixed practice budget, validation chooses the available checkpoint with the highest aggregate success across training seeds. Ties select the earlier checkpoint. The horizontal axis counts episodes spent, even when an earlier checkpoint is selected. Budgets that select the same checkpoint share its single frozen evaluation. The insertion practice selection uses the base checkpoint throughout.

Simulated time and policy updates are also recorded. A successful training episode does not substitute for an independent evaluation episode. The method is RL fine-tuning of a residual while preserving the imitation policy.

## Steering the sampler's noise

Noise-space reinforcement learning changes the random input that starts the frozen Flow sampler. A small actor receives normalized observation history and chooses bounded noise. The resulting action chunk is the Flow model's output, with no additive action correction. The base weights never change.

This implements the online soft actor-critic (SAC) variant of [diffusion steering](references.md#noise-space-practice). It does not use the paper's additional noise-aliasing critic. Restricting the noise magnitude limits extrapolation in the sampler input. It does not guarantee that every sampled action lies in the demonstrations' distribution.

Soft actor-critic learns from stored transitions. Two value networks estimate the return of a noise action; a slowly averaged copy supplies the training target. The actor favors actions with high estimated return while an entropy term encourages exploration. Its coefficient adapts during training. A corrected Gaussian density accounts for the bounded transformation.

Each transition executes the same prefix of a Flow chunk as the base policy. The reward and finite-episode terminal rule are the residual study's rules. Warm-up episodes count toward the practice budget. The replay buffer, optimizer state and random-number state are saved for exact recovery.

At each budget, validation chooses one checkpoint budget across all training seeds. Ties favor the earlier checkpoint. The base sampler is an eligible choice. Frozen evaluation uses the learned actor's mean; budget zero retains the original Gaussian sampler. Each selected checkpoint is evaluated once, even if several budgets select it. Noise-space practice is evaluated on pushing.

## Asking for corrections

The helper uses a both-score monitor calibrated on the frozen base policy. This calibration is separate from the either-score monitor evaluated on the Doubt page. When both monitored scores remain high, motion first slows and a scripted helper takes control. The helper returns control after reaching a suitable task phase and seeing sustained clear monitor scores.

Actions during helper control become labeled corrections at states the learner actually visited. Training mixes these corrections with the original trajectory data. Action chunks stop at each intervention segment boundary, so a label never crosses an unrelated segment.

This data aggregation follows the idea behind [DAgger](references.md#helper-corrections). The helper is queried only where the monitor requests it. Therefore the original full-labeling regret guarantee is not claimed. The measured cost is reported as both helper interventions and labeled actions. Cost counts all interventions spent by a budget, including those after a selected earlier checkpoint. Push uses validation checkpoint selection; Insert reports the checkpoint at each budget.

This is a simulated human-in-the-loop analogue: the corrective controller has privileged state, and no person supplies labels in the experiment. It tests the mechanism of requesting help. The live page illustrates a simpler takeover that lasts until the episode ends.

## Adapting to changed dynamics

The adaptation experiment repeats residual practice with a heavier object. It begins from the same imitation weights and uses separate practice seeds. Object poses for evaluation stay fixed across practice budgets. The recovery curve is evaluated in the changed environment.

All methods retain checkpoints at fixed episode budgets. Their complete curves are reported, including plateaus or losses. [Evaluation](evaluation.md) defines the intervals and paired comparisons.

## Practice in input noise

<!-- noise-results:start -->
Checkpoint zero denotes the original Flow sampler. Repeated checkpoint selections share one frozen evaluation.

| Practice budget per seed | Selected checkpoint, episodes | Completion | Paired change from base |
|---:|---:|---:|---:|
| 0 | 0 | 75.0% [69.7, 80.3] | 0.0 pp [0.0, 0.0] |
| 100 | 0 | 75.0% [69.7, 80.3] | 0.0 pp [0.0, 0.0] |
| 250 | 0 | 75.0% [69.7, 80.3] | 0.0 pp [0.0, 0.0] |
| 500 | 0 | 75.0% [69.7, 80.3] | 0.0 pp [0.0, 0.0] |
| 1000 | 0 | 75.0% [69.7, 80.3] | 0.0 pp [0.0, 0.0] |
| 2000 | 0 | 75.0% [69.7, 80.3] | 0.0 pp [0.0, 0.0] |

All intervals are hierarchical 95% intervals across three training seeds and 100 evaluation episodes per seed. Budgets that select the same checkpoint share one frozen evaluation.

The retained training sequences contain 6000 episodes in total and 73882.2 simulated seconds. The frozen base weights stayed unchanged. This practice study evaluates pushing.

Recovery recomputed 37 completed episodes and at most 3 partial episodes outside those retained sequences. Discarded-work duration was not recorded.

Training used Intel Core i7-1165G7, three single-thread CPU workers. Processes were suspended for 478.7 wall-clock seconds in total. In-progress episode timers can include these pauses. They do not measure exclusive CPU use.

| Checkpoint, episodes | Validation completion |
|---:|---:|
| 0 | 76.7% |
| 100 | 76.7% |
| 250 | 67.8% |
| 500 | 58.9% |
| 1000 | 33.3% |
| 2000 | 12.2% |

Validation rates above are selection scores over the fixed validation set, not estimates of frozen evaluation performance.

![Practice and helper correction curves](../results/figures/practice.png)
<!-- noise-results:end -->
