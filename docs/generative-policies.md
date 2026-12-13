# Generative action policies

A policy maps observations to commands for the arm. Deep learning fits that mapping with a neural network. An action chunk is a short sequence of future commands. The controller executes a prefix, observes the resulting motion, and predicts again. This lets contact feedback correct the plan.

## Inputs and comparisons

State input joins the current observation to the preceding observation. The first observation is repeated at reset. Each feature is centered and scaled using training trajectories alone. The state contains the tool and object poses, the target, joint motion and the preceding command.

Behavior cloning fits a multilayer perceptron to the next recorded action with squared error. Transformers in ACT use attention to relate observation and action tokens. ACT uses a conditional variational autoencoder: a transformer reconstructs a chunk while a latent distribution describes variation in the recorded actions. Its loss combines absolute reconstruction error with a penalty toward a standard Gaussian latent prior. At inference, the latent is zero. This follows the [ACT method](references.md#act) with a smaller architecture and Cartesian commands.

Diffusion and Flow share the same conditional multilayer perceptron. Their parameter counts and observation histories match. The comparison isolates their training targets and samplers. The diffusion model follows the action-generation approach of [Diffusion Policy](references.md#diffusion-policy), with a compact backbone and velocity prediction in place of the original noise-prediction objective.

## Flow matching

Let $a$ be a recorded action chunk, $z$ standard Gaussian noise, $o$ the observation history and $t$ a time sampled uniformly from $[0,1]$. Define a straight path

$$x_t=(1-t)z+ta.$$

The network $v_\theta(o,x_t,t)$ learns the path velocity by minimizing

$$\mathcal L_{\mathrm{flow}}=\mathbb E\left[\|v_\theta(o,x_t,t)-(a-z)\|^2\right].$$

At inference, start from $x_0=z$ and integrate $dx/dt=v_\theta(o,x,t)$ toward the action endpoint. [Flow matching](references.md#flow-matching) justifies learning a marginal transport field from conditional paths. The implementation independently follows this objective.

## Diffusion and its probability-flow equation

The diffusion training path runs from action to noise. Define $\alpha_t=\cos(\pi t/2)$ and $\sigma_t=\sin(\pi t/2)$, then

$$x_t=\alpha_t a+\sigma_t z,\qquad v_t=\alpha_t z-\sigma_t a.$$

The network regresses $v_t$ with squared error. Sampling integrates

$$\frac{dx}{dt}=\frac{\pi}{2}v_\theta(o,x,t)$$

backward from noise at $t=1$ to actions at $t=0$. This deterministic probability-flow equation transports the learned marginal distributions. The [velocity parameterization](references.md#velocity-parameterization) avoids dividing by vanishing signal strength at the noise endpoint.

## ODE solvers

An ordinary differential equation (ODE) solver advances the action sample along the learned vector field. Its integration steps occur within one policy call. They are separate from physics steps and control ticks. Increasing the integration count changes action generation without changing the physical control period.

Euler advances using the field at the beginning of a step. Heun predicts an endpoint, evaluates its field, and averages the two velocities. Thus Heun uses twice as many network evaluations for the same number of integration steps.

The multistep sampler uses a data estimate $D_t$. For Flow, $D_t=x_t+(1-t)v_\theta$. For diffusion, $D_t=\alpha_t x_t-\sigma_t v_\theta$. For this update, Flow uses $\alpha_t=t$ and $\sigma_t=1-t$. Diffusion retains the trigonometric coefficients above. With $\lambda_t=\log(\alpha_t/\sigma_t)$ and $h=\lambda_{t'}-\lambda_t$, the update is

$$x_{t'}=\frac{\sigma_{t'}}{\sigma_t}x_t-\alpha_{t'}(e^{-h}-1)\widehat D_t.$$

After the first step, $\widehat D_t=D_t+\frac{h}{2h_{\mathrm{previous}}}(D_t-D_{\mathrm{previous}})$. The final zero-noise endpoint uses the first-order limit. A small positive floor defines the initial log ratio. The diffusion update follows [DPM-Solver++](references.md#multistep-sampling). Applying its Gaussian-path integral to the straight Flow path is an extension.

A coarse solver can miss curvature in the learned field. It can change action precision or the relative frequency of different approaches. These are measured effects, not guaranteed consequences for every policy. Reported step counts are accompanied by network-evaluation counts and measured latency.

## One-step student

The teacher count is selected using validation success, pooling training seeds and breaking ties toward fewer trajectories. Evaluation outcomes do not select the teacher. Every training seed retains its own teacher and student.

The student predicts the teacher's action endpoint from the same noise sample. An endpoint map $f_\theta(o,x,t)=tx+(1-t)F_\theta(o,x,t)$ satisfies $f_\theta(o,x,1)=x$. Training combines endpoint regression at the noise boundary with agreement between adjacent teacher-trajectory states. The adjacent-state target uses an exponential moving average of the student and receives no gradient.

The loss adds endpoint squared error to adjacent-state consistency error weighted by 0.1. The insertion student also regresses demonstrated action chunks, with weight 1.0. It uses 32,768 teacher pairs and 20,000 updates. The pushing student uses endpoint and consistency training with its own recorded settings. The insertion settings are selected using validation before final evaluation.

This is a fixed-teacher adaptation of [consistency distillation](references.md#consistency-models), with an additional supervised endpoint term. It does not reproduce the from-scratch objective of [One-Step Flow Policy](references.md#one-step-flow-policy). At inference, a single network call maps noise to a clipped action chunk.

Conditional mode coverage measures lateral choices from a centered approach pose. It reports both-side frequency, the less frequent side's share and uncommitted samples. These are properties of commanded paths. Closed-loop success is evaluated separately.

<!-- student:start -->
One-step students generate a chunk in one network call. Each is compared with its validation-selected Flow teacher. All table intervals are 95%.

| Task | Median inference speedup | Student success | Teacher success | Student minus teacher (pp) | Teacher data |
|---|---|---|---|---|---|
| Push | 8.39x [7.29, 9.50] | 66.3% [58.0, 73.7] | 76.3% [66.3, 84.7] | -10.0 [-22.7, 4.7] | 200 trajectories |
| Insert | 8.53x [8.27, 8.65] | 46.0% [34.3, 59.7] | 99.3% [98.0, 100.0] | -53.3 [-65.3, -39.3] | 50 trajectories |

Speedups use matched PyTorch inputs on Intel Core i7-1165G7, with one CPU thread and 1000 timed calls per model. Their intervals describe repeated calls from one trained pair per task. Success intervals include all training seeds. Here pp means percentage points.

The solver-call comparison evaluates integration steps without distilling a new policy. The student comparison instead measures a separately trained one-step model.
<!-- student:end -->

## Computer vision

The vision encoder turns RGB pixels into spatial features. The image policy combines these features from a pretrained [MobileNetV3](references.md#mobilenetv3) encoder with joint state and the preceding command. Object, goal and tool Cartesian coordinates are excluded. The main comparison freezes the encoder and uses fifty trajectories for every policy family. Flow also has a frozen-encoder continuation on that data.

The trainable-encoder Flow policy uses two hundred trajectories. It begins with ten thousand frozen-feature policy updates, followed by sixteen thousand joint encoder and policy updates. Both frames of each observation receive the same random translation and brightness/contrast transform. Validation selects the refinement checkpoint. This comparison changes data count, update count and augmentation together, so it does not isolate the effect of training the encoder.

See [evaluation](evaluation.md) for the fixed comparisons and uncertainty intervals. The live browser uses state-input policies. Camera-input policies appear in recorded rollouts.

## Spatial encoder and long camera training

The reference-encoder comparison uses the image recipe from [Diffusion Policy](references.md#diffusion-policy) with the Flow action head. ResNet-18 begins without pretrained weights. GroupNorm replaces batch normalization, so normalization does not depend on other images in the minibatch. A learned projection forms 32 feature maps. Spatial softmax turns each map into a probability distribution over image positions, and its expected coordinates supply 32 keypoints.

Each sample contains the current and preceding image. One random crop offset is shared by both frames, reducing each 96-pixel image to 84 pixels. Evaluation uses the centered crop. The encoder combines the visual coordinates with normalized joint state and the preceding command. Its input excludes privileged object, goal and tool coordinates.

Training shuffles all frames from 200 trajectories once per epoch. AdamW updates the encoder and Flow head together. A cosine learning-rate schedule follows warm-up, and an exponential moving average supplies evaluation weights. The numerical recipe is fixed in `configs/camera_recipe.json`. The common budget in `configs/camera_budget.json` is 2,000 epochs per seed, with checkpoints at 100, 500, 1,000 and 2,000 epochs. All seeds follow the same 2,000-epoch cosine schedule. Validation selects one epoch shared by all training seeds before nominal and camera-shift evaluation.

Checkpoints retain the optimizer, image ordering, random generators and moving-average weights. Hardware and software segments are recorded when training continues on another device. Exact recovery is tested on the same device; floating-point results across GPU architectures need not be bitwise identical. Camera policies are shown through recorded rollouts.

## Recovery data for Flow

The action model, optimizer and update count stay fixed when Flow learns from [noise-injected expert trajectories](tasks-and-data.md#expert-corrections-under-command-noise). The difference is which states the training data covers. Clean expert labels at disturbed states teach corrective commands. This differs from noise-space practice, which learns a separate actor while keeping the original Flow generator frozen.

## Spatial camera features

<!-- camera-results:start -->
Validation selected the checkpoint at 100 complete data epochs. Camera policies remain recorded rollouts only.

| Checkpoint, epochs | Nominal validation completion |
|---:|---:|
| 100 | 2.2% |
| 500 | 0.0% |
| 1000 | 0.0% |
| 2000 | 0.0% |

These validation scores choose the checkpoint. The following frozen comparison uses 200 trajectories for both encoders.

| Camera shift (m) | Trainable MobileNet completion | Reference-encoder completion | Paired change |
|---:|---:|---:|---:|
| 0 | 28.7% [22.0, 36.0] | 0.0% [0.0, 0.0] | -28.7 pp [-36.0, -22.0] |
| 0.03 | 24.3% [19.0, 30.7] | 0.0% [0.0, 0.0] | -24.3 pp [-30.7, -19.0] |
| 0.06 | 14.0% [7.7, 21.0] | 0.0% [0.0, 0.0] | -14.0 pp [-21.0, -7.7] |
| 0.09 | 1.7% [0.0, 4.3] | 0.0% [0.0, 0.0] | -1.7 pp [-4.3, 0.0] |

All frozen estimates have hierarchical 95% intervals across three training seeds and 100 paired episodes per seed. Encoder architecture, augmentation, initialization and training duration differ; this comparison does not isolate one of those changes.

| Training seed | Complete epochs | Update attempts | Skipped updates | Timed training (s) | Hardware segments |
|---:|---:|---:|---:|---:|---|
| 401 | 2000 | 970000 | 441 | 74195.7 | NVIDIA GeForce GTX 1650 Ti with Max-Q Design / Tesla T4 |
| 809 | 2000 | 970000 | 408 | 60254.2 | Tesla T4 |
| 1601 | 2000 | 970000 | 399 | 60540.1 | Tesla T4 |

Training durations sum synchronized update attempts and exclude environment setup. Automatic loss scaling can skip an update to avoid nonfinite gradients. Skipped attempts remain in the epoch and timing counts. Saved optimizer and random state continue across the listed hardware segments.

![Camera-policy comparison under shifts](../results/figures/camera-recipe.png)
<!-- camera-results:end -->
