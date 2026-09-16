# Predicting failure during execution

The monitor watches a policy without fitting to failure examples. It compares the current internal features with training features and checks how much sampled action chunks disagree. Its threshold is calibrated using successful trajectories.

## Scores

Let $f(o)$ be the policy's observation features. Training data supplies their component means $\mu$ and standard deviations $s$, with a floor on very small deviations. Feature novelty is the mean squared standardized distance:

$$N(o)=\frac{1}{d}\sum_{j=1}^{d}\left(\frac{f_j(o)-\mu_j}{s_j}\right)^2.$$

Here $d$ is the feature dimension. This out-of-distribution detection score is a diagonal density approximation. It does not estimate a calibrated failure probability.

Action spread is the mean coordinate variance across independently sampled chunks. The selected monitor uses a window of one replanning event and raises an alarm when either score exceeds its threshold. In the measured rollouts, the main policy sample has its own random stream. Auxiliary samples therefore do not change the executed policy's noise sequence.

The paired feature and action signals follow [runtime monitoring for generative policies](references.md#failure-prediction). The implementation uses standardized feature distance and variance instead of the reference method's learned novelty score and entropy. Successful-only calibration also follows the setting studied in [failure detection without failure data](references.md#failure-prediction).

## Episode-level conformal prediction

Validation selects the rule, window and false-alarm level. Final thresholds use the held-out second half of the calibration pool, after those choices are fixed. The first half supports selection and is excluded from final threshold fitting.

For each successful final calibration trajectory, retain the maximum value of each score. Let $n$ be the number of successful trajectories and $\alpha$ the episode-level false-alarm target. The selected either-score rule assigns $\alpha/2$ to each score. Its ordered threshold index is

$$k=\left\lceil(n+1)(1-\alpha/2)\right\rceil.$$

If $k>n$, the threshold is infinite. The monitor then makes no finite-threshold claim from that calibration sample. Otherwise the threshold is the $k$th smallest maximum.

Under exchangeability of successful calibration and test trajectories, each score's probability of any exceedance is at most $\alpha/2$. The union bound makes the probability of either exceedance at most $\alpha$. The selected target is $\alpha=0.1$.

This probability averages over the independent calibration sample and a fresh successful test episode. It is not a bound conditional on one realized calibration sample, nor a promise about every observed evaluation frequency.

The statement concerns successful trajectories from the calibrated policy and distribution. It does not guarantee detection of failures. It does not transfer automatically to changed dynamics, delayed execution or intervention. Calibration episodes are separate from training, teacher-selection validation and final evaluation.

## Runtime response and measurements

The helper-correction experiment uses a separate both-score monitor with its own calibration. Its simultaneous alarm is a subset of either individual exceedance, so calibrating each score at its declared level also bounds the joint alarm at that level.

A short alarm slows the commanded motion. A sustained alarm requests the scripted helper. Help-seeking training returns control after recovery. The browser's illustrative helper stays active until the episode ends.

A failure becomes final at the task timeout. A failure is caught if its first alarm precedes that time. Lead time is the interval from the first alarm to timeout, conditional on a caught failure. False-alarm rate is the share of successful episodes that contain an alarm.

The report includes failures caught, median lead time and false alarms, each with an interval. The replay plots the score against its threshold and marks the alarm and timeout. A high score means the policy is outside its calibrated behavior, rather than that failure is certain.
