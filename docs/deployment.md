# Deployment and timing

The live page runs the physical model and learned policy on the visitor's device. MuJoCo supplies WebAssembly physics. ONNX Runtime executes the exported network. The page needs static files only.

## Which measurement answers which question

| Measurement | Execution path | Interpretation |
|---|---|---|
| Native policy latency | PyTorch on the named CPU | Time to generate one action chunk with the specified sampler |
| Exported float versus INT8 | ONNX Runtime with matched models and inputs | Numerical agreement, closed-loop success and runtime cost after export |
| Browser timing | ONNX Runtime Web on the reported backend | Policy-call latency on the measured browser and device |
| C++ fixed-rate loop | ONNX Runtime with preallocated inputs | Inference duration and lateness relative to the requested start schedule |
| Integer-arithmetic emulation | Explicit integer network operations on CPU | Closed-loop success, packed weight storage and operation counts |

The live workspace uses FP32, meaning floating-point values with 32-bit storage. The INT8 comparison and low-bit emulator are separate studies. Their measurements do not change which arithmetic the live model uses.

For a latency table, p50 is the median call duration. The p99 value is the 99th percentile of recorded call durations. Start-time lateness measures when inference begins relative to its scheduled start. Frame rate measures rendering, and control rate measures executed control ticks. These quantities have different denominators and are reported separately.

## Export and numerical parity

Export includes observation normalization, sampling and action clipping. Random-input tests compare native PyTorch and ONNX actions. Real-time chunking has a separate export with the preceding plan and prefix constraints as inputs. Its derivative calculation is checked against automatic differentiation.

The browser constructs observations in the same order as Python. Physics fixtures replay matching control sequences through native MuJoCo and its JavaScript bindings. Observation and action parity tests catch differences in history handling or coordinate conventions. Every distributed FP32 action graph is checked, including both ordinary and long-chunk guidance graphs. [Browser parity records](../results/browser-parity.json) bind the model hashes, state counts and observed errors to the Python reference fixture.

Each exported model records its operator-set version, byte count and SHA-256 hash. Descriptive model metadata is removed. The site loads models on demand and displays the backend actually in use.

## INT8 quantization

INT8 stores selected weights and activations using signed eight-bit integers. Static calibration chooses their scales from training observations and noise samples. The implementation uses per-channel weights and quantize/dequantize operators around matrix products, following the [ONNX Runtime documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

Float and quantized models are compared on matched validation episodes before a serving decision. The declared acceptance rule uses the lower endpoint of the paired success-difference interval. Test episodes are reported for both versions, whether or not the quantized version meets the rule. These frozen test cells are labeled `evaluation`; their outcomes supply the headline comparison, separately from the `validation` cells. The live workspace uses floating-point policies; the timing view measures both precisions.

A smaller file need not execute faster. Runtime overhead and supported integer kernels determine the measured latency. Numerical action error and closed-loop task success are both reported because small errors can accumulate during contact.

## Browser loading and timing

The physical scene is prepared before the inference runtime finishes loading. The loading message stays visible until the policy is ready. The CPU-only WebAssembly runtime is loaded when no usable WebGPU adapter is available. Self-hosted fonts and compact geometry keep the initial scene transfer small.

The browser measures policy calls on fixed inputs after warming the runtime. The dedicated timing page records each call and the backend used. A missing backend is reported as unavailable. CPU and GPU timings are never pooled into one estimate.

The live inference readout times the primary action sample. Auxiliary samples and monitor work are included in the scheduler's computation delay. These costs affect the achieved control rate. The simulation reports its achieved control and rendering rates. Small screens use a recorded episode instead of live physics.

## Edge deployment and the C++ loop

`cpp/control_loop.cpp` uses the [ONNX Runtime C++ interface](https://onnxruntime.ai/docs/get-started/with-cpp.html). It keeps input buffers allocated and requests inference at a fixed period. Inputs cycle through a recorded matrix, and the first output is checked against Python.

The loop records inference duration, lateness relative to the absolute schedule and intervals between starts. Windows uses a process-local high-resolution waitable timer with a short final yield interval. Other platforms use the standard monotonic-clock sleep. A general-purpose operating system can still delay the thread.

Resource-constrained deployment must fit the controller's compute and memory limits. The inference loop does not control hardware and does not include a robot driver. Its timing report measures the policy path on a small laptop CPU. Transfer to an embedded robot computer requires measuring the complete sensing and actuation path on that device.

## Reproduction and integrity

Pinned Python and JavaScript dependencies describe the measured software. The public file audit is checked locally with its vocabulary key. A signed inventory binds the successful audit to the exact released files. CI verifies the inventory without receiving private keys. It does not claim to rerun the keyed vocabulary scan.

Local audit and verification commands accept external exclude files through `--exclude-file`. CI checks a public checkout and needs no local exclusions.

Changing a covered file invalidates that inventory. The signature supplies integrity evidence for the audited tree, while the executable tests verify its behavior. See [reproduction](reproduce.md) for the commands and [third-party notices](../THIRD_PARTY.md) for licenses.

## Integer computation graph

The integer-arithmetic study emulates every network operation after input quantization with integer values. This follows the arithmetic boundary in [quantized continuous controllers](references.md#integer-controllers). It is separate from ONNX Runtime's quantize/dequantize comparison. The models are two-step Flow for insertion and ACT for pushing.

Training histories set activation ranges. Weights use symmetric per-output-channel scales for linear layers; other learned tensors use one scale. The sweep packs weights into eight, six or four bits. Activations are clamped to signed eight-bit ranges, while softmax probabilities use an unsigned eight-bit range. Matrix products accumulate in 64-bit integers. Fixed integer multipliers rescale their outputs, with overflow checks before multiplication. The emulator does not claim that this accumulator width is necessary on other hardware.

SiLU and GELU use lookup tables indexed by quantized input. Softmax subtracts the largest score, looks up integer exponentials, and normalizes with integer division. Layer normalization uses integer centering, an integer square root and integer division. Biases and nonlinear lookup tables are included in the separate buffer-memory count. Flow computes its observation features once and reuses them in both velocity evaluations.

Let a layer contain $n$ quantized values $q_i$ with input scale $a$. Define $c_i=nq_i-\sum_jq_j$. The normalization denominator is the integer square root of $n\sum_i c_i^2+\epsilon n^4/a^2$, with the constant term rounded during compilation. Dividing $nc_i$ by this denominator approximates the normalized value before its learned scale and bias. Tests compare this operation with floating-point layer normalization, including nearly constant inputs where $\epsilon$ matters.

If four-bit post-training quantization misses the declared validation margin, one fixed refinement fits the frozen float model's actions on training histories. Quantized weights and activations appear in its forward computation, while a straight-through gradient supplies derivatives. Activation ranges remain frozen. The refined weights are compiled back to the integer graph before evaluation. No evaluation episode changes calibration, refinement or precision selection.

Only observation normalization, input quantization and final action conversion use floating-point arithmetic at the environment boundary. Packed weight storage and multiply-accumulates describe the emulated inference graph. They do not measure hardware synthesis, accelerator resources or accelerator timing.

## Integer-arithmetic emulation

<!-- integer-results:start -->
| Policy / task | Weight bits | Refinement | Validation completion |
|---|---:|---|---:|
| FLOW / insert | Float | No | 98.9% |
| FLOW / insert | 8 | No | 78.9% |
| FLOW / insert | 6 | No | 67.8% |
| FLOW / insert | 4 | No | 54.4% |
| FLOW / insert | 4 | Yes | 84.4% |
| ACT / push | Float | No | 92.2% |
| ACT / push | 8 | No | 93.3% |
| ACT / push | 6 | No | 92.2% |
| ACT / push | 4 | No | 76.7% |
| ACT / push | 4 | Yes | 95.6% |

Validation selects the lowest integer weight precision within two percentage points of float. One fixed quantization-aware refinement is tried only when four-bit post-training quantization misses that margin.

| Policy / task | Selected weight bits | Within validation margin | Float completion | Integer completion | Paired change | Packed weights (kB) | Other typed buffers (kB) | Multiply-accumulates per chunk |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| FLOW / insert | 4 | No | 99.0% [97.3, 100.0] | 85.0% [78.7, 90.7] | -14.0 pp [-20.3, -8.7] | 68.352 | 32.488 | 225792 |
| ACT / push | 4 | Yes | 91.0% [87.0, 94.3] | 91.7% [88.3, 95.0] | 0.7 pp [-3.3, 4.3] | 93.024 | 59.232 | 1075712 |

Frozen estimates use three training seeds, 100 paired episodes per seed and hierarchical 95% intervals. All intermediate activations have eight-bit ranges. This is integer-arithmetic emulation on CPU, without hardware synthesis or accelerator timing.

A kB is 1,000 bytes. Weight storage is the packed payload. Other typed buffers include biases, integer rescaling coefficients, lookup tables, constants and input normalization. Archive/text overhead and temporary emulator arrays are excluded. Multiply-accumulates count dense and attention matrix products; scalar rescaling, normalization and lookups are excluded. If no precision meets the validation margin, the selected integer is a reported comparison and float remains the retained policy.

The fixed refinement used 6 training runs and 766.9 seconds of timed updates on Intel Core i7-1165G7, two single-thread CPU workers. Post-training calibration uses training histories only.

![Selected integer-arithmetic comparison](../results/figures/integer-arithmetic.png)
<!-- integer-results:end -->
