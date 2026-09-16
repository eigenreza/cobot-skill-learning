# Deployment and timing

The live page runs the physical model and learned policy on the visitor's device. MuJoCo supplies WebAssembly physics. ONNX Runtime executes the exported network. The page needs static files only.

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
