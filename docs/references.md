# References

## ACT

- Tony Z. Zhao et al. Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware. Robotics: Science and Systems XIX, 2023. [DOI: 10.15607/RSS.2023.XIX.016](https://roboticsproceedings.org/rss19/p016.html). Used for conditional variational action chunks and the transformer reconstruction objective.

## Diffusion Policy

- Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, Shuran Song. Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. The International Journal of Robotics Research, 2024. [arXiv:2303.04137](https://arxiv.org/abs/2303.04137). Used for conditional action generation, receding-horizon execution and the spatial camera encoder recipe.

## Flow matching

- Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le. Flow Matching for Generative Modeling. ICLR, 2023. [Conference paper](https://openreview.net/forum?id=PqvMRDCJT9t). Used for the conditional velocity-matching objective and straight Gaussian path.

## Velocity parameterization

- Tim Salimans, Jonathan Ho. Progressive Distillation for Fast Sampling of Diffusion Models. ICLR, 2022. [Conference paper](https://openreview.net/forum?id=TIdIXIpzhoI), [author manuscript](https://arxiv.org/abs/2202.00512). Used for velocity prediction on the cosine variance-preserving path.

## Multistep sampling

- Cheng Lu, Yuhao Zhou, Fan Bao, Jianfei Chen, Chongxuan Li, Jun Zhu. DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models. Machine Intelligence Research 22(4):730-751, 2025. [DOI:10.1007/s11633-025-1562-4](https://doi.org/10.1007/s11633-025-1562-4). Used for the data-prediction exponential multistep update. The straight Flow-path variant is derived separately.

## Consistency models

- Yang Song, Prafulla Dhariwal, Mark Chen, Ilya Sutskever. Consistency Models. ICML, Proceedings of Machine Learning Research 202:32211-32252, 2023. [Paper](https://proceedings.mlr.press/v202/song23a.html). Used for endpoint consistency and adjacent-trajectory distillation with an exponential-moving-average target.

## One-step flow policy

- Shaolong Li, Lichao Sun, Yongchao Chen. One-Step Flow Policy: Self-Distillation for Fast Visuomotor Policies. arXiv:2603.12480, 2026. [Paper](https://arxiv.org/abs/2603.12480). Context for the precision and diversity tradeoff in one-step policies. Its from-scratch training method is not implemented here.

## Real-time chunking

- Kevin Black, Manuel Y. Galliker, Sergey Levine. Real-Time Execution of Action Chunking Flow Policies. arXiv:2506.07339, 2025. [Paper](https://arxiv.org/abs/2506.07339). Used for soft-prefix guidance, inpainting during inference delay, and action-time alignment.

## MobileNetV3

- Andrew Howard, Mark Sandler, Grace Chu, Liang-Chieh Chen, Bo Chen, Mingxing Tan, Weijun Wang, Yukun Zhu, Ruoming Pang, Vijay Vasudevan, Quoc V. Le, Hartwig Adam. Searching for MobileNetV3. ICCV, pp. 1314-1324, 2019. [Paper](https://openaccess.thecvf.com/content_ICCV_2019/html/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.html). Used for the compact pretrained image encoder.

## Failure prediction

- Ralf Romer, Adrian Kobras, Luca Worbis, Angela P. Schoellig. Failure Prediction at Runtime for Generative Robot Policies. NeurIPS, 2025. [arXiv:2510.09459](https://arxiv.org/abs/2510.09459). Used for paired observation/action warnings and successful-episode calibration.
- Chen Xu, Tony Khuong Nguyen, Emma Dixon, Christopher Rodriguez, Patrick Miller, Robert Lee, Paarth Shah, Rares Ambrus, Haruki Nishimura, Masha Itkina. Can We Detect Failures Without Failure Data? Uncertainty-Aware Runtime Failure Detection for Imitation Learning Policies. Robotics: Science and Systems, 2025. [arXiv:2503.08558](https://arxiv.org/abs/2503.08558). Used as context for successful-only failure monitoring. Its flow density estimator is not reproduced.

## Safety filtering

- Aaron D. Ames, Xiangru Xu, Jessy W. Grizzle, Paulo Tabuada. Control Barrier Function Based Quadratic Programs for Safety Critical Systems. IEEE Transactions on Automatic Control 62(8):3861-3876, 2017. [DOI:10.1109/TAC.2016.2638961](https://doi.org/10.1109/TAC.2016.2638961). Used for safe-set constraints and minimally modified control inputs.
- Federico Parma, Cesare Tonola, Nicola Pedrocchi, Manuel Beschi. Embedding ISO 10218 Safety Compliance in Robots via Control Barrier Functions for Human-Robot Collaboration. arXiv:2606.13203, 2026. [Paper](https://arxiv.org/abs/2606.13203). Motivation for motion-aware separation. The sampled affine endpoint model here has its own conditional proof and makes no certification claim.

- Ralf Römer, Julian Balletshofer, Jakob Thumm, Marco Pavone, Angela P. Schoellig, Matthias Althoff. From Demonstrations to Safe Deployment: Path-Consistent Safety Filtering for Diffusion Policies. ICRA, 2026. [arXiv:2511.06385](https://arxiv.org/abs/2511.06385). Motivation for preserving the policy direction during braking. The scalar filter here does not reproduce its trajectory planner or reachability guarantee.

## Residual practice

- Tobias Johannink, Shikhar Bahl, Ashvin Nair, Jianlan Luo, Avinash Kumar, Matthias Loskyll, Juan Aparicio Ojea, Eugen Solowjow, Sergey Levine. Residual Reinforcement Learning for Robot Control. ICRA, pp. 6023-6029, 2019. [DOI:10.1109/ICRA.2019.8794127](https://doi.org/10.1109/ICRA.2019.8794127). Used for the additive residual around a frozen controller.
- John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017. [Paper](https://arxiv.org/abs/1707.06347). Used for the clipped policy objective and generalized advantage estimates.

## Helper corrections

- Stephane Ross, Geoffrey J. Gordon, J. Andrew Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS, Proceedings of Machine Learning Research 15:627-635, 2011. [Paper](https://proceedings.mlr.press/v15/ross11a.html). Used for aggregating expert actions at learner-visited states. Monitor-selected corrections do not inherit the original regret guarantee.

## Software and model sources

The pinned package versions and licenses are listed in [Third-party software](../THIRD_PARTY.md). The dependency locks contain the complete installation set.

- [MuJoCo](https://mujoco.readthedocs.io/) and its official JavaScript bindings provide simulation and browser physics. [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) supplies the Panda model.
- [PyTorch](https://pytorch.org/docs/stable/index.html) provides tensor operations, training and automatic differentiation. Torchvision supplies ResNet-18 for the spatial camera encoder. [timm](https://huggingface.co/docs/timm/) supplies the MobileNetV3 encoder. The pretrained [model card](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k) records its license and normalization.
- [LeRobot dataset v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) defines the trajectory format. Its writer and reader are used directly. Hugging Face Datasets, PyArrow and pandas handle the columnar records.
- [ONNX](https://onnx.ai/) defines the exported computation graphs. [ONNX Runtime](https://onnxruntime.ai/docs/) executes them in Python, C++ and the browser. Its static quantization API produces the INT8 comparison.
- [OSQP](https://osqp.org/docs/) solves the separation quadratic programs. NumPy and SciPy provide the numerical operations and independent optimization checks.
- React renders the interface. TypeScript checks its types. Three.js draws the scene, Vite builds the static site, and Inter supplies the typeface. Their exact source packages are identified in the JavaScript lockfile and third-party inventory.
- pytest and Vitest run the tests. Ruff and mypy check Python code. axe-core and Lighthouse check accessibility; Puppeteer drives the browser integration checks. Matplotlib renders the scientific figures. ImageIO and FFmpeg encode the recorded rollouts.
- cryptography verifies Ed25519 signatures for the release-file inventory. The signature binds the audited file hashes to the verification key.

## Noise-space practice

- Andrew Wagenmaker, Yunchu Zhang, Mitsuhiko Nakamoto, Seohong Park, Waleed Yagoub, Anusha Nagabandi, Abhishek Gupta, Sergey Levine. Steering Your Diffusion Policy with Latent Space Reinforcement Learning. CoRL, Proceedings of Machine Learning Research 305:258-282, 2025. [Paper](https://proceedings.mlr.press/v305/wagenmaker25a.html). Used for online reinforcement learning in the bounded input-noise space of a frozen generative policy.

- Tuomas Haarnoja, Aurick Zhou, Kristian Hartikainen, George Tucker, Sehoon Ha, Jie Tan, Vikash Kumar, Henry Zhu, Abhishek Gupta, Pieter Abbeel, Sergey Levine. Soft Actor-Critic Algorithms and Applications. arXiv:1812.05905, 2018. [Paper](https://arxiv.org/abs/1812.05905). Used for twin value networks, entropy-adjusted targets and automatic temperature tuning.

## Noisy expert trajectories

- Michael Laskey, Jonathan Lee, Roy Fox, Anca Dragan and Ken Goldberg. [DART: Noise Injection for Robust Imitation Learning](https://proceedings.mlr.press/v78/laskey17a.html). CoRL, PMLR 78:143-156, 2017. Noise during expert execution provides corrective labels at perturbed states.


## Integer controllers

- Fabian Kresse and Christoph H. Lampert. [Learning Quantized Continuous Controllers for Integer Hardware](https://arxiv.org/abs/2511.07046v1). arXiv:2511.07046, 2025. Used for integer execution after input quantization and refinement with quantization in the training loop. Its synthesized hardware results are not measurements of these policies.
