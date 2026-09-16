# Third-party software and assets

Project source is MIT licensed. Third-party software retains its own terms. The [complete package inventory](licenses/inventory.json) records pinned Python and JavaScript versions, licenses and source links. Installation locks are `requirements.lock`, `requirements-format.txt` and `web/package-lock.json`.

## Assets distributed with the site

| Component | Version or source | License | Full text |
|---|---|---|---|
| MuJoCo WebAssembly | Official bindings, 3.9.0 | Apache-2.0 | [License](web/public/licenses/mujoco.txt), [dependency notices](web/public/licenses/mujoco-notices.txt) |
| Panda model | MuJoCo Menagerie, revision recorded in the model manifest | Apache-2.0 | [License](web/public/licenses/panda.txt) |
| ONNX Runtime Web | 1.23.2 | MIT, with dependency notices | [License](web/public/licenses/onnxruntime.txt), [dependency notices](web/public/licenses/onnxruntime-notices.txt) |
| React and React DOM | 19.2.0 | MIT | [License](web/public/licenses/react.txt) |
| Three.js | 0.181.2 | MIT | [License](web/public/licenses/three.txt) |
| Inter font files | Fontsource package 5.3.0 | SIL Open Font License 1.1 | [License](web/public/licenses/inter.txt) |

The Panda kinematic and mesh assets retain the upstream license. The task objects, human capsules and control code are project source. The model is modified for table placement and Cartesian control. The source revision and modifications are recorded in `assets/robot/source.json`. The audited file inventory records hashes of the distributed assets.

The `timm/mobilenetv3_small_100.lamb_in1k` encoder uses the Apache-2.0 license stated in its model card. Its pinned revision is `76b303ec28c466e9df37f4745dfb7aef20ab87ae`. Learned policy weights and rendered trajectories follow [DATA_NOTICE.md](DATA_NOTICE.md). Encoder weights are fetched for reproduction and are not part of the browser payload.

## Python environment

The table gives each package's main license. Binary wheels can include separately licensed dependencies; their original notices remain in the installed distribution. Python wheels and CUDA libraries are not redistributed in this repository.

| Package | Version | Main license |
|---|---|---|
| [absl-py](https://pypi.org/project/absl-py/2.5.1/) | 2.5.1 | Apache-2.0 |
| [accelerate](https://pypi.org/project/accelerate/1.11.0/) | 1.11.0 | Apache-2.0 |
| [aiohappyeyeballs](https://pypi.org/project/aiohappyeyeballs/2.7.1/) | 2.7.1 | PSF-2.0 |
| [aiohttp](https://pypi.org/project/aiohttp/3.14.5/) | 3.14.5 | Apache-2.0 AND MIT |
| [aiosignal](https://pypi.org/project/aiosignal/1.4.0/) | 1.4.0 | Apache-2.0 |
| [attrs](https://pypi.org/project/attrs/26.1.0/) | 26.1.0 | MIT |
| [av](https://pypi.org/project/av/16.0.1/) | 16.0.1 | BSD-3-Clause |
| [certifi](https://pypi.org/project/certifi/2026.11.20/) | 2026.11.20 | MPL-2.0 |
| [cffi](https://pypi.org/project/cffi/2.1.1/) | 2.1.1 | MIT-0 |
| [charset-normalizer](https://pypi.org/project/charset-normalizer/3.5.3/) | 3.5.3 | MIT |
| [cloudpickle](https://pypi.org/project/cloudpickle/3.1.3/) | 3.1.3 | BSD-3-Clause |
| [colorama](https://pypi.org/project/colorama/0.4.6/) | 0.4.6 | BSD-3-Clause |
| [coloredlogs](https://pypi.org/project/coloredlogs/15.0.1/) | 15.0.1 | MIT |
| [contourpy](https://pypi.org/project/contourpy/1.3.3/) | 1.3.3 | BSD-3-Clause |
| [cryptography](https://pypi.org/project/cryptography/46.0.3/) | 46.0.3 | Apache-2.0 OR BSD-3-Clause |
| [cycler](https://pypi.org/project/cycler/0.12.1/) | 0.12.1 | BSD-3-Clause |
| [datasets](https://pypi.org/project/datasets/4.1.1/) | 4.1.1 | Apache-2.0 |
| [dill](https://pypi.org/project/dill/0.4.0/) | 0.4.0 | BSD-3-Clause |
| [einops](https://pypi.org/project/einops/0.8.1/) | 0.8.1 | MIT |
| [etils](https://pypi.org/project/etils/1.15.0/) | 1.15.0 | Apache-2.0 |
| [filelock](https://pypi.org/project/filelock/4.2.4/) | 4.2.4 | MIT |
| [flatbuffers](https://pypi.org/project/flatbuffers/25.12.19/) | 25.12.19 | Apache-2.0 |
| [fonttools](https://pypi.org/project/fonttools/4.69.1/) | 4.69.1 | MIT |
| [frozenlist](https://pypi.org/project/frozenlist/1.8.0/) | 1.8.0 | Apache-2.0 |
| [fsspec](https://pypi.org/project/fsspec/2025.9.0/) | 2025.9.0 | BSD-3-Clause |
| [glfw](https://pypi.org/project/glfw/2.11.0/) | 2.11.0 | MIT |
| [huggingface-hub](https://pypi.org/project/huggingface-hub/0.35.3/) | 0.35.3 | Apache-2.0 |
| [humanfriendly](https://pypi.org/project/humanfriendly/10.0/) | 10.0 | MIT |
| [idna](https://pypi.org/project/idna/3.21/) | 3.21 | BSD-3-Clause |
| [ImageIO](https://pypi.org/project/ImageIO/2.37.2/) | 2.37.2 | BSD-2-Clause |
| [imageio-ffmpeg](https://pypi.org/project/imageio-ffmpeg/0.6.0/) | 0.6.0 | BSD-2-Clause |
| [iniconfig](https://pypi.org/project/iniconfig/2.3.1/) | 2.3.1 | MIT |
| [Jinja2](https://pypi.org/project/Jinja2/3.1.6/) | 3.1.6 | BSD-3-Clause |
| [joblib](https://pypi.org/project/joblib/1.6.0/) | 1.6.0 | BSD-3-Clause |
| [jsonlines](https://pypi.org/project/jsonlines/4.0.0/) | 4.0.0 | BSD-3-Clause |
| [kiwisolver](https://pypi.org/project/kiwisolver/1.5.1/) | 1.5.1 | BSD-3-Clause |
| [MarkupSafe](https://pypi.org/project/MarkupSafe/3.0.3/) | 3.0.3 | BSD-3-Clause |
| [matplotlib](https://pypi.org/project/matplotlib/3.10.7/) | 3.10.7 | PSF-based Matplotlib license |
| [ml_dtypes](https://pypi.org/project/ml_dtypes/0.7.0/) | 0.7.0 | Apache-2.0 |
| [mpmath](https://pypi.org/project/mpmath/1.3.0/) | 1.3.0 | BSD-3-Clause |
| [mujoco](https://pypi.org/project/mujoco/3.9.0/) | 3.9.0 | Apache-2.0 |
| [multidict](https://pypi.org/project/multidict/7.2.1/) | 7.2.1 | Apache-2.0 |
| [multiprocess](https://pypi.org/project/multiprocess/0.70.16/) | 0.70.16 | BSD-3-Clause |
| [mypy](https://pypi.org/project/mypy/1.18.2/) | 1.18.2 | MIT |
| [mypy_extensions](https://pypi.org/project/mypy_extensions/1.2.0/) | 1.2.0 | MIT |
| [networkx](https://pypi.org/project/networkx/3.6.1/) | 3.6.1 | BSD-3-Clause |
| [numpy](https://pypi.org/project/numpy/2.4.6/) | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| [onnx](https://pypi.org/project/onnx/1.19.1/) | 1.19.1 | Apache-2.0 |
| [onnxruntime](https://pypi.org/project/onnxruntime/1.23.2/) | 1.23.2 | MIT |
| [osqp](https://pypi.org/project/osqp/1.1.3/) | 1.1.3 | Apache-2.0 |
| [packaging](https://pypi.org/project/packaging/26.4/) | 26.4 | Apache-2.0 OR BSD-2-Clause |
| [pandas](https://pypi.org/project/pandas/2.3.3/) | 2.3.3 | BSD-3-Clause |
| [pathspec](https://pypi.org/project/pathspec/0.12.1/) | 0.12.1 | MPL-2.0 |
| [pillow](https://pypi.org/project/pillow/13.0.0/) | 13.0.0 | MIT-CMU |
| [pip](https://pypi.org/project/pip/26.3/) | 26.3 | MIT |
| [pluggy](https://pypi.org/project/pluggy/1.7.0/) | 1.7.0 | MIT |
| [propcache](https://pypi.org/project/propcache/0.5.4/) | 0.5.4 | Apache-2.0 |
| [protobuf](https://pypi.org/project/protobuf/7.36.2/) | 7.36.2 | BSD-3-Clause |
| [psutil](https://pypi.org/project/psutil/7.2.2/) | 7.2.2 | BSD-3-Clause |
| [pyarrow](https://pypi.org/project/pyarrow/22.0.0/) | 22.0.0 | Apache-2.0 |
| [pycparser](https://pypi.org/project/pycparser/3.12/) | 3.12 | BSD-3-Clause |
| [Pygments](https://pypi.org/project/Pygments/2.21.0/) | 2.21.0 | BSD-2-Clause |
| [PyOpenGL](https://pypi.org/project/PyOpenGL/3.1.10/) | 3.1.10 | BSD-style |
| [pyparsing](https://pypi.org/project/pyparsing/3.3.3/) | 3.3.3 | MIT |
| [pypdf](https://pypi.org/project/pypdf/6.3.0/) | 6.3.0 | BSD-3-Clause |
| [pyreadline3](https://pypi.org/project/pyreadline3/3.5.6/) | 3.5.6 | BSD-3-Clause |
| [pytest](https://pypi.org/project/pytest/8.4.2/) | 8.4.2 | MIT |
| [python-dateutil](https://pypi.org/project/python-dateutil/4.0.0/) | 4.0.0 | BSD-3-Clause |
| [pytz](https://pypi.org/project/pytz/2026.6/) | 2026.6 | MIT |
| [PyYAML](https://pypi.org/project/PyYAML/6.0.4/) | 6.0.4 | MIT |
| [requests](https://pypi.org/project/requests/2.34.2/) | 2.34.2 | Apache-2.0 |
| [ruff](https://pypi.org/project/ruff/0.14.5/) | 0.14.5 | MIT |
| [safetensors](https://pypi.org/project/safetensors/0.8.0/) | 0.8.0 | Apache-2.0 |
| [scipy](https://pypi.org/project/scipy/1.16.3/) | 1.16.3 | BSD-3-Clause |
| [setuptools](https://pypi.org/project/setuptools/80.9.0/) | 80.9.0 | MIT |
| [sympy](https://pypi.org/project/sympy/1.14.0/) | 1.14.0 | BSD-3-Clause |
| [timm](https://pypi.org/project/timm/1.0.31/) | 1.0.31 | Apache-2.0 |
| [torch](https://pypi.org/project/torch/2.9.1/) | 2.9.1+cu128 | BSD-3-Clause |
| [torchvision](https://pypi.org/project/torchvision/0.24.1/) | 0.24.1+cu128 | BSD-3-Clause |
| [tqdm](https://pypi.org/project/tqdm/4.70.1/) | 4.70.1 | MPL-2.0 AND MIT |
| [typing_extensions](https://pypi.org/project/typing_extensions/4.16.0/) | 4.16.0 | PSF-2.0 |
| [tzdata](https://pypi.org/project/tzdata/2026.6/) | 2026.6 | Apache-2.0 |
| [urllib3](https://pypi.org/project/urllib3/2.8.0/) | 2.8.0 | MIT |
| [xxhash](https://pypi.org/project/xxhash/4.1.0/) | 4.1.0 | BSD-2-Clause |
| [yarl](https://pypi.org/project/yarl/1.25.1/) | 1.25.1 | Apache-2.0 |
| [zipp](https://pypi.org/project/zipp/4.1.2/) | 4.1.2 | MIT |
| [lerobot](https://pypi.org/project/lerobot/0.4.4/) | 0.4.4 | Apache-2.0 |

## JavaScript and build tools

Runtime and development dependencies are separately identified in the package inventory. The site retains the full notices for bundled runtime assets. Vite's third-party license comments remain in compiled JavaScript.

The standalone C++ example links against ONNX Runtime. Its source is MIT licensed; runtime binaries and compiler tools are installed separately. FFmpeg is used as a local encoding tool. Its executable is not redistributed. Recordings do not contain library code.

No source from the noncommercial Flow Matching reference implementation is included. The mathematical objectives and solvers are implemented independently.
