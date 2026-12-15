# Feature Matching and Panorama Stitching Project

This is a repository for benchmarking and developing methods of image feature matching and panorama stitching. The project combines classical and deep-learning-based methods. We provide multiple backends for neural network inference, including PyTorch, ONNX Runtime, OpenCV DNN, and ExecuTorch. Samples for accuracy and performance evaluation on the HPatches dataset are also provided.

## Repository structure

- `src` is a directory that contains sources of the library.

  - `feature_matcher.py` contains high-level wrapper interfaces for feature detection, description, and matching;
  - `detectors.py`, `descriptors.py`, `matchers.py` includes interfaces and its implementations for classical methods;
  - `dnn_*.py` includes neural network extractors, matchers, and end-to-end pipelines;
  - `algorithms.py` contains a registry of methods, backends, and compatible combinations;
  - `backend` is a directory containing adapters for PyTorch, ONNX Runtime, OpenCV DNN, and ExecuTorch.

- `stitching` includes sources for panorama stitching (the detailed staged pipeline and adapters for methods from `src`).
- `samples` is a directory that contains two-image matching, accuracy and performance benchmarks,
  panorama stitching, and helper scenarios.
- `samples/configs` contains example YAML configurations for the panorama pipeline.
- `models` includes scripts to download and convert models. Downloaded weights are not stored
  in the repository.
- `thirdparty` is a directory containing external method implementations included as Git submodules.
- `tests` contains unit and integration tests, including smoke tests with real models.
- `test_data` contains images for examples and tests.
- `results` includes an example of measurement results.
- `.github/workflows` is a directory of CI configuration for tests and style checks.
- `requirements.txt`, `requirements_ci.txt` contains dependencies for the base and test environments.
- `setup.cfg` is a file with pytest and flake8 settings.

## Deployment on x86-64

This template targets Linux with Python 3.12. All Python dependencies in this section are installed using `pip`.

### 1. Obtain the source code

```bash
git clone --recurse-submodules <REPOSITORY_URL>
cd feature-matching-mini

# If the repository was cloned without submodules:
git submodule update --init --recursive
```

### 2. Create an environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements_ci.txt
python -m pip install ./thirdparty/lightglue
python -m pip install pandas pyyaml
```

To enable ExecuTorch support, install a runtime compatible with your Python version:

```bash
python -m pip install executorch
```

ExecuTorch is optional and is not included in `requirements_ci.txt`. Without it, you can use PyTorch, ONNX Runtime, and OpenCV DNN.

### 3. Verify the environment

```bash
python - <<'PY'
import cv2
import onnxruntime
import torch

print('OpenCV:', cv2.__version__)
print('ONNX Runtime:', onnxruntime.__version__)
print('PyTorch:', torch.__version__)
assert cv2.__version__.startswith('5.')
assert hasattr(cv2, 'xfeatures2d')
PY

# If ExecuTorch is installed:
python -c "from executorch.runtime import Runtime; print('ExecuTorch:', Runtime.get())"
```

The project uses contrib modules from OpenCV 5. The `cv2.xfeatures2d` module is required
for some classical descriptors.

### 4. Generate accuracy, performance, and panorama results

Accuracy evaluation on the HPatches dataset:

```bash
bash samples/run_hpatches_table.sh \
  -p <HPATCHES_DIR> \
  -m <MODELS_DIR> \
  -o <OUTPUT_DIR> \
  -n <ITERATIONS> \
  -et <THRESHOLD_1> <THRESHOLD_2> ...
```

The resulting metrics are saved to `results/x86/accuracy/hpatches_results.csv`.

Performance measurement:

```bash
python samples/performance_benchmark_table.py \
  -i1 <IMAGE_1> \
  -i2 <IMAGE_2> \
  -o <OUTPUT_FILE> \
  -d <DEVICE> \
  -n <ITERATIONS> \
  --methods <METHOD_1> <METHOD_2> \
  --backends <BACKEND_1> <BACKEND_2> \
  --model-dir <MODELS_DIR> \
  --num-keypoints <KEYPOINTS>
```

Panorama stitching:

```bash
cp samples/configs/detailed_stitching_src_config.yaml results/x86_panorama.yaml
# Set images_dir, out_file_name, report_file_name, methods, and model paths in the copied file.
python samples/panorama_stitching_sample.py --config results/x86_panorama.yaml
```

The panorama and its staged timing report are written to the paths configured in `out_file_name` and `report_file_name`.

## Sample usage

The examples in this section are method-independent. Available method names and compatible combinations are defined in `src/algorithms.py`.

### Match two images

```bash
python samples/match_cv.py \
  -i1 <IMAGE_1> \
  -i2 <IMAGE_2> \
  -det <DETECTOR> \
  -des <DESCRIPTOR> \
  -mat <MATCHER> \
  -s <OUTPUT_FILE>
```

The sample saves a visualization and opens it in an OpenCV window. It requires a graphical environment; on a headless server, use the benchmarks or the panorama sample instead.

### Tabular performance benchmark

```bash
python samples/performance_benchmark_table.py \
  -i1 <IMAGE_1> \
  -i2 <IMAGE_2> \
  -o <OUTPUT_FILE> \
  -d <DEVICE> \
  -n <ITERATIONS> \
  --methods <METHOD_1> <METHOD_2> \
  --backends <BACKEND_1> <BACKEND_2> \
  --model-dir <MODELS_DIR> \
  --num-keypoints <KEYPOINTS>
```

The output is a CSV file containing minimum and mean times for individual stages and the complete pipeline. Backend choices are `torch`, `onnx`, `opencv`, and `executorch`; the corresponding runtime and model files must be available.

### Accuracy evaluation on HPatches

An extracted `hpatches-sequences-release` dataset is required:

```bash
bash samples/run_hpatches_table.sh \
  -p <HPATCHES_DIR> \
  -m <MODELS_DIR> \
  -o <OUTPUT_DIR> \
  -n <ITERATIONS> \
  -et <THRESHOLD_1> <THRESHOLD_2> ...
```

Where:

- `-p`: `<HPATCHES_DIR>` is the path to `hpatches-sequences-release`;
- `-m`: `<MODELS_DIR>` is the directory containing converted models;
- `-n`: `<ITERATIONS>` is the number of scenes;
- `-et`: `<THRESHOLD_1> <THRESHOLD_2> ...`  specifies pixel thresholds for metric evaluation;
- `-o`: `<OUTPUT_DIR>` is the path to save results.

For a quick check, use `-n 1`. Combinations that have already been evaluated are skipped by default; add `--no-skip` to recompute them. Use `--methods` and `--backends` of the underlying Python benchmark when a different method set is required.

### Stitch a panorama using a YAML configuration

Create your own configuration based on the example:

```bash
cp samples/configs/detailed_stitching_src_config.yaml results/my_panorama.yaml
```

Set the following fields in the new file:

- `images_dir` — the directory containing images;
- `out_file_name` — the output panorama path;
- `report_file_name` — the staged timing report path;
- `detector`, `descriptor`, `matcher` — the selected methods;
- `src_config` — backends and model paths required by the selected methods.

Run:

```bash
python samples/panorama_stitching_sample.py --config results/my_panorama.yaml
```

### Run performance benchmarks and panorama stitching together

```bash
bash samples/run_performance_and_panoramas.sh \
  -i <IMAGES_DIR> \
  -m <MODELS_DIR> \
  -o <OUTPUT_DIR> \
  -n 10
```

The script uses the currently active Python interpreter, runs the performance benchmark, generates YAML configurations, and performs sequential image matching for panorama stitching. Results are saved to the `configs/`, `panoramas/`, `reports/`, and `logs/` subdirectories inside `results/full_run/`.

## Deployment on RISC-V: x86-64 build host and RISC-V target

This template uses two machines:

- an **x86-64 build host**, which downloads or converts all models;
- a **64-bit RISC-V target**, which runs inference, benchmarks, and panorama stitching.

Model conversion is performed **only on the x86-64 build host**. The RISC-V target needs runtime packages, but does not need the ONNX export packages or the ExecuTorch conversion toolchain.

### 1. Prepare the x86-64 build host

Clone the repository and create the build environment as described in the x86-64 section:

```bash
git clone --recurse-submodules <REPOSITORY_URL>
cd feature-matching-mini
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements_ci.txt
python -m pip install ./thirdparty/lightglue pandas pyyaml
python -m pip install executorch onnx onnxscript torchvision
```

Access to external model sources is required because the original PyTorch weights may be downloaded during conversion.

### 2. Obtain the converted models on the x86-64 build host

The preferred option is to download the prebuilt models:

```bash
bash models/download_models.sh
```

The script downloads ONNX, external ONNX data, and XNNPACK ExecuTorch files into `models/`. If the complete set already exists, a subsequent run does not download it again.

If the prebuilt archive is unavailable, convert the models locally on this x86-64 host. First convert DISK, ALIKED, and SuperPoint extractors:

```bash
for method in disk_lightglue aliked_lightglue superpoint_lightglue; do
  case "$method" in
    disk_lightglue) shape=(1 3 1024 1024) ;;
    aliked_lightglue) shape=(1 3 640 640) ;;
    superpoint_lightglue) shape=(1 3 480 640) ;;
  esac

  python models/convert_lightglue_benchmark.py \
    --model-name "$method" \
    --format onnx \
    --input-shape "${shape[@]}" \
    --num-keypoints 512 \
    --output-dir models

  python models/convert_lightglue_benchmark.py \
    --model-name "$method" \
    --format executorch \
    --input-shape "${shape[@]}" \
    --num-keypoints 512 \
    --partitioner xnnpack \
    --output-dir models
done

# The benchmark scripts use this filename for the DISK ONNX extractor.
# Keep disk_lightglue.onnx.data in the same directory.
cp models/disk_lightglue.onnx models/disk_1024.onnx
```

Then convert LightGlue for every supported feature type:

```bash
for features in sift disk aliked doghardnet superpoint; do
  python models/convert_lightglue_benchmark.py \
    --model-name lightglue \
    --format onnx \
    --input-shape 1 3 480 640 \
    --num-keypoints 512 \
    --matcher-features "$features" \
    --output-dir models

  python models/convert_lightglue_benchmark.py \
    --model-name lightglue \
    --format executorch \
    --input-shape 1 3 480 640 \
    --num-keypoints 512 \
    --matcher-features "$features" \
    --partitioner xnnpack \
    --output-dir models
done
```

OpenCV DNN can use the same ONNX extractor files. OpenCV-specific LightGlue graphs are also generated on the x86-64 host:

```bash
for features in sift disk aliked doghardnet superpoint; do
  python models/convert_lightglue_opencv.py \
    --features "$features" \
    --output-dir models
done
```

The last command requires the legacy base graph at `models/disk_lightglue_2outputs.onnx`. If this base graph is unavailable, use the ONNX Runtime and ExecuTorch models generated above or obtain the required base graph separately; the OpenCV-specific conversion cannot run without it.

The resulting ExecuTorch models use static input sizes and XNNPACK delegation:

- SuperPoint — input `1x3x480x640`;
- DISK — input `1x3x1024x1024`;
- ALIKED — input `1x3x640x640`;
- LightGlue for SIFT, DISK, ALIKED, SuperPoint, and DoGHardNet — 512 keypoints.

Adapters resize input images and transform coordinates back to the original image size automatically.

### 3. Prepare the RISC-V target

Install the system packages required at runtime. For a Debian-based distribution, an example is:

```bash
sudo apt-get update
sudo apt-get install -y git curl unzip build-essential cmake python3-venv
```

Adapt package names and installation commands to your distribution. Then clone the source code and create a virtual environment:

```bash
git clone --recurse-submodules <REPOSITORY_URL>
cd feature-matching-mini
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

The availability of prebuilt PyTorch, ONNX Runtime, OpenCV, and ExecuTorch runtime packages depends on the distribution and processor. Prepare compatible RISC-V wheel files or build the runtime libraries from source:

```bash
export TORCH_WHEEL=<PYTORCH_RISCV64_WHEEL>
export ONNXRUNTIME_WHEEL=<ONNXRUNTIME_RISCV64_WHEEL>
export OPENCV_WHEEL=<OPENCV_CONTRIB_RISCV64_WHEEL>
export EXECUTORCH_WHEEL=<EXECUTORCH_RISCV64_WHEEL>

python -m pip install "$TORCH_WHEEL"
python -m pip install "$ONNXRUNTIME_WHEEL"
python -m pip install "$OPENCV_WHEEL"
python -m pip install -r requirements_ci.txt
python -m pip install ./thirdparty/lightglue pandas pyyaml

# Only for the ExecuTorch runtime:
python -m pip install "$EXECUTORCH_WHEEL"
```

If a library is already installed from a system repository or built manually, skip the corresponding `pip install` command. OpenCV must be a contrib build compatible with OpenCV 5. The `onnxscript` package and model conversion scripts are not required on the target.

### 4. Copy the models from the x86-64 host to the RISC-V target

Run this command on the x86-64 build host after cloning the repository on the target:

```bash
rsync -av --progress models/ \
  <RISCV_USER>@<RISCV_HOST>:<RISCV_REPOSITORY_DIR>/models/
```

Copy the complete directory, including every `.onnx.data` file. These files contain external ONNX tensor data and are required for inference. Do not run the conversion scripts on the RISC-V target.

### 5. Verify the RISC-V runtime

Run on the RISC-V target:

```bash
python - <<'PY'
import cv2
import onnxruntime
import torch

assert cv2.__version__.startswith('5.')
assert hasattr(cv2, 'xfeatures2d')
print('OpenCV:', cv2.__version__)
print('ONNX Runtime:', onnxruntime.__version__)
print('PyTorch:', torch.__version__)
PY

# If ExecuTorch is used:
python -c "from executorch.runtime import Runtime; print('ExecuTorch:', Runtime.get())"

python -m pytest tests/test_algorithms.py tests/test_panorama_stitching.py -q
```

### 6. Generate accuracy, performance, and panorama results on the RISC-V target

Performance benchmark for SIFT, DISK, ALIKED, SuperPoint, and DoGHardNet with LightGlue:

```bash
python samples/performance_benchmark_table.py \
  -i1 <IMAGE_1> \
  -i2 <IMAGE_2> \
  -o <OUTPUT_FILE> \
  -d <DEVICE> \
  -n <ITERATIONS> \
  --methods sift_lightglue disk_lightglue aliked_lightglue doghardnet_lightglue superpoint_lightglue \
  --backends onnx opencv executorch \
  --model-dir <MODEL_DIR> \
  --num-keypoints 512
```

For a configuration without ExecuTorch, remove `executorch` from `--backends`.

Accuracy evaluation on HPatches, excluding the PyTorch combinations that are problematic on the tested RISC-V platform:

```bash
bash samples/run_hpatches_table.sh \
  -p <HPATCHES_DIR> \
  -m <MODELS_DIR> \
  -o <OUTPUT_DIR> \
  -n <ITERATIONS> \
  -et <THRESHOLD_1> <THRESHOLD_2> ... \
  --exclude-riscv-broken
```

The resulting metrics are saved to `results/riscv/accuracy/hpatches_results.csv`.

Panorama stitching:

```bash
cp samples/configs/detailed_stitching_src_config.yaml results/riscv_panorama.yaml
# Set images_dir, out_file_name, report_file_name, methods, and model paths in the copied file.
python samples/panorama_stitching_sample.py --config results/riscv_panorama.yaml
```

Set `detector` and `descriptor` to one of `sift_lightglue`, `disk_lightglue`, `aliked_lightglue`, `superpoint_lightglue`, or `doghardnet_lightglue`. Set `matcher` to `lightglue` and configure the corresponding converted model paths in `src_config`. The panorama and its staged timing report are written to `out_file_name` and `report_file_name`.

### 7. RISC-V runtime considerations

On the tested RISC-V platform, SuperPoint with PyTorch could return zero keypoints, and DISK with PyTorch could terminate with the process being killed. For performance benchmarking and stitching, select verified ONNX Runtime, OpenCV DNN, and ExecuTorch combinations. The full `pytest tests/` command runs all registered methods and may fail on platform-specific PyTorch models on RISC-V.

## Tests

After preparing the required runtimes and any model files used by integration tests:

```bash
python -m pytest tests/ -q
```

Some backend-specific tests are skipped when optional runtimes are unavailable. Integration tests with real models require the corresponding model files. Platform-specific failures should be checked separately from functional regressions in the common pipeline.
