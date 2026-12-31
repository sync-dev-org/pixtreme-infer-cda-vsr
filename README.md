# pixtreme.infer.cda_vsr

The distribution `pixtreme-infer-cda-vsr` provides the import package
`pixtreme.infer.cda_vsr`: the CDA-VSR architecture module (causal recurrent
online video super-resolution) for the pixtreme inference companion. The module
reads the scale from a caller-supplied checkpoint's safetensors header, and the
caller selects the precision. The family contract does not fix a scale.

The wheel owns only the `pixtreme/infer/cda_vsr/` subtree. The namespace root
`pixtreme/__init__.py` is owned by [pixtreme](https://github.com/sync-dev-org/pixtreme)
and `pixtreme/infer/__init__.py` by
[pixtreme-infer](https://github.com/sync-dev-org/pixtreme-infer).

## Installation

Use Linux x86_64 with CPython 3.12 or later and an NVIDIA GPU and driver compatible
with CUDA 13. Register NVIDIA's CUDA apt repository for your Linux distribution,
then install the TensorRT 11 runtime on the host:

```console
sudo apt-get update
sudo apt-get install libnvinfer11
```

The module is built with TensorRT 11.2.1.2 headers. Supply a TensorRT runtime
at least that version and below 12 through the host's normal library search path.
Install the distribution from PyPI:

```console
pip install pixtreme-infer-cda-vsr
```

For a project managed with uv:

```console
uv add pixtreme-infer-cda-vsr
```

The Linux wheel includes the compiled module; installation and inference do not
require a compiler or a TensorRT SDK. Engine construction and execution use
tensoracle 3's separately installed TensorRT adapter. The first preparation
after upgrading builds engines in the v3 cache.

This module does not declare a pip TensorRT dependency or a TensorRT extra.
To use pip-provided TensorRT, install tensoracle's TensorRT extra following
[tensoracle's installation instructions](https://github.com/sync-dev-org/tensoracle).

The package includes the PEP 561 marker `py.typed`. Model creation and typing
are provided by pixtreme-infer's common Python API.

## Inference

Use `pixtreme.infer.create_model("cda_vsr", options)` with a checkpoint directory, the computation precision and
an exact input size. Construction inspects the checkpoint header without
initializing CUDA or allocating GPU memory. The immutable `model.contract`
describes the scale, precision, input size and state footprint;
`model.family_contract` declares the RGB Frame and auxiliary inputs.

```python
import pixtreme as px
import pixtreme.infer.cda_vsr
from pixtreme.infer import create_model, query_family, query_option_definitions

family = query_family("cda_vsr")
definitions = query_option_definitions("cda_vsr")
model = create_model(
    "cda_vsr",
    {
        "weights": "/path/to/checkpoints/best-inference",
        "precision": "fp16",
        "input_height": "270",
        "input_width": "480",
        "use_cuda_graph": "false",
    },
)
stream = px.cuda.stream_create(device="cuda:0", non_blocking=True)
model.prepare(device="cuda:0", stream=stream)
try:
    # Make the RGB Frame and mv/residual NDArrays ready on this stream:
    # output = model(frame, mv=mv, residual=residual, reset=False, stream=stream)
    pass
finally:
    stream.synchronize()
    model.close()
```

`prepare` rechecks the checkpoint contract and opens the I and P engines.
The first request and every explicit reset select I; subsequent requests select P.
Each model owns two persistent GPU state buffers. Reset clears those buffers;
it does not allocate new history. Multiple models keep independent histories.
Calls before preparation, after failed preparation and after `close()` are
rejected. Close is idempotent. Finish pending work before closing.

A context manager prepares a newly constructed model with the default device and
stream and closes it on exit. Prepare explicitly before entering the context
when using another stream. Omitting a request's `stream` selects the legacy
default stream; it does not select CuPy's current stream.

## CUDA Graph inference

Set `"use_cuda_graph": "true"` in the settings and prepare with an explicit
non-blocking stream. Core warms up and captures four routes: I and P for each
direction of the two state buffers. Each route has a dedicated TensorRT execution.
Preparation restores initial history and consumes no inference request.

Core validates each request before copying inputs, resetting state or replaying.
Inputs are copied into fixed GPU storage and each returned Frame owns independent
pixels. The normal path and graph path share the same state and route logic.
Later requests, resets and model cleanup do not modify returned Frames.

One model uses one shape, precision, device and stream. Create another model to
change those settings. A failed preparation releases partial resources and leaves
the model unavailable for inference. There is no automatic fallback or recapture.

## Prepare a checkpoint

The module accepts a checkpoint directory written by the training producer's export.
The directory must contain `weights.safetensors` and `manifest.json` with
`kind` equal to `inference_weights`. The safetensors header must contain
`cda_vsr.residual_unit=luma-range`. A single safetensors file is not accepted.

Converting a `.pth` file with `tensoracle.convert` only changes the file format;
the result lacks the required residual-unit metadata and is rejected by this
module. Adding that metadata by hand does not replace the producer's export.
The producer's export must also apply any training-specific adjustments to the
weights. Manually converting a checkpoint and adding metadata does not perform
those adjustments and can change inference output.

The checkpoint producer chooses the weights for inference. Supply exactly one
weight set, under any common prefix or with no prefix; a file containing both
`params` and `params_ema` is rejected. Preserve all producer-written metadata if
copying the exported checkpoint directory.

Inference and engine building do not import PyTorch.

## Checkpoint validation and engines

Pass the checkpoint directory path as the `weights` setting in `create_model("cda_vsr", options)`.
During preparation, tensoracle opens compatible I and P engines from its cache,
builds missing engines, and manages the files. If a saved engine is corrupt or its
recorded conditions differ from the request, preparation rebuilds the engine and
replaces the file. If a saved engine passes those checks but TensorRT cannot load it,
usually because memory is short, preparation fails and leaves the file unchanged.
The error gives the file path and TensorRT's diagnostic. Free memory and prepare
again, or delete that file to rebuild the engine. Engines whose inputs or outputs
differ from the module declarations are rejected. The cache follows `XDG_CACHE_HOME`
(otherwise `~/.cache`) under `tensoracle/v3`. The graph identity includes precision,
I/P route and residual gate. Each combination has a separate cache entry.
The revised graph identities exclude engines saved with tensoracle 3.1.0 or earlier;
preparing each configuration builds its engines once after upgrading.
I/P selection happens in the native model; neither engine has a conditional route
or an `is_first` input. Inputs, outputs and recurrent state remain float32 in both
fp32 and fp16 engines.

Setting values are strings; use `os.fspath(path)` for an `os.PathLike[str]` checkpoint path. The format is checked
from the contents of the two required files. PyTorch data
(`torch.save` ZIP and legacy pickle) and engine data in `weights.safetensors` are rejected with instructions
to use the checkpoint producer's export described above. The constructor checks
that the manifest and safetensors header are readable; it never imports PyTorch or TensorRT,
allocates device memory, builds an engine, or writes
to the cache. It identifies weight sets by the common prefix before the documented
tensor names; names without a prefix form an unnamed set. Even a partially present
set counts. If there are multiple sets or none, construction and preparation report the discovered
names and request a checkpoint containing exactly one inference set, before reading
tensor values or creating a cached engine.

The manifest's `scale` must match the scale determined by the tensor shapes.
When header metadata `cda_vsr.scale` is present, its integer value must also
match; its absence alone is accepted. Contradictions report the scale field
and the differing values. Manifest colors, normalization and clipping are
producer declarations; they have no matching CDA-VSR header fields.

The safetensors header metadata (`__metadata__`) must contain
`cda_vsr.residual_unit=luma-range`, recording the residual unit used during training.
Construction and preparation reject absent metadata, a missing key,
or any other value with the observed value (or its absence) and the accepted value
`luma-range`, before reading tensor values or creating an engine cache. Preserve
the producer's metadata when copying an exported weight set.
Checkpoints without this record are rejected regardless of scale.

The same metadata selects the residual gate. When `cda_vsr.gate` is `sigmoid`,
the network uses `aligned * sigmoid(w)`, where `w` is
the output of the three `conv_weight_l` convolutions and their intervening
LeakyReLU activations. When the gate key is absent, the network uses
`aligned * (1 + w)`. Any other value
is rejected by construction and preparation with the observed value
and instructions to use `sigmoid` or omit the key, before reading tensor values or
creating an engine cache. The checkpoint producer records the gate used during
training. Both gate forms are computed in float32, including in fp16 engines.

The constructor reads the shape of `upconv1.weight` within that sole set from the header and
derives scale from its output channel count, `3 * scale**2`. The tensor must have
four dimensions and scale must be a positive integer; a missing tensor or an
incompatible shape is rejected with the observed and expected values. The
persistent state footprint follows the architecture and requested dimensions.
Construction does not read tensor values.

Preparation validates all 179 tensor names, shapes and float32 dtypes in the sole
set before saving an engine in the cache. Extra tensor names under that prefix
are rejected; for an unnamed set, every tensor belongs to the set. Unrelated
tensors outside a named set are ignored. The reconstruction head and base image resize use
the checkpoint's scale; the remaining network structure uses 64 features, 3 feature
extraction blocks, 24 I reconstruction blocks, 12 P reconstruction blocks and 4 DCN
groups. An incompatible checkpoint may therefore be constructed successfully and fail
when prepared. Each engine accepts the exact requested `(H, W)`
and precision (`"fp32"` or `"fp16"`). Unsupported precision and dimensions are
rejected before the checkpoint is read.

## Prepare the engine cache

Installing this module installs tensoracle; the host supplies the TensorRT runtime
as described in Installation. Building an engine on a cache miss and opening a cached engine both need a compatible NVIDIA
GPU; neither imports PyTorch. A checkpoint that fails validation does not leave an
engine in the cache.

To complete the initial build before processing frames, prepare a model and close it:

```python
import pixtreme.infer.cda_vsr
from pixtreme.infer import create_model

model = create_model(
    "cda_vsr",
    {
        "weights": "/path/to/checkpoints/best-inference",
        "precision": "fp16",
        "input_height": "270",
        "input_width": "480",
    },
)
model.prepare(device="cuda:0")
model.close()
```

Preparation writes no caller-managed engine file; tensoracle owns the two cached
engine files. Later preparations with the same weights, dimensions and precision
reuse both engines. Keep checkpoints outside the repository; weights and engines
are not included in the distribution.

## Frame, state and stream requirements

Call models with an RGB float32 Frame and C-contiguous CUDA float32 `pixtreme.NDArray` inputs
`mv=(2,H,W)` and `residual=(1,H,W)` on the instance's device. Motion vectors use
channel 0=x, 1=y and `reference = current + mv` in LR luma pixels. Residual values are
signed luma residuals divided by the stream's luma black-to-white range, following
`profile=hevc-mv-residual/4`: `219 * 2^(bit depth - 8)` for limited range and
`255 * 2^(bit depth - 8)` for full range. Streams without a range indication use
limited range. Values, units, matching picture identity,
model reference structure, and absence of concurrent calls to
one instance are caller preconditions. The caller decides when to reset.

Make inputs ready on the stream passed to `prepare` and pass the same stream
as `stream` on every request. `stream` accepts a `px.core.Stream` or an object with
the `__cuda_stream__` protocol, such as a CuPy or PyTorch stream. `device` accepts a
`px.core.Device` or text such as `"cuda:0"`. Neither accepts an integer: wrap a numeric
CUDA stream handle with `px.cuda.stream_borrow(handle, owner=owner)`. Wrap DLPack
producers, such as CuPy arrays, with `pixtreme.NDArray.from_dlpack` before passing
auxiliary inputs:

```python
import cupy as cp
import pixtreme as px

# frame, model and stream use the same CUDA device; model is already prepared.
with cp.cuda.Stream.from_external(stream):
    h, w = model.contract.input_hw
    mv_owner = cp.zeros((2, h, w), dtype=cp.float32)
    residual_owner = cp.zeros((1, h, w), dtype=cp.float32)
    mv = px.NDArray.from_dlpack(mv_owner, stream=stream)
    residual = px.NDArray.from_dlpack(residual_owner, stream=stream)
    output = model(frame, mv=mv, residual=residual, reset=False, stream=stream)
    stream.synchronize()
```

The example uses zero motion and residual values; supply the decoded picture's
values for inference. Core waits for each NDArray's recorded writer on the
inference stream and records its read. For an NDArray borrowing external memory,
keep the owner's memory alive until reads on the inference stream have completed.
The example keeps both CuPy owners until synchronization completes.
Core records reads of pixtreme-owned Frame pixels; borrowed Frame pixels retain
the caller's storage-lifetime requirements. On another stream, wait for output
writes using Frame `wait`, and record the last use with `record_stream`, or acquire
pixels through DLPack for its stream handoff. Use `cupy.from_dlpack(output)` to
access output pixels; there is no `Frame.data` property.

Graph outputs are allocated on the inference stream. Pixtreme keeps a Python stream
object passed as `stream` alive for those allocations. A CUDA stream that C or C++ code
borrows without an owner must stay alive until the model is closed, its queued work
completes, and all returned Frames, shallow clones and DLPack views are released.
Synchronize pending work before releasing backend resources.

Every accepted request returns one output, including first and reset requests.
The model owns its persistent history and exchanges the input/output roles of its
two state buffers after each request. It does not retain caller buffers across
calls or synchronize the host between requests.

## Use from C and C++

The wheel also contains a native SDK under `pixtreme/infer/cda_vsr/`: the shared
library `lib/libpixtreme_infer_cda_vsr.so.3`, the entry declaration
`include/pixtreme/infer/cda_vsr.h` and the CMake package `pixtreme_infer_cda_vsr`
in `lib/cmake/pixtreme_infer_cda_vsr/`. The package finds pixtreme-infer and the
tensoracle 3 CMake SDK. Set `tensoracle_DIR` to the directory containing the
Conan SDK's `tensoracleConfig.cmake` when using that SDK directly. Tensoracle's
headers are only needed when building the module. At runtime, the shared
library locates the pixtreme, pixtreme-infer and both tensoracle libraries from
the installed wheels. Python uses the core's common adapter to the same named entry.

```cmake
find_package(pixtreme_infer_cda_vsr CONFIG REQUIRED)
add_executable(app main.c)
target_link_libraries(app PRIVATE pixtreme_infer_cda_vsr::pixtreme_infer_cda_vsr)
```

```console
SITE=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
cmake -S . -B build \
  -Dtensoracle_DIR=/path/to/tensoracle/cpp/lib/cmake/tensoracle \
  -Dpixtreme_infer_cda_vsr_DIR="$SITE/pixtreme/infer/cda_vsr/lib/cmake/pixtreme_infer_cda_vsr"
```

The package loads tensoracle's CMake package, which needs the TensorRT runtime
location at configure time. CMake finds apt's system runtime through its normal
library search. For a runtime installed elsewhere, set `TENSORRT_ROOT` to that
installation directory.
For an individual library file, set `TENSORACLE_TENSORRT_LIBRARY` to its full path
instead. An existing `TensorRT::nvinfer` target also supplies that location.
The module SDK does not include TensorRT.

### Create by module name

With pixtreme-infer 0.39.2 or newer, C and C++ programs can create CDA-VSR by
the module name `cda_vsr`, using only the core header and linking
`pixtreme_infer::pixtreme_infer`. Install this module's wheel alongside core.
The core finds `cda_vsr/lib/libpixtreme_infer_cda_vsr_entry.so` relative to its
own library and keeps it loaded for the process lifetime. The entry library
loads `libpixtreme_infer_cda_vsr.so.3`, which is also used by Python through core.

```c
#include <pixtreme/infer/core.h>

pixtreme_infer_option_t weights = PIXTREME_INFER_OPTION_INIT;
pixtreme_infer_option_t precision = PIXTREME_INFER_OPTION_INIT;
pixtreme_infer_option_t height = PIXTREME_INFER_OPTION_INIT;
pixtreme_infer_option_t width = PIXTREME_INFER_OPTION_INIT;
weights.name = "weights"; weights.value = "/path/to/checkpoints/best-inference";
precision.name = "precision"; precision.value = "fp16";
height.name = "input_height"; height.value = "270";
width.name = "input_width"; width.value = "480";
const pixtreme_infer_option_t *options[] = {&weights, &precision, &height, &width};
pixtreme_infer_model_t *model = NULL;
pixtreme_infer_error_t *error = NULL;
pixtreme_infer_status_t status = pixtreme_infer_model_create_by_name(
    "cda_vsr", options, sizeof options / sizeof options[0], &model, &error);
/* Check status, then prepare, run, close and destroy through core as above.
 * On failure model is NULL; inspect and destroy error when it is non-NULL. */
```

```cpp
#include <pixtreme/infer/core.hpp>

const pixtreme::device device("cuda", 0);
const pixtreme::stream stream(device);
auto model = pixtreme::infer::Model::create_by_name("cda_vsr", {
    {"weights", "/path/to/checkpoints/best-inference"},
    {"precision", "fp16"}, {"input_height", "270"}, {"input_width", "480"},
    {"use_cuda_graph", "true"}});
pixtreme_infer_prepare_options_t prepare = PIXTREME_INFER_PREPARE_OPTIONS_INIT;
prepare.device = device.c_value();
prepare.stream = stream.get();
model.prepare(&prepare);
auto output = model.run(frame, {{"mv", mv}, {"residual", residual}}, stream.get());
stream.synchronize();
model.close();
```

Core takes the device as a `pixtreme_device_t` value and streams as `pixtreme_stream_t *`
handles. To use an existing `cudaStream_t`, wrap it with `pixtreme_cuda_stream_borrow`
from `pixtreme/cuda.h`, or `pixtreme::cuda::stream_borrow` in C++. The caller can release
its handle after preparation and pass another handle of the same CUDA stream to each
request. For a non-default CUDA stream, pass a `pixtreme_cuda_owner_t`
(`pixtreme::cuda::owner` in C++) whose `retain` and `release` callbacks keep the CUDA stream
alive: pixtreme rejects image creation, image processing and graph recording on a non-default
stream borrowed without an owner. Destroy the CUDA stream only after the model is closed, its
queued work completes, and pixtreme has released every reference to the owner; returned
Frames, shallow clones and DLPack views can hold one.
Omitting the stream selects the device's legacy default stream. CUDA
Graph requires an explicit non-blocking stream. Query pixel addresses with
`pixtreme_cuda_frame_get_native` and `pixtreme_cuda_ndarray_get_native`.

All option values are strings. This module accepts these keys:

| Key | Accepted value | Required/default |
| --- | --- | --- |
| `weights` | Nonempty path to a CDA-VSR checkpoint directory containing `weights.safetensors` and `manifest.json`; relative paths use the process working directory | Required |
| `precision` | `fp32` or `fp16` | Required |
| `input_height` | Positive decimal integer representable by `int64_t` | Required |
| `input_width` | Positive decimal integer representable by `int64_t` | Required |
| `use_cuda_graph` | `true` or `false` | Defaults to `false` |

CDA-VSR rejects `int8` and `fp8`. Unknown, duplicate, missing and invalid options
return `PIXTREME_INFER_INVALID_ARGUMENT`; diagnostics identify the key and do not
include option values. Checkpoint failures report their cause: missing or unreadable
files include the path once; incompatible metadata includes the observed and
accepted values. Options are borrowed only for the creation call. Each successful
call owns an independent model.

Preparation, inference and release can run on a thread whose current device
differs from the model's device. Core selects the model's device during the
operation and restores the caller's device and context before returning.
Input frames, arrays and the non-blocking stream still belong to the model's
device, and callers finish pending stream work before releasing resources.

### Query the family and register an embedded module

Core also exposes the settings definitions without creating a model,
reading a checkpoint or initializing CUDA. Before using these Python APIs,
import `pixtreme.infer.cda_vsr` to initialize its dependencies and, on Windows,
register the DLL directories:

```python
import pixtreme.infer.cda_vsr
from pixtreme.infer import query_option_definitions

for option in query_option_definitions("cda_vsr"):
    print(option.name, option.type, option.required, option.default_value)
```

The table describes the five settings above, including units, bounds, accepted
precision values and the fixed `false` default for `use_cuda_graph`. Creation
and family-query validation use this same definition. Checkpoint compatibility
and tensor capacity remain separate checks, so valid settings do not guarantee
that model creation succeeds. C callers use
`pixtreme_infer_option_definitions_query_by_name` and destroy the returned handle
with `pixtreme_infer_option_definitions_destroy`; C++ callers use
`pixtreme::infer::OptionDefinitions::query_by_name("cda_vsr")`. Both entry routes
return the same table.

Core can query the family without creating a model, reading a checkpoint,
initializing CUDA, creating a context or allocating GPU memory. CDA-VSR's family
is independent of its settings, so no keys are required for this query. Supplied
keys still undergo the same name, duplicate, type and range checks as creation;
a supplied `weights` path is checked for nonempty text without opening the file.
The returned family retains symbolic `H` and `W` dimensions and equals the family
of a model created with the same settings. Query success does not guarantee that
creation or preparation will succeed.

```c
#include <pixtreme/infer/core.h>

pixtreme_infer_family_t *family = NULL;
pixtreme_infer_error_t *error = NULL;
pixtreme_infer_status_t status = pixtreme_infer_family_query_by_name(
    "cda_vsr", NULL, 0, &family, &error);
/* Check status; family_get_desc borrows the declaration until family_destroy. */
pixtreme_infer_family_destroy(family);
```

The C++ equivalent is `pixtreme::infer::Family::query_by_name("cda_vsr", {})`;
its `desc()` borrows the declaration and its destructor releases the family.

When embedding the static module, link the module's CMake target and register its
entry before any named creation or family query in the process:

```c
#include <pixtreme/infer/cda_vsr.h>

const pixtreme_infer_module_entry_t *entries[] = {
    pixtreme_infer_module_entry_cda_vsr()
};
pixtreme_infer_error_t *error = NULL;
pixtreme_infer_status_t status = pixtreme_infer_module_entries_set(entries, 1, &error);
/* Check status, then query or create by name "cda_vsr" as above. */
```

The module provides this C entry in both library forms. Core accepts the complete
entry list once per process and retains it until process exit. Include all embedded
modules in that list. Each queried family belongs to its caller and is independent of any
model and of other queried families.

### C ABI version

The module's shared ABI major is 3, independent of the distribution version and
pixtreme-infer's core ABI. The public header declares only the builtin descriptor
getter. The library filename carries the major (`libpixtreme_infer_cda_vsr.so.3`
on Linux and `pixtreme_infer_cda_vsr-3.dll` on Windows); the entry library keeps its
fixed filename. Core checks the module descriptor's core ABI compatibility.
This major uses core ABI major 4 (`libpixtreme_infer.so.4` or `pixtreme_infer-4.dll`)
and pixtreme ABI major 3 (`libpixtreme.so.3` or `pixtreme-3.dll`). Build C and C++
consumers with the headers and libraries of these same majors.

## Dependencies

- Runtime dependencies are `pixtreme>=3.15.2`, `pixtreme-infer>=0.39.2` and
  `tensoracle>=3.10.0`. The host supplies the TensorRT runtime through apt.
  The module does not rely on core extras.
- Development and tests use the published `pixtreme-infer` distribution from PyPI.
  The `dev` dependency group installs `tensoracle[convert]`, PyTorch, and
  `tensorrt-cu13>=11.2,<12` for the test helpers' TensorRT Python bindings and runtime. It also
  declares the NumPy, packaging and safetensors packages that the tests import. The tests use
  PyTorch to test synthetic checkpoint conversion, to compute reference values, and to run
  TensorRT engines on the GPU. The development environment takes PyTorch from the
  PyTorch `cu132` index (CUDA 13.2); the distributed wheel does not depend on PyTorch.

## Development

The development checkout contains an independent CMake project in `cpp/` and the
Python project in `python/`. Run Python development commands from `python/`:

```console
cd python
uv sync --group dev --no-install-project
ASHIBA_REMOTE_BINARIES=1 uv pip install --no-deps --reinstall-package pixtreme-infer-cda-vsr .
uv lock --check
uv run --no-sync python -m pytest
uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
uv run --no-sync mypy
ASHIBA_REMOTE_BINARIES=1 uv build --wheel
```

[ashiba](https://github.com/sync-dev-org/ashiba) prepares the native dependencies
before CMake configures the compiler. `[tool.ashiba]` in `python/pyproject.toml`
declares the Conan consumer, lock, platform profiles, recipe archive and release
binaries. ashiba's build hooks (`build-backend = "ashiba.build"`) and the
`ashiba prepare` command read the same settings. The isolated wheel build installs
ashiba and the Conan CLI from their exact versions in the build requirements.

The locked `cuda-toolkit`, `tensorrt`, `tensoracle`, `pixtreme` and `pixtreme-infer`
recipes come from the `v1.263.0` archive in the organization's private Conan recipe
repository. When a locked recipe is absent from the Conan cache, a checkout build
requires the organization's GitHub authentication: ashiba uses the host's `gh` login
in a temporary directory and removes the credential after the download. It checks
the archive against the declared SHA-256 and every exported recipe revision against
`cpp/conan.lock` before installing dependencies. A mismatch stops the build before
CMake runs. Queries for build requirements and package metadata prepare nothing, so
`uv lock` and `uv sync --no-install-project` need neither Conan nor GitHub authentication.

CMake and Ninja are also Conan dependencies: `cpp/conan/profiles/tools` declares their
versions once for the consumer and dependencies. Each compiler profile includes it
and serves both the host and build contexts.
The profile excludes CMake and Ninja themselves to avoid circular tool requirements.
The lock records CMake 3.31.12 and Ninja 1.13.2 and their recipe revisions.
Set `ASHIBA_REMOTE_BINARIES=1` for development builds that use ConanCenter binaries.
In this mode, ashiba builds CMake or Ninja from source if its binary is absent
from both the cache and the remote. With remote binaries disabled, development
preparation stops before installation if the cache lacks either tool binary.
`CMakeDeps`, `CMakeToolchain` and `VirtualBuildEnv` generate dependency files,
presets and `conanbuild.sh` (`conanbuild.bat` on Windows). Neither CMake project installs dependencies.
The SDK recipes unpack prebuilt shared libraries from public GitHub Releases;
they do not compile upstream sources. A wheel build from the sdist uses bundled
recipe copies and needs no GitHub login.

CUDA runtime/CRT comes from `cuda-toolkit/13.2.2` with `compiler=False`;
TensorRT comes from `tensorrt/11.2.1.2`, with `headers_only=True` on Linux and
`headers_only=False` on Windows, where MSVC also links its import library;
tensoracle's SDK comes from `tensoracle/[>=3.10.0]` with `shared=True`, locked to
3.10.0. It supplies `tensoracle::tensoracle` and `tensoracle::tensorrt`. Pixtreme
is locked to 3.15.2 and pixtreme-infer to 0.39.2, both with
`shared=True`.

No OS-installed CUDA toolkit or TensorRT SDK is needed. CUDA headers are supplied
separately from `TensorRT::headers`. The consumer keeps TensorRT out of Conan's run
environment on both platforms. Tensoracle's SDK recipe does not require
TensorRT; the host supplies its runtime. The test-only helper uses nanobind
from its Python environment. TensorRT's
headers use the OSS Apache-2.0 license, whose bytes match the notice in
`python/licenses/tensorrt-headers.txt`; the wheel does not include TensorRT's
proprietary runtime.

The isolated wheel build installs `tensorrt-cu13>=11.2,<12` from its build
requirements. On Linux, configuration uses `TENSORRT_ROOT` to find the isolated
environment's TensorRT runtime and resolve the adapter's indirect dependency
with `-rpath-link`. A wheel build needs no preinstalled TensorRT runtime on its
host or container. The module's RUNPATH does not include TensorRT, and its wheel
and SDK do not bundle the TensorRT runtime.

The development environment uses an installed wheel so that the parent package
initializers remain owned by pixtreme and pixtreme-infer. After changing source
or running `uv sync`, repeat the `uv pip install` command above and use
`uv run --no-sync` for subsequent commands.

GPU tests declare `cupy-cuda13x[ctk]>=14.1` directly in the development dependency
group. CuPy and its CUDA components are test inputs and are not runtime
dependencies of this module's wheel.

Conan supplies the pixtreme, pixtreme-infer and tensoracle SDKs for standalone
C++ tests. The host must expose a compatible `libnvinfer.so.11` through its system
loader or `LD_LIBRARY_PATH` for linking and running those tests and the Python
native helpers. The following development commands use the TensorRT runtime
installed by `uv sync --group dev`. Set `TENSORRT_ROOT` to that runtime directory at
configure time so tensoracle's CMake package can resolve its link dependency; the
relocated SDK consumer tests read the same variable. With apt's system runtime,
CMake uses its normal library search instead. The `cpp/` configuration and tests do not invoke
Python or require nanobind:

```console
uv tool install "$(.venv/bin/python -c 'import tomllib; print(next(r for r in tomllib.load(open("pyproject.toml", "rb"))["build-system"]["requires"] if r.startswith("conan==")))')"
CDA_TENSORRT_RUNTIME=$(.venv/bin/python -c 'from importlib.metadata import distribution; print(distribution("tensorrt-cu13-libs").locate_file("tensorrt_libs").resolve())')
export TENSORRT_ROOT="$CDA_TENSORRT_RUNTIME"
cd ..
python/.venv/bin/ashiba prepare python/pyproject.toml --purpose cpp --remote-binaries
. ./build/cpp/conanbuild.sh
cd cpp
cmake --preset conan-release -DTENSORRT_ROOT="$TENSORRT_ROOT"
LD_LIBRARY_PATH="$CDA_TENSORRT_RUNTIME${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" cmake --build --preset conan-release -j8
LD_LIBRARY_PATH="$TENSORRT_ROOT" ctest --test-dir ../build/cpp --output-on-failure -LE gpu
cd ../python
```

The preparation command installs all three locked SDKs, CUDA, TensorRT headers,
Catch2 and the build tools, and writes the presets in `cpp/CMakeUserPresets.json`.
The `wheel`, `cpp` and `test` purposes share the Conan home `build/conan/home` and the
package storage `build/conan/packages`, with separate output directories. Run the `cpp`
or `test` preparation once before tests. For a separate native test build directory,
`ashiba prepare python/pyproject.toml --purpose test --offline --output <absolute directory>`
uses only prepared packages (`--no-remote --build=never`) and never exports recipes.
Python tests prepare their native builds the same way. Missing packages fail the test
with the preparation command and cache locations. Configure with the resulting
toolchain after activating that directory's `conanbuild.sh`. GPU CTest cases
have the `gpu` label. The lifecycle, prepare and C entry GPU cases and the Python
tests use the same prepared ×2 checkpoint directory. It contains one
`params_ema` weight set and the producer metadata `cda_vsr.scale=2` and
`cda_vsr.residual_unit=luma-range`. Tests read the producer files directly without
converting its weights or adding metadata. The C entry GPU cases keep their
engines under the build directory.

Before testing, authenticate `gh` for the test asset and run the preparation
command from `python/`. The command downloads both pinned assets from `test-checkpoint-r2`, checks their
SHA256 values (including existing files), and prints the absolute directory path. A missing or
changed file fails preparation. Store the checkpoint outside distribution
contents and pass the printed path through `PIXTREME_CDA_VSR_CHECKPOINT`:

```sh
checkpoint=$(uv run --no-sync python tests/reference_checkpoint.py --directory ../build/test-checkpoint) || exit 1
export PIXTREME_CDA_VSR_CHECKPOINT="$checkpoint"
```

In PowerShell, from `python/`:

```powershell
$checkpoint = uv run --no-sync python tests/reference_checkpoint.py --directory ../build/test-checkpoint
if ($LASTEXITCODE -ne 0) { throw "Test checkpoint preparation failed" }
$env:PIXTREME_CDA_VSR_CHECKPOINT = $checkpoint
```

Test collection and execution do not download the checkpoint. Tests requiring
the external input skip with preparation instructions when the variable is unset.

After setting that checkpoint input and selecting the allocated GPU through
`CUDA_VISIBLE_DEVICES`, run GPU CTest cases serially from `cpp/`:

```console
LD_LIBRARY_PATH="$TENSORRT_ROOT" ctest --test-dir ../build/cpp --output-on-failure -L gpu -j1
```

Python GPU tests use the same `PIXTREME_CDA_VSR_CHECKPOINT` path prepared above.
Python tests use native helpers for import compatibility, the C++ checkpoint
inspection, direct access to the module's TensorRT engines, and small GPU test
networks. Build the helpers before running pytest. Test execution does not
download code. Pytest builds small C and C++ consumers of the installed CMake
package, which require CMake and C and C++ compilers. It also builds and installs
the module's standalone native SDK in `tests/test_native_install.py`; these tests
require CMake, Ninja, Conan, a C++ compiler and `readelf` from binutils. Tests skip
with instructions when their required tools are unavailable. Before running the
native SDK tests, prepare the Conan packages with the `cpp` or `test` purpose
as shown above. These tests use only prepared packages; missing packages fail
them with the preparation command.

Build the native helpers as follows:

```console
uv venv ../build/native-tools
uv pip install --python ../build/native-tools/bin/python 'nanobind>=2.4'
CDA_NANOBIND=$(../build/native-tools/bin/python -m nanobind --cmake_dir)
.venv/bin/ashiba prepare pyproject.toml --purpose test --offline --output "$PWD/../build/python-tests/conan"
. ../build/python-tests/conan/conanbuild.sh
cmake -S tests/native -B ../build/python-tests -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/../build/python-tests/conan/conan_toolchain.cmake" \
  -DPython_EXECUTABLE="$PWD/../build/native-tools/bin/python" -DCMAKE_PREFIX_PATH="$CDA_NANOBIND" \
  -DTENSORRT_ROOT="$TENSORRT_ROOT"
LD_LIBRARY_PATH="$CDA_TENSORRT_RUNTIME${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" cmake --build ../build/python-tests -j2
LD_LIBRARY_PATH="$CDA_TENSORRT_RUNTIME${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" uv run --no-sync pytest tests/test_import.py
LD_LIBRARY_PATH="$CDA_TENSORRT_RUNTIME${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" uv run --no-sync pytest -m "gpu and not performance"
```

The import tests use a separate extension that registers overlapping C++ types
and check both import orders without a GPU. The import tests and the checkpoint
inspection tests skip with a build instruction when the helpers are absent. The
helpers are excluded from the wheel.

The default Conan profile is `cpp/conan/profiles/linux-gcc-toolset-14` on Linux and
`cpp/conan/profiles/windows-msvc194` on native Windows x86_64 (Visual Studio 2022,
MSVC 19.44, dynamic release CRT). ashiba selects the profile for the running platform.
Environment variables, or the matching `ashiba prepare` arguments, override the settings:

| Variable | Value |
| --- | --- |
| `ASHIBA_HOST_PROFILE`, `ASHIBA_BUILD_PROFILE` | Compiler profile for each Conan context; pass the same file to both |
| `ASHIBA_CONAN_HOME` | Conan home; `CONAN_HOME` does not change the configured home |
| `ASHIBA_PACKAGE_STORAGE` | Conan package storage |
| `ASHIBA_OUTPUT` | Generated toolchain, activation scripts and `install-graph.json` |
| `ASHIBA_REMOTE_BINARIES` | `1` to use ConanCenter binaries in development, `0` otherwise |
| `ASHIBA_MODE`, `ASHIBA_STAGE`, `ASHIBA_BASELINE` | Release inputs, described below |

Use absolute paths; ashiba resolves relative paths from `python/`. These are
preparation inputs, not CMake cache variables. Use the same profiles, home and package
storage for preparation and tests. The Conan CLI on `PATH` must have the version
declared in `[build-system].requires`.
For Python builds, pass settings through [scikit-build-core's environment
variables](https://scikit-build-core.readthedocs.io/en/stable/configuration/index.html)
on the build command. `SKBUILD_CMAKE_DEFINE` takes semicolon-separated
`KEY=VALUE` pairs; `SKBUILD_BUILD_TOOL_ARGS` takes semicolon-separated arguments.
For example, from `python/`:

```console
SKBUILD_BUILD_DIR="$PWD/../build/wheel" \
SKBUILD_BUILD_TOOL_ARGS=-j8 \
ASHIBA_HOST_PROFILE="$PWD/../cpp/conan/profiles/linux-gcc-toolset-14" \
ASHIBA_BUILD_PROFILE="$PWD/../cpp/conan/profiles/linux-gcc-toolset-14" \
ASHIBA_PACKAGE_STORAGE="$PWD/../build/conan/packages" \
uv build --wheel

SKBUILD_BUILD_TOOL_ARGS=-j8 uv pip install --no-deps --reinstall-package pixtreme-infer-cda-vsr .
```

Global uv `-C` settings also reach dependency sdist builds, where changing a
build path creates separate uv cache entries. Use the environment variables
above to avoid passing these settings through uv's dependency build cache keys.

On native Windows, use **cmd** and install the Conan CLI version declared in
`python/pyproject.toml` with `uv tool install`. Prepare `python/.venv` with
`uv sync --no-install-project --python 3.12` from `python/`, then run the following
from the repository root. In a batch file, stop after each failed command as shown:

```bat
set CUDA_VISIBLE_DEVICES=-1
set TENSORRT_ROOT=%CD%\python\.venv\Lib\site-packages\tensorrt_libs
set PATH=%TENSORRT_ROOT%;%PATH%
python\.venv\Scripts\ashiba.exe prepare python\pyproject.toml --purpose cpp --remote-binaries
if %errorlevel% neq 0 exit /b 1
call build\cpp\conanbuild.bat
if %errorlevel% neq 0 exit /b 1
cd cpp
cmake --preset conan-release
if %errorlevel% neq 0 exit /b 1
cmake --build --preset conan-release --parallel 8
if %errorlevel% neq 0 exit /b 1
ctest --test-dir ..\build\cpp --output-on-failure -LE gpu
if %errorlevel% neq 0 exit /b 1
cd ..\python
set SKBUILD_BUILD_TOOL_ARGS=-j8
uv build --wheel --python .venv\Scripts\python.exe
if %errorlevel% neq 0 exit /b 1
```

On Windows the consumer's TensorRT package also provides `nvinfer_11.lib`, and its
`TensorRT::headers` target is an alias of `TensorRT::nvinfer`. The tests do not copy or
register the DLLs of that package. The runtime above is a test-host input: `PATH` lets TensorRT locate
its builder resource DLLs, and the test runner registers its DLL directory for
Python extension loading. Neither the runtime nor its import library enters this
module's wheel. The wheel build installs the libraries without loading a Python extension.

Windows wheels install `pixtreme_infer_cda_vsr-3.dll` and the fixed-name
`pixtreme_infer_cda_vsr_entry.dll` in `pixtreme/infer/cda_vsr/bin/`; the import
library `pixtreme_infer_cda_vsr.lib` and CMake package remain under `lib/`.
The package initializes pixtreme-infer and `tensoracle.tensorrt` before registering its own
`bin/`. The caller supplies TensorRT's runtime directory.

For Windows Python tests, build `tests/native` with the prepared toolchain,
the Windows Python interpreter and nanobind's CMake directory. The helper derives
GNU linker-observation support from CMake; only tests that require `--wrap` skip
when that support is absent. PE exports and shared/static C consumers are checked
by `tests/test_windows_native.py`. After selecting the allocated GPU, run
`pytest -m "gpu and not performance"` and run CTest with `-L gpu -j1`.
The public model lifecycle, named entry, fp32 training parity and reduced-precision
quality tests run on Windows. ELF, SONAME and GNU linker probes retain their Linux
checks and carry explicit Windows skip reasons.

For the entry library's dependency regression check on Linux, build with
`SKBUILD_CMAKE_DEFINE='CMAKE_SHARED_LINKER_FLAGS=-Wl,--no-as-needed'` on the
`uv pip install --no-deps --reinstall-package pixtreme-infer-cda-vsr .` command,
then run `uv run --no-sync pytest tests/test_c_entry.py tests/test_named_entry.py`.
This retains unused link dependencies as the release linker does, so the ELF
check detects an entry that directly requires tensoracle despite its `$ORIGIN`
RUNPATH. The installed CMake target still supplies tensoracle to SDK consumers.

The sdist includes native sources, profiles, lock and license notices.
`uv build --sdist` uses the same acquisition and export checks to add the locked
`cuda-toolkit`, `tensorrt`, `tensoracle`, `pixtreme` and `pixtreme-infer` recipes
under `ashiba-recipes/<recipe>/recipe.tgz`. Each saved recipe archive includes its
own MIT notice as `CONAN-RECIPES-LICENSE`. Creating an sdist needs no CMake. Each wheel or
editable build prepares its dependencies once and passes Conan's CMake, Ninja and
toolchain to scikit-build-core. Wheel builds do not modify `cpp/CMakeUserPresets.json`.
A wheel build from the extracted archive verifies and restores the bundled recipes,
checks every revision against the lock, and does not download any recipes or need a Git
checkout. Restoring the bundled recipes needs no GitHub authentication; release
binary restoration uses the host's authenticated `gh`. The archive includes the
pinned binary tag, catalog SHA-256, importer commit and accepted baseline files. Public SDK and NVIDIA component downloads,
ConanCenter dependencies and Python build dependencies still require network
access. Build release wheels in a manylinux
environment, inspect them with `auditwheel show` and `readelf -d`, and retain
pixtreme, pixtreme-infer and tensoracle as external wheel dependencies when applying the platform tag:

```console
auditwheel repair --plat manylinux_2_28_x86_64 --only-plat --exclude libtensoracle.so.3 --exclude libtensoracle_tensorrt.so.3 --exclude libpixtreme_infer.so.4 --exclude libpixtreme.so.3 --wheel-dir checked dist/*.whl
```

Use that tag only after the ELF dependencies satisfy its ABI requirements.
The module library in
`lib/` uses `$ORIGIN/../../lib`, `$ORIGIN/../../../core/lib` and
`$ORIGIN/../../../../tensoracle/cpp/lib` for the same libraries. Libraries supplied by those
wheels, TensorRT and the NVIDIA driver are not copied into this wheel. Its module
library uses the versioned file `libpixtreme_infer_cda_vsr.so.3`; the adjacent
`libpixtreme_infer_cda_vsr_entry.so` exports only `pixtreme_infer_module_entry`,
has RUNPATH `$ORIGIN`, and lists the module library in `NEEDED`. Inspect that entry
with `readelf -d` and `readelf --dyn-syms`, including in a wheel built from the sdist.

Build the Linux release image from `tools/release-linux/Dockerfile`. Its base is
`quay.io/pypa/manylinux_2_28_x86_64@sha256:4131ddd7acb9c6c966af02fe7e71edc51e078c2d41f475966697676430bfa2ae`,
matching the accepted binary baseline. The Dockerfile adds only environment variables.
The build runs in two stages, so the container needs neither `gh` nor a token: the host
acquires the recipes and release binaries, then the container installs the dependencies
and builds the wheel. The host needs authenticated `gh` and the ashiba and Conan versions
from `[build-system] requires`, for example through `uv tool install`. In the container,
the isolated Python build installs both tools; CMake and Ninja come from the restored
binaries. Set `job` to an unused absolute directory and run from the repository root:

```bash
(
    set -eu
    source=$PWD
    job=/absolute/path/to/new-job-directory
    mkdir "$job"
    docker build --tag cda-vsr-release-linux --file tools/release-linux/Dockerfile .
    CDA_VSR_BUILD_IMAGE=$(docker image inspect --format '{{.Id}}' cda-vsr-release-linux)
    export ASHIBA_MODE=release
    export ASHIBA_HOST_PROFILE="$source/cpp/conan/profiles/linux-gcc-toolset-14"
    export ASHIBA_BUILD_PROFILE="$ASHIBA_HOST_PROFILE"
    export ASHIBA_BASELINE="$source/cpp/conan/baselines/linux-manylinux_2_28-gcc14.json"
    export ASHIBA_CONAN_HOME="$job/home" ASHIBA_PACKAGE_STORAGE="$job/packages"
    ashiba prepare python/pyproject.toml --purpose wheel --stage fetch --output "$job/fetch"
    docker run --rm --memory=32g --user "$(id -u):$(id -g)" \
        --mount "type=bind,src=$source,dst=$source,readonly" \
        --mount "type=bind,src=$job,dst=$job" \
        --env ASHIBA_MODE --env ASHIBA_HOST_PROFILE --env ASHIBA_BUILD_PROFILE --env ASHIBA_BASELINE \
        --env ASHIBA_CONAN_HOME --env ASHIBA_PACKAGE_STORAGE \
        --env ASHIBA_STAGE=install --env ASHIBA_OUTPUT="$job/install" \
        --env HOME=/tmp --env UV_CACHE_DIR=/tmp/uv-cache \
        --env SKBUILD_BUILD_TOOL_ARGS=-j8 --env SKBUILD_BUILD_DIR="$job/wheel-build" \
        --env CUDA_VISIBLE_DEVICES= --workdir "$source/python" \
        "$CDA_VSR_BUILD_IMAGE" uv build --wheel --out-dir "$job/dist"
)
```

Both stages must use the same purpose, profiles, baseline, home and package storage,
and the container mounts the home and storage at the same absolute paths. A linked Git
worktree also needs its common Git directory mounted at the same path. The wheel is in
`$job/dist`.

For a Windows release wheel, use a clean checkout of the release tag on native
Windows x86_64 with MSVC 19.44, the Windows SDK, uv, CPython 3.12 and authenticated
`gh`. Run this batch file from the checkout root, replacing `X.Y.Z` with the tag's
version and choosing an unused job directory:

```bat
@echo off
setlocal
set "cda_root=%CD%"
set "cda_work=%cda_root%\build\release-X.Y.Z-windows"
mkdir "%cda_work%"
if %errorlevel% neq 0 exit /b 1
set "CUDA_VISIBLE_DEVICES=-1"
set "ASHIBA_MODE=release"
set "ASHIBA_STAGE=all"
set "ASHIBA_REMOTE_BINARIES=0"
set "ASHIBA_CONAN_HOME=%cda_work%\conan"
set "ASHIBA_PACKAGE_STORAGE=%cda_work%\packages"
set "ASHIBA_OUTPUT=%cda_work%\conan-output"
set "ASHIBA_HOST_PROFILE=%cda_root%\cpp\conan\profiles\windows-msvc194"
set "ASHIBA_BUILD_PROFILE=%cda_root%\cpp\conan\profiles\windows-msvc194"
set "ASHIBA_BASELINE=%cda_root%\cpp\conan\baselines\windows-msvc194.json"
set "SETUPTOOLS_SCM_PRETEND_VERSION="
set "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PIXTREME_INFER_CDA_VSR="
set "SKBUILD_BUILD_DIR=%cda_work%\wheel-build"
set "SKBUILD_BUILD_TOOL_ARGS=-j8"
set "CMAKE_BUILD_PARALLEL_LEVEL=8"
set "TENSORRT_ROOT="
cd /d "%cda_root%\python"
uv build --python 3.12 --wheel --out-dir "%cda_work%\wheel"
if %errorlevel% neq 0 exit /b 1
endlocal
```

`ASHIBA_MODE=release` selects release binary restoration and requires `ASHIBA_BASELINE`.
`[tool.ashiba.binaries]` pins the binary Release tag, its catalog's SHA-256 and the
importer commit, independently of the recipe Release. The
Linux baseline file declares the manylinux GCC 14 environment, and the Windows
file declares the MSVC environment, for both host and build contexts.
ashiba writes the absolute package storage path into the job home's `global.conf`, makes ConanCenter recipe-only,
verifies the catalog and restores the graph. Before running `conan install --build=missing`,
ashiba checks that the cache holds both CMake and Ninja binaries. A missing tool
binary stops release preparation. The preparation output records `restored` and
`misses` in `restore.json` and the installed graph in `install-graph.json`. Download,
integrity, restore or graph-verification failures stop the build before installation.

Use a dedicated Conan home and package storage directory for each job and build
environment, with no concurrent Conan operations in that home. The importer,
its `cache restore`, install and build backend use that same home and
`core.cache:storage_path`. For an
extracted sdist, select its baseline file and new home, storage, output and build
directories, and use the same restore process. Development builds and native test
preparation select no baseline and do not invoke the binary importer.

Missing SDK packages wrap the prebuilt SDKs without compiling their sources;
CUDA runtime/CRT comes from the verified NVIDIA redistributables. Missing
third-party libraries are built in the selected build environment.
Record the three SDK
versions from `install-graph.json`, together with the wheel's runtime
minimum versions. Each minimum must be at least the SDK version used to build.
Before release, install the final wheel with pixtreme 3.15.2, pixtreme-infer
0.39.2 and tensoracle 3.10.0 (the declared minima), and run the SDK, named-creation and ELF tests.
Also build from the sdist alone in a fresh build directory and Conan home, extracted
outside any Git checkout, and perform the same wheel checks. The wheel's version must
match the sdist.

## C and C++ SDK through Conan

### Build the native SDK from source

The CMake entry point is `cpp/`. A caller can supply a Conan-generated
`CMakeToolchain` and `CMakeDeps` configuration. CMake uses that toolchain as supplied
and never invokes Conan. For a development checkout, run `ashiba prepare` with the
`cpp` purpose and activate its `conanbuild.sh` before configuring, as described above.
A `conan create`, `FetchContent` or `add_subdirectory` caller owns dependency
installation and declares the required packages and tools in its own recipe and profiles.

The build inputs in `cpp/conanfile.py` are `pixtreme/[>=3.15.2]`,
`pixtreme-infer/[>=0.39.2]` and `tensoracle/[>=3.10.0]` with `shared=True`, plus
`tensorrt/11.2.1.2` with `headers_only=True` on Linux and `False` on Windows. The build tool requirement
is `cuda-toolkit/13.2.2` with `compiler=False`; enabling tests also requires
`catch2/3.16.1`. Builds use C++20 with GCC 14 on Linux and Visual Studio 2022
(MSVC 19.44) on Windows. Use CMake 3.26 or newer, Ninja and the Conan CLI version
declared in `python/pyproject.toml`. Compiling and installing the native
SDK requires neither Python bindings nor a GPU.

Pass these CMake cache values when configuring a source build:

| Variable | Value |
| --- | --- |
| `CMAKE_TOOLCHAIN_FILE` | Absolute path to the caller's `conan_toolchain.cmake` |
| `CMAKE_BUILD_TYPE` | `Release`, matching the Conan profile |
| `CUDAToolkit_ROOT` | CUDA package root containing `include/cuda_runtime_api.h` and `lib/libcudart_static.a`; the consumer recipe sets it from `user.cuda:root` |
| `SKBUILD_PROJECT_VERSION` | Distribution version, such as `0.16.3`; defaults to `0.0.0` outside a wheel build |
| `BUILD_SHARED_LIBS` | `ON` (default) for shared libraries; `OFF` for the static module library. Conan CMakeToolchain sets this from the recipe's `shared` option |
| `BUILD_TESTING` | `OFF` for packaging; `ON` adds the standalone C++ tests |
| `CMAKE_INSTALL_PREFIX` | Destination prefix, shared by the dependency SDKs at runtime |

```console
cmake -S cpp -B build/sdk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=/path/to/generators/conan_toolchain.cmake \
  -DCUDAToolkit_ROOT=/path/to/cuda-package \
  -DSKBUILD_PROJECT_VERSION=0.16.3 -DBUILD_TESTING=OFF
cmake --build build/sdk --parallel 2
cmake --install build/sdk --prefix /path/to/sdk-prefix
```

The native install places the public headers, four CMake package files and the
two shared libraries under `pixtreme/infer/cda_vsr/`, matching the wheel's SDK.
The main library's real filename and SONAME are `libpixtreme_infer_cda_vsr.so.3`.
Its RUNPATH is
`$ORIGIN/../../lib:$ORIGIN/../../../core/lib:$ORIGIN/../../../../tensoracle/cpp/lib`;
the entry library's RUNPATH is `$ORIGIN`. The SDK does not install an unversioned
linker symlink; consumers link the imported CMake target. Build with the same
linker policy as the release when comparing `NEEDED` entries; a host that defaults
to `--as-needed` can use `CMAKE_SHARED_LINKER_FLAGS=-Wl,--no-as-needed` for that
comparison. Runtime use and executable linking still need the host's TensorRT
runtime as described below.

To build the static form from source, use the same inputs with
`-DBUILD_SHARED_LIBS=OFF`:

```console
cmake -S cpp -B build/sdk-static -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF \
  -DCMAKE_TOOLCHAIN_FILE=/path/to/generators/conan_toolchain.cmake \
  -DCUDAToolkit_ROOT=/path/to/cuda-package -DSKBUILD_PROJECT_VERSION=X.Y.Z
cmake --build build/sdk-static --parallel 2
cmake --install build/sdk-static --prefix /path/to/static-prefix
```

This installs `libpixtreme_infer_cda_vsr.a`, the public headers and the CMake
package. Both forms use the single link target
`pixtreme_infer_cda_vsr::pixtreme_infer_cda_vsr`. In the static form, the target
passes `PIXTREME_INFER_CDA_VSR_STATIC` to consumers so the public header does not
use DLL import or export declarations. Use the headers and static library from
the same version.

The static archive contains only this module's objects; pixtreme, pixtreme-infer,
tensoracle and CUDA runtime objects remain external. The consuming executable
or library resolves those dependencies at its own link step, including the static
CUDA runtime. Set `CUDAToolkit_ROOT` to the consumer's CUDA Toolkit or Conan CUDA
package when configuring the installed static target. CMake discovers
`CUDA::cudart_static` there without retaining build-host paths.

A process must contain one instance of this module, shared by all its code. If an
executable or library incorporates the static module, that artifact must be the
only provider of this module in the process: do not load another artifact that
incorporates it, or load this module's shared library in that process. The static
form provides `pixtreme_infer_module_entry_cda_vsr`; register it with core as
shown above to query families and create models by name. It has no entry shared
library or generic `pixtreme_infer_module_entry` function. Use the core C functions
to prepare, run, close and destroy models. Python wheel builds always use the shared
form. The public SDK archive and wheel contain only shared libraries; the static
form is built from source.

### Use the packaged SDK

Each GitHub Release provides the native SDK alongside the wheel and `SHA256SUMS`.
`pixtreme-infer-cda-vsr-sdk-X.Y.Z-manylinux_2_28_x86_64.tar.gz` contains the module's
C entry declaration, CMake package, `libpixtreme_infer_cda_vsr.so.3`
and `libpixtreme_infer_cda_vsr_entry.so`, under `pixtreme/infer/cda_vsr/`. These
files have the same bytes and relative paths as in the release wheel. License
notices are under `licenses/`; `sdk.json` records the version, platform, C ABI,
license expression, SDK URL, and wheel filename and SHA256.

The module's Conan recipe is maintained in the organization's recipe repository.
A release adds the SDK's URL and SHA256 to that recipe; the module's public
Release does not carry a recipe archive. Acquire and export the selected recipes
through the organization's authenticated recipe workflow, verifying the archive's
`SHA256SUMS` and the locked revisions. With the default `from_source=False`, the
module recipe downloads and unpacks the public SDK. Versions supporting
`from_source=True` can instead build the native source using the inputs above;
both acquisition methods preserve the shared SDK layout and C ABI.
Conan's static form is available from the organization's recipe version that adds
support for `from_source=True` together with `shared=False`. A prebuilt SDK does
not provide a static library; requesting `shared=False` with `from_source=False`
is rejected with an instruction to build from source.

The consumer's `conanfile.txt` declares only a minimum module version, with no
upper bound or exact-version pin. Replace `X.Y.Z` with the version used to build
and verify the consumer, available in the recipe catalog:

```ini
[requires]
pixtreme-infer-cda-vsr/[>=X.Y.Z]

[generators]
CMakeToolchain
```

The recipe's shared form requires pixtreme, pixtreme-infer and tensoracle with
`shared=True`; the static form leaves their linkage selection to the consumer,
under each dependency's own linkage rules. Each range declares only the SDK version in
the module's build lock as its minimum, with no upper bound or exact-version pin.
If an upstream minor release breaks compatibility, dependency resolution or the
runtime ABI check reports an error. The module addresses that incompatibility in
a new release by updating its code and minimum dependency versions. Run
`conan install . --output-folder build --build=missing` with your Conan profile,
then configure CMake with `-DCMAKE_TOOLCHAIN_FILE="$PWD/build/conan_toolchain.cmake"`,
`-DCMAKE_BUILD_TYPE=Release` and `-DTENSORRT_ROOT=/path/to/TensorRT`, pointing to the
host's TensorRT installation. Alternatively, pass
`-DTENSORACLE_TENSORRT_LIBRARY=/path/to/libnvinfer.so.11` or provide the
`TensorRT::nvinfer` target before loading the module package. Tensoracle's CMake
package requires this location during configuration, including for consumers of
the relocated SDK. CMake uses the SDK's own package:
`find_package(pixtreme_infer_cda_vsr CONFIG REQUIRED)` and
`pixtreme_infer_cda_vsr::pixtreme_infer_cda_vsr` as the link target.
The package finds its dependencies through the toolchain's `CMAKE_PREFIX_PATH`
and supplies tensoracle to the executable's linker even when the SDKs occupy
separate package folders. Linking needs no Conan run environment or additional
linker options.

The module archive does not bundle pixtreme, core or tensoracle.
CUDA runtime remains statically linked. TensorRT libraries and headers are not
included or required by the module recipe: the host must supply a TensorRT
runtime 11.2 or later, below 12, for tensoracle. Do not copy TensorRT into the runtime
prefix or add a TensorRT path to the module or entry library's RUNPATH.

For a runtime independent of Python and Conan's run environment, copy the
packages' `pixtreme/core/`, `pixtreme/infer/`, `pixtreme/infer/cda_vsr/` and
`tensoracle/cpp/` subtrees into one prefix, keeping their relative layout.
Let the executable find core through a relative RUNPATH (for example,
`$ORIGIN/../pixtreme/infer/lib` for an executable under `bin/`). The entry finds
the module with `$ORIGIN`; the module finds its upstream libraries through its
unchanged wheel RUNPATH. Keep each package's `licenses/` and `sdk.json` separately
when assembling a distribution to avoid overwriting another package's notices
or identity.

### Building and checking the archive

From the checkout that built the verified release wheel, run:

```console
cd python
uv run --no-sync python tools/build_sdk_archives.py <verified-wheel> --version X.Y.Z --base-url https://github.com/sync-dev-org/pixtreme-infer-cda-vsr/releases/download/vX.Y.Z --out-dir dist
```

Append the command's one SHA256 line to the wheel's `SHA256SUMS` and publish the
wheel and SDK with that manifest. The script rejects non-release or mismatched
versions and names or contents forbidden by `noren-words.txt`. Archive ordering,
timestamps and permissions are fixed so identical inputs produce identical bytes.

For development tests, prepare one wheel outside pytest. Run these commands from
the repository root:

```bash
(cd python && uv build --wheel --out-dir ../build/sdk-release-inputs/module)
(cd python && uv run --no-sync pytest tests/test_release_sdk_archives.py)
```

Keep only one wheel in the preparation directory. Tests give a temporary copy
the release version 0.15.1 without changing its SDK bytes. They check that the
command emits only the SDK and its checksum, preserves the wheel's SDK bytes
and ELF dependencies, produces identical bytes for identical inputs, and rejects
invalid release inputs.

After publishing the SDK, request addition of its version, URL, SHA256 and
dependency ranges to the organization's module recipe. Proceed with publishing
and verifying the wheel on PyPI without waiting for the recipe update. Once
that recipe is released, verify a native consumer in a fresh Conan home: resolve
the module by a range that declares only the published version as its minimum,
link its CMake target, and create and destroy `cda_vsr` from a relocated common prefix. If this
verification fails, keep the
published wheel and SDK unchanged, record the cause in an issue, and correct it
in the next version.
This check uses the four SDKs resolved by Conan and a host-supplied TensorRT
runtime. A C11 consumer opens the explicit host `libnvinfer.so.11` with
`dlopen(RTLD_NOW | RTLD_GLOBAL)` before creating the module, without Python or
Conan's run environment. Verify that TensorRT comes from that host path and that
pixtreme, core, both tensoracle libraries, the module and its entry come from the moved prefix.
The explicit TensorRT load is part of the check; it does not define a production
host's TensorRT discovery mechanism.

## Versioning and release

The version is derived by setuptools-scm through scikit-build-core from tags of the form `vX.Y.Z`
at the repository root; tags with other prefixes do not affect it.

Each version is distributed on PyPI as `pixtreme-infer-cda-vsr`. The same wheel and
the native SDK archive, and their `SHA256SUMS` file are also available
in GitHub Releases. Declare dependencies
on the PyPI distribution with only the version used to build and verify the
consumer as the minimum (`pixtreme-infer-cda-vsr>=X.Y.Z`), with no upper bound or
exact-version pin. If a new minor release of a dependency breaks compatibility,
dependency resolution or the runtime ABI check reports an error; update your code
and raise the minimum version.
Use PyPI for Python runtime dependencies. C and C++ builds acquire upstream SDKs
through Conan from the public Release archives described above.

## License

The module is licensed under the [MIT License](LICENSE). The native wheel also
contains compiled code from TensorRT headers (Apache-2.0) and the CUDA runtime. Their complete license notices are included in
`dist-info/licenses/`; the wheel declares `MIT AND Apache-2.0`.
