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
tensoracle's separately installed native library.

This module does not declare a pip TensorRT dependency or a TensorRT extra.
To use pip-provided TensorRT, install tensoracle's TensorRT extra following
[tensoracle's installation instructions](https://github.com/sync-dev-org/tensoracle).

The wheel also contains the PEP 561 marker `py.typed` and `_native.pyi`, a stub
that nanobind generates from the compiled module during the build, so IDEs and
type checkers see the constructor arguments, methods and properties of `Model`.

## Inference

Construct `Model` with a safetensors checkpoint, the computation precision and
an exact input size. Construction inspects the checkpoint header without
initializing CUDA or allocating GPU memory. The immutable `model.contract`
describes the scale, precision, input size and state footprint;
`model.family_contract` declares the RGB Frame and auxiliary inputs.

```python
import pixtreme as px
from pixtreme.infer.cda_vsr import Model

model = Model(
    weights="/path/to/checkpoints/best-inference.safetensors",
    precision="fp16",
    input_hw=(270, 480),
    use_cuda_graph=False,
)
stream = px.core.Stream(device=0, non_blocking=True)
model.prepare(device=0, stream=stream.ptr)
try:
    # Make the RGB Frame and mv/residual NDArrays ready on this stream:
    # output = model(frame, mv=mv, residual=residual, reset=False, stream=stream.ptr)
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

Set `use_cuda_graph=True` in the same constructor and prepare with an explicit
non-default stream. Core warms up and captures four routes: I and P for each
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

The module accepts checkpoints in the safetensors format only. Use the checkpoint
producer's export to create a safetensors file with the header metadata
`cda_vsr.residual_unit=luma-range`.

Converting a `.pth` file with `tensoracle.convert` only changes the file format;
the result lacks the required residual-unit metadata and is rejected by this
module. Adding that metadata by hand does not replace the producer's export.
The producer's export must also apply any training-specific adjustments to the
weights. Manually converting a checkpoint and adding metadata does not perform
those adjustments and can change inference output.

The checkpoint producer chooses the weights for inference. Supply exactly one
weight set, under any common prefix or with no prefix; a file containing both
`params` and `params_ema` is rejected. Preserve all producer-written metadata if
copying an exported weight set to a separate safetensors file.

Inference and engine building do not import PyTorch.

## Checkpoint validation and engines

Pass the checkpoint as `Model(weights=..., precision=..., input_hw=(H, W))`.
During preparation, tensoracle opens compatible I and P engines from its cache,
builds missing engines, and manages the files. The cache follows `XDG_CACHE_HOME`
(otherwise `~/.cache`) under `tensoracle`. The graph identity includes precision,
I/P route and residual gate. Each combination has a separate cache entry.
I/P selection happens in the native model; neither engine has a conditional route
or an `is_first` input. Inputs, outputs and recurrent state remain float32 in both
fp32 and fp16 engines.

Checkpoint paths accept strings or `os.PathLike[str]` objects. The format is checked
from the file contents, regardless of filename extension. PyTorch checkpoints
(`torch.save` ZIP and legacy pickle) and engine files are rejected with instructions
to use the checkpoint producer's export described above. The constructor checks
that the safetensors header is readable; it never imports PyTorch or TensorRT,
allocates device memory, builds an engine, or writes
to the cache. It identifies weight sets by the common prefix before the documented
tensor names; names without a prefix form an unnamed set. Even a partially present
set counts. If there are multiple sets or none, construction and preparation report the discovered
names and request a checkpoint containing exactly one inference set, before reading
tensor values or creating a cached engine.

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
from pixtreme.infer.cda_vsr import Model

model = Model("/path/to/checkpoints/best-inference.safetensors", precision="fp16", input_hw=(270, 480))
model.prepare(device=0)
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

Make inputs ready on the stream passed to `prepare` and pass its numeric handle
as `stream` on every request. Wrap DLPack producers, such as CuPy arrays, with
`pixtreme.NDArray.from_dlpack` before passing auxiliary inputs:

```python
import cupy as cp
import pixtreme as px

# frame, model and stream use the same CUDA device; model is already prepared.
with cp.cuda.ExternalStream(stream.ptr):
    h, w = model.contract.input_hw
    mv_owner = cp.zeros((2, h, w), dtype=cp.float32)
    residual_owner = cp.zeros((1, h, w), dtype=cp.float32)
    mv = px.NDArray.from_dlpack(mv_owner, stream=stream.ptr)
    residual = px.NDArray.from_dlpack(residual_owner, stream=stream.ptr)
    output = model(frame, mv=mv, residual=residual, reset=False, stream=stream.ptr)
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

Graph outputs are allocated on the inference stream. Keep an external stream
alive until all returned Frames, shallow clones and DLPack views are released,
even after closing the model. Pixtreme retains its own `px.core.Stream` for those
allocations. Synchronize pending work before releasing backend resources.

Every accepted request returns one output, including first and reset requests.
The model owns its persistent history and exchanges the input/output roles of its
two state buffers after each request. It does not retain caller buffers across
calls or synchronize the host between requests.

## Use from C and C++

The wheel also contains a native SDK under `pixtreme/infer/cda_vsr/`: the shared
library `lib/libpixtreme_infer_cda_vsr.so.1`, the C header
`include/pixtreme/infer/cda_vsr.h`, the header-only C++ wrapper
`include/pixtreme/infer/cda_vsr.hpp` and the CMake package `pixtreme_infer_cda_vsr`
in `lib/cmake/pixtreme_infer_cda_vsr/`. The package finds the pixtreme-infer and
tensoracle packages installed in the same environment and supplies their link
dependencies to consumers. Tensoracle's headers are not required by the public
C and C++ headers. The shared library locates the
pixtreme, pixtreme-infer and tensoracle libraries of the installed wheels. The
Python `Model` is a binding of the same C++ wrapper.

```cmake
find_package(pixtreme_infer_cda_vsr CONFIG REQUIRED)
add_executable(app main.c)
target_link_libraries(app PRIVATE pixtreme_infer_cda_vsr::pixtreme_infer_cda_vsr)
```

```console
SITE=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
cmake -S . -B build \
  -Dpixtreme_infer_cda_vsr_DIR="$SITE/pixtreme/infer/cda_vsr/lib/cmake/pixtreme_infer_cda_vsr"
```

The package loads tensoracle's CMake package, which needs the TensorRT runtime
location at configure time. CMake finds apt's system runtime through its normal
library search. For a runtime installed elsewhere, set `TENSORRT_ROOT` to that
installation directory.
For an individual library file, set `TENSORACLE_TENSORRT_LIBRARY` to its full path
instead. An existing `TensorRT::nvinfer` target also supplies that location.
The module SDK does not include TensorRT.

`pixtreme_infer_cda_vsr_model_create` takes the same values as the Python
constructor and returns a pixtreme-infer core model handle. Prepare, run, close
and destroy the model with the core C functions in `pixtreme/infer/core.h`.
Creation reads only the checkpoint header and does not use CUDA. Invalid values
and unusable checkpoints return `PIXTREME_INFER_INVALID_ARGUMENT` with the
diagnostic that the Python constructor reports for the same input.
Each call below returns `PIXTREME_INFER_SUCCESS` or another status; on failure,
read `pixtreme_infer_error_message(error)` and release it with
`pixtreme_infer_error_destroy(error)`.

```c
#include <pixtreme/infer/cda_vsr.h>

pixtreme_infer_error_t *error = NULL;
pixtreme_infer_cda_vsr_check_abi(PIXTREME_INFER_CDA_VSR_ABI_MAJOR, PIXTREME_INFER_CDA_VSR_ABI_MINOR, &error);

pixtreme_infer_cda_vsr_model_options_t options = PIXTREME_INFER_CDA_VSR_MODEL_OPTIONS_INIT;
options.checkpoint = "/path/to/checkpoints/best-inference.safetensors";
options.precision = "fp16";
options.input_height = 270;
options.input_width = 480;
options.use_cuda_graph = 0;
pixtreme_infer_model_t *model = NULL;
pixtreme_infer_cda_vsr_model_create(&options, &model, &error);

pixtreme_infer_prepare_options_t prepare = PIXTREME_INFER_PREPARE_OPTIONS_INIT;
prepare.device = 0;
prepare.stream = stream; /* a pixtreme_stream_t; CUDA Graph needs a non-default stream */
pixtreme_infer_model_prepare(model, &prepare, &error);

/* request.frame is the RGB float32 Frame; request.params names the "mv" (2,H,W) and
 * "residual" (1,H,W) float32 NDArrays; request.reset and request.stream as in Python. */
pixtreme_frame_t *output = NULL;
pixtreme_infer_model_run(model, &request, &output, &error);

pixtreme_infer_model_close(model, &error); /* after the stream's work has finished */
pixtreme_infer_model_destroy(model);
```

The C++ wrapper throws `pixtreme::infer::Error` and owns the model:

```cpp
#include <pixtreme/infer/cda_vsr.hpp>

pixtreme::infer::cda_vsr::Model model("/path/to/checkpoints/best-inference.safetensors", "fp16", 270, 480);
model.prepare(&prepare);
pixtreme::frame output = model.run(frame, {{"mv", mv}, {"residual", residual}}, stream);
model.close();
```

The Frame, NDArray, stream and reset requirements of the Python section above
apply unchanged. Keep the module library loaded until every model handle is
destroyed; linking the CMake target does this.

### Create by module name

With pixtreme-infer 0.24.0 or newer, C and C++ programs can create CDA-VSR by
the module name `cda_vsr`, using only the core header and linking
`pixtreme_infer::pixtreme_infer`. Install this module's wheel alongside core.
The core finds `cda_vsr/lib/libpixtreme_infer_cda_vsr_entry.so` relative to its
own library and keeps it loaded for the process lifetime. The entry library
uses the same `libpixtreme_infer_cda_vsr.so.1` as the Python binding.

```c
#include <pixtreme/infer/core.h>

pixtreme_infer_option_t weights = PIXTREME_INFER_OPTION_INIT;
pixtreme_infer_option_t precision = PIXTREME_INFER_OPTION_INIT;
pixtreme_infer_option_t height = PIXTREME_INFER_OPTION_INIT;
pixtreme_infer_option_t width = PIXTREME_INFER_OPTION_INIT;
weights.name = "weights"; weights.value = "/path/to/checkpoints/best-inference.safetensors";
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

auto model = pixtreme::infer::Model::create_by_name("cda_vsr", {
    {"weights", "/path/to/checkpoints/best-inference.safetensors"},
    {"precision", "fp16"}, {"input_height", "270"}, {"input_width", "480"},
    {"use_cuda_graph", "true"}});
model.prepare(&prepare);
auto output = model.run(frame, {{"mv", mv}, {"residual", residual}}, stream);
model.close();
```

All option values are strings. This module accepts these keys:

| Key | Accepted value | Required/default |
| --- | --- | --- |
| `weights` | Nonempty path to a compatible CDA-VSR safetensors checkpoint; relative paths use the process working directory | Required |
| `precision` | `fp32` or `fp16` | Required |
| `input_height` | Positive decimal integer representable by `int64_t` | Required |
| `input_width` | Positive decimal integer representable by `int64_t` | Required |
| `use_cuda_graph` | `true` or `false` | Defaults to `false` |

CDA-VSR rejects `int8` and `fp8`. Unknown, duplicate, missing and invalid options
return `PIXTREME_INFER_INVALID_ARGUMENT`; diagnostics identify the key and do not
include option values. An incompatible or unreadable checkpoint is reported
under `weights`. Options are borrowed only for the creation call. Each successful
call owns an independent model. The existing module-specific C/C++ constructors
and Python `Model(checkpoint=...)` keep their arguments and diagnostics.

Preparation, inference and release can run on a thread whose current device
differs from the model's device. Core selects the model's device during the
operation and restores the caller's device and context before returning.
Input frames, arrays and the non-blocking stream still belong to the model's
device, and callers finish pending stream work before releasing resources.

### Query the family and register an embedded module

Core 0.30.0 also exposes the settings definitions without creating a model,
reading a checkpoint or initializing CUDA. On Windows, import the module's Python
package before using the module by name:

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

Core 0.24.0 can query the family without creating a model, reading a checkpoint,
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
modules in that list. The existing module-specific creation function remains
available. Each queried family belongs to its caller and is independent of any
model and of other queried families.

### C ABI version

This module's C ABI has its own version, `PIXTREME_INFER_CDA_VSR_ABI_MAJOR` and
`PIXTREME_INFER_CDA_VSR_ABI_MINOR` in `cda_vsr.h` (currently 1.1). It is
independent of the distribution version and of pixtreme-infer's core C ABI.
`pixtreme_infer_cda_vsr_abi_version` reports the loaded library's version, and
`pixtreme_infer_cda_vsr_check_abi` returns `PIXTREME_INFER_INCOMPATIBLE_ABI`
unless the header's major equals the library's major and the header's minor is
not newer than the library's minor. Call it with the header constants before
creating models; the C++ wrapper's constructor and
`pixtreme::infer::cda_vsr::require_abi()` perform the same check. The shared
library's SONAME carries the major (`libpixtreme_infer_cda_vsr.so.1`), so a
program linked against one major does not load a library of another major.

## Dependencies

- Runtime dependencies are `pixtreme>=2.36.0`, `pixtreme-infer>=0.30.0`, `safetensors>=0.4`,
  and `tensoracle>=2.7.0`. The host supplies the TensorRT runtime through apt.
  The module does not rely on core extras.
- Development and tests use the published `pixtreme-infer` distribution from PyPI.
  The `dev` dependency group installs `tensoracle[convert]`, PyTorch, and
  `tensorrt-cu13>=11.2,<12` for the test helpers' TensorRT Python bindings and runtime. The tests use
  PyTorch to test synthetic checkpoint conversion, to compute reference values, and to run
  TensorRT engines on the GPU. The development environment takes PyTorch from the
  PyTorch `cu132` index (CUDA 13.2); the distributed wheel does not depend on PyTorch.

## Development

The development checkout contains an independent CMake project in `cpp/` and the
Python project in `python/`. Run Python development commands from `python/`:

```console
cd python
uv sync --group dev --no-install-project
uv pip install --no-deps --reinstall-package pixtreme-infer-cda-vsr .
uv lock --check
uv run --no-sync python -m pytest
uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
uv run --no-sync mypy
uv build --wheel
```

The isolated wheel build installs the pinned Conan CLI from the build requirements.
Before CMake configures the compiler, `cpp/conan/prepare.py` acquires the locked
`cuda-toolkit`, `tensorrt`, `tensoracle`, `pixtreme` and `pixtreme-infer` recipes
from the `v1.219.0` archive in the organization's private Conan recipe repository.
A checkout build requires the organization's GitHub authentication. The preparation script
uses the host's `gh` authentication in a temporary Conan home, removes the
credential immediately after acquisition, and verifies `SHA256SUMS` and every
recipe revision against `cpp/conan.lock` before installing dependencies. CMake and
Ninja are also Conan dependencies: `cpp/conan/profiles/tools` declares their
versions once for the consumer and dependencies in both host and build contexts.
The profile excludes CMake and Ninja themselves to avoid circular tool requirements.
The lock records CMake 3.31.12 and Ninja 1.13.2 and their recipe revisions.
`CMakeDeps`, `CMakeToolchain` and `VirtualBuildEnv` generate dependency files,
presets and `conanbuild.sh` (`conanbuild.bat` on Windows). Neither CMake project installs dependencies.
The SDK recipes unpack prebuilt shared libraries from public GitHub Releases;
they do not compile upstream sources. A wheel build from the sdist uses bundled
recipe copies and needs no GitHub login.

CUDA runtime/CRT comes from `cuda-toolkit/13.2.2` with `compiler=False`;
TensorRT headers come from `tensorrt/11.2.1.2` with `headers_only=True`;
tensoracle's SDK comes from `tensoracle/[>=2.7.0]` with `shared=True`, locked to
2.7.0. Pixtreme is locked to 2.36.0 and pixtreme-infer to 0.30.0, both with
`shared=True`.

No OS-installed CUDA toolkit or TensorRT SDK is needed. CUDA headers are supplied
separately from `TensorRT::headers`. The consumer sets `tensorrt/*:headers_only=True`
for its direct TensorRT requirement. Tensoracle's SDK recipe does not require
TensorRT; the host supplies its runtime. Nanobind
comes from a wheel in the build's Python environment. The header-only
TensorRT package uses the OSS Apache-2.0 license, whose bytes match the notice in
`python/licenses/tensorrt-headers.txt`; the wheel does not include TensorRT's
proprietary runtime.

The isolated wheel build installs `tensorrt-cu13>=11.2,<12` from its build
requirements. Configuration supplies the isolated environment's TensorRT runtime
directory to tensoracle's CMake package through `TENSORRT_ROOT`. On Linux, stub generation
loads the Conan tensoracle library and receives that directory through `LD_LIBRARY_PATH`
for that command only. A wheel build needs no preinstalled TensorRT runtime on its
host or container. The module's RUNPATH does not include TensorRT, and its wheel
and SDK do not bundle the TensorRT runtime.

Stub generation inspects the built binding with empty parent packages on its
import path. It does not import pixtreme's Python extension or load another
pixtreme library. The generated `_native.pyi` retains `Model` and `BackendError`.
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
python/.venv/bin/python cpp/conan/prepare-tests.py --output build/cpp
. ./build/cpp/conanbuild.sh
cd cpp
cmake --preset conan-release -DTENSORRT_ROOT="$TENSORRT_ROOT"
LD_LIBRARY_PATH="$CDA_TENSORRT_RUNTIME${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" cmake --build --preset conan-release -j8
LD_LIBRARY_PATH="$TENSORRT_ROOT" ctest --test-dir ../build/cpp --output-on-failure -LE gpu
cd ../python
```

Run CTest directly in the build directory because Conan's test preset prepends
its core SDK to `LD_LIBRARY_PATH`, overriding the test's staged core library
and its module discovery layout.

The preparation command installs all three locked SDKs, CUDA, TensorRT headers and
Catch2 and build-tool packages. Run preparation once before tests. For a separate
native test build directory, `python cpp/conan/prepare.py --offline --output <directory>`
uses only prepared packages (`--no-remote --build=never`) and never exports recipes.
Add `--tests` when building the C++ tests. Missing dependencies fail preparation
with the preparation command and cache settings. Configure with the resulting
toolchain after activating that directory's `conanbuild.sh`. GPU CTest cases
have the `gpu` label. The lifecycle, prepare and C entry GPU cases and the Python
tests use the same prepared ×2 safetensors checkpoint. It contains one
`params_ema` weight set and the producer metadata `cda_vsr.scale=2` and
`cda_vsr.residual_unit=luma-range`. Tests read this file directly without
converting its weights or adding metadata. The C entry GPU cases keep their
engines under the build directory.

Before testing, authenticate `gh` for the test asset and run the preparation
command from `python/`. The command downloads the pinned asset, checks its
SHA256 (including existing files), and prints its absolute path. A missing or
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
native SDK tests, prepare the Conan packages with `cpp/conan/prepare-tests.py`
as shown above. These tests use only prepared packages; missing packages fail
configuration with the preparation command.

Build the native helpers as follows:

```console
uv venv ../build/native-tools
uv pip install --python ../build/native-tools/bin/python 'nanobind>=2.4'
CDA_NANOBIND=$(../build/native-tools/bin/python -m nanobind --cmake_dir)
.venv/bin/python ../cpp/conan/prepare.py --offline --output ../build/python-tests/conan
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

The default Conan profile is `cpp/conan/profiles/linux-gcc-toolset-13` on Linux and
`cpp/conan/profiles/windows-msvc194` on native Windows x86_64 (Visual Studio 2022,
MSVC 19.44, dynamic release CRT). Set the environment
variable `CDA_VSR_CONAN_PROFILE` to select a matching compiler profile for both Conan
contexts. Preparation overlays the common `tools` profile in both contexts.
Set `CDA_VSR_CONAN_CACHE` to an absolute path to select `core.cache:storage_path`.
These are preparation inputs, not CMake cache variables. `CDA_VSR_CONAN_ARGS`
accepts additional Conan install arguments separated by spaces or semicolons;
development defaults to `--build=missing`. Use the same profile, package storage
and `CONAN_HOME` for preparation and tests. `CDA_VSR_CONAN_EXECUTABLE` can select
the Conan CLI explicitly; its version must match `[build-system].requires`.
For Python builds, pass settings through [scikit-build-core's environment
variables](https://scikit-build-core.readthedocs.io/en/stable/configuration/index.html)
on the build command. `SKBUILD_CMAKE_DEFINE` takes semicolon-separated
`KEY=VALUE` pairs; `SKBUILD_BUILD_TOOL_ARGS` takes semicolon-separated arguments.
For example, from `python/`:

```console
SKBUILD_BUILD_DIR="$PWD/../build/wheel" \
SKBUILD_BUILD_TOOL_ARGS=-j8 \
CDA_VSR_CONAN_PROFILE="$PWD/../cpp/conan/profiles/linux-gcc-toolset-13" \
CDA_VSR_CONAN_CACHE="$PWD/../build/conan-packages" \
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
python\.venv\Scripts\python.exe cpp\conan\prepare-tests.py --output build\cpp
if errorlevel 1 exit /b 1
call build\cpp\conanbuild.bat
if errorlevel 1 exit /b 1
cd cpp
cmake --preset conan-release
if errorlevel 1 exit /b 1
cmake --build --preset conan-release --parallel 8
if errorlevel 1 exit /b 1
ctest --test-dir ..\build\cpp --output-on-failure -LE gpu
if errorlevel 1 exit /b 1
cd ..\python
set SKBUILD_BUILD_TOOL_ARGS=-j8
uv build --wheel --python .venv\Scripts\python.exe
if errorlevel 1 exit /b 1
```

Preparation also obtains `nvinfer_11.lib` from the **same locked** TensorRT recipe
with `headers_only=False` in a separate graph and supplies it through
`TENSORACLE_TENSORRT_LIBRARY`. The consumer's direct TensorRT requirement remains
headers-only. The runtime above is a test-host input: `PATH` lets TensorRT locate
its builder resource DLLs, and the test runner registers its DLL directory for
Python extension loading. Neither the runtime nor its import library enters this
module's wheel. The isolated wheel build registers the actual Conan SDK DLL
directories before generating stubs, without importing dependency wheels.

Windows wheels install `pixtreme_infer_cda_vsr-1.dll` and the fixed-name
`pixtreme_infer_cda_vsr_entry.dll` in `pixtreme/infer/cda_vsr/bin/`; the import
library `pixtreme_infer_cda_vsr.lib` and CMake package remain under `lib/`.
The package initializes pixtreme-infer and tensoracle before registering its own
`bin/` and importing `_native`. The caller supplies TensorRT's runtime directory.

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
`uv build --sdist` uses the same acquisition and export checks to copy the locked
`cuda-toolkit`, `tensorrt`, `tensoracle`, `pixtreme` and `pixtreme-infer` recipes and their notices
into `cpp/conan/bundled/` in the archive. The shared recipe code uses the same MIT
notice already included as the sdist's `LICENSE`. A small PEP 517 wrapper performs this
step without needing CMake. The wheel and editable dependency-query hooks temporarily
set `SKBUILD_WHEEL_CMAKE=false` and delegate to scikit-build-core without installing
native dependencies. They restore the caller's setting on success and failure.
Each wheel or editable build hook runs the preparation process once, activates
the generated build environment and passes Conan's CMake, Ninja and toolchain to
scikit-build-core. Frontends obtain metadata through the build hooks; the wrapper
does not expose separate metadata hooks. Wheel builds do not modify
`cpp/CMakeUserPresets.json`; their generated files stay in the wheel build directory.
A wheel build from the extracted archive exports these copies, checks every
revision against the lock, and does not download any recipes or need a Git
checkout. Exporting the bundled recipes needs no GitHub authentication; release
binary restoration uses authenticated `gh`, with the mounted recipe credential
in a container. The archive includes the
pinned binary tag, importer commit and accepted baseline files. Public SDK and NVIDIA component downloads,
ConanCenter dependencies and Python build dependencies still require network
access. Build release wheels in a manylinux
environment, inspect them with `auditwheel show` and `readelf -d`, and retain
pixtreme, pixtreme-infer and tensoracle as external wheel dependencies when applying the platform tag:

```console
auditwheel repair --plat manylinux_2_28_x86_64 --only-plat --exclude libtensoracle.so.2 --exclude libpixtreme_infer.so.3 --exclude libpixtreme.so.2 --wheel-dir checked dist/*.whl
```

Use that tag only after the ELF dependencies satisfy its ABI requirements.
The extension uses `$ORIGIN/lib` for this module's C entry library,
`$ORIGIN/../lib` for pixtreme-infer,
`$ORIGIN/../../core/lib` for pixtreme and
`$ORIGIN/../../../tensoracle/cpp/lib` for tensoracle. The C entry library in
`lib/` uses `$ORIGIN/../../lib`, `$ORIGIN/../../../core/lib` and
`$ORIGIN/../../../../tensoracle/cpp/lib` for the same libraries. Libraries supplied by those
wheels, TensorRT and the NVIDIA driver are not copied into this wheel. Its module
library uses the versioned file `libpixtreme_infer_cda_vsr.so.1`; the adjacent
`libpixtreme_infer_cda_vsr_entry.so` exports only `pixtreme_infer_module_entry`,
has RUNPATH `$ORIGIN`, and lists the module library in `NEEDED`. Inspect that entry
with `readelf -d` and `readelf --dyn-syms`, including in a wheel built from the sdist.

Build the Linux release image from `tools/release-linux/Dockerfile`. Its base is
`quay.io/pypa/manylinux_2_28_x86_64@sha256:4131ddd7acb9c6c966af02fe7e71edc51e078c2d41f475966697676430bfa2ae`,
matching the accepted binary baseline. The Dockerfile installs GitHub CLI 2.96.0
after checking its SHA-256. Conan is installed by the isolated Python build from
`[build-system] requires`; CMake and Ninja come from the restored binaries.
From the repository root, build the image and record its immutable local ID:

```console
docker build --tag cda-vsr-release-linux --file tools/release-linux/Dockerfile .
CDA_VSR_BUILD_IMAGE=$(docker image inspect --format '{{.Id}}' cda-vsr-release-linux)
```

Set `CDA_VSR_CONAN_PROFILE` to the absolute path of
`cpp/conan/profiles/linux-gcc-toolset-14` and `CDA_VSR_BINARY_BASELINE` to
`cpp/conan/baselines/linux-manylinux_2_28-gcc14.json`. Give each container job a
writable `CONAN_HOME` and `CDA_VSR_CONAN_CACHE`. Pass these settings using
`docker run --env`, without mounting host tool directories:

```console
docker run --rm --memory=32g \
  --mount "type=bind,src=$PWD,dst=/source" \
  --mount "type=bind,src=$CDA_VSR_HOST_CREDENTIALS,dst=/run/recipe-credentials.json,readonly" \
  --env CDA_VSR_RECIPE_CREDENTIALS=/run/recipe-credentials.json \
  --env CDA_VSR_CONAN_PROFILE=/source/cpp/conan/profiles/linux-gcc-toolset-14 \
  --env CDA_VSR_BINARY_BASELINE=/source/cpp/conan/baselines/linux-manylinux_2_28-gcc14.json \
  --env CONAN_HOME=/tmp/conan --env CDA_VSR_CONAN_CACHE=/tmp/conan/packages \
  --env SKBUILD_BUILD_TOOL_ARGS=-j8 --env SKBUILD_BUILD_DIR=/tmp/cda-vsr-build \
  --env CUDA_VISIBLE_DEVICES= --workdir /source/python \
  "$CDA_VSR_BUILD_IMAGE" uv build --wheel
```

Here `CDA_VSR_BUILD_IMAGE` identifies the derived image, and
`CDA_VSR_HOST_CREDENTIALS` names the temporary host credential file.
For a checkout build in a container, create a temporary credential file on the
host using the organization's authentication and mount it read-only outside the
source and output directories. Set `CDA_VSR_RECIPE_CREDENTIALS` to its container
path. Preparation reads its GitHub asset token and passes `GH_TOKEN` only to the
importer download and restore processes, with `GH_PROMPT_DISABLED=1` and an empty
temporary `GH_CONFIG_DIR`. These environment settings do not enter Conan install
or the wheel build backend. The temporary gh directory is removed on success
and failure. Host builds use the host's existing gh authentication. Remove the
mounted credential file when the container exits and keep it out of images,
archives and logs.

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
if errorlevel 1 exit /b 1
set "CUDA_VISIBLE_DEVICES=-1"
set "CONAN_HOME=%cda_work%\conan"
set "CDA_VSR_CONAN_CACHE=%cda_work%\packages"
set "CDA_VSR_CONAN_PROFILE=%cda_root%\cpp\conan\profiles\windows-msvc194"
set "CDA_VSR_BINARY_BASELINE=%cda_root%\cpp\conan\baselines\windows-msvc194.json"
set "CDA_VSR_CONAN_ARGS="
set "CDA_VSR_CONAN_EXECUTABLE="
set "CDA_VSR_RECIPE_CREDENTIALS="
set "SETUPTOOLS_SCM_PRETEND_VERSION="
set "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PIXTREME_INFER_CDA_VSR="
set "SKBUILD_BUILD_DIR=%cda_work%\wheel-build"
set "SKBUILD_BUILD_TOOL_ARGS=-j8"
set "CMAKE_BUILD_PARALLEL_LEVEL=8"
set "TENSORRT_ROOT="
cd /d "%cda_root%\python"
uv build --python 3.12 --wheel --out-dir "%cda_work%\wheel"
if errorlevel 1 exit /b 1
endlocal
```

`CDA_VSR_BINARY_BASELINE` selects release binary restoration. Preparation retrieves
the standalone importer at the full commit pinned in `cpp/conan/prepare.py` and
uses its pinned binary Release tag, independently of the recipe Release. The
Linux baseline file declares the manylinux GCC 14 environment, and the Windows
file declares the MSVC environment, for both host and build contexts.
Preparation writes the absolute package storage path into the job home's `global.conf`, makes ConanCenter recipe-only,
and restores each graph before installing with
`--build=missing:~cmake/* --build=missing:~ninja/*`. It applies the same process to
the separate TensorRT import-library graph. CMake and Ninja must be restored;
missing tool binaries stop installation. The build log records `restored` and
`misses`; download, integrity, restore or graph-verification failures stop the
corresponding install.

Use a dedicated Conan home and package storage directory for each job and build
environment, with no concurrent Conan operations in that home. The importer,
its `cache restore`, install and build backend use that same home and
`core.cache:storage_path`. If omitted during release preparation, the directories
default to `home/` and `packages/` under the Conan output directory. For an
extracted sdist, select its baseline file and new home, storage and build
directories, and use the same restore process. Keep the declared version from the
archive. Development builds without `CDA_VSR_BINARY_BASELINE` and native test
preparation use the specified home and package storage without invoking the
binary importer.

For development, when `CONAN_HOME` is unset and HOME is unwritable, preparation
uses a `home/` directory beneath the build's Conan output directory.
Missing SDK packages wrap the prebuilt SDKs without compiling their sources;
CUDA runtime/CRT comes from the verified NVIDIA redistributables. Missing
third-party libraries are built in the image; CMake and Ninja must be available
as restored binaries.
Record both SDK
versions from the build log and Conan graph, together with the wheel's runtime
minimum versions. Each minimum must be at least the SDK version used to build.
Before release, install the final wheel with pixtreme 2.36.0, pixtreme-infer
0.30.0 and tensoracle 2.7.0 (the declared minima), and run the SDK, named-creation and ELF tests.
Also build from the sdist alone in a fresh build directory and Conan home, with
Git discovery disabled, and perform the same wheel checks.

## C and C++ SDK through Conan

### Build the native SDK from source

The CMake entry point is `cpp/`. A caller can supply a Conan-generated
`CMakeToolchain` and `CMakeDeps` configuration. CMake uses that toolchain as supplied
and never invokes Conan. For a development checkout, run `cpp/conan/prepare.py`
and activate its `conanbuild.sh` before configuring, as described above.
A `conan create`, `FetchContent` or `add_subdirectory` caller owns dependency
installation and declares the required packages and tools in its own recipe and profiles.

The build inputs in `cpp/conanfile.py` are `pixtreme/[>=2.36.0]`,
`pixtreme-infer/[>=0.30.0]` and `tensoracle/[>=2.7.0]` with `shared=True`, plus
`tensorrt/11.2.1.2` with `tensorrt/*:headers_only=True`. The build tool requirement
is `cuda-toolkit/13.2.2` with `compiler=False`; enabling tests also requires
`catch2/3.16.1`. Use a C++17 compiler, CMake 3.26 or newer, Ninja and the Conan CLI
version declared in `python/pyproject.toml`. Compiling and installing the native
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
The main library's real filename and SONAME are `libpixtreme_infer_cda_vsr.so.1`.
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
library or generic `pixtreme_infer_module_entry` function. Direct creation with
`pixtreme_infer_cda_vsr_model_create` remains available. Use the core C functions
to prepare, run, close and destroy models. Python wheel builds always use the shared
form. The public SDK archive and wheel contain only shared libraries; the static
form is built from source.

### Use the packaged SDK

Each GitHub Release provides the native SDK alongside the wheel and `SHA256SUMS`.
`pixtreme-infer-cda-vsr-sdk-X.Y.Z-manylinux_2_28_x86_64.tar.gz` contains the module's
C header, header-only C++ wrapper, CMake package, `libpixtreme_infer_cda_vsr.so.1`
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

The consumer's `conanfile.txt` can require the module by a lower bound. Replace
`X.Y.Z` with a module version available in the recipe catalog:

```ini
[requires]
pixtreme-infer-cda-vsr/[>=X.Y.Z]

[generators]
CMakeToolchain
```

The recipe's shared form requires pixtreme, pixtreme-infer and tensoracle with
`shared=True`; the static form leaves their linkage selection to the consumer,
under each dependency's own linkage rules. Each minimum version comes from the
SDK version in the module's build lock; no upper bound is imposed. Run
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
dependency minima to the organization's module recipe. Proceed with publishing
and verifying the wheel on PyPI without waiting for the recipe update. Once
that recipe is released, verify a native consumer in a fresh Conan home: resolve
the module by a lower bound, link its CMake target, and create and destroy
`cda_vsr` from a relocated common prefix. If this verification fails, keep the
published wheel and SDK unchanged, record the cause in an issue, and correct it
in the next version.
This check uses the four SDKs resolved by Conan and a host-supplied TensorRT
runtime. A C11 consumer opens the explicit host `libnvinfer.so.11` with
`dlopen(RTLD_NOW | RTLD_GLOBAL)` before creating the module, without Python or
Conan's run environment. Verify that TensorRT comes from that host path and that
pixtreme, core, tensoracle, the module and its entry come from the moved prefix.
The explicit TensorRT load is part of the check; it does not define a production
host's TensorRT discovery mechanism.

## Versioning and release

The version is derived by setuptools-scm through scikit-build-core from tags of the form `vX.Y.Z`
at the repository root; tags with other prefixes do not affect it.

Each version is distributed on PyPI as `pixtreme-infer-cda-vsr`. The same wheel and
the native SDK archive, and their `SHA256SUMS` file are also available
in GitHub Releases. Declare dependencies
on the PyPI distribution with a minimum version (`pixtreme-infer-cda-vsr>=X.Y.Z`).
Use PyPI for Python runtime dependencies. C and C++ builds acquire upstream SDKs
through Conan from the public Release archives described above.

## License

The module is licensed under the [MIT License](LICENSE). The native wheel also
contains nanobind (BSD-3-Clause), robin-map (MIT), compiled code from TensorRT
headers (Apache-2.0), and the CUDA runtime. Their complete license notices are included in
`dist-info/licenses/`; the wheel declares `MIT AND BSD-3-Clause AND Apache-2.0`.
