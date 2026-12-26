# SAILIFY

SAILIFY is a set of tools that you can use to automatically translate CUDA source code into HGGC code.

## Installation

```bash
cd /path/to/sailify
pip install -e .
```

## How to Use

### CLI

```bash
# Basic conversion (in-place)
sailify /path/to/cuda/project

# Out-of-place conversion
sailify /path/to/cuda/project --output-directory /path/to/output

# With excludes and custom versions
sailify /path/to/cuda/project \
  --output-directory /path/to/output \
  --excludes third_party tests \
  --cuda-version 13.0.0 \
  --cudnn-version 8.9.5 \
  --nccl-version 2.27.3

# With extra string-to-string mappings
sailify /path/to/cuda/project --extra-mapping extra_patterns.json

# Using a config file
sailify --config-json config.json
```

#### CLI Options

| Option | Description |
|---|---|
| `project_directory` | Root directory of the CUDA project to convert |
| `--output-directory` | Where to write converted files (default: in-place) |
| `--excludes` | Directories to exclude (relative to project root) |
| `--includes` | Glob patterns for files to include |
| `--ignores` | Glob patterns for files to ignore |
| `--custom-map-json` | Path to JSON file with extra CUDA→PPU identifier mappings |
| `--extra-mapping` | Path to JSON file with extra string-to-string mappings (array of `[pattern, replacement]` pairs) |
| `--config-json` | Path to a JSON config file with all options |
| `--verbose` / `-v` | Enable verbose logging |
| `--backup` | Create .bak backup files before in-place conversion |
| `--no-ppu-compat` | Skip generating .ppu_compat/ compat headers |
| `--ppu-compat-dir` | Custom directory for .ppu_compat headers (default: `<output>/.ppu_compat`) |
| `--inject-compat-include` | Prepend `#include <.ppu_compat/compatible_wrapper.h>` to every converted header so builds no longer need `-include compatible_wrapper.h`; the path segment follows the `--ppu-compat-dir` name, and the include search path must point at the compat dir's parent |
| `--inject-compat-include-ignore` | Glob patterns (relative to project root) of headers exempt from the injection. Repeatable; also available as `inject_compat_include_ignores` in the config JSON |
| `--cuda-version` | CUDA version for COMPATIBLE_VERSION macro |
| `--cublas-version` | cuBLAS version |
| `--cufft-version` | cuFFT version |
| `--curand-version` | cuRAND version |
| `--cusparse-version` | cuSPARSE version |
| `--cusolver-version` | cuSOLVER version |
| `--cudnn-version` | cuDNN version |
| `--nccl-version` | NCCL version (defaults from detected PCCL version when omitted) |
| `--video-version` | Video Codec SDK version |
| `--cupti-version` | CUPTI API version number |
| `--npp-version` | NPP version |
| `--ppu-sdk-version` | PPU SDK version for conditional fixups (e.g. `2.2` or `2v2`). Auto-detected when omitted |
| `--stub-probe` | `on` (default) / `off`. `on`: probe the installed SDK and stub only APIs it does not export. `off`: emit every `unsupported_apis.json` entry with its version gate |

When no `--*-version` option is given, the `COMPATIBLE_*` defaults follow the
detected hggcrt Runtime API version: `Runtime API version vN` from
`hgcc --version`, else an `hggcrt_version:vN` line in `$PPU_PATH/VERSION.txt`,
else v3. When `--nccl-version` is omitted and a PCCL header is found, the NCCL
default follows the detected PCCL version instead (PCCL 2.3 defaults to NCCL
2.30.4; older PCCL keeps 2.27.3). PCCL is a standalone package; `pccl.h` is
looked up under `PCCL_HOME`/`PCCL_PATH`/`PCCL_ROOT`, the PPU SDK include tree
(older SDKs bundle it), and `/usr/local/pccl`. PCCL API mappings are gated on
the detected PCCL version independently of the PPU SDK version.

### Python API

```python
from sailify.sailify_python import sailify

results = sailify(
    project_directory="/path/to/cuda/project",
    output_directory="/path/to/output",
    excludes=["third_party"],
    version_config={"cuda": "13.0.0", "cudnn": "8.9.5"},
    install_ppu_compat=True,
    inject_compat_include=True,
    verbose=True,
)
```

Convert specific files:

```python
from sailify.sailify_python import sailify_extra_files

results = sailify_extra_files(
    output_directory="/path/to/output",
    extra_files=["/path/to/extension.cu", "/path/to/kernel.cuh"],
)
```

Convert with recursive dependency discovery:

```python
from sailify.sailify_python import sailify_extra_files_recursive

results = sailify_extra_files_recursive(
    output_directory="/path/to/output",
    extra_files=["/path/to/extension.cu"],
    header_include_dirs=["/path/to/includes"],
)
```

## .ppu_compat Directory

When `install_ppu_compat=True` (default), sailify generates compatibility headers (including `compatible_wrapper.h`, PPU SDK fixups, unsupported API stubs, etc.) in the `.ppu_compat/` directory. When compiling the converted project, add this path to the include search path and force-include the main wrapper header:

```bash
hgcc -I/path/to/output/.ppu_compat -include compatible_wrapper.h ...
```

Alternatively, `--inject-compat-include` embeds `#include <.ppu_compat/compatible_wrapper.h>` as the first line of every converted header (idempotent across re-runs), so only `-I/path/to/output` — the compat dir's parent — is needed.

### SDK fallback headers

Sailify checks each header in `sailify/sdk_fallbacks/` against the selected SDK's
`include/` directory, even with `--stub-probe off`. For example, if the SDK
provides `hggc_fp4.h` but lacks `hggc_device_runtime_api.h`, only the latter
needs a fallback. The converted include names stay the same.

Sailify looks next to the resolved `hgcc` installation first, then checks
`PPU_PATH`, `PPU_SDK` and `PPU_HOME` in order. When `hgcc` is a wrapper, its
version output must match the environment SDK's compiler output. If no SDK
headers are found or an explicit target version cannot be matched, sailify
installs all fallbacks. Regenerate after switching SDKs to remove obsolete copies.
Cleanup leaves locally modified headers in place.

### PPU SDK Version Detection

`ppu_sdk_fixups.h` contains shims whose behavior depends on the PPU SDK release. sailify resolves the SDK version when generating `.ppu_compat/` and bakes it into `compatible_wrapper.h` as `PPU_SDK_VERSION` (`major * 10000 + minor * 100 + patch`, e.g. 2.1 → 20100, 2.1.1 → 20101, 2.2 → 20200; 0 = unknown):

1. `--ppu-sdk-version` (CLI) / `ppu_sdk_version` (config JSON / `sailify()` keyword) — explicit, wins over everything.
2. `hgcc --version` — the compiler is located via `hgcc` on `PATH`, then `$PPU_SDK/bin`, then `$PPU_HOME/bin`.

If none succeed, `PPU_SDK_VERSION` is 0 and the legacy fixup behavior is kept; a warning is logged at conversion time. The macro can also be overridden at compile time with `-DPPU_SDK_VERSION=...`.

## Unsupported-API Stub Probing

By default (`--stub-probe on`, `stub_probe` in the config JSON, `sailify(stub_probe=True)`) sailify probes the installed SDK at conversion time: an API exported by a host library (`nm -D` over e.g. `libacblas.so`, `libacdnn.so`) counts as supported and its stub is dropped. The SDK is located via hgcc on PATH (symlinks resolved, taking its `../lib`), else via `$PPU_PATH`/`$PPU_SDK`/`$PPU_HOME` (in that order); a candidate directory counts only if it contains a known PPU host library, and when hgcc on PATH is a wrapper the environment SDK must report the same `hgcc --version` — otherwise the legacy stubs are kept and only that one installation is ever probed. APIs whose library cannot be probed (no host `.so`, unreadable symbols, or no SDK found — e.g. cufftw, cufile) keep their stubs **with their version gates**, so an SDK that gains APIs needs no JSON bookkeeping.

`--stub-probe off` restores the legacy behavior: every JSON entry with its `version` begin/end gate, evaluated at compile time via `PPU_SDK_VERSION`.

Set `SAILIFY_STUB_PROBE_REPORT` to print which APIs the SDK already supports (stubs dropped).

Probing happens at conversion time; if you later compile against a different SDK, re-run sailify or use `--stub-probe off`. Likewise, an explicit `--ppu-sdk-version` that differs from the installed SDK (or cannot be verified) disables probing and restores the version-gated legacy stubs — the probe only ever describes the SDK that is actually installed.

## License

Apache License 2.0
