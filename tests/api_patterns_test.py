import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
from map_flags import translate


def _report(npass, nfail):
    print("API_PATTERNS_SUMMARY pass=" + str(npass) + " fail=" + str(nfail))
    return 0 if nfail == 0 else 1


def test_pytorch_codegen_string_conversion():
    from sailify.sailify_python import _PPU_MAP, _PPU_TRIE

    rx = re.compile(rf"({_PPU_TRIE.export_to_regex()})(?=\W)")

    def sailify_str(s):
        return rx.sub(lambda m: _PPU_MAP[m.group(0)], s)

    cases = [
        ("static CUfunction kernel_0 = nullptr;", ["HGfunction"]),
        ("cudaStream_t stream_,", ["hggcStream_t"]),
        ("CUresult code = cuGetErrorString(code, &msg);", ["HGresult", "hgGetErrorString"]),
        ("if (code != CUDA_SUCCESS)", ["HGGC_SUCCESS"]),
        ("CUtensorMap m;", ["HGtensorMap"]),
        ("CUdeviceptr ptr;", ["HGdeviceptr"]),
        ("#if CUDA_VERSION >= 12000", ["COMPATIBLE_VERSION"]),
        ("#ifdef __CUDA_ARCH__\nint x;\n#endif", ["COMPATIBLE_ARCH"]),
        ("cudaDriverGetVersion(&v);", ["compatibleDriverGetVersion"]),
        ("cudaMalloc(&p, n);", ["hggcMalloc"]),
        ("cudaMemcpyAsync(d, s, n, cudaMemcpyHostToDevice, stream);",
         ["hggcMemcpyAsync", "hggcMemcpyHostToDevice"]),
        ("CUresult rc = cuLaunchKernel(f, g, b, 0, 0, stream, args);",
         ["HGresult", "hgLaunchKernel"]),
    ]
    failures = []
    for src, expected in cases:
        got = sailify_str(src)
        for e in expected:
            if e not in got:
                failures.append(src + " missing " + e)
        if sailify_str(got) != got:
            failures.append(src + " not idempotent")
    untouched = [
        "at::cuda::getCurrentCUDAStream();",
        "auto s = getStreamFromExternalMasqueradingAsCUDA();",
        "std::string msg = \"CUDA driver error: \";",
    ]
    from sailify.cuda_to_ppu_mappings import (
        PCCL_VERSION_MAPPINGS,
        PPU_SDK_VERSION_MAPPINGS,
    )

    for registry in (PPU_SDK_VERSION_MAPPINGS, PCCL_VERSION_MAPPINGS):
        for kind, _, mapping in registry:
            if kind == "identifier":
                for src in mapping:
                    if rx.match(src + ";") is None or src not in _PPU_MAP:
                        failures.append(src + " missing entry in codegen map/trie")
                    # Versioned keys pass through below their threshold unless
                    # the base map already maps them (then the versioned
                    # lookup overrides it above the threshold).
                    if _PPU_MAP.get(src) == src:
                        untouched.append(src + ";")
    for src in untouched:
        if sailify_str(src) != src:
            failures.append(src + " should stay untouched")
    return failures


def test_pccl_version_detection_and_defaults(tmp):
    import sailify.ppu_sdk_version as pv
    import sailify.sailify_python as sp

    failures = []
    root = os.path.join(tmp, "fake_pccl")
    include = os.path.join(root, "include")
    os.makedirs(include, exist_ok=True)
    pccl_h = os.path.join(include, "pccl.h")
    with open(pccl_h, "w") as fh:
        fh.write("#define PCCL_MAJOR 2\n#define PCCL_MINOR 3\n#define PCCL_PATCH 0\n")
    with patch.dict(os.environ, {"PCCL_HOME": root}):
        if pv.detect_pccl_version() != (2, 3, 0):
            failures.append("detect_pccl_version did not parse fake pccl.h")
    with patch.object(pv, "_find_pccl_header", return_value=None):
        if pv.detect_pccl_version() is not None:
            failures.append("detect_pccl_version should return None without pccl.h")

    # A symlinked hgcc must resolve to the real SDK installation.
    sdk_root = os.path.join(tmp, "fake_sdk")
    sdk_include = os.path.join(sdk_root, "include")
    os.makedirs(sdk_include, exist_ok=True)
    with open(os.path.join(sdk_include, "pccl.h"), "w") as fh:
        fh.write("#define PCCL_MAJOR 2\n#define PCCL_MINOR 3\n#define PCCL_PATCH 0\n")
    sdk_bin = os.path.join(sdk_root, "bin")
    os.makedirs(sdk_bin, exist_ok=True)
    real_hgcc = os.path.join(sdk_bin, "hgcc")
    with open(real_hgcc, "w") as fh:
        fh.write("")
    wrapper_dir = os.path.join(tmp, "wrapper_bin")
    os.makedirs(wrapper_dir, exist_ok=True)
    hgcc_link = os.path.join(wrapper_dir, "hgcc")
    os.symlink(real_hgcc, hgcc_link)
    clean_env = {k: v for k, v in os.environ.items()
                 if k not in ("PCCL_HOME", "PCCL_PATH", "PCCL_ROOT",
                              "PPU_SDK", "PPU_HOME", "PPU_PATH")}
    with patch.dict(os.environ, clean_env, clear=True), \
            patch.object(pv, "_find_hgcc", return_value=hgcc_link), \
            patch.object(pv, "_PCCL_DEFAULT_HOME", os.path.join(tmp, "missing")):
        if pv.detect_pccl_version() != (2, 3, 0):
            failures.append("symlinked hgcc should locate the real SDK pccl.h")

    # NCCL_HOME belongs to the wrapper layout, not standalone PCCL installs.
    with patch.dict(os.environ, {
            "NCCL_HOME": os.path.join(root, "nccl_wrapper"),
    }, clear=True), \
            patch.object(pv, "_find_hgcc", return_value=None), \
            patch.object(pv, "_PCCL_DEFAULT_HOME", os.path.join(tmp, "missing")):
        if pv.detect_pccl_version() is not None:
            failures.append("NCCL_HOME must not be used for PCCL detection")

    def header(version_config=None, pccl_version=None):
        return sp._generate_compat_wrapper_header(
            version_config=version_config, ppu_sdk_version=(2, 3, 0),
            runtime_api_version=3, pccl_version=pccl_version)

    def check_nccl(content, label, version, parts):
        vals = {"COMPATIBLE_NCCL_VERSION": version,
                "COMPATIBLE_NCCL_MAJOR": parts[0],
                "COMPATIBLE_NCCL_MINOR": parts[1],
                "COMPATIBLE_NCCL_PATCH": parts[2]}
        for name, value in vals.items():
            pat = r"#define\s+%s\s+%d\b" % (name, value)
            if not re.search(pat, content):
                failures.append("%s: missing %s=%d" % (label, name, value))

    with patch.object(sp, "detect_pccl_version", return_value=(2, 3, 0)):
        check_nccl(header(), "PCCL 2.3 default", 23004, (2, 30, 4))
        with patch.object(
            sp, "detect_pccl_version",
            side_effect=AssertionError("explicit nccl version must skip detection"),
        ):
            check_nccl(header({"nccl": "2.27.3"}), "explicit --nccl-version",
                       22703, (2, 27, 3))
    with patch.object(
        sp, "detect_pccl_version",
        side_effect=AssertionError("explicit pccl version must skip detection"),
    ):
        check_nccl(header(pccl_version=(2, 3, 0)), "explicit PCCL 2.3",
                   23004, (2, 30, 4))
        check_nccl(header(pccl_version=(2, 2, 2)), "explicit PCCL 2.2",
                   22703, (2, 27, 3))
    with patch.object(sp, "detect_pccl_version", return_value=(2, 2, 2)):
        check_nccl(header(), "PCCL 2.2 default", 22703, (2, 27, 3))
    with patch.object(sp, "detect_pccl_version", return_value=None):
        check_nccl(header(), "unknown PCCL default", 22703, (2, 27, 3))
    return failures


def test_write_compat_wrapper_header(tmp):
    from sailify.sailify_python import write_compat_wrapper_header

    compat_dir = os.path.join(tmp, "torch_ppu_compat")
    write_compat_wrapper_header(compat_dir)
    failures = []
    header = os.path.join(compat_dir, "compatible_wrapper.h")
    if not os.path.isfile(header):
        failures.append("compatible_wrapper.h not written to " + compat_dir)
        return failures
    with open(header) as fh:
        content = fh.read()
    for needle in ("COMPATIBLE_VERSION", "COMPATIBLE_ARCH", "compatibleDriverGetVersion"):
        if needle not in content:
            failures.append("compatible_wrapper.h missing " + needle)
    return failures


_KERNEL_CU = """#include <cuda_runtime.h>
#include "../include/util.cuh"

__global__ void k(float* out) {
    float* p;
    cudaMalloc(&p, 16);
    util_scale(p, out[threadIdx.x]);
    cudaFree(p);
}
"""

_UTIL_CUH = """#pragma once
__device__ __forceinline__ void util_scale(float* p, float v) {
    *p = v * 2.0f;
}
"""

_UTIL2_CUH = """#pragma once
__device__ __forceinline__ void util_step(float* p, float v) {
    cudaMallocManaged(&p, 16);
}
"""


def test_sglang_jit_mirror(tmp):
    from sailify.sailify_python import sailify_extra_files_recursive

    mirror = os.path.join(tmp, "mirror")
    os.makedirs(os.path.join(mirror, "csrc"), exist_ok=True)
    os.makedirs(os.path.join(mirror, "include"), exist_ok=True)
    kernel = os.path.join(mirror, "csrc", "kernel.cu")
    util = os.path.join(mirror, "include", "util.cuh")
    with open(kernel, "w") as fh:
        fh.write(_KERNEL_CU)
    with open(util, "w") as fh:
        fh.write(_UTIL_CUH)

    results = sailify_extra_files_recursive(
        output_directory=mirror,
        extra_files=[kernel],
        header_include_dirs=[],
    )
    failures = []
    kernel_abs = os.path.abspath(kernel)
    util_abs = os.path.abspath(util)
    if kernel_abs not in results:
        failures.append("result dict not keyed by absolute input path")
        return failures
    res = results[kernel_abs]
    if res.status != "ok":
        failures.append("kernel status " + str(res.status))
    if os.path.abspath(res.ppuified_path) != kernel_abs:
        failures.append("in-place conversion expected, got " + res.ppuified_path)
    if util_abs not in results:
        failures.append("include closure header not discovered")
    with open(kernel) as fh:
        text = fh.read()
    if "cudaMalloc" in text or "hggcMalloc" not in text:
        failures.append("kernel.cu not converted in place")
    with open(util) as fh:
        text = fh.read()
    if "cudaMalloc" in text:
        failures.append("util.cuh not converted in place")
    compat = os.path.join(mirror, ".ppu_compat", "compatible_wrapper.h")
    if not os.path.isfile(compat):
        failures.append(".ppu_compat not generated in output_directory")
    return failures


def test_pytorch_cpp_extension_jit(tmp):
    from sailify.sailify_python import sailify_extra_files_recursive

    build_dir = os.path.join(tmp, "torch_ext_build")
    src_dir = os.path.join(tmp, "torch_ext_src")
    hdr_dir = os.path.join(tmp, "torch_ext_hdrs")
    os.makedirs(build_dir, exist_ok=True)
    os.makedirs(src_dir, exist_ok=True)
    os.makedirs(hdr_dir, exist_ok=True)
    src = os.path.join(src_dir, "ext_kernel.cu")
    hdr = os.path.join(hdr_dir, "ext_util.cuh")
    with open(src, "w") as fh:
        fh.write(_KERNEL_CU.replace('"../include/util.cuh"', "<ext_util.cuh>"))
    with open(hdr, "w") as fh:
        fh.write(_UTIL2_CUH)

    results = sailify_extra_files_recursive(
        output_directory=build_dir,
        extra_files=[src],
        header_include_dirs=[hdr_dir],
        show_detailed=True,
    )
    failures = []
    src_abs = os.path.abspath(src)
    hdr_abs = os.path.abspath(hdr)
    if src_abs not in results:
        failures.append("result dict not keyed by absolute input path")
        return failures
    res = results[src_abs]
    if res.status != "ok":
        failures.append("source status " + str(res.status))
    if os.path.splitext(os.path.abspath(res.ppuified_path))[1] != ".cu":
        failures.append("extension not preserved: " + res.ppuified_path)
    if hdr_abs not in results:
        failures.append("-I include dir header not discovered")
    with open(src) as fh:
        if "cudaMalloc" in fh.read():
            failures.append("ext_kernel.cu not converted")
    with open(hdr) as fh:
        text = fh.read()
    if "cudaMallocManaged" in text or "hggcMallocManaged" not in text:
        failures.append("ext_util.cuh not converted")
    compat = os.path.join(build_dir, ".ppu_compat", "compatible_wrapper.h")
    if not os.path.isfile(compat):
        failures.append(".ppu_compat not generated in build_directory")
    return failures


_RERUN_KERNEL_CU = """#include "rerun_util.cuh"

__global__ void k(float* out) {
    rerun_scale(out, 2.0f);
}
"""

_RERUN_UTIL_CUH = """#pragma once
__device__ __forceinline__ void rerun_scale(float* p, float v) {
    *p = v;
}
"""


def test_jit_rerun_inject_recursion(tmp):
    from sailify.sailify_python import sailify_extra_files_recursive

    root = os.path.join(tmp, "jit_rerun")
    build = os.path.join(root, "build")
    os.makedirs(build, exist_ok=True)
    src = os.path.join(build, "kernel.cu")
    hdr = os.path.join(build, "rerun_util.cuh")
    with open(src, "w") as fh:
        fh.write(_RERUN_KERNEL_CU)
    with open(hdr, "w") as fh:
        fh.write(_RERUN_UTIL_CUH)
    compat = os.path.join(build, ".ppu_compat", "compatible_wrapper.h")
    inject_line = "#include <.ppu_compat/compatible_wrapper.h>"

    failures = []
    for _ in range(2):
        results = sailify_extra_files_recursive(
            output_directory=build,
            extra_files=[src],
            header_include_dirs=[],
            inject_compat_include=True,
        )
        if compat in [os.path.abspath(p) for p in results]:
            failures.append("compatible_wrapper.h entered the BFS queue")
        if not os.path.isfile(compat):
            failures.append("compatible_wrapper.h not generated")
            return failures
        with open(compat) as fh:
            first = fh.read().splitlines()[0]
        if first.strip() == inject_line:
            failures.append("compatible_wrapper.h re-injected into itself")
        with open(hdr) as fh:
            hdr_first = fh.read().splitlines()[0]
        if hdr_first.strip() != inject_line:
            failures.append("rerun_util.cuh missing injected wrapper include")

    wheel = os.path.join(root, "wheel_inc")
    os.makedirs(os.path.join(wheel, ".ppu_compat"), exist_ok=True)
    wheel_compat = os.path.join(wheel, ".ppu_compat", "compatible_wrapper.h")
    with open(wheel_compat, "w") as fh:
        fh.write("#ifndef COMPATIBLE_WRAPPER_H\n#define COMPATIBLE_WRAPPER_H\n#endif\n")
    with open(os.path.join(wheel, "wheel_util.cuh"), "w") as fh:
        fh.write(inject_line + "\n#pragma once\n")
    build2 = os.path.join(root, "build2")
    os.makedirs(build2, exist_ok=True)
    src2 = os.path.join(build2, "kernel.cu")
    with open(src2, "w") as fh:
        fh.write('#include <wheel_util.cuh>\n__global__ void k2() {}\n')

    results = sailify_extra_files_recursive(
        output_directory=build2,
        extra_files=[src2],
        header_include_dirs=[wheel],
        inject_compat_include=True,
    )
    if wheel_compat in [os.path.abspath(p) for p in results]:
        failures.append("wheel compatible_wrapper.h entered the BFS queue")
    with open(wheel_compat) as fh:
        first = fh.read().splitlines()[0]
    if first.strip() == inject_line:
        failures.append("wheel compatible_wrapper.h rewritten via header_include_dirs")

    miss_dir = os.path.join(root, "miss", ".ppu_compat")
    hit_dir = os.path.join(root, "hit")
    os.makedirs(miss_dir, exist_ok=True)
    os.makedirs(hit_dir, exist_ok=True)
    late_hdr = os.path.join(hit_dir, "late_util.cuh")
    with open(late_hdr, "w") as fh:
        fh.write(_RERUN_UTIL_CUH.replace("rerun_scale", "late_scale"))
    build3 = os.path.join(root, "build3")
    os.makedirs(build3, exist_ok=True)
    src3 = os.path.join(build3, "kernel.cu")
    with open(src3, "w") as fh:
        fh.write("#include <late_util.cuh>\n__global__ void k3() {}\n")
    results = sailify_extra_files_recursive(
        output_directory=build3,
        extra_files=[src3],
        header_include_dirs=[miss_dir, hit_dir],
        inject_compat_include=True,
    )
    if os.path.abspath(late_hdr) not in results:
        failures.append("header in later include dir not discovered past .ppu_compat")
    return failures


def test_sglang_aot_preprocessor_direct(tmp):
    from sailify.sailify_python import (
        _discover_includes,
        _ensure_ppu_compat,
        preprocessor,
    )

    upstream = os.path.join(tmp, "upstream")
    staging = os.path.join(tmp, "staging")
    os.makedirs(os.path.join(upstream, "csrc"), exist_ok=True)
    src = os.path.join(upstream, "csrc", "aot_kernel.cu")
    hdr = os.path.join(upstream, "csrc", "aot_util.cuh")
    with open(src, "w") as fh:
        fh.write(_KERNEL_CU.replace('"../include/util.cuh"', '"aot_util.cuh"'))
    with open(hdr, "w") as fh:
        fh.write(_UTIL_CUH)

    failures = []
    stats = {}
    res = preprocessor(
        output_directory=staging,
        filepath=src,
        all_files=[],
        stats=stats,
        clean_ctx=None,
        show_progress=False,
        project_directory=upstream,
    )
    if res.status != "ok":
        failures.append("preprocessor status " + str(res.status))
    staged = os.path.join(staging, "csrc", "aot_kernel.cu")
    if not os.path.isfile(staged):
        failures.append("staged output missing at " + staged)
    else:
        with open(staged) as fh:
            text = fh.read()
        if "cudaMalloc" in text or "hggcMalloc" not in text:
            failures.append("staged kernel not converted")
    if stats.get("ppuified") != [src]:
        failures.append("stats['ppuified'] != [source path]")

    visited = {src}
    discovered = []
    _discover_includes(src, [os.path.join(upstream, "csrc")], visited, discovered)
    if hdr not in discovered:
        failures.append("_discover_includes missed aot_util.cuh")

    hdr_stats = {}
    hdr_res = preprocessor(
        output_directory=staging,
        filepath=hdr,
        all_files=[],
        stats=hdr_stats,
        clean_ctx=None,
        show_progress=False,
        project_directory=upstream,
    )
    if hdr_res.status != "ok":
        failures.append("header preprocessor status " + str(hdr_res.status))
    staged_hdr = os.path.join(staging, "csrc", "aot_util.cuh")
    if not os.path.isfile(staged_hdr):
        failures.append("staged header missing at " + staged_hdr)

    _ensure_ppu_compat(staging)
    if not os.path.isfile(os.path.join(staging, ".ppu_compat", "compatible_wrapper.h")):
        failures.append("_ensure_ppu_compat did not generate .ppu_compat")
    return failures


def test_sdk_version_mapping_registry():
    import sailify.cuda_to_ppu_mappings as mappings
    import sailify.sailify_python as sp

    failures = []
    groups = (
        ("identifier", (2, 2, 0), mappings.PPU_SDK_2_2_IDENTIFIER_MAP),
        ("identifier", (2, 2, 2), mappings.PPU_SDK_2_2_2_IDENTIFIER_MAP),
        ("identifier", (2, 3, 0), mappings.PPU_SDK_2_3_IDENTIFIER_MAP),
        ("identifier_prefix", (2, 3, 0), mappings.PPU_SDK_2_3_IDENTIFIER_PREFIX_MAP),
        ("include", (2, 3, 0), mappings.PPU_SDK_2_3_RENAME_MAP),
        ("include_prefix", (2, 3, 0), mappings.PPU_SDK_2_3_INCLUDE_PREFIX_MAP),
        ("namespace", (2, 3, 0), mappings.PPU_SDK_2_3_NAMESPACE_MAP),
    )
    pccl_groups = (
        ("identifier", (2, 3, 0), mappings.PCCL_2_3_IDENTIFIER_MAP),
        ("include", (2, 3, 0), mappings.PCCL_2_3_INCLUDE_MAP),
        ("include_prefix", (2, 3, 0), mappings.PCCL_2_3_INCLUDE_PREFIX_MAP),
    )
    if mappings.PPU_SDK_VERSION_MAPPINGS != groups:
        failures.append("SDK registry must contain the seven versioned mapping groups")
    if mappings.PCCL_VERSION_MAPPINGS != pccl_groups:
        failures.append("PCCL registry must contain the three versioned mapping groups")
    all_groups = groups + pccl_groups
    snapshots = [dict(mapping) for _, _, mapping in all_groups]
    with patch.object(sp, "detect_ppu_sdk_version", return_value=(2, 3, 0)) as detect:
        for version in _SDK_VERSIONS + _SDK_SWITCH_VERSIONS:
            for pccl_version in (None, (2, 2, 2), (2, 3, 0)):
                for kind in ("identifier", "identifier_prefix", "include",
                             "include_prefix", "namespace"):
                    expected = {}
                    for group_kind, minimum, mapping in groups:
                        if (kind == group_kind and version is not None
                                and version >= minimum):
                            expected.update(mapping)
                    for group_kind, minimum, mapping in pccl_groups:
                        if (kind == group_kind and pccl_version is not None
                                and pccl_version >= minimum):
                            expected.update(mapping)
                    got = sp._get_versioned_mappings(
                        kind, version, pccl_version=pccl_version)
                    if got != expected:
                        failures.append(
                            "registry %s sdk=%r pccl=%r: %r != %r" %
                            (kind, version, pccl_version, got, expected))
        if detect.called:
            failures.append("mapping resolver called version detector")
    if snapshots != [dict(mapping) for _, _, mapping in all_groups]:
        failures.append("mapping resolution mutated registry data")
    return failures


_SDK222_ERF_MAP = {
    "__nv_" + name: "__hg_" + name
    for name in ("erf", "erff", "erfc", "erfcf", "erfinv", "erfinvf",
                 "erfcinv", "erfcinvf", "erfcx", "erfcxf")
}
_SDK_VERSIONS = (None, (2, 1, 5), (2, 2, 0), (2, 2, 1),
                 (2, 2, 2), (2, 2, 3), (2, 3, 0))
_SDK_SWITCH_VERSIONS = ((2, 3, 0), (2, 1, 5), None, (2, 3, 0))
_SDK_VERSIONED_SOURCE = (
    '#include <vector_types.h>\n#include_next "sub/vector_types.h"\n'
    '__NV_THREAD_SCOPE_SYSTEM; __nv_erff(x); __nv_atomic_add(p, 1, 0, 0);\n'
)


def _sdk_version_expected(version):
    expected = _SDK_VERSIONED_SOURCE.replace("__nv_atomic_add", "__hg_atomic_add")
    if version is not None and version >= (2, 2, 0):
        expected = expected.replace("__NV_THREAD_SCOPE_SYSTEM", "__HG_THREAD_SCOPE_SYSTEM")
    if version is not None and version >= (2, 2, 2):
        expected = expected.replace("__nv_erff", "__hg_erff")
    if version is not None and version >= (2, 3, 0):
        # Root-level include only.
        expected = expected.replace("#include <vector_types.h>",
                                    "#include <hggc_vector_types.h>")
    return expected


def _sdk222_convert(sp, tmp, source, **version):
    path = os.path.join(tmp, "sdk222_direct.cu")
    with open(path, "w") as fh:
        fh.write(source)
    result = sp.preprocessor(
        output_directory=tmp, filepath=path, all_files=[], stats={},
        clean_ctx=None, show_progress=False, project_directory=tmp, **version,
    )
    if result.status != "ok":
        raise RuntimeError("SDK 2.2.2 preprocessor status: " + str(result.status))
    with open(result.ppuified_path) as fh:
        return fh.read()


def test_sdk222_erf_direct(tmp):
    from sailify.cuda_to_ppu_mappings import PPU_SDK_2_2_2_IDENTIFIER_MAP
    import sailify.sailify_python as sp

    failures = []
    if dict(PPU_SDK_2_2_2_IDENTIFIER_MAP) != _SDK222_ERF_MAP:
        failures.append("SDK 2.2.2 erf mapping must contain exactly the ten names")
    calls = " ".join(name + "(x);" for name in _SDK222_ERF_MAP) + "\n"
    untouched = " ".join("prefix" + n + " " + n + "_suffix " + n + "2"
                         for n in (*_SDK222_ERF_MAP, "__NV_THREAD_SCOPE_SYSTEM")) + "\n"
    untouched += "__nv_sqrtf(x); __nv_fmaf(x, y, z); "
    untouched += " ".join(n[5:] + "(x);" for n in _SDK222_ERF_MAP) + "\n"
    source = _SDK_VERSIONED_SOURCE + calls + untouched
    options_list = [{"ppu_sdk_version": v} for v in _SDK_VERSIONS + _SDK_SWITCH_VERSIONS]
    # Omission after an enabled conversion must also leave every conditional group off.
    for options in options_list + [{}]:
        version = options.get("ppu_sdk_version")
        enabled = version is not None and version >= (2, 2, 2)
        expected = _sdk_version_expected(version)
        expected += (calls.replace("__nv_", "__hg_") if enabled else calls) + untouched
        with patch.object(sp, "detect_ppu_sdk_version", return_value=(2, 3, 0)) as detect:
            got = _sdk222_convert(sp, tmp, source, **options)
            again = _sdk222_convert(sp, tmp, got, **options)
        label = "options=%r" % options
        if got != expected or again != got:
            failures.append(label + ": versioned names/includes/boundaries/idempotence mismatch")
        if detect.called:
            failures.append(label + ": direct preprocessor called version detector")
    return failures


def test_pccl23_api_mappings(tmp):
    import sailify.sailify_python as sp

    failures = []
    source = (
        "#include <nccl_device.h>\n"
        "#include <nccl_device/core.h>\n"
        "#include \"mynccl_device/helper.h\"\n"
        "ncclComm* comm;\n"
        "ncclComm_t comm_t;\n"
        "ncclCommRevoke(comm, NCCL_REVOKE_DEFAULT);\n"
        "ncclCommGrow(comm, n, &id, rank, &newcomm, &cfg);\n"
        "ncclCommGetUniqueId(comm, &id);\n"
        "ncclCommSuspend(comm, NCCL_SUSPEND_MEM);\n"
        "ncclCommResume(comm);\n"
        "ncclCommMemStats(comm, ncclStatGpuMemSuspend, &v);\n"
        "ncclPutSignal(buf, count, ncclFloat32, peer, win, off, 0, 0, 0, comm, stream);\n"
        "ncclSignal(peer, 0, 0, 0, comm, stream);\n"
        "ncclWaitSignal(1, &desc, comm, stream);\n"
        "ncclWaitSignalDesc_t desc;\n"
        "ncclWinGetUserPtr(comm, win, &ptr);\n"
        "ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;\n"
        "ncclDevCommCreate(comm, &reqs, &devcomm);\n"
        "ncclDevCommDestroy(comm, &devcomm);\n"
        "ncclLsaBarrierSession<ncclCoopCta> bar{coop, devcomm, "
        "ncclTeamLsa(devcomm), devcomm.lsaBarrier, blockIdx.x};\n"
        "bar.sync(coop, cuda::memory_order_acquire);\n"
        "ncclLsaReduceSum(coop, win, 0, 0, cols, devcomm);\n"
        "ncclMultimemReduceSum(coop, win, 0, 0, cols, devcomm.lsaMultimem);\n"
        "ncclGetLsaPointer(win, 0, &p);\n"
        "ncclGetPeerDevicePointer(win, 0, peer, &p);\n"
        "ncclGetLsaMultimemDevicePointer(win, 0, &p);\n"
        "NCCL_WIN_REQUIRED_ALIGNMENT; NCCL_WIN_STRICT_ORDERING; NCCL_SUFFIX;\n"
        "ncclCommMemStat_t stat = ncclStatGpuMemPersist;\n"
        "ncclWindow_vidmem* raw;\n"
        "ncclWindow_t win;\n"
    )
    got23 = _sdk222_convert(sp, tmp, source, ppu_sdk_version=(2, 2, 2),
                            pccl_version=(2, 3, 0))
    again23 = _sdk222_convert(sp, tmp, got23, ppu_sdk_version=(2, 2, 2),
                              pccl_version=(2, 3, 0))
    if got23 != again23:
        failures.append("PCCL 2.3 mappings are not idempotent")
    wanted = [
        "#include <pccl_device.h>",
        "#include <pccl_device/core.h>",
        "pcclComm* comm;",
        "pcclComm_t comm_t;",
        "pcclCommRevoke(comm, PCCL_REVOKE_DEFAULT);",
        "pcclCommGrow(", "pcclCommGetUniqueId(",
        "pcclCommSuspend(comm, PCCL_SUSPEND_MEM);",
        "pcclCommResume(comm);",
        "pcclCommMemStats(comm, pcclStatGpuMemSuspend, &v);",
        "pcclPutSignal(buf, count, pcclFloat32, peer, win, off, 0, 0, 0, comm, stream);",
        "pcclSignal(peer, 0, 0, 0, comm, stream);",
        "pcclWaitSignal(1, &desc, comm, stream);",
        "pcclWaitSignalDesc_t desc;",
        "pcclWinGetUserPtr(comm, win, &ptr);",
        "pcclDevCommRequirements reqs = PCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;",
        "pcclDevCommCreate(comm, &reqs, &devcomm);",
        "pcclDevCommDestroy(comm, &devcomm);",
        "pcclLsaBarrierSession<pcclCoopCta> bar{coop, devcomm, "
        "pcclTeamLsa(devcomm), devcomm.lsaBarrier, blockIdx.x};",
        "bar.sync(coop, hggc::memory_order_acquire);",
        "pcclLsaReduceSum(coop, win, 0, 0, cols, devcomm);",
        "pcclMultimemReduceSum(coop, win, 0, 0, cols, devcomm.lsaMultimem);",
        "pcclGetLsaPointer(win, 0, &p);",
        "pcclGetPeerDevicePointer(win, 0, peer, &p);",
        "pcclGetLsaMultimemDevicePointer(win, 0, &p);",
        "PCCL_WIN_REQUIRED_ALIGNMENT; PCCL_WIN_STRICT_ORDERING; PCCL_SUFFIX;",
        "pcclCommMemStat_t stat = pcclStatGpuMemPersist;",
        "pcclWindow_vidmem* raw;",
        "pcclWindow_t win;",
    ]
    for needle in wanted:
        if needle not in got23:
            failures.append("PCCL 2.3 output missing: " + needle)
    if "#include \"mynccl_device/helper.h\"" not in got23:
        failures.append("nccl_device/ prefix rewrite broke a project include")

    # PCCL mappings follow the PCCL version independently of the SDK version.
    got22 = _sdk222_convert(sp, tmp, source, ppu_sdk_version=(2, 3, 0),
                            pccl_version=(2, 2, 2))
    for needle in ("#include <nccl_device.h>", "ncclCommRevoke(",
                   "ncclDevCommCreate(",
                   "NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER",
                   "ncclWindow_vidmem* raw;",
                   "hggc::memory_order_acquire);"):
        if needle not in got22:
            failures.append("SDK 2.3 / PCCL 2.2 output missing: " + needle)
    for needle in ("#include <pccl_device.h>", "pcclCommRevoke(",
                   "pcclDevCommCreate("):
        if needle in got22:
            failures.append("PCCL 2.3 mapping leaked into PCCL 2.2 output: " + needle)

    with patch.object(
        sp, "detect_pccl_version",
        side_effect=AssertionError("direct preprocessor called PCCL detector"),
    ):
        got_no_pccl = _sdk222_convert(sp, tmp, source, ppu_sdk_version=(2, 3, 0))
    for needle in ("#include <pccl_device.h>", "pcclCommRevoke(",
                   "pcclDevCommCreate("):
        if needle in got_no_pccl:
            failures.append("PCCL 2.3 mapping leaked without PCCL version: " + needle)
    return failures


def test_conditional_identifier_include_mask(tmp):
    from sailify.cuda_to_ppu_mappings import PPU_SDK_2_2_IDENTIFIER_MAP
    import sailify.sailify_python as sp

    protected = (
        '#include "__nv_erf.h"\n#include <__nv_erff.h>\n'
        '#include_next "__nv_erfc.h"\n#include_next <__nv_erfcf.h>\n'
        ' \t# include "__nv_erfinv.h"\n'
        '# include_next <__nv_erfinvf.h>\n'
        '#include"detail/__nv_erfcinv.h"\n'
        '#include_next<detail/__nv_erfcinvf.h>\n'
        '#include "detail//__nv_erfcx.h"\n'
        '#include <detail/__nv_erfcxf.h>\n'
        "'__nv_erff'; '\\''; // __nv_erfc(x)\n/* __nv_erfinv(x) */\n"
    )
    mapped = (
        'const char* normal = "__nv_erff(x)";\n'
        'const char* raw = R"tag(\n#include "__nv_erfcf.h"\n__nv_erfcf(x))tag";\n'
        '#define APPLY(x) \\\n (__nv_erfinvf(x) + cudaMalloc(&p, n))\n'
        '__nv_erf(x);\n'
    )
    for name in PPU_SDK_2_2_IDENTIFIER_MAP:
        protected += '#include "%s.h"\n# include_next<detail/%s.h>\n' % (name, name)
    protected += "'__NV_THREAD_SCOPE_THREAD'; // __NV_THREAD_SCOPE_BLOCK\n"
    protected += "/* __NV_THREAD_SCOPE_CLUSTER */\n"
    mapped += 'const char* scope = "__NV_THREAD_SCOPE_SYSTEM";\n'
    mapped += '#define SCOPE __NV_THREAD_SCOPE_DEVICE\n'
    failures = []
    for version in _SDK_VERSIONS:
        expected = mapped.replace("cudaMalloc", "hggcMalloc")
        if version is not None and version >= (2, 2, 0):
            expected = expected.replace("__NV_THREAD_SCOPE_", "__HG_THREAD_SCOPE_")
        if version is not None and version >= (2, 2, 2):
            expected = expected.replace("__nv_", "__hg_")
        got = _sdk222_convert(sp, tmp, protected + mapped, ppu_sdk_version=version)
        if got != protected + expected:
            failures.append("SDK %r: conditional include/comment/char shielding or string/macro mapping mismatch" %
                            (version,))
    return failures


def test_sdk222_erf_entry_points(tmp):
    import sailify.sailify_python as sp

    failures = []
    calls = " ".join(n + "(x);" for n in _SDK222_ERF_MAP) + "\n"
    body = _SDK_VERSIONED_SOURCE + calls
    for route in ("project", "extra_files", "recursive", "explicit_project"):
        for idx, version in enumerate(_SDK_VERSIONS):
            root = os.path.join(tmp, "sdk222_%s_%d" % (route, idx))
            os.makedirs(root, exist_ok=True)
            kernel, header = [os.path.join(root, n) for n in ("kernel.cu", "detail.cuh")]
            sources = {kernel: '#include "detail.cuh"\n' + body, header: body}
            for path, text in sources.items():
                with open(path, "w") as fh:
                    fh.write(text)
            enabled = version is not None and version >= (2, 2, 2)
            explicit = route == "explicit_project" and version is not None
            detected = ((2, 1, 5) if enabled else (2, 3, 0)) if explicit else version
            with patch.object(sp, "detect_ppu_sdk_version", return_value=detected) as detect:
                if route in ("project", "explicit_project"):
                    options = {"ppu_sdk_version": version} if route == "explicit_project" else {}
                    results = sp.sailify(root, install_ppu_compat=False, **options)
                elif route == "extra_files":
                    results = sp.sailify_extra_files(root, [kernel, header], install_ppu_compat=False)
                else:
                    results = sp.sailify_extra_files_recursive(root, [kernel], install_ppu_compat=False)
            if detect.called == explicit:
                failures.append("%s version=%r: detection did not respect explicit/default version" %
                                (route, version))
            expected_body = _sdk_version_expected(version)
            expected_body += calls.replace("__nv_", "__hg_") if enabled else calls
            for path, text in sources.items():
                label = "%s version=%r %s" % (route, version, os.path.basename(path))
                if path not in results or results[path].status != "ok":
                    failures.append(label + ": missing/failed conversion (including header closure)")
                    continue
                with open(results[path].ppuified_path) as fh:
                    got = fh.read()
                expected = text.replace(body, expected_body)
                if got != expected:
                    failures.append(label + ": selected SDK version not respected")
    return failures


_SDK23_RENAME_CASES = [
    ("#include <channel_descriptor.h>", "#include <hggc_channel_descriptor.h>"),
    ("#include <driver_functions.h>", "#include <hggc_driver_functions.h>"),
    ("#include <driver_types.h>", "#include <hggc_driver_types.h>"),
    ("#include <host_defines.h>", "#include <hggc_host_defines.h>"),
    ("#include <vector_functions.h>", "#include <hggc_vector_functions.h>"),
    ("#include <vector_functions.hpp>", "#include <hggc_vector_functions.hpp>"),
    ("#include <vector_types.h>", "#include <hggc_vector_types.h>"),
    ('#include "texture_types.h"', '#include "hggc_texture_types.h"'),
    ('#include <cuda_texture_types.h>', '#include <hggc_texture_types.hpp>'),
    ('#include <cuda_channel_descriptor.h>', '#include <hggc_channel_descriptor.h>'),
    ('#include <cuda_vector_types.h>', '#include <hggc_vector_types.h>'),
    ('#include <cuda_surface_types.h>', '#include <hggc_surface_types.h>'),
    # Root-header renames stay root-level.
    ('#include "sub/vector_types.h"', '#include "sub/vector_types.h"'),
    ('#include "myproject/sanitizer.h"', '#include "myproject/sanitizer.h"'),
    ("#include <cuda_runtime.h>", "#include <hggc_runtime.h>"),
    ("#include<vector_types.h>", "#include<hggc_vector_types.h>"),
    ('#include"host_defines.h"', '#include"hggc_host_defines.h"'),
    ("# include <vector_types.h>", "# include <hggc_vector_types.h>"),
    ("#include_next <vector_types.h>", "#include_next <hggc_vector_types.h>"),
    ('#include_next "cuda_runtime.h"', '#include_next "hggc_runtime.h"'),
]


def test_sdk23_include_version_matrix():
    import sailify.sailify_python as sp

    failures = []
    versions = _SDK_VERSIONS + ((2, 2, 9), (2, 3, 1)) + _SDK_SWITCH_VERSIONS
    with patch.object(sp, "detect_ppu_sdk_version", return_value=(2, 3, 0)) as detect:
        for version in versions:
            for src, renamed in _SDK23_RENAME_CASES:
                expected = (renamed if version is not None and version >= (2, 3, 0)
                            else src.replace("cuda_runtime.h", "hggc_runtime.h"))
                got = sp._rewrite_include_directives(src, ppu_sdk_version=version)
                if got != expected:
                    failures.append("SDK %r include %r -> %r, expected %r" %
                                    (version, src, got, expected))
        for src, _ in _SDK23_RENAME_CASES:
            if sp._rewrite_include_directives(src) != src.replace("cuda_runtime.h", "hggc_runtime.h"):
                failures.append("omitted SDK version activated conditional include rename: " + src)
        if detect.called:
            failures.append("include rewrite helper called version detector")
    return failures


_SDK23_SAIL_INCLUDE_CASES = [
    ("#include <thrust/copy.h>", "#include <sail/thrust/copy.h>"),
    ("#include <thrust/system/cuda/execution_policy.h>",
     "#include <sail/thrust/system/hggc/execution_policy.h>"),
    ("#include <cub/cub.cuh>", "#include <sail/cub/cub.cuh>"),
    ("#include <cooperative_groups.h>", "#include <sail/cooperative_groups.h>"),
    ('#include "cooperative_groups.h"', '#include "sail/cooperative_groups.h"'),
    ("#include<cooperative_groups.h>", "#include<sail/cooperative_groups.h>"),
    ("#include <cooperative_groups/cooperative_groups.h>",
     "#include <sail/cooperative_groups/cooperative_groups.h>"),
    ("#include <cooperative_groups/memory_pool.h>",
     "#include <sail/cooperative_groups/memory_pool.h>"),
    ("#if __has_include(<cooperative_groups.h>)",
     "#if __has_include(<sail/cooperative_groups.h>)"),
    ("#include <sanitizer.h>", "#include <hggc_sanitizer.h>"),
    ("#include <sanitizer_result.h>", "#include <hggc_sanitizer_result.h>"),
    ("#include <sanitizer_callbacks.h>", "#include <hggc_sanitizer_callbacks.h>"),
    ("#include <surface_types.h>", "#include <hggc_surface_types.h>"),
    ('#include "thrust/device_ptr.h"', '#include "sail/thrust/device_ptr.h"'),
    # Unrelated paths that merely contain the markers stay untouched.
    ('#include "mydir/thrust/helper.h"', '#include "mydir/thrust/helper.h"'),
    ("#include <thrustxyz/foo.h>", "#include <thrustxyz/foo.h>"),
    ('#include "cooperative_groups.config.h"', '#include "cooperative_groups.config.h"'),
    ('#include "SANITIZER_CBID_helpers.h"', '#include "SANITIZER_CBID_helpers.h"'),
    # Directives in comments stay as-is; string bodies are rewritten.
    ("/*\n#include <thrust/copy.h>\n*/", "/*\n#include <thrust/copy.h>\n*/"),
    ("/*\n#include \"thrust/copy.h\"\n*/", "/*\n#include \"thrust/copy.h\"\n*/"),
    ('const char* s = R"x(\n#include <cub/cub.cuh>\n)x";',
     'const char* s = R"x(\n#include <sail/cub/cub.cuh>\n)x";'),
    # A path starting with the mask marker char is still a real path.
    ("#include <x/cuda_runtime.h>", "#include <x/hggc_runtime.h>"),
    ("/*\n#include <x/cuda_runtime.h>\n*/", "/*\n#include <x/cuda_runtime.h>\n*/"),
]

_SDK23_SAIL_SOURCE = (
    "#include <thrust/copy.h>\n"
    "#include <cub/cub.cuh>\n"
    "#include <cooperative_groups.h>\n"
    "#include <cuda_bf16.h>\n"
    "#include <sanitizer_result.h>\n"
    "using namespace thrust;\n"
    "namespace cg = cooperative_groups;\n"
    "namespace cub = hipcub;\n"
    "namespace cub2 = cub;\n"
    "int thrust = 1;\n"
    "thrust::device_vector<int> v;\n"
    "cub::DeviceRadixSort::SortKeys(d_temp, sz, k_in, k_out, n);\n"
    "::cub::DoubleBuffer<int> db(k_in, k_out);\n"
    "foo::cub::x m;\n"
    "foo ::cub::y spaced;\n"
    "foo<T>::cub::z tmpl;\n"
    "return ::cub::reduce(a, b);\n"
    "const ::thrust::device_vector<int>& cv;\n"
    "if (ok) ::cub::run();\n"
    "auto af() -> ::thrust::device_vector<int>;\n"
    "decltype(x)::cub::w dn;\n"
    "foo:: cub::X sp;\n"
    "sail:: thrust::device_vector<int> sv;\n"
    "namespace cg2 = :: cooperative_groups;\n"
    "x = :: cub::y;\n"
    "int n = ::thrust;\n"
    "namespace alias2 = ::cub;\n"
    "using namespace ::cooperative_groups;\n"
    "return /* explanation */thrust::reduce(a, b);\n"
    "y = x / thrust::reduce(a, b);\n"
    "int ik = SANITIZER_INSTRUCTION_CUDA_BARRIER;\n"
    "int ika = SANITIZER_INSTRUCTION_CUDA_BARRIER_ATTEMPT;\n"
    "SanitizerCallbackCudaBarrier cbf;\n"
    "Sanitizer_CudaBarrierInstructionKind bk;\n"
    "#define CBID(domain, name) SANITIZER_CBID_##domain##_API_##name\n"
    "float f = __bfloat162float(bf);\n"
    "__mbarrier_init(&mbar, 1);\n"
    "__pipeline_commit();\n"
    "sanitizerSubscribe(&sub, &cb, 0);\n"
    "sanitizerGetCudaBarrierCount(NULL);\n"
    "SanitizerResult r = SANITIZER_SUCCESS;\n"
    "int cb = SANITIZER_CBID_DRIVER_API_cuLaunchKernel;\n"
    "int px = SANITIZER_CBID_DRIVER_API_cuCompilePtx;\n"
    "int ra = SANITIZER_CBID_RUNTIME_API_cudaMemcpyAsync;\n"
    "SANITIZER_CBID_DRIVER_API cbt;\n"
    "using namespace::thrust;\n"
    "int gm() { return::cub::min(1, 2); }\n"
    "void hm() { if (f(\")\")) ::cub::run(); }\n"
    "int am = SANITIZER_INSTRUCTION_DEVICE_ALIGNED_MALLOC;\n"
    "SanitizerResult ro = SANITIZER_ERROR_MAX_LIMIT_REACHED;\n"
    "Sanitizer_FunctionLoadedStatus fs = SANITIZER_FUNCTION_NOT_LOADED;\n"
    "int mf = SANITIZER_MEMORY_DEVICE_FLAG_READ;\n"
    "Sanitizer_CacheControlInstructionKind cc = SANITIZER_CACHE_CONTROL_L1_PREFETCH;\n"
    "int wf = SANITIZER_WARPGROUP_MMA_ASYNC_FLAG_COMMIT_GROUP;\n"
    "Sanitizer_CallbackDomain dom = SANITIZER_CB_DOMAIN_LAUNCH;\n"
    "mtgp32_init_by_str(s, p, k);\n"
    "case 1:thrust::fill(v, 0);\n"
    "x = c ? a :thrust::min(a, b);\n"
    "#error this can't happen\n"
    "#include <sanitizer_callbacks.h>\n"
    "int dk = 1'000;\n"
    "int ap_v = THRUST_VERSION + CUB_VERSION + THRUST_CPP_DIALECT + CUB_CPP_DIALECT;\n"
    "CUB_NAMESPACE_BEGIN\nstruct ap_pod { int v; };\nCUB_NAMESPACE_END\n"
    "void ap_dbg() { CubDebug(\"d\"); CubDebugExit(); _CubLog(\"l\"); }\n"
    "int ap_cf = CUB_DEBUG_LOG + CUB_DEBUG_SYNC + CUB_DEBUG_ALL + CUB_STDERR"
    " + CUB_RDC_ENABLED + CUB_RUNTIME_FUNCTION;\n"
    "int ap_tf = THRUST_HOST_FUNCTION + THRUST_DEVICE_FUNCTION"
    " + THRUST_RUNTIME_FUNCTION + THRUST_FUNCTION"
    " + THRUST_PREVENT_MACRO_SUBSTITUTION + THRUST_DEBUG_SYNC_FLAG"
    " + THRUST_RDC_ENABLED;\n"
    "#ifdef THRUST_WRAPPED_NAMESPACE\nint ap_w1 = THRUST_CUB_WRAPPED_NAMESPACE;\n#endif\n"
    "#ifdef CUB_WRAPPED_NAMESPACE\nint ap_w2 = CUB_WRAPPED_NAMESPACE;\n#endif\n"
    "const char* ap_sys = __THRUST_HOST_SYSTEM_ROOT __THRUST_DEVICE_SYSTEM_ROOT"
    " __THRUST_HOST_SYSTEM_NAMESPACE __THRUST_DEVICE_SYSTEM_NAMESPACE;\n"
    "using ap_tq = THRUST_NS_QUALIFIER device_vector;\n"
    "using ap_cq = CUB_NS_QUALIFIER Min;\n"
    "SanitizerCallbackBulkCopyGlobalToShared ap_cb1 = nullptr;\n"
    "SanitizerCallbackBulkCopySharedToGlobal ap_cb2 = nullptr;\n"
    "__device__ ::thrust::pair<int,int> ap_es1();\n"
    "__shared__ ::cub::BlockReduce<float,128>::TempStorage ap_es2;\n"
    "#include <stdio.h>\n"
    "::thrust::device_vector<int> ap_db1;\n"
    "#ifdef USE_THRUST\n::cub::run ap_db2();\n#endif\n"
    "void ap_cast() { (void)::cub::run(); return (void)::thrust::y(); }\n"
    "int ap_sep = 1'000; ::thrust::sort(a, b);\n"
    "__device__ __forceinline__ ::cub::KeyValuePair<int,float> ap_fl();\n"
    "thread_local ::thrust::device_vector<int> ap_tl;\n"
    "p->cub::run();\n"
    "auto ap_tr = [](int x) -> thrust::tuple<int, int> { return {}; };\n"
    "auto ap_tr2() -> ::cub::X;\n"
    "auto ap_tr3() noexcept -> cub::X;\n"
    "auto ap_tr4 = [](int x) mutable -> thrust::tuple<int, int> { x++; return {}; };\n"
    "auto ap_tr5() const & -> cub::X;\n"
    "auto ap_tr6 = [](int x) \\\n -> cub::X { return {}; };\n"
    "#define AP_TR7 [](int x) \\\n -> thrust::tuple<int, int> { return {}; }\n"
    'const char* ap_eq = "\\""; // ap note\n'
    "::thrust::device_vector<int> ap_eqv;\n"
    "decltype /* note */ (obj)::cub::X ap_dj1;\n"
    "decltype // note\n(obj)::cub::X ap_dj2;\n"
    "// ap disabled \\\nthrust::sort(ap_a, ap_b);\n"
    "#define ap_VEC ::thrust::device_vector<float>\n"
    "const char* ap_q = '\"'; // ap note\n"
    "::thrust::device_vector<int> ap_qv;\n"
    "// ap trailing \" quote\n"
    "::thrust::device_vector<int> ap_uv;\n"
    "// ap disabled \\\nstill ap comment\n"
    "::thrust::device_vector<int> ap_sv;\n"
    "p. cub::run();\n"
    "p . /* base */ cub::run();\n"
    "/* comment: thrust::foo __bfloat162float sanitizerSubscribe */\n"
)

_SDK23_SAIL_EXPECTED = (
    "#include <sail/thrust/copy.h>\n"
    "#include <sail/cub/cub.cuh>\n"
    "#include <sail/cooperative_groups.h>\n"
    "#include <hggc_bf16.h>\n"
    "#include <hggc_sanitizer_result.h>\n"
    "using namespace sail::thrust;\n"
    "namespace cg = sail::cooperative_groups;\n"
    "namespace cub = hipcub;\n"
    "namespace cub2 = sail::cub;\n"
    "int thrust = 1;\n"
    "sail::thrust::device_vector<int> v;\n"
    "sail::cub::DeviceRadixSort::SortKeys(d_temp, sz, k_in, k_out, n);\n"
    "::sail::cub::DoubleBuffer<int> db(k_in, k_out);\n"
    "foo::cub::x m;\n"
    "foo ::cub::y spaced;\n"
    "foo<T>::cub::z tmpl;\n"
    "return ::sail::cub::reduce(a, b);\n"
    "const ::sail::thrust::device_vector<int>& cv;\n"
    "if (ok) ::sail::cub::run();\n"
    "auto af() -> ::sail::thrust::device_vector<int>;\n"
    "decltype(x)::cub::w dn;\n"
    "foo:: cub::X sp;\n"
    "sail:: thrust::device_vector<int> sv;\n"
    "namespace cg2 = :: sail::cooperative_groups;\n"
    "x = :: sail::cub::y;\n"
    "int n = ::thrust;\n"
    "namespace alias2 = ::sail::cub;\n"
    "using namespace ::sail::cooperative_groups;\n"
    "return /* explanation */sail::thrust::reduce(a, b);\n"
    "y = x / sail::thrust::reduce(a, b);\n"
    "int ik = SANITIZER_HGGC_INSTRUCTION_HGGC_BARRIER;\n"
    "int ika = SANITIZER_HGGC_INSTRUCTION_HGGC_BARRIER_ATTEMPT;\n"
    "SanitizerHggcCallbackHggcBarrier cbf;\n"
    "SanitizerHggc_HggcBarrierInstructionKind bk;\n"
    "#define CBID(domain, name) SANITIZER_HGGC_CBID_##domain##_API_##name\n"
    "float f = __hg_bfloat162float(bf);\n"
    "__hggc_mbarrier_init(&mbar, 1);\n"
    "__hggc_pipeline_commit();\n"
    "sanitizerHggcSubscribe(&sub, &cb, 0);\n"
    "sanitizerHggcGetBarrierCount(NULL);\n"
    "SanitizerHggcResult r = SANITIZER_HGGC_SUCCESS;\n"
    "int cb = SANITIZER_HGGC_CBID_DRIVER_API_hgLaunchKernel;\n"
    "int px = SANITIZER_HGGC_CBID_DRIVER_API_hgCompileTix;\n"
    "int ra = SANITIZER_HGGC_CBID_RUNTIME_API_hggcMemcpyAsync;\n"
    "SanitizerHggcCbidDriverApi cbt;\n"
    "using namespace::sail::thrust;\n"
    "int gm() { return::sail::cub::min(1, 2); }\n"
    "void hm() { if (f(\")\")) ::sail::cub::run(); }\n"
    "int am = SANITIZER_HGGC_INSTRUCTION_DEV_ALIGN_ALLOC;\n"
    "SanitizerHggcResult ro = SANITIZER_HGGC_ERROR_LIMIT_EXCEEDED;\n"
    "SanitizerHggc_FunctionLoadedStatus fs = SANITIZER_HGGC_FUNC_UNLOADED;\n"
    "int mf = SANITIZER_HGGC_DEV_MEMORY_FLAG_READ;\n"
    "SanitizerHggc_CacheControlInstructionKind cc = SANITIZER_HGGC_CACHE_OP_L1_HINT;\n"
    "int wf = SANITIZER_HGGC_WGMMA_ASYNC_FLAG_GROUP_BOUNDARY;\n"
    "SanitizerHggc_CallbackDomain dom = SANITIZER_HGGC_CB_DOMAIN_LAUNCH;\n"
    "acrand_mtgp32_init_by_str(s, p, k);\n"
    "case 1:sail::thrust::fill(v, 0);\n"
    "x = c ? a :sail::thrust::min(a, b);\n"
    "#error this can't happen\n"
    "#include <hggc_sanitizer_callbacks.h>\n"
    "int dk = 1'000;\n"
    "int ap_v = SAIL_THRUST_VERSION + SAIL_CUB_VERSION"
    " + SAIL_THRUST_CPP_DIALECT + SAIL_CUB_CPP_DIALECT;\n"
    "SAIL_CUB_NAMESPACE_BEGIN\nstruct ap_pod { int v; };\nSAIL_CUB_NAMESPACE_END\n"
    "void ap_dbg() { SAIL_CUB_DEBUG(\"d\"); SAIL_CUB_DEBUG_EXIT();"
    " SAIL_CUB_LOG(\"l\"); }\n"
    "int ap_cf = SAIL_CUB_DEBUG_LOG + SAIL_CUB_DEBUG_SYNC + SAIL_CUB_DEBUG_ALL"
    " + SAIL_CUB_STDERR + SAIL_CUB_RDC_ENABLED + SAIL_CUB_RUNTIME_FUNCTION;\n"
    "int ap_tf = SAIL_THRUST_HOST_FUNCTION + SAIL_THRUST_DEVICE_FUNCTION"
    " + SAIL_THRUST_RUNTIME_FUNCTION + SAIL_THRUST_FUNCTION"
    " + SAIL_THRUST_PREVENT_MACRO_SUBSTITUTION"
    " + SAIL_THRUST_DEBUG_SYNC_FLAG + SAIL_THRUST_RDC_ENABLED;\n"
    "#ifdef SAIL_THRUST_WRAPPED_NAMESPACE\nint ap_w1 = SAIL_THRUST_CUB_WRAPPED_NAMESPACE;\n#endif\n"
    "#ifdef SAIL_CUB_WRAPPED_NAMESPACE\nint ap_w2 = SAIL_CUB_WRAPPED_NAMESPACE;\n#endif\n"
    "const char* ap_sys = __SAIL_THRUST_HOST_SYSTEM_ROOT"
    " __SAIL_THRUST_DEVICE_SYSTEM_ROOT __SAIL_THRUST_HOST_SYSTEM_NAMESPACE"
    " __SAIL_THRUST_DEVICE_SYSTEM_NAMESPACE;\n"
    "using ap_tq = SAIL_THRUST_NS_QUALIFIER device_vector;\n"
    "using ap_cq = SAIL_CUB_NS_QUALIFIER Min;\n"
    "SanitizerHggcCallbackBulkCopyGlobalToShared ap_cb1 = nullptr;\n"
    "SanitizerHggcCallbackBulkCopySharedToGlobal ap_cb2 = nullptr;\n"
    "__device__ ::sail::thrust::pair<int,int> ap_es1();\n"
    "__shared__ ::sail::cub::BlockReduce<float,128>::TempStorage ap_es2;\n"
    "#include <stdio.h>\n"
    "::sail::thrust::device_vector<int> ap_db1;\n"
    "#ifdef USE_THRUST\n::sail::cub::run ap_db2();\n#endif\n"
    "void ap_cast() { (void)::sail::cub::run();"
    " return (void)::sail::thrust::y(); }\n"
    "int ap_sep = 1'000; ::sail::thrust::sort(a, b);\n"
    "__device__ __forceinline__ ::sail::cub::KeyValuePair<int,float> ap_fl();\n"
    "thread_local ::sail::thrust::device_vector<int> ap_tl;\n"
    "p->cub::run();\n"
    "auto ap_tr = [](int x) -> sail::thrust::tuple<int, int> { return {}; };\n"
    "auto ap_tr2() -> ::sail::cub::X;\n"
    "auto ap_tr3() noexcept -> sail::cub::X;\n"
    "auto ap_tr4 = [](int x) mutable -> sail::thrust::tuple<int, int> { x++; return {}; };\n"
    "auto ap_tr5() const & -> sail::cub::X;\n"
    "auto ap_tr6 = [](int x) \\\n -> sail::cub::X { return {}; };\n"
    "#define AP_TR7 [](int x) \\\n -> sail::thrust::tuple<int, int> { return {}; }\n"
    'const char* ap_eq = "\\""; // ap note\n'
    "::sail::thrust::device_vector<int> ap_eqv;\n"
    "decltype /* note */ (obj)::cub::X ap_dj1;\n"
    "decltype // note\n(obj)::cub::X ap_dj2;\n"
    "// ap disabled \\\nthrust::sort(ap_a, ap_b);\n"
    "#define ap_VEC ::sail::thrust::device_vector<float>\n"
    "const char* ap_q = '\"'; // ap note\n"
    "::sail::thrust::device_vector<int> ap_qv;\n"
    "// ap trailing \" quote\n"
    "::sail::thrust::device_vector<int> ap_uv;\n"
    "// ap disabled \\\nstill ap comment\n"
    "::sail::thrust::device_vector<int> ap_sv;\n"
    "p. cub::run();\n"
    "p . /* base */ cub::run();\n"
    "/* comment: thrust::foo __bfloat162float sanitizerSubscribe */\n"
)


def test_sdk23_sail_migration(tmp):
    import sailify.sailify_python as sp

    failures = []
    with patch.object(sp, "detect_ppu_sdk_version", return_value=(2, 3, 0)) as detect:
        for src, expected in _SDK23_SAIL_INCLUDE_CASES:
            got = sp._rewrite_include_directives(src, ppu_sdk_version=(2, 3, 0))
            if got != expected:
                failures.append("SDK 2.3 include %r -> %r, expected %r" % (src, got, expected))

        for version in _SDK_VERSIONS + ((2, 2, 9), (2, 3, 1)) + _SDK_SWITCH_VERSIONS:
            expected = _SDK23_SAIL_SOURCE.replace(
                "cuda_bf16.h", "hggc_bf16.h").replace(
                "sanitizerGetCudaBarrierCount", "sanitizerGetHggcBarrierCount").replace(
                "SANITIZER_INSTRUCTION_CUDA_BARRIER_ATTEMPT",
                "SANITIZER_INSTRUCTION_HGGC_BARRIER_ATTEMPT").replace(
                "SANITIZER_INSTRUCTION_CUDA_BARRIER",
                "SANITIZER_INSTRUCTION_HGGC_BARRIER").replace(
                "SanitizerCallbackCudaBarrier", "SanitizerCallbackHggcBarrier").replace(
                "Sanitizer_CudaBarrierInstructionKind",
                "Sanitizer_HggcBarrierInstructionKind")
            if version is not None and version >= (2, 3, 0):
                expected = _SDK23_SAIL_EXPECTED
            converted = _sdk222_convert(sp, tmp, _SDK23_SAIL_SOURCE,
                                        ppu_sdk_version=version)
            if converted != expected:
                failures.append("SDK %r conversion:\n%s\nexpected:\n%s" %
                                (version, converted, expected))

        # Idempotency: converting the converted output again is a no-op.
        converted = _sdk222_convert(sp, tmp, _SDK23_SAIL_SOURCE,
                                    ppu_sdk_version=(2, 3, 0))
        again = _sdk222_convert(sp, tmp, converted, ppu_sdk_version=(2, 3, 0))
        if again != converted:
            failures.append("SDK 2.3 conversion not idempotent:\n%s" % (again,))

        # An omitted version keeps the legacy behavior (no 2v3 renames).
        # The source has a spaced `sail::` negative case, so probe for
        # migrated forms rather than any "sail::".
        legacy = _sdk222_convert(sp, tmp, _SDK23_SAIL_SOURCE)
        if ("sail/" in legacy or "::sail::" in legacy or
                "namespace sail::" in legacy or "__hg_bfloat162float(" in legacy):
            failures.append("omitted SDK version activated 2v3 migrations")
        if "hggc_bf16.h" not in legacy:
            failures.append("base bf16 include mapping missing in legacy mode")

        if detect.called:
            failures.append("conversion helpers called version detector")
    return failures


# cuda_occupancy.h enum constants in CUDA spelling; HGGC_ from SDK 2.3 on.
_SDK23_OCCUPANCY_CONSTANTS = (
    "CACHE_PREFER_EQUAL CACHE_PREFER_L1 CACHE_PREFER_NONE CACHE_PREFER_SHARED "
    "FUNC_SHMEM_LIMIT_DEFAULT FUNC_SHMEM_LIMIT_OPTIN "
    "OCC_LIMIT_BARRIERS OCC_LIMIT_BLOCKS OCC_LIMIT_REGISTERS "
    "OCC_LIMIT_SHARED_MEMORY OCC_LIMIT_WARPS "
    "PARTITIONED_GC_NOT_SUPPORTED PARTITIONED_GC_OFF PARTITIONED_GC_ON "
    "PARTITIONED_GC_ON_STRICT PARTITIONED_GC_SUPPORTED "
    "SHAREDMEM_CARVEOUT_DEFAULT SHAREDMEM_CARVEOUT_HALF "
    "SHAREDMEM_CARVEOUT_MAX_L1 SHAREDMEM_CARVEOUT_MAX_SHARED"
).split()
_SDK23_OCCUPANCY_HELPERS = "__occDivideRoundUp __occMin __occRoundUp".split()
_SDK23_OCCUPANCY_SOURCE = (
    "#include <cuda_occupancy.h>\n"
    "cudaOccFuncAttributes attr;\n"
    "int a = CACHE_PREFER_SHARED + SHAREDMEM_CARVEOUT_MAX_SHARED;\n"
    "int b = PARTITIONED_GC_OFF + FUNC_SHMEM_LIMIT_DEFAULT;\n"
    "int c = CACHE_PREFER_NONE + CACHE_PREFER_L1 + CACHE_PREFER_EQUAL;\n"
    "int d = PARTITIONED_GC_ON + PARTITIONED_GC_ON_STRICT;\n"
    "int e = PARTITIONED_GC_NOT_SUPPORTED + PARTITIONED_GC_SUPPORTED;\n"
    "int f = FUNC_SHMEM_LIMIT_OPTIN + SHAREDMEM_CARVEOUT_DEFAULT;\n"
    "int g = SHAREDMEM_CARVEOUT_HALF + SHAREDMEM_CARVEOUT_MAX_L1;\n"
    "unsigned h = OCC_LIMIT_WARPS | OCC_LIMIT_REGISTERS | OCC_LIMIT_SHARED_MEMORY;\n"
    "unsigned i = OCC_LIMIT_BLOCKS | OCC_LIMIT_BARRIERS;\n"
    "int j = MY_CACHE_PREFER_NONE, k = CACHE_PREFER_NONE_2;\n"
    "cudaOccCacheConfig cc = (cudaOccCacheConfig)CACHE_PREFER_SHARED;\n"
    "cudaOccCarveoutConfig cv = (cudaOccCarveoutConfig)SHAREDMEM_CARVEOUT_MAX_SHARED;\n"
    "cudaOccFuncShmemConfig fs = (cudaOccFuncShmemConfig)FUNC_SHMEM_LIMIT_OPTIN;\n"
    "cudaOccPartitionedGCConfig pg = (cudaOccPartitionedGCConfig)PARTITIONED_GC_ON;\n"
    "cudaOccPartitionedGCSupport ps = (cudaOccPartitionedGCSupport)PARTITIONED_GC_SUPPORTED;\n"
    "cudaOccLimitingFactor lf = (cudaOccLimitingFactor)OCC_LIMIT_WARPS;\n"
    "int lf2 = cudaOccAvailableDynamicSMemPerBlock(p, a)\n"
    "    + cudaOccMaxPotentialOccupancyBlockSizeVariableSMem(p, a, b, c);\n"
    "int l = HGPTI_FUNC_SHMEM_LIMIT_DEFAULT;\n"
    "int m = HGGC_PARTITIONED_GC_OFF;\n"
    "cudaOccError_enum m1 = (cudaOccError_enum)0;\n"
    "cudaOccCacheConfig_enum m2 = (cudaOccCacheConfig_enum)0;\n"
    "cudaOccCarveoutConfig_enum m3 = (cudaOccCarveoutConfig_enum)0;\n"
    "cudaOccFuncShmemConfig_enum m4 = (cudaOccFuncShmemConfig_enum)0;\n"
    "cudaOccLimitingFactor_enum m5 = (cudaOccLimitingFactor_enum)0;\n"
    "cudaOccPartitionedGCConfig_enum m6 = (cudaOccPartitionedGCConfig_enum)0;\n"
    "cudaOccPartitionedGCSupport_enum m7 = (cudaOccPartitionedGCSupport_enum)0;\n"
    "int ver = __CUDA_OCC_MAJOR__ * 100 + __CUDA_OCC_MINOR__;\n"
    "int o = __occDivideRoundUp(a, b) + __occMin(a, b) + __occRoundUp(a, b);\n"
    "int p = my__occMin(1, 2), q = __occMinimum(1, 2);\n"
    "/* PARTITIONED_GC_OFF FUNC_SHMEM_LIMIT_DEFAULT */\n"
    "const char* s = \"PARTITIONED_GC_OFF\";\n"
)


def _sdk23_occupancy_expected(version):
    # Base mappings apply for every SDK; comments are left alone.
    renames = {"cuda_occupancy.h": "hggc_occupancy.h",
               "__CUDA_OCC_MAJOR__": "__HGGC_OCC_MAJOR__",
               "__CUDA_OCC_MINOR__": "__HGGC_OCC_MINOR__"}
    # Every cudaOcc* identifier has a plain hggcOcc* counterpart.
    for name in re.findall(r"\bcudaOcc\w+", _SDK23_OCCUPANCY_SOURCE):
        renames[name] = "hggc" + name[4:]
    if version is not None and version >= (2, 3, 0):
        renames.update({n: "HGGC_" + n for n in _SDK23_OCCUPANCY_CONSTANTS})
        renames.update({n: "__hgOcc" + n[len("__occ"):] for n in _SDK23_OCCUPANCY_HELPERS})
    expected = []
    for line in _SDK23_OCCUPANCY_SOURCE.splitlines(True):
        if "/*" in line:
            expected.append(line)  # comments stay as-is
            continue
        for old, new in renames.items():
            line = re.sub(r"\b%s\b" % old, new, line)
        expected.append(line)
    return "".join(expected)


def test_sdk23_occupancy_enum_renames(tmp):
    import sailify.cuda_to_ppu_mappings as mappings
    import sailify.sailify_python as sp

    failures = []
    with patch.object(sp, "detect_runtime_api_version") as detect:
        for version in (None, (2, 1, 5), (2, 2, 2), (2, 3, 0), (2, 3, 1)):
            expected = _sdk23_occupancy_expected(version)
            converted = _sdk222_convert(sp, tmp, _SDK23_OCCUPANCY_SOURCE,
                                        ppu_sdk_version=version)
            again = _sdk222_convert(sp, tmp, converted, ppu_sdk_version=version)
            if converted != expected:
                failures.append("SDK %r occupancy conversion:\n%s\nexpected:\n%s" %
                                (version, converted, expected))
            if again != converted:
                failures.append("SDK %r occupancy conversion not idempotent" % (version,))
        if detect.called:
            failures.append("occupancy conversion must not detect the runtime API version")

    # The enum tags and the version macros are plain base mappings.
    for name in ("cudaOccCacheConfig_enum", "cudaOccCarveoutConfig_enum",
                 "cudaOccError_enum", "cudaOccFuncShmemConfig_enum",
                 "cudaOccLimitingFactor_enum", "cudaOccPartitionedGCConfig_enum",
                 "cudaOccPartitionedGCSupport_enum"):
        if mappings.CUDA_IDENTIFIER_MAP.get(name) != "hggc" + name[4:]:
            failures.append("base mapping missing " + name)
    for name in ("__CUDA_OCC_MAJOR__", "__CUDA_OCC_MINOR__"):
        if mappings.CUDA_IDENTIFIER_MAP.get(name) != name.replace("CUDA", "HGGC"):
            failures.append("base mapping missing " + name)
    sdk23 = mappings.PPU_SDK_2_3_IDENTIFIER_MAP
    for name in _SDK23_OCCUPANCY_CONSTANTS:
        if sdk23.get(name) != "HGGC_" + name:
            failures.append("SDK 2.3 mapping missing " + name)
    for name in _SDK23_OCCUPANCY_HELPERS:
        if sdk23.get(name) != "__hgOcc" + name[len("__occ"):]:
            failures.append("SDK 2.3 mapping missing " + name)
    return failures


def test_include_next_conversion(tmp):
    import sailify.sailify_python as sp

    source = (
        '#include_next <cuda_runtime.h>\n'
        '# include_next "cuda_runtime.h"\n'
        '#include_next<vector_types.h>\n'
        '# include_next "sub/vector_types.h"\n'
        '#include_next "__nv_erff.h"\n'
    )
    failures = []
    for version in _SDK_VERSIONS + _SDK_SWITCH_VERSIONS:
        expected = source.replace("cuda_runtime.h", "hggc_runtime.h")
        if version is not None and version >= (2, 3, 0):
            # Root-level include only.
            expected = expected.replace("#include_next<vector_types.h>",
                                        "#include_next<hggc_vector_types.h>")
        rewritten = sp._rewrite_include_directives(source, ppu_sdk_version=version)
        converted = _sdk222_convert(sp, tmp, source, ppu_sdk_version=version)
        if rewritten != expected or converted != expected:
            failures.append("include_next SDK %r: rewrite=%r converted=%r" %
                            (version, rewritten, converted))
    return failures


def test_include_comment_splice_operands(tmp):
    from sailify.cuda_to_ppu_mappings import PPU_SDK_2_2_IDENTIFIER_MAP
    import sailify.sailify_python as sp

    # Keep the operand separate so only a *mapped* header may lose its splices.
    cases = []
    for directive in ("include", "include_next"):
        for opening, closing in (('"', '"'), ('<', '>')):
            prefix = ' /* lead */ #/* hash */' + directive + '/* operand */' + opening
            suffix = closing + ' /* trailing __nv_erff */\n'
            for header in ("__nv_erff.h", "detail/vector_types.h", "cuda_runtime.h"):
                cases.append((prefix, header, suffix))
            for name in PPU_SDK_2_2_IDENTIFIER_MAP:
                cases.append((prefix, "detail/" + name + ".h", suffix))
            for newline in ("\n", "\r\n"):
                splice = "\\" + newline
                prefix = ('\t#' + splice + ' /* hash */inc' + splice +
                          directive[3:] + ' /* before' + newline +
                          ' operand */' + splice + opening)
                suffix = closing + ' /* after */' + splice + newline
                for header in ("detail/__nv_erff." + splice + "h",
                               "detail/__nv_" + splice + "erff.h",
                               "__NV_THREAD_SCOPE_SYSTEM." + splice + "h",
                               "sub/vector_" + splice + "types.h",
                               "cuda_run" + splice + "time.h"):
                    cases.append((prefix, header, suffix))
                    probe = ('#if __has_inc' + splice + directive[3:] +
                             ' /* name */ (' + splice + ' /* operand */' + opening)
                    cases.append((probe, header, closing + ' /* close */)' + newline +
                                  '#endif' + newline))

    failures = []
    for version in (None, (2, 2, 1), (2, 2, 2), (2, 3, 0)):
        separated = ('/* first */\n#include "__nv_erff.h"\n#include <cuda_runtime.h>\n'
                     '/* second */ #include_next <cuda_runtime.h>\n')
        expected = separated.replace("cuda_runtime.h", "hggc_runtime.h")
        for got in (sp._rewrite_include_directives(separated, ppu_sdk_version=version),
                    _sdk222_convert(sp, tmp, separated, ppu_sdk_version=version)):
            if got != expected:
                failures.append("SDK %r: block comment swallowed a directive: %r" % (version, got))
        for prefix, header, suffix in cases:
            logical = re.sub(r"\\\r?\n", "", header)
            expected_header = logical.replace("cuda_runtime.h", "hggc_runtime.h")
            if (
                version is not None
                and version >= (2, 3, 0)
                and '/' not in logical
            ):
                expected_header = expected_header.replace(
                    "vector_types.h", "hggc_vector_types.h")
            mapped = expected_header != logical
            if not mapped:
                expected_header = header
            source = prefix + header + suffix
            for route in ("rewrite", "preprocessor"):
                if route == "rewrite":
                    convert = lambda text: sp._rewrite_include_directives(text, ppu_sdk_version=version)
                    before, after, operand = prefix, suffix, expected_header
                else:
                    convert = lambda text: _sdk222_convert(sp, tmp, text, ppu_sdk_version=version)
                    # Existing file I/O normalizes CRLF; the helper above checks exact bytes.
                    before, after, operand = (s.replace("\r\n", "\n")
                                               for s in (prefix, suffix, expected_header))
                got = convert(source)
                label = "%s SDK %r source=%r" % (route, version, source)
                if not got.startswith(before) or not got.endswith(after):
                    failures.append(label + ": changed directive/comments/delimiters: " + repr(got))
                else:
                    actual_header = got[len(before):len(got) - len(after)]
                    if mapped:
                        actual_header = re.sub(r"\\\r?\n", "", actual_header)
                    if actual_header != operand:
                        failures.append(label + ": header %r != %r" % (actual_header, operand))
                if convert(got) != got:
                    failures.append(label + ": not idempotent")
    return failures


def test_has_include_literal_operands(tmp):
    from sailify.cuda_to_ppu_mappings import PPU_SDK_2_2_IDENTIFIER_MAP
    import sailify.sailify_python as sp

    headers = (
        '#if __has_include("vector_types.h") && __has_include_next(<sub/vector_types.h>)\n'
        '#include "vector_types.h"\n#include_next <sub/vector_types.h>\n'
        '#elif __has_include(<cuda_runtime.h>) || __has_include_next("cuda_runtime.h")\n'
        '#include <cuda_runtime.h>\n#include_next "cuda_runtime.h"\n#endif\n'
        '#define HAVE_VECTOR __has_include /* name */ ( /* open */ "sub/vector_types.h" /* close */ )\n'
        '#define HAVE_RUNTIME __has_include_next/* name */(/* open */<cuda_runtime.h>/* close */)\n'
    )
    protected = (
        '#define HEADER_NAME <vector_types.h>\n'
        '#if __has_include(HEADER_NAME) || __has_include_next(HEADER_NAME)\n'
        '#include HEADER_NAME\n#endif\n'
        '#if __has_include /* first */ (HEADER_NAME) // __has_include /* second */ (<cuda_runtime.h>)\n'
        '#endif\n'
        '#if my__has_include("vector_types.h") || __has_include_extra(<vector_types.h>)\n'
        '#elif my__has_include_next(<vector_types.h>) || __has_include_next_extra("vector_types.h")\n'
        '#endif\n'
        '// __has_include(<cuda_runtime.h>) __has_include_next("vector_types.h")\n'
        '/*\n#if __has_include("vector_types.h") || __has_include_next(<cuda_runtime.h>)\n#endif\n*/\n'
        "'__has_include(<cuda_runtime.h>)'; '__has_include_next(<__nv_erff.h>)';\n"
    )
    for name in ("__nv_erff", *PPU_SDK_2_2_IDENTIFIER_MAP):
        protected += (
            '#if __has_include("%s.h") || __has_include_next(<detail/%s.h>)\n'
            '#elif __has_include(<%s.h>) || __has_include_next("detail/%s.h")\n'
            '#endif\n#define HAVE_USER_%s __has_include("%s.h")\n'
        ) % (name, name, name, name, name, name)
    for newline in ("\n", "\r\n"):
        splice = "\\" + newline
        headers += ('#if __has_in' + splice + 'clude /* name */ (' + splice +
                    ' <vector_types.h> /* close */) || __has_include_' + splice +
                    'next/* name */("cuda_runtime.h")' + newline + '#endif' + newline)
        protected += ('#define HAVE_SPLICED __has_in' + splice + 'clude_next /* name */ (' +
                      splice + ' /* open */ <detail/__nv_erff.' + splice + 'h>)' + newline)
    mapped = (
        '__nv_erff(x); __NV_THREAD_SCOPE_SYSTEM; cudaMalloc(&p, n);\n'
        'my__has_include("__nv_erff.h"); __has_include_extra(<__nv_erff.h>);\n'
        'my__has_include_next("__nv_erff.h"); __has_include_next_extra(<__nv_erff.h>);\n'
        'const char* normal = "__has_include(<__nv_erff.h>) __nv_erff(x) cudaMalloc(&p, n)";\n'
        'const char* include_text = "#include <__nv_erff.h> __NV_THREAD_SCOPE_SYSTEM";\n'
        'const char* raw = R"tag(\n#include "__nv_erff.h"\n'
        '#include_next <__NV_THREAD_SCOPE_SYSTEM.h>\n'
        '#if __has_include("__nv_erff.h") || __has_include_next(<__NV_THREAD_SCOPE_SYSTEM.h>)\n'
        '__nv_erff(x); cudaMalloc(&p, n);\n#endif\n)tag";\n'
    )
    strings = (
        'const char* probe_text = "__has_include(<vector_types.h>)";\n'
        'const char* raw_headers = R"tag(\n#if __has_include_next(<vector_types.h>)\n'
        '#include_next <vector_types.h>\n#endif\n)tag";\n'
    )
    source = headers + protected + mapped + strings
    failures = []

    def check(label, got, expected):
        if got != expected:
            offset = next((i for i, (a, b) in enumerate(zip(got, expected)) if a != b),
                          min(len(got), len(expected)))
            failures.append("%s at %d: %r != %r" %
                            (label, offset, got[offset:offset + 100], expected[offset:offset + 100]))

    for version in (None, (2, 2, 1), (2, 2, 2), (2, 3, 0)):
        expected_headers = headers.replace("cuda_runtime.h", "hggc_runtime.h")
        expected_strings = strings
        if version is not None and version >= (2, 3, 0):
            # Root-level only; string and raw string bodies are rewritten.
            expected_headers = expected_headers.replace(
                '"vector_types.h"', '"hggc_vector_types.h"').replace(
                '<vector_types.h>', '<hggc_vector_types.h>')
            expected_strings = strings.replace(
                "vector_types.h", "hggc_vector_types.h")
        rewritten = sp._rewrite_include_directives(source, ppu_sdk_version=version)
        expected = expected_headers + protected + mapped + expected_strings
        check("SDK %r: literal probe/include rewrite" % (version,), rewritten, expected)
        if sp._rewrite_include_directives(rewritten, ppu_sdk_version=version) != rewritten:
            failures.append("SDK %r: probe rewrite not idempotent" % (version,))
        expected_mapped = mapped.replace("cudaMalloc", "hggcMalloc")
        if version is not None and version >= (2, 2, 0):
            expected_mapped = expected_mapped.replace("__NV_THREAD_SCOPE_", "__HG_THREAD_SCOPE_")
        if version is not None and version >= (2, 2, 2):
            expected_mapped = expected_mapped.replace("__nv_erff", "__hg_erff")
        expected = (expected_headers + protected + expected_mapped + expected_strings).replace("\r\n", "\n")
        got = _sdk222_convert(sp, tmp, source, ppu_sdk_version=version)
        check("SDK %r: probe shielding/API/string/raw conversion" % (version,), got, expected)
        if _sdk222_convert(sp, tmp, got, ppu_sdk_version=version) != got:
            failures.append("SDK %r: probe conversion not idempotent" % (version,))
    return failures


def test_sdk_fallback_headers(tmp):
    import sailify.sailify_python as sp

    failures = []
    root = Path(tmp) / "fallbacks"
    include = root / "sdk" / "include"
    include.mkdir(parents=True)
    compat = root / ".ppu_compat"
    fp4 = "hggc_fp4.h"
    device = "hggc_device_runtime_api.h"
    fallbacks = {fp4, device, "hgperf_common.h", "hgperf_host.h"}

    def check(expected, **options):
        sp.write_compat_wrapper_header(compat, **options)
        installed = {name for name in fallbacks if (compat / name).is_file()}
        if installed != expected:
            failures.append(f"expected fallbacks {expected}, got {installed}")
        for name in ("mma.h", "ppu_sdk_fixups.h"):
            if not (compat / name).is_file():
                failures.append("missing unconditional header " + name)

    # Regenerate in place as individual SDK headers appear and disappear.
    with patch.dict(os.environ, {"PATH": "", "PPU_SDK": str(include.parent)}, clear=True):
        check(fallbacks)
        (include / fp4).write_text("// native FP4\n")
        check(fallbacks - {fp4}, stub_probe=False)
        (include / device).touch()
        check(fallbacks - {fp4, device})
        # A header-only installation cannot verify an explicit target.
        with patch.object(sp, "detect_ppu_sdk_version", return_value=None):
            check(fallbacks, ppu_sdk_version=(2, 1), stub_probe=False)
        (include / fp4).unlink()
        check(fallbacks - {device})
        (compat / fp4).write_text("// local override\n")
        (include / fp4).touch()
        check(fallbacks - {device})
        if (compat / fp4).read_text() != "// local override\n":
            failures.append("changed a user-provided header")

    # A symlinked compiler selects a single SDK even when PPU_PATH differs.
    compiler = include.parent / "bin" / "hgcc"
    compiler.parent.mkdir()
    compiler.touch(mode=0o755)
    (root / "hgcc").symlink_to(compiler)
    other = root / "other" / "include"
    other.mkdir(parents=True)
    (other / "hgperf_host.h").touch()
    with patch.dict(os.environ, {"PATH": str(root), "PPU_PATH": str(other.parent)}, clear=True), \
            patch.object(sp, "detect_ppu_sdk_version", return_value=(2, 2, 0)):
        check(fallbacks, ppu_sdk_version=(2, 1), stub_probe=False)
        check(fallbacks - {fp4, device}, ppu_sdk_version=(2, 2), stub_probe=False)
    with patch.dict(os.environ, {"PATH": ""}, clear=True):
        check(fallbacks)

    source = "#include <cuda_fp4.h>\n#include <cuda_device_runtime_api.h>\n"
    expected = f"#include <{fp4}>\n#include <{device}>\n"
    for version in ((2, 1), (2, 2), None):
        if sp._rewrite_include_directives(source, ppu_sdk_version=version) != expected:
            failures.append(f"missing fallback include mapping for {version}")
    return failures


def test_sdk23_compat_shims(tmp):
    import sailify.sailify_python as sp

    failures = []
    compat = os.path.join(tmp, "shims", ".ppu_compat")
    sp.write_compat_wrapper_header(compat, ppu_sdk_version=(2, 3, 0))
    for name, fallback in sp._SDK23_SHIM_HEADERS:
        path = os.path.join(compat, name)
        if not os.path.isfile(path):
            failures.append("missing .ppu_compat shim " + name)
            continue
        with open(path) as f:
            content = f.read()
        if f"#include_next <{name}>" not in content:
            failures.append("shim %s has no include_next pass-through" % name)
        if f"#include <{fallback}>" not in content:
            failures.append("shim %s does not forward to %s" % (name, fallback))
        if "#ifndef" in content or "#define PPU" in content:
            failures.append("shim %s contains a guard" % name)

    for idx, version in enumerate(((2, 2, 2), (2, 2, 1), (2, 2, 0), (2, 1, 5), None)):
        compat = os.path.join(tmp, "shims", str(idx))
        sp.write_compat_wrapper_header(compat, ppu_sdk_version=version)
        for name, _ in sp._SDK23_SHIM_HEADERS:
            if os.path.isfile(os.path.join(compat, name)):
                failures.append("shim %s generated for SDK version %r" % (name, version))

    # Same-directory regeneration for an older SDK must not leave 2v3
    # shims behind (__has_include would then wrongly succeed); shims the
    # user modified survive the cleanup.
    compat = os.path.join(tmp, "shims", "regen")
    sp.write_compat_wrapper_header(compat, ppu_sdk_version=(2, 3, 0))
    first_name = sp._SDK23_SHIM_HEADERS[0][0]
    modified = os.path.join(compat, sp._SDK23_SHIM_HEADERS[-1][0])
    with open(modified, "a") as f:
        f.write("// user note\n")
    sp.write_compat_wrapper_header(compat, ppu_sdk_version=(2, 2, 0))
    if os.path.isfile(os.path.join(compat, first_name)):
        failures.append("stale 2v3 shim survived SDK 2.2 regeneration")
    if not os.path.isfile(modified):
        failures.append("user-modified shim removed by regeneration")
    sp.write_compat_wrapper_header(compat, ppu_sdk_version=None)
    if os.path.isfile(os.path.join(compat, first_name)):
        failures.append("stale 2v3 shim survived unknown-version regeneration")
    if not os.path.isfile(modified):
        failures.append("user-modified shim removed by unknown-version regeneration")

    # hggc::maximum/minimum fixup gate: shim stays open for hggcrt_v2 (any
    # SDK version) and hggcrt_v3 below 2.3, closes for hggcrt_v3 >= 2.3.
    fixups = os.path.join(tmp, "shims", ".ppu_compat", "ppu_sdk_fixups.h")
    if not os.path.isfile(fixups):
        failures.append("ppu_sdk_fixups.h not written alongside the wrapper")
    else:
        with open(fixups) as f:
            gate = f.read()
        needle = "PPU_SDK_HGGCRT_VERSION < 3 || PPU_SDK_VERSION < 20300"
        if needle not in gate:
            failures.append("maximum/minimum gate missing: " + needle)
    for rt, want in ((2, "#define PPU_SDK_HGGCRT_VERSION 2"),
                     (3, "#define PPU_SDK_HGGCRT_VERSION 3")):
        compat = os.path.join(tmp, "shims", "rt%d" % rt)
        sp.write_compat_wrapper_header(compat, ppu_sdk_version=(2, 3, 0),
                                       runtime_api_version=rt)
        with open(os.path.join(compat, "compatible_wrapper.h")) as f:
            content = f.read()
        if want not in content:
            failures.append("compatible_wrapper.h missing " + want)
    compat = os.path.join(tmp, "shims", "rt_default")
    sp.write_compat_wrapper_header(compat, ppu_sdk_version=(2, 3, 0))
    with open(os.path.join(compat, "compatible_wrapper.h")) as f:
        content = f.read()
    if "#define PPU_SDK_HGGCRT_VERSION 3" not in content:
        failures.append("compatible_wrapper.h missing default #define PPU_SDK_HGGCRT_VERSION 3")
    return failures


def test_sdk_versions_with_compat_disabled(tmp):
    import sailify.sailify_python as sp

    src_dir = os.path.join(tmp, "compat_off")
    os.makedirs(src_dir, exist_ok=True)
    src = os.path.join(src_dir, "k.cu")
    failures = []
    for version in _SDK_SWITCH_VERSIONS:
        with open(src, "w") as fh:
            fh.write(_SDK_VERSIONED_SOURCE)
        with patch.object(sp, "detect_ppu_sdk_version", return_value=version):
            results = sp.sailify_extra_files(src_dir, [src], install_ppu_compat=False)
        with open(results[src].ppuified_path) as fh:
            text = fh.read()
        if results[src].status != "ok" or text != _sdk_version_expected(version):
            failures.append("compat-disabled conversion ignored SDK %r" % (version,))
        with patch.object(sp, "detect_ppu_sdk_version", return_value=(2, 3, 0)) as detect:
            direct = _sdk222_convert(sp, tmp, _SDK_VERSIONED_SOURCE)
        if direct != _sdk_version_expected(None) or detect.called:
            failures.append("direct conversion inherited high-level SDK %r or detected a version" %
                            (version,))
    if os.path.exists(os.path.join(src_dir, ".ppu_compat")):
        failures.append("install_ppu_compat=False still generated compatibility headers")
    return failures


def test_sdk_direct_concurrent_versions(tmp):
    import sailify.sailify_python as sp

    # Exercise per-call SDK isolation only; other project-wide state is out of scope.
    versions = ((2, 3, 0), (2, 2, 2), (2, 1, 5))
    roots = [os.path.join(tmp, "sdk_concurrent_%d" % i) for i in range(len(versions))]
    for root in roots:
        os.makedirs(root, exist_ok=True)
    barrier = Barrier(len(versions), timeout=10)
    preprocessor = sp.preprocessor

    def synchronized_preprocessor(*args, **kwargs):
        barrier.wait()
        return preprocessor(*args, **kwargs)

    def convert(item):
        root, version = item
        return [_sdk222_convert(sp, root, _SDK_VERSIONED_SOURCE, ppu_sdk_version=version)
                for _ in range(3)]

    with patch.object(sp, "preprocessor", new=synchronized_preprocessor), \
            patch.object(sp, "detect_ppu_sdk_version", side_effect=AssertionError("direct detection")):
        with ThreadPoolExecutor(max_workers=len(versions)) as pool:
            outputs = list(pool.map(convert, zip(roots, versions)))
    return ["concurrent direct conversion leaked SDK selection for %r" % (version,)
            for version, texts in zip(versions, outputs)
            if texts != [_sdk_version_expected(version)] * 3]


def test_sdk_future_registry_groups(tmp):
    # Mock only registry data before sailify_python builds its map/trie at import.
    code = r'''
import os
import re
import sys
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
import sailify.cuda_to_ppu_mappings as mappings
mappings.PPU_SDK_VERSION_MAPPINGS += (
    ("identifier", (9, 0, 0), {"__nv_future_probe": "__hg_future_probe"}),
    ("include", (9, 0, 0), {"future_probe.h": "hg_future_probe.h"}),
)
import sailify.sailify_python as sp
rx = re.compile(rf"({sp._PPU_TRIE.export_to_regex()})(?=\W)")
assert rx.match("__nv_future_probe();")
assert rx.sub(lambda m: sp._PPU_MAP[m.group(0)], "__nv_future_probe();") == "__nv_future_probe();"
source = ('#include <future_probe.h>\n#include_next "sub/future_probe.h"\n'
          '#include "__nv_future_probe.h"\n#include <vector_types.h>\n'
          '__nv_future_probe(); __NV_THREAD_SCOPE_SYSTEM; __nv_erff(x);\n')
path = os.path.join(sys.argv[2], "future_registry.cu")
with patch.object(sp, "detect_ppu_sdk_version", side_effect=AssertionError("direct detection")):
    for version in ((9, 0, 0), (2, 3, 0), None, (9, 0, 0)):
        expected = source
        if version is not None:
            expected = expected.replace("vector_types.h", "hggc_vector_types.h")
            expected = expected.replace("__NV_THREAD_SCOPE_SYSTEM", "__HG_THREAD_SCOPE_SYSTEM")
            expected = expected.replace("__nv_erff", "__hg_erff")
        if version == (9, 0, 0):
            expected = expected.replace("<future_probe.h>", "<hg_future_probe.h>")
            expected = expected.replace("__nv_future_probe()", "__hg_future_probe()")
        with open(path, "w") as fh:
            fh.write(source)
        result = sp.preprocessor(
            output_directory=sys.argv[2], filepath=path, all_files=[], stats={},
            clean_ctx=None, show_progress=False, project_directory=sys.argv[2],
            ppu_sdk_version=version,
        )
        assert result.status == "ok", result.status
        with open(result.ppuified_path) as fh:
            got = fh.read()
        assert got == expected, (version, got, expected)
'''
    result = subprocess.run(
        [sys.executable, "-c", code, os.path.dirname(HERE), tmp],
        capture_output=True, text=True, timeout=30,
    )
    return [] if result.returncode == 0 else ["future registry groups: " + result.stdout + result.stderr]


_RT_VERSIONED_CASES = [
    ("cudaStreamGetCaptureInfo_v2(stream, &st, &id);", "hggcStreamGetCaptureInfo_v2("),
    ("cudaStreamGetCaptureInfo_v3(stream, &st, &id, &g, &deps, &edges, &n);", "hggcStreamGetCaptureInfo_v3("),
    ("cudaGraphGetEdges_v2(g, from, to, ed, &n);", "hggcGraphGetEdges_v2("),
    ("cudaGraphNodeGetDependencies_v2(node, deps, ed, &n);", "hggcGraphNodeGetDependencies_v2("),
    ("cudaGraphNodeGetDependentNodes_v2(node, deps, ed, &n);", "hggcGraphNodeGetDependentNodes_v2("),
    ("cudaGraphAddDependencies_v2(g, from, to, ed, n);", "hggcGraphAddDependencies_v2("),
    ("cudaGraphRemoveDependencies_v2(g, from, to, ed, n);", "hggcGraphRemoveDependencies_v2("),
    ("cudaGraphAddNode_v2(&node, g, deps, ed, n, &params);", "hggcGraphAddNode_v2("),
    ("cudaGetDeviceProperties_v2(&prop, 0);", "hggcGetDeviceProperties_v2("),
    ("cudaEventElapsedTime_v2(&ms, a, b);", "hggcEventElapsedTime_v2("),
    ("cudaMemPrefetchAsync_v2(p, n, loc, 0, stream);", "hggcMemPrefetchAsync_v2("),
    ("cudaMemAdvise_v2(p, n, advice, loc);", "hggcMemAdvise_v2("),
    ("cudaStreamUpdateCaptureDependencies_v2(stream, deps, ed, n, cudaStreamSetCaptureDependencies);",
     "hggcStreamUpdateCaptureDependencies_v2("),
    ("cudaStreamUpdateCaptureDependencies_v2(stream, deps, ed, n, cudaStreamSetCaptureDependencies);",
     "hggcStreamSetCaptureDependencies)"),
    ("params.type = cudaGraphNodeTypeConditional;", "hggcGraphNodeTypeConditional"),
    ("params.conditional.type = cudaGraphCondTypeIf;", "hggcGraphCondTypeIf"),
    ("cudaSignalExternalSemaphoresAsync_v2(sems, params, n, stream);", "hggcSignalExternalSemaphoresAsync_v2("),
    ("cudaWaitExternalSemaphoresAsync_v2(sems, params, n, stream);", "hggcWaitExternalSemaphoresAsync_v2("),
    ("cudaLaunchHostFunc_v2(stream, fn, data, 0);", "hggcLaunchHostFunc_v2("),
    ("cudaGraphConditionalHandleCreate_v2(&h, g, ctx, 0, 0);", "hggcGraphConditionalHandleCreate_v2("),
    ("desc.f = cudaChannelFormatKindFloat;", "hggcChannelFormatKindFloat"),
    ("cudaJitOption opt = cudaJitMaxRegisters;", "hggcJitMaxRegisters"),
    ("cudaDeviceGetAttribute(&v, cudaDevAttrMaxTexture2DWidth, 0);", "hggcDevAttrMaxTexture2DWidth"),
    ("attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;", "HG_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION"),
    ("cudaKernelNodeParamsV2 p2; cudaMemcpyNodeParams m2;", "hggcKernelNodeParamsV2"),
    ("cudaGreenCtxCreate(&gctx, 0);", "hggcGreenCtxCreate("),
    ("cuLogicalEndpointCreate(&ep, 0, 0);", "hgLogicalEndpointCreate("),
    ("unsigned int t = cudaTextureType2D;", "hggcTextureType2D"),
]

_RT_DRIVER_CASES = [
    ("cuLaunchHostFunc_v2(ctx, stream, fn, data, 0);", "hgLaunchHostFunc_v2("),
    ("cuMulticastBindMem_v2(mc, dptr, 0, 0);", "hgMulticastBindMem_v2("),
    ("cuMulticastBindAddr_v2(mc, &addr, 0);", "hgMulticastBindAddr_v2("),
]


def _rt_convert(sp, tmp, text, name):
    src = os.path.join(tmp, name)
    with open(src, "w") as fh:
        fh.write(text + "\n")
    res = sp.preprocessor(
        output_directory=tmp,
        filepath=src,
        all_files=[],
        stats={},
        clean_ctx=None,
        show_progress=False,
        project_directory=tmp,
    )
    if res.status != "ok":
        return None
    with open(src) as fh:
        return fh.read()


def test_versioned_runtime_api_conversion(tmp):
    import sailify.sailify_python as sp

    failures = []
    for i, (src, expected) in enumerate(_RT_VERSIONED_CASES):
        got = _rt_convert(sp, tmp, src, "rt_ver_%d.cu" % i)
        if got is None:
            failures.append("preprocessor failed for: " + src)
        elif expected not in got:
            failures.append(src + " did not produce " + expected + ": " + got.strip())
    for i, (src, expected) in enumerate(_RT_DRIVER_CASES):
        got = _rt_convert(sp, tmp, src, "rt_drv_%d.cu" % i)
        if got is None or expected not in got:
            failures.append(src + " did not produce " + expected)
    return failures


def test_nvcc_flag_mapping(tmp):
    from sailify import translate_nvcc_options
    failures = []

    def expect(name, actual, wanted):
        if actual != wanted:
            failures.append(name + ": got " + str(actual) + ", want " + str(wanted))

    # passthrough + classic separated/short forms
    namespace = {}
    exec("from sailify.nvcc_hgcc_options import *", {}, namespace)
    expect(
        "module exports",
        sorted(namespace),
        ["NVCC_HGCC_OPTIONS", "PPU_ARCHS", "translate_nvcc_options"],
    )
    expect(
        "classic passthrough",
        translate([
            "-c", "-O2", "-std=c++17", "-t=0",
            "--expt-relaxed-constexpr", "--use_fast_math",
            "--ptxas-options", "-warn-spills",
            "--source-in-ptx",
            "-Xcompiler", "-O3",
        ]),
        ["-c", "-O2", "-std=c++17", "-t=0",
         "--expt-relaxed-constexpr", "--use_fast_math",
         "-Xcompiler", "-O3",
         "--llvm-options", "-ppu-warn-spills"],
    )

    # short form with a single value
    expect(
        "short -Xptxas single value",
        translate_nvcc_options(["-Xptxas", "-v"]),
        ["--llvm-options", "--resource-usage"],
    )

    # joined '=' form whose value itself contains '=' (split at first '=')
    expect(
        "joined unknown value dropped",
        translate_nvcc_options(["-Xptxas=--split-compile=0", "--keep"]),
        ["--keep"],
    )

    # comma-delimited value list: recognised element translated, unknown dropped
    expect(
        "comma list mixed known/unknown",
        translate_nvcc_options(["--ptxas-options=-v,--register-usage-level=10"]),
        ["--llvm-options", "--resource-usage"],
    )
    expect(
        "comma list two known values",
        translate_nvcc_options(["-Xptxas=-v,--def-load-cache=ca"]),
        ["--llvm-options", "--resource-usage", "--llvm-options", "-ppu-dlcm=0"],
    )

    # prefix-key value rules: single operands resolved as a whole
    expect(
        "maxrregcount prefix rule",
        translate_nvcc_options(["-Xptxas", "--maxrregcount=64"]),
        ["--llvm-options", "-ppu-max-vreg-count=64"],
    )
    expect(
        "maxntid single dimension",
        translate_nvcc_options(["-Xptxas", "--maxntid=128"]),
        ["--llvm-options", "-ppu-maxntid=128"],
    )
    expect(
        "maxntid multi-dimension dropped (unrepresentable single-uint target)",
        translate_nvcc_options(["-Xptxas", "--maxntid=128,4"]),
        [],
    )
    expect(
        "minnctapersm prefix rule",
        translate_nvcc_options(["-Xptxas", "--minnctapersm=2"]),
        ["--llvm-options", "-ppu-minblockscu=2"],
    )
    expect(
        "ptxas warning-as-error",
        translate_nvcc_options(["-Xptxas", "--warning-as-error"]),
        ["--llvm-options", "-fatal-warnings"],
    )
    expect(
        "ptxas -w",
        translate_nvcc_options(["-Xptxas", "-w"]),
        ["--llvm-options", "--no-warn"],
    )
    expect(
        "disable-warnings",
        translate_nvcc_options(["-Xptxas", "--disable-warnings"]),
        ["--llvm-options", "--no-warn"],
    )

    # ptxas drop rules consume the value together with the key
    expect(
        "ptxas register-usage-level dropped with value",
        translate_nvcc_options(["-Xptxas", "--register-usage-level=10", "--keep"]),
        ["--keep"],
    )
    expect(
        "ptxas position-independent-code dropped",
        translate_nvcc_options(["-Xptxas", "--position-independent-code", "--keep"]),
        ["--keep"],
    )

    # --Werror: comma lists split per kind, ignored kinds dropped
    expect(
        "Werror single kind",
        translate_nvcc_options(["--Werror", "reorder"]),
        ["--Werror", "reorder"],
    )
    expect(
        "Werror comma list with ignored kind",
        translate_nvcc_options(["--Werror", "reorder,cross-execution-space-call"]),
        ["--Werror", "reorder"],
    )
    expect(
        "Werror ignored kind alone",
        translate_nvcc_options(["--Werror", "cross-execution-space-call"]),
        [],
    )

    # dropped with value: no hgcc --fsanitize/--apply-controls on this SDK
    expect(
        "sanitize dropped",
        translate_nvcc_options(["--sanitize", "memcheck"]),
        [],
    )
    expect(
        "apply-controls dropped",
        translate_nvcc_options(["--apply-controls", "off"]),
        [],
    )

    # Architecture options: NVIDIA archs map to PPU archs (sm_80..sm_87 ->
    # ppu_10/vm_10, sm_89 -> ppu_15/vm_15, sm_90 -> ppu_17/vm_17); without
    # any of them nothing is added. The installed compiler is not probed
    # here: every arch of PPU_ARCHS counts as accepted.
    from sailify import nvcc_hgcc_options as opts
    saved_archs = (opts._supported_ppu_archs_cache,
                   opts._supported_ppu_archs_queried)
    opts._supported_ppu_archs_cache = None
    opts._supported_ppu_archs_queried = True
    expect(
        "no architecture option adds nothing",
        translate_nvcc_options(["-c", "a.cu"]),
        ["-c", "a.cu"],
    )
    expect(
        "gencode real code",
        translate_nvcc_options(["-gencode", "arch=compute_80,code=sm_80"]),
        ["-arch=ppu_10", "-arch=ppu_15"],
    )
    expect(
        "arch real",
        translate_nvcc_options(["-arch=sm_90"]),
        ["-arch=ppu_17"],
    )
    expect(
        "arch real with arch-specific suffix",
        translate_nvcc_options(["-arch", "sm_90a", "a.cu"]),
        ["a.cu", "-arch=ppu_17"],
    )
    expect(
        "arch virtual",
        translate_nvcc_options(["--gpu-architecture=compute_89"]),
        ["-arch=vm_15"],
    )
    expect(
        "arch virtual of the newest arch",
        translate_nvcc_options(["--gpu-architecture=compute_90"]),
        ["-arch=vm_17"],
    )
    expect(
        "arch virtual with arch-specific suffix",
        translate_nvcc_options(["-arch=compute_90a"]),
        ["-arch=vm_17"],
    )
    expect(
        "arch sm_89 targets ppu_15",
        translate_nvcc_options(["-arch=sm_89"]),
        ["-arch=ppu_15"],
    )
    expect(
        "arch sm_86 targets ppu_10",
        translate_nvcc_options(["-arch=sm_86"]),
        ["-arch=ppu_10"],
    )
    expect(
        "arch sm_87 targets ppu_10",
        translate_nvcc_options(["--gpu-architecture", "sm_87"]),
        ["-arch=ppu_10"],
    )
    expect(
        "last arch wins",
        translate_nvcc_options(["-arch=sm_90", "--gpu-architecture", "sm_80"]),
        ["-arch=ppu_10", "-arch=ppu_15"],
    )
    expect(
        "arch=all selects every PPU arch once",
        translate_nvcc_options(["-arch=all", "-c", "a.cu", "-o", "a.o"]),
        ["-c", "a.cu", "-o", "a.o",
         "-arch=ppu_10", "-arch=ppu_15", "-arch=ppu_17"],
    )
    expect(
        "arch=all-major behaves like all",
        translate_nvcc_options(["-arch=all-major"]),
        ["-arch=ppu_10", "-arch=ppu_15", "-arch=ppu_17"],
    )
    expect(
        "arch=native forwarded",
        translate_nvcc_options(["-arch=native"]),
        ["-arch=native"],
    )
    expect(
        "PPU arch names forwarded",
        translate_nvcc_options(["-arch=ppu_17"]),
        ["-arch=ppu_17"],
    )
    expect(
        "PPU virtual arch names forwarded",
        translate_nvcc_options(["--gpu-architecture", "vm_17"]),
        ["-arch=vm_17"],
    )
    expect(
        "unsupported NVIDIA arch selects nothing",
        translate_nvcc_options(["-gencode", "arch=compute_75,code=sm_75"]),
        [],
    )
    expect(
        "mixed supported and unsupported archs",
        translate_nvcc_options(["-arch=sm_75", "-gencode", "arch=compute_90,code=sm_90"]),
        ["-arch=ppu_17"],
    )
    expect(
        "NVIDIA arch no PPU arch serves selects nothing",
        translate_nvcc_options(["-arch=sm_100"]),
        [],
    )
    expect(
        "NVIDIA arch between two PPU archs selects nothing",
        translate_nvcc_options(["-arch=sm_88"]),
        [],
    )

    # -arch with -code
    expect(
        "arch and code as separate options",
        translate_nvcc_options(["-arch", "compute_80", "-code", "sm_80"]),
        ["-arch=ppu_10", "-arch=ppu_15"],
    )
    expect(
        "arch with several codes",
        translate_nvcc_options(["-arch=compute_89", "-code=sm_89,compute_89"]),
        ["-arch=ppu_15", "-arch=vm_15"],
    )
    try:
        translate_nvcc_options(["-code", "sm_80"])
        failures.append("code without arch: no error raised")
    except ValueError:
        pass
    try:
        translate_nvcc_options(["-arch=sm_80", "-code=sm_80"])
        failures.append("code with real arch: no error raised")
    except ValueError:
        pass
    try:
        translate_nvcc_options(["-arch", "compute_90", "-code", "sm_80"])
        failures.append("incompatible arch and code: no error raised")
    except ValueError:
        pass
    expect(
        "virtual arch with suffix compatible with same-generation code",
        translate_nvcc_options(["-arch=compute_90a", "-code=sm_90"]),
        ["-arch=ppu_17"],
    )

    # -gencode list forms
    expect(
        "gencode bracketed code list",
        translate_nvcc_options(["-gencode", "arch=compute_80,code=[compute_80,sm_80]"]),
        ["-arch=ppu_10", "-arch=ppu_15", "-arch=vm_10"],
    )
    expect(
        "gencode quoted code list",
        translate_nvcc_options(["-gencode", 'arch=compute_80,code="compute_80,sm_80"']),
        ["-arch=ppu_10", "-arch=ppu_15", "-arch=vm_10"],
    )
    expect(
        "gencode comma list without brackets",
        translate_nvcc_options(["-gencode", "arch=compute_80,code=compute_80,sm_80"]),
        ["-arch=ppu_10", "-arch=ppu_15", "-arch=vm_10"],
    )
    expect(
        "gencode code before arch",
        translate_nvcc_options(["-gencode", 'code="sm_80,compute_80",arch=compute_80']),
        ["-arch=ppu_10", "-arch=ppu_15", "-arch=vm_10"],
    )
    expect(
        "gencode code list before arch",
        translate_nvcc_options(["-gencode", "code=sm_80,compute_80,arch=compute_80"]),
        ["-arch=ppu_10", "-arch=ppu_15", "-arch=vm_10"],
    )
    expect(
        "gencode code list before arch, quotes removed by the shell",
        translate_nvcc_options('-gencode code="sm_80,compute_80",arch=compute_80 a.cu'),
        ["a.cu", "-arch=ppu_10", "-arch=ppu_15", "-arch=vm_10"],
    )
    expect(
        "gencode arch and code lists",
        translate_nvcc_options(["-gencode", "arch=[compute_80,compute_89],code=[sm_89,sm_90]"]),
        ["-arch=ppu_15", "-arch=ppu_17"],
    )
    expect(
        "gencode of the two newest PPU archs",
        translate_nvcc_options(["-gencode", "arch=compute_89,code=sm_89",
                                 "-gencode", "arch=compute_90,code=[compute_90,sm_90]"]),
        ["-arch=ppu_15", "-arch=ppu_17", "-arch=vm_17"],
    )
    expect(
        "gencode arch list with sm_80 code",
        translate_nvcc_options(["-gencode", "arch=[compute_80,compute_80],code=[sm_80,sm_89]"]),
        ["-arch=ppu_10", "-arch=ppu_15"],
    )
    expect(
        "several gencode flags dedupe to each PPU arch once",
        translate_nvcc_options(["-gencode", "arch=compute_80,code=sm_80",
                                 "--generate-code", "arch=compute_89,code=sm_89"]),
        ["-arch=ppu_10", "-arch=ppu_15"],
    )
    expect(
        "gencode joined spelling",
        translate_nvcc_options(["-gencode=arch=compute_89,code=compute_89"]),
        ["-arch=vm_15"],
    )
    try:
        translate_nvcc_options(["-gencode", "arch=compute_90,code=sm_80"])
        failures.append("incompatible gencode arch and code: no error raised")
    except ValueError:
        pass

    # single-arch outputs skip the extra arch of sm_80
    expect(
        "cubin keeps sm_80 to one arch",
        translate_nvcc_options(["--cubin", "-arch=sm_80"]),
        ["-hgbin", "-arch=ppu_10"],
    )
    expect(
        "ptx with a real arch",
        translate_nvcc_options(["-ptx", "-arch=sm_90"]),
        ["-llir", "-arch=ppu_17"],
    )
    expect(
        "ptx with a virtual arch adds the real arch",
        translate_nvcc_options(["-ptx", "-arch=compute_80"]),
        ["-llir", "-arch=ppu_10", "-arch=vm_10"],
    )
    expect(
        "llir keeps sm_80 to one arch",
        translate_nvcc_options(["-llir", "-arch=sm_80"]),
        ["-llir", "-arch=ppu_10"],
    )

    # LTO codes select the virtual arch and add -dlto
    expect(
        "lto code",
        translate_nvcc_options(["-gencode", "arch=compute_90,code=lto_90"]),
        ["-arch=vm_17", "-dlto"],
    )
    expect(
        "lto code of ppu_15",
        translate_nvcc_options(["-gencode", "arch=compute_89,code=lto_89"]),
        ["-arch=vm_15", "-dlto"],
    )
    expect(
        "no-hggc-embed-bc skips virtual archs",
        translate_nvcc_options(["--no-hggc-embed-bc",
                                "-gencode", "arch=compute_89,code=[compute_89,sm_89]"]),
        ["-arch=ppu_15"],
    )

    # architecture options inside an --options-file are translated too
    archopts = os.path.join(tmp, "nvcc_arch.opts")
    with open(archopts, "w") as fh:
        fh.write("-gencode arch=compute_90,code=sm_90\n")
    expect(
        "options-file architecture options",
        translate_nvcc_options(["-optf", archopts]),
        ["-arch=ppu_17"],
    )

    # A compiler that does not accept the newest arch keeps the arch set it
    # does accept: the newest one is left out instead of being emitted
    # (sm_90 is no longer served by the arch of sm_89).
    opts._supported_ppu_archs_cache = frozenset(
        ['ppu_10', 'ppu_15', 'vm_10', 'vm_15'])
    expect(
        "sm_90 on a compiler without the newest arch selects nothing",
        translate_nvcc_options(["-arch=sm_90"]),
        [],
    )
    expect(
        "compute_90 on a compiler without the newest arch selects nothing",
        translate_nvcc_options(["-arch=compute_90a"]),
        [],
    )
    expect(
        "lto_90 on a compiler without the newest arch keeps -dlto",
        translate_nvcc_options(["-gencode", "arch=compute_90,code=lto_90"]),
        ["-dlto"],
    )
    expect(
        "arch=all on a compiler without the newest arch",
        translate_nvcc_options(["-arch=all"]),
        ["-arch=ppu_10", "-arch=ppu_15"],
    )
    expect(
        "arch=all-major on a compiler without the newest arch",
        translate_nvcc_options(["-arch=all-major"]),
        ["-arch=ppu_10", "-arch=ppu_15"],
    )
    expect(
        "-ptx for sm_90 on a compiler without the newest arch",
        translate_nvcc_options(["-ptx", "-arch=sm_90"]),
        ["-llir"],
    )
    expect(
        "extra archs the compiler accepts are kept",
        translate_nvcc_options(["-gencode", "arch=compute_80,code=sm_80"]),
        ["-arch=ppu_10", "-arch=ppu_15"],
    )
    opts._supported_ppu_archs_cache = frozenset(['ppu_10', 'vm_10'])
    expect(
        "extra archs the compiler rejects are left out",
        translate_nvcc_options(["-gencode", "arch=compute_80,code=sm_80"]),
        ["-arch=ppu_10"],
    )
    opts._supported_ppu_archs_cache, opts._supported_ppu_archs_queried = saved_archs

    # The accepted archs come from 'hgcc -arch-ls' and 'hgcc -code-ls'; a
    # compiler that cannot list them leaves every arch accepted.
    with patch.object(opts, "_find_hgcc", return_value=None):
        expect("archs without a compiler", opts._query_supported_ppu_archs(), None)
    for outputs, wanted in [
        (["vm_10\nvm_17\n", "ppu_10 ppu_17\n"],
         frozenset(['vm_10', 'vm_17', 'ppu_10', 'ppu_17'])),
        (["vm_10 garbage\n", ""], frozenset(['vm_10'])),
        (["", ""], None),
    ]:
        with patch.object(opts, "_find_hgcc", return_value="hgcc"), \
                patch.object(opts.subprocess, "run",
                             side_effect=[SimpleNamespace(returncode=0, stdout=o)
                                          for o in outputs]):
            expect("archs listed by the compiler: %r" % outputs,
                   opts._query_supported_ppu_archs(), wanted)
    with patch.object(opts, "_find_hgcc", return_value="hgcc"), \
            patch.object(opts.subprocess, "run",
                         return_value=SimpleNamespace(returncode=1, stdout="")):
        expect("compiler listing fails", opts._query_supported_ppu_archs(), None)

    # ignored flags, with and without values, long and short
    expect(
        "ignored with value (short)",
        translate_nvcc_options(["--diag-suppress", "1234", "-Wno-deprecated-declarations"]),
        [],
    )
    expect(
        "ignored joined form",
        translate_nvcc_options(["--diag-suppress=1234"]),
        [],
    )

    # -Xcompiler value forwarded raw (hgcc splits commas itself)
    expect(
        "Xcompiler raw value",
        translate_nvcc_options(["-Xcompiler", "-fPIC,-std=c++17"]),
        ["-Xcompiler", "-fPIC,-std=c++17"],
    )

    # whole option string input (shlex-split)
    expect(
        "string input",
        translate_nvcc_options("-O3 -std=c++17 -Xptxas -v,--register-usage-level=10 -Wno-deprecated-declarations"),
        ["-O3", "-std=c++17", "--llvm-options", "--resource-usage"],
    )

    # repeated -Xptxas occurrences accumulate
    expect(
        "repeated occurrences",
        translate_nvcc_options(["-Xptxas", "-v", "-Xptxas", "-dlcm=cg"]),
        ["--llvm-options", "--resource-usage", "--llvm-options", "-ppu-dlcm=2"],
    )

    # mixed comma lists: dropped keys must not swallow the other elements,
    # and dimension operands stay with their key in both orderings
    expect(
        "comma list maxrregcount then -v",
        translate_nvcc_options(["-Xptxas=--maxrregcount=64,-v"]),
        ["--llvm-options", "-ppu-max-vreg-count=64", "--llvm-options", "--resource-usage"],
    )
    expect(
        "comma list dropped key then -v",
        translate_nvcc_options(["-Xptxas=--register-usage-level=10,-v"]),
        ["--llvm-options", "--resource-usage"],
    )
    expect(
        "comma list -v then multi-dim maxntid",
        translate_nvcc_options(["-Xptxas=-v,--maxntid=128,4"]),
        ["--llvm-options", "--resource-usage"],
    )
    expect(
        "comma list multi-dim maxntid then -v",
        translate_nvcc_options(["-Xptxas=--maxntid=128,4,-v"]),
        ["--llvm-options", "--resource-usage"],
    )

    # operand-taking keys pair with a following bare value, in every form
    # nvcc accepts: separated, comma-joined, and across repeated occurrences
    expect(
        "operand paired after key",
        translate_nvcc_options(["-Xptxas", "--maxrregcount", "64", "-c", "a.cu"]),
        ["-c", "a.cu", "--llvm-options", "-ppu-max-vreg-count=64"],
    )
    expect(
        "operand paired via comma",
        translate_nvcc_options(["-Xptxas=--maxrregcount,64"]),
        ["--llvm-options", "-ppu-max-vreg-count=64"],
    )
    expect(
        "operand paired across occurrences",
        translate_nvcc_options(["-Xptxas", "--maxrregcount", "-Xptxas", "64"]),
        ["--llvm-options", "-ppu-max-vreg-count=64"],
    )
    expect(
        "maxntid separated operand",
        translate_nvcc_options(["-Xptxas", "--maxntid", "128"]),
        ["--llvm-options", "-ppu-maxntid=128"],
    )

    # space-separated option list inside one value, like a quoted -Xptxas arg
    expect(
        "space-separated list value",
        translate_nvcc_options("-Xptxas '-v -w'"),
        ["--llvm-options", "--resource-usage", "--llvm-options", "--no-warn"],
    )

    # --options-file contents are spliced in and translated
    optfile = os.path.join(tmp, "nvcc.opts")
    with open(optfile, "w") as fh:
        fh.write("-Xptxas -v\n-O3 -std=c++14\n")
    expect(
        "options-file contents spliced in",
        translate_nvcc_options(["-optf", optfile, "-c", "a.cu"]),
        ["-O3", "-std=c++14", "-c", "a.cu", "--llvm-options", "--resource-usage"],
    )
    expect(
        "options-file joined spelling",
        translate_nvcc_options(["--options-file=" + optfile, "-c", "a.cu"]),
        ["-O3", "-std=c++14", "-c", "a.cu", "--llvm-options", "--resource-usage"],
    )
    try:
        translate_nvcc_options(["-optf", os.path.join(tmp, "missing.opts")])
        failures.append("options-file missing file: no error raised")
    except FileNotFoundError:
        pass

    # repeated values dedupe across occurrences, long/short spellings alike;
    # a repeated setting keeps its final value (hgcc rejects repeats)
    expect(
        "duplicate -v across spellings deduped",
        translate_nvcc_options(["-Xptxas", "-v", "--ptxas-options=-v", "-Xptxas", "-v"]),
        ["--llvm-options", "--resource-usage"],
    )
    expect(
        "repeated setting keeps final value",
        translate_nvcc_options(["-Xptxas=-dlcm=cg,-dlcm=ca,-dlcm=cg"]),
        ["--llvm-options", "-ppu-dlcm=2"],
    )
    expect(
        "distinct settings survive",
        translate_nvcc_options(["-Xptxas", "-v", "-Xptxas", "-dlcm=cg"]),
        ["--llvm-options", "--resource-usage", "--llvm-options", "-ppu-dlcm=2"],
    )

    # forwarding flags registered with their operand
    expect(
        "Xpreprocessor forwards operand",
        translate_nvcc_options(["-Xpreprocessor", "-DFOO=1", "-c", "a.cu"]),
        ["-Xpreprocess", "-DFOO=1", "-c", "a.cu"],
    )

    # restored exported entries
    expect(
        "device-debug mapping restored",
        translate_nvcc_options(["--device-debug"]),
        ["-G", "-D__CUDACC_DEBUG__"],
    )
    expect(
        "relocatable-link mapping restored",
        translate_nvcc_options(["--relocatable-link"]),
        ["-r"],
    )
    expect(
        "dopt mapping restored",
        translate_nvcc_options(["--dopt", "on"]),
        ["-dopt", "3"],
    )

    # an exact value_map key containing a comma wins over list splitting
    import sailify.nvcc_hgcc_options as optmod
    optmod.NVCC_HGCC_OPTIONS["--ptxas-options"]["value_map"]["-v,-w"] = "--resource-usage"
    optmod._OPTION_LOOKUP = None
    try:
        expect(
            "exact whole-value beats splitting",
            translate_nvcc_options(["-Xptxas=-v,-w"]),
            ["--llvm-options", "--resource-usage"],
        )
    finally:
        del optmod.NVCC_HGCC_OPTIONS["--ptxas-options"]["value_map"]["-v,-w"]
        optmod._OPTION_LOOKUP = None

    # direct mappings
    expect(
        "direct mappings",
        translate_nvcc_options(["--cubin", "--expt-extended-lambda"]),
        ["-hgbin", "--extended-lambda", "-D__CUDACC_EXTENDED_LAMBDA__"],
    )
    expect(
        "allow-unsupported-compiler",
        translate_nvcc_options(["--allow-unsupported-compiler"]),
        ["-Xpreprocess", "-D__NV_NO_HOST_COMPILER_CHECK=1"],
    )
    return failures


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args(argv)

    tmp = tempfile.mkdtemp(prefix="sailify_api_patterns_")
    npass = 0
    nfail = 0
    try:
        for name, fn in [
            ("pytorch_codegen_string_conversion", test_pytorch_codegen_string_conversion),
            ("pytorch_write_compat_wrapper_header", lambda: test_write_compat_wrapper_header(tmp)),
            ("pccl_version_detection_and_defaults", lambda: test_pccl_version_detection_and_defaults(tmp)),
            ("sglang_jit_mirror_inplace", lambda: test_sglang_jit_mirror(tmp)),
            ("pytorch_cpp_extension_jit", lambda: test_pytorch_cpp_extension_jit(tmp)),
            ("jit_rerun_inject_recursion", lambda: test_jit_rerun_inject_recursion(tmp)),
            ("sglang_aot_preprocessor_direct", lambda: test_sglang_aot_preprocessor_direct(tmp)),
            ("sdk_version_mapping_registry", test_sdk_version_mapping_registry),
            ("sdk222_erf_direct", lambda: test_sdk222_erf_direct(tmp)),
            ("conditional_identifier_include_mask", lambda: test_conditional_identifier_include_mask(tmp)),
            ("sdk222_erf_entry_points", lambda: test_sdk222_erf_entry_points(tmp)),
            ("pccl23_api_mappings", lambda: test_pccl23_api_mappings(tmp)),
            ("sdk23_include_version_matrix", test_sdk23_include_version_matrix),
            ("sdk23_sail_migration", lambda: test_sdk23_sail_migration(tmp)),
            ("include_next_conversion", lambda: test_include_next_conversion(tmp)),
            ("include_comment_splice_operands", lambda: test_include_comment_splice_operands(tmp)),
            ("has_include_literal_operands", lambda: test_has_include_literal_operands(tmp)),
            ("sdk23_compat_shims", lambda: test_sdk23_compat_shims(tmp)),
            ("sdk_fallback_headers", lambda: test_sdk_fallback_headers(tmp)),
            ("sdk23_occupancy_enum_renames", lambda: test_sdk23_occupancy_enum_renames(tmp)),
            ("sdk_versions_with_compat_disabled", lambda: test_sdk_versions_with_compat_disabled(tmp)),
            ("sdk_direct_concurrent_versions", lambda: test_sdk_direct_concurrent_versions(tmp)),
            ("sdk_future_registry_groups", lambda: test_sdk_future_registry_groups(tmp)),
            ("versioned_runtime_api_conversion", lambda: test_versioned_runtime_api_conversion(tmp)),
            ("nvcc_flag_mapping", lambda: test_nvcc_flag_mapping(tmp)),
        ]:
            try:
                failures = fn()
            except Exception as exc:
                failures = ["exception: %r" % (exc,)]
            if failures:
                nfail += 1
                for f in failures:
                    print("FAIL api_pattern " + name + ": " + f)
            else:
                npass += 1
                print("PASS api_pattern " + name)
    finally:
        if args.keep:
            print("artifacts kept under: " + tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    return _report(npass, nfail)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
