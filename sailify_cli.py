#!/usr/bin/env python3
"""
sailify_cli — Command-line interface for generic CUDA→PPU source conversion.

Usage:
    sailify /path/to/cuda/project
    sailify /path/to/cuda/project --output-directory /path/to/output
"""

import os
import sys
import json
import argparse
import logging


def main():
    parser = argparse.ArgumentParser(
        description="Convert CUDA source code to PPU source code."
    )
    parser.add_argument(
        "project_directory", nargs="?", type=str, default=None,
        help="Root directory of the CUDA project to convert.",
    )
    parser.add_argument(
        "--output-directory", type=str, default=None,
        help="Where to write converted files (default: in-place).",
    )
    parser.add_argument(
        "--excludes", nargs="*", default=[],
        help="Directories to exclude from conversion (relative to project root).",
    )
    parser.add_argument(
        "--includes", nargs="*", default=None,
        help="Glob patterns for files to include.",
    )
    parser.add_argument(
        "--ignores", nargs="*", default=None,
        help="Glob patterns for files to ignore.",
    )
    parser.add_argument(
        "--custom-map-json", type=str, default="",
        help="Path to a JSON file with extra CUDA→PPU mappings.",
    )
    parser.add_argument(
        "--extra-mapping", type=str, default="",
        help="Path to a JSON file with extra string-to-string mappings "
             "(array of [pattern, replacement] pairs).",
    )
    parser.add_argument(
        "--config-json", type=str, default=None,
        help="Path to a JSON config file with all options.",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose logging.",
    )
    parser.add_argument(
        "--backup", action="store_true", default=False,
        help="Create .bak backup files before in-place conversion.",
    )
    parser.add_argument(
        "--no-ppu-compat", action="store_false", dest="install_ppu_compat",
        help="Skip generating .ppu_compat/ compat headers.",
    )
    parser.add_argument(
        "--ppu-compat-dir", type=str, default="",
        help="Directory for .ppu_compat headers (default: <output>/.ppu_compat).",
    )
    parser.add_argument(
        "--inject-compat-include", action="store_true", default=False,
        help="Prepend '#include <.ppu_compat/compatible_wrapper.h>' to every converted "
             "header (.h/.hpp/.cuh). The include search path must then point "
             "at the parent of .ppu_compat (e.g. -I<output> instead of -I<output>/.ppu_compat).",
    )
    parser.add_argument(
        "--inject-compat-include-ignore", dest="inject_compat_include_ignores",
        nargs="*", default=None,
        help="Glob patterns (relative to project root) of headers exempt from "
             "--inject-compat-include. Repeatable.",
    )
    # Version parameters
    parser.add_argument(
        "--cuda-version", type=str, default=None,
        help="CUDA version for COMPATIBLE_VERSION macro (e.g. 13.0.0).",
    )
    parser.add_argument(
        "--cublas-version", type=str, default=None,
        help="cuBLAS version for COMPATIBLE_BLAS_VERSION macro (e.g. 13.0.0).",
    )
    parser.add_argument(
        "--cufft-version", type=str, default=None,
        help="cuFFT version for COMPATIBLE_FFT_VERSION macro (e.g. 12.0.0).",
    )
    parser.add_argument(
        "--curand-version", type=str, default=None,
        help="cuRAND version for COMPATIBLE_RAND_VERSION macro (e.g. 10.4.0).",
    )
    parser.add_argument(
        "--cusparse-version", type=str, default=None,
        help="cuSPARSE version for COMPATIBLE_SPARSE_VERSION macro (e.g. 12.0.0).",
    )
    parser.add_argument(
        "--cusolver-version", type=str, default=None,
        help="cuSOLVER version for COMPATIBLE_SOLVER_VERSION macro (e.g. 12.0.3).",
    )
    parser.add_argument(
        "--cudnn-version", type=str, default=None,
        help="cuDNN version for COMPATIBLE_DNN_VERSION macro (e.g. 8.9.5).",
    )
    parser.add_argument(
        "--nccl-version", type=str, default=None,
        help="NCCL version for COMPATIBLE_NCCL_VERSION macro (e.g. 2.27.3). "
             "Defaults from the detected PCCL version when omitted.",
    )
    parser.add_argument(
        "--video-version", type=str, default=None,
        help="Video Codec SDK version for COMPATIBLE_VIDEO_VERSION macro (e.g. 13.0.19).",
    )
    parser.add_argument(
        "--cupti-version", type=int, default=None,
        help="CUPTI API version number for COMPATIBLE_CUPTI_VERSION macro (e.g. 130000).",
    )
    parser.add_argument(
        "--npp-version", type=str, default=None,
        help="NPP version for compatiblePpGetLibVersion (e.g. 13.0.50).",
    )
    parser.add_argument(
        "--ppu-sdk-version", type=str, default=None,
        help="PPU SDK version for conditional fixups (e.g. 2.2, 2v2 or "
             "2.1.1). Auto-detected from `hgcc --version` when omitted.",
    )
    parser.add_argument(
        "--stub-probe", choices=("on", "off"), default=None,
        help="Probe the installed SDK and stub only APIs it does not "
             "export (default). 'off' emits every unsupported_apis.json "
             "entry with its version gate.",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    # Load from config JSON if provided
    project_directory = args.project_directory
    output_directory = args.output_directory
    excludes = args.excludes
    includes = args.includes
    ignores = args.ignores
    custom_map_json = args.custom_map_json
    extra_mapping = args.extra_mapping
    backup = args.backup
    inject_compat_include = args.inject_compat_include
    inject_compat_include_ignores = args.inject_compat_include_ignores
    version_config = {}
    ppu_sdk_version_raw = None
    stub_probe = None

    if args.config_json:
        if not os.path.isfile(args.config_json):
            print(f"ERROR: Config file not found: {args.config_json}", file=sys.stderr)
            sys.exit(1)
        with open(args.config_json) as fh:
            cfg = json.load(fh)

        config_dir = os.path.dirname(os.path.abspath(args.config_json))
        if project_directory is None:
            project_directory = cfg.get("project_directory")
        if project_directory:
            project_directory = os.path.join(config_dir, project_directory)
        if "output_directory" in cfg and cfg["output_directory"]:
            output_directory = os.path.join(config_dir, cfg["output_directory"])
        excludes = cfg.get("excludes", [])
        includes = cfg.get("includes")
        ignores = cfg.get("ignores")
        backup = cfg.get("backup", backup)
        inject_compat_include = inject_compat_include or bool(
            cfg.get("inject_compat_include", False)
        )
        if inject_compat_include_ignores is None:
            inject_compat_include_ignores = cfg.get(
                "inject_compat_include_ignores", []
            )
        if "custom_map_json" in cfg and cfg["custom_map_json"]:
            custom_map_json = os.path.join(config_dir, cfg["custom_map_json"])
        if "extra_mapping" in cfg and cfg["extra_mapping"]:
            extra_mapping = os.path.join(config_dir, cfg["extra_mapping"])
        if "version_config" in cfg and cfg["version_config"]:
            version_config.update(cfg["version_config"])
        if cfg.get("ppu_sdk_version"):
            ppu_sdk_version_raw = str(cfg["ppu_sdk_version"])
        if "stub_probe" in cfg and cfg["stub_probe"] is not None:
            value = cfg["stub_probe"]
            if isinstance(value, str):
                if value.lower() not in ("on", "off"):
                    parser.error(
                        f"Invalid stub_probe in config JSON: {value!r} "
                        "(expected 'on' or 'off')"
                    )
                stub_probe = value.lower() == "on"
            else:
                stub_probe = bool(value)

    # Build version config from CLI args (overrides JSON)
    if args.cuda_version:
        version_config["cuda"] = args.cuda_version
    if args.cublas_version:
        version_config["cublas"] = args.cublas_version
    if args.cufft_version:
        version_config["cufft"] = args.cufft_version
    if args.curand_version:
        version_config["curand"] = args.curand_version
    if args.cusparse_version:
        version_config["cusparse"] = args.cusparse_version
    if args.cusolver_version:
        version_config["cusolver"] = args.cusolver_version
    if args.cudnn_version:
        version_config["cudnn"] = args.cudnn_version
    if args.nccl_version:
        version_config["nccl"] = args.nccl_version
    if args.video_version:
        version_config["video"] = args.video_version
    if args.cupti_version is not None:
        version_config["cupti"] = args.cupti_version
    if args.npp_version:
        version_config["npp"] = args.npp_version
    if not version_config:
        version_config = None

    # PPU SDK version for conditional fixups: CLI wins over config JSON;
    # when unset, sailify() auto-detects it.
    ppu_sdk_version = None
    if args.ppu_sdk_version:
        ppu_sdk_version_raw = args.ppu_sdk_version
    if ppu_sdk_version_raw:
        from sailify.ppu_sdk_version import parse_version_string
        try:
            ppu_sdk_version = parse_version_string(ppu_sdk_version_raw)
        except ValueError as e:
            parser.error(str(e))

    # CLI --stub-probe wins over the config JSON; default is on.
    if args.stub_probe is not None:
        stub_probe = args.stub_probe == "on"
    if stub_probe is None:
        stub_probe = True

    if not project_directory:
        parser.error("project_directory or --config-json is required.")

    project_directory = os.path.abspath(project_directory)
    if not os.path.isdir(project_directory):
        print(f"ERROR: Project directory not found: {project_directory}", file=sys.stderr)
        sys.exit(1)

    # Run conversion
    from sailify.sailify_python import sailify

    results = sailify(
        project_directory=project_directory,
        output_directory=output_directory or "",
        excludes=excludes,
        includes=includes,
        ignores=ignores,
        custom_map_list=custom_map_json,
        extra_mapping=extra_mapping,
        version_config=version_config,
        backup=backup,
        install_ppu_compat=args.install_ppu_compat,
        ppu_compat_dir=args.ppu_compat_dir or "",
        inject_compat_include=inject_compat_include,
        inject_compat_include_ignores=inject_compat_include_ignores,
        verbose=args.verbose,
        ppu_sdk_version=ppu_sdk_version,
        stub_probe=stub_probe,
    )

    # Summary
    n_ok = sum(1 for r in results.values() if r.status == "ok")
    n_skip = sum(1 for r in results.values() if r.status == "skipped")
    print(f"sailify: {n_ok} files converted, {n_skip} files skipped.")


if __name__ == "__main__":
    main()
