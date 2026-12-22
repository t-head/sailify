"""Ground-truth check of the versioned mappings against the installed
PPU SDK and PCCL headers.  Destination symbols that exist nowhere in the
relevant header tree are exactly the class of bug code review kept finding
(plausible-looking names that no header defines).

SDK checks skip when no PPU SDK is available or the detected SDK is older
than 2.3.  PCCL checks are gated on the PCCL version alone, independently
of the PPU SDK, and resolve against the same single header tree that
production detection selects.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from sailify.cuda_to_ppu_mappings import (  # noqa: E402
    PCCL_2_3_IDENTIFIER_MAP,
    PCCL_2_3_INCLUDE_MAP,
    PCCL_2_3_INCLUDE_PREFIX_MAP,
    PPU_SDK_2_3_IDENTIFIER_MAP,
    PPU_SDK_2_3_RENAME_MAP,
    PPU_SDK_2_3_INCLUDE_PREFIX_MAP,
    PPU_SDK_RUNTIME_MAPPINGS,
)
from sailify.ppu_sdk_version import _find_pccl_header  # noqa: E402

IDENT = re.compile(r"^\w+$")
_TOKEN_RE = re.compile(r"[A-Za-z_]\w*")
_RELEASE_VER_RE = re.compile(r"Release version (\d+)\.(\d+)")
_HGGCRT_VER_RE = re.compile(r"hggcrt_version\s*:\s*v(\d+)")
_PCCL_VER_RE = re.compile(
    r"^\s*#\s*define\s+PCCL_(MAJOR|MINOR|PATCH)\s+(\d+)", re.MULTILINE
)


def _sdk_runtime_api_version(ppu_sdk):
    """hggcrt major version from VERSION.txt, or None when unreadable."""
    try:
        with open(os.path.join(ppu_sdk, "VERSION.txt"), errors="replace") as fh:
            m = _HGGCRT_VER_RE.search(fh.read())
    except OSError:
        return None
    return int(m.group(1)) if m else None


def _sdk_version_int(ppu_sdk):
    """(major, minor) -> int, or None when the version cannot be read."""
    hgcc = os.path.join(ppu_sdk, "bin", "hgcc")
    if not os.path.isfile(hgcc):
        return None
    try:
        proc = subprocess.run(
            [hgcc, "--version"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = _RELEASE_VER_RE.search(proc.stdout or "")
    if not m:
        return None
    return int(m.group(1)) * 10000 + int(m.group(2)) * 100


def _sdk_include_roots(ppu_sdk):
    roots = []
    for sub in ("targets/x86_64-linux/include", "include"):
        p = os.path.join(ppu_sdk, sub)
        if os.path.isdir(p):
            roots.append(p)
    return roots


def _collect_header_tokens(roots):
    tokens = set()
    for root in roots:
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                if f.endswith((".h", ".hpp", ".cuh")):
                    try:
                        with open(os.path.join(dirpath, f), errors="replace") as fh:
                            tokens.update(_TOKEN_RE.findall(fh.read()))
                    except OSError:
                        pass
    return tokens


def _pccl_version_from_header(header):
    try:
        with open(header, errors="replace") as fh:
            content = fh.read()
    except OSError:
        return None
    parts = {m.group(1): int(m.group(2))
             for m in _PCCL_VER_RE.finditer(content)}
    if all(k in parts for k in ("MAJOR", "MINOR", "PATCH")):
        return (parts["MAJOR"], parts["MINOR"], parts["PATCH"])
    return None


def _collect_pccl_tokens(root):
    tokens = set()
    paths = [os.path.join(root, "pccl.h"),
             os.path.join(root, "pccl_device.h")]
    devdir = os.path.join(root, "pccl_device")
    if os.path.isdir(devdir):
        for dirpath, _dirs, files in os.walk(devdir):
            paths.extend(os.path.join(dirpath, f) for f in files
                         if f.endswith((".h", ".hpp", ".cuh")))
    for path in paths:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, errors="replace") as fh:
                tokens.update(_TOKEN_RE.findall(fh.read()))
        except OSError:
            pass
    return tokens


def main():
    ppu_sdk = os.environ.get("PPU_SDK") or os.environ.get("PPU_PATH") or ""
    roots = _sdk_include_roots(ppu_sdk) if ppu_sdk else []
    npass = 0
    failures = []
    checked = 0
    sdk_checked = False
    pccl_checked = False

    if not roots:
        print("SKIP PPU SDK mapping checks (no PPU SDK; set PPU_SDK)")
    elif ((_sdk_version_int(ppu_sdk) or 0) < 20300):
        print("SKIP PPU SDK mapping checks (PPU SDK older than 2.3 or "
              "version unknown; 2v3 destinations only exist from 2v3 on)")
    else:
        sdk_checked = True
        tokens = _collect_header_tokens(roots)

        def _dest_present(dest):
            if dest in tokens:
                return True
            # X-macro families (SANITIZER_HGGC_CBID_*_API_##name) define their
            # identifiers by token pasting: validate the pieces instead.
            if dest.startswith("SANITIZER_HGGC_CBID_") and "_API_" in dest:
                head, _, suffix = dest.partition("_API_")
                return (head + "_API_") in tokens and suffix in tokens
            return False

        for dest in PPU_SDK_2_3_IDENTIFIER_MAP.values():
            if not IDENT.match(dest):
                continue  # namespaces (sail::thrust) and friends
            checked += 1
            if _dest_present(dest):
                npass += 1
            else:
                failures.append(dest)

        # Runtime-API-gated mappings are checked on their own runtime API line.
        api_version = _sdk_runtime_api_version(ppu_sdk)
        for _kind, _minimum, required_api, mapping in PPU_SDK_RUNTIME_MAPPINGS:
            if required_api != api_version:
                continue
            for dest in mapping.values():
                checked += 1
                if _dest_present(dest):
                    npass += 1
                else:
                    failures.append(dest)

        # Include destinations must resolve to real files under the SDK tree.
        for dest in PPU_SDK_2_3_RENAME_MAP.values():
            checked += 1
            found = any(os.path.isfile(os.path.join(r, dest)) for r in roots)
            if found:
                npass += 1
            else:
                failures.append(dest + " (missing file)")

        # Prefix destinations must resolve to real directories.
        for dest in PPU_SDK_2_3_INCLUDE_PREFIX_MAP.values():
            checked += 1
            found = any(os.path.isdir(os.path.join(r, dest.rstrip("/"))) for r in roots)
            if found:
                npass += 1
            else:
                failures.append(dest + " (missing directory)")

    # PCCL-backed mappings resolve against the same single header tree
    # production detection selects, which is versioned independently of
    # the PPU SDK.
    pccl_header = _find_pccl_header()
    if not pccl_header:
        print("SKIP PCCL mapping checks (no PCCL headers found)")
    elif (_pccl_version_from_header(pccl_header) or (0, 0, 0)) < (2, 3, 0):
        print("SKIP PCCL 2.3 mapping checks (PCCL version older than 2.3 "
              "or unknown)")
    else:
        pccl_checked = True
        pccl_root = os.path.dirname(pccl_header)
        pccl_tokens = _collect_pccl_tokens(pccl_root)
        for dest in PCCL_2_3_IDENTIFIER_MAP.values():
            if not IDENT.match(dest):
                continue
            checked += 1
            if dest in pccl_tokens:
                npass += 1
            else:
                failures.append(dest + " (missing in PCCL headers)")
        for dest in PCCL_2_3_INCLUDE_MAP.values():
            checked += 1
            found = os.path.isfile(os.path.join(pccl_root, dest))
            if found:
                npass += 1
            else:
                failures.append(dest + " (missing in PCCL include tree)")
        for dest in PCCL_2_3_INCLUDE_PREFIX_MAP.values():
            checked += 1
            found = os.path.isdir(os.path.join(pccl_root, dest.rstrip("/")))
            if found:
                npass += 1
            else:
                failures.append(dest + " (missing in PCCL include tree)")

    if not sdk_checked and not pccl_checked:
        print("MAPPING_INTEGRITY_SUMMARY pass=0 fail=0 skip=1")
        return 0
    for d in failures:
        print("FAIL integrity destination not in SDK headers: " + d)
    print("MAPPING_INTEGRITY_SUMMARY pass=%d fail=%d skip=0 (checked=%d)"
          % (npass, len(failures), checked))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
