# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Build the optional native C++20/nanobind SfM accelerator extension."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / "build"


def _find_vcvars64() -> Path | None:
    if sys.platform != "win32":
        return None
    program_files = [
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        os.environ.get("ProgramFiles", r"C:\Program Files"),
    ]
    vswhere = Path(program_files[0]) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.is_file():
        res = subprocess.run(
            [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
            capture_output=True, text=True, check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            cand = Path(res.stdout.strip().splitlines()[0]) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if cand.is_file():
                return cand
    for base in program_files:
        for year in ("2022", "2019", "2026"):
            for edition in ("Community", "Professional", "Enterprise", "BuildTools"):
                cand = Path(base) / "Microsoft Visual Studio" / year / edition / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.is_file():
                    return cand
    return None


def main() -> None:
    need_configure = "--clean" in sys.argv or not (BUILD_DIR / "build.ninja").is_file()
    if "--clean" in sys.argv and BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR, ignore_errors=True)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cmake = shutil.which("cmake") or r"C:\Program Files\CMake\bin\cmake.exe"
    ninja = shutil.which("ninja")

    cfg_cmd = [
        cmake,
        "-S", str(ROOT),
        "-B", str(BUILD_DIR),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_POLICY_DEFAULT_CMP0141=NEW",
        "-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded",
        f"-DPython_EXECUTABLE={sys.executable}",
    ]
    if ninja:
        cfg_cmd.extend(["-G", "Ninja"])
    bld_cmd = [cmake, "--build", str(BUILD_DIR), "--config", "Release"]

    if sys.platform == "win32":
        vcvars = _find_vcvars64()
        if vcvars is None:
            raise RuntimeError("Visual Studio vcvars64.bat not found")
        lines = [
            "@echo off",
            f'call "{vcvars}"',
            "if errorlevel 1 exit /b 1",
        ]
        if need_configure:
            lines.append(subprocess.list2cmdline(cfg_cmd))
            lines.append("if errorlevel 1 exit /b 1")
        lines.append(subprocess.list2cmdline(bld_cmd))
        lines.append("if errorlevel 1 exit /b 1")
        cmd_file = BUILD_DIR / "run_build.cmd"
        cmd_file.write_text("\n".join(lines) + "\n", encoding="ascii")
        proc = subprocess.run(["cmd.exe", "/d", "/c", str(cmd_file)], check=False)
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
    else:
        subprocess.run(cfg_cmd, check=True)
        subprocess.run(bld_cmd, check=True)

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if sys.platform == "win32" else ".so")
    built = list(BUILD_DIR.rglob(f"perf_gs_sfm_cpp*{ext_suffix}"))
    if not built:
        built = list(BUILD_DIR.rglob("perf_gs_sfm_cpp*.pyd")) + list(BUILD_DIR.rglob("perf_gs_sfm_cpp*.so"))
    if not built:
        raise FileNotFoundError(f"Built module not found under {BUILD_DIR}")
    src_bin = max(built, key=lambda p: p.stat().st_mtime)

    site_pkg = Path(sysconfig.get_paths()["purelib"])
    dst_site = site_pkg / src_bin.name
    shutil.copy2(src_bin, dst_site)
    print(f"Built and installed {src_bin} -> {dst_site}")


if __name__ == "__main__":
    main()
