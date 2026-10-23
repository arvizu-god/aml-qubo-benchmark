"""Fast environment smoke test for the public replication package.

Checks, in order:
  1. required third-party imports (numpy, pandas, networkx, matplotlib,
     dimod, dwave.samplers, pulp);
  2. the optional exact-certificate backend (highspy). Without it, MILP
     falls back to CBC and NO optimality certificate can be issued
     (`proved_optimal` stays False everywhere);
  3. local project imports (catches missing files immediately);
  4. presence of the shipped data and frozen result artifacts;
  5. a miniature end-to-end solve: generate -> G' -> anomaly QUBO -> SA.

Exit code 0 means the environment can run every classical experiment in
REPRODUCE.md. ORBIT (the proprietary p-bit backend used during the Trinity
Challenge) is intentionally NOT checked: it is not part of this public
package, and every script treats it as an optional backend.

With --report it first writes results/revision/environment_report.txt: CPU
model, physical/logical cores, RAM, OS, Python, exact package versions and
the CBC / HiGHS solver versions (reviewer comment C9). Standard library only;
Windows reads the registry / ctypes, macOS sysctl, Linux /proc. Any field that
cannot be read is written as "unknown". The checks then run as usual.

Usage:  python environment_check.py
        python environment_check.py --report
"""
from __future__ import annotations

import argparse
import datetime
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

REPORT_PATH = Path("results/revision/environment_report.txt")
REPORT_PACKAGES = [("numpy", "numpy"), ("pandas", "pandas"),
                   ("networkx", "networkx"), ("matplotlib", "matplotlib"),
                   ("dimod", "dimod"), ("dwave-samplers", "dwave.samplers"),
                   ("pulp", "pulp"), ("highspy", "highspy")]


def fail(msg: str) -> None:
    print(f"FAIL  {msg}")
    sys.exit(1)


def ok(msg: str) -> None:
    print(f"ok    {msg}")


# ---------------------------------------------------------------------------
# --report: hardware, OS and exact versions (C9). Every probe returns None on
# failure so one unreadable field never breaks the report.
# ---------------------------------------------------------------------------
def _run(cmd: list[str], stdin: str | None = None) -> str | None:
    try:
        out = subprocess.run(cmd, input=stdin, capture_output=True, text=True,
                             timeout=30)
    except Exception:
        return None
    return (out.stdout or "") + (out.stderr or "")


def _wmic(cls: str, prop: str) -> str | None:
    """First non-header value of `wmic <cls> get <prop>` (absent on recent
    Windows builds, hence only a fallback)."""
    out = _run(["wmic", cls, "get", prop])
    if not out:
        return None
    vals = [ln.strip() for ln in out.splitlines()
            if ln.strip() and ln.strip() != prop]
    return vals[0] if vals else None


def _cpu_name() -> str | None:
    system = platform.system()
    if system == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except Exception:
            return _wmic("cpu", "Name")
    if system == "Darwin":
        out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        return out.strip() if out and out.strip() else None
    if system == "Linux":
        try:
            for ln in Path("/proc/cpuinfo").read_text().splitlines():
                if ln.lower().startswith(("model name", "hardware")):
                    return ln.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or None


def _physical_cores() -> int | None:
    system = platform.system()
    if system == "Windows":
        try:
            # GetLogicalProcessorInformationEx(RelationProcessorCore) returns one
            # variable-size record per physical core; walk them by their Size.
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.windll.kernel32
            size = wintypes.DWORD(0)
            k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))
            buf = ctypes.create_string_buffer(size.value)
            if not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(size)):
                raise OSError("GetLogicalProcessorInformationEx failed")
            n, off = 0, 0
            while off < size.value:
                n += 1
                off += int.from_bytes(buf.raw[off + 4:off + 8], "little")
            return n or None
        except Exception:
            val = _wmic("cpu", "NumberOfCores")
            return int(val) if val and val.isdigit() else None
    if system == "Darwin":
        out = _run(["sysctl", "-n", "hw.physicalcpu"])
        return int(out.strip()) if out and out.strip().isdigit() else None
    if system == "Linux":
        try:
            cores, phys = set(), None
            for ln in Path("/proc/cpuinfo").read_text().splitlines():
                if ln.startswith("physical id"):
                    phys = ln.split(":", 1)[1].strip()
                elif ln.startswith("core id"):
                    cores.add((phys, ln.split(":", 1)[1].strip()))
            return len(cores) or None
        except Exception:
            return None
    return None


def _ram_gb() -> float | None:
    system = platform.system()
    if system == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            return st.ullTotalPhys / 1024**3
        except Exception:
            return None
    if system == "Darwin":
        out = _run(["sysctl", "-n", "hw.memsize"])
        return int(out.strip()) / 1024**3 if out and out.strip().isdigit() else None
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except Exception:
        return None


def _os_string() -> str:
    system = platform.system()
    if system == "Windows":
        rel, ver, _, _ = platform.win32_ver()
        try:
            edition = platform.win32_edition()
        except Exception:
            edition = ""
        return f"Windows {rel} {edition} (build {ver})".replace("  ", " ")
    if system == "Darwin":
        return f"macOS {platform.mac_ver()[0]} ({platform.machine()})"
    if system == "Linux":
        try:
            name = platform.freedesktop_os_release().get("PRETTY_NAME", "Linux")
        except Exception:
            name = "Linux"
        return f"{name} (kernel {platform.release()}, {platform.machine()})"
    return platform.platform()


def _pkg_version(dist: str, module: str) -> list[str]:
    """Version of the copy Python actually imports, and where it lives. Pip
    metadata alone can lie: a stale dist-info, or a user site-packages copy
    shadowing the environment's, reports a version that is not the one loaded.
    Every other installed copy is listed so the shadowing is visible."""
    import importlib
    from importlib.metadata import distributions
    try:
        mod = importlib.import_module(module)
    except Exception:
        return ["not installed"]
    pkg_dir = Path(mod.__file__).resolve().parent
    site = pkg_dir.parents[module.count(".")]
    loaded = getattr(mod, "__version__", None)
    copies = sorted({(d.version, str(Path(d.locate_file("")).resolve()))
                     for d in distributions()
                     if (d.metadata["Name"] or "").lower().replace("_", "-") == dist})
    if loaded is None:
        here = [v for v, loc in copies if Path(loc) == site]
        loaded = here[0] if len(here) == 1 else "unknown"
    out = [f"{loaded}  (imported from {site})"]
    out += [f"  also installed: {v} ({loc})" for v, loc in copies
            if not (v == loaded and Path(loc) == site)]
    return out


def _cbc_version() -> str | None:
    try:
        import pulp
        path = str(Path(pulp.PULP_CBC_CMD(msg=False).path).resolve())
    except Exception:
        return None
    out = _run([path], stdin="quit\n")
    m = re.search(r"Version:\s*(\S+)", out or "")
    return f"{m.group(1)} ({path})" if m else None


def _highs_version() -> str | None:
    try:
        import highspy
        h = highspy.Highs()
        try:
            return str(h.version())
        except Exception:
            return f"{h.versionMajor()}.{h.versionMinor()}.{h.versionPatch()}"
    except Exception:
        return None


def _user_site() -> str:
    """Whether the per-user site-packages is on sys.path. When it is, packages
    there shadow the environment's own copies."""
    import site
    user = site.getusersitepackages()
    if not site.ENABLE_USER_SITE or user not in sys.path:
        return "disabled"
    return f"ENABLED ({user}, exists={Path(user).is_dir()})"


def write_report(path: Path = REPORT_PATH) -> Path:
    def show(v, fmt=str):
        return "unknown" if v is None else fmt(v)

    lines = [
        "Environment report (environment_check.py --report)",
        f"generated: {datetime.datetime.now().isoformat(timespec='seconds')}",
        "",
        "[hardware]",
        f"cpu_model:       {show(_cpu_name())}",
        f"physical_cores:  {show(_physical_cores())}",
        f"logical_cores:   {show(os.cpu_count())}",
        f"ram_total_gb:    {show(_ram_gb(), lambda x: f'{x:.1f}')}",
        "",
        "[software]",
        f"os:              {_os_string()}",
        f"python:          {platform.python_version()} "
        f"({platform.python_implementation()}, {sys.executable})",
        f"user_site:       {_user_site()}",
        "",
        "[packages]",
    ]
    for dist, module in REPORT_PACKAGES:
        first, *rest = _pkg_version(dist, module)
        lines += [f"{dist + ':':<17}{first}"] + [" " * 17 + r for r in rest]
    lines += [
        "",
        "[solvers]",
        f"cbc:             {show(_cbc_version())}",
        f"highs:           {show(_highs_version())}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    # 1. third-party imports -------------------------------------------------
    try:
        import numpy as np
        import pandas as pd            # noqa: F401
        import networkx as nx          # noqa: F401
        import matplotlib
        matplotlib.use("Agg")
        import dimod                   # noqa: F401
        from dwave.samplers import SimulatedAnnealingSampler  # noqa: F401
        import pulp                    # noqa: F401
    except ImportError as e:
        fail(f"missing dependency: {e}\n      pip install -r requirements.txt")
    ok("third-party imports (numpy, pandas, networkx, matplotlib, dimod, "
       "dwave-samplers, pulp)")

    # 2. optional certificate backend ----------------------------------------
    try:
        import highspy                 # noqa: F401
        ok("highspy present: MILP optimality certificates available")
    except ImportError:
        print("WARN  highspy missing: exact.py falls back to CBC and cannot "
              "issue optimality certificates (proved_optimal stays False). "
              "pip install highspy")

    # 3. project imports ------------------------------------------------------
    try:
        import data_generator          # noqa: F401
        import to_network              # noqa: F401
        import graph                   # noqa: F401
        import qubo                    # noqa: F401
        import solve                   # noqa: F401
        import solvers                 # noqa: F401
        import baselines               # noqa: F401
        import exact                   # noqa: F401
        import pipeline                # noqa: F401
        import benchmark               # noqa: F401
        from seeds import TUNING_SEEDS, TEST_SEEDS
        assert set(TUNING_SEEDS).isdisjoint(TEST_SEEDS)
    except Exception as e:
        fail(f"project import failed: {e}")
    ok("project imports and disjoint seed pools")

    # 4. shipped artifacts ----------------------------------------------------
    required = [
        "data/transactions.csv",
        "data/labels.csv",
        "results/benchmark_results.csv",
        "results/master_table.csv",
    ]
    for rel in required:
        if not Path(rel).exists():
            fail(f"missing shipped artifact: {rel} (run from the repo root)")
    ok("shipped data and frozen result tables present")

    if not Path("ibm/transactions.csv").exists():
        print("note  ibm/ data absent: the AMLSim CSVs are not redistributed. "
              "See ibm/README.md to regenerate them; the IBM experiment is "
              "skipped until they are in place.")

    # 5. miniature end-to-end solve -------------------------------------------
    # generate -> G' -> anomaly objective -> SA, via the same entry points the
    # benchmark uses (benchmark.make_instance + solvers.sa_solve).
    from benchmark import Cell, make_instance
    from solvers import sa_solve

    inst = make_instance(Cell(2.0, 0.10, 1), seed=100)
    res = sa_solve(inst.W_anom, inst.k, num_reads=30, num_sweeps=200, seed=0)
    hit = len(set(res.S) & inst.ring)
    ok(f"miniature solve completed (N={inst.toy.params.N}, k={inst.k}, "
       f"|S|={len(res.S)}, feasible={res.feasible}, "
       f"ring overlap {hit}/{len(inst.ring)})")

    print("\nPASS  environment ready for the classical replication workflow")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", action="store_true",
                    help=f"also write {REPORT_PATH.as_posix()}")
    if ap.parse_args().report:
        print(f"wrote {write_report().as_posix()}\n")
    main()
