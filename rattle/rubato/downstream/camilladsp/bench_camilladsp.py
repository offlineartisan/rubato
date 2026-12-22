#!/usr/bin/env python3
"""
CamillaDSP Downstream Benchmark Harness (Gates R, A, P, and M).

Runs unmodified CamillaDSP (`HEnquist/camilladsp@05e9cfcd`) on `RawFile -> File`
resampling configs (`resample_file.yml` style, stereo f64), swapping ONLY the
`rubato` crate via Cargo `[patch.crates-io]`:
  - stock:    unmodified CamillaDSP + unmodified rubato v1.0.1 (hand-written AVX+FMA)
  - rattle:   unmodified CamillaDSP + patched rubato -> proved 0-axiom librubato_rattle.so
  - backport: unmodified CamillaDSP + patched rubato -> pure-Rust Bucket-A AVX+FMA backport
  - profile:  unmodified CamillaDSP + stock rubato + nanosecond kernel timer (Gate P)
"""

import argparse
import ctypes
import fcntl
import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

DIR = Path(__file__).resolve().parent
WORK = DIR / "work"
BIN = WORK / "bin"
OUT = WORK / "out"
CONF = WORK / "configs"
REPO_ROOT = DIR.parents[3]
RATTLE_LIB_DIR = REPO_ROOT / "prototypes" / "bazel-bin" / "rubato"

WORKLOADS = [
    {
        "id": "accurate_44k_96k",
        "label": "AsyncSinc Accurate (Cubic, 256-tap, 44.1→96 kHz)",
        "resampler_yaml": "    type: AsyncSinc\n    profile: Accurate",
        "in_rate": 44100,
        "out_rate": 96000,
        "chunksize": 1024,
        "ported": True,
    },
    {
        "id": "accurate_44k_48k",
        "label": "AsyncSinc Accurate (Cubic, 256-tap, 44.1→48 kHz)",
        "resampler_yaml": "    type: AsyncSinc\n    profile: Accurate",
        "in_rate": 44100,
        "out_rate": 48000,
        "chunksize": 1024,
        "ported": True,
    },
    {
        "id": "fast_44k_96k",
        "label": "AsyncSinc Fast (Linear, 128-tap, 44.1→96 kHz)",
        "resampler_yaml": "    type: AsyncSinc\n    profile: Fast",
        "in_rate": 44100,
        "out_rate": 96000,
        "chunksize": 1024,
        "ported": True,
    },
    {
        "id": "poly_cubic_44k_96k",
        "label": "AsyncPoly Cubic (44.1→96 kHz)",
        "resampler_yaml": "    type: AsyncPoly\n    interpolation: Cubic",
        "in_rate": 44100,
        "out_rate": 96000,
        "chunksize": 1024,
        "ported": True,
    },
    {
        "id": "balanced_44k_96k",
        "label": "Control: AsyncSinc Balanced (Quadratic, 192-tap, 44.1→96 kHz)",
        "resampler_yaml": "    type: AsyncSinc\n    profile: Balanced",
        "in_rate": 44100,
        "out_rate": 96000,
        "chunksize": 1024,
        "ported": False,
    },
]


# ---------------------------------------------------------------------------
# Linux user-space perf_event_open PMU counters (inherit=1 across child procs)
# ---------------------------------------------------------------------------
class ChildPerfCounters:
    SYS_PERF_EVENT_OPEN = 298
    PERF_TYPE_HARDWARE = 0
    PERF_COUNT_HW_CPU_CYCLES = 0
    PERF_COUNT_HW_INSTRUCTIONS = 1
    PERF_EVENT_IOC_RESET = 0x2403
    PERF_EVENT_IOC_ENABLE = 0x2400
    PERF_EVENT_IOC_DISABLE = 0x2401

    def __init__(self):
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.fds = {}
        self.before = {}
        for name, cfg in [
            ("cycles", self.PERF_COUNT_HW_CPU_CYCLES),
            ("instructions", self.PERF_COUNT_HW_INSTRUCTIONS),
        ]:
            # disabled=1 (bit 0), inherit=1 (bit 1), exclude_kernel=1 (bit 5), exclude_hv=1 (bit 6)
            flags = (1 << 0) | (1 << 1) | (1 << 5) | (1 << 6)
            attr = struct.pack("IIQQQQQ", self.PERF_TYPE_HARDWARE, 128, cfg, 0, 0, 0, flags)
            attr += b"\x00" * (128 - len(attr))
            fd = self.libc.syscall(self.SYS_PERF_EVENT_OPEN, attr, 0, -1, -1, 0)
            if fd >= 0:
                self.fds[name] = fd

    def start(self):
        self.before.clear()
        for name, fd in self.fds.items():
            self.before[name] = struct.unpack("Q", os.read(fd, 8))[0]
            fcntl.ioctl(fd, self.PERF_EVENT_IOC_ENABLE, 0)

    def stop(self):
        out = {}
        for name, fd in self.fds.items():
            fcntl.ioctl(fd, self.PERF_EVENT_IOC_DISABLE, 0)
            after = struct.unpack("Q", os.read(fd, 8))[0]
            out[name] = max(0, after - self.before.get(name, 0))
        return out

    def close(self):
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()


def bootstrap_speedup_ci(base_samples, opt_samples, n_boot=10000, seed=20261221):
    rng = random.Random(seed)
    n_b = len(base_samples)
    n_o = len(opt_samples)
    ratios = []
    for _ in range(n_boot):
        mb = statistics.median(base_samples[rng.randrange(n_b)] for _ in range(n_b))
        mo = statistics.median(opt_samples[rng.randrange(n_o)] for _ in range(n_o))
        ratios.append(mb / mo)
    ratios.sort()
    lo = ratios[int(0.025 * n_boot)]
    hi = ratios[int(0.975 * n_boot)]
    return lo, hi


def generate_input_audio(duration_sec: int) -> tuple[Path, str, int]:
    """Generate deterministic multi-tone stereo f64 raw audio at 44.1 kHz."""
    import numpy as np

    OUT.mkdir(parents=True, exist_ok=True)
    CONF.mkdir(parents=True, exist_ok=True)
    in_path = WORK / f"input_{duration_sec}s_44100_f64_2ch.raw"
    n_frames = 44100 * duration_sec

    if not in_path.exists() or in_path.stat().st_size != n_frames * 2 * 8:
        print(f"[prep] Generating {duration_sec}s stereo f64 audio ({n_frames} frames, {n_frames*16/1e6:.1f} MB)...")
        t = np.arange(n_frames, dtype=np.float64) / 44100.0
        ch0 = (
            0.35 * np.sin(2.0 * np.pi * 440.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 1760.0 * t)
            + 0.15 * np.cos(2.0 * np.pi * 7500.0 * t)
            + 0.05 * np.sin(2.0 * np.pi * 14200.0 * t)
        )
        ch1 = (
            0.35 * np.sin(2.0 * np.pi * 554.37 * t)
            + 0.25 * np.sin(2.0 * np.pi * 2217.46 * t)
            + 0.15 * np.cos(2.0 * np.pi * 6200.0 * t)
            + 0.05 * np.sin(2.0 * np.pi * 12800.0 * t)
        )
        interleaved = np.empty(n_frames * 2, dtype="<f8")
        interleaved[0::2] = ch0
        interleaved[1::2] = ch1
        interleaved.tofile(in_path)

    h = hashlib.sha256()
    with open(in_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return in_path, h.hexdigest(), n_frames


def write_config(w: dict, in_path: Path, out_path: Path, suffix: str) -> Path:
    cfg_path = CONF / f"{w['id']}_{suffix}.yml"
    yaml_text = f"""---
devices:
  samplerate: {w['out_rate']}
  chunksize: {w['chunksize']}
  resampler:
{w['resampler_yaml']}
  capture_samplerate: {w['in_rate']}
  playback:
    type: File
    channels: 2
    filename: "{out_path}"
    format: F64_LE
  capture:
    type: RawFile
    channels: 2
    filename: "{in_path}"
    format: F64_LE
    extra_samples: 0
"""
    cfg_path.write_text(yaml_text)
    return cfg_path


def run_cmd_pinned(cmd: list[str], cpu: int, env: dict | None = None, perf: ChildPerfCounters | None = None):
    full_cmd = ["taskset", "-c", str(cpu)] + cmd
    if perf is not None:
        perf.start()
    t0 = time.perf_counter_ns()
    proc = subprocess.run(full_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t1 = time.perf_counter_ns()
    counters = perf.stop() if perf is not None else {}
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(full_cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return (t1 - t0) / 1e6, counters, proc.stdout, proc.stderr


def run_unit_tests() -> dict:
    """Gate A: run rubato and CamillaDSP test suites across stock, rattle, backport."""
    results = {"rubato": {}, "camilladsp": {}}
    base_env = os.environ.copy()

    for arm in ["stock", "rattle", "backport"]:
        env = base_env.copy()
        if arm == "rattle":
            env["RUBATO_RATTLE_LIB_DIR"] = str(RATTLE_LIB_DIR)
            env["RUSTFLAGS"] = f"-C link-arg=-Wl,-rpath,{RATTLE_LIB_DIR}"
            env["LD_LIBRARY_PATH"] = f"{RATTLE_LIB_DIR}:{env.get('LD_LIBRARY_PATH', '')}"

        # 1. rubato unit tests
        print(f"[test] Running rubato ({arm}) cargo test --release --lib...")
        p = subprocess.run(
            [
                "cargo", "test",
                "--manifest-path", str(WORK / f"rubato-{arm}" / "Cargo.toml"),
                "--release", "--lib",
                "--target-dir", str(WORK / f"target-rubato-test-{arm}"),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if p.returncode != 0:
            raise RuntimeError(f"rubato ({arm}) tests failed:\n{p.stdout}")
        m = re.search(r"test result: ok\. (\d+) passed; (\d+) failed", p.stdout)
        passed = int(m.group(1)) if m else -1
        failed = int(m.group(2)) if m else -1
        results["rubato"][arm] = {"passed": passed, "failed": failed}
        print(f"       rubato ({arm}): {passed} passed, {failed} failed")

        # 2. CamillaDSP unit tests
        print(f"[test] Running CamillaDSP ({arm}) cargo test --release --lib...")
        p2 = subprocess.run(
            [
                "cargo", "test",
                "--manifest-path", str(WORK / "camilladsp" / "Cargo.toml"),
                "--release", "--lib",
                "--target-dir", str(WORK / f"target-{arm}"),
                "--config", f'patch.crates-io.rubato.path="{WORK / f"rubato-{arm}"}"',
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if p2.returncode != 0:
            raise RuntimeError(f"CamillaDSP ({arm}) tests failed:\n{p2.stdout}")
        m2 = re.search(r"test result: ok\. (\d+) passed; (\d+) failed", p2.stdout)
        passed2 = int(m2.group(1)) if m2 else -1
        failed2 = int(m2.group(2)) if m2 else -1
        results["camilladsp"][arm] = {"passed": passed2, "failed": failed2}
        print(f"       CamillaDSP ({arm}): {passed2} passed, {failed2} failed")

    return results


def verify_parity(in_path: Path, cpu: int) -> dict:
    """Verify numerical parity of resampled output raw files across all 3 arms."""
    import numpy as np

    parity = {}
    for w in WORKLOADS:
        wid = w["id"]
        outs = {}
        for arm in ["stock", "rattle", "backport"]:
            out_file = OUT / f"parity_{wid}_{arm}.raw"
            if out_file.exists():
                out_file.unlink()
            cfg = write_config(w, in_path, out_file, f"parity_{arm}")
            run_cmd_pinned([str(BIN / f"camilladsp-{arm}"), str(cfg)], cpu=cpu)
            outs[arm] = np.fromfile(out_file, dtype="<f8")

        ref = outs["stock"]
        ref_u64 = ref.view(np.uint64)
        entry = {
            "samples": int(ref.size),
            "frames": int(ref.size // 2),
            "stock_non_finite": int(np.sum(~np.isfinite(ref))),
        }
        for arm in ["rattle", "backport"]:
            cand = outs[arm]
            assert cand.size == ref.size, f"Length mismatch on {wid} {arm}: {cand.size} vs {ref.size}"
            diff = np.abs(cand - ref)
            max_abs = float(np.max(diff)) if diff.size else 0.0
            rmse = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
            non_finite = int(np.sum(~np.isfinite(cand)))
            cand_u64 = cand.view(np.uint64)
            # Signed-magnitude to monotonic u64 for IEEE-754 ULP distance
            def to_ordered(u):
                sign = u >> np.uint64(63)
                return np.where(sign == 1, ~u, u ^ np.uint64(1 << 63))
            a_ord = to_ordered(ref_u64)
            b_ord = to_ordered(cand_u64)
            ulp = np.where(a_ord >= b_ord, a_ord - b_ord, b_ord - a_ord)
            max_ulp = int(np.max(ulp)) if ulp.size else 0
            diff_bytes = int(np.sum(ref.view(np.uint8) != cand.view(np.uint8)))
            entry[arm] = {
                "max_abs_diff": max_abs,
                "rmse": rmse,
                "max_ulp_diff": max_ulp,
                "diff_bytes": diff_bytes,
                "non_finite": non_finite,
            }
            print(
                f"[parity] {wid:18s} {arm:8s}: max_abs={max_abs:.3e} rmse={rmse:.3e} "
                f"max_ulp={max_ulp} non_finite={non_finite}"
            )
        parity[wid] = entry
        # Remove large parity files after checking to keep work/ tidy
        for arm in ["stock", "rattle", "backport"]:
            p = OUT / f"parity_{wid}_{arm}.raw"
            if p.exists():
                p.unlink()
    return parity


def run_gate_r(rounds: int, cpu: int, frames: int) -> dict:
    """Gate R: direct rubato v1.0.1 Async::process_into_buffer microbenchmark."""
    print(f"\n[Gate R] Direct rubato v1.0.1 benchmark ({rounds} interleaved rounds, {frames} in frames, CPU {cpu})...")
    rng = random.Random(20261221)
    arms = ["stock", "rattle", "backport"]
    results = {}

    for w in WORKLOADS:
        wid = w["id"]
        samples = {a: [] for a in arms}
        # Warmup
        for arm in arms:
            run_cmd_pinned([str(BIN / f"gate_r_bench-{arm}"), wid, str(frames)], cpu=cpu)

        for _ in range(rounds):
            order = arms[:]
            rng.shuffle(order)
            for arm in order:
                _, _, stdout, _ = run_cmd_pinned([str(BIN / f"gate_r_bench-{arm}"), wid, str(frames)], cpu=cpu)
                rec = json.loads(stdout.strip().splitlines()[-1])
                samples[arm].append(rec["elapsed_ms"])

        med_s = statistics.median(samples["stock"])
        med_r = statistics.median(samples["rattle"])
        med_b = statistics.median(samples["backport"])
        ci_r = bootstrap_speedup_ci(samples["stock"], samples["rattle"])
        ci_b = bootstrap_speedup_ci(samples["stock"], samples["backport"])
        results[wid] = {
            "stock_ms": med_s,
            "rattle_ms": med_r,
            "backport_ms": med_b,
            "rattle_speedup": med_s / med_r,
            "rattle_ci95": list(ci_r),
            "backport_speedup": med_s / med_b,
            "backport_ci95": list(ci_b),
            "samples_ms": samples,
        }
        print(
            f"  {wid:18s}: stock={med_s:7.2f} ms | rattle={med_r:7.2f} ms ({med_s/med_r:.2f}x [{ci_r[0]:.2f}..{ci_r[1]:.2f}]) "
            f"| backport={med_b:7.2f} ms ({med_s/med_b:.2f}x [{ci_b[0]:.2f}..{ci_b[1]:.2f}])"
        )
    return results


def run_gate_p(in_path: Path, gate_r: dict, cpu: int) -> dict:
    """Gate P: profile unmodified CamillaDSP (`profile` arm) and compute Amdahl predictions."""
    print(f"\n[Gate P] Profiling kernel share f inside unmodified CamillaDSP (CPU {cpu})...")
    results = {}
    out_file = OUT / "profile_out.raw"
    prof_json = OUT / "profile_counters.json"

    for w in WORKLOADS:
        wid = w["id"]
        cfg = write_config(w, in_path, out_file, "profile")
        env = os.environ.copy()
        env["RUBATO_PROFILE_OUT"] = str(prof_json)

        # Warmup + 3 timed runs
        run_cmd_pinned([str(BIN / "camilladsp-profile"), str(cfg)], cpu=cpu, env=env)
        totals = []
        kernels = []
        calls_list = []
        for _ in range(3):
            if prof_json.exists():
                prof_json.unlink()
            wall_ms, _, _, _ = run_cmd_pinned([str(BIN / "camilladsp-profile"), str(cfg)], cpu=cpu, env=env)
            if prof_json.exists():
                pdata = json.loads(prof_json.read_text())
                k_ms = pdata["kernel_ns"] / 1e6
                calls = pdata["calls"]
            else:
                k_ms = 0.0
                calls = 0
            totals.append(wall_ms)
            kernels.append(k_ms)
            calls_list.append(calls)

        tot_med = statistics.median(totals)
        k_med = statistics.median(kernels)
        f_share = min(1.0, k_med / tot_med) if tot_med > 0 else 0.0
        s_r = gate_r[wid]["rattle_speedup"]
        s_b = gate_r[wid]["backport_speedup"]
        pred_r = 1.0 / ((1.0 - f_share) + f_share / s_r) if f_share > 0 else 1.0
        pred_b = 1.0 / ((1.0 - f_share) + f_share / s_b) if f_share > 0 else 1.0

        results[wid] = {
            "total_ms": tot_med,
            "kernel_ms": k_med,
            "kernel_calls": int(statistics.median(calls_list)),
            "share_f": f_share,
            "amdahl_pred_rattle": pred_r,
            "amdahl_pred_backport": pred_b,
        }
        print(
            f"  {wid:18s}: total={tot_med:7.2f} ms, kernel={k_med:7.2f} ms, f={f_share*100:5.1f}% "
            f"-> Amdahl pred: rattle={pred_r:.2f}x, backport={pred_b:.2f}x"
        )
    if out_file.exists():
        out_file.unlink()
    return results


def run_gate_m(in_path: Path, duration_sec: int, rounds: int, cpu: int) -> dict:
    """Gate M: end-to-end unmodified CamillaDSP A/B benchmark with PMU counters."""
    print(f"\n[Gate M] End-to-end unmodified CamillaDSP ({duration_sec}s stereo audio, {rounds} interleaved rounds, CPU {cpu})...")
    rng = random.Random(20261221)
    arms = ["stock", "rattle", "backport"]
    perf = ChildPerfCounters()
    out_file = OUT / "bench_out.raw"
    results = {}

    try:
        for w in WORKLOADS:
            wid = w["id"]
            cfg = write_config(w, in_path, out_file, "bench")
            times = {a: [] for a in arms}
            cycles = {a: [] for a in arms}
            instrs = {a: [] for a in arms}

            # Warmup once per arm (also warms page cache for input file)
            for arm in arms:
                run_cmd_pinned([str(BIN / f"camilladsp-{arm}"), str(cfg)], cpu=cpu)

            for _ in range(rounds):
                order = arms[:]
                rng.shuffle(order)
                for arm in order:
                    ms, cnt, _, _ = run_cmd_pinned(
                        [str(BIN / f"camilladsp-{arm}"), str(cfg)], cpu=cpu, perf=perf
                    )
                    times[arm].append(ms)
                    if "cycles" in cnt:
                        cycles[arm].append(cnt["cycles"])
                    if "instructions" in cnt:
                        instrs[arm].append(cnt["instructions"])

            med_s = statistics.median(times["stock"])
            med_r = statistics.median(times["rattle"])
            med_b = statistics.median(times["backport"])
            ci_r = bootstrap_speedup_ci(times["stock"], times["rattle"])
            ci_b = bootstrap_speedup_ci(times["stock"], times["backport"])

            pmu = {}
            for arm in arms:
                c_med = statistics.median(cycles[arm]) if cycles[arm] else 0
                i_med = statistics.median(instrs[arm]) if instrs[arm] else 0
                ipc = (i_med / c_med) if c_med > 0 else 0.0
                pmu[arm] = {"cycles": c_med, "instructions": i_med, "ipc": ipc}

            results[wid] = {
                "label": w["label"],
                "ported": w["ported"],
                "duration_sec": duration_sec,
                "stock_ms": med_s,
                "rattle_ms": med_r,
                "backport_ms": med_b,
                "stock_xrt": (duration_sec * 1000.0) / med_s,
                "rattle_xrt": (duration_sec * 1000.0) / med_r,
                "backport_xrt": (duration_sec * 1000.0) / med_b,
                "rattle_speedup": med_s / med_r,
                "rattle_ci95": list(ci_r),
                "backport_speedup": med_s / med_b,
                "backport_ci95": list(ci_b),
                "pmu": pmu,
                "samples_ms": times,
            }
            print(
                f"  {wid:18s}: stock={med_s:7.2f} ms ({(duration_sec*1000/med_s):5.1f}x RT) | "
                f"rattle={med_r:7.2f} ms ({med_s/med_r:.2f}x [{ci_r[0]:.2f}..{ci_r[1]:.2f}]) | "
                f"backport={med_b:7.2f} ms ({med_s/med_b:.2f}x [{ci_b[0]:.2f}..{ci_b[1]:.2f}]) | "
                f"instrs={pmu['stock']['instructions']/1e9:.2f}B->{pmu['rattle']['instructions']/1e9:.2f}B "
                f"IPC={pmu['stock']['ipc']:.2f}->{pmu['rattle']['ipc']:.2f}"
            )
    finally:
        perf.close()
        if out_file.exists():
            out_file.unlink()

    return results


def collect_provenance() -> dict:
    def run_out(cmd):
        return subprocess.check_output(cmd, text=True).strip()

    cpu_model = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gov = "unknown"
    try:
        gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        pass

    ldd_rattle = run_out(["ldd", str(BIN / "camilladsp-rattle")])
    ldd_stock = run_out(["ldd", str(BIN / "camilladsp-stock")])
    ldd_backport = run_out(["ldd", str(BIN / "camilladsp-backport")])

    rattle_so_sha = hashlib.sha256((RATTLE_LIB_DIR / "librubato_rattle.so").read_bytes()).hexdigest()
    return {
        "cpu_model": cpu_model,
        "governor": gov,
        "kernel": platform.release(),
        "rustc": run_out(["rustc", "--version"]),
        "camilladsp_commit": run_out(["git", "-C", str(WORK / "camilladsp"), "rev-parse", "HEAD"]),
        "camilladsp_dirty_files": len(
            [l for l in run_out(["git", "-C", str(WORK / "camilladsp"), "status", "--porcelain"]).splitlines() if l.strip()]
        ),
        "rubato_commit": run_out(["git", "-C", str(WORK / "rubato-stock"), "rev-parse", "HEAD"]),
        "librubato_rattle_sha256": rattle_so_sha,
        "ldd_rattle_has_librubato_rattle": "librubato_rattle.so" in ldd_rattle,
        "ldd_stock_has_librubato_rattle": "librubato_rattle.so" in ldd_stock,
        "ldd_backport_has_librubato_rattle": "librubato_rattle.so" in ldd_backport,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--duration", type=int, default=120, help="Input stereo audio duration in seconds for Gate P/M")
    ap.add_argument("--gate-r-sec", type=int, default=30, help="Input stereo audio duration in seconds for Gate R")
    ap.add_argument("--cpu", type=int, default=0)
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()

    in_path, in_sha, in_frames = generate_input_audio(args.duration)
    prov = collect_provenance()
    tests = {} if args.skip_tests else run_unit_tests()
    parity = verify_parity(in_path, cpu=args.cpu)
    gate_r = run_gate_r(rounds=args.rounds, cpu=args.cpu, frames=44100 * args.gate_r_sec)
    gate_p = run_gate_p(in_path, gate_r, cpu=args.cpu)
    gate_m = run_gate_m(in_path, duration_sec=args.duration, rounds=args.rounds, cpu=args.cpu)

    out = {
        "provenance": prov,
        "input_audio": {
            "duration_sec": args.duration,
            "sample_rate": 44100,
            "channels": 2,
            "format": "F64_LE",
            "frames": in_frames,
            "sha256": in_sha,
        },
        "config": {"rounds": args.rounds, "cpu": args.cpu, "gate_r_sec": args.gate_r_sec},
        "tests": tests,
        "parity": parity,
        "gate_r": gate_r,
        "gate_p": gate_p,
        "gate_m": gate_m,
    }
    res_path = DIR / "results.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[done] Wrote {res_path}")


if __name__ == "__main__":
    main()
