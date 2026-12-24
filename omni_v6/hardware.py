"""Omni-Neon V6 - Hardware Detection, Adaptive Planning & OOM Guard.

Covers GPU VRAM, system RAM, CPU threads, BF16 support, and dynamic execution
budgets for safe_4300 (default), high_vram (CUDA Max), and cpu.
"""
from __future__ import annotations

import ctypes
import gc
import os
import sys
from dataclasses import dataclass
from typing import Any


def _clip_int(val: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(val))))


@dataclass(frozen=True)
class HardwareSpec:
    has_cuda: bool
    gpu_name: str
    vram_total_mib: float
    vram_free_mib: float
    ram_total_mib: float
    ram_free_mib: float
    cpu_cores: int
    bf16: bool


@dataclass(frozen=True)
class RunPlan:
    device: str            # "cuda" | "cpu"
    vram_profile: str      # "auto" | "safe_4300" | "high_vram" | "cpu"
    vram_budget_mib: float
    ram_budget_mib: float
    cpu_threads: int
    kumo_max_rows: int
    kumo_max_cells: int
    kumo_bags: int
    tabicl_max_rows: int
    tabicl_max_cells: int
    tabicl_est: int
    tabsil_max_rows: int
    tabsil_max_cells: int
    tabsil_bags: int
    tabpfn_max_rows: int
    tabpfn_est: int
    query_chunk: int
    spec: HardwareSpec
    kumo_large_max_rows: int = 3_500
    kumo_large_max_cells: int = 65_000
    kumo_large_est: int = 4
    tabsil_chunk: int = 128
    tabpfn_mem_saving: bool = True
    causilo_budget_mib: float = 3200.0
    causilo_est: int = 4
    nori_gpu_gb: float = 0.85
    nori_max_rows: int = 2400
    nori_max_tokens: int = 52_000
    nori_query_bs: int = 512
    gbdt_bag_max_rows: int = 8_000
    refit_max_rows: int = 5_000


def _windows_ram_mib() -> tuple[float, float]:
    """Read physical total and available RAM via Windows GlobalMemoryStatusEx."""
    try:
        class _MEMSTAT(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = _MEMSTAT()
        st.dwLength = ctypes.sizeof(_MEMSTAT)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return st.ullTotalPhys / (1024.0 ** 2), st.ullAvailPhys / (1024.0 ** 2)
    except Exception:
        pass
    try:
        if os.path.isfile("/proc/meminfo"):
            info: dict[str, float] = {}
            with open("/proc/meminfo", encoding="ascii", errors="ignore") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:", "MemFree:"):
                        info[parts[0]] = float(parts[1]) / 1024.0
            if "MemTotal:" in info:
                return info["MemTotal:"], info.get("MemAvailable:", info.get("MemFree:", info["MemTotal:"] * 0.5))
    except Exception:
        pass
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        return vm.total / (1024.0 ** 2), vm.available / (1024.0 ** 2)
    except Exception:
        return 8192.0, 4096.0


def probe_hardware() -> HardwareSpec:
    ram_tot, ram_free = _windows_ram_mib()
    cpu_cores = max(1, int(os.cpu_count() or 4))
    has_cuda = False
    gpu_name = "CPU"
    v_tot, v_free, bf16 = 0.0, 0.0, False
    try:
        import torch
        if torch.cuda.is_available():
            free_b, tot_b = torch.cuda.mem_get_info(0)
            v_tot = float(tot_b) / (1024.0 ** 2)
            v_free = float(free_b) / (1024.0 ** 2)
            gpu_name = str(torch.cuda.get_device_name(0))
            try:
                bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
            except TypeError:
                bf16 = bool(torch.cuda.is_bf16_supported())
            has_cuda = v_free >= 512.0
    except Exception:
        pass
    return HardwareSpec(
        has_cuda=has_cuda,
        gpu_name=gpu_name,
        vram_total_mib=round(v_tot, 1),
        vram_free_mib=round(v_free, 1),
        ram_total_mib=round(ram_tot, 1),
        ram_free_mib=round(ram_free, 1),
        cpu_cores=cpu_cores,
        bf16=bf16,
    )


def make_run_plan(
    n_tr: int,
    n_features: int,
    *,
    device: str = "auto",
    vram_profile: str = "auto",
    spec: HardwareSpec | None = None,
) -> RunPlan:
    req_dev = str(device or "auto").lower()
    req_prof = str(vram_profile or "auto").lower()
    if req_prof not in ("auto", "safe_4300", "high_vram", "cpu"):
        req_prof = "auto"
    # An explicit CPU job should not initialize CUDA or compete with a GPU job.
    if spec is None and (req_dev == "cpu" or req_prof == "cpu"):
        total, free = _windows_ram_mib()
        spec = HardwareSpec(False, "CPU", 0.0, 0.0, round(total, 1), round(free, 1), max(1, os.cpu_count() or 4), False)
    sp = spec or probe_hardware()

    use_cuda = sp.has_cuda and req_dev != "cpu" and req_prof != "cpu" and sp.vram_free_mib >= 512.0

    # Keep >=1.3 GiB OR >=30% of free OS RAM headroom (whichever protects more)
    ram_reserve = max(1331.0, 0.30 * sp.ram_free_mib)
    ram_budget = max(1024.0, sp.ram_free_mib - ram_reserve)

    if not use_cuda:
        v_budget = 0.0
        eff_prof = "cpu"
    elif req_prof == "safe_4300":
        v_budget = min(4300.0, sp.vram_free_mib * 0.92, max(512.0, sp.vram_free_mib - 384.0))
        eff_prof = "safe_4300"
    elif req_prof == "high_vram":
        # Push up to ~94% of live free VRAM (leave >=6% / 384 MiB driver safety headroom)
        v_budget = min(sp.vram_free_mib * 0.94, max(512.0, sp.vram_free_mib - max(384.0, 0.06 * sp.vram_total_mib)))
        eff_prof = "high_vram"
    else:
        # Global adaptive Auto: uses ~88% of live free VRAM (leave >=12% / 512 MiB headroom)
        v_budget = min(sp.vram_free_mib * 0.90, max(512.0, sp.vram_free_mib - max(512.0, 0.12 * sp.vram_total_mib)))
        eff_prof = "auto"

    # Global hardware-adaptive rule: every model parameter derives purely from live
    # (v_budget, ram_budget, bf16, cpu_cores, n_tr, n_features) to maximize accuracy safely.
    has_ws_ram = ram_budget >= 4_096.0
    is_ws = use_cuda and has_ws_ram and v_budget >= 10_000.0
    # Non-BF16 GPUs (e.g. AWS g4dn T4, V100, GTX 1650) run Kumo in FP32 (~2x activation VRAM)
    kumo_prec_f = 1.0 if sp.bf16 else 0.65
    d_safe = max(1, int(n_features))
    max_cores = sp.cpu_cores - 1 if sp.cpu_cores >= 4 else sp.cpu_cores
    if ram_budget < 2_048.0:
        # Tight free system RAM (<~3.4 GiB free): trim thread arenas to prevent paging / OpenBLAS OOM
        cpu_threads = max(1, min(4, max_cores))
    elif ram_budget >= 16_384.0:
        cpu_threads = max(1, min(16, max_cores))
    else:
        cpu_threads = max(1, min(8, max_cores))

    gbdt_bag_max_rows = 25_000 if (ram_budget >= 8_192.0 and cpu_threads >= 8) else 8_000
    refit_max_rows = 12_000 if (is_ws and v_budget >= 16_000.0 and ram_budget >= 8_192.0) else 5_000

    if use_cuda:
        scale = max(0.6, min(8.0 if is_ws else 4.0, v_budget / 3600.0))
        kumo_rows = _clip_int(10_000 * scale * kumo_prec_f, 4_000, 48_000 if is_ws else 32_000)
        kumo_cells = _clip_int(520_000 * scale * kumo_prec_f, 200_000, 3_600_000 if is_ws else 1_800_000)
        if (is_ws and v_budget >= 24_000) or n_tr <= 5_000:
            kumo_bags = 8
        elif n_tr <= 12_000 or v_budget >= 10_000:
            kumo_bags = 6
        else:
            kumo_bags = 4

        if is_ws:
            kl_scale = (v_budget / 6_000.0) * kumo_prec_f
            kl_rows = _clip_int(3_500 * kl_scale, 3_500, 16_000)
            kl_cells = _clip_int(65_000 * kl_scale, 65_000, 520_000)
            kl_est = 16 if (v_budget >= 24_000 and n_tr <= 12_000) else 8
        elif v_budget > 4_300.0:
            kl_scale = min(1.8, v_budget / 4_300.0) * kumo_prec_f
            kl_rows = _clip_int(3_500 * kl_scale, 2_000, 6_000)
            kl_cells = _clip_int(65_000 * kl_scale, 42_000, 115_000)
            kl_est = 8 if n_tr <= 8_000 else 4
        else:
            kl_rows = _clip_int(3_500 * kumo_prec_f, 2_000, 3_500)
            kl_cells = _clip_int(65_000 * kumo_prec_f, 42_000, 65_000)
            kl_est = 8 if n_tr <= 8_000 else 4

        tabicl_rows = _clip_int(12_000 * scale, 4_000, 48_000 if is_ws else 32_000)
        tabicl_cells = _clip_int(300_000 * scale, 150_000, 2_400_000 if is_ws else 1_000_000)
        if is_ws and v_budget >= 24_000 and n_tr <= 15_000:
            tabicl_est = 16
        elif n_tr <= 8_000 or (is_ws and v_budget >= 14_000):
            tabicl_est = 8
        else:
            tabicl_est = 4

        # TabSil-1.5 selects top-80 cols inside models.py - budget rows using effective width
        d_eff_tabsil = min(d_safe, 80)
        tabsil_cells = _clip_int(95_000 * scale, 45_000, 480_000 if is_ws else 320_000)
        tabsil_rows = _clip_int(tabsil_cells // d_eff_tabsil, 512, 6_000)
        if is_ws and v_budget >= 24_000:
            tabsil_bags = 5
        elif is_ws and v_budget >= 16_000:
            tabsil_bags = 4
        else:
            tabsil_bags = 3 if v_budget >= 2_600 else 2
        if is_ws:
            tabsil_chunk = 2048 if v_budget >= 24_000 else (1024 if v_budget >= 12_000 else 512)
        else:
            tabsil_chunk = 1024 if v_budget >= 5_000 else (512 if v_budget >= 3_000 else 256)

        # TabPFN-3.5 selects top-120 cols inside models.py - budget rows using effective width
        d_eff_tabpfn = min(d_safe, 120)
        base_pfn = 6_000 if d_eff_tabpfn <= 35 else (4_000 if d_eff_tabpfn <= 70 else 2_500)
        tabpfn_rows = _clip_int(base_pfn * min(3.5 if is_ws else 2.5, scale), 1_500, 16_000 if is_ws else 12_000)
        if is_ws and v_budget >= 24_000 and n_tr <= 8_000:
            tabpfn_est = 16
        elif (
            (is_ws and v_budget >= 12_000)
            or (v_budget >= 4_500 and n_tr <= 8_000 and d_eff_tabpfn <= 80)
            or (n_tr <= 2_000 and d_eff_tabpfn <= 60)
        ):
            tabpfn_est = 8
        else:
            tabpfn_est = 4
        tabpfn_mem_saving = not (is_ws and v_budget >= 16_000)

        causilo_cap = 32_000.0 if is_ws else (8_000.0 if v_budget > 4_300.0 else 3_200.0)
        causilo_budget = round(min(causilo_cap, max(1200.0, v_budget)), 1)
        causilo_est = 8 if ((is_ws and v_budget >= 16_000) or (v_budget >= 4_500 and n_tr <= 8_000)) else 4

        if is_ws:
            nori_gpu_gb = round(min(16.0, 0.45 * v_budget / 1024.0), 2)
            nori_max_rows = _clip_int(2400 * (v_budget / 8000.0), 2400, 8000)
            nori_max_tokens = _clip_int(52_000 * (v_budget / 8000.0), 52_000, 260_000)
            nori_query_bs = 1024 if v_budget >= 16_000 else 512
        elif v_budget > 4_300.0:
            n_sc = min(1.75, v_budget / 4_300.0)
            nori_gpu_gb = round(min(2.5, max(0.85, 0.35 * v_budget / 1024.0)), 2)
            nori_max_rows = _clip_int(2400 * n_sc, 2400, 4200)
            nori_max_tokens = _clip_int(52_000 * n_sc, 52_000, 92_000)
            nori_query_bs = 512
        else:
            nori_gpu_gb, nori_max_rows, nori_max_tokens, nori_query_bs = 0.85, 2400, 52_000, 512

        if is_ws:
            q_chunk = 2048 if v_budget >= 24_000 else (1024 if v_budget >= 12_000 else 512)
        else:
            q_chunk = 1024 if v_budget >= 5_000 else (512 if v_budget >= 3_000 else 256)

        # Critically low free system RAM (<~2.8 GiB free): bound host staging buffers
        if ram_budget < 1_536.0:
            kumo_rows = min(kumo_rows, 14_000)
            kumo_cells = min(kumo_cells, 750_000)
            tabicl_rows = min(tabicl_rows, 16_000)
            tabicl_cells = min(tabicl_cells, 450_000)
            kl_rows, kl_cells = min(kl_rows, 3_500), min(kl_cells, 65_000)
            nori_max_rows = min(nori_max_rows, 2400)
            nori_max_tokens = min(nori_max_tokens, 52_000)
    else:
        # CPU mode scales proportionally with live free system RAM budget (0.45x on low-RAM -> 2.0x on 16+ GiB RAM)
        ram_scale = max(0.45, min(2.0, ram_budget / 4_096.0))
        kumo_rows = _clip_int(2_500 * ram_scale, 1_000, 5_000)
        kumo_cells = _clip_int(120_000 * ram_scale, 50_000, 260_000)
        kumo_bags = 2 if (ram_budget >= 8_192.0 and n_tr >= 2_000) else 1
        kl_rows = _clip_int(3_500 * min(1.0, ram_scale), 1_200, 3_500)
        kl_cells = _clip_int(65_000 * min(1.0, ram_scale), 28_000, 65_000)
        kl_est = 4 if ram_budget >= 2_048.0 else 2
        tabicl_rows = _clip_int(2_500 * ram_scale, 1_000, 5_000)
        tabicl_cells = _clip_int(100_000 * ram_scale, 45_000, 220_000)
        tabicl_est = 4 if ram_budget >= 8_192.0 else 2
        tabsil_rows = _clip_int(1_000 * ram_scale, 512, 2_000)
        tabsil_cells = _clip_int(40_000 * ram_scale, 20_000, 90_000)
        tabsil_bags = 2 if (ram_budget >= 8_192.0 and n_tr > tabsil_rows) else 1
        tabsil_chunk = 128 if ram_budget >= 2_048.0 else 64
        tabpfn_rows = _clip_int(1_000 * ram_scale, 512, 2_000)
        tabpfn_est = 4 if ram_budget >= 8_192.0 else 2
        tabpfn_mem_saving = True
        causilo_budget, causilo_est = 0.0, 4
        nori_gpu_gb = 0.85
        nori_max_rows = _clip_int(2400 * min(1.5, ram_scale), 1000, 3600)
        nori_max_tokens = _clip_int(52_000 * min(1.5, ram_scale), 24_000, 80_000)
        nori_query_bs = 256 if ram_budget >= 2_048.0 else 128
        q_chunk = 256 if ram_budget >= 8_192.0 else (128 if ram_budget >= 2_048.0 else 64)

    return RunPlan(
        device="cuda" if use_cuda else "cpu",
        vram_profile=eff_prof,
        vram_budget_mib=round(v_budget, 1),
        ram_budget_mib=round(ram_budget, 1),
        cpu_threads=cpu_threads,
        kumo_max_rows=kumo_rows,
        kumo_max_cells=kumo_cells,
        kumo_bags=kumo_bags,
        tabicl_max_rows=tabicl_rows,
        tabicl_max_cells=tabicl_cells,
        tabicl_est=tabicl_est,
        tabsil_max_rows=tabsil_rows,
        tabsil_max_cells=tabsil_cells,
        tabsil_bags=tabsil_bags,
        tabpfn_max_rows=tabpfn_rows,
        tabpfn_est=tabpfn_est,
        query_chunk=q_chunk,
        spec=sp,
        kumo_large_max_rows=kl_rows,
        kumo_large_max_cells=kl_cells,
        kumo_large_est=kl_est,
        tabsil_chunk=tabsil_chunk,
        tabpfn_mem_saving=tabpfn_mem_saving,
        causilo_budget_mib=causilo_budget,
        causilo_est=causilo_est,
        nori_gpu_gb=nori_gpu_gb,
        nori_max_rows=nori_max_rows,
        nori_max_tokens=nori_max_tokens,
        nori_query_bs=nori_query_bs,
        gbdt_bag_max_rows=gbdt_bag_max_rows,
        refit_max_rows=refit_max_rows,
    )


def release_cuda() -> None:
    gc.collect()
    try:
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def describe_plan(plan: RunPlan) -> dict[str, Any]:
    return {
        "device": plan.device,
        "vram_profile": plan.vram_profile,
        "gpu": plan.spec.gpu_name,
        "vram_total_mib": plan.spec.vram_total_mib,
        "vram_free_mib": plan.spec.vram_free_mib,
        "vram_budget_mib": plan.vram_budget_mib,
        "ram_free_mib": plan.spec.ram_free_mib,
        "ram_budget_mib": plan.ram_budget_mib,
        "cpu_cores": plan.spec.cpu_cores,
        "cpu_threads": plan.cpu_threads,
        "bf16": plan.spec.bf16,
    }
