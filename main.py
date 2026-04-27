"""
=============================================================
  GPU Matrix Multiplication Benchmark
  Course: GPU Computing with CUDA (Coursera Capstone)
  Author: [Your Name]
  Date:   2025
=============================================================

This script benchmarks matrix multiplication performance by
comparing CPU execution (NumPy) vs GPU execution (PyTorch).

It demonstrates the power of parallel computing by testing
multiple matrix sizes and measuring execution time for each.
=============================================================
"""

import time
import csv
import sys
import os
import numpy as np

# ── Try importing PyTorch for GPU acceleration ─────────────
try:
    import torch
    import torch_directml
    TORCH_AVAILABLE = True
    DML_AVAILABLE = True
except ImportError:
    try:
        import torch
        TORCH_AVAILABLE = True
        DML_AVAILABLE = False
    except ImportError:
        TORCH_AVAILABLE = False
        DML_AVAILABLE = False

# ── ANSI color codes for pretty terminal output ─────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RED    = "\033[91m"
BOLD   = "\033[1m"
RESET  = "\033[0m"
DIM    = "\033[2m"

# ── Matrix sizes to benchmark ───────────────────────────────
MATRIX_SIZES = [500, 1000, 2000, 4000]

# ── Number of warm-up runs before timing (GPU needs warm-up) ─
WARMUP_RUNS = 1

# ── Number of timed runs to average results ─────────────────
TIMED_RUNS = 3

# ── Output CSV filename ─────────────────────────────────────
OUTPUT_CSV = "benchmark_results.csv"


# ────────────────────────────────────────────────────────────
#   UTILITY FUNCTIONS
# ────────────────────────────────────────────────────────────

def print_banner():
    """Print a welcome banner at the start of the program."""
    print()
    print(BOLD + CYAN + "=" * 62 + RESET)
    print(BOLD + CYAN + "   GPU MATRIX MULTIPLICATION BENCHMARK" + RESET)
    print(BOLD + CYAN + "   Coursera GPU Computing Capstone Project" + RESET)
    print(BOLD + CYAN + "=" * 62 + RESET)
    print()


def print_section(title):
    """Print a section divider with a title."""
    print()
    print(BOLD + YELLOW + f"  ── {title} " + "─" * (50 - len(title)) + RESET)
    print()


def detect_hardware():
    info = {
        "gpu_available": False,
        "gpu_name": "N/A",
        "device": "cpu",
        "torch_version": "Not installed",
        "cuda_version": "N/A",
    }

    if not TORCH_AVAILABLE:
        return info

    info["torch_version"] = torch.__version__

    if DML_AVAILABLE:
        info["gpu_available"] = True
        info["gpu_name"] = "AMD RX 9060 XT (DirectML)"
        info["device"] = torch_directml.device()
        info["cuda_version"] = "DirectML"
        return info

    if torch.cuda.is_available():
        info["gpu_available"] = True
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["device"] = "cuda"
        info["cuda_version"] = torch.version.cuda

    return info


def print_hardware_info(info):
    """Print detected hardware configuration to the terminal."""
    print_section("Hardware Detection")

    # PyTorch status
    if TORCH_AVAILABLE:
        print(f"  {'PyTorch Version':<22} {GREEN}{info['torch_version']}{RESET}")
    else:
        print(f"  {'PyTorch':<22} {RED}Not installed – GPU tests will be skipped{RESET}")

    # NumPy is always available
    print(f"  {'NumPy Version':<22} {GREEN}{np.__version__}{RESET}")

    # GPU status
    if info["gpu_available"]:
        print(f"  {'GPU Status':<22} {GREEN}✔  GPU Detected{RESET}")
        print(f"  {'GPU Name':<22} {GREEN}{info['gpu_name']}{RESET}")
        if info["cuda_version"] != "N/A":
            print(f"  {'CUDA Version':<22} {GREEN}{info['cuda_version']}{RESET}")
        print(f"  {'Active Device':<22} {GREEN}{str(info['device']).upper()}{RESET}")
    else:
        print(f"  {'GPU Status':<22} {YELLOW}⚠  No GPU found – running CPU-only mode{RESET}")
        print(f"  {'Active Device':<22} {YELLOW}CPU (NumPy only){RESET}")

    print()


# ────────────────────────────────────────────────────────────
#   CPU BENCHMARK (NumPy)
# ────────────────────────────────────────────────────────────

def benchmark_cpu(size):
    """
    Multiply two random (size × size) matrices using NumPy (CPU).

    Steps:
      1. Create two random matrices using NumPy
      2. Warm up the function (first call is sometimes slower)
      3. Run several timed trials and return the average time

    Returns:
      avg_time (float): Average execution time in seconds
    """
    # Create random float32 matrices
    A = np.random.rand(size, size).astype(np.float32)
    B = np.random.rand(size, size).astype(np.float32)

    # Warm-up run (not timed)
    for _ in range(WARMUP_RUNS):
        _ = np.matmul(A, B)

    # Timed runs
    times = []
    for _ in range(TIMED_RUNS):
        start = time.perf_counter()
        C = np.matmul(A, B)
        end = time.perf_counter()
        times.append(end - start)

    # Return the average time across all timed runs
    return float(np.mean(times))


# ────────────────────────────────────────────────────────────
#   GPU BENCHMARK (PyTorch)
# ────────────────────────────────────────────────────────────

def benchmark_gpu(size, device):
    """
    Multiply two random (size × size) matrices using PyTorch on GPU.

    Steps:
      1. Create random tensors and move them to the GPU
      2. Warm up the GPU (important – first CUDA call is slow)
      3. Use torch.cuda.synchronize() to ensure GPU has finished
         before stopping the timer (GPU runs asynchronously)
      4. Return average time across multiple runs

    Returns:
      avg_time (float): Average execution time in seconds
    """
    # Create random tensors directly on the selected device (GPU)
    A = torch.rand(size, size, dtype=torch.float32, device=device)
    B = torch.rand(size, size, dtype=torch.float32, device=device)

    # Warm-up run (not timed) – essential for CUDA first-call overhead
    for _ in range(WARMUP_RUNS):
        _ = torch.matmul(A, B)
        if device == "cuda":
            torch.cuda.synchronize()   # Wait for GPU to finish

    # Timed runs
    times = []
    for _ in range(TIMED_RUNS):
        start = time.perf_counter()
        C = torch.matmul(A, B)

        # synchronize() is CRITICAL: without it we measure only the time
        # to *launch* the GPU kernel, not the time to *complete* it.
        if device == "cuda":
            torch.cuda.synchronize()

        end = time.perf_counter()
        times.append(end - start)

    return float(np.mean(times))


# ────────────────────────────────────────────────────────────
#   RESULTS TABLE
# ────────────────────────────────────────────────────────────

def print_results_table(results, gpu_available):
    """
    Print a formatted comparison table of CPU vs GPU results.

    results: list of dicts with keys:
        size, cpu_time, gpu_time (or None), speedup (or None)
    """
    print_section("Benchmark Results")

    # ── Table header ────────────────────────────────────────
    if gpu_available:
        header = (
            f"  {'Matrix Size':>14}  "
            f"{'CPU Time (s)':>14}  "
            f"{'GPU Time (s)':>14}  "
            f"{'Speedup':>10}"
        )
        divider = "  " + "─" * 58
    else:
        header = (
            f"  {'Matrix Size':>14}  "
            f"{'CPU Time (s)':>14}  "
            f"{'Note':>20}"
        )
        divider = "  " + "─" * 54

    print(BOLD + header + RESET)
    print(divider)

    # ── Table rows ──────────────────────────────────────────
    for r in results:
        size_str    = f"{r['size']}×{r['size']}"
        cpu_str     = f"{r['cpu_time']:.4f}"

        if gpu_available and r["gpu_time"] is not None:
            gpu_str     = f"{r['gpu_time']:.4f}"
            speedup     = r["speedup"]

            # Color-code the speedup: green if GPU wins, yellow if marginal
            if speedup >= 2.0:
                speedup_str = GREEN + BOLD + f"{speedup:.2f}×" + RESET
            elif speedup >= 1.0:
                speedup_str = YELLOW + f"{speedup:.2f}×" + RESET
            else:
                speedup_str = RED + f"{speedup:.2f}×" + RESET

            row = (
                f"  {size_str:>14}  "
                f"{cpu_str:>14}  "
                f"{gpu_str:>14}  "
                f"{speedup_str:>10}"
            )
        else:
            row = (
                f"  {size_str:>14}  "
                f"{cpu_str:>14}  "
                f"{'GPU N/A':>20}"
            )

        print(row)

    print(divider)
    print()


# ────────────────────────────────────────────────────────────
#   SUMMARY
# ────────────────────────────────────────────────────────────

def print_summary(results, gpu_available):
    """Print a short qualitative summary of the benchmark results."""
    print_section("Summary")

    if not gpu_available:
        print(f"  {YELLOW}No GPU was detected on this machine.{RESET}")
        print(f"  CPU-only results are shown above.")
        print(f"  To see GPU speedup, run on a machine with a CUDA-capable GPU.")
        print()
        return

    speedups = [r["speedup"] for r in results if r["speedup"] is not None]
    if not speedups:
        return

    max_speedup = max(speedups)
    avg_speedup = sum(speedups) / len(speedups)

    print(f"  {'Average GPU Speedup':<30} {GREEN}{BOLD}{avg_speedup:.2f}×{RESET}")
    print(f"  {'Peak GPU Speedup':<30} {GREEN}{BOLD}{max_speedup:.2f}×{RESET}")
    print()
    print(f"  {DIM}The GPU becomes increasingly faster as matrix size grows.{RESET}")
    print(f"  {DIM}This is because larger matrices expose more parallelism{RESET}")
    print(f"  {DIM}that the GPU's thousands of cores can exploit simultaneously.{RESET}")
    print()


# ────────────────────────────────────────────────────────────
#   SAVE RESULTS TO CSV
# ────────────────────────────────────────────────────────────

def save_results_csv(results, hardware_info):
    """
    Save benchmark results to a CSV file for further analysis.

    The CSV includes hardware info in the header rows, followed
    by the data table.
    """
    filepath = OUTPUT_CSV

    with open(filepath, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)

        # Metadata rows
        writer.writerow(["# GPU Matrix Multiplication Benchmark Results"])
        writer.writerow(["# GPU Name",    hardware_info["gpu_name"]])
        writer.writerow(["# CUDA Version", hardware_info["cuda_version"]])
        writer.writerow(["# PyTorch",      hardware_info["torch_version"]])
        writer.writerow(["# NumPy",        np.__version__])
        writer.writerow([])  # blank line

        # Column headers
        writer.writerow([
            "Matrix Size",
            "CPU Time (s)",
            "GPU Time (s)",
            "Speedup Factor",
        ])

        # Data rows
        for r in results:
            writer.writerow([
                f"{r['size']}x{r['size']}",
                f"{r['cpu_time']:.6f}",
                f"{r['gpu_time']:.6f}" if r["gpu_time"] is not None else "N/A",
                f"{r['speedup']:.4f}"  if r["speedup"]  is not None else "N/A",
            ])

    print(f"  {GREEN}✔  Results saved to:{RESET} {BOLD}{filepath}{RESET}")
    print()


# ────────────────────────────────────────────────────────────
#   MAIN ENTRY POINT
# ────────────────────────────────────────────────────────────

def main():
    print_banner()

    # ── Step 1: Detect hardware ──────────────────────────────
    hardware_info = detect_hardware()
    print_hardware_info(hardware_info)

    gpu_available = hardware_info["gpu_available"]
    device        = hardware_info["device"]

    # ── Step 2: Run benchmarks ───────────────────────────────
    print_section("Running Benchmarks")
    print(f"  {DIM}Matrix sizes: {MATRIX_SIZES}{RESET}")
    print(f"  {DIM}Each size runs {TIMED_RUNS} timed trials (avg reported){RESET}")
    print(f"  {DIM}Warm-up runs: {WARMUP_RUNS} per benchmark{RESET}")
    print()

    results = []

    for size in MATRIX_SIZES:
        print(f"  Testing {BOLD}{size}×{size}{RESET} matrices ...", end="", flush=True)

        # CPU benchmark
        cpu_time = benchmark_cpu(size)

        # GPU benchmark (if available)
        if gpu_available and TORCH_AVAILABLE:
            try:
                gpu_time = benchmark_gpu(size, device)
                speedup  = cpu_time / gpu_time if gpu_time > 0 else float("inf")
            except Exception as e:
                print(f"\n  {RED}GPU error for size {size}: {e}{RESET}")
                gpu_time = None
                speedup  = None
        else:
            gpu_time = None
            speedup  = None

        results.append({
            "size":     size,
            "cpu_time": cpu_time,
            "gpu_time": gpu_time,
            "speedup":  speedup,
        })

        print(f" {GREEN}done{RESET}")

    # ── Step 3: Display results ──────────────────────────────
    print_results_table(results, gpu_available)

    # ── Step 4: Print summary ────────────────────────────────
    print_summary(results, gpu_available)

    # ── Step 5: Save CSV ─────────────────────────────────────
    print_section("Saving Results")
    save_results_csv(results, hardware_info)

    # ── Done ─────────────────────────────────────────────────
    print(BOLD + CYAN + "=" * 62 + RESET)
    print(BOLD + CYAN + "  Benchmark complete!  See benchmark_results.csv for data." + RESET)
    print(BOLD + CYAN + "=" * 62 + RESET)
    print()


if __name__ == "__main__":
    main()
