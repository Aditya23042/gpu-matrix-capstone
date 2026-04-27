# GPU Matrix Multiplication Benchmark

## Coursera GPU Computing Capstone Project

## Project Overview

This project compares matrix multiplication performance on CPU and GPU using Python. The goal is to demonstrate how GPU parallel computing can significantly accelerate large mathematical operations.

The benchmark tests multiple matrix sizes and compares execution time between CPU (NumPy) and GPU (PyTorch with DirectML).

## Technologies Used

* Python 3.12
* NumPy
* PyTorch
* DirectML
* AMD RX 9060 XT GPU

## How GPU Is Used

PyTorch tensors are moved to the DirectML device, which allows matrix multiplication workloads to run on the AMD GPU instead of the CPU.

## Files Included

* main.py
* requirements.txt
* benchmark_results.csv
* README.md

## How to Run

```bash
py -3.12 main.py
```

## Benchmark Results

The GPU achieved strong acceleration compared to CPU execution.

Example results:

* 500x500 → 5.36x faster
* 1000x1000 → 152.44x faster
* 2000x2000 → 9.47x faster
* 4000x4000 → 15.26x faster

Average GPU Speedup: 45.63x

## What This Demonstrates

This project shows that GPUs are highly effective for parallel workloads such as matrix multiplication, which is commonly used in machine learning, simulations, and scientific computing.

## Author

Aditya Chaudhary
Coursera Capstone Project
2026