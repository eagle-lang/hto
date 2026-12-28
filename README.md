# hto

A heterogeneous task scheduler and compiler for data-parallel workloads. HTO compiles a declarative task graph language into native CPU kernels (via LLVM 21) and GPU compute shaders (via Metal), then schedules execution across both devices using cost-model-driven placement. - 

## Mini-update from me.
This was an explored idea. I am going to revisit it for sure. This research has lead to start contributing to [modular](https://github.com/modular/modular) because they're solving the same problem of heterogenous programming/hardware. I am also digging into [MLIR](mlir.llvm.org) because it is a key building block for AI compilers.

## Motivation

Modern hardware is heterogeneous — CPUs, GPUs, and specialized accelerators sit on the same die or behind the same memory bus, yet most programming models force developers to target each device separately. Frameworks like CUDA, Metal, and OpenCL expose low-level device-specific APIs, leaving the programmer responsible for data placement, transfer scheduling, and workload partitioning.

HTO explores a different approach: a single declarative language where the programmer describes *what* computation to perform and *where* it could run, while the compiler and scheduler decide *how* to execute it efficiently. The goal is to build toward a unified programming model for heterogeneous architectures — one where adding a new backend (a different GPU vendor, an NPU, an FPGA) does not require rewriting application code.

This project is research-driven, built to investigate cost-model-driven scheduling across CPU and GPU devices. It serves as a testbed for questions like: at what input size does GPU execution overtake CPU? How much does data transfer overhead erode GPU gains? Can hardware calibration produce scheduling decisions that outperform static heuristics? The calibration and benchmarking infrastructure exists specifically to measure and answer these questions empirically.

## Overview

HTO defines a small language for expressing data-parallel operations — element-wise maps, reductions, and linear pipelines of tasks. Each task declares a device placement (`@cpu`, `@gpu`, or `@auto`), and the compiler lowers the entire program through a multi-stage pipeline:

```
source.hto -> lexer -> parser -> AST -> semantic analysis -> Graph IR -> Kernel IR -> LLVM / Metal
```

When placement is `@auto`, the scheduler uses either an analytical cost model or hardware-calibrated measurements to decide whether each task runs on CPU or GPU, accounting for data transfer overhead between devices.

## Language

```
task vec_add(a: array<f32>[n], b: array<f32>[n]) -> output: array<f32>[n] @gpu {
    map add(a, b) -> output;
}

task save(result: array<f32>[n]) @cpu {}

pipeline vector_addition {
    vec_add -> save
}
```

Tasks are schedulable units with typed parameters, an optional named output, and a device placement annotation. Operations inside a task body are restricted to `map` (element-wise) and `reduce` (aggregation) so the compiler can estimate work and generate code for both CPU and GPU backends.

Supported scalar types: `f16`, `f32`, `f64`, `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `bool`.

Container types: `array<T>`, `array<T>[n]` (sized), `matrix<T>`.

Pipelines declare linear task dependency chains using `->` syntax.

## Prerequisites

- [Zig](https://ziglang.org/download/) (latest stable)
- [LLVM 21](https://releases.llvm.org/) with development headers

### macOS

```sh
brew install llvm
```

The default `llvm-prefix` is `/opt/homebrew/opt/llvm`. Metal support is available automatically on macOS through the system frameworks.

### Linux

```sh
sudo apt-get install llvm-21-dev llvm-21-tools clang-21
```

Pass the LLVM prefix when building:

```sh
zig build -Dllvm-prefix=/usr/lib/llvm-21
```

Metal GPU support is not available on Linux. The build system links a stub that reports no Metal device, so all other functionality (compiler, LLVM backend, CPU runtime, benchmarks) works normally.

## Building

```sh
git clone https://github.com/eagle-lang/hto.git
cd hto
zig build
```

To specify a custom LLVM installation:

```sh
zig build -Dllvm-prefix=/path/to/llvm
```

## Running tests

```sh
zig build test
```

Run the structured-language conformance suite:

```sh
zig build conformance
```

## Usage

The `hto` binary exposes subcommands organized by purpose.

### Validation and inspection

```sh
hto check examples/example.hto          # validate a program
hto lexer examples/example.hto          # print the token stream
hto parser examples/example.hto         # print the AST
hto ir examples/example.hto             # print the buffer-aware Graph IR
hto inspect examples/example.hto        # print the task graph
hto inspect-ast examples/example.hto    # print the parsed AST
```

### Code generation

```sh
hto emit-llvm examples/example.hto      # emit optimized LLVM IR
hto emit-metal examples/example.hto     # emit Metal Shading Language source
hto build examples/example.hto          # build LLVM IR, object, dylib, and manifest
```

### Execution

Inputs are passed as `name=value,value,...` assignments.

```sh
# CPU reference interpreter
hto run examples/vector_addition.hto a=1,2,3 b=4,5,6

# LLVM-compiled native CPU execution
hto run-llvm examples/vector_addition.hto a=1,2,3 b=4,5,6

# Metal GPU execution (macOS only)
hto run-metal examples/vector_addition.hto a=1,2,3 b=4,5,6

# Scheduled CPU/GPU overlap
hto run-async examples/example.hto --size=1048576
```

### Benchmarking

```sh
# Compare Zig reference vs LLVM O3
hto benchmark examples/example.hto --size=1048576

# Compare scheduling policies across CPU and Metal
hto benchmark-schedulers examples/example.hto --size=1048576

# Measure CPU/Metal overlap
hto benchmark-async examples/example.hto --size=1048576
```

Benchmark options: `--warmups=N`, `--repetitions=N`, `--bootstrap=N`, `--seed=N`, `--size=N`.

### Hardware calibration

Calibration measures actual CPU vs GPU execution times across input sizes and fits linear cost models for the scheduler.

```sh
hto calibrate examples/example.hto
hto calibrate examples/example.hto --sizes=1024,4096,16384,65536,262144,1048576
```

Use calibration data in benchmarks:

```sh
hto benchmark-schedulers examples/example.hto --calibration=results/calibration/example/calibration-<timestamp>.json
```

### Research commands

```sh
# Eight-policy size sweep
hto study examples/example.hto --sizes=1024,65536,1048576

# Multi-DAG publication suite
hto evaluate --preset=quick
```

## Project structure

```
src/
  lexer/          Tokenizer
  tokens/         Token definitions and constants
  parser/         Recursive descent parser
  ast/            Abstract syntax tree types
  semantic/       Type checking and validation
  ir/             Graph IR and Kernel IR
  backend/        LLVM code generation
  codegen/        Metal MSL generation
  artifact/       Build artifact packaging (IR, objects, dylibs, manifests)
  runtime/        CPU interpreter, LLVM loader, Metal bridge, scheduled executor
  scheduler/      Cost-model-driven device placement
  calibration/    Hardware profiling and linear model fitting
  benchmark/      Timing, statistics, and comparison runners
  study/          Multi-size and multi-policy research sweeps
  adapters/       I/O adapters (PGM image support)
  cli.zig         Command-line argument parsing
  diagnostics.zig Error reporting with source locations
  root.zig        Top-level compilation and execution pipeline
  main.zig        Entry point
examples/         HTO source files demonstrating language features
scripts/          Helper and demo scripts
playground/       Web playground
studio/           Visualization tooling
```

## License

See the repository for license information.
