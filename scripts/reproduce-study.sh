#!/usr/bin/env bash
set -euo pipefail

# Reproduces the analytical-cost baseline study. Hardware-calibrated evaluation
# should use a separately generated training model and held-out sizes.
zig build
zig-out/bin/hto study examples/fused_elementwise.hto \
  --sizes=1024,4096,16384,65536,262144,1048576 \
  --warmups=10 \
  --repetitions=30 \
  --bootstrap=5000 \
  --seed=5211582036751275332 \
  --fusion=on
