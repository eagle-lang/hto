#!/usr/bin/env bash
set -euo pipefail

# Public demonstration of one HTO source program on the selected backend.
# Usage: scripts/demo-image-blur.sh [auto|cpu|llvm|metal] [output.pgm]
backend="${1:-auto}"
output="${2:-results/demo/image_blurred_${backend}.pgm}"
mkdir -p "$(dirname "$output")"

zig build
zig-out/bin/hto demo-pgm \
  examples/image_blur.hto \
  examples/images/checker_gradient.pgm \
  "$output" \
  --backend="$backend"

echo "Open the generated image: $output"
