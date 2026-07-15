#!/usr/bin/env bash
set -euo pipefail

# Generates a deterministic thermal field and runs a four-step diffusion
# pipeline through HTO's optional PGM buffer adapter. PGM is used only for
# demonstration I/O; the HTO program itself contains domain-neutral matrix and
# stencil operations.
#
# Usage: scripts/demo-heat-diffusion.sh [auto|cpu|llvm|metal] [width] [height]
backend="${1:-auto}"
width="${2:-512}"
height="${3:-512}"

case "$backend" in
  auto|cpu|llvm|metal) ;;
  *)
    echo "usage: $0 [auto|cpu|llvm|metal] [width] [height]" >&2
    exit 2
    ;;
esac

case "$width:$height" in
  *[!0-9:]*|0:*|*:0)
    echo "width and height must be positive integers" >&2
    exit 2
    ;;
esac

result_dir="results/demo/heat-diffusion-${width}x${height}-${backend}"
input="$result_dir/input.pgm"
output="$result_dir/output.pgm"
mkdir -p "$result_dir"

# A cool field with two hot regions gives a recognizable diffusion result.
# ASCII P2 keeps the generated artifact portable and easy to inspect.
awk -v width="$width" -v height="$height" 'BEGIN {
  print "P2";
  print width, height;
  print 255;
  for (y = 0; y < height; y++) {
    for (x = 0; x < width; x++) {
      dx1 = x - width * 0.32; dy1 = y - height * 0.42;
      dx2 = x - width * 0.70; dy2 = y - height * 0.62;
      r1 = dx1 * dx1 + dy1 * dy1;
      r2 = dx2 * dx2 + dy2 * dy2;
      hot1 = r1 < (width * 0.10) * (width * 0.10);
      hot2 = r2 < (width * 0.07) * (width * 0.07);
      value = hot1 ? 255 : (hot2 ? 180 : 8);
      printf "%d%s", value, (x + 1 == width ? "\n" : " ");
    }
  }
}' > "$input"

zig build
zig-out/bin/hto demo-pgm \
  examples/gallery/heat_diffusion.hto \
  "$input" \
  "$output" \
  --backend="$backend"

shasum -a 256 "$input" "$output" > "$result_dir/artifacts.sha256"

echo "HTO heat-diffusion demonstration complete"
echo "  source: examples/gallery/heat_diffusion.hto"
echo "  input:  $input"
echo "  output: $output"
echo "  hashes: $result_dir/artifacts.sha256"
