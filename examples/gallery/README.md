# General-purpose HTO example gallery

These programs demonstrate that HTO's typed buffers, pipeline dependencies,
compiler backends, and CPU/GPU scheduling apply across domains. None requires
domain-specific language syntax.

| Example | Domain | Computational pattern |
|---|---|---|
| `signal_energy.hto` | Signal processing | element-wise transform and reduction |
| `portfolio_value.hto` | Quantitative finance | element-wise product and reduction |
| `particle_update.hto` | Scientific simulation | chained element-wise kernels |
| `dense_layer.hto` | Machine learning | rectangular matrix multiplication and bias map |
| `field_relaxation.hto` | Numerical methods | 2D stencil, map, and reduction |
| `heat_diffusion.hto` | Physical simulation | repeated 2D stencils and resident intermediate buffers |
| `fork_join.hto` | Runtime systems | explicit branch parallelism and dependency join |

Validate every example with:

```console
scripts/check-example-gallery.sh
```

Representative CPU executions:

```console
zig-out/bin/hto run examples/gallery/signal_energy.hto samples=1,2,3,4

zig-out/bin/hto run examples/gallery/portfolio_value.hto \
  quantities=2,3,4 prices=10,20,5

zig-out/bin/hto run examples/gallery/particle_update.hto \
  velocities=2,-1,0.5 time_steps=0.25,0.25,0.25 positions=10,4,-2

zig-out/bin/hto run examples/gallery/dense_layer.hto \
  --dim=m=2 --dim=k=3 --dim=n=2 \
  activations=1,2,3,4,5,6 weights=1,0,0,1,1,1 bias=0.5,0.5,0.5,0.5

zig-out/bin/hto run examples/gallery/field_relaxation.hto \
  --dim=n=3 field=0,0,0,0,1,0,0,0,0
```

Use `run-llvm` or `run-metal` with the same arguments for an individual
backend. Use `benchmark-schedulers` with generated inputs to compare CPU-only,
GPU-only, threshold, cost-based, and locality-aware scheduling policies.

Run scalable scheduler studies for the complete gallery with:

```console
scripts/run-gallery-showcase.sh smoke
```

Run the larger visual heat-diffusion demonstration with generated input:

```console
scripts/demo-heat-diffusion.sh auto 512 512
```

Use `cpu`, `llvm`, or `metal` instead of `auto` to force a demonstration
backend. The command writes the generated input, transformed output, and
SHA-256 hashes under `results/demo/`.
