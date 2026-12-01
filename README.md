# KerrLux

**First-principles Kerr black hole ray tracing and wave-optical 8K rendering**

![KerrLux flagship render showing a bright accretion flow and the black hole shadow](docs/gallery/flagship.jpg)

*Shot 01 of the current atlas, downsampled from the native 8K render.*

KerrLux traces light through a rotating black hole's spacetime on one or two CUDA GPUs. The current renderer combines compensated geodesic integration, a pressure-supported accretion flow through the ISCO, returning radiation, thermal spectra, and aperture diffraction in 1,649 lines of core source.

[Quick start](#quick-start) · [Gallery](#gallery) · [Physics and conventions](PHYSICS.md) · [Citation](#citation)

## Quick start

Build on Linux with Python 3.11+, CUDA 11.8, G++ 11, `pkg-config`, and the OpenEXR 3, libpng, and libjpeg development libraries. The build targets `sm_86` GPUs such as the RTX A6000. Set `NVCC` or `CXX` if your compilers are in different locations.

```bash
./build.sh
python3 render.py --batch configs/suite_16_clean_8k.toml \
  --only 01_reference_closeup_maelstrom \
  --set 'gpu_devices=[0]' \
  --set 'resolution=[960,540]' \
  --set 'spp_min_max=[4,16]' \
  --output-dir output/preview
```

FFmpeg is required for the batch color audit, including the preview above. The preview uses a procedural sky and writes a 16-bit PNG, a JPEG, a linear RGB OpenEXR, and a JSON audit. Set `starmap_hdr_path` to use an external linear RGB EXR sky.

The 16-shot atlas renders at 7680 × 4320 and uses GPUs 0 and 1 by default. For one GPU, append `--set 'gpu_devices=[0]'`.

```bash
python3 -u render.py --batch configs/suite_16_clean_8k.toml \
  --output-dir output/suite_16_clean_8k --resume
```

Each batch shot must pass the color audit before the renderer commits its output files and records the resolved settings, renderer hash, sample counts, and timings in `manifest.json`. The repository also includes the [2K supplements](configs/supp_2k_clean.toml), [1080p ablations](configs/ablation_1080p_clean.toml), and [1080p parameter sweeps](configs/sweeps_1080p_clean.toml).

Run `python3 render.py --self-test` to check the physics and compare one- and two-GPU rendering. On a single GPU, run `python3 render.py --physics-test --set 'gpu_devices=[0]'`.

## Gallery

| Extreme Kerr shadow | Nested photon subrings | Stellar-mass X-ray binary |
| :---: | :---: | :---: |
| ![Extreme Kerr D-shaped shadow close-up](docs/gallery/extreme-kerr.jpg) | ![Accretion flow and nested lensed subrings](docs/gallery/photon-subrings.jpg) | ![Blue and amber accretion flow around a stellar-mass black hole](docs/gallery/xray-binary.jpg) |
| Shot 02, extreme spin | Shot 07, optically thin disk | Shot 14, stellar-mass black hole |

## How it renders

- **Ray tracing.** The renderer integrates backward null geodesics in outgoing Cartesian Kerr–Schild coordinates and accumulates coordinate time. It uses a bounded analytic jump in the exterior when its error checks pass, continues with compensated RK4 otherwise, and retries unresolved paths in FP64.
- **Disk and color.** The disk model joins a transonic pressure solution around the ISCO to the outer circular disk and computes returning radiation between circular annuli. Thin-core frequency shifts use conserved photon quantities near the horizon. The wind and outer emissivity use parameterized models. Thermal spectra are mapped to CIE 1931 color.
- **Optics and scheduling.** A cuFFT Fraunhofer diffraction pass models the aperture. GPUs stream 32 × 32 pixel tiles, and the pixel sampling sequence does not depend on GPU scheduling.

| Source | Role |
|---|---|
| [`kerr.cu`](kerr.cu) | Geodesic integration, radiative transfer, tile scheduling, and diffraction |
| [`kerrlux_certified.hpp`](kerrlux_certified.hpp) | Exterior step, transonic flow, returning radiation, and critical-subring diagnostics |
| [`image_io.cpp`](image_io.cpp) | Exposure, tone mapping, and EXR, PNG, and JPEG output |
| [`render.py`](render.py) | Settings validation, image rendering, and resumable batches |

## Server validation

| Experiment | Measured result |
|---|---:|
| Native 8K production suite | 16 shots, 49.45 billion samples, 39.03 billion independent geodesics, 0 unresolved |
| Maximum normalized Hamiltonian residual on 10,000 strong-field rays | 2.8540462 × 10⁻⁶ |
| Finite-distance Schwarzschild shadow angle, at 500 gravitational radii | 0.001465% relative error |
| 4K one- versus two-GPU CUDA benchmark | 22.252 s versus 8.616 s, RGB RMSE 0 |

The server run completed 46 renders on RTX A6000 hardware across the atlas, supplements, ablations, and sweeps. See [PHYSICS.md](PHYSICS.md) for conventions and model scope.

## Citation

**Tongfei Chu and Guohao Zhang** (equal contribution), *KerrLux: First-Principles General Relativistic Black Hole Ray Tracing and Wave-Optical 8K Synthesis in 1,613 Lines of Clean-Room Code*, 2026 preprint.

```bibtex
@unpublished{chu2026kerrlux,
  title  = {KerrLux: First-Principles General Relativistic Black Hole Ray Tracing
            and Wave-Optical 8K Synthesis in 1,613 Lines of Clean-Room Code},
  author = {Chu, Tongfei and Zhang, Guohao},
  year   = {2026},
  note   = {Preprint}
}
```

Software citation metadata is available in [CITATION.cff](CITATION.cff). Source code is [MIT licensed](LICENSE).
