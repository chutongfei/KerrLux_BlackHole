# KerrLux

**First-principles Kerr black hole ray tracing and wave-optical 8K rendering**

![KerrLux flagship render showing a bright accretion flow and the black hole shadow](docs/gallery/flagship.jpg)

*Shot 01, the close-up used in Figure 1 of the preprint. This preview is downsampled from the native 8K render.*

KerrLux traces light through the spacetime of a rotating black hole and renders the result on one or two CUDA GPUs. Its 1,613 lines of core code combine relativistic ray tracing, a two-layer radiative model of the disk, spectral color integration, and aperture diffraction.

[Quick start](#quick-start) · [Gallery](#gallery) · [Physics and conventions](PHYSICS.md) · [Citation](#citation)

## Quick start

Build on Linux with Python 3.11+, CUDA 11.8, G++ 11, `pkg-config`, and the OpenEXR 3, libpng, and libjpeg development libraries. The build targets `sm_86` GPUs such as the RTX A6000. Set `NVCC` or `CXX` if your compilers are in different locations.

```bash
./build.sh
python3 render.py --batch configs/suite_16.toml \
  --only 01_reference_closeup_maelstrom \
  --set 'gpu_devices=[0]' \
  --set 'resolution=[960,540]' \
  --set 'spp_min_max=[4,16]' \
  --output-dir output/preview
```

The preview uses a procedural sky and writes PNG, JPEG, and linear RGB OpenEXR files. The code can also read an external linear RGB EXR sky through `starmap_hdr_path`.

For the full 16-shot, 7680 × 4320 atlas, install FFmpeg for the reference image audit and run the batch below. The suite uses GPUs 0 and 1 by default. For a single GPU, append `--set 'gpu_devices=[0]'`.

```bash
python3 -u render.py --batch configs/suite_16.toml \
  --output-dir output/suite_16_v5_8k --resume
```

The first native 8K shot must pass its audit before the batch renders later shots. The batch records per-shot parameters and statistics in `manifest.json`. To run the analytical checks separately, use `python3 render.py --physics-test --set 'gpu_devices=[0]'`.

## Gallery

| Extreme Kerr shadow | Nested photon subrings | Stellar-mass X-ray binary |
| :---: | :---: | :---: |
| ![Extreme Kerr D-shaped shadow close-up](docs/gallery/extreme-kerr.jpg) | ![Accretion flow and nested lensed subrings](docs/gallery/photon-subrings.jpg) | ![Blue and amber accretion flow around a stellar-mass black hole](docs/gallery/xray-binary.jpg) |
| Shot 02, spin $a_* = 0.99$ | Shot 07, optically thin disk | Shot 14, blue–amber lensing |

## How it renders

- **Ray tracing.** Backward null geodesics in Cartesian Kerr–Schild coordinates use mixed-precision integration and retry difficult rays in FP64. Horizon-bound rays can be pruned with a Bernstein-polynomial test.
- **Light and color.** A thin, relativistic disk core is coupled to a parameterized wind and dust model. An 11-node Planck-spectrum quadrature maps the emission to CIE 1931 color.
- **Optics and scheduling.** A cuFFT Fraunhofer diffraction pass models the aperture. GPUs stream 32 × 32 pixel tiles, and the pixel sampling sequence does not depend on GPU scheduling.

| Source | Role |
|---|---|
| [`kerr.cu`](kerr.cu) | Geodesic integration, radiative transfer, tile scheduling, and diffraction |
| [`image_io.cpp`](image_io.cpp) | Exposure, tone mapping, and EXR, PNG, and JPEG output |
| [`render.py`](render.py) | Settings validation, image rendering, and resumable batches |

## Results reported in the preprint

| Experiment | Reported result |
|---|---:|
| Native 8K production suite | 16 shots, 48.83 billion rays, 0 unresolved rays |
| Maximum normalized Hamiltonian drift on 10,000 strong-field rays | 2.9181 × 10⁻⁶ |
| Finite-distance Schwarzschild shadow angle, at 500 gravitational radii | 0.001465% relative error |
| 8K diffraction pass | 1,086 MiB peak device memory |

These measurements describe the preprint’s experiments on RTX A6000 hardware. See [PHYSICS.md](PHYSICS.md) for coordinate conventions and modeling assumptions.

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
