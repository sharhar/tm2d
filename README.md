# tm2d

`tm2d` is a Python package for GPU-accelerated 2D template matching in cryo-EM, through Vulkan (vkdispatch). It contains the core algorithmic pieces: templates, CTF parameter handling, parameter grids, comparators, result containers, and execution plans.

tm2d searches micrographs or particle boxes for projections of a 3D structure (provided as atoms or a 3D density map). The search can be over orientation, pixel size, or any CTF parameter, including parameters of the [laser phase plate](https://doi.org/10.1126/science.aeh0665).

The companion package [`tm2d-utils`](https://github.com/matterwaves/tm2d-utils/) contains assorted tools for running `tm2d`.

## Dependencies

Runtime dependencies are listed in `pyproject.toml`:

- Python >= 3.10
- `numpy`
- `tqdm`
- `vkdispatch==0.1.0`
- `setuptools>=59.0`

A working Vulkan/vkdispatch setup is required to run template matching.

## Installation

From a local checkout:

```bash
cd /path/to/tm2d
python -m pip install .
```

For development, install in editable mode:

```bash
cd /path/to/tm2d
python -m pip install -e .
```

To verify the installed package version:

```bash
python -m pip show tm2d
```

## Reference

More information is available in our paper: [arXiv:2612.21127 [eess.SP]](https://arxiv.org/abs/2612.21127).
