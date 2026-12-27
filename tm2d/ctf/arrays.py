"""The CTF and the wave (function) transfer function as NumPy arrays on a whole Fourier grid, evaluated by tm2d's
one implementation (ctf.ctf_filter, ctf.wave_transfer_filter) on the GPU."""
import dataclasses

import numpy as np

from .ctf import ctf_filter, wave_transfer_filter
from .ctf_params import CTFParams


def ctf_rfft(shape: tuple, pixel_size: float, params: CTFParams) -> np.ndarray:
    """The CTF H_w (ctf.ctf_filter; no factor 2) on the rfft2 half-plane (H, W // 2 + 1) of an (H, W) image, 0 at DC,
    complex128. Evaluated by ctf_filter on the GPU with every field folded in as a constant; rows are signed as in
    ComparatorCrossCorrelation's image-side CTF (row r > H // 2 is ky = r - H, the Nyquist row is +H // 2).
    params: every field fixed (no None)."""
    for f in dataclasses.fields(params):
        if getattr(params, f.name) is None:
            raise ValueError(f"CTF field {f.name} is None (searched): give a fixed value")
    import vkdispatch as vd
    import vkdispatch.codegen as vc
    H, W = (int(n) for n in shape)
    C = W // 2 + 1
    pix = float(pixel_size)
    out = vd.Buffer((H, C), vd.complex64)

    @vd.shader(exec_size=H * C)
    def ctf_shader(buff: vc.Buff[vc.c64]):
        ind = vc.global_invocation_id().x.to_dtype(vc.i32).to_register()
        row = (ind // C).to_register()
        pos = vc.new_vec2_register()
        pos.x = (ind % C).to_dtype(vc.f32)
        pos.y = row.to_dtype(vc.f32)
        with vc.if_block(row > H // 2):
            pos.y = (row - H).to_dtype(vc.f32)
        buff[ind] = ctf_filter((H, C), pos, params, pix, static_params=params)

    ctf_shader(out)
    return out.read(0).reshape(H, C).astype(np.complex128)


def wave_transfer_fft(shape: tuple, pixel_size: float, params: CTFParams) -> np.ndarray:
    """The wave (function) transfer function H = E exp(-i chi) (ctf.wave_transfer_filter) on the fft2 grid (H, W) of
    an (H, W) image, H(0) = 1, complex128; index k > N // 2 is the frequency k - N on both axes (the Nyquist row and 
    column are +N // 2). Evaluated on the GPU with every field folded in as a constant.
    params: every field fixed (no None)."""
    for f in dataclasses.fields(params):
        if getattr(params, f.name) is None:
            raise ValueError(f"CTF field {f.name} is None (searched): give a fixed value")
    import vkdispatch as vd
    import vkdispatch.codegen as vc
    H, W = (int(n) for n in shape)
    pix = float(pixel_size)
    out = vd.Buffer((H, W), vd.complex64)

    @vd.shader(exec_size=H * W)
    def wave_shader(buff: vc.Buff[vc.c64]):
        ind = vc.global_invocation_id().x.to_dtype(vc.i32).to_register()
        row = (ind // W).to_register()
        col = (ind % W).to_register()
        pos = vc.new_vec2_register()
        pos.x = col.to_dtype(vc.f32)
        pos.y = row.to_dtype(vc.f32)
        with vc.if_block(col > W // 2):
            pos.x = (col - W).to_dtype(vc.f32)
        with vc.if_block(row > H // 2):
            pos.y = (row - H).to_dtype(vc.f32)
        buff[ind] = wave_transfer_filter((H, W), pos, params, pix, static_params=params)

    wave_shader(out)
    return out.read(0).reshape(H, W).astype(np.complex128)
