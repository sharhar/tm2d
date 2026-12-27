"""Prefiltered micrographs for coarse-to-fine searches.

The image-side CTF search scores X_d(u) = sum_s conj(T) conj(C_d) Y w e^{2 pi i s.u} / N / ||c_d * t||_w (see
ComparatorCrossCorrelation.compare_template). The image part, g_d = F^-1[Y w conj(C_d)], does not depend on the
template, so it can be computed once for the whole micrograph and cropped: on a crop that holds the template box
around a position, the correlation of the CTF-free template with g_d is exactly the full search's score there (the
score is a real-space sum over the template box). The norm needs the noise weights of g_d, w |C_d|^2 on the full
grid; ComparatorCrossCorrelation(..., prefiltered=True).norm_lag_weights turns them into exact lag-grid weights.

    g, noise_w = prefilter_micrograph(data, radial_weights, ctf_params, C1_values, pixel_size)
    comp = ComparatorCrossCorrelation((M, L, L), template_shape, prefiltered=True)
    A = comp.norm_lag_weights(noise_w, data.shape)          # once per defocus
    comp.set_data(crops_of_g, A_for_each_crop)              # Plan(...) renders CTF-free templates for this comparator

The CTF is ctf.ctf_filter, evaluated on the GPU on the micrograph's rfft2 grid with the same row convention as the
comparator's image-side CTF, so the prefiltered search and the full image-side search use the same C_d (any CTFParams:
phase plates, Zernike terms and complex CTFs included).
"""
import dataclasses

import numpy as np

from .ctf.arrays import ctf_rfft
from .ctf.ctf_params import CTFParams
from .weights import RadialWeights, edge_mask


def prefilter_micrograph(data: np.ndarray, weights: RadialWeights, ctf_params: CTFParams, C1_values, pixel_size: float,
                         pad=None):
    """The image side of the search, for each defocus C1: g_d = irfft2(rfft2(data) * w * conj(C_d)), with w the
    comparator's own resampled table (comparator_radial_table) so that crops of g_d reproduce a full fused search.

    data: (H, W) micrograph (mean-subtracted or not: w is 0 at DC). ctf_params: fixed fields except C1, which
    may be None (taken from `C1_values`, in A, > 0 = overfocus). Returns (g, noise_weights): g (D, H, W) float32, noise_weights (D, H, W//2+1)
    float64 = w |C_d|^2 (with DC and the Nyquist lines 0), for ComparatorCrossCorrelation.norm_lag_weights.
    C_d = H_w (no factor 2), so g is half and noise_weights a quarter of what they were when ctf_filter returned
    2 H_w; scores normalized with norm_lag_weights are unchanged.

    pad: None, or the size (int or (rows, columns)) of a zero-padded grid on which the filtering is done. Without it
    the filter acts on the micrograph's periodic grid, so the delocalized signal of a particle near one edge (the
    CTF's tails, a laser phase plate's ghosts) wraps around to the opposite edge. With it the mean-subtracted
    micrograph is placed in a larger field of zeros, filtered there, and cropped back: linear instead of circular
    filtering, exact once the padding exceeds the reach of the filter. g then has the micrograph's shape as before,
    and noise_weights are unchanged: they describe the noise on the micrograph's own grid."""
    from .comparators.cross_correlation import comparator_radial_table
    data = np.asarray(data, dtype=np.float64)
    H, W = data.shape
    w = comparator_radial_table(weights, (1, H, W)).evaluate((H, W))
    w[edge_mask((H, W))] = 0.0
    if pad is None:
        P = (H, W)
        w_pad = w
        Y = np.fft.rfft2(data)
    else:
        P = (int(pad), int(pad)) if np.isscalar(pad) else (int(pad[0]), int(pad[1]))
        if P[0] < H or P[1] < W:
            raise ValueError(f"pad {P} is smaller than the micrograph {(H, W)}")
        w_pad = comparator_radial_table(weights, (1, H, W)).evaluate(P)      # the same w(s), on the padded grid
        w_pad[edge_mask(P)] = 0.0
        buf = np.zeros(P)
        buf[:H, :W] = data - data.mean()
        Y = np.fft.rfft2(buf)
    g = np.empty((len(C1_values), H, W), np.float32)
    nw = np.empty((len(C1_values), H, W // 2 + 1))
    for i, d in enumerate(C1_values):
        p = CTFParams.from_arg_list(*[getattr(ctf_params, f.name) for f in dataclasses.fields(ctf_params)])
        p.C1 = float(d)
        C = ctf_rfft((H, W), pixel_size, p)
        if P == (H, W):
            g[i] = np.fft.irfft2(Y * w * np.conj(C), s=(H, W))
        else:
            g[i] = np.fft.irfft2(Y * w_pad * np.conj(ctf_rfft(P, pixel_size, p)), s=P)[:H, :W]
        nw[i] = w * np.abs(C) ** 2
    return g, nw


def crop(images: np.ndarray, center_yx, size: int):
    """Square crops (..., size, size) of (..., H, W) images, centered so that crop pixel (size // 2, size // 2) is
    image pixel center_yx; also returns the image coordinates (y0, x0) of crop pixel (0, 0). Raises if the crop
    leaves the image."""
    y0, x0 = int(center_yx[0]) - size // 2, int(center_yx[1]) - size // 2
    H, W = images.shape[-2:]
    if y0 < 0 or x0 < 0 or y0 + size > H or x0 + size > W:
        raise ValueError(f"crop {size} at {tuple(center_yx)} leaves the {H} x {W} image")
    return images[..., y0:y0 + size, x0:x0 + size], (y0, x0)
