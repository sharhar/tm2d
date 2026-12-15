"""Atomic template with Peng scattering factors: per-element form factors, per-atom B factors, off-grid positions.

The projected potential of the model, on the rfft grid of the template box (x = column, y = row; x_c the center pixel):

    G(s) = 47.878 V A^2 * sum_j w_j f_{e_j}(|M s|) exp(-B_j |M s|^2 / 4) exp(-i 2 pi s . (M^T x_j + x_c))     [V A^3]

with Peng et al. (1996) five-Gaussian electron scattering factors f_e(q) = sum_i a_i exp(-b_i q^2 / 4), atom positions
x_j = the first two components of R^T r_j (R = Rz(rot) Ry(tilt) Rz(psi), the pose convention of every tm2d template),
B_j = beta (bfactor_scaling B_PDB + b_min) + extra_B, optional weights w_j (occupancies) and the magnification
matrix M of RELION (rlnMagMat; the CTFParams mag_matrix).

How it is computed (Gaussian gridding, a type-1 nonuniform FFT, one grid per element): write B_j = B_ref(e) + dB_j
with B_ref(e) the smallest B of element e. Each atom is spread onto its element's grid, oversampled 2x, as a 2D
Gaussian with B = dB_j + b_s, b_s = b_spread * pix^2, out to the radius where it falls below eps_window. Each grid is
transformed and cropped to the image band, and

    G(s) = sum_e grid_e(s) * exp(+b_s |M s|^2 / 4) * 47.878 f_e(|M s|) exp(-B_ref(e) |M s|^2 / 4).

The per-atom part exp(-dB_j s^2 / 4) is carried by the spreading kernel and the per-element part is applied in
Fourier space, so the result is exact up to aliasing (suppressed by ~exp(-b_s / (2 pix^2)) at Nyquist) and the window
truncation (eps_window). vkdispatch has only 32-bit integer atomics, so the grids are accumulated in fixed point
split over two int32 planes (high bits and low 16 bits; valid up to 32767 contributions per grid point).

Output: the real-space contrast 2 sigma [(P phi) * h_w](x) on the pixel grid, i.e. irfft2(2 sigma H_w G) / pix^2,
with sigma = sigma_e / cos(kappa) (default), sigma_e, or 1. Without the CTF (apply_ctf=False, for the image-side
search): sigma (P phi), with its true mean.
"""
from typing import Literal, Optional, Tuple

import numpy as np
import vkdispatch as vd
import vkdispatch.codegen as vc
from vkdispatch.codegen.abbreviations import Buff, Const, c64, f32, i32

from ..plan import Template
from ..base_template import per_slot_rotations
from ..constants import sigma_e, kappa_from_amp_contrast
from ..ctf.ctf import CTFParams, apply_ctfs_to_rfft_signals
from .peng_factors import PENG_FACTORS, PENG_ELEMENTS

H2_OVER_2PI_M0_E = 47.878          # h^2 / (2 pi m0 e) [V A^2]: Phi_j = 47.878 V A^2 * f_e [A]
SPREAD_LANES = 32                  # threads per atom in the spreading shader (one warp)
FIX_BITS = 30                      # each contribution is scaled to <= 2^30 before splitting into high / low 16 bits


def peng_factors():
    """Peng et al. (1996) factors: ({element: a_i [A]}, {element: b_i [A^2]}), f_e(q) = sum_i a_i exp(-b_i q^2 / 4)."""
    return ({k: np.array(v[0], float) for k, v in PENG_FACTORS.items()},
            {k: np.array(v[1], float) for k, v in PENG_FACTORS.items()})


def effective_bfactors(bfactors, beta=0.25, bfactor_scaling=1.0, b_min=0.0, extra_B=0.0) -> np.ndarray:
    """B_j [A^2] = beta (bfactor_scaling B_PDB + b_min) + extra_B. beta = 1/4 is used by cisTEM
    (the scattering factor is in the amplitude)."""
    return beta * (bfactor_scaling * np.asarray(bfactors, float) + b_min) + extra_B


def _pixel_size_type(pixel_size):
    return Const[vd.float32] if isinstance(pixel_size, float) else vc.Var[vd.float32]


@vd.shader(exec_size=lambda args: args.buf.size)
def _zero_int(buf: Buff[i32]):
    buf[vc.global_invocation_id().x] = 0


class TemplateAtomic(Template):
    supports_ctf_free = True

    def __init__(self,
                 shape: Tuple[int, int],
                 atomic_coords: np.ndarray,
                 elements,
                 bfactors: Optional[np.ndarray] = None,
                 weights: Optional[np.ndarray] = None,
                 beta: float = 0.25,
                 bfactor_scaling: float = 1.0,
                 b_min: float = 0.0,
                 extra_B: float = 0.0,
                 mag_matrix: Optional[np.ndarray] = None,
                 disable_ctf: bool = False,
                sigma: Optional[Literal["sigma_kappa", "sigma_e"]] = "sigma_kappa",
                 b_spread: float = 16.0,
                 eps_window: float = 1e-6,
                 keep_dc: bool = False):
        """shape: (height, width) of the template box, both even.
        atomic_coords: (N, 3) [A], centered where the particle's center should be (x, y, z).
        elements: N element symbols ("C", "N", "O", ...).
        bfactors: N B factors [A^2] as in the PDB (default 0); effective B_j = beta (bfactor_scaling B + b_min) + extra_B.
        weights: N weights in [0, 1] (occupancies), default 1.
        mag_matrix: RELION's magnification matrix M; pass the same M to CTFParams.
        disable_ctf: True renders without any CTF (a search without CTF).
        sigma: "sigma_kappa" (sigma_e / cos kappa, the default), "sigma_e", or None (output in V A). With
            amp_contrast searched (None in the CTFParams), kappa differs from slot to slot while one sigma serves
            all of them, so sigma_e is used: normalized scores do not depend on sigma, but absolute amplitudes are
            then smaller by cos kappa.
        b_spread [pix^2], eps_window: accuracy of the gridding (the defaults are exact to single precision).
        keep_dc: keep the DC of the template with CTF (its true mean on the box), instead of zeroing it.
            For matching in a micrograph larger than the box, together with
            ComparatorCrossCorrelation(mean_subtraction="none"). CTF-free projections always keep their mean."""
        coords = np.asarray(atomic_coords, float)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("atomic_coords must have shape (N, 3)")
        elements = np.array([str(e).strip().upper() for e in elements])
        if len(elements) != len(coords):
            raise ValueError(f"{len(elements)} elements for {len(coords)} atoms")
        bfactors = np.zeros(len(coords)) if bfactors is None else np.asarray(bfactors, float)
        if sigma not in ("sigma_kappa", "sigma_e", None):
            raise ValueError(f"sigma must be 'sigma_kappa', 'sigma_e' or None, not {sigma!r}")
        if int(shape[0]) % 2 or int(shape[1]) % 2:
            raise ValueError(f"template box {tuple(shape)} must have even sizes")
        A, Bp = peng_factors()
        missing = sorted(set(elements) - PENG_ELEMENTS)
        if missing:
            raise ValueError(f"no Peng factors for elements {missing}")
        Bj = effective_bfactors(bfactors, beta, bfactor_scaling, b_min, extra_B)
        if np.any(Bj < 0):
            raise ValueError("negative effective B factor")

        self.element_names = sorted(set(elements))
        self.B_ref = np.array([Bj[elements == e].min() for e in self.element_names])
        self.peng_a = [H2_OVER_2PI_M0_E * A[e] for e in self.element_names]     # [V A^3]
        self.peng_b = [Bp[e] for e in self.element_names]                       # [A^2]
        g = np.array([self.element_names.index(e) for e in elements])
        items = np.zeros((len(coords), 8), dtype=np.float32)
        items[:, :3] = coords
        items[:, 3] = g
        items[:, 4] = Bj - self.B_ref[g]                                        # dB_j >= 0
        items[:, 5] = 1.0 if weights is None else np.asarray(weights, float)
        if np.any(items[:, 5] < 0) or np.any(items[:, 5] > 1):
            raise ValueError("atom weights must be in [0, 1]")
        order = np.lexsort((items[:, 4], g))                                    # similar windows per warp
        self.items = np.ascontiguousarray(items[order])
        self.items_buffer = vd.asbuffer(self.items)
        self.n_atoms = len(coords)
        self.n_groups = len(self.element_names)

        self.shape = (int(shape[0]), int(shape[1]))
        self.os = 2
        self.fine_shape = (self.os * self.shape[0], self.os * self.shape[1])
        self.M = np.eye(2) if mag_matrix is None else np.asarray(mag_matrix, float).reshape(2, 2)
        self.Q = np.linalg.inv(self.M.T @ self.M)                     # |M^-T r|^2 = r^T Q r
        self.det_M = abs(float(np.linalg.det(self.M)))
        self.k_M = 1.0 / np.sqrt(np.linalg.eigvalsh(self.Q).min())    # radius margin for the distorted window
        self.disable_ctf = disable_ctf
        self.sigma = sigma
        self.keep_dc = bool(keep_dc)
        self.b_spread = float(b_spread)
        self.log_eps = float(np.log(1.0 / eps_window))

        Hf, Wf = self.fine_shape
        self._shaders = {}
        self.fine_int = vd.Buffer((self.n_groups * 2 * Hf * Wf,), vd.int32)
        self.fine_buffer = vd.RFFTBuffer((self.n_groups, Hf, Wf))

    # rows 0, 1 of the matrix = M^T (R^T)[:2, :]: projected, magnified detector coordinates [A]
    def _get_rotation_matrices(self, rotations: np.ndarray) -> np.ndarray:
        a = np.deg2rad(np.asarray(rotations, float).reshape(-1, 3))
        c1, s1, c2, s2, c3, s3 = np.cos(a[:, 0]), np.sin(a[:, 0]), np.cos(a[:, 1]), np.sin(a[:, 1]), np.cos(a[:, 2]), np.sin(a[:, 2])
        R = np.empty((len(a), 3, 3))                                  # R = Rz(rot) Ry(tilt) Rz(psi)
        R[:, 0, 0] = c1 * c2 * c3 - s1 * s3; R[:, 0, 1] = -c1 * c2 * s3 - s1 * c3; R[:, 0, 2] = c1 * s2
        R[:, 1, 0] = s1 * c2 * c3 + c1 * s3; R[:, 1, 1] = -s1 * c2 * s3 + c1 * c3; R[:, 1, 2] = s1 * s2
        R[:, 2, 0] = -s2 * c3;               R[:, 2, 1] = s2 * s3;                 R[:, 2, 2] = c2
        Rt = np.transpose(R, (0, 2, 1))                               # atoms move to R^T r
        out = np.zeros((len(a), 4, 4), dtype=np.float64)
        out[:, :2, :3] = np.einsum("ab,nbc->nac", self.M.T, Rt[:, :2, :])
        out[:, 2, :3] = Rt[:, 2, :]
        out[:, 3, 3] = 1.0
        return np.ascontiguousarray(np.transpose(out, (0, 2, 1))).astype(np.float32)   # column-major for the shader

    def get_shape(self) -> tuple:
        return self.shape

    def _sigma_value(self, ctf_params: CTFParams) -> float:
        if self.sigma is None:
            return 1.0
        sig = float(sigma_e(float(ctf_params.HT)))
        # a searched amp_contrast (None) has no single kappa: sigma_e (see the sigma argument)
        if self.sigma == "sigma_kappa" and ctf_params.amp_contrast is not None:
            sig = sig / float(np.cos(kappa_from_amp_contrast(float(ctf_params.amp_contrast))))
        return sig

    def _check_mag(self, ctf_params: CTFParams):
        vals = (ctf_params.mag_00, ctf_params.mag_01, ctf_params.mag_10, ctf_params.mag_11)
        if all(isinstance(v, (int, float, np.floating)) for v in vals):
            if not np.allclose(np.array(vals, float).reshape(2, 2), self.M, atol=1e-7):
                raise ValueError("the CTFParams mag_matrix differs from the template's mag_matrix; pass the same M to both")

    def _spread(self, rotation, pixel_size):
        key = ("spread", isinstance(rotation, np.ndarray), isinstance(pixel_size, float))
        if key not in self._shaders:
            Hf, Wf = self.fine_shape
            plane = Hf * Wf
            os_, bs, log_eps = float(self.os), self.b_spread, self.log_eps
            Q = [[float(q) for q in row] for row in self.Q]
            k_M = float(self.k_M)
            rotation_type = Const[vc.m4] if isinstance(rotation, np.ndarray) else vc.Var[vc.m4]
            four_pi2 = float(4 * np.pi ** 2)
            lanes = SPREAD_LANES

            @vd.shader(exec_size=self.items.shape[0] * lanes,
                       arg_type_annotations=[Buff[i32], Buff[f32], rotation_type, _pixel_size_type(pixel_size)])
            def spread(grid: Buff[i32], items: Buff[f32], rot, pix):
                gid = vc.global_invocation_id().x.to_dtype(i32).to_register()
                ind = (gid // lanes).to_register()        # atom
                lane = (gid % lanes).to_register()        # the lanes of one atom share its window
                base = (ind * 8).to_register()
                pos = vc.new_vec4_register()
                pos.x = items[base + 0]
                pos.y = items[base + 1]
                pos.z = items[base + 2]
                pos.w = 1
                pos[:] = rot * pos
                goff = (items[base + 3].to_dtype(i32) * (2 * plane)).to_register()
                h = (pix / os_).to_register()
                Bs = (bs * pix * pix).to_register()
                Bt = (items[base + 4] + Bs).to_register()
                # fixed point: contribution / unit <= 2^30, unit = (4 pi / b_s) h^2 / det M / 2^30 (the peak at dB = 0)
                rel = ((Bs / Bt) * items[base + 5] * float(2 ** FIX_BITS)).to_register()
                u = (pos.x / h + float(Wf // 2)).to_register()      # column (center pixel W // 2 -> fine 2 (W // 2))
                v = (pos.y / h + float(Hf // 2)).to_register()      # row
                R = (vc.ceil(vc.sqrt(Bt * (log_eps / four_pi2)) / h * k_M).to_dtype(i32) + 1).to_register()
                iu0 = vc.floor(u + 0.5).to_dtype(i32).to_register()
                iv0 = vc.floor(v + 0.5).to_dtype(i32).to_register()
                cut = vc.new_float_register(log_eps)
                # One flat loop over the (2R + 1)^2 window, strided over the atom's lanes (nested while loops with a
                # runtime bound and atomics inside ran only 4 iterations on this driver, although the code is correct).
                w = (2 * R + 1).to_register()
                nwin = (w * w).to_register()
                k = vc.new_int_register(0)
                k[:] = lane
                with vc.while_block(k < nwin):
                    dy = ((k // w) - R).to_register()
                    dx = ((k % w) - R).to_register()
                    ddy = (((iv0 + dy).to_dtype(f32) - v) * h).to_register()
                    ddx = (((iu0 + dx).to_dtype(f32) - u) * h).to_register()
                    e = ((Q[0][0] * ddx * ddx + 2 * Q[0][1] * ddx * ddy + Q[1][1] * ddy * ddy) * four_pi2 / Bt).to_register()
                    with vc.if_block(e < cut):
                        n = vc.floor(rel * vc.exp(-e) + 0.5).to_dtype(i32).to_register()
                        with vc.if_block(n != 0):
                            row = (((iv0 + dy) + 8 * Hf) % Hf).to_register()
                            col = (((iu0 + dx) + 8 * Wf) % Wf).to_register()
                            idx = (goff + row * Wf + col).to_register()
                            vc.atomic_add(grid[idx], n >> 16)
                            vc.atomic_add(grid[idx + plane], n & 65535)
                    k += lanes

            self._shaders[key] = spread
        self._shaders[key](self.fine_int, self.items_buffer, rotation, pixel_size)

    def _ints_to_float(self, pixel_size):
        key = ("to_float", isinstance(pixel_size, float))
        if key not in self._shaders:
            Hf, Wf = self.fine_shape
            plane = Hf * Wf
            os_, bs, det_M = float(self.os), self.b_spread, self.det_M
            four_pi = float(4 * np.pi)

            @vd.shader(exec_size=self.n_groups * Hf * (Wf + 2),
                       arg_type_annotations=[Buff[f32], Buff[i32], _pixel_size_type(pixel_size)])
            def to_float(out: Buff[f32], grid: Buff[i32], pix):
                ind = vc.global_invocation_id().x.to_dtype(i32).to_register()
                gidx = (ind // (Hf * (Wf + 2))).to_register()
                rem = (ind % (Hf * (Wf + 2))).to_register()
                row = (rem // (Wf + 2)).to_register()
                col = (rem % (Wf + 2)).to_register()
                with vc.if_block(col >= Wf):
                    out[ind] = 0.0
                    vc.return_statement()
                h = (pix / os_).to_register()
                unit = (four_pi / (bs * pix * pix) * h * h / det_M / float(2 ** FIX_BITS)).to_register()
                gi = (gidx * (2 * plane) + row * Wf + col).to_register()
                val = (grid[gi].to_dtype(f32) * 65536.0 + grid[gi + plane].to_dtype(f32)).to_register()
                out[ind] = val * unit

            self._shaders[key] = to_float
        self._shaders[key](self.fine_buffer, self.fine_int, pixel_size)

    def _crop_filter(self, out_buffer, pixel_size, ctf_params, template_count, ctf_args, sigma_val, slots, disable_ctf,
                     raw=False):
        """Element form factors, deconvolution of the spreading kernel, crop to the image band, then the CTFs of
        `slots` (indices of the template slots this projection fills)."""
        key = ("crop", isinstance(pixel_size, float), template_count, float(sigma_val), tuple(slots), bool(disable_ctf),
               tuple(str(x) for x in ctf_params.get_type_list(template_count)), raw, self.keep_dc)
        if key not in self._shaders:
            H, W = self.shape
            Hf, Wf = self.fine_shape
            W2, Wf2 = W // 2 + 1, Wf // 2 + 1
            gplane = Hf * Wf2
            M = [[float(m) for m in row] for row in self.M]
            bs = self.b_spread
            norm = float(sigma_val / (H * W))
            shape3 = out_buffer.shape
            zero_dc = not self.keep_dc
            groups = [([float(a) for a in self.peng_a[e]], [float(b) for b in self.peng_b[e]], float(self.B_ref[e]))
                      for e in range(self.n_groups)]

            @vd.shader(exec_size=H * W2,
                       arg_type_annotations=[Buff[c64], Buff[c64], _pixel_size_type(pixel_size),
                                             *ctf_params.get_type_list(template_count)])
            def crop(out: Buff[c64], fine: Buff[c64], pix, *args):
                tid = vc.global_invocation_id().x.to_dtype(i32).to_register()
                c = (tid % W2).to_register()
                r = (tid // W2).to_register()
                ky = (((r + H // 2) % H) - H // 2).to_register()        # signed row frequency, H/2 -> -H/2
                fidx = (((ky + Hf) % Hf) * Wf2 + c).to_register()
                sx = (c.to_dtype(f32) / (W * pix)).to_register()
                sy = (ky.to_dtype(f32) / (H * pix)).to_register()
                mx = (M[0][0] * sx + M[0][1] * sy).to_register()
                my = (M[1][0] * sx + M[1][1] * sy).to_register()
                q4 = ((mx * mx + my * my) / 4).to_register()            # |M s|^2 / 4
                vr = vc.new_float_register(0)
                vi = vc.new_float_register(0)
                for gi, (a, b, Bref) in enumerate(groups):
                    fe = vc.new_float_register(0)
                    for a_i, b_i in zip(a, b):
                        fe[:] = fe + a_i * vc.exp(-(b_i + Bref) * q4)
                    gv = fine[fidx + gi * gplane].to_register()
                    vr[:] = vr + gv.real * fe
                    vi[:] = vi + gv.imag * fe
                dec = vc.exp(bs * pix * pix * q4).to_register()
                vr[:] = vr * dec
                vi[:] = vi * dec
                if raw:                                                 # G [V A^3]: no sigma, normalization or CTF
                    res0 = fine[fidx].to_register()
                    res0.real = vr
                    res0.imag = vi
                    out[tid] = res0
                    return
                fac = (norm / (pix * pix)).to_register()
                res0 = fine[fidx].to_register()
                res0.real = vr * fac
                res0.imag = vi * fac
                for k in slots:
                    res = res0.to_register()
                    if not disable_ctf:
                        apply_ctfs_to_rfft_signals(res, [res], [k], tid, shape3, pix, ctf_params, args, zero_dc=zero_dc)
                    out[tid + H * W2 * k] = res

            self._shaders[key] = crop
        self._shaders[key](out_buffer, self.fine_buffer, pixel_size, *ctf_args)

    def _project(self, rotation, pixel_size):
        """Spread the atoms at one rotation and transform the element grids (left in self.fine_buffer)."""
        _zero_int(self.fine_int)
        self._spread(rotation, pixel_size)
        self._ints_to_float(pixel_size)
        vd.fft.rfft2(self.fine_buffer)

    def projected_potential_ft(self, rotation, pixel_size: float) -> np.ndarray:
        """G(s) on the rfft grid (H, W // 2 + 1) [V A^3] for one rotation (rot, tilt, psi) [deg]: the projected
        potential without sigma, CTF, or normalization (see the module docstring), complex128."""
        rot = self.get_rotation_matrices(np.asarray(rotation, np.float32).reshape(1, 3))[0]
        pixel_size = float(pixel_size)
        out = vd.RFFTBuffer((1, *self.shape))
        self._project(rot, pixel_size)
        cp = CTFParams(mag_matrix=self.M)
        self._crop_filter(out, pixel_size, cp, 1, cp.get_args(None, 1), 1.0, [0], True, raw=True)
        return np.asarray(out.read_fourier(0)[0], dtype=np.complex128)

    def _make_template(self, rotations, pixel_size, ctf_params: CTFParams, template_count: int,
                       cmd_graph: vd.CommandGraph, apply_ctf: bool = True) -> vd.RFFTBuffer:
        self._check_mag(ctf_params)
        disable_ctf = self.disable_ctf or not apply_ctf
        out = vd.RFFTBuffer((template_count, *self.shape))
        ctf_args = ctf_params.get_args(cmd_graph, template_count)
        sigma_val = self._sigma_value(ctf_params)
        # a list = one rotation per slot (one projection each); a single rotation = shared by all slots (one
        # projection, then one CTF per slot)
        shared = not isinstance(rotations, (list, tuple)) and not (
            isinstance(rotations, np.ndarray) and rotations.ndim == 3 and rotations.shape[0] > 1)
        if shared:
            self._project(per_slot_rotations(rotations, 1)[0], pixel_size)
            self._crop_filter(out, pixel_size, ctf_params, template_count, ctf_args, sigma_val,
                              list(range(template_count)), disable_ctf)
        else:
            for k, rotation in enumerate(per_slot_rotations(rotations, template_count)):
                self._project(rotation, pixel_size)
                self._crop_filter(out, pixel_size, ctf_params, template_count, ctf_args, sigma_val, [k], disable_ctf)
        vd.fft.irfft2(out, normalize=False)
        return out
