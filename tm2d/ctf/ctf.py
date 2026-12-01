import vkdispatch.codegen as vc

import dataclasses
import math

import numpy as np

from .ctf_params import CTFParams, shader_value
from ..constants import E_MASS_EV as E_MASS, E_COMPTON_A as E_COMPTON

def do_int_check(other):
    return isinstance(other, int) or np.issubdtype(type(other), np.integer)

def _even_index_to_mn(i: int) -> tuple[int, int]:
    # Z0^0, Z2^-2, Z2^0, Z2^2, Z4^-4, Z4^-2, Z4^0, ...
    count = 0
    n = 0
    while True:
        for m in range(-n, n + 1, 2):
            if count == i:
                return m, n
            count += 1
        n += 2

def _odd_index_to_mn(i: int) -> tuple[int, int]:
    # Z1^-1, Z1^1, Z3^-3, Z3^-1, Z3^1, ...
    count = 0
    n = 1
    while True:
        for m in range(-n, n + 1, 2):
            if count == i:
                return m, n
            count += 1
        n += 2

def _zernike_radial(n: int, m: int, r: vc.ShaderVariable) -> vc.ShaderVariable:
    m = abs(m)
    if (n - m) % 2 != 0:
        return 0

    out = vc.new_float_register()
    for s in range((n - m) // 2 + 1):
        c = ((-1) ** s) * math.factorial(n - s) / (
            math.factorial(s)
            * math.factorial((n + m) // 2 - s)
            * math.factorial((n - m) // 2 - s)
        )
        out += c * r ** (n - 2 * s)
    return out

def _zernike_cart(m: int, n: int, r: vc.ShaderVariable, th: vc.ShaderVariable) -> vc.ShaderVariable:
    R = _zernike_radial(n, m, r)
    if m == 0:
        return R
    if m > 0:
        return R * vc.cos(m * th)
    return R * vc.sin(abs(m) * th)

def _is_num(x) -> bool:
    """A field fixed at code-generation time (Python / NumPy number), as opposed to a shader variable."""
    return isinstance(x, (int, float, np.integer, np.floating))


def _is_zero(x) -> bool:
    return _is_num(x) and float(x) == 0.0


def _fn(x, py, sh):
    """py(x) for a fixed value (folded into the generated code), sh(x) for a shader variable."""
    return py(float(x)) if _is_num(x) else sh(x)


def _sqrt(x):
    return _fn(x, math.sqrt, vc.sqrt)


def _sin(x):
    return _fn(x, math.sin, vc.sin)


def _cos(x):
    return _fn(x, math.cos, vc.cos)


def _rsqrt1p(x):
    """1 / sqrt(1 + x) of a number or a shader expression."""
    return 1.0 / math.sqrt(1.0 + x) if _is_num(x) else 1.0 / vc.sqrt(1 + x)


def _sum(terms):
    """Sum of the terms that are present (None = term not generated); None if none is."""
    terms = [t for t in terms if t is not None]
    if not terms:
        return None
    out = terms[0]
    for t in terms[1:]:
        out = out + t
    return out


def _sinc(x):
    """sin(pi x) / (pi x) of a shader expression (1 at x = 0)."""
    out = vc.new_float_register(1.0)
    with vc.if_block(x * x > 1e-12):
        out[:] = vc.sin(np.pi * x) / (np.pi * x)
    return out


def fold_ctf_params(params: CTFParams, static_params: CTFParams = None) -> CTFParams:
    """params with every field that is fixed (not None) in static_params replaced by its Python float, so that
    ctf_filter folds it into the generated code. static_params is the plan's CTFParams (None = searched field)."""
    if static_params is None:
        return params
    out = CTFParams.from_arg_list(*[getattr(params, f.name) for f in dataclasses.fields(params)])
    for f in dataclasses.fields(static_params):
        v = getattr(static_params, f.name)
        if v is not None:
            setattr(out, f.name, float(shader_value(f.name, v)))
    return out


def _zernike_phase(coeffs, index_to_mn, Sx, Sy, negate: bool = False):
    """sum_i c_i Z_i(r, theta) over the coefficients that can be nonzero (a fixed zero generates no code; a searched
    one is guarded by an if on its value); None if all are fixed at zero. negate: the sum with the opposite sign."""
    if all(_is_zero(c) for c in coeffs):
        return None
    psi = vc.new_float_register()
    r = vc.sqrt(Sx * Sx + Sy * Sy).to_register()
    th = vc.atan2(Sy, Sx).to_register()
    for i, c in enumerate(coeffs):
        if _is_zero(c):
            continue
        m, n = index_to_mn(i)
        if _is_num(c):
            psi += (-float(c) if negate else float(c)) * _zernike_cart(m, n, r, th)
        else:
            with vc.if_block(c != 0.0):
                if negate:
                    psi -= c * _zernike_cart(m, n, r, th)
                else:
                    psi += c * _zernike_cart(m, n, r, th)
    return psi


def phase_from_even_zernike(params: CTFParams, Sx_eff: vc.ShaderVariable, Sy_eff: vc.ShaderVariable):
    return _zernike_phase(params.get_even_coeff(), _even_index_to_mn, Sx_eff, Sy_eff)


def phase_from_odd_zernike(params: CTFParams, Sx_eff: vc.ShaderVariable, Sy_eff: vc.ShaderVariable):
    # -chi_odd = -sum o_i Zodd_i [rad]: the CTF carries exp(-i chi_odd), with o_i = -rlnOddZernike
    return _zernike_phase(params.get_odd_coeff(), _odd_index_to_mn, Sx_eff, Sy_eff, negate=True)


def ctf_filter(
        buffer_shape: tuple[int, int],
        pos_2d: vc.ShaderVariable,
        params: CTFParams,
        pixel_size: float,
        disable_B_factor: bool = False,
        static_params: CTFParams = None,
        zero_dc: bool = True):
    """The CTF H_w (complex if there are odd aberrations) at rfft2 bin pos_2d = (column kx, signed row ky) of an
    image whose rfft2 half-plane is buffer_shape = (H, W // 2 + 1): s = (kx / (W pix), ky / (H pix)); 0 at DC.
    zero_dc=False returns H_w(0) = sin(-kappa) at DC instead (the mean contrast of a weak object, from amplitude
    contrast alone: the phase plates and aberrations act on the scattered wave relative to the unscattered one).

    H_w(s) = E(s) exp(-i chi_odd(s)) sin(chi_even(s) - chi(0) - kappa): the CTF in its usual cryo-EM meaning, without
    the factor 2 of the contrast (contrast = 2 sigma H_w Phi). That 2 is applied where an image is formed
    (apply_ctfs_to_rfft_signals); the CTF of RELION is -H_w. With mtf_pixel > 0 the returned value is H_w times the
    detector MTF sinc(d s_x) sinc(d s_y).

    The one CTF implementation of tm2d: templates (apply_ctfs_to_rfft_signals), the image-side CTF of
    ComparatorCrossCorrelation and tm2d.prefilter.ctf_rfft all generate it here. Each field of params is either a
    shader variable or a Python number; static_params (the plan's CTFParams, None = searched) turns every field fixed
    there into a Python number (fold_ctf_params). Values reach this function already converted for the GPU
    (ctf_params.shader_value: amp_contrast arrives as kappa = arcsin(amp_contrast)). Fixed fields are folded into the generated code, and terms fixed at
    zero or identity (phase plates, Zernike terms, magnification distortion, astigmatism, envelopes) generate no code,
    so the usual case costs one sin and one exp per value. Astigmatism uses
    cos 2(theta - A1_angle) = ((sx^2 - sy^2) cos 2A + 2 sx sy sin 2A) / s^2 (no atan2); the four envelopes are one exp."""
    vc.comment("Calculating CTF")
    t = _ctf_terms((int(buffer_shape[0]), int(buffer_shape[1]) * 2 - 2), pos_2d, params, pixel_size, disable_B_factor,
                   static_params)
    p, Sx, Sy, Sx_raw, Sy_raw, psi_odd, expo, kappa = t.p, t.Sx, t.Sy, t.Sx_raw, t.Sy_raw, t.psi_odd, t.expo, t.kappa
    sinchi = vc.sin(t.phase - kappa).to_register()
    CTF_scale = (sinchi if expo is None else vc.exp(-expo) * sinchi).to_register()  # H_w (no factor 2)

    if not _is_zero(p.mtf_pixel):
        # detector MTF of an ideal counting detector with pixel d = mtf_pixel [A]: sinc(d s_x) sinc(d s_y), on the
        # image's own frequency axes (columns, rows), not the magnification-corrected ones
        CTF_scale[:] = CTF_scale * _sinc(p.mtf_pixel * Sx_raw) * _sinc(p.mtf_pixel * Sy_raw)

    if psi_odd is None:
        CTF = vc.new_complex64_register()
        CTF.real = CTF_scale
        CTF.imag = 0.0
    else:
        CTF = vc.complex_from_euler_angle(psi_odd).to_register()   # psi_odd = -chi_odd
        CTF.real *= CTF_scale
        CTF.imag *= CTF_scale

    with vc.if_block(vc.all(Sx == 0.0, Sy == 0.0)):
        CTF.real = 0.0 if zero_dc else -1.0 * _sin(kappa)
        CTF.imag = 0.0

    return CTF


class _CTFTerms:
    """What ctf_filter and wave_transfer_filter share (see _ctf_terms)."""
    __slots__ = ("p", "Sx", "Sy", "Sx_raw", "Sy_raw", "phase", "psi_odd", "expo", "kappa")


def _ctf_terms(grid_shape, pos_2d, params, pixel_size, disable_B_factor, static_params) -> _CTFTerms:
    """The phase and envelope terms of the CTF at frequency index pos_2d = (kx, signed ky) of an (H, W) = grid_shape
    image, s = (kx / (W pix), ky / (H pix)); the one place they are written:
      phase   chi_even(s) - chi(0): defocus, C3, astigmatism, even Zernikes, phase plates (even part)
      psi_odd -chi_odd(s): odd Zernikes and the odd part of an offset laser plate; None if there is none
      expo    the envelopes as one exponent, E = exp(-expo); None if there is none
      kappa   arcsin(amp_contrast), as the field arrives (ctf_params.shader_value)
    Fields fixed in static_params are folded into the generated code."""
    p = fold_ctf_params(params, static_params)

    gamma_lorentz = 1 + p.HT / E_MASS
    beta = _sqrt(1 - 1 / (gamma_lorentz * gamma_lorentz))
    epsilon = gamma_lorentz / (1 + p.HT / (2 * E_MASS))
    wlen = E_COMPTON / (gamma_lorentz * beta)  # wavelength in Angstroms
    if not _is_zero(p.relion_wavelength):
        # backup option: RELION's wavelength (constants.relion_wavelength); the flag is 0 or 1
        wlen_relion = 12.2643247 / _sqrt(p.HT * (1.0 + p.HT * 0.978466e-6))
        wlen = wlen + p.relion_wavelength * (wlen_relion - wlen)
    wlen_2 = wlen * wlen

    H, W = int(grid_shape[0]), int(grid_shape[1])
    # pos_2d.x: rfft column index kx -> s_x = kx / (W pix); pos_2d.y: signed row index ky -> s_y = ky / (H pix)
    Sx_raw = (pos_2d.x / (W * pixel_size)).to_register()
    Sy_raw = (pos_2d.y / (H * pixel_size)).to_register()
    identity = all(_is_num(getattr(p, f)) and float(getattr(p, f)) == v
                   for f, v in (("mag_00", 1.0), ("mag_01", 0.0), ("mag_10", 0.0), ("mag_11", 1.0)))
    if identity:
        Sx, Sy = Sx_raw, Sy_raw
    else:
        Sx = (p.mag_00 * Sx_raw + p.mag_01 * Sy_raw).to_register()
        Sy = (p.mag_10 * Sx_raw + p.mag_11 * Sy_raw).to_register()

    psi_even = phase_from_even_zernike(p, Sx, Sy)
    psi_odd = phase_from_odd_zernike(p, Sx, Sy)

    Sr_2 = (Sx * Sx + Sy * Sy).to_register()
    CWS = (p.C3 * wlen_2 * Sr_2).to_register()
    C1 = p.C1                                            # defocus, > 0 = overfocus
    phase_df = (CWS * 0.5 + C1).to_register()
    if not _is_zero(p.A1):
        # + A1 cos(2 (theta - A1_angle)), theta = atan2(Sy, Sx)
        a2 = (np.pi / 180 * 2) * p.A1_angle
        inv_s2 = vc.new_float_register(0.0)
        with vc.if_block(Sr_2 > 0.0):
            inv_s2[:] = 1.0 / Sr_2
        cos2 = (((Sx * Sx - Sy * Sy) * _cos(a2) + 2.0 * Sx * Sy * _sin(a2)) * inv_s2).to_register()
        phase_df[:] = phase_df + p.A1 * cos2
    gamma = (np.pi * wlen * Sr_2 * phase_df).to_register()

    # Zernike-type (DC) phase plate: eta(0) = dc_phase_shift, eta(s != 0) = 0, so eta(s) - eta(0) = -dc_phase_shift
    eta_z = None if _is_zero(p.dc_phase_shift) else -np.pi / 180 * p.dc_phase_shift
    # laser phase plate: standing wave of period lpp_wlen / 2 along u = (cos a, sin a), a = lpp_angle from +s_x toward
    # +s_y, shifted by lpp_long_offset fringes:
    #   eta(s) = lpp_phase_shift * 1/2 (w0 / w) exp(-2 D_perp^2 / w^2) [1 + cos(4 pi D_par / lpp_wlen)],
    #   D_par = f_OL lambda s.u - lpp_long_offset lpp_wlen / 2, D_perp across the stripe, w0 = lpp_wlen / (pi NA),
    #   w = w0 sqrt(1 + (D_par / z_R)^2), z_R = w0 / NA.
    # The CTF takes eta(s) - eta(0). With an offset the standing wave is not even in s: its even part goes with
    # chi_even, its odd part with chi_odd.
    eta_l = None
    eta_l_odd = None
    if not _is_zero(p.lpp_phase_shift):
        lpp_angle_rad = np.pi / 180 * p.lpp_angle  # [rad]
        Dx = p.f_OL * wlen * (Sx * _cos(lpp_angle_rad) + Sy * _sin(lpp_angle_rad))  # bfp coordinate along the stripe [A]
        Dy = p.f_OL * wlen * (Sx * _sin(lpp_angle_rad) - Sy * _cos(lpp_angle_rad))  # bfp coordinate across the stripe [A]
        w0 = p.lpp_wlen / (np.pi * p.NA)  # beam waist radius [A]
        zR = w0 / p.NA  # rayleigh range [A]
        k = 2 * np.pi / p.lpp_wlen  # wave number [1/A]
        lpp_rad = np.pi / 180 * p.lpp_phase_shift

        def profile(d_par):   # eta / lpp_phase_shift at the longitudinal position d_par and the transverse Dy
            w = w0 * vc.sqrt(1 + (d_par / zR) * (d_par / zR))  # waist at d_par [A]
            return 0.5 * (w0 / w) * vc.exp(-2 * Dy * Dy / (w * w)) * (1 + vc.cos(2 * k * d_par))

        if _is_zero(p.lpp_long_offset):
            eta_l = lpp_rad * (profile(Dx) - 1)        # antinode on the unscattered beam: eta(0) = lpp_phase_shift
        else:
            D0 = p.lpp_long_offset * p.lpp_wlen * 0.5  # [A]; the unscattered beam sits at -D0 in the standing wave
            g0 = 0.5 * _rsqrt1p((D0 / zR) * (D0 / zR)) * (1 + _cos(2 * k * D0))   # eta(0) / lpp_phase_shift
            g_p = profile(Dx - D0).to_register()       # at s
            g_m = profile(-1.0 * Dx - D0).to_register()  # at -s
            eta_l = lpp_rad * (0.5 * (g_p + g_m) - g0)
            eta_l_odd = (lpp_rad * 0.5 * (g_p - g_m)).to_register()
            # H_w carries exp(-i chi_odd); psi_odd here is -chi_odd
            psi_odd = (-1.0 * eta_l_odd) if psi_odd is None else (psi_odd - eta_l_odd)

    # envelopes: temporal coherence, spatial coherence, Johnson noise, B factor, as one exp
    temp1 = epsilon * p.energy_spread_fwhm / (p.HT * (2 * np.sqrt(2 * np.log(2))))
    temp2 = epsilon * p.accel_voltage_std
    sigma_f = p.Cc * _sqrt(temp1 * temp1 + temp2 * temp2 + 4 * p.OL_current_std * p.OL_current_std)
    t = _CTFTerms()
    t.p, t.Sx, t.Sy, t.Sx_raw, t.Sy_raw, t.psi_odd = p, Sx, Sy, Sx_raw, Sy_raw, psi_odd
    t.kappa = p.amp_contrast        # here the field carries kappa = arcsin(amp_contrast) (ctf_params.shader_value)
    t.phase = _sum([psi_even, eta_z, eta_l, gamma])
    t.expo = _sum([
        None if _is_zero(sigma_f) else 0.5 * sigma_f * sigma_f * np.pi * np.pi * wlen_2 * Sr_2 * Sr_2,
        None if _is_zero(p.beam_semiangle) else
        2 * p.beam_semiangle * p.beam_semiangle * np.pi * np.pi * Sr_2 * (CWS + C1) * (CWS + C1),
        None if _is_zero(p.johnson_std) else 2 * np.pi * np.pi * p.johnson_std * p.johnson_std * Sr_2,
        None if (disable_B_factor or _is_zero(p.B)) else 0.25 * p.B * Sr_2,
    ])
    return t


def wave_transfer_filter(
        grid_shape: tuple[int, int],
        pos_2d: vc.ShaderVariable,
        params: CTFParams,
        pixel_size: float,
        disable_B_factor: bool = False,
        static_params: CTFParams = None):
    """The wave transfer function H(s) = E(s) exp(-i chi(s)) at fft2 bin pos_2d = (signed kx, signed ky) of an
    (H, W) = grid_shape image, with the unscattered beam as the phase reference: H(0) = 1. chi = chi_even + chi_odd
    and E are those of ctf_filter (_ctf_terms), so for a weak object, psi = 1 + i sigma_kappa e^{i kappa} P phi,
    |psi * h|^2 - 1 = 2 sigma_kappa F^-1[H_w Phi] with ctf_filter's H_w:
        2 H_w(s) = i e^{i kappa} H(s) - i e^{-i kappa} conj(H(-s)).
    For images beyond the weak-object approximation (a simulator's exact intensity). The envelopes multiply the
    wave, a coherent approximation for the quadratic term. The detector MTF (mtf_pixel) is not part of H: it acts
    on the intensity."""
    vc.comment("Calculating the wave transfer function")
    t = _ctf_terms((int(grid_shape[0]), int(grid_shape[1])), pos_2d, params, pixel_size, disable_B_factor, static_params)
    angle = vc.new_float_register(0.0)       # -chi = -chi_even - chi_odd
    angle[:] = angle - t.phase
    if t.psi_odd is not None:
        angle[:] = angle + t.psi_odd
    Hc = vc.complex_from_euler_angle(angle).to_register()
    if t.expo is not None:
        E = vc.exp(-t.expo).to_register()
        Hc.real *= E
        Hc.imag *= E
    with vc.if_block(vc.all(t.Sx == 0.0, t.Sy == 0.0)):
        Hc.real = 1.0
        Hc.imag = 0.0
    return Hc


def apply_ctfs_to_rfft_signals(
        input_value: vc.ShaderVariable,
        registers: list[vc.ShaderVariable],
        indices: list[int],
        ind: vc.ShaderVariable,
        signal_shape: tuple[int, int, int],
        pix_size: vc.ShaderVariable,
        ctf_params: CTFParams,
        args: list[vc.ShaderVariable],
        zero_dc: bool = True,
):
    iind = ind.to_dtype(vc.i32)

    ipos_2d = vc.new_ivec2_register()
    ipos_2d.x = iind % signal_shape[2]
    ipos_2d.y = ((iind // signal_shape[2]) + signal_shape[1] // 2) % signal_shape[1]

    pos_2d = ipos_2d.to_dtype(vc.v2).to_register()
    pos_2d.y = pos_2d.y - signal_shape[1] // 2



    ctf_param_list = ctf_params.assemble_params_list_from_args(args, signal_shape[0])

    for i in range(len(registers)):
        # ctf_params (the plan's, None = searched): its fixed fields are folded into the generated code.
        # Image formation: contrast = 2 sigma H_w Phi; the 2 (interference of the scattered with the unscattered
        # wave) is written here, not in the CTF.
        registers[i][:] = 2.0 * vc.mult_complex(input_value, ctf_filter(
            signal_shape[1:],
            pos_2d,
            ctf_param_list[indices[i]],
            pix_size,
            static_params=ctf_params,
            zero_dc=zero_dc
        ))
