"""Physical constants and electron-optics formulas: the one definition for tm2d and for packages built on it.

Everything that needs the electron wavelength, the Lorentz factor or the interaction constant takes it from here
(the CTF, the atomic templates, tm2d-utils), so that the numbers cannot drift apart.
"""
import numpy as np

E_MASS_EV = 510998.95             # electron rest energy m0 c^2 [eV] (CODATA 2018; 0.511e6 before)
E_COMPTON_A = 2.42631023867e-2    # Compton wavelength h / (m0 c) [A]
E_CHARGE_C = 1.602176634e-19      # elementary charge [C]
J_PER_EV = 1.602176634e-19        # [J / eV]


def lorentz_gamma(HT):
    """Lorentz factor for accelerating voltage HT [V]."""
    return 1 + HT / E_MASS_EV


def electron_beta(HT):
    """Electron speed in units of c for accelerating voltage HT [V]."""
    gamma = lorentz_gamma(HT)
    return np.sqrt(1 - 1 / gamma**2)


def electron_wavelength(HT):
    """Electron wavelength [A] for accelerating voltage HT [V] (300 kV: 0.0196875 A)."""
    return E_COMPTON_A / (lorentz_gamma(HT) * electron_beta(HT))


def kappa_from_amp_contrast(amp_contrast):
    """kappa [rad] of the theory notes from the amplitude contrast as RELION defines it (rlnAmplitudeContrast,
    Q0): kappa = arcsin(Q0). The CTF is sin(chi - kappa); tm2d computes kappa once, where a CTFParams value is
    handed to the GPU, never per pixel or per template."""
    return np.arcsin(amp_contrast)


def relion_wavelength(HT):
    """The electron wavelength [A] as RELION computes it (ctf.cpp, rounded constants) for HT [V]. At 300 kV it is
    5.2e-6 larger than electron_wavelength. A backup: CTFParams(relion_wavelength=True) makes the CTF use it, for
    comparisons with RELION's CTF at the 1e-4 level."""
    return 12.2643247 / np.sqrt(HT * (1.0 + HT * 0.978466e-6))


def sigma_e(HT):
    """Interaction constant [rad / (V A)]: phase shift per unit of projected potential."""
    wlen = electron_wavelength(HT)
    return 2 * np.pi / (wlen * HT) * ((E_MASS_EV * J_PER_EV) + E_CHARGE_C * HT) / \
        (2 * E_MASS_EV * J_PER_EV + E_CHARGE_C * HT)
