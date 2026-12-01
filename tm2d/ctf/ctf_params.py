import dataclasses
import numpy as np

import vkdispatch as vd
import vkdispatch.codegen as vc

from ..constants import kappa_from_amp_contrast


def shader_value(name: str, value):
    """The number the GPU code works with for the CTFParams field `name` with user value `value`. Only
    amp_contrast differs: users give RELION's amplitude contrast Q0, the CTF code takes kappa = arcsin(Q0)
    (chi - kappa in the notes). Converted here, once, on the CPU. Scalars and arrays."""
    if name == "amp_contrast":
        return kappa_from_amp_contrast(value)
    return value

@dataclasses.dataclass
class CTFParams:
    """CTF parameters, in the names and signs of the theory notes:

    chi(s) = pi lambda s^2 [C1 + A1 cos 2(phi - A1_angle)] + (pi/2) C3 lambda^3 s^4 + sum e_i Z_i + sum o_i Zodd_i + eta(s)
    H_w(s) = E(s) exp(-i chi_odd(s)) sin(chi_even(s) - chi(0) - kappa)

    amp_contrast            amplitude contrast as RELION defines it (rlnAmplitudeContrast, Q0). tm2d converts it
                            once to the notes' kappa = arcsin(amp_contrast) [rad] (shader_value)
    C1 [A]                  defocus, > 0 = overfocus (RELION: C1 = -(rlnDefocusU + rlnDefocusV) / 2)
    C3 [A]                  spherical aberration (RELION: rlnSphericalAberration in mm, times 1e7)
    A1 [A], A1_angle [deg]  twofold astigmatism, phi = atan2(s_y, s_x), x = column, y = row
                            (RELION: A1 = (U - V) / 2 at A1_angle = rlnDefocusAngle + 90)
    even_zernike            e_i = rlnEvenZernike
    odd_zernike             o_i = -rlnOddZernike
    dc_phase_shift [deg]    phase of the unscattered beam from a Zernike-type plate, eta(0)
    lpp_phase_shift [deg]   peak phase of the laser phase plate's standing wave
    lpp_angle [deg]         direction of the laser stripe (propagation axis), from +s_x toward +s_y, as A1_angle
    lpp_wlen [A]            laser wavelength (default 10640 A); the standing wave has period lpp_wlen / 2
    lpp_long_offset         shift of the standing wave along the stripe, in fringes (periods lpp_wlen / 2):
                            0 (default) puts the unscattered beam on an antinode, 0.5 on a node. Between them the
                            plate's phase is not even in s, and its odd part enters the CTF like an odd aberration
    mag_matrix              RELION rlnMagMat, s_eff = M s
    mtf_pixel [A]           detector pixel d for the MTF of an ideal counting detector, sinc(d s_x) sinc(d s_y), which
                            multiplies the CTF (on whichever side the CTF is applied). 0 (default): no MTF. For data at
                            the detector's own sampling d is the pixel size; for binned data it stays the physical pixel
    relion_wavelength       False (default): tm2d's electron wavelength (tm2d.constants.electron_wavelength).
                            True: RELION's (constants.relion_wavelength), for close comparisons with RELION's CTF
    Defaults: in focus (C1 = 0) on an aberration-corrected instrument (C3 = 0), Cc = 5.3e7 A; laser phase plate
    optics NA = 0.047, f_OL = 14.1e7 A, lpp_angle = -2.03 deg (the plate itself is off: lpp_phase_shift = 0;
    -2.03 deg is where the stripe lies in our micrographs as read with mrcfile, rows = +s_y).
    A field set to None is searched (its values come from a CTFSet).
    Arguments in the names and signs of tm2d v0.3.0 (defocus, Cs, A_mag, ...): CTFParams.from_v030(...)."""
    HT: float
    C3: float
    Cc: float
    energy_spread_fwhm: float
    accel_voltage_std: float
    OL_current_std: float
    beam_semiangle: float
    johnson_std: float
    B: float
    amp_contrast: float
    dc_phase_shift: float
    lpp_phase_shift: float
    NA: float
    f_OL: float
    lpp_angle: float
    lpp_wlen: float
    lpp_long_offset: float
    C1: float
    A1: float
    A1_angle: float
    mag_00: float
    mag_01: float
    mag_10: float
    mag_11: float
    e_zern_0: float
    e_zern_1: float
    e_zern_2: float
    e_zern_3: float
    e_zern_4: float
    e_zern_5: float
    e_zern_6: float
    e_zern_7: float
    e_zern_8: float
    o_zern_0: float
    o_zern_1: float
    o_zern_2: float
    o_zern_3: float
    o_zern_4: float
    o_zern_5: float
    relion_wavelength: float
    mtf_pixel: float


    _units = {
        'HT': ('V', 1.0), # stored in V, show in kV
        'C3': ('A', 1.0),
        'Cc': ('A', 1.0),
        'energy_spread_fwhm': ('eV', 1.0),
        'accel_voltage_std': ('dV/V', 1.0),
        'OL_current_std': ('dI/I', 1.0),
        'beam_semiangle': ('rad', 1.0),
        'johnson_std': ('A', 1.0),
        'B': ('A^2', 1.0),
        'amp_contrast': ('', 1.0),
        'dc_phase_shift': ('deg', 1.0),
        'lpp_phase_shift': ('deg', 1.0),
        'NA': ('', 1.0),
        'f_OL': ('A', 1.0),
        'lpp_angle': ('deg', 1.0),
        'lpp_wlen': ('A', 1.0),
        'lpp_long_offset': ('fringes', 1.0),
        'C1': ('A', 1.0),
        'A1': ('A', 1.0),
        'A1_angle': ('deg', 1.0),
        'mag_00': ('', 1.0),
        'mag_01': ('', 1.0),
        'mag_10': ('', 1.0),
        'mag_11': ('', 1.0),
        'e_zern_0': ('', 1.0),
        'e_zern_1': ('', 1.0),
        'e_zern_2': ('', 1.0),
        'e_zern_3': ('', 1.0),
        'e_zern_4': ('', 1.0),
        'e_zern_5': ('', 1.0),
        'e_zern_6': ('', 1.0),
        'e_zern_7': ('', 1.0),
        'e_zern_8': ('', 1.0),
        'o_zern_0': ('', 1.0),
        'o_zern_1': ('', 1.0),
        'o_zern_2': ('', 1.0),
        'o_zern_3': ('', 1.0),
        'o_zern_4': ('', 1.0),
        'o_zern_5': ('', 1.0),
        'relion_wavelength': ('', 1.0),
        'mtf_pixel': ('A', 1.0),
    }

    def __init__(self,
                HT: float = 300e3,
                C3: float = 0,
                Cc: float = 5.3e7,
                energy_spread_fwhm: float = 0.3,
                accel_voltage_std: float = 0.07e-6,
                OL_current_std: float = 0.1e-6,
                beam_semiangle: float = 2.5e-6,
                johnson_std: float = 0,
                B: float = 0,
                amp_contrast: float = 0.07,
                dc_phase_shift: float = 0,
                lpp_phase_shift: float = 0,
                NA: float = 0.047,
                f_OL: float = 14.1e7,
                lpp_angle: float = -2.03,
                lpp_wlen: float = 10640.0,
                lpp_long_offset: float = 0.0,
                C1: float = 0,
                A1: float = 0,
                A1_angle: float = 0,
                mag_matrix: np.ndarray = None,
                even_zernike: list[float] = None,
                odd_zernike: list[float] = None,
                relion_wavelength: bool = False,
                mtf_pixel: float = 0,
                **legacy
                ):
        if legacy:
            hints = {"defocus": "C1 = -defocus (C1 > 0 is overfocus)", "Cs": "C3", "A_mag": "A1", "A_ang": "A1_angle",
                     "zernike": "dc_phase_shift", "lpp": "lpp_phase_shift", "lpp_rot": "lpp_angle = 90 - lpp_rot"}
            raise TypeError("CTFParams got " + ", ".join(
                f"{k!r} (now {hints[k]})" if k in hints else repr(k) for k in sorted(legacy))
                + ". tm2d uses C1, C3, A1, A1_angle, dc_phase_shift, lpp_phase_shift, lpp_angle, and odd Zernike "
                "coefficients o_i = -rlnOddZernike. For arguments in the names and signs of tm2d v0.3.0 use "
                "CTFParams.from_v030(...).")

        self.relion_wavelength = 1.0 if relion_wavelength else 0.0   # a flag, kept as a float like every field
        self.mtf_pixel = mtf_pixel
        self.HT = HT
        self.C3 = C3
        self.Cc = Cc
        self.energy_spread_fwhm = energy_spread_fwhm
        self.accel_voltage_std = accel_voltage_std
        self.OL_current_std = OL_current_std
        self.beam_semiangle = beam_semiangle
        self.johnson_std = johnson_std
        self.B = B
        self.amp_contrast = amp_contrast
        self.dc_phase_shift = dc_phase_shift
        self.lpp_phase_shift = lpp_phase_shift
        self.NA = NA
        self.f_OL = f_OL
        self.lpp_angle = lpp_angle
        self.lpp_wlen = lpp_wlen
        self.lpp_long_offset = lpp_long_offset
        self.C1 = C1
        self.A1 = A1
        self.A1_angle = A1_angle
        if mag_matrix is not None:
            if not (mag_matrix.shape == (2, 2)):
                raise ValueError("mag_matrix must be a 2x2 matrix.")
            self.mag_00 = mag_matrix[0, 0]
            self.mag_01 = mag_matrix[0, 1]
            self.mag_10 = mag_matrix[1, 0]
            self.mag_11 = mag_matrix[1, 1]
        else:
            self.mag_00 = 1.0
            self.mag_01 = 0.0
            self.mag_10 = 0.0
            self.mag_11 = 1.0
        if even_zernike is not None:
            if not (len(even_zernike) == 9):
                raise ValueError("even_zernike must have 9 elements.")
            self.e_zern_0 = even_zernike[0]
            self.e_zern_1 = even_zernike[1]
            self.e_zern_2 = even_zernike[2]
            self.e_zern_3 = even_zernike[3]
            self.e_zern_4 = even_zernike[4]
            self.e_zern_5 = even_zernike[5]
            self.e_zern_6 = even_zernike[6]
            self.e_zern_7 = even_zernike[7]
            self.e_zern_8 = even_zernike[8]
        else:
            self.e_zern_0 = 0.0
            self.e_zern_1 = 0.0
            self.e_zern_2 = 0.0
            self.e_zern_3 = 0.0
            self.e_zern_4 = 0.0
            self.e_zern_5 = 0.0
            self.e_zern_6 = 0.0
            self.e_zern_7 = 0.0
            self.e_zern_8 = 0.0
        if odd_zernike is not None:
            if not (len(odd_zernike) == 6):
                raise ValueError("odd_zernike must have 6 elements.")
            self.o_zern_0 = odd_zernike[0]
            self.o_zern_1 = odd_zernike[1]
            self.o_zern_2 = odd_zernike[2]
            self.o_zern_3 = odd_zernike[3]
            self.o_zern_4 = odd_zernike[4]
            self.o_zern_5 = odd_zernike[5]
        else:
            self.o_zern_0 = 0.0
            self.o_zern_1 = 0.0
            self.o_zern_2 = 0.0
            self.o_zern_3 = 0.0
            self.o_zern_4 = 0.0
            self.o_zern_5 = 0.0

    @classmethod
    def from_v030(cls, defocus=10000.0, Cs=2.7e7, A_mag=0.0, A_ang=0.0, zernike=0.0, lpp=0.0, lpp_rot=0.0,
                  odd_zernike=None, **kw):
        """CTFParams from arguments in tm2d v0.3.0's names, signs and defaults: defocus [A] > 0 underfocus
        (C1 = -defocus), Cs (= C3), A_mag, A_ang (= A1, A1_angle), zernike (= dc_phase_shift), lpp
        (= lpp_phase_shift), lpp_rot (lpp_angle = 90 - lpp_rot), odd_zernike in RELION's sign (o_i = -c_i),
        amp_contrast as the angle kappa [rad] (now: sin(kappa)).
        None (a searched field) stays None. Other arguments as CTFParams, with v0.3.0's defaults (Cc 2.7e7 A,
        NA 0.05, f_OL 20e7 A). Kept so that tests written against v0.3.0 can run on this tree; it can be removed
        once they no longer need it."""
        neg = lambda v: None if v is None else -v
        kappa = kw.pop("amp_contrast", 0.07)                # v0.3.0: amp_contrast was the angle kappa [rad]
        kw["amp_contrast"] = None if kappa is None else float(np.sin(kappa))
        kw.setdefault("Cc", 2.7e7)
        kw.setdefault("NA", 0.05)
        kw.setdefault("f_OL", 20e7)
        return cls(C1=neg(defocus), C3=Cs, A1=A_mag, A1_angle=A_ang, dc_phase_shift=zernike, lpp_phase_shift=lpp,
                   lpp_angle=None if lpp_rot is None else 90.0 - lpp_rot,
                   odd_zernike=None if odd_zernike is None else [neg(c) for c in odd_zernike], **kw)

    @classmethod
    def from_arg_list(cls, *arg_list):
        base_obj = cls()

        fields = dataclasses.fields(base_obj)
        assert len(arg_list) == len(fields), f"Expected {len(fields)} arguments, got {len(arg_list)}"

        kwargs = {field.name: arg for field, arg in zip(fields, arg_list)}

        for field in fields:
            base_obj.__setattr__(field.name, kwargs[field.name])

        return base_obj

    def get_even_coeff(self):
        return (
            self.e_zern_0,
            self.e_zern_1,
            self.e_zern_2,
            self.e_zern_3,
            self.e_zern_4,
            self.e_zern_5,
            self.e_zern_6,
            self.e_zern_7,
            self.e_zern_8
        )

    def get_odd_coeff(self):
        return (
            self.o_zern_0,
            self.o_zern_1,
            self.o_zern_2,
            self.o_zern_3,
            self.o_zern_4,
            self.o_zern_5,
        )

    def get_mag_matrix(self):
        return (
            (self.mag_00, self.mag_01),
            (self.mag_10, self.mag_11)
        )

    def get_type_list(self, template_count: int):
        types = []

        fields = dataclasses.fields(self)

        for field in fields:
            value = self.__getattribute__(field.name)

            if value is not None:
                types.append(vc.Const[vc.f32])

        for _ in range(template_count):
            for field in fields:
                value = self.__getattribute__(field.name)

                if value is None:
                    types.append(vc.Var[vc.f32])

        return types

    def get_args(self, cmd_graph: vd.CommandGraph, template_count: int):
        args = []

        fields = dataclasses.fields(self)

        for field in fields:
            value = self.__getattribute__(field.name)

            if value is not None:
                args.append(shader_value(field.name, value))

        for batch_id in range(template_count):
            for field in fields:
                value = self.__getattribute__(field.name)

                if value is None:
                    args.append(cmd_graph.bind_var(f"{field.name}_{batch_id}"))

        return args

    def assemble_params_list_from_args(self, args_list: list[vc.Var], template_count: int) -> "list[CTFParams]":
        fields = dataclasses.fields(self)

        static_count = 0
        dynamic_count = 0
        static_values = [None] * len(fields)
        dynamic_indices = []

        for ii, field in enumerate(fields):
            value = self.__getattribute__(field.name)

            if value is not None:
                static_values[ii] = args_list[static_count]
                static_count += 1
            else:
                dynamic_count += 1
                dynamic_indices.append(ii)

        assert len(args_list) == static_count + dynamic_count * template_count, f"Expected {static_count} + {dynamic_count} * {template_count} args, got {len(args_list)}"

        dynamic_args_list = args_list[static_count:]

        result = []

        for i in range(template_count):
            for ii, dyn_ind in enumerate(dynamic_indices):
                static_values[dyn_ind] = dynamic_args_list[i * dynamic_count + ii]

            result.append(CTFParams.from_arg_list(*static_values))

        return result

    def print(self):
        fields = dataclasses.fields(self)
        max_len = max(len(f.name) for f in fields)
        print('CTF Parameters:')
        for f in fields:
            value = getattr(self, f.name)
            unit, scale = self._units.get(f.name, ('', 1.0))
            if value is None:
                print(f'  {f.name:<{max_len}} : (searched)')
            else:
                print(f'  {f.name:<{max_len}} : {value * scale:.6g} {unit}')

    def __str__(self):
        fields = dataclasses.fields(self)
        max_len = max(len(f.name) for f in fields)
        lines = []
        for f in fields:
            value = getattr(self, f.name)
            unit, scale = self._units.get(f.name, ('', 1.0))
            if value is None:
                lines.append(f'{f.name:<{max_len}} : (searched)')
            else:
                lines.append(f'{f.name:<{max_len}} : {value * scale:.6g} {unit}')
        return '\n'.join(lines)

    def to_dict_with_units(self):
        result = {}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            unit, scale = self._units.get(f.name, ('', 1.0))
            result[f.name] = {
                'value': None if value is None else value * scale,
                'unit': unit
            }
        return result

    def save_to_json(self, file_path: str):
        import json
        with open(file_path, 'w') as f:
            json.dump(self.to_dict_with_units(), f, indent=2)

    @classmethod
    def load_from_json(cls, file_path: str) -> "CTFParams":
        import json
        with open(file_path, 'r') as f:
            data = json.load(f)

        # set the fields directly: __init__ takes mag_matrix / even_zernike / odd_zernike, not mag_00, e_zern_0, ...
        # (before: always TypeError); None = a searched field
        obj = cls()
        for field in dataclasses.fields(cls):
            if field.name not in data:
                continue
            value = data[field.name]['value']
            _, scale = cls._units.get(field.name, ('', 1.0))
            setattr(obj, field.name, None if value is None else value / scale)
        return obj
