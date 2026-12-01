import vkdispatch as vd
from ..limits import check_buffer_bytes
import vkdispatch.codegen as vc

from typing import Tuple

from ..plan import Template
from ..base_template import per_slot_rotations
from ..ctf.ctf import CTFParams, apply_ctfs_to_rfft_signals

import numpy as np

def trilinear_grid_correction(shape, padding_factor) -> np.ndarray:
    """1 / prod_d sinc^2((n_d - N_d // 2) / (padding_factor N_d)): the multiplier for a real-space map of this shape
    that undoes the attenuation of trilinear interpolation in its (padded) Fourier transform. Sampling the transform
    between grid points with a trilinear kernel multiplies the map by the kernel's transform, a sinc^2 per axis that
    falls from 1 at the center voxel to 0.41 (padding 1) or 0.81 (padding 2) at the edge of the box."""
    corr = np.ones(shape)
    for ax, n in enumerate(shape):
        x = (np.arange(n) - n // 2) / (padding_factor * n)
        sl = [None] * len(shape)
        sl[ax] = slice(None)
        corr = corr / np.sinc(x)[tuple(sl)] ** 2
    return corr


def center_pad_density(density_array: np.ndarray, padding_factor: int) -> np.ndarray:
    if padding_factor == 1:
        return density_array

    padded_shape = tuple(int(dim * padding_factor) for dim in density_array.shape)
    padded = np.zeros(padded_shape, dtype=density_array.dtype)

    slices = []
    for input_dim, padded_dim in zip(density_array.shape, padded_shape):
        start = (padded_dim - input_dim) // 2
        slices.append(slice(start, start + input_dim))

    padded[tuple(slices)] = density_array
    return padded

@vd.shader(exec_size=lambda args: args.input_buff.size * 2)
def fftshift(output: vc.Buff[vc.f32], input_buff: vc.Buff[vc.f32]):
    ind = vc.global_invocation_id().x.to_dtype(vd.int32).to_register()

    image_ind = vc.new_int_register()
    image_ind[:] = ind % (input_buff.shape.y * input_buff.shape.z * 2)

    out_x = (image_ind // (2 * input_buff.shape.z)).to_register()
    out_y = (image_ind % (2 * input_buff.shape.z)).to_register()

    with vc.if_block(out_y >= 2 * input_buff.shape.z - 2):
        output[ind].x = 0
        output[ind].y = 0
        vc.return_statement()

    image_ind[:] = ind // (input_buff.shape.y * input_buff.shape.z * 2)

    image_ind[:] = image_ind * (input_buff.shape.y * input_buff.shape.z * 2)

    in_x = ((out_x + input_buff.shape.y // 2) % output.shape.y).to_register()
    # columns shift by W // 2 modulo W (W = 2 * shape.z - 2), not by the row count: matters when H != W
    width = (2 * input_buff.shape.z - 2).to_dtype(vd.int32).to_register()
    in_y = ((out_y + width // 2) % width).to_register()

    image_ind += in_x * 2 * input_buff.shape.z + in_y

    output[ind] = input_buff[image_ind]

@vd.shader(exec_size=lambda args: args.buff.size)
def template_slice(buff: vc.Buff[vc.c64], img: vc.Img3[vc.f32], img_shape: vc.Const[vc.iv4], rotation: vc.Var[vc.m4]):
    ind = vc.global_invocation_id().x.to_dtype(vd.int32).to_register()

    # calculate the planar position of the current buffer pixel
    pos_2d = vc.ravel_index(ind, buff.shape).swizzle("xy").to_dtype(vc.v2).to_register()

    my_pos = vc.new_vec4_register(0, 0, 0, 1)
    my_pos.x = pos_2d.x + buff.shape.x / 2
    my_pos.y = pos_2d.y + buff.shape.y / 2

    temp_var = vc.mod(my_pos.swizzle("xy"), buff.shape.swizzle("xy")).to_register()

    my_pos.x = temp_var.x - buff.shape.x / 2
    my_pos.y = temp_var.y - buff.shape.y / 2

    # rotate the position to 3D template space
    my_pos[:] = rotation * my_pos

    my_pos.x += img_shape.x / 2
    my_pos.y += img_shape.y / 2
    my_pos.z += img_shape.z / 2

    # sample the 3D image at the current position
    buff[ind] = img.sample(my_pos.swizzle("xyz")).swizzle("xy").to_dtype(vc.c64)

def make_density_template_rotation_matrix(angles: np.ndarray) -> np.ndarray:
    m = np.zeros(shape=(4, 4, angles.shape[0]), dtype=np.float32)

    cos_phi   = np.cos(np.deg2rad(angles[:, 0]))
    sin_phi   = np.sin(np.deg2rad(angles[:, 0]))
    cos_theta = np.cos(np.deg2rad(angles[:, 1]))
    sin_theta = np.sin(np.deg2rad(angles[:, 1]))
    cos_psi   = np.cos(np.deg2rad(angles[:, 2]))
    sin_psi   = np.sin(np.deg2rad(angles[:, 2]))
    m[0][0]   = cos_phi * cos_theta * cos_psi - sin_phi * sin_psi
    m[1][0]   = sin_phi * cos_theta * cos_psi + cos_phi * sin_psi
    m[2][0]   = -sin_theta * cos_psi
    #m[3][0]   = offsets[0]

    m[0][1]   = -cos_phi * cos_theta * sin_psi - sin_phi * cos_psi
    m[1][1]   = -sin_phi * cos_theta * sin_psi + cos_phi * cos_psi
    m[2][1]   = sin_theta * sin_psi
    #m[3][1]   = offsets[1]

    m[0][2]   = sin_theta * cos_phi
    m[1][2]   = sin_theta * sin_phi
    m[2][2]   = cos_theta
    #m[3][2]   = offsets[2]

    return m.T

def extract_fft_slices(
    template_buffer: vd.RFFTBuffer,
    sampler: vd.Sampler,
    image_size: int,
    density_image_size: int,
    rotations: np.ndarray,
    pixel_size: float,
    base_pixel_size: float,
    fourier_oversampling_factor: float,
    ctf_params: CTFParams,
    disable_ctf: bool,
    cmd_graph: vd.CommandGraph
):

    K = template_buffer.shape[0]
    # a list = one rotation per slot; a single rotation = shared by all slots (one sample, K CTFs)
    shared = not isinstance(rotations, (list, tuple)) and not (isinstance(rotations, np.ndarray) and rotations.ndim == 3 and rotations.shape[0] > 1)
    slot_rotations = per_slot_rotations(rotations, 1) if shared else per_slot_rotations(rotations, K)
    rotation_types = [vc.Const[vc.m4] if isinstance(r, np.ndarray) else vc.Var[vc.m4] for r in slot_rotations]
    pixel_size_type: type = vc.Const[vd.float32] if isinstance(pixel_size, float) else vc.Var[vd.float32]

    @vd.shader(
        exec_size=template_buffer.shape[1] * template_buffer.shape[2],
        arg_type_annotations= [
            vc.Buff[vc.c64], # output buffer
            vc.Img3[vc.f32], # input image
            vc.Const[vc.i32], # input image dim
            vc.Const[vc.i32], # padded density image dim
            *rotation_types, # one rotation matrix per slot
            pixel_size_type, # pixel size
            *ctf_params.get_type_list(K) # ctf params
        ]
    )
    def extract_fft_slices_shader(
        buff: vc.Buff[vc.c64],
        img: vc.Img3[vc.f32],
        img_dim: vc.Const[vc.i32],
        density_img_dim: vc.Const[vc.i32],
        *all_args):
        n_rot = len(slot_rotations)
        rotation_args = all_args[:n_rot]
        pix_size = all_args[n_rot]
        in_args = all_args[n_rot + 1:]

        ind = vc.global_invocation_id().x.to_dtype(vc.i32).to_register()

        # calculate the planar position of the current buffer pixel
        ipos = vc.new_ivec4_register(0, 0, 0, 1)
        ipos.x = ind % template_buffer.shape[2]
        ipos.y = ind // template_buffer.shape[2]

        ipos.y += img_dim // 2
        ipos.y[:] = vc.mod(ipos.y, img_dim).to_dtype(vc.i32)
        ipos.y -= img_dim // 2

        r_max = vc.new_int_register()
        r_max[:] = img_dim // 2

        r2 = vc.new_int_register()
        r2[:] = ipos.x * ipos.x + ipos.y * ipos.y

        template_area = template_buffer.shape[1] * template_buffer.shape[2]

        with vc.if_block(r2 > r_max * r_max):
            for i in range(K):
                index = ind + i * template_area
                buff[index].real = 0
                buff[index].imag = 0
            vc.return_statement()

        base_pos = ipos.to_dtype(vc.v4).to_register()

        for i in range(n_rot):
            index = ind + i * template_area
            # rotate the position to 3D template space with this slot's rotation
            my_pos = (rotation_args[i] * base_pos * (base_pixel_size / pix_size) * fourier_oversampling_factor).to_register()

            slots = list(range(K)) if shared else [i]
            with vc.if_block(vc.any(
                my_pos.x < -(density_img_dim // 2),
                my_pos.x > (density_img_dim // 2 - 1),
                my_pos.y < -(density_img_dim // 2),
                my_pos.y > (density_img_dim // 2 - 1),
                my_pos.z < -(density_img_dim // 2),
                my_pos.z > (density_img_dim // 2 - 1))):
                for k in slots:
                    buff[ind + k * template_area].real = 0
                    buff[ind + k * template_area].imag = 0
            with vc.else_block():
                value = img.sample(my_pos.swizzle("xyz")).swizzle("xy").to_dtype(vc.c64).to_register()
                if disable_ctf:
                    for k in slots:
                        buff[ind + k * template_area] = value
                else:
                    apply_ctfs_to_rfft_signals(
                        value,
                        [buff[ind + k * template_area] for k in slots],
                        slots,
                        ind,
                        template_buffer.shape,
                        pix_size,
                        ctf_params,
                        in_args
                    )

    extract_fft_slices_shader(
        template_buffer,
        sampler,
        image_size,
        density_image_size,
        *slot_rotations,
        pixel_size,
        *ctf_params.get_args(cmd_graph, K)
    )

class TemplateDensity(Template):
    supports_ctf_free = True
    shape: Tuple[int, int]
    density_array: np.ndarray
    density_pixel_size: float
    density_padding_factor: int
    density_image: vd.Image3D
    disable_ctf: bool

    def __init__(self,
                 density_array: np.ndarray,
                 density_pixel_size: float,
                 transformed: bool = False,
                 disable_ctf: bool = False,
                 padding_factor: int = 1,
                 grid_correct: bool = True,
                 mag_matrix: np.ndarray = None):
        """density_array: the map, indexed [z, y, x] (projection along the first axis), cubic; or its Fourier
        transform with transformed=True.
        grid_correct: multiply the map by trilinear_grid_correction before the transform, so that slices sampled
          between Fourier grid points are not attenuated toward the edge of the box (the particle's outer parts,
          i.e. its fine detail, lose up to tens of percent at padding 1 without it). On by default; not available
          with transformed=True, where the map is not at hand.
        mag_matrix: RELION's anisotropic magnification matrix M (rlnMagMat00..11; the CTFParams mag_matrix). The
          slice is sampled at R^-1 (M s), as RELION predicts its reference images; pass the same M to CTFParams."""
        if not (density_array.ndim == 3):
            raise ValueError("Density array must be a 3D array.")
        # the template box is the volume's (shape[0], shape[1]) and extract_fft_slices scales Fourier coordinates by
        # one size for all axes, so only cubic volumes give correct slices
        if not (density_array.shape[0] == density_array.shape[1] == density_array.shape[2]):
            raise ValueError(f"Density array must be cubic, got shape {density_array.shape}")
        if not (padding_factor >= 1):
            raise ValueError("Padding factor must be at least 1.")

        self.disable_ctf = disable_ctf
        self.mag_matrix = None if mag_matrix is None else np.asarray(mag_matrix, dtype=np.float64).reshape(2, 2)
        self.density_padding_factor = int(padding_factor)
        self.shape = (density_array.shape[0], density_array.shape[1])
        self.density_pixel_size = density_pixel_size

        if transformed:
            if not (self.density_padding_factor == 1):
                raise ValueError("Padding is only supported for real-space density arrays.")
            self.density_array = density_array.astype(np.complex64)
        else:
            if grid_correct:
                density_array = (density_array * trilinear_grid_correction(
                    density_array.shape, self.density_padding_factor)).astype(np.float32)
            self.density_array = center_pad_density(
                density_array,
                self.density_padding_factor
            )

        if not transformed:
            self.density_array = np.fft.fftn(np.fft.fftshift(self.density_array)).astype(np.complex64)

        self.density_array = self.density_array.astype(np.complex64)

        check_buffer_bytes(self.density_array.shape, 8, "density volume (padded, complex)",
                           "Use padding_factor=1 or a smaller box.")
        self.density_image = vd.Image3D(
            self.density_array.shape, vd.float32, 2
        )
        self.density_image.write(self.density_array)

        self.density_image.sample

    def _make_template(self,
                    rotations: vc.Var[vc.m4],
                    pixel_size: float,
                    ctf_params: CTFParams,
                    template_count: int,
                    cmd_graph: vd.CommandGraph,
                    apply_ctf: bool = True) -> vd.RFFTBuffer:

        template_buffer_temp = vd.RFFTBuffer((template_count, *self.shape))

        # extract the 2D slices from the 3D density and apply the ctf
        extract_fft_slices(
            template_buffer_temp,
            self.density_image.sample(
                address_mode=vd.AddressMode.REPEAT,
            ),
            self.shape[1],
            self.density_array.shape[1],
            rotations,
            pixel_size,
            self.density_pixel_size,
            float(self.density_padding_factor),
            ctf_params,
            self.disable_ctf or not apply_ctf,
            cmd_graph
        )


        vd.fft.irfft2(template_buffer_temp, normalize=True)

        template_buffer = vd.RFFTBuffer((template_count, *self.shape))

        fftshift(template_buffer, template_buffer_temp)

        return template_buffer

    def _get_rotation_matrices(self, rotations: np.ndarray) -> np.ndarray:
        m = make_density_template_rotation_matrix(rotations)           # (n, 4, 4), stored transposed
        if self.mag_matrix is not None:
            E = np.eye(4)
            E[:2, :2] = self.mag_matrix                                # acts on (x, y) = (column, row) frequencies
            m = np.transpose(np.transpose(m, (0, 2, 1)) @ E, (0, 2, 1))   # sample at R^-1 (M s)
        return np.ascontiguousarray(m).astype(np.float32)

    def get_shape(self) -> tuple:
        return self.shape
