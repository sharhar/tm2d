import dataclasses
import numpy as np
import vkdispatch as vd
import itertools

from .ctf_params import CTFParams, shader_value

@dataclasses.dataclass
class CTFSet:
    ctf_params: CTFParams
    combinations_array: np.ndarray
    field_names: list[str]
    lengths: list[int]

    def __init__(self,
                 ctf_params: CTFParams,
                 **values_dict):

        self.ctf_params = ctf_params

        fields = dataclasses.fields(ctf_params)

        dynamic_fields = [field for field in fields if ctf_params.__getattribute__(field.name) is None]

        dynamic_field_names = {field.name for field in dynamic_fields}
        values_dict_keys = set(values_dict.keys())
        if dynamic_field_names != values_dict_keys:
            raise ValueError(f"Dynamic field names {dynamic_field_names} do not match keys in values_dict {values_dict_keys}")

        dynamic_values = [values_dict[field.name] for field in dynamic_fields]

        for dyn_val, field in zip(dynamic_values, dynamic_fields):
            if not (dyn_val.ndim == 1):
                raise ValueError(f"Dynamic value for field {field.name} must be a 1D array, got {dyn_val.ndim}D array.")

        combinations = list(itertools.product(*dynamic_values))

        self.combinations_array = np.array(combinations)
        self.field_names = [field.name for field in dynamic_fields]
        # what the GPU receives (amp_contrast as kappa); combinations_array keeps the user's values
        self.shader_combinations = self.combinations_array.astype(np.float64)
        for ii, name in enumerate(self.field_names):
            if self.shader_combinations.size:
                self.shader_combinations[:, ii] = shader_value(name, self.shader_combinations[:, ii])
        self.lengths = [len(values_dict[field.name]) for field in dynamic_fields]

    def get_length(self):
        return self.combinations_array.shape[0]

    def get_field_names(self):
        return self.field_names

    def get_lengths_list(self):
        return self.lengths

    def get_values_at_index(self, index: int):
        return_dict = {}
        for i, field_name in enumerate(self.field_names):
            return_dict[field_name] = self.combinations_array[index, i]

        return return_dict

def make_ctf_set(ctf_params: CTFParams, **values_dict) -> CTFSet:
    return CTFSet(ctf_params, **values_dict)