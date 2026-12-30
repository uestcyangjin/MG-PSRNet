
from __future__ import annotations

import math
from numbers import Integral
from typing import Sequence, Tuple

import numpy as np
import torch
from escnn import nn as enn
from escnn.group import SO2


def build_reconstruction_matrix(
    angles: np.ndarray,
    frequencies: Sequence[int],
    change_of_basis_inv: np.ndarray | None = None,
    normalize: bool = True,
) -> np.ndarray:
    angles = np.asarray(angles, dtype=np.float64)
    basis_columns = []
    sqrt_two = math.sqrt(2.0)

    for frequency in frequencies:
        if frequency == 0:
            basis_columns.append(np.ones_like(angles))
        else:
            phase = frequency * angles
            cosine_column = sqrt_two * np.cos(phase)
            sine_column = sqrt_two * np.sin(phase)
            basis_columns.extend([cosine_column, sine_column])

    fourier_basis_matrix = np.column_stack(basis_columns)

    if change_of_basis_inv is None:
        reconstruction_matrix = fourier_basis_matrix
    else:
        reconstruction_matrix = fourier_basis_matrix @ change_of_basis_inv

    if normalize:
        num_coefficients = fourier_basis_matrix.shape[1]
        reconstruction_matrix = reconstruction_matrix / math.sqrt(num_coefficients)

    return reconstruction_matrix


class SO2FourierReconstruction(enn.EquivariantModule):

    def __init__(
        self,
        in_type: enn.FieldType,
        target_order: int = 16,
        *,
        normalize: bool = True,
    ) -> None:
        super().__init__()

        self.in_type = in_type
        self.target_order = int(target_order)
        self.normalize = bool(normalize)
        self.num_fields = len(in_type.representations)
        rho = in_type.representations[0]


        frequencies = [int(irrep_id[0]) for irrep_id in rho.irreps]
        self.max_frequency = max(frequencies)

        self.coefficients_per_field = rho.size

        out_space, self._parent_mapping, _ = in_type.gspace.restrict(self.target_order)
        subgroup = out_space.fibergroup
        self.out_type = enn.FieldType(
            out_space, [out_space.regular_repr] * self.num_fields
        )

        parent_elements = [self._parent_mapping(h) for h in subgroup.elements]
        angles = np.asarray(
            [g.to("radians") for g in parent_elements], dtype=np.float64
        )

        matrix = build_reconstruction_matrix(
            angles=angles,
            frequencies=frequencies,
            change_of_basis_inv=rho.change_of_basis_inv,
            normalize=self.normalize,
        )

        self.register_buffer(
            "reconstruction_matrix",
            torch.as_tensor(matrix.copy(), dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "angles",
            torch.as_tensor(angles.copy(), dtype=torch.get_default_dtype()),
        )

    def forward(self, input: enn.GeometricTensor) -> enn.GeometricTensor:
        batch, _, height, width = input.tensor.shape
        coefficients = input.tensor.reshape(
            batch, self.num_fields, self.coefficients_per_field, height, width
        )

        matrix = self.reconstruction_matrix.to(dtype=input.tensor.dtype)
        directions = torch.einsum("nd,bfdhw->bfnhw", matrix, coefficients)
        output = directions.reshape(batch, self.out_type.size, height, width)
        return enn.GeometricTensor(output, self.out_type, input.coords)

    def evaluate_output_shape(self, input_shape: Tuple[int, ...]) -> Tuple[int, ...]:
        return input_shape[0], self.out_type.size, *input_shape[2:]


