from __future__ import annotations
import math
from typing import Tuple

import numpy as np
import torch
from escnn import nn as enn

def _real_fourier_basis(order: int) -> np.ndarray:
    theta = 2.0 * math.pi * np.arange(order, dtype=np.float64) / order
    columns = [np.ones(order, dtype=np.float64) / math.sqrt(order)]
    for frequency in range(1, order // 2):
        columns.extend([
            math.sqrt(2.0 / order) * np.cos(frequency * theta),
            math.sqrt(2.0 / order) * np.sin(frequency * theta),
        ])
    columns.append(np.cos((order // 2) * theta) / math.sqrt(order))
    return np.column_stack(columns)


def build_c16_to_c8_reconstruction_matrix(mode: str = "lossless") -> np.ndarray:
    q16 = _real_fourier_basis(16)
    q8 = _real_fourier_basis(8)
    if mode == "lowpass":
        return q8[:, :7] @ q16[:, :7].T

    indices = [0, 1, 2, 3, 4, 5, 6, 7, 15, 13, 14, 11, 12, 9, 10, 8]
    signs = np.array([1, 1, 1, 1, 1, 1, 1, 1,
                      1, 1, -1, 1, -1, 1, -1, 1], dtype=np.float64)
    routing = np.eye(16, dtype=np.float64)[indices] * signs[:, None]
    synthesis = np.kron(np.eye(2, dtype=np.float64), q8)
    return synthesis @ routing @ q16.T


class C16ToC8FourierReconstruction(enn.EquivariantModule):
    def __init__(
        self,
        in_type: enn.FieldType,
        target_order: int = 8,
        *,
        mode: str = "lossless",
    ) -> None:
        super().__init__()

        matrix = build_c16_to_c8_reconstruction_matrix(mode)
        self.in_type = in_type
        self.parent_order = 16
        self.target_order = 8
        self.mode = mode
        self.num_fields = len(in_type.representations)
        self.output_fields_per_input = 2 if mode == "lossless" else 1
        self.num_output_fields = self.num_fields * self.output_fields_per_input

        out_space, self._parent_mapping, _ = in_type.gspace.restrict(8)
        self.out_type = enn.FieldType(
            out_space, [out_space.regular_repr] * self.num_output_fields
        )

        self.register_buffer(
            "reconstruction_matrix",
            torch.as_tensor(matrix.copy(), dtype=torch.get_default_dtype()),
        )

    def forward(self, input: enn.GeometricTensor) -> enn.GeometricTensor:
        batch, _, height, width = input.tensor.shape
        fields = input.tensor.reshape(batch, self.num_fields, 16, height, width)
        matrix = self.reconstruction_matrix.to(dtype=input.tensor.dtype)
        output = torch.einsum("od,bfdhw->bfohw", matrix, fields)
        output = output.reshape(batch, self.out_type.size, height, width)
        return enn.GeometricTensor(output, self.out_type)

    def inverse(self, output: enn.GeometricTensor) -> enn.GeometricTensor:
        batch, _, height, width = output.tensor.shape
        fields = output.tensor.reshape(batch, self.num_fields, 16, height, width)
        matrix = self.reconstruction_matrix.to(dtype=output.tensor.dtype)
        restored = torch.einsum("od,bfohw->bfdhw", matrix, fields)
        restored = restored.reshape(batch, self.in_type.size, height, width)
        return enn.GeometricTensor(restored, self.in_type)

    def evaluate_output_shape(self, input_shape: Tuple[int, ...]) -> Tuple[int, ...]:
        return input_shape[0], self.out_type.size, *input_shape[2:]



