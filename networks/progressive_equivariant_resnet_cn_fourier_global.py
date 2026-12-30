from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from escnn import group
from escnn import nn as enn

from escnn2 import gspaces
from escnn2.r2convolution import R2Conv
from escnn.group import SO2
from networks.plugs.so2_fourier_reconstruction import SO2FourierReconstruction
from networks.plugs.c16_to_c8_fourier_reconstruction import C16ToC8FourierReconstruction

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def _conv_output_size(
    size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int = 1,
) -> int:
    """PyTorch Conv2d output-size formula for one spatial dimension."""
    return (
        size + 2 * padding - dilation * (kernel_size - 1) - 1
    ) // stride + 1

def _build_so2_fourier_type(
    gspace: gspaces.GSpace2D,
    fields: int,
    max_frequency: int,
    samples: int = 32,
) -> Tuple[enn.FieldType, enn.FourierELU]:
    """Let FourierELU construct its band-limited regular feature fields.

    ``fields`` counts fields, each with ``1 + 2 * max_frequency`` real
    coefficients. ``samples`` is the angular sampling resolution used inside
    the nonlinearity; the fiber group remains continuous SO(2).
    """
    G: SO2 = gspace.fibergroup
    activation = enn.FourierELU(
        gspace,
        channels=int(fields),
        irreps=G.bl_irreps(int(max_frequency)),
        N=int(samples),
        inplace=False,
    )
    return activation.in_type, activation


def _regular_type(gspace, scalar_channels: int) -> enn.FieldType:
    """
    Build a finite-group regular FieldType with a requested tensor width.

    For C_N, one regular representation has N scalar channels. Therefore,
    ``scalar_channels`` must be divisible by N.
    """
    order = int(gspace.fibergroup.order())
    scalar_channels = int(scalar_channels)

    if scalar_channels <= 0:
        raise ValueError(
            f"scalar_channels must be positive, got {scalar_channels}"
        )
    if scalar_channels % order != 0:
        raise ValueError(
            f"{scalar_channels} channels cannot be represented as copies of "
            f"the regular representation of C{order}. It must be divisible "
            f"by {order}."
        )

    fields = scalar_channels // order
    return enn.FieldType(
        gspace,
        [gspace.regular_repr for _ in range(fields)],
    )

class GConcat(nn.Module):
    def __init__(
        self,
        first_type: enn.FieldType,
        second_type: enn.FieldType,
    ) -> None:
        super().__init__()

        if first_type.gspace != second_type.gspace:
            raise ValueError("Two inputs must have the same gspace")

        self.first_type = first_type
        self.second_type = second_type

        # 拼接后保留两组特征各自的表示，构成表示的直和。
        self.concat_type = first_type + second_type

        # 将拼接后的场投影回第一个输入的表示类型和通道数。
        # self.projection = R2Conv(
        #     in_type=self.concat_type,
        #     out_type=self.first_type,
        #     kernel_size=1,
        #     stride=1,
        #     padding=0,
        #     bias=False,
        # )
        # self.bn = enn.InnerBatchNorm(self.first_type)
        # self.relu = enn.ReLU(self.first_type)
        #
        # self.out_type = self.first_type
        self.out_type = self.concat_type

    def forward(
        self,
        first: enn.GeometricTensor,
        second: enn.GeometricTensor,
    ) -> enn.GeometricTensor:
        if first.type != self.first_type:
            raise ValueError("第一个输入的 FieldType 与初始化配置不一致")

        if second.type != self.second_type:
            raise ValueError("第二个输入的 FieldType 与初始化配置不一致")

        if first.shape[0] != second.shape[0]:
            raise ValueError("两个输入的 batch size 必须相同")

        if first.shape[-2:] != second.shape[-2:]:
            raise ValueError("两个输入的空间尺寸必须相同")

        concatenated = enn.tensor_directsum([first, second])
        output = concatenated
        # output = self.projection(concatenated)
        # output = self.bn(output)
        # output = self.relu(output)

        return output

class C8Stem(nn.Module):
    def __init__(
            self,
            in_channels: int = 3,
            out_fields: int = 32,
            input_size: int = 225,
            resize_input: bool = True,
            use_mask: bool = True,
    ) -> None:
        super().__init__()
        if input_size <= 0:
            raise ValueError("input_size must be positive")

        self.input_size = int(input_size)
        self.resize_input = bool(resize_input)
        self.use_mask = bool(use_mask)

        # The larger constructor frequency allows the kernel-basis generator
        # to instantiate the frequencies needed by convolutions between the
        # selected band-limited representations.
        self.r2_act = gspaces.rot2dOnR2(N=8)

        self.in_type = enn.FieldType(
            self.r2_act,
            [self.r2_act.trivial_repr for _ in range(int(in_channels))],
        )

        if self.resize_input:
            self.upsample = enn.R2Upsampling(
                self.in_type,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            )
        else:
            self.upsample = None

        if self.use_mask:
            self.mask = enn.MaskModule(
                self.in_type,
                self.input_size,
                margin=1.0,
            )
        else:
            self.mask = None

        conv_out_type1 = enn.FieldType(self.r2_act, [self.r2_act.regular_repr for _ in range(int(out_fields))])
        self.conv1 = R2Conv(
            self.in_type,
            conv_out_type1,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = enn.InnerBatchNorm(conv_out_type1)
        self.relu1 = enn.ReLU(conv_out_type1, inplace=True)
        self.pool1 = enn.PointwiseAvgPoolAntialiased(
            conv_out_type1,
            sigma=0.66,
            stride=2,
        )
        conv_out_type2 = enn.FieldType(self.r2_act, [self.r2_act.regular_repr for _ in range(int(out_fields * 2))])
        self.conv2 = R2Conv(
            conv_out_type1,
            conv_out_type2,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = enn.InnerBatchNorm(conv_out_type2)
        self.relu2 = enn.ReLU(conv_out_type2, inplace=True)
        self.pool2 = enn.PointwiseAvgPoolAntialiased(conv_out_type2, sigma=0.66, stride=2)

        # conv_out_type3 = enn.FieldType(self.r2_act, [self.r2_act.regular_repr for _ in range(int(out_fields * 4))])
        # self.conv3 = R2Conv(
        #     conv_out_type2,
        #     conv_out_type3,
        #     kernel_size=3,
        #     stride=1,
        #     padding=1,
        #     bias=False,
        # )
        # self.bn3 = enn.InnerBatchNorm(conv_out_type3)
        # self.relu3 = enn.ReLU(conv_out_type3, inplace=True)
        # self.pool3 = enn.PointwiseAvgPoolAntialiased(conv_out_type3, sigma=0.66, stride=2)
        self.out_type = conv_out_type2


    def forward(self, x: torch.Tensor | enn.GeometricTensor) -> enn.GeometricTensor:
        if not isinstance(x, enn.GeometricTensor):
            x = enn.GeometricTensor(x, self.in_type)
        elif x.type != self.in_type:
            raise TypeError(
                f"C8Stem expected input type {self.in_type}, got {x.type}"
            )

        if self.upsample is not None:
            x = self.upsample(x)
        if self.mask is not None:
            x = self.mask(x)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        # x = self.conv3(x)
        # x = self.bn3(x)
        # x = self.relu3(x)
        # x = self.pool3(x)
        return x

class C16Stem(nn.Module):
    def __init__(
            self,
            in_channels: int = 3,
            out_fields: int = 16,
            input_size: int = 225,
            resize_input: bool = True,
            use_mask: bool = True,
    ) -> None:
        super().__init__()
        if input_size <= 0:
            raise ValueError("input_size must be positive")

        self.input_size = int(input_size)
        self.resize_input = bool(resize_input)
        self.use_mask = bool(use_mask)

        # The larger constructor frequency allows the kernel-basis generator
        # to instantiate the frequencies needed by convolutions between the
        # selected band-limited representations.
        self.r2_act = gspaces.rot2dOnR2(N=16)

        self.in_type = enn.FieldType(
            self.r2_act,
            [self.r2_act.trivial_repr for _ in range(int(in_channels))],
        )

        if self.resize_input:
            self.upsample = enn.R2Upsampling(
                self.in_type,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            )
        else:
            self.upsample = None

        if self.use_mask:
            self.mask = enn.MaskModule(
                self.in_type,
                self.input_size,
                margin=1.0,
            )
        else:
            self.mask = None

        conv_out_type1 = enn.FieldType(self.r2_act,[self.r2_act.regular_repr for _ in range(int(out_fields))])
        self.conv1 = R2Conv(
            self.in_type,
            conv_out_type1,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = enn.InnerBatchNorm(conv_out_type1)
        self.relu1 = enn.ReLU(conv_out_type1, inplace=True)
        self.pool1 = enn.PointwiseAvgPoolAntialiased(
            conv_out_type1,
            sigma=0.66,
            stride=2,
        )
        self.out_type = conv_out_type1
        # conv_out_type2 = enn.FieldType(self.r2_act,[self.r2_act.regular_repr for _ in range(int(out_fields*2))])
        # self.conv2 = R2Conv(
        #     conv_out_type1,
        #     conv_out_type2,
        #     kernel_size=3,
        #     stride=1,
        #     padding=1,
        #     bias=False,
        # )
        # self.bn2 = enn.InnerBatchNorm(conv_out_type2)
        # self.relu2 = enn.ReLU(conv_out_type2, inplace=True)
        # self.pool2 = enn.PointwiseAvgPoolAntialiased(conv_out_type2, sigma=0.66,stride=2)

        # self.out_type = conv_out_type2


    def forward(self, x: torch.Tensor | enn.GeometricTensor) -> enn.GeometricTensor:
        if not isinstance(x, enn.GeometricTensor):
            x = enn.GeometricTensor(x, self.in_type)
        elif x.type != self.in_type:
            raise TypeError(
                f"C16Stem expected input type {self.in_type}, got {x.type}"
            )

        if self.upsample is not None:
            x = self.upsample(x)
        if self.mask is not None:
            x = self.mask(x)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        # x = self.conv2(x)
        # x = self.bn2(x)
        # x = self.relu2(x)
        # x = self.pool2(x)
        return x

class SO2Stem(nn.Module):
    """SO(2)-equivariant input stem."""

    def __init__(
        self,
        in_channels: int = 3,
        out_fields: int = 16,
        max_frequency: int = 4,
        input_size: int = 225,
        resize_input: bool = True,
        use_mask: bool = True,
        samples: int = 32,
    ) -> None:
        super().__init__()

        if max_frequency < 0:
            raise ValueError("max_frequency must be non-negative")
        if input_size <= 0:
            raise ValueError("input_size must be positive")

        self.max_frequency = int(max_frequency)
        self.samples = int(samples)
        self.input_size = int(input_size)
        self.resize_input = bool(resize_input)
        self.use_mask = bool(use_mask)

        # The larger constructor frequency allows the kernel-basis generator
        # to instantiate the frequencies needed by convolutions between the
        # selected band-limited representations.
        self.r2_act = gspaces.rot2dOnR2(N=-1,maximum_frequency=max_frequency)
        self.G: SO2 = self.r2_act.fibergroup

        self.in_type = enn.FieldType(
            self.r2_act,
            [self.r2_act.trivial_repr for _ in range(int(in_channels))],
        )

        if self.resize_input:
            self.upsample = enn.R2Upsampling(
                self.in_type,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            )
        else:
            self.upsample = None

        if self.use_mask:
            self.mask = enn.MaskModule(
                self.in_type,
                self.input_size,
                margin=1.0,
            )
        else:
            self.mask = None

        conv_out_type, self.activation = _build_so2_fourier_type(
            self.r2_act,
            fields=out_fields,
            max_frequency=self.max_frequency,
            samples=self.samples,
        )

        self.conv = R2Conv(
            self.in_type,
            conv_out_type,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn = enn.IIDBatchNorm2d(conv_out_type)

        self.out_type = self.activation.out_type
        self.pool = enn.PointwiseAvgPoolAntialiased(
            self.out_type,
            sigma=0.66,
            stride=2,
        )

    def forward(self, x: torch.Tensor | enn.GeometricTensor) -> enn.GeometricTensor:
        if not isinstance(x, enn.GeometricTensor):
            x = enn.GeometricTensor(x, self.in_type)
        elif x.type != self.in_type:
            raise TypeError(
                f"SO2Stem expected input type {self.in_type}, got {x.type}"
            )

        if self.upsample is not None:
            x = self.upsample(x)
        if self.mask is not None:
            x = self.mask(x)

        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        x = self.pool(x)
        return x

class SO2FourierBasicBlock(enn.EquivariantModule):
    """
    Residual BasicBlock for continuous SO(2) representations.

    GatedNonLinearityUniform requires gate channels before each nonlinearity.
    Consequently, the second convolution and the residual shortcut both map to
    the same gated pre-activation type; their sum is then passed through the
    final gated activation.
    """

    expansion = 1

    def __init__(
        self,
        in_type: enn.FieldType,
        out_fields: int,
        max_frequency: int,
        stride: int = 1,
        sigma: float = 0.66,
        samples: int = 32,
    ) -> None:
        super().__init__()

        self.in_type = in_type
        self.stride = int(stride)
        self.max_frequency = int(max_frequency)
        self.samples = int(samples)
        self.r2_act = in_type.gspace
        self.G: SO2 = self.r2_act.fibergroup

        pre_type1, self.activation1 = _build_so2_fourier_type(
            self.r2_act,
            fields=out_fields,
            max_frequency=self.max_frequency,
            samples=self.samples,
        )
        pre_type2, self.activation2 = _build_so2_fourier_type(
            self.r2_act,
            fields=out_fields,
            max_frequency=self.max_frequency,
            samples=self.samples,
        )
        self.out_type = self.activation2.out_type

        self.conv1 = R2Conv(
            in_type,
            pre_type1,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn1 = enn.IIDBatchNorm2d(pre_type1)

        self.pool = enn.PointwiseAvgPoolAntialiased(self.out_type, stride=stride,sigma=sigma)

        self.conv2 = R2Conv(
            self.activation1.out_type,
            pre_type2,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = enn.IIDBatchNorm2d(pre_type2)

        # Compare complete FieldTypes, not only channel dimensions. Equal
        # tensor widths do not imply equal representation laws.
        if self.stride != 1 or in_type != pre_type2:
            self.shortcut = enn.SequentialModule(
                R2Conv(
                    in_type,
                    pre_type2,
                    kernel_size=1,
                    stride=self.stride,
                    padding=0,
                    bias=False,
                ),
                enn.IIDBatchNorm2d(pre_type2),
            )
        else:
            self.shortcut = enn.IdentityModule(in_type)

        self.out_type = self.activation2.out_type

    def forward(self, x: enn.GeometricTensor) -> enn.GeometricTensor:
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.activation1(out)
        out = self.pool(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.activation2(out)
        return out

    def evaluate_output_shape(
        self,
        input_shape: Tuple[int, ...],
    ) -> Tuple[int, ...]:
        if len(input_shape) != 4:
            raise ValueError("Expected a BCHW input shape")
        h = _conv_output_size(input_shape[2], 3, self.stride, 1)
        w = _conv_output_size(input_shape[3], 3, self.stride, 1)
        return input_shape[0], self.out_type.size, h, w

class SO2FourierBottleBlock(enn.EquivariantModule):
    expansion = 4

    def __init__(
            self,
            in_type: enn.FieldType,
            planes: int,
            max_frequency: int,
            stride: int = 1,
            # groups: int = 1,
            # base_width: int = 64,
            # dilation: int = 1,
    ):
        super().__init__()

        # if groups != 1:
        #     raise ValueError(
        #         "SO2BottleneckBlock currently supports groups=1 only"
        #     )

        # if base_width != 64:
        #     raise ValueError(
        #         "SO2BottleneckBlock currently supports base_width=64 only"
        #     )

        self.in_type = in_type
        self.planes = int(planes)
        self.maximum_frequency = int(max_frequency)
        self.stride = int(stride)
        # self.dilation = int(dilation)

        gspace = in_type.gspace

        # 第一个1×1卷积的门控前类型
        conv1_out_type, self.relu1 = _build_so2_fourier_type(
            gspace,
            fields=self.planes,
            max_frequency=self.maximum_frequency,
        )

        # 3×3卷积的门控前类型
        conv2_out_type, self.relu2 = _build_so2_fourier_type(
            gspace,
            fields=self.planes,
            max_frequency=self.maximum_frequency,
        )

        # 最后1×1卷积：字段数量扩大4倍
        conv3_out_type, self.relu3 = _build_so2_fourier_type(
            gspace,
            fields=self.planes * self.expansion,
            max_frequency=self.maximum_frequency,
        )

        # 1×1：降维
        self.conv1 = R2Conv(
            in_type,
            conv1_out_type,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.bn1 = enn.IIDBatchNorm2d(conv1_out_type)

        # 3×3：空间特征提取，并负责stride=2下采样
        self.conv2 = R2Conv(
            self.relu1.out_type,
            conv2_out_type,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            # dilation=self.dilation,
            bias=False,
        )
        self.bn2 = enn.IIDBatchNorm2d(conv2_out_type)

        # 1×1：升维，字段数量扩大为4倍
        self.conv3 = R2Conv(
            self.relu2.out_type,
            conv3_out_type,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.bn3 = enn.IIDBatchNorm2d(conv3_out_type)

        # 残差分支必须输出conv3_out_type，
        # 因为残差相加发生在最终门控激活之前
        if self.stride != 1 or in_type != conv3_out_type:
            self.downsample = enn.SequentialModule(
                R2Conv(
                    in_type,
                    conv3_out_type,
                    kernel_size=1,
                    stride=self.stride,
                    padding=0,
                    bias=False,
                ),
                enn.IIDBatchNorm2d(conv3_out_type),
            )
        else:
            self.downsample = enn.IdentityModule(in_type)

        # 门控激活后才是传给下一个Block的类型
        self.pre_activation_out_type = conv3_out_type
        self.out_type = self.relu3.out_type

    def forward(self, x: enn.GeometricTensor) -> enn.GeometricTensor:

        identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu2(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out = out + identity
        out = self.relu3(out)

        return out

    def evaluate_output_shape(self, input_shape):
        batch, _, height, width = input_shape

        out_height = (
                             height
                             + 2 * self.dilation
                             - self.dilation * (3 - 1)
                             - 1
                     ) // self.stride + 1

        out_width = (
                            width
                            + 2 * self.dilation
                            - self.dilation * (3 - 1)
                            - 1
                    ) // self.stride + 1

        return (
            batch,
            self.out_type.size,
            out_height,
            out_width,
        )

class CyclicRegularBasicBlock(enn.EquivariantModule):
    """Residual BasicBlock using regular representations of C_N."""

    expansion = 1

    def __init__(
        self,
        in_type: enn.FieldType,
        out_scalar_channels: int,
        stride: int = 1,
        sigma: float = 0.66,
        padding = None,
    ) -> None:
        super().__init__()

        self.in_type = in_type
        self.stride = int(stride)
        self.out_type = _regular_type(
            in_type.gspace,
            scalar_channels=out_scalar_channels,
        )

        self.conv1 = R2Conv(
            in_type,
            self.out_type,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn1 = enn.InnerBatchNorm(self.out_type)
        self.relu1 = enn.ReLU(self.out_type, inplace=True)
        self.pool = enn.PointwiseAvgPoolAntialiased(self.out_type,sigma=sigma,stride=self.stride)
        self.conv2 = R2Conv(
            self.out_type,
            self.out_type,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = enn.InnerBatchNorm(self.out_type)

        if self.stride != 1 or in_type != self.out_type:
            self.shortcut = enn.SequentialModule(
                R2Conv(
                    in_type,
                    self.out_type,
                    kernel_size=1,
                    stride=self.stride,
                    padding=0,
                    bias=False,
                ),
                enn.InnerBatchNorm(self.out_type),
            )
        else:
            self.shortcut = enn.IdentityModule(in_type)

        self.relu2 = enn.ReLU(self.out_type, inplace=True)

    def forward(self, x: enn.GeometricTensor) -> enn.GeometricTensor:
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        # print(out.tensor.shape)
        out = self.pool(out)
        # print(out.tensor.shape)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + identity
        out = self.relu2(out)
        return out

    def evaluate_output_shape(
        self,
        input_shape: Tuple[int, ...],
    ) -> Tuple[int, ...]:
        if len(input_shape) != 4:
            raise ValueError("Expected a BCHW input shape")
        h = _conv_output_size(input_shape[2], 3, self.stride, 1)
        w = _conv_output_size(input_shape[3], 3, self.stride, 1)
        return input_shape[0], self.out_type.size, h, w

class CyclicRegularBottleneckBlock(enn.EquivariantModule):
    """Bottleneck residual block using regular representations of C_N."""
    expansion = 4

    def __init__(
        self,
        in_type: enn.FieldType,
        out_scalar_channels: int,
        stride: int = 1,
    ) -> None:
        super().__init__()

        self.in_type = in_type
        self.stride = int(stride)
        self.out_type = _regular_type(
            in_type.gspace,
            scalar_channels=out_scalar_channels * self.expansion,
        )

        self.conv1 = R2Conv(
            in_type,
            _regular_type(in_type.gspace, scalar_channels=out_scalar_channels),
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.bn1 = enn.InnerBatchNorm(self.conv1.out_type)
        self.relu1 = enn.ReLU(self.conv1.out_type, inplace=True)

        self.conv2 = R2Conv(
            self.conv1.out_type,
            _regular_type(in_type.gspace, scalar_channels=out_scalar_channels),
            kernel_size=3,
            stride=self.stride,
            padding=1,
            bias=False,
        )
        self.bn2 = enn.InnerBatchNorm(self.conv2.out_type)
        self.relu2 = enn.ReLU(self.conv2.out_type, inplace=True)

        self.conv3 = R2Conv(
            self.conv2.out_type,
            self.out_type,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.bn3 = enn.InnerBatchNorm(self.conv3.out_type)

        if self.stride != 1 or in_type != self.out_type:
            self.shortcut = enn.SequentialModule(
                R2Conv(
                    in_type,
                    self.out_type,
                    kernel_size=1,
                    stride=self.stride,
                    padding=0,
                    bias=False,
                ),
                enn.InnerBatchNorm(self.out_type),
            )
        else:
            self.shortcut = enn.IdentityModule(in_type)

        self.relu3 = enn.ReLU(self.out_type, inplace=True)

    def forward(self, x: enn.GeometricTensor):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu2(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out = out + identity
        out = self.relu3(out)
        return out

    def evaluate_output_shape(
        self,
        input_shape: Tuple[int, ...],
    ) -> Tuple[int, ...]:
        if len(input_shape) != 4:
            raise ValueError("Expected a BCHW input shape")
        h = _conv_output_size(input_shape[2], 3, self.stride, 1)
        w = _conv_output_size(input_shape[3], 3, self.stride, 1)
        return input_shape[0], self.out_type.size, h, w

class ProgressiveEquivariantResNetBackbone(nn.Module):
    """Four-stage ResNet backbone with progressively reduced equivariance."""

    def __init__(
        self,
        num_blocks: Sequence[int] = (2, 2, 2, 2),
        in_channels: int = 3,
        so2_fields: int = 16,
        so2_max_frequency: int = 4,
        finite_scalar_channels: Sequence[int] = (288, 576, 1152),
        final_channels: int = 1152,
        input_size: int = 225,
        resize_input: bool = True,
        use_mask: bool = True,
        cyclic_block=None,
        so2_block=None,
        so2_samples: int = 32,
    ) -> None:
        super().__init__()

        if len(num_blocks) != 4:
            raise ValueError(
                "num_blocks must contain four values, e.g. (2, 2, 2, 2)"
            )

        # ------------------------------------------------------------------
        # Stem and stage 1: SO(2)
        # ------------------------------------------------------------------
        self.so2_stem = SO2Stem(
            in_channels=in_channels,
            out_fields=so2_fields,
            max_frequency=so2_max_frequency,
            input_size=input_size,
            resize_input=resize_input,
            use_mask=use_mask,
            samples=so2_samples,
        )
        self.c16_stem = C16Stem(in_channels=in_channels,input_size=input_size,resize_input=resize_input,use_mask=use_mask)
        self.c8_stem = C8Stem(in_channels=in_channels,input_size=input_size,resize_input=resize_input,use_mask=use_mask)

        self.r2_act = self.so2_stem.r2_act
        self.G: SO2 = self.r2_act.fibergroup

        current_type = self.so2_stem.out_type
        self.layer1, current_type = self._make_so2_layer(
            current_type,
            out_fields=so2_fields,
            max_frequency=so2_max_frequency,
            blocks=int(num_blocks[0]),
            stride=1,
            sigma=0.66,
            so2_block=so2_block,
            so2_samples=so2_samples,
        )
        self.layer1_out_type = current_type

        # SO(2) subgroup ID 16 denotes C16.
        # self.restrict_so2_to_c16 = enn.RestrictionModule(current_type, 16)
        self.restrict_so2_to_c16 = SO2FourierReconstruction(current_type, 16)
        current_type = self.restrict_so2_to_c16.out_type
        # self.DisentangleC16 = enn.DisentangleModule(current_type)
        # current_type = self.DisentangleC16.out_type
        self.c16_restricted_type = current_type

        self.cat1 = GConcat(current_type,self.c16_stem.out_type)
        current_type =self.cat1.out_type
        # ------------------------------------------------------------------
        # Stage 2: C16
        # ------------------------------------------------------------------
        self.layer2, current_type = self._make_cyclic_layer(
            current_type,
            out_scalar_channels=int(finite_scalar_channels[0]),
            num_blocks=int(num_blocks[1]),
            cyclic_block=cyclic_block,
            stride=2,
            sigma=0.66,
        )
        self.layer2_out_type = current_type


        self.restrict_c16_to_c8 = C16ToC8FourierReconstruction(current_type, 8)
        current_type = self.restrict_c16_to_c8.out_type
        self.c8_restricted_type = current_type

        self.cat2 = GConcat(current_type,self.c8_stem.out_type)
        current_type = self.cat2.out_type
        # ------------------------------------------------------------------
        # Stage 3: C8
        # ------------------------------------------------------------------
        self.layer3, current_type = self._make_cyclic_layer(
            current_type,
            out_scalar_channels=int(finite_scalar_channels[1]),
            num_blocks=int(num_blocks[2]),
            cyclic_block=cyclic_block,
            stride=2,
            sigma=0.66,
        )
        self.layer3_out_type = current_type

        self.layer4, current_type = self._make_cyclic_layer(
            current_type,
            out_scalar_channels=int(finite_scalar_channels[2]),
            num_blocks=int(num_blocks[3]),
            cyclic_block=cyclic_block,
            stride=2,
            sigma=0.33,
            padding=0,
        )
        self.layer4_out_type = current_type

        _gspace = current_type.gspace
        self.out_type = enn.FieldType(
            _gspace,
            [_gspace.trivial_repr for _ in range(int(final_channels))],
        )
        self.final_conv = R2Conv(
            current_type,
            self.out_type,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.final_channels = int(final_channels)

    @staticmethod
    def _make_so2_layer(
        in_type: enn.FieldType,
        out_fields: int,
        max_frequency: int,
        blocks: int,
        so2_block=None,
        so2_samples: int = 32,
        stride: int = 1,
        sigma: float = 0.66,
    ) -> Tuple[enn.SequentialModule, enn.FieldType]:
        layers = []
        current_type = in_type

        block = so2_block(
            current_type,
            out_fields,
            max_frequency=max_frequency,
            stride=stride,
            sigma=sigma,
            samples=so2_samples,
        )
        layers.append(block)
        current_type = block.out_type

        for _ in range(1, blocks):
            block = so2_block(
                current_type,
                out_fields,
                max_frequency=max_frequency,
                stride=1,
                samples=so2_samples,
            )
            layers.append(block)
            current_type = block.out_type

        return enn.SequentialModule(*layers), current_type

    @staticmethod
    def _make_cyclic_layer(
        in_type: enn.FieldType,
        out_scalar_channels: int,
        num_blocks: int,
        stride: int,
        sigma: float,
        cyclic_block=None,
        padding=None,
    ) -> Tuple[enn.SequentialModule, enn.FieldType]:
        layers = []
        current_type = in_type

        block = cyclic_block(
            current_type,
            out_scalar_channels=out_scalar_channels,
            stride=stride,
            sigma=sigma,
            padding=padding,
        )
        layers.append(block)
        current_type = block.out_type

        for _ in range(1, num_blocks):
            block = cyclic_block(
                current_type,
                out_scalar_channels=out_scalar_channels,
                stride=1,
                sigma=sigma,
            )
            layers.append(block)
            current_type = block.out_type

        return enn.SequentialModule(*layers), current_type

    def forward_features(
        self,
        x: torch.Tensor,
    ):
        # print("=========================================")
        input_images = x
        so2_branch = self.so2_stem(input_images)
        c16_branch = self.c16_stem(input_images)
        c8_branch = self.c8_stem(input_images)
        x = self.layer1(so2_branch)

        x = self.restrict_so2_to_c16(x)
        # x = self.DisentangleC16(x)
        # print(x.tensor.shape)
        x = self.cat1(x, c16_branch)
        x = self.layer2(x)

        # print(x.tensor.shape)
        x = self.restrict_c16_to_c8(x)
        # x = self.DisentangleC8(x)

        x = self.cat2(x, c8_branch)
        x = self.layer3(x)
        # x = self.cat2(x, c8_out)

        # print(x.tensor.shape)
        x = self.layer4(x)
        # print(x.tensor.shape)
        x = self.final_conv(x)

        return x

    def forward(self, x: torch.Tensor) -> enn.GeometricTensor:
        return self.forward_features(x)

class ProgressiveEquivariantResNet(nn.Module):
    """Classification network with a progressively reduced symmetry group."""

    def __init__(
        self,
        num_blocks: Sequence[int] = (2, 2, 2, 2),
        num_classes: int = 2,
        in_channels: int = 3,
        so2_fields: int = 16,
        so2_max_frequency: int = 4,
        finite_scalar_channels: Sequence[int] = (288, 576, 1152),
        final_channels: int = 1152,
        input_size: int = 225,
        resize_input: bool = True,
        use_mask: bool = True,
        dropout: float = 0.0,
        cyclic_block = None,
        so2_block = None,
    ) -> None:
        super().__init__()

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.backbone = ProgressiveEquivariantResNetBackbone(
            num_blocks=num_blocks,
            in_channels=in_channels,
            so2_fields=so2_fields,
            so2_max_frequency=so2_max_frequency,
            finite_scalar_channels=finite_scalar_channels,
            final_channels=final_channels,
            input_size=input_size,
            resize_input=resize_input,
            use_mask=use_mask,
            cyclic_block=cyclic_block,
            so2_block=so2_block,
        )

        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(int(final_channels), int(num_classes))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # final_conv produces C4-trivial scalar fields. The fiber channels no
        # longer mix under rotation, so it is valid to unwrap the tensor and
        # use ordinary PyTorch global spatial pooling.
        feat = self.backbone(x).tensor
        feat = F.adaptive_avg_pool2d(feat, output_size=1)
        feat = torch.flatten(feat, 1)
        return feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        feat = self.dropout(feat)
        return self.fc(feat)



def GResNet18_Progressive(
    num_classes: int = 2,
    in_channels: int = 3,
    so2_fields: int = 16,
    so2_max_frequency: int = 7,
    finite_scalar_channels: Sequence[int] = (512, 832, 1664),
    final_channels: int = 1664,
    input_size: int = 225,
    resize_input: bool = True,
    use_mask: bool = True,
    dropout: float = 0.0,
) -> ProgressiveEquivariantResNet:
    """ResNet18: SO(2) -> C16 -> C8 -> C4."""
    return ProgressiveEquivariantResNet(
        num_blocks=(2, 2, 2, 2),
        num_classes=num_classes,
        in_channels=in_channels,
        so2_fields=so2_fields,
        so2_max_frequency=so2_max_frequency,
        finite_scalar_channels=finite_scalar_channels,
        final_channels=final_channels,
        input_size=input_size,
        resize_input=resize_input,
        use_mask=use_mask,
        dropout=dropout,
        cyclic_block=CyclicRegularBasicBlock,
        so2_block=SO2FourierBasicBlock,
    )

def GResNet26_Progressive_CN_Fourier_Global(
    num_classes: int = 2,
    in_channels: int = 3,
    so2_fields: int = 16,
    so2_max_frequency: int = 7,
    finite_scalar_channels: Sequence[int] = (512, 832, 1664),   #(512, 768, 1536)
    final_channels: int = 1664,
    input_size: int = 225,
    resize_input: bool = True,
    use_mask: bool = True,
    dropout: float = 0.0,
) -> ProgressiveEquivariantResNet:
    """ResNet18: SO(2) -> C16 -> C8 -> C4."""
    return ProgressiveEquivariantResNet(
        num_blocks=(3, 3, 3, 3),
        num_classes=num_classes,
        in_channels=in_channels,
        so2_fields=so2_fields,
        so2_max_frequency=so2_max_frequency,
        finite_scalar_channels=finite_scalar_channels,
        final_channels=final_channels,
        input_size=input_size,
        resize_input=resize_input,
        use_mask=use_mask,
        dropout=dropout,
        cyclic_block=CyclicRegularBasicBlock,
        so2_block=SO2FourierBasicBlock,
    )


def GResNet34_Progressive(
    num_classes: int = 2,
    **kwargs,
) -> ProgressiveEquivariantResNet:
    """ResNet34: SO(2) -> C16 -> C8 -> C4."""
    return ProgressiveEquivariantResNet(
        num_blocks=(3, 4, 6, 3),
        num_classes=num_classes,
        cyclic_block=CyclicRegularBasicBlock,
        so2_block=SO2FourierBasicBlock,
        **kwargs,
    )
def GResNet50_Progressive(
        num_classes: int = 2,
        **kwargs,
) -> ProgressiveEquivariantResNet:
    """ResNet50: SO(2) -> C16 -> C8 -> C4."""
    return ProgressiveEquivariantResNet(
        num_blocks=(3, 4, 6, 3),
        num_classes=num_classes,
        cyclic_block=CyclicRegularBottleneckBlock,
        so2_block=SO2FourierBasicBlock,
        **kwargs,
    )

def GResNet101_Progressive(
        num_classes: int = 2,
        **kwargs,
)-> ProgressiveEquivariantResNet:
    return ProgressiveEquivariantResNet(
        num_blocks=(3, 4, 23, 3),
        num_classes=num_classes,
        cyclic_block=CyclicRegularBottleneckBlock,
        so2_block=SO2FourierBasicBlock,
        **kwargs,
    )

if __name__ == "__main__":
    model = GResNet18_Progressive(num_classes=2)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print(f"Total Params：{total_params:,} ({total_params / 1e6:.3f} M)")
    print(
        f"Trainable Params：{trainable_params:,} "
        f"({trainable_params / 1e6:.3f} M)"
    )
