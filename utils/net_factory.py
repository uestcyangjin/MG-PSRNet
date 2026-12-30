import torch.nn as nn
import escnn
from torchvision import models

from networks.progressive_equivariant_resnet_cn_fourier_global import GResNet26_Progressive_CN_Fourier_Global


# --------- ResNet101 ----------
from torchvision.models import (
    VGG16_Weights,
    ConvNeXt_Tiny_Weights,
    DenseNet121_Weights,
    ViT_B_16_Weights,
    Swin_T_Weights,
    EfficientNet_B0_Weights
)
def net_factory(model_name: str, num_classes: int, pretrained=True):
    """
    Universal loader for torchvision models with pretrained weights.
    Automatically replaces classification head.
    """
    if model_name == "resnet26_progressive_fourier_global":
        return GResNet26_Progressive_CN_Fourier_Global(num_classes=num_classes)
    #=======================================================================================================================
    elif model_name == "vgg16":
        weights = VGG16_Weights.IMAGENET1K_FEATURES if pretrained else None
        model = models.vgg16(weights=weights)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
        return model
    elif model_name == "convnext_tiny":
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
        return model
    elif model_name == "densenet121":
        weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model
    elif model_name == "vit_b16":
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vit_b_16(weights=weights)
        # replace head
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model
    elif model_name == "swin_tiny":
        weights = Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.swin_t(weights=weights)
        model.head = nn.Linear(model.head.in_features, num_classes)
        return model
    elif model_name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    else:
        raise ValueError(f"Unknown model name: {model_name}")
