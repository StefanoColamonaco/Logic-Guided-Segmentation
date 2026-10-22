import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights


class ASPP(nn.Module):
    """DeepLabV2 ASPP: four parallel dilated 3x3 convolutions predicting class logits, summed."""

    def __init__(self, in_channels: int, num_classes: int, output_stride: int = 8):
        super().__init__()
        # Dilations [6, 12, 18, 24] are defined for output stride 16 and doubled for stride 8.
        d1, d2, d3, d4 = (d * (16 // output_stride) for d in [6, 12, 18, 24])
        self.conv1 = nn.Conv2d(in_channels, num_classes, kernel_size=3, padding=d1, dilation=d1, bias=True)
        self.conv2 = nn.Conv2d(in_channels, num_classes, kernel_size=3, padding=d2, dilation=d2, bias=True)
        self.conv3 = nn.Conv2d(in_channels, num_classes, kernel_size=3, padding=d3, dilation=d3, bias=True)
        self.conv4 = nn.Conv2d(in_channels, num_classes, kernel_size=3, padding=d4, dilation=d4, bias=True)

    def forward(self, x):
        return self.conv1(x) + self.conv2(x) + self.conv3(x) + self.conv4(x)


def _dilate_layer(layer: nn.Module, dilation: int):
    for name, module in layer.named_modules():
        if "conv2" in name:
            module.dilation, module.padding, module.stride = (dilation, dilation), (dilation, dilation), (1, 1)
        elif "downsample.0" in name:
            module.stride = (1, 1)


class DeepLabV2(nn.Module):
    """ResNet-101 DeepLabV2.

    The default backbone is the ResNet-101 from torchvision's COCO-pretrained DeepLabV3.
    """

    def __init__(self, n_classes: int, backbone: str = "resnet101-coco", pretrained: bool = True, output_stride: int = 8):
        super().__init__()

        if backbone == "resnet101":
            resnet = models.resnet101(weights="IMAGENET1K_V1" if pretrained else None)
        elif backbone == "resnet101-coco":
            resnet = models.resnet101(weights=None)
            if pretrained:
                deeplabv3 = deeplabv3_resnet101(weights=DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1)
                resnet.load_state_dict(deeplabv3.backbone.state_dict(), strict=False)
        else:
            raise NotImplementedError(f"Unknown backbone: {backbone}")

        if output_stride == 8:
            _dilate_layer(resnet.layer3, 2)
            _dilate_layer(resnet.layer4, 4)
        elif output_stride == 16:
            _dilate_layer(resnet.layer4, 2)
        else:
            raise ValueError(f"output_stride {output_stride} not supported")

        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.aspp = ASPP(2048, n_classes, output_stride)

    def forward(self, x):
        input_size = x.size()[2:]
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.aspp(x)
        return F.interpolate(x, size=input_size, mode="bilinear", align_corners=True)

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                if m.weight is not None:
                    m.weight.requires_grad = False
                if m.bias is not None:
                    m.bias.requires_grad = False
