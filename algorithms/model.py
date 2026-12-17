import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_imagenet(x):
    mean = torch.tensor(IMAGENET_MEAN, device=x.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=x.device)[:, None, None]
    return (x - mean) / std


BACKBONES = ("mobilenetv3", "resnet18", "resnet50")


def _mobilenet(pretrained):
    weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    return models.mobilenet_v3_large(weights=weights)


# Original torchvision ImageNet weights (IMAGENET1K_V1)
def _resnet(name, pretrained):
    builder, weights = {"resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
                        "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1)}[name]
    return builder(weights=weights if pretrained else None)


# ImageNet backbone (MobileNetV3-Large 1280-d or ResNet pooled features) with a linear head
class FedORCANet(nn.Module):
    def __init__(self, num_classes, pretrained=True, backbone="mobilenetv3"):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"unknown backbone {backbone}")
        self.backbone = backbone
        if backbone == "mobilenetv3":
            self.base = _mobilenet(pretrained)
            self.base.classifier[-1] = nn.Identity()
            dim = 1280
        else:
            self.base = _resnet(backbone, pretrained)
            dim = self.base.fc.in_features
            self.base.fc = nn.Identity()
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, x):
        features = self.base(normalize_imagenet(x))
        return self.classifier(features), features


# Frozen ImageNet model of the student's architecture; returns penultimate features and ImageNet logits
class PretrainedTeacher(nn.Module):
    def __init__(self, pretrained=True, backbone="mobilenetv3"):
        super().__init__()
        self.backbone = backbone
        self.net = _mobilenet(pretrained) if backbone == "mobilenetv3" else _resnet(backbone, pretrained)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @property
    def imagenet_head(self):
        return self.net.classifier[3] if self.backbone == "mobilenetv3" else self.net.fc

    @torch.no_grad()
    def forward(self, x):
        n = self.net
        if self.backbone == "mobilenetv3":
            pooled = n.avgpool(n.features(normalize_imagenet(x))).flatten(1)
            features = n.classifier[:3](pooled)
        else:
            h = n.maxpool(n.relu(n.bn1(n.conv1(normalize_imagenet(x)))))
            features = n.avgpool(n.layer4(n.layer3(n.layer2(n.layer1(h))))).flatten(1)
        return features, self.imagenet_head(features)


# PKC: temperature-scaled KL on the ImageNet logits toward the frozen teacher
def pretrained_kd(student_features, teacher, x, temperature, targets=None):
    _, teacher_logits = teacher(x) if targets is None else targets
    student_logits = teacher.imagenet_head(student_features)
    return F.kl_div(F.log_softmax(student_logits / temperature, 1), F.softmax(teacher_logits / temperature, 1),
                    reduction="batchmean") * temperature ** 2
