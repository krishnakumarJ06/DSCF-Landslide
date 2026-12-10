"""Cross-modal RGB/DEM spatial encoder for DSCF-LDNet."""
from typing import List, Tuple
import torch
import torch.nn as nn
from .blocks import BottleneckResBlock, ConvBNReLU, make_bottleneck_layer

class _SingleModalityEncoder(nn.Module):
    """ResNet bottleneck encoder whose widths scale with base_channels."""
    def __init__(self, in_channels: int, base_channels: int = 64):
        super().__init__()
        b = base_channels
        self.stem = nn.Sequential(
            ConvBNReLU(in_channels, b, kernel_size=7, stride=2, padding=3),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.stage1 = make_bottleneck_layer(b, b, blocks=3, stride=1)
        self.stage2 = make_bottleneck_layer(b*4, b*2, blocks=4, stride=2)
        self.stage3 = make_bottleneck_layer(b*8, b*4, blocks=6, stride=2)
        self.stage4 = make_bottleneck_layer(b*16, b*8, blocks=3, stride=2)
        self._channels = [b*4, b*8, b*16, b*32]
    def forward(self, x):
        x = self.stem(x)
        f1 = self.stage1(x); f2 = self.stage2(f1); f3 = self.stage3(f2); f4 = self.stage4(f3)
        return f1, f2, f3, f4

class _CrossModalExchange(nn.Module):
    """Lightweight bidirectional spatially gated feature exchange."""
    def __init__(self, rgb_channels: int, dem_channels: int):
        super().__init__()
        self.rgb_to_dem = nn.Sequential(nn.Conv2d(rgb_channels, dem_channels, 1, bias=False), nn.BatchNorm2d(dem_channels))
        self.dem_to_rgb = nn.Sequential(nn.Conv2d(dem_channels, rgb_channels, 1, bias=False), nn.BatchNorm2d(rgb_channels))
        self.rgb_gate = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.dem_gate = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.rgb_norm = nn.BatchNorm2d(rgb_channels)
        self.dem_norm = nn.BatchNorm2d(dem_channels)
        self.act = nn.ReLU(inplace=True)
    @staticmethod
    def _spatial_descriptor(x):
        return torch.cat((x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)), dim=1)
    def forward(self, rgb, dem):
        rgb_gate = torch.sigmoid(self.rgb_gate(self._spatial_descriptor(rgb)))
        dem_gate = torch.sigmoid(self.dem_gate(self._spatial_descriptor(dem)))
        rgb_updated = self.act(self.rgb_norm(rgb + rgb_gate * self.dem_to_rgb(dem)))
        dem_updated = self.act(self.dem_norm(dem + dem_gate * self.rgb_to_dem(rgb)))
        # A second exchange lets each updated stream inform the other.
        rgb_gate2 = torch.sigmoid(self.rgb_gate(self._spatial_descriptor(rgb_updated)))
        return self.act(self.rgb_norm(rgb_updated + rgb_gate2 * self.dem_to_rgb(dem_updated))), dem_updated

class _PretrainedResNet50RGB(nn.Module):
    """ImageNet-pretrained ResNet-50 RGB encoder with the expected skip features."""
    def __init__(self, pretrained: bool = True):
        super().__init__()
        try:
            from torchvision.models import resnet50, ResNet50_Weights
        except Exception as exc:
            raise ImportError(
                "Pretrained RGB encoder requires a working torchvision installation. "
                "Install a torchvision build compatible with your PyTorch version."
            ) from exc
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        try:
            backbone = resnet50(weights=weights)
        except Exception as exc:
            if pretrained:
                raise RuntimeError(
                    "Could not load ImageNet pretrained ResNet-50 weights. Check internet access/cache, "
                    "then rerun. To use random initialization intentionally, set pretrained_rgb=False "
                    "when constructing SpatialEncoder."
                ) from exc
            raise
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.stage1 = backbone.layer1
        self.stage2 = backbone.layer2
        self.stage3 = backbone.layer3
        self.stage4 = backbone.layer4

    def forward(self, x):
        x = self.stem(x)
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return f1, f2, f3, f4

class SpatialEncoder(nn.Module):

    def __init__(self, in_channels: int = 4, base_channels: int = 64, pretrained_rgb: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.pretrained_rgb = bool(pretrained_rgb and in_channels == 4)
        self.dual_modal = (in_channels == 4)
        if self.dual_modal:
            if base_channels != 64:
                raise ValueError("The pretrained ResNet-50 RGB stream expects base_channels=64.")
            self.rgb_encoder = _PretrainedResNet50RGB(pretrained=self.pretrained_rgb)
            self.dem_encoder = _SingleModalityEncoder(1, max(16, base_channels // 4))
            rgb_ch = [256, 512, 1024, 2048]
            dem_ch = self.dem_encoder._channels
            self.exchanges = nn.ModuleList([_CrossModalExchange(r, d) for r, d in zip(rgb_ch, dem_ch)])
            self._output_channels = rgb_ch
        else:
            self.encoder = _SingleModalityEncoder(in_channels, base_channels)
            self._output_channels = self.encoder._channels

    @property
    def output_channels(self) -> List[int]:
        return list(self._output_channels)

    @property
    def num_stages(self) -> int:
        return 4

    def freeze_stem(self):
        modules = [self.rgb_encoder.stem, self.dem_encoder.stem] if self.dual_modal else [self.encoder.stem]
        for module in modules:
            for p in module.parameters():
                p.requires_grad = False

    def unfreeze_stem(self):
        modules = [self.rgb_encoder.stem, self.dem_encoder.stem] if self.dual_modal else [self.encoder.stem]
        for module in modules:
            for p in module.parameters():
                p.requires_grad = True

    def freeze_encoder(self):
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self):
        for p in self.parameters():
            p.requires_grad = True

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.dual_modal:
            return self.encoder(x)
        if x.ndim != 4 or x.shape[1] != 4:
            raise ValueError(f"Expected input shape (B,4,H,W); received {tuple(x.shape)}")
        rgb_features = self.rgb_encoder(x[:, :3, :, :])
        dem_features = self.dem_encoder(x[:, 3:4, :, :])
        fused = []
        for rgb, dem, exchange in zip(rgb_features, dem_features, self.exchanges):
            rgb, _ = exchange(rgb, dem)
            fused.append(rgb)
        return tuple(fused)

def print_feature_shapes(features):
    print("\nEncoder Feature Shapes")
    for name, feature in zip(("Stage 1", "Stage 2", "Stage 3", "Stage 4"), features):
        print(f"{name:<10}: {tuple(feature.shape)}")

def _test_encoder():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpatialEncoder(in_channels=4, base_channels=64).to(device).eval()
    x = torch.randn(1, 4, 256, 256, device=device)
    with torch.no_grad(): features = model(x)
    expected = [(1,256,64,64),(1,512,32,32),(1,1024,16,16),(1,2048,8,8)]
    assert [tuple(f.shape) for f in features] == expected
    print_feature_shapes(features)
    print("Cross-modal encoder smoke test passed.")
if __name__ == '__main__': _test_encoder()
