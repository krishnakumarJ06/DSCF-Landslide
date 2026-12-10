"""Integrated CM-DBSANet variant using the existing DSCF-LDNet pipeline API.

Keeps the public DSCFLDNet constructor and forward output compatible with train.py:
input (B,4,256,256) -> logits (B,1,256,256).
"""
import torch
import torch.nn as nn
from .encoder import SpatialEncoder
from .lstm_branch import LSTMBranch
from .fusion import FeatureFusion
from .decoder import Decoder

class ASPPContext(nn.Module):
    """Compact atrous spatial pyramid pooling on the 512-channel fused map."""
    def __init__(self, channels=512, rates=(1, 2, 3), dropout=0.1):
        super().__init__()
        branches=[]
        for rate in rates:
            if rate == 1:
                branches.append(nn.Sequential(nn.Conv2d(channels, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True)))
            else:
                branches.append(nn.Sequential(nn.Conv2d(channels, 128, 3, padding=rate, dilation=rate, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True)))
        self.branches=nn.ModuleList(branches)
        self.pool=nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels,128,1,bias=True), nn.ReLU(inplace=True))
        self.project=nn.Sequential(nn.Conv2d(128*(len(rates)+1),channels,1,bias=False), nn.BatchNorm2d(channels), nn.ReLU(inplace=True), nn.Dropout2d(dropout))
    def forward(self,x):
        size=x.shape[-2:]
        pooled=nn.functional.interpolate(self.pool(x),size=size,mode='bilinear',align_corners=False)
        return x + self.project(torch.cat([*(b(x) for b in self.branches),pooled],dim=1))

class BoundaryRefinement(nn.Module):
    """Residual logit refinement that preserves the original tensor output API."""
    def __init__(self, hidden=16):
        super().__init__()
        self.refine=nn.Sequential(nn.Conv2d(1,hidden,3,padding=1,bias=False),nn.BatchNorm2d(hidden),nn.ReLU(inplace=True),nn.Conv2d(hidden,1,3,padding=1,bias=True))
        nn.init.zeros_(self.refine[-1].weight); nn.init.zeros_(self.refine[-1].bias)
    def forward(self, logits):
        return logits + self.refine(logits)

class DSCFLDNet(nn.Module):
    """Cross-modal RGB/DEM DBSANet with ASPP context and logit boundary refinement."""
    def __init__(self, in_channels: int=4, base_channels: int=64, lstm_hidden: int=512,
                 lstm_layers: int=3, fusion_channels: int=512, deep_supervision: bool=False,
                 dropout: float=0.30):
        super().__init__()
        if in_channels != 4:
            raise ValueError("Integrated RGB+DEM model expects in_channels=4 (RGB plus one DEM channel).")
        self.in_channels=in_channels; self.base_channels=base_channels; self.lstm_hidden=lstm_hidden
        self.lstm_layers=lstm_layers; self.fusion_channels=fusion_channels; self.deep_supervision=deep_supervision; self.dropout=dropout
        self.spatial_encoder=SpatialEncoder(in_channels=in_channels,base_channels=base_channels)
        self.lstm_branch=LSTMBranch(in_channels=in_channels,base_channels=base_channels,hidden_size=lstm_hidden,lstm_layers=lstm_layers,dropout=dropout)
        self.fusion=FeatureFusion(spatial_channels=self.spatial_encoder.output_channels[-1],lstm_channels=self.lstm_branch.output_channels,fusion_channels=fusion_channels)
        self.aspp=ASPPContext(channels=fusion_channels,dropout=dropout*0.33)
        self.decoder=Decoder(fusion_channels=fusion_channels,deep_supervision=deep_supervision)
        self.boundary_refinement=BoundaryRefinement()
        self._initialize_weights()
    def _initialize_weights(self):
        # Do not reinitialize submodules: ConvBNReLU and residual blocks initialize themselves.
        for m in self.aspp.modules():
            if isinstance(m,nn.Conv2d): nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
            elif isinstance(m,nn.BatchNorm2d): nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
        # Keep the boundary residual initialized to zero for stable early training.
    @property
    def name(self): return "CM-DBSANet (integrated DSCF-LDNet)"
    def get_config(self):
        return {"Input Channels":self.in_channels,"Base Channels":self.base_channels,"LSTM Hidden":self.lstm_hidden,"LSTM Layers":self.lstm_layers,"Fusion Channels":self.fusion_channels,"Deep Supervision":self.deep_supervision,"Dropout":self.dropout,"RGB-DEM Cross Attention":True,"ASPP":True,"Boundary Refinement":True}
    @staticmethod
    def input_size(): return (256,256)
    @staticmethod
    def output_channels(): return 1
    def forward(self,x:torch.Tensor):
        f1,f2,f3,f4=self.spatial_encoder(x)
        _,lstm_feature=self.lstm_branch(x)
        fused=self.fusion(spatial_feature=f4,lstm_feature=lstm_feature)
        fused=self.aspp(fused)
        prediction=self.decoder(fusion_feature=fused,f3=f3,f2=f2,f1=f1)
        if isinstance(prediction,tuple):
            # Training config currently uses deep_supervision=False. Preserve compatibility if enabled.
            primary=prediction[0]
            return (self.boundary_refinement(primary),*prediction[1:])
        return self.boundary_refinement(prediction)
    def freeze(self):
        for p in self.parameters(): p.requires_grad=False
    def unfreeze(self):
        for p in self.parameters(): p.requires_grad=True
    def count_parameters(self,trainable_only=False):
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))
    def summary(self):
        return {"Model":self.name,"Input Size":self.input_size(),"Input Channels":self.in_channels,"Output Channels":self.output_channels(),"Total Parameters":self.count_parameters(),"Trainable Parameters":self.count_parameters(True),"Configuration":self.get_config()}
    def __repr__(self):
        return f"DSCFLDNet(variant='CM-DBSANet', Parameters={self.count_parameters():,})"

def print_model_summary(model):
    print("\nModel Summary")
    print("-"*70)
    for key,value in model.summary().items(): print(f"{key:<22}: {value}")

def _test_dscf_ldnet():
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=DSCFLDNet().to(device).eval()
    x=torch.randn(1,4,256,256,device=device)
    with torch.no_grad(): y=model(x)
    if isinstance(y,tuple): y=y[0]
    assert tuple(y.shape)==(1,1,256,256), tuple(y.shape)
    print_model_summary(model)
    print('Integrated CM-DBSANet smoke test passed:',tuple(y.shape))
if __name__=='__main__': _test_dscf_ldnet()
