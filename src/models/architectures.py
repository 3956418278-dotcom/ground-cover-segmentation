"""Segmentation architectures: ConvNeXt-UPerNet, DINOv2-Reg4-DPT, and Swin-Base-UPerNet."""

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1, groups: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PPM(nn.Module):
    """Pyramid Pooling Module for multi-scale global context."""

    def __init__(self, in_ch: int, out_ch: int, bins: Tuple[int, ...] = (1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(b),
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
            )
            for b in bins
        ])
        self.bottleneck = ConvBNAct(in_ch + out_ch * len(bins), out_ch, k=3, p=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        feats = [x]
        for s in self.stages:
            feats.append(F.interpolate(s(x), size=(h, w), mode="bilinear", align_corners=False))
        return self.bottleneck(torch.cat(feats, dim=1))


class UPerNetDecoder(nn.Module):
    """Memory-efficient UPerNet decoder predicting 4-ch logits at 1/2 resolution with RGB edge stem."""

    def __init__(self, chs: List[int], fpn_dim: int = 256, num_classes: int = 4):
        super().__init__()
        self.chs = list(chs)
        self.ppm = PPM(chs[3], fpn_dim)
        self.lat = nn.ModuleList([ConvBNAct(chs[i], fpn_dim, k=1, p=0) for i in range(3)])
        self.fpn_convs = nn.ModuleList([ConvBNAct(fpn_dim, fpn_dim, k=3, p=1) for _ in range(3)])
        self.fuse_1_4 = nn.Sequential(
            ConvBNAct(fpn_dim * 4, fpn_dim, k=3, p=1),
            ConvBNAct(fpn_dim, fpn_dim, k=3, p=1, groups=fpn_dim),
            ConvBNAct(fpn_dim, fpn_dim, k=1, p=0),
        )
        # 1/2 resolution direct RGB edge stem — keeps full-res activation footprint small (<0.15 GiB)
        self.rgb_stem = nn.Sequential(
            ConvBNAct(3, 32, k=3, s=2, p=1),
            ConvBNAct(32, 48, k=3, s=1, p=1),
        )
        self.head_1_2 = nn.Sequential(
            ConvBNAct(fpn_dim + 48, 96, k=3, p=1),
            ConvBNAct(96, 64, k=3, p=1),
            nn.Dropout2d(0.1),
            nn.Conv2d(64, num_classes, kernel_size=1),
        )

    def _ensure_nchw(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        out = []
        for f, ch in zip(feats, self.chs):
            if f.ndim == 4 and f.shape[1] != ch and f.shape[-1] == ch:
                f = f.permute(0, 3, 1, 2).contiguous()
            out.append(f)
        return out

    def forward(self, x: torch.Tensor, raw_feats: List[torch.Tensor]) -> torch.Tensor:
        h, w = x.shape[-2:]
        c0, c1, c2, c3 = self._ensure_nchw(raw_feats)
        p3 = self.ppm(c3)
        p2 = self.lat[2](c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.lat[1](c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        p0 = self.lat[0](c0) + F.interpolate(p1, size=c0.shape[-2:], mode="bilinear", align_corners=False)

        p2 = self.fpn_convs[2](p2)
        p1 = self.fpn_convs[1](p1)
        p0 = self.fpn_convs[0](p0)

        t_sz = p0.shape[-2:]
        fused = self.fuse_1_4(torch.cat([
            p0,
            F.interpolate(p1, size=t_sz, mode="bilinear", align_corners=False),
            F.interpolate(p2, size=t_sz, mode="bilinear", align_corners=False),
            F.interpolate(p3, size=t_sz, mode="bilinear", align_corners=False),
        ], dim=1))

        rgb_half = self.rgb_stem(x)
        up_half = F.interpolate(fused, size=rgb_half.shape[-2:], mode="bilinear", align_corners=False)
        logits_half = self.head_1_2(torch.cat([up_half, rgb_half], dim=1))
        return F.interpolate(logits_half, size=(h, w), mode="bilinear", align_corners=False)


class ConvNeXtUPerNet(nn.Module):
    """ConvNeXt backbone + memory-efficient 1/2-res UPerNet edge decoder."""

    def __init__(
        self,
        encoder_name: str = "convnext_base.fb_in22k_ft_in1k_384",
        num_classes: int = 4,
        fpn_dim: int = 256,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            encoder_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        chs: List[int] = self.backbone.feature_info.channels()
        self.decoder = UPerNetDecoder(chs, fpn_dim=fpn_dim, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x, self.backbone(x))


class SwinUPerNet(nn.Module):
    """Swin-Base IN22K hierarchical windowed-attention backbone + 1/2-res UPerNet edge decoder."""

    def __init__(
        self,
        encoder_name: str = "swin_base_patch4_window12_384.ms_in22k_ft_in1k",
        num_classes: int = 4,
        fpn_dim: int = 256,
        img_size: int = 384,
        pretrained: bool = True,
    ):
        super().__init__()
        self.native_size = 384
        self.backbone = timm.create_model(
            encoder_name,
            pretrained=pretrained,
            features_only=True,
            img_size=self.native_size,
            out_indices=(0, 1, 2, 3),
        )
        chs: List[int] = self.backbone.feature_info.channels()
        self.decoder = UPerNetDecoder(chs, fpn_dim=fpn_dim, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        if h != self.native_size or w != self.native_size:
            x_swin = F.interpolate(x, size=(self.native_size, self.native_size), mode="bilinear", align_corners=False)
        else:
            x_swin = x
        feats = self.backbone(x_swin)
        return self.decoder(x, feats)


class DINOv2Reg4DPT(nn.Module):
    """DINOv2 ViT-B/14-Reg4 multi-layer DPT neck fused with a direct RGB stride-2/4 spatial stem."""

    def __init__(
        self,
        encoder_name: str = "vit_base_patch14_reg4_dinov2.lvd142m",
        num_classes: int = 4,
        feat_dim: int = 256,
        img_size: int = 518,
        pretrained: bool = True,
        unfreeze_last_k: int = 8,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            encoder_name,
            pretrained=pretrained,
            img_size=img_size,
            dynamic_img_size=True,
        )
        embed_dim = self.backbone.embed_dim
        self.n_prefix = getattr(self.backbone, "num_prefix_tokens", 5)
        self.patch_size = 14
        self.extract_layers = [2, 5, 8, 11]

        total_blocks = len(self.backbone.blocks)
        for p in self.backbone.parameters():
            p.requires_grad = False
        for i in range(max(0, total_blocks - unfreeze_last_k), total_blocks):
            for p in self.backbone.blocks[i].parameters():
                p.requires_grad = True
        for p in self.backbone.norm.parameters():
            p.requires_grad = True

        self.proj = nn.ModuleList([nn.Conv2d(embed_dim, feat_dim, kernel_size=1) for _ in range(4)])
        self.reassemble = nn.ModuleList([
            nn.ConvTranspose2d(feat_dim, feat_dim, kernel_size=4, stride=4),
            nn.ConvTranspose2d(feat_dim, feat_dim, kernel_size=2, stride=2),
            nn.Identity(),
            nn.Conv2d(feat_dim, feat_dim, kernel_size=3, stride=2, padding=1),
        ])
        self.fuse_convs = nn.ModuleList([ConvBNAct(feat_dim, feat_dim, k=3, p=1) for _ in range(4)])

        self.rgb_s2 = nn.Sequential(
            ConvBNAct(3, 48, k=3, s=2, p=1),
            ConvBNAct(48, 48, k=3, p=1),
        )
        self.rgb_s4 = nn.Sequential(
            ConvBNAct(48, 96, k=3, s=2, p=1),
            ConvBNAct(96, 96, k=3, p=1),
        )
        self.fuse_s4 = ConvBNAct(feat_dim + 96, 160, k=3, p=1)
        self.head_1_2 = nn.Sequential(
            ConvBNAct(160 + 48, 96, k=3, p=1),
            ConvBNAct(96, 64, k=3, p=1),
            nn.Dropout2d(0.1),
            nn.Conv2d(64, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        th, tw = h // self.patch_size, w // self.patch_size
        if h % self.patch_size != 0 or w % self.patch_size != 0:
            nh, nw = max(14, th * 14), max(14, tw * 14)
            x_vit = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        else:
            x_vit = x

        if hasattr(self.backbone, "forward_intermediates"):
            _, layer_maps = self.backbone.forward_intermediates(
                x_vit, indices=self.extract_layers, norm=True, output_fmt="NCHW"
            )
        else:
            layer_maps = []
            handles = []
            for li in self.extract_layers:
                def _hook(_m, _inp, out, store=layer_maps):
                    store.append(out)
                handles.append(self.backbone.blocks[li].register_forward_hook(_hook))
            try:
                _ = self.backbone.forward_features(x_vit)
            finally:
                for hd in handles:
                    hd.remove()
            th_v, tw_v = x_vit.shape[-2] // self.patch_size, x_vit.shape[-1] // self.patch_size
            reshaped = []
            for i, tok in enumerate(layer_maps):
                if i == len(layer_maps) - 1:
                    tok = self.backbone.norm(tok)
                patch_tok = tok[:, self.n_prefix:, :]
                b, _, c = patch_tok.shape
                reshaped.append(patch_tok.transpose(1, 2).reshape(b, c, th_v, tw_v).contiguous())
            layer_maps = reshaped

        p = [self.reassemble[i](self.proj[i](layer_maps[i])) for i in range(4)]
        f = self.fuse_convs[3](p[3])
        for i in (2, 1, 0):
            f = self.fuse_convs[i](p[i] + F.interpolate(f, size=p[i].shape[-2:], mode="bilinear", align_corners=False))

        s2 = self.rgb_s2(x)
        s4 = self.rgb_s4(s2)
        f4 = self.fuse_s4(torch.cat([F.interpolate(f, size=s4.shape[-2:], mode="bilinear", align_corners=False), s4], dim=1))
        logits_half = self.head_1_2(torch.cat([F.interpolate(f4, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        return F.interpolate(logits_half, size=(h, w), mode="bilinear", align_corners=False)


def build_model(arch: str, num_classes: int = 4, pretrained: bool = True, img_size: int = 512) -> nn.Module:
    if arch == "convnext_small":
        return ConvNeXtUPerNet("convnext_small.fb_in22k_ft_in1k_384", num_classes=num_classes, fpn_dim=192, pretrained=pretrained)
    if arch == "convnext_base":
        return ConvNeXtUPerNet("convnext_base.fb_in22k_ft_in1k_384", num_classes=num_classes, fpn_dim=256, pretrained=pretrained)
    if arch == "dinov2_base_dpt":
        return DINOv2Reg4DPT("vit_base_patch14_reg4_dinov2.lvd142m", num_classes=num_classes, feat_dim=256, img_size=img_size, pretrained=pretrained)
    if arch == "swin_base":
        return SwinUPerNet("swin_base_patch4_window12_384.ms_in22k_ft_in1k", num_classes=num_classes, fpn_dim=256, img_size=img_size, pretrained=pretrained)
    raise ValueError(f"Unknown arch: {arch}")
