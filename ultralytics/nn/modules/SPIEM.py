import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn

import torch
import torch.nn as nn
from .conv import Conv




class SPIEM(nn.Module):
    def __init__(self, in_channels, out_channels, init_scale=1e-2):

        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.weight_avg = nn.Parameter(
            init_scale * torch.ones(in_channels, 1, 1),
            requires_grad=True
        )
        self.weight_max = nn.Parameter(
            init_scale * torch.ones(in_channels, 1, 1),
            requires_grad=True
        )

        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.down = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1)  # 下采样

    def forward(self, x):

        B, C, H_in, W_in = x.shape
        h, w = H_in // 2, W_in // 2  

        aap_feat = F.adaptive_avg_pool2d(x, (h, w)) 

        weight_avg = F.interpolate(
            self.weight_avg.unsqueeze(0),  # [1, C, 1, 1]
            size=(h, w),
            mode='bilinear',  
            align_corners=False
        ).squeeze(0)  
        
        weighted_avg = aap_feat * weight_avg.unsqueeze(0)  # [B, C, h, w]

        amp_feat = F.adaptive_max_pool2d(x, (h, w))  
        
        weight_max = F.interpolate(
            self.weight_max.unsqueeze(0),  # [1, C, 1, 1]
            size=(h, w),
            mode='bilinear',
            align_corners=False
        ).squeeze(0)  # [C, h, w]
        
        weighted_max = amp_feat * weight_max.unsqueeze(0)  # [B, C, h, w]

        return self.conv1x1(fused)  # [B, C_out, h, w]





class CoordInteraction(nn.Module):
    def __init__(self, in_channels, out_channels, reduction=32):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        
        mid_channels = max(8, in_channels // reduction)
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, 1)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.Hardswish()
        
        self.conv_h = nn.Conv2d(mid_channels, out_channels, 1)
        self.conv_w = nn.Conv2d(mid_channels, out_channels, 1)
        
    def forward(self, x):
        identity = x
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        h, w = torch.split(y, [x_h.size(2), x_w.size(2)], dim=2)
        w = w.permute(0, 1, 3, 2)

        att_h = torch.sigmoid(self.conv_h(h))
        att_w = torch.sigmoid(self.conv_w(w))
        
        return identity * att_h * att_w
 

class ChannelInteraction(nn.Module):
    def __init__(self, in_channels):
        super(ChannelInteraction, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # GAP
        self.global_max_pool = nn.AdaptiveMaxPool2d(1)  # GMP

        self.fc1 = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1, bias=False)  

        self.fc2 = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)  

        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        gap = self.global_avg_pool(x)  # [B, C, 1, 1]
        gmp = self.global_max_pool(x)  # [B, C, 1, 1]

        gap_fc1 = self.relu(self.fc1(gap)) 
        gmp_fc1 = self.relu(self.fc1(gmp))

        fusion = torch.cat([gap_fc1, gmp_fc1], dim=1) 
        attention = self.sigmoid(self.fc2(fusion))

        return x * attention + x 



class SpatialInteraction(nn.Module):
    def __init__(self, in_channels, dilation=2):
        super(SpatialInteraction, self).__init__()
        self.local_conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False)

        self.dilated_conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=dilation, dilation=dilation,
                                      groups=in_channels, bias=False)

    def forward(self, x):
        local_feat = self.local_conv(x)
        non_local_feat = self.dilated_conv(x)
        return local_feat + non_local_feat S


class TIFM(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(TIFM, self).__init__()
        self.channel_interaction = ChannelInteraction(in_channels)
        self.spatial_interaction = SpatialInteraction(in_channels)
        self.fusion_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)  
        self.coord_interaction = CoordInteraction(in_channels,in_channels)
    def forward(self, x):
        F_channel = self.channel_interaction(x)
        F_spatial = self.spatial_interaction(x)
        F_coord = self.coord_interaction(x)
        return self.fusion_conv(F_channel + F_spatial + F_coord)  






 




