import torch
import torch.nn as nn
import torch.nn.functional as F
from .conv import Conv


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class GSAU(nn.Module):
    def __init__(self, n_feats, drop=0.0, k=2, squeeze_factor=15, attn='GLKA'):
        super().__init__()
        i_feats = n_feats * 2
        self.Conv1 = nn.Conv2d(n_feats, i_feats, 1, 1, 0)
        self.DWConv1 = nn.Conv2d(n_feats, n_feats, 7, 1, 7 // 2, groups=n_feats)
        self.Conv2 = nn.Conv2d(n_feats, n_feats, 1, 1, 0)
        self.norm = LayerNorm(n_feats, data_format='channels_first')
        self.scale = nn.Parameter(torch.zeros((1, n_feats, 1, 1)), requires_grad=True)

    def forward(self, x):
        shortcut = x.clone()
        x = self.Conv1(self.norm(x))
        a, x = torch.chunk(x, 2, dim=1)
        x = x * self.DWConv1(a)
        x = self.Conv2(x)
        return x * self.scale + shortcut


class MSDC(nn.Module):
    def __init__(self, n_feats, scales=(3, 5, 7)):
        super().__init__()
        self.n_feats = n_feats
        self.scales = scales
        self.conv1 = nn.Conv2d(n_feats, n_feats, 1, 1, 0)

        self.convs = nn.ModuleList([
            nn.Conv2d(n_feats, n_feats, scale, 1, scale // 2, groups=n_feats) for scale in self.scales
        ])
        self.scale_weights = nn.Parameter(torch.ones(len(self.scales)))

    def forward(self, x):
        shortcut = x.clone()
        x = self.conv1(x)
        scale_outs = []


        for i, conv in enumerate(self.convs):
            scale_outs.append(conv(x))

        weighted_sum = sum(w * out for w, out in zip(self.scale_weights, scale_outs))

        return weighted_sum + shortcut


class MLKA(nn.Module):
    def __init__(self, n_feats):
        super().__init__()
        self.n_feats = n_feats
        self.norm = LayerNorm(n_feats, data_format='channels_first')
        self.scale = nn.Parameter(torch.zeros((1, n_feats, 1, 1)), requires_grad=True)

        self.LKA7 = nn.Conv2d(n_feats, n_feats, 7, 1, 7 // 2, groups=n_feats)
        self.LKA5 = nn.Conv2d(n_feats, n_feats, 5, 1, 5 // 2, groups=n_feats)
        self.LKA3 = nn.Conv2d(n_feats, n_feats, 3, 1, 3 // 2, groups=n_feats)

    def forward(self, x):
        shortcut = x.clone()
        x = self.norm(x)
        x = self.LKA7(x) + self.LKA5(x) + self.LKA3(x)
        return x * self.scale + shortcut


class AMSC(nn.Module):
    def __init__(self, n_feats):
        super().__init__()
        self.LKA = MLKA(n_feats)
        self.LFE = GSAU(n_feats)
        self.MSDC = MSDC(n_feats)  

    def forward(self, x):
        x = self.LKA(x)
        x = self.LFE(x)
        x = self.MSDC(x)
        return x

class Bottleneck(nn.Module):
 

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
      
        super().__init__()
        c_ = int(c2 * e)  
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv1_ = AMSC(c_)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
     
        return x + self.cv2(self.cv1_(self.cv1(x))) if self.add else self.cv2(self.cv1_(self.cv1(x)))

class C2f_AMSC(nn.Module):
   

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
       
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))


    def forward(self, x):
       
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        
        y = self.cv1(x).split((self.c, self.c), 1)
        y = [y[0], y[1]]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

