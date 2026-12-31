# Models/BDF/Generator.py
import torch
import torch.nn as nn

class Gen(nn.Module):
    """BDF 位移网络 D_theta(z, t, x)：输入 2+1+2=5 维，输出 2 维位移"""
    def __init__(self, in_dim: int = 5, out_dim: int = 2,
                 hidden_dim: int = 512, n_layers: int = 8):
        super().__init__()
        layers, d = [], in_dim
        for i in range(n_layers):
            out = hidden_dim if i < n_layers - 1 else out_dim
            layers += [nn.Linear(d, out)]
            if i < n_layers - 1:
                layers += [nn.SiLU()]
            d = hidden_dim
        self.net = nn.Sequential(*layers)

    def forward(self, z, t, x):
        return self.net(torch.cat([z, t, x], dim=-1))
