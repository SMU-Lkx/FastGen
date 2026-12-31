import torch
from piq import brisque, gmsd
print(brisque(torch.rand(2, 3, 256, 256), data_range=1.0, reduction='none'))
print(gmsd(torch.rand(2, 3, 256, 256), torch.rand(2, 3, 256, 256), data_range=1.0, reduction='none'))