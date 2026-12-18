import os

import torch

# Shared servers: PyTorch grabs every core by default and stalls when the CPU is busy.
torch.set_num_threads(min(8, os.cpu_count() or 1))
