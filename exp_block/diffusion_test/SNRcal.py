import numpy as np
import torch
from measurement import get_operator

sparsity = 4
sigma = 2.0

data = np.load(f"./data_block_2_3_sparse_64_{sparsity}.npy")
args_operator = {
    'name': 'complexdot',
    'measurement_path': './test_measurement2.npy'
}
device_str = f"cuda:0" if torch.cuda.is_available() else 'cpu'
device = torch.device(device_str)  
operator = get_operator(device=device, **args_operator)

loader = []
loader.append(torch.tensor(data, dtype=torch.float32))
x = torch.tensor(data, dtype=torch.float32)
y = operator.forward(x)

print(10*torch.log10((torch.mean(torch.abs(y)**2) / sigma**2)))