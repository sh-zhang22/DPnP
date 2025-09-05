import numpy as np
import matplotlib.pyplot as plt
import torch
from measurement import get_operator, get_noise

seed = 242410
np.random.seed(seed)
import random
random.seed(seed)
torch.cuda.manual_seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# parameters
sparsity = 4

args_operator = {
    'name': 'complexdot',
    'measurement_path': './test_measurement2.npy'
}

args_noiser = {
    'name': 'gaussian',
    'sigma': 2.0
}

batch_size = 1000
# generate data
data = np.load(f"../diffusion_test/data_block_4_5_sparse_64_{sparsity}.npy")
sparse_length = sparsity
'''
for i in range(batch_size):
    index = np.random.permutation(64)[:sparse_length]
    data[i-1, index, :] = (np.random.rand(sparse_length, 2) * 0.7 + 0.3) * np.random.choice([-1, 1], (sparse_length, 2))
'''
loader = []
loader.append(torch.tensor(data, dtype=torch.float32))
x = torch.tensor(data, dtype=torch.float32)

# measurement
device_str = f"cuda:0" if torch.cuda.is_available() else 'cpu'
device = torch.device(device_str)  
operator = get_operator(device=device, **args_operator)
noiser = get_noise(**args_noiser)

# Forward measurement model (Ax + n)
y = operator.forward(x)
y_n = noiser(y)

# SBL for complex
def complex_sparse_bayesian_learning(A, y, max_iter=100, tol=1e-8):

    A = torch.view_as_complex(A) # 1*40*64
    y = torch.view_as_complex(y).unsqueeze(2) # 1000*40*1

    M, N = A[0].shape
    alpha = torch.ones(batch_size, N, device=device)  # 超参数保持实数 1000*64
    sigma_sq = torch.ones(batch_size, device=device) # 1000
    
    # 添加正则化项
    epsilon = 1e-6 * torch.eye(N, device=device).unsqueeze(0).repeat(batch_size, 1, 1)  # 正则化项
    
    for _ in range(max_iter):
        Sigma = torch.linalg.inv( (A[0].H @ A[0]).unsqueeze(0).repeat(batch_size, 1, 1)/sigma_sq.view(batch_size, 1, 1) + torch.diag_embed(alpha) + epsilon) # 1000*64*64
        tmp = torch.matmul(A[0].H.unsqueeze(0), y) # 1000*64*1
        tmp = torch.matmul(Sigma, tmp) # 1000*64*1
        mu = tmp / sigma_sq.view(batch_size, 1, 1) # 1000*64*1
        

        gamma = 1 - alpha * torch.diagonal(Sigma, dim1=-2, dim2=-1).real  # 实数 1000*64
        # alpha_new = gamma / (torch.norm(mu.squeeze(-1), p=2, dim=1)**2).unsqueeze(-1)  # 模值平方 1000*64
        mu_abs_sq = torch.abs(mu.squeeze(-1)) ** 2 + 1e-8 # 此处修改，防止除0错误
        alpha_new = gamma / mu_abs_sq

        residual = y - torch.matmul(A, mu)
        sigma_sq_new = (torch.norm(residual.squeeze(-1), p=2, dim=1)**2 + sigma_sq * torch.sum(gamma, 1)) / M
        print(torch.mean(torch.abs(residual)))
        if torch.max(torch.linalg.norm(alpha_new - alpha, dim=1)) < tol:
            break
        
        alpha = alpha_new
        sigma_sq = sigma_sq_new
    
    return mu.squeeze(-1)

A = np.load('./test_measurement2.npy')
A = torch.tensor(A,dtype = torch.float32,device=device)

x_hat = torch.view_as_real(complex_sparse_bayesian_learning(A, y_n))


mse = np.mean((x.detach().cpu().numpy() - x_hat.detach().cpu().numpy())**2)*128
print(mse)