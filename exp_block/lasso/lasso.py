import torch
from torch.optim import Adam
import numpy as np
import os
from datetime import datetime
from measurement import get_operator, get_noise
from sklearn import linear_model

# random seed
torch.manual_seed(0)

# args
args_operator = {
    'name': 'complexdot',
    'measurement_path': './test_measurement2.npy'
}

args_noiser = {
    'name': 'gaussian',
    'sigma': 2.0
}

sparsity = 4
seed = 242410

np.random.seed(seed)
import random
random.seed(seed)
torch.cuda.manual_seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# measurement
device_str = f"cuda:0" if torch.cuda.is_available() else 'cpu'
device = torch.device(device_str)  
operator = get_operator(device=device, **args_operator)
noiser = get_noise(**args_noiser)

batch_size = 1000
# generate data
# data = np.zeros((batch_size, 64, 2))
# sparse_length = sparsity
# for i in range(batch_size):
#     index = np.random.permutation(64)[:sparse_length]
#     data[i-1, index, :] = (np.random.rand(sparse_length, 2) * 0.7 + 0.3) * np.random.choice([-1, 1], (sparse_length, 2))

data = np.load(f"../diffusion_test/data_block_4_5_sparse_64_{sparsity}.npy")
# data = np.zeros([1000, 64, 2])

loader = []
loader.append(torch.tensor(data, dtype=torch.float32))
x = torch.tensor(data, dtype=torch.float32)


# Forward measurement model (Ax + n)
y = operator.forward(x)
y_n = noiser(y)

# 定义Lasso回归的优化问题
# 我们使用Adam优化器，并自定义闭环来实现L1正则化

def lasso_objective(x_est, operator, y_n, lambda1):
    y_est = operator.forward(x_est)
    diff = y_est - y_n
    # 数据拟合项
    fit_term = (1 / (2 * 40)) * torch.sum(diff**2)
    # L1正则化项
    reg_term = lambda1 * torch.sum(torch.sqrt(x_est[:, :, 0]**2 + x_est[:, :, 1]**2))
    return fit_term + reg_term


x_est = torch.tensor(torch.randn(batch_size, 64, 2), requires_grad=True)

optimizer = Adam([x_est], lr=0.01)

# parameter
lambda1 = 0.26
# lambda1 = 0.26 is best when sigma = 1.0
# train
epochs = 1000
for epoch in range(epochs):
    optimizer.zero_grad()
    loss = lasso_objective(x_est, operator, y_n, lambda1)
    loss.backward()
    optimizer.step()
    
    if epoch % 100 == 0:
        print(f'Epoch {epoch}, Loss: {loss.item()}')

# result
with torch.no_grad():
    estimated_x = x_est.clone().detach()

# print
loss = np.mean((x.detach().cpu().numpy() - estimated_x.numpy())**2)*128

save_dic = {"input": y_n.cpu().numpy(),
            "label":x.cpu().numpy(),
            "recon":estimated_x.numpy(),
            "loss":loss,
            "recon_loss": 1,
            "recon_loss_noiseless":1,
            }

current_time = datetime.now().strftime('%m-%d/%H:%M')
out_path = os.path.join(f"./results/{current_time}_{args_noiser['sigma']}_{sparsity}")
os.makedirs(out_path, exist_ok=True)
np.save(os.path.join(out_path, 'result.npy'), save_dic)
np.save(os.path.join(out_path, 'label.npy'), x.cpu().numpy())
np.save(os.path.join(out_path, 'recon.npy'), estimated_x.numpy())

print(loss)
th = 0.1
# print('FPR: ',np.sum(np.sqrt(estimated_x.numpy()[:, :, 0]**2+estimated_x.numpy()[:, :, 1]**2) > th)/1000/64)