from sklearn import linear_model
import torch
from torch.optim import Adam
import numpy as np
import os
from datetime import datetime
from measurement import get_operator, get_noise
import numpy as np
from sklearn.linear_model import Lasso

# random seed
torch.manual_seed(0)

# args
args_operator = {
    'name': 'complexdot',
    'measurement_path': './test_measurement2.npy'
}

args_noiser = {
    'name': 'gaussian',
    'sigma': 1.0
}

# measurement
device_str = f"cuda:0" if torch.cuda.is_available() else 'cpu'
device = torch.device(device_str)  
operator = get_operator(device=device, **args_operator)
noiser = get_noise(**args_noiser)

batch_size = 1000
# generate data
data = np.zeros((batch_size, 64, 2))
sparse_length = 10
for i in range(batch_size):
    index = np.random.permutation(64)[:sparse_length]
    data[i-1, index, :] = (np.random.rand(sparse_length, 2) * 0.7 + 0.3) * np.random.choice([-1, 1], (sparse_length, 2))
loader = []
loader.append(torch.tensor(data, dtype=torch.float32))
x = torch.tensor(data, dtype=torch.float32)

# Forward measurement model (Ax + n)
y = operator.forward(x)
y_n = noiser(y)

A = (operator.A)[0]
A1 = np.append(A[:, :, 0], A[:, :, 1], 1)
A2 = np.append(-A[:, :, 1], A[:, :, 0], 1)
A = np.append(A1, A2, 0)

y_n_f = np.transpose(np.append(y_n.cpu()[:, :, 0], y_n.cpu()[:, :, 1], 1))

# model
lasso = Lasso(alpha=1.5)

# train
lasso.fit(A, y_n_f)
x_est = np.reshape(lasso.coef_, [batch_size, 64, 2])
print(np.shape(x_est))

loss = x_est - x.cpu().numpy()
MSE = np.mean(loss**2)
print(MSE)

save_dic = {"input": y_n,
            "label":x.cpu().numpy(),
            "recon":x_est,
            "loss":MSE,
            "recon_loss": 1,
            "recon_loss_noiseless":1,
            }

current_time = datetime.now().strftime('%m-%d/%H:%M')
out_path = os.path.join(f"./results/{current_time}_{args_noiser['sigma']}")
os.makedirs(out_path, exist_ok=True)
np.save(os.path.join(out_path, 'result.npy'), save_dic)