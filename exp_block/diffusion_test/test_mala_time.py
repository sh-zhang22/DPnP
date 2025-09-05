import torch 
import time 

torch.manual_seed(42)  # Fixing the random seed for reproducibility

device = torch.device("cuda")
A  = torch.randn([1,40,64,2]).to(device)
y = torch.randn([1,40,2]).to(device)
x = torch.randn([1,64,2]).to(device)
A_complex = torch.view_as_complex(A)
x_complex = torch.view_as_complex(x).unsqueeze(2)
start = time.time()
#x = x.cpu()
#data_complex = torch.view_as_complex(x).unsqueeze(2)
for _ in range(200):
    x_complex.requires_grad_(True)
    result = torch.matmul(A_complex, x_complex)
    print(result.shape)
    #result = torch.view_as_real(result)
    difference = -torch.view_as_complex(y).unsqueeze(2) + result
    print(difference.shape)
    sq_norm_grad = 2*torch.matmul(A_complex.conj().transpose(1, 2), difference)
    x_complex = x_complex - sq_norm_grad*0.001
    x_complex.detach_()
x_complex = x_complex.to(device)
print(time.time() - start)