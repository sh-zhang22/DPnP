
'''This module handles task-dependent operations (A) and noises (n) to simulate a measurement y=Ax+n.'''

from abc import ABC, abstractmethod
from functools import partial
import yaml
from torch.nn import functional as F
from torchvision import torch
import numpy as np



# =================
# Operation classes
# =================

__OPERATOR__ = {}

def register_operator(name: str):
    def wrapper(cls):
        if __OPERATOR__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __OPERATOR__[name] = cls
        return cls
    return wrapper


def get_operator(name: str, **kwargs):
    if __OPERATOR__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __OPERATOR__[name](**kwargs)


class LinearOperator(ABC):
    @abstractmethod
    def forward(self, data, **kwargs):
        # calculate A * X
        pass

    @abstractmethod
    def transpose(self, data, **kwargs):
        # calculate A^T * X
        pass
    
    def ortho_project(self, data, **kwargs):
        # calculate (I - A^T * A)X
        return data - self.transpose(self.forward(data, **kwargs), **kwargs)

    def project(self, data, measurement, **kwargs):
        # calculate (I - A^T * A)Y - AX
        return self.ortho_project(measurement, **kwargs) - self.forward(data, **kwargs)

@register_operator(name = 'complexdot')
class ComplexdotOperator(LinearOperator):
    def __init__(self, device, measurement_path):
        self.device = device 
        A = np.load(measurement_path)
        A = torch.tensor(A,dtype = torch.float32)
        if A.dtype == torch.float32:
            self.A_complex = torch.view_as_complex(A) 
        else:
            self.A_complex = A 
        self.A_complex = self.A_complex.to(self.device)
        self.A = A
    
    def forward(self, data, **kwargs):
        data_complex = torch.view_as_complex(data).to(self.device)
        result = torch.matmul(self.A_complex, data_complex.unsqueeze(2)).squeeze(2)
        
        return  torch.view_as_real(result).to(self.device)
    
    def transpose(self, data, **kwargs):
        return None
    

# @register_operator(name = 'complexdot')
# class ComplexdotOperator(LinearOperator):
#     def __init__(self, device, measurement_path):
#         self.device = device 
#         A = np.load(measurement_path)
#         A = torch.tensor(A,dtype = torch.float32)
#         self.A = A.to(self.device)
    
#     def forward(self, data, **kwargs):
#         #data_complex = torch.view_as_complex(data)
#         #result = torch.matmul(self.A_complex, data_complex.unsqueeze(2)).squeeze(2)
#         result_real = torch.matmul(self.A[...,0], data.unsqueeze(2)[...,0]).squeeze(2) \
#                 - torch.matmul(self.A[...,1], data.unsqueeze(2)[...,1]).squeeze(2) 
#         result_ima = torch.matmul(self.A[...,0], data.unsqueeze(2)[...,1]).squeeze(2) \
#                 + torch.matmul(self.A[...,1], data.unsqueeze(2)[...,1]).squeeze(2) 
#         result = torch.cat((result_real.unsqueeze(-1), result_ima.unsqueeze(-1)), dim=-1)
#         return  result
    
#     def transpose(self, data, **kwargs):
#         return None


@register_operator(name='noise')
class DenoiseOperator(LinearOperator):
    def __init__(self, device):
        self.device = device
    
    def forward(self, data):
        return data

    def transpose(self, data):
        return data
    
    def ortho_project(self, data):
        return data

    def project(self, data):
        return data


class NonLinearOperator(ABC):
    @abstractmethod
    def forward(self, data, **kwargs):
        pass

    def project(self, data, measurement, **kwargs):
        return data + measurement - self.forward(data) 

    

    


@register_operator(name='quantization')
class QuantizationOperator(NonLinearOperator):
    def __init__(self, dither_name, intensity, **kwargs):
        # TODO: support multiple trials
        # TODO: support other dithering distribution
        self.dither = dither_name
        if not (dither_name == 'logit'):
            raise NotImplementedError(f"Dithering {dither_name} unsupported")
        self.intensity = intensity
        
    def forward(self, data, **kwargs):
        random = torch.rand_like(data)
        p = 1 / (1 + torch.exp(-data / self.intensity))
        return 2.0 * (random < p) - 1.0

# =============
# Noise classes
# =============


__NOISE__ = {}

def register_noise(name: str):
    def wrapper(cls):
        if __NOISE__.get(name, None):
            raise NameError(f"Name {name} is already defined!")
        __NOISE__[name] = cls
        return cls
    return wrapper

def get_noise(name: str, **kwargs):
    if __NOISE__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    noiser = __NOISE__[name](**kwargs)
    noiser.__name__ = name
    return noiser

class Noise(ABC):
    def __call__(self, data):
        return self.forward(data)
    
    @abstractmethod
    def forward(self, data):
        pass

@register_noise(name='clean')
class Clean(Noise):
    def forward(self, data):
        return data

@register_noise(name='gaussian')
class GaussianNoise(Noise):
    def __init__(self, sigma):
        self.sigma = sigma
    
    def forward(self, data):
        return data + torch.randn_like(data, device=data.device) * self.sigma


@register_noise(name='poisson')
class PoissonNoise(Noise):
    def __init__(self, rate):
        self.rate = rate

    def forward(self, data):
        '''
        Follow skimage.util.random_noise.
        '''

        # TODO: set one version of poisson
       
        # version 3 (stack-overflow)
        import numpy as np
        data = (data + 1.0) / 2.0
        data = data.clamp(0, 1)
        device = data.device
        data = data.detach().cpu()
        data = torch.from_numpy(np.random.poisson(data * 255.0 * self.rate) / 255.0 / self.rate)
        data = data * 2.0 - 1.0
        data = data.clamp(-1, 1)
        return data.to(device)