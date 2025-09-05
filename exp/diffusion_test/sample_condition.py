from functools import partial
import os
import argparse
import yaml
import shutil
import numpy as np


import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
#import torchvision.transforms as transforms
#import matplotlib.pyplot as plt

#import lpips
#from skimage.metrics import peak_signal_noise_ratio

from condition_method import get_conditioning_method
from measurement import get_noise, get_operator
#from unet import create_model
from gaussian_diffusion import create_sampler
from model import DiT
from model import DiT_1d_mid

import logging


from datetime import datetime


def load_yaml(file_path: str) -> dict:
    with open(file_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config


def get_logger():
    logger = logging.getLogger(name='DPS')
    logger.setLevel(logging.INFO)
    
    formatter = logging.Formatter("%(asctime)s [%(name)s] >> %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    
    return logger

def main():
    parser = argparse.ArgumentParser()
    #parser.add_argument('--model_config', type=str)
    parser.add_argument('--diffusion_config', type=str, default='./config/diffusion_config_pnp.yaml')
    parser.add_argument('--task_config', type=str, default='./config/complexdot_config_pnp.yaml')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--save_dir', type=str, default='./results')
    args = parser.parse_args()
    
    # logger
    logger = get_logger()
    
    # Device setting
    device_str = f"cuda:{args.gpu}" if torch.cuda.is_available() else 'cpu'
    logger.info(f"Device set to {device_str}.")
    device = torch.device(device_str)  
    
    # Load configurations
    #model_config = load_yaml(args.model_config)
    diffusion_config = load_yaml(args.diffusion_config)
    task_config = load_yaml(args.task_config)
   
    #assert model_config['learn_sigma'] == diffusion_config['learn_sigma'], \
    #"learn_sigma must be the same for model and diffusion configuartion."
    
    # Load model
    if(diffusion_config['model'] == '1d_mid'):
        model = DiT_1d_mid()
    else:
        model = DiT()
    
    checkpoint = torch.load(diffusion_config['check_point'])
    #checkpoint = torch.load("/home/lyh/diffusion_test/ddpm-sparse/0914_8_10/999.pt")
    #checkpoint = torch.load("/home/lyh/diffusion_test/ddpm-sparse/0908_test/999.pt")
    model.load_state_dict(checkpoint["model"])

    #model.half()
    
    model = model.to(device)
    model.eval()

    #loss_fn_vgg = lpips.LPIPS(net='vgg').to(device)

    # Prepare Operator and noise
    measure_config = task_config['measurement']
    operator = get_operator(device=device, **measure_config['operator'])
    #operator = get_operator(device=torch.device("cpu"), **measure_config['operator'])
    noiser = get_noise(**measure_config['noise'])
    logger.info(f"Operation: {measure_config['operator']['name']} / Noise: {measure_config['noise']['name']}")

    # Prepare conditioning method
    cond_config = task_config['conditioning']
    cond_method = get_conditioning_method(cond_config['method'], operator, noiser, **cond_config['params'])
    measurement_cond_fn = cond_method.conditioning
    use_warm_start = 'initializer' in cond_config
    if use_warm_start:
        initializer = cond_config['initializer']
        default_cond_method = get_conditioning_method(
            initializer['method'], operator, noiser, **initializer['params'])
    else:
        default_cond_method = cond_method
    default_cond_fn = default_cond_method.conditioning
    logger.info(f"Conditioning method : {task_config['conditioning']['method']}")
    logger.info(f"Diffusion solver : {diffusion_config['sampler']}")

    np.random.seed(diffusion_config['seed'])
    import random
    random.seed(diffusion_config['seed'])
    torch.cuda.manual_seed(diffusion_config['seed'])
    torch.manual_seed(diffusion_config['seed'])
    torch.cuda.manual_seed_all(diffusion_config['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if 'nonunique_color' in cond_config:
        adjust_color = cond_config['nonunique_color']
    else:
        adjust_color = False

    # Load diffusion sampler
    print(use_warm_start)
    sampler = create_sampler(adjust_color=adjust_color, warm_start=use_warm_start, **diffusion_config) 
    sample_fn = partial(sampler.p_sample_loop, model=model, measurement_cond_fn=measurement_cond_fn,
                        **diffusion_config.get('params', {}))
   
    # Working directory
    current_time = datetime.now().strftime('%m-%d/%H:%M')
    out_path = os.path.join(args.save_dir, f"{current_time}_{cond_config['method']}_{diffusion_config['sparsity']}_{measure_config['noise']['sigma']}")
    os.makedirs(out_path, exist_ok=True)
    for img_dir in ['input', 'recon', 'progress', 'label']:
         os.makedirs(os.path.join(out_path, img_dir), exist_ok=True)

    # Prepare dataloader
    #data_config = task_config['data']
     # Do not change this value. Larger batch size is not available for particle size > 1.
    # transform = transforms.Compose([transforms.ToTensor(),
    #                                 transforms.CenterCrop((256, 256)),
    #                                 transforms.Resize((256, 256)),
    #                                 transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]) # Preprocessing shared by FFHQ and ImageNet.
    #dataset = get_dataset(**data_config, transforms=transform)
    #loader = get_dataloader(dataset, batch_size=batch_size, num_workers=0, train=False)

    #if 'init_config' in data_config:
    #    initializer = get_dataloader(
    #        get_dataset(**data_config['init_config'], transforms=transform),
    #        batch_size=batch_size, num_workers=0, train=False
    #    )
    #    initializer = iter(initializer)

    #start_at = data_config.get('start_at', 0)

    # (Exception) In case of inpainting, we need to generate a mask 
    # if measure_config['operator']['name'] == 'inpainting':
    #     mask_gen = mask_generator(
    #        **measure_config['mask_opt']
    #     )

    batch_size = 1000


    #generate data
    data = np.zeros((batch_size, 64, 2))
    sparse_length =  diffusion_config['sparsity']
    for i in range(batch_size):
        index = np.random.permutation(64)[:sparse_length]    
        data[i-1, index, :] = (np.random.rand(sparse_length, 2) * 0.7 + 0.3) * np.random.choice([-1, 1], (sparse_length, 2))
    loader = []
    loader.append(torch.tensor(data, dtype=torch.float32))


    #shutil.copy(args.model_config, out_path)
    shutil.copy(args.diffusion_config, out_path)
    shutil.copy(args.task_config, out_path)
    
        
    # Do Inference
    for i, ref_img in enumerate(loader):
        logger.info(f"Inference for image {i}")
        #fname = str(i).zfill(5) + diffusion_config['sampler'] + '.png'
        ref_img = ref_img.to(device)

        # Forward measurement model (Ax + n)
        y = operator.forward(ref_img)
        y_n = noiser(y)
        
        x_start = torch.randn(ref_img.shape, device=device).requires_grad_()

        sample = sample_fn(
            x_start=x_start, 
            measurement=y_n, 
            default_cond_fn=default_cond_fn, 
            record=False, 
            save_root=out_path,
        )

        sample.detach()
        y_recon = operator.forward(sample)

        loss = np.mean((ref_img.detach().cpu().numpy() - sample.detach().cpu().numpy())**2)*128
        
        
        tst = y_recon.detach().cpu().numpy()
        np.save('./tst.npy', tst[0])
        
        
        recon_loss = np.mean((y_recon.detach().cpu().numpy()- y_n.cpu().detach().numpy())**2)
        recon_loss2 = np.mean((y_recon.detach().cpu().numpy()- y.cpu().detach().numpy())**2)

        save_dic = {"input": y_n.cpu().numpy(),
                    "label":ref_img.cpu().numpy(),
                    "recon":sample.cpu().numpy(),
                    "loss":loss,
                    "recon_loss": recon_loss,
                    "recon_loss_noiseless":recon_loss2,
                    }

        np.save(os.path.join(out_path, 'result.npy'), save_dic)
        np.save(os.path.join(out_path, 'label.npy'), ref_img.cpu().numpy())
        np.save(os.path.join(out_path, 'recon.npy'), sample.cpu().numpy())

        print('Reconstruction MSE: ', loss)
        print('forward loss: ',recon_loss)




if __name__ == '__main__':
    main()