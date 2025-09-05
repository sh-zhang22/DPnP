import torch
import os
import numpy as np
import tensorboardX
from typing import List, Optional, Tuple, Union

#from diffusers import DDPMPipeline
from diffusers.utils import make_image_grid
from tqdm.auto import tqdm
from pathlib import Path
from diffusers import UNet1DModel
from dataclasses import dataclass
from diffusers import DDPMScheduler, DDIMScheduler
from diffusers.optimization import get_cosine_schedule_with_warmup
import torch.nn.functional as F
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils.torch_utils import randn_tensor
from torch.utils.data import Dataset
import torch.nn as nn
from model import DiT


@dataclass
class TrainingConfig:
    sample_length = 64
    num_train_timesteps = 1000
    sample_size = 64
    train_batch_size = 128
    eval_batch_size = 5
    num_epochs = 1000
    gradient_accumulation_steps = 1
    learning_rate = 5e-4
    lr_warmup_steps = 500
    save_image_epochs = 100
    save_model_epochs = 200
    mixed_precision = "no"
    output_dir = "ddpm-sparse/1005"
    push_to_hub = False
    overwrite_output_dir = True
    seed = 3
    #dataset_name = 'data_sparse_64_0.npy'
    dataset_name = 'data_block_sparse_64_8_10.npy'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class  DDPM1DPipeline(DiffusionPipeline):
    model_cpu_offload_seq = "unet"

    def __init__(self, unet, scheduler):
        super().__init__()
        self.register_modules(unet=unet, scheduler=scheduler)

    @torch.no_grad()
    def __call__(
        self,
        batch_size: int = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        num_inference_steps: int = 1000,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
    ):
        r"""
        The call function to the pipeline for generation.

        Args:
            batch_size (`int`, *optional*, defaults to 1):
                The number of images to generate.
            generator (`torch.Generator`, *optional*):
                A [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make
                generation deterministic.
            num_inference_steps (`int`, *optional*, defaults to 1000):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generated image. Choose between `PIL.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.ImagePipelineOutput`] instead of a plain tuple.

        Example:

        ```py
        >>> from diffusers import DDPMPipeline

        >>> # load model and scheduler
        >>> pipe = DDPMPipeline.from_pretrained("google/ddpm-cat-256")

        >>> # run pipeline in inference (sample random noise and denoise)
        >>> image = pipe().images[0]

        >>> # save image
        >>> image.save("ddpm_generated_image.png")
        ```

        Returns:
            [`~pipelines.ImagePipelineOutput`] or `tuple`:
                If `return_dict` is `True`, [`~pipelines.ImagePipelineOutput`] is returned, otherwise a `tuple` is
                returned where the first element is a list with the generated images
        """
        # Sample gaussian noise to begin loop
        
        #image_shape = (batch_size, self.unet.config.in_channels, self.unet.config.sample_size)
        image_shape = (batch_size, 64, 2)

        
        image = randn_tensor(image_shape, generator=generator, device=torch.device("cuda"))

        # set step values
        self.scheduler.set_timesteps(num_inference_steps)

        for t in self.progress_bar(self.scheduler.timesteps):
            # 1. predict noise model_output
            #model_output = self.unet(image, t)[0]
            model_output = self.unet(image, (t*torch.ones((batch_size))).to(torch.device("cuda")))

            # 2. compute previous image: x_t -> x_t-1
            image = self.scheduler.step(model_output, t, image, generator=generator).prev_sample

        return image.cpu().numpy()


def evaluate(config, epoch, pipeline):
    # Sample some images from random noise (this is the backward diffusion process).
    # The default pipeline output type is `List[PIL.Image]`
    sample = pipeline(num_inference_steps = 50,
        batch_size=config.eval_batch_size,
        generator=torch.Generator(device='cpu').manual_seed(config.seed), # Use a separate torch generator to avoid rewinding the random state of the main training loop
    )
    # Save the images
    test_dir = os.path.join(config.output_dir, "samples")
    os.makedirs(test_dir, exist_ok=True)
    # Convert images to numpy array
    
    np.save(f"{test_dir}/samples_epoch_tst0.npy", sample)
    return sample







if __name__ == "__main__":

    config = TrainingConfig()
    model = DiT().to(config.device)
    #checkpoint = torch.load("/home/lyh/diffusion_test/ddpm-sparse/0914_8_10/999.pt")
    checkpoint = torch.load("/home/shzhang/diffusion_test/ddpm-sparse/0908_test/999.pt")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    noise_scheduler = DDIMScheduler(beta_start=0.0001, beta_end=0.04, beta_schedule="linear")
    

    pipeline = DDPM1DPipeline(model, scheduler=noise_scheduler)
    epoch = None 

    result = evaluate(config, epoch, pipeline)
    print(result)
    locations = []

    for batch_index in range(result.shape[0]):
        for i in range(result.shape[1]):
            if np.linalg.norm(result[batch_index, i]) > 0.001:
                locations.append((batch_index, i))
    print("Locations with norm greater than 0.01:", locations)


    location_counts = {}
    for batch_index, i in locations:
        if batch_index not in location_counts:
            location_counts[batch_index] = 0
        location_counts[batch_index] += 1

    print("Count of locations per batch size:", location_counts)

    

    


            
            


