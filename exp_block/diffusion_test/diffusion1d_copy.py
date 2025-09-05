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
from diffusers import DDPMScheduler
from diffusers.optimization import get_cosine_schedule_with_warmup
import torch.nn.functional as F
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils.torch_utils import randn_tensor
from torch.utils.data import Dataset
import torch.nn as nn
from model import DiT
from model import DiT_1d_mid




from dataset import sparse_dataset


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
    output_dir = "ddpm-sparse/0329_block_4_5_mid_3_5"
    push_to_hub = False
    overwrite_output_dir = True
    seed = 0
    #dataset_name = 'data_sparse_64_0.npy'
    dataset_name = None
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




def train_loop(config, model, noise_scheduler, optimizer, train_dataloader, lr_scheduler):

    # Now you train the model
    writer = tensorboardX.SummaryWriter(log_dir=os.path.join(config.output_dir, "logs"))
    global_step = 0
    for epoch in range(config.num_epochs):
        progress_bar = tqdm(total=len(train_dataloader))
        progress_bar.set_description(f"Epoch {epoch}")
        loss_record = 0

        for step, batch in enumerate(train_dataloader):
            
            # Sample noise to add to the images
            noise = torch.randn(batch.shape, device=batch.device)
            bs = batch.shape[0]
            

            # Sample a random timestep for each image
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (bs,), device=batch.device,
                dtype=torch.int64
            )

            # Add noise to the clean images according to the noise magnitude at each timestep
            # (this is the forward diffusion process)
            noisy_images = noise_scheduler.add_noise(batch, noise, timesteps)
            #print(noisy_images.shape)

            
            noise_pred = model(noisy_images, timesteps)
            #print(noise_pred)
            loss = F.mse_loss(noise_pred, noise)
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            if step == 0:
                loss_record = loss.detach().item()
            else:
                loss_record = loss_record*0.95 + 0.05 * loss.detach().item()

            
            progress_bar.update(1)
            logs = {"loss": loss_record, "lr": lr_scheduler.get_last_lr()[0], "step": global_step}
            progress_bar.set_postfix(**logs)
            global_step += 1
        
        avg_loss = logs['loss']  # This will be the loss from the last batch
        writer.add_scalar('train/epoch_loss', avg_loss, epoch)

        # After each epoch you optionally sample some demo images with evaluate() and save the model

        if (epoch + 1) % config.save_image_epochs == 0 or epoch == config.num_epochs - 1:
            model.eval()
            pipeline = DDPM1DPipeline(model, scheduler=noise_scheduler)
            evaluate(config, epoch, pipeline)
            model.train()

        if (epoch + 1) % config.save_model_epochs == 0 or epoch == config.num_epochs - 1:
            #pipeline.save_pretrained(config.output_dir)
            checkpoint = {
                        "model": model.state_dict(),
                        "opt": optimizer.state_dict(),
                    }
            checkpoint_path = f"{config.output_dir}/{epoch}.pt"
            torch.save(checkpoint, checkpoint_path)
            #logger.info(f"Saved checkpoint to {checkpoint_path}")
    
    writer.close()


def evaluate(config, epoch, pipeline):
    # Sample some images from random noise (this is the backward diffusion process).
    # The default pipeline output type is `List[PIL.Image]`
    sample = pipeline(num_inference_steps = 1000,
        batch_size=config.eval_batch_size,
        generator=torch.Generator(device='cpu').manual_seed(config.seed), # Use a separate torch generator to avoid rewinding the random state of the main training loop
    )
        


    # Save the images
    test_dir = os.path.join(config.output_dir, "samples")
    os.makedirs(test_dir, exist_ok=True)
    # Convert images to numpy array
    
    np.save(f"{test_dir}/samples_epoch_{epoch:04d}.npy", sample)

class dataseta(Dataset):
    def __init__(self) -> None:
        super().__init__()
        self.data = torch.cat((torch.ones([1000,2,64],dtype =torch.float)*0.5,torch.ones([1000,2,64],dtype =torch.float)*0.5),dim = 0)
        
        #self.data = torch.cat((torch.zeros([1000,2,64],dtype =torch.float),torch.ones([1000,2,64],dtype =torch.float)),dim = 0)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        # 获取序列
        sequence = self.data[index]
        # 转化为tensor并转换为float类型
        sequence = torch.tensor(sequence, dtype=torch.float).to(self.device)
        # 返回
        return sequence

class unet(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Conv1d(2,2,1)

    def forward(self,x,timestep,return_dict=False):
        return(self.linear(x),)
        
        


if __name__ == "__main__":

    config = TrainingConfig()
    config.dataset_name = './train_data/data_block_4_5_sparse_64_3_5.npy'
    
    #dataset = dataseta()
    dataset = sparse_dataset(config.dataset_name)
    train_dataloader = torch.utils.data.DataLoader(dataset, batch_size=config.train_batch_size, shuffle=True)

    #model1 = unet().to(config.device)

    # model = UNet1DModel(
    #     sample_size=config.sample_length,
    #     in_channels=2,
    #     out_channels=2,
    #     layers_per_block=2,
    #     block_out_channels=(128,256),
    #     down_block_types=(
    #         "DownBlock1D",
    #         "AttnDownBlock1D",
    #     ),
    #     up_block_types=(
    #         "AttnUpBlock1D",
    #         "UpBlock1D",
    #     ),
    #     mid_block_type="UNetMidBlock1D",
    # ).to(config.device)

    #model = DiT().to(config.device)
    model = DiT_1d_mid()
    model = model.to(config.device)

    #print(model)
    noise_scheduler = DDPMScheduler(num_train_timesteps = 1000, beta_end = 0.02, clip_sample = False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay = 1e-4)
    #optimizer2 = torch.optim.SGD(model1.parameters(), lr=config.learning_rate)
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=config.lr_warmup_steps,
        num_training_steps=(len(train_dataloader) * config.num_epochs),
        )
    print(model)
    #a = model(torch.ones((3,64,2)).to(config.device),t = (2*torch.ones((3))).to(config.device))
    #print(a)
    #print(a.shape)

    train_loop(config, model, noise_scheduler, optimizer, train_dataloader, lr_scheduler)


