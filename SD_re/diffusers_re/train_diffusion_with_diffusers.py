import torch
from datasets import load_dataset
from torchvision import transforms
from diffusers import UNet2DModel
from diffusers import DDPMScheduler


#加载数据集
config.dataset_name= 'nelorth/oxford-flowers'
dataset = load_dataset(config.dataset_name, split='train')

train_dataloader = torch.utils.data.DataLoader(dataset, batch_size=config.train_batch_size, shuffle=True)

preprocess = transforms.Compose([
    transforms.Resize((config.image_size, config.image_size)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])



model = UNet2DModel(
    sample_size=128,
    in_channels=3,
    out_channels=3,
    layers_per_block=2,
    block_out_channels=(128, 128, 256, 256, 512, 512),
    down_block_types=(
        "DownBlock2D",
        "DownBlock2D",
        "DownBlock2D",
        "DownBlock2D",
        "AttnDownBlock2D",
        "DownBlock2D",
    ),
    up_block_types=(
        "UpBlock2D",
        "AttnUpBlock2D",
        "UpBlock2D",
        "UpBlock2D",
        "UpBlock2D",
        "UpBlock2D",
    ),
)

noise_scheduler = DDPMScheduler(num_train_timesteps=1000)

noise = torch.randn(sample_image.shape)
timesteps = torch.LongTensor([50])
noisy_image = noise_scheduler.add_noise(sample_image, noise, timesteps)

import torch.nn.functional as F
noise_pred = model(noisy_image,timesteps).sample
loss = F.mse_loss(noise_pred,noise)

for epoch in range(num_epoches):
    for step,batch in enumerate(train_dataloader):
        clean_images = batch["image"]
        noise = torch.randn(clean_images.shape).to(clean_images.device)

        bs = clean_images.shape[0]

        timesteps = torch.randint(0,noise_scheduler.num_train_timesteps,(bs,),device=clean_images.device).long()

        noisy_images = noise_scheduler.add_noise(clean_images,noise,timesteps)

        with accelerator.accumulate(model):

            noise_pred = model(noisy_images,timesteps,return_dict=False)[0]
            loss = F.mse_loss(noise_pred,noise)
            accelerator.backward(loss)
            optimizer.step()
