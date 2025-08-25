from denoising_diffusion_pytorch import Unet, GaussianDiffusion, Trainer
import torch

model = Unet(
    dim = 64,
    dim_mults=(1,2,4,8)
).cuda()

diffusion = GaussianDiffusion(
    model,
    image_size = 128,
    timesteps = 1000
).cuda()

training_images = torch.randn(8,3,128,128)
loss = diffusion(training_images.cuda())
loss.backward()


##################### 下载并保存oxford-flowers数据集中的所有图片 #####################
from PIL import Image
from io import BytesIO
from datasets import load_dataset
import os
from tqdm import tqdm


dataset = load_dataset("nelorth/oxford-flowers")

#创建一个用于保存图像的文件夹
image_dir = "./oxford-datasets/raw-images"
os.makedirs(image_dir, exist_ok=True)

#针对oxford-flowers，遍历并保存所有图片，整个过程持续15min左右
for split in dataset.keys():
    for index,item in enumerate(tqdm(dataset[split])):
        image = item["image"]
        image.save(os.path.join(image_dir,f"{split}_image_{index}.png"))

### 训练diffusion
import torch
from denoising_diffusion_pytorch import Unet, GaussianDiffusion, Trainer

MODEL = Unet(
    dim = 64,
    dim_mults=(1,2,4,8)
).cuda()
DIFFUSION = GaussianDiffusion(
    MODEL,
    image_size = 128,
    timesteps = 1000
).cuda()

trainer = Trainer(
    diffusion,
    './oxford-datasets/raw-images',
    train_batch_size=8,
    train_lr=2e-5,
    train_num_steps=30000,
    gradient_accumulate_every=2,
    ema_decay=0.995,
    amp=True,
    calculate_fid=False,
    save_and_sample_every=5000
)
trainer.train()