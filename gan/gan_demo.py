'''
@-*- coding: utf-8 -*-
@ 创建人员：js
@ 创建时间：2025/8/26
'''
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
import random


class CharacterGenerator:
    """基于GAN的字符生成器"""

    def __init__(self):
        self.charset = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        self.fonts = [
            "arial.ttf", "times.ttf", "cour.ttf", "verdana.ttf"
        ]

    def generate_random_text(self, length=6):
        """生成随机文本"""
        return ''.join(random.choice(self.charset) for _ in range(length))

    def create_text_image(self, text, font_size=20, image_size=(100, 50)):
        """创建文本图像"""
        # 创建空白图像
        image = Image.new('RGB', image_size, color='white')
        draw = ImageDraw.Draw(image)

        # 随机选择字体
        try:
            font_path = random.choice(self.fonts)
            font = ImageFont.truetype(font_path, font_size)
        except:
            font = ImageFont.load_default()

        # 计算文本位置（居中）
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        x = (image_size[0] - text_width) // 2
        y = (image_size[1] - text_height) // 2

        # 绘制文本
        draw.text((x, y), text, fill='black', font=font)

        return image


class SimpleGenerator(nn.Module):
    """简单的GAN生成器"""

    def __init__(self, latent_dim=100, output_channels=1):
        super(SimpleGenerator, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 28 * 28),  # 输出28x28图像
            nn.Tanh()
        )
        self.output_channels = output_channels

    def forward(self, x):
        x = self.main(x)
        x = x.view(-1, 1, 28, 28)
        return x


def generate_character_roi(image_path, roi_coords, output_path, generation_method='synthetic'):
    """
    在ROI区域生成不同的字符

    参数:
    image_path: 输入图像路径
    roi_coords: ROI区域坐标 (x1, y1, x2, y2)
    output_path: 输出图像路径
    generation_method: 生成方法 'synthetic'或'gan'
    """

    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("无法读取图像")

    # 转换为PIL格式
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    # 提取ROI区域
    x1, y1, x2, y2 = roi_coords
    roi_width = x2 - x1
    roi_height = y2 - y1

    # 生成新的字符内容
    generator = CharacterGenerator()

    if generation_method == 'synthetic':
        # 方法1：合成文本生成
        text = generator.generate_random_text(random.randint(4, 8))
        text_image = generator.create_text_image(text,
                                                 font_size=min(roi_height - 5, 24),
                                                 image_size=(roi_width, roi_height))

        # 将生成的文本图像粘贴到ROI区域
        pil_image.paste(text_image, (x1, y1, x2, y2))

    elif generation_method == 'gan':
        # 方法2：GAN生成（需要预训练模型）
        # 这里使用简化的示例，实际应用中需要加载预训练模型
        gan_image = generate_with_gan((roi_height, roi_width))
        pil_image.paste(gan_image, (x1, y1, x2, y2))

    # 保存结果
    result_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, result_image)

    print(f"生成的图像已保存到: {output_path}")


def generate_with_gan(size):
    """使用GAN生成字符图像（简化示例）"""
    # 这里应该是加载预训练GAN模型的代码
    # 返回一个PIL图像
    image = Image.new('RGB', size, color='white')
    draw = ImageDraw.Draw(image)
    text = ''.join(random.choice("0123456789") for _ in range(6))

    try:
        font = ImageFont.truetype("arial.ttf", min(size[1] - 5, 20))
    except:
        font = ImageFont.load_default()

    draw.text((10, 10), text, fill='black', font=font)
    return image


# 使用示例
if __name__ == "__main__":
    generate_character_roi(
        r"D:\data\data\smartqc\bl08_sample\bl08_sample\1727460419.991678.jpg",
        (100, 150, 300, 250),
        #(481, 1414, 701, 1484),
        "output_synthetic.jpg",
        generation_method='gan'
    )