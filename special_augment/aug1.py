'''
@-*- coding: utf-8 -*-
@ 创建人员：js
@ 创建时间：2025/8/26
'''
import cv2
import numpy as np
import random
from PIL import Image, ImageDraw


def simulate_incomplete_ink(image_path, roi_coords, output_path, augmentation_types=None):
    """
    模拟喷码不全的数据增强效果

    参数:
    image_path: 输入图像路径
    roi_coords: ROI区域坐标 (x1, y1, x2, y2)
    output_path: 输出图像保存路径
    augmentation_types: 增强类型列表，可选 ['missing_parts', 'faded_ink', 'streaks', 'noise']
    """

    # 默认使用所有增强类型
    if augmentation_types is None:
        augmentation_types = ['missing_parts', 'faded_ink', 'streaks', 'noise']

    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("无法读取图像，请检查路径是否正确")

    # 转换为PIL格式便于操作
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    # 提取ROI区域
    x1, y1, x2, y2 = roi_coords
    roi_image = pil_image.crop((x1, y1, x2, y2))

    # 创建ROI区域的绘制对象
    draw = ImageDraw.Draw(roi_image)
    width, height = roi_image.size

    # 应用各种增强效果
    if 'missing_parts' in augmentation_types:
        # 随机缺失部分：创建随机矩形缺失区域
        num_missing = random.randint(1, 3)
        for _ in range(num_missing):
            # 随机缺失区域大小和位置
            miss_w = random.randint(int(width * 0.1), int(width * 0.5))
            miss_h = random.randint(int(height * 0.1), int(height * 0.5))
            miss_x = random.randint(0, width - miss_w)
            miss_y = random.randint(0, height - miss_h)

            # 用背景色填充缺失区域（近似背景色）
            bg_color = get_background_color(roi_image)
            draw.rectangle([miss_x, miss_y, miss_x + miss_w, miss_y + miss_h], fill=bg_color)

    if 'faded_ink' in augmentation_types:
        # 墨水淡化效果：随机降低整个ROI区域的对比度
        contrast_factor = random.uniform(0.3, 0.7)  # 对比度降低系数
        roi_image = apply_contrast(roi_image, contrast_factor)

    if 'streaks' in augmentation_types:
        # 条纹效果：添加随机方向的条纹缺失
        num_streaks = random.randint(1, 2)
        for _ in range(num_streaks):
            # 随机选择水平或垂直条纹
            if random.choice([True, False]):
                # 水平条纹
                streak_y = random.randint(0, height)
                streak_h = random.randint(1, 3)
                draw.rectangle([0, streak_y, width, streak_y + streak_h],
                               fill=get_background_color(roi_image))
            else:
                # 垂直条纹
                streak_x = random.randint(0, width)
                streak_w = random.randint(1, 3)
                draw.rectangle([streak_x, 0, streak_x + streak_w, height],
                               fill=get_background_color(roi_image))

    if 'noise' in augmentation_types:
        # 添加随机噪声点
        noise_prob = random.uniform(0.01, 0.05)  # 噪声点概率
        roi_array = np.array(roi_image)
        roi_array = add_random_noise(roi_array, noise_prob)
        roi_image = Image.fromarray(roi_array)

    # 将处理后的ROI区域放回原图像
    pil_image.paste(roi_image, (x1, y1, x2, y2))

    # 转换回OpenCV格式并保存
    result_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, result_image)

    print(f"增强后的图像已保存到: {output_path}")


def get_background_color(image):
    """
    估算图像的背景颜色（取四个角的平均颜色）
    """
    width, height = image.size
    # 获取四个角的像素颜色
    corners = [
        image.getpixel((0, 0)),
        image.getpixel((width - 1, 0)),
        image.getpixel((0, height - 1)),
        image.getpixel((width - 1, height - 1))
    ]
    # 计算平均颜色
    avg_color = tuple(np.mean(corners, axis=0).astype(int))
    return avg_color


def apply_contrast(image, factor):
    """
    调整图像对比度
    """
    array = np.array(image)
    mean = np.mean(array, axis=(0, 1))
    array = mean + factor * (array - mean)
    array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array)


def add_random_noise(image_array, noise_prob):
    """
    添加随机噪声点
    """
    noise_mask = np.random.random(image_array.shape[:2]) < noise_prob
    for i in range(3):  # 对每个通道添加噪声
        image_array[noise_mask, i] = np.random.randint(0, 256, size=np.sum(noise_mask))
    return image_array


# 使用示例
if __name__ == "__main__":
    # 示例参数
    input_image = r"D:\data\data\smartqc\bl08_sample\bl08_sample\1727460419.991678.jpg"  # 输入图像路径
    roi = (481, 1414, 701, 1484)  # ROI区域坐标 (x1, y1, x2, y2)
    output_image = "output_image.jpg"  # 输出图像路径

    # 执行数据增强
    simulate_incomplete_ink(
        image_path=input_image,
        roi_coords=roi,
        output_path=output_image,
        augmentation_types=['missing_parts']
    )#['missing_parts', 'faded_ink', 'streaks', 'noise']