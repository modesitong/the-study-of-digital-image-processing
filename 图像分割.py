# -*- coding: utf-8 -*-
"""
数字图像处理 - 基础图像分割
主要流程：
1. 读图 (Image Reading) - 支持包含中文路径的安全读取
2. 预处理 (Preprocessing) - 灰度化与高斯滤波去噪
3. 分割 (Segmentation) - Otsu 大津二值化、自适应阈值分割与形态学操作
4. 保存与可视化 (Saving & Visualization) - 保存分割结果并使用 Matplotlib 展示对比
"""

import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
#                                【 参数配置区 】
#              请在此处填写待处理图像的读取路径与分割结果保存目录
# ==============================================================================
# 1. 待处理图像路径（支持绝对路径或相对路径，支持包含中文路径）
input_image_path = r"D:\xin\7.digital image processing\the-study-of-digital-image-processing\image\10\Fig1038(a)(noisy_fingerprint).tif"

# 2. 分割结果输出保存目录
output_dir = r"output"
# ==============================================================================

# 确保在 Windows 终端中正确输出中文字符
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# 配置 Matplotlib 正常显示中文标签与负号
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


# ------------------------------------------------------------------------------
# 函数：read_image
# 功能：安全读取图像（使用 np.fromfile + cv2.imdecode，完美兼容 Windows 中文路径）
# 参数：image_path (str) - 图像文件路径
# 返回：np.ndarray - 读取的彩色图像 (BGR 格式)
# ------------------------------------------------------------------------------
def read_image(image_path: str) -> np.ndarray:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"找不到图像文件: {image_path}")

    img_data = np.fromfile(image_path, dtype=np.uint8)
    image = cv2.imdecode(img_data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"图像解析失败，请检查文件格式: {image_path}")
    return image


# ------------------------------------------------------------------------------
# 函数：save_image
# 功能：安全保存图像（使用 cv2.imencode + tofile，完美兼容 Windows 中文路径）
# 参数：image (np.ndarray) - 待保存的图像矩阵
#       save_path (str)    - 保存目标文件路径
# 返回：bool - 是否保存成功
# ------------------------------------------------------------------------------
def save_image(image: np.ndarray, save_path: str) -> bool:
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    ext = os.path.splitext(save_path)[1]
    if not ext:
        ext = ".png"
        save_path += ext

    success, encoded_img = cv2.imencode(ext, image)
    if success:
        encoded_img.tofile(save_path)
        return True
    return False


# ------------------------------------------------------------------------------
# 函数：preprocess
# 功能：图像预处理流程（包含 BGR 转灰度图，以及高斯滤波去除噪点）
# 参数：image (np.ndarray) - 原始彩色图像
# 返回：tuple[np.ndarray, np.ndarray] - (灰度图, 高斯滤波后的平滑图)
# ------------------------------------------------------------------------------
def preprocess(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # 1. 色彩空间转换：BGR -> Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. 高斯平滑滤波（内核大小 5x5, 标准差 sigma=0）
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    return gray, blurred


# ------------------------------------------------------------------------------
# 函数：segment_image
# 功能：基础图像分割算法集
#       1. Otsu (大津法) 全局自动阈值分割
#       2. Adaptive (自适应) 局部动态阈值分割
#       3. 形态学滤波后处理（开运算消噪、闭运算填孔）
# 参数：gray_image (np.ndarray)    - 灰度图像
#       blurred_image (np.ndarray) - 滤波平滑图像
# 返回：dict[str, np.ndarray]      - 各阶段分割掩膜及计算阈值
# ------------------------------------------------------------------------------
def segment_image(
    gray_image: np.ndarray, blurred_image: np.ndarray
) -> dict[str, np.ndarray]:
    results = {}

    # 1. Otsu 阈值分割（自动计算最佳双峰分离阈值）
    otsu_thresh_val, otsu_mask = cv2.threshold(
        blurred_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    results["otsu_mask"] = otsu_mask
    results["otsu_threshold_value"] = otsu_thresh_val

    # 2. 自适应阈值分割（对光照不均匀的图像效果更好）
    adaptive_mask = cv2.adaptiveThreshold(
        blurred_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11,
        C=2,
    )
    results["adaptive_mask"] = adaptive_mask

    # 3. 形态学后处理 (基于 Otsu 分割结果去除孤立小白点并闭合内部孔洞)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    # 开运算：先腐蚀后膨胀，消除细小噪点
    opened = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    # 闭运算：先膨胀后腐蚀，填补前景内部孔洞
    cleaned_mask = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)
    results["cleaned_mask"] = cleaned_mask

    return results


# ------------------------------------------------------------------------------
# 函数：extract_segmented_foreground
# 功能：根据二值分割掩膜从原图中提取前景目标（背景置黑）
# 参数：original_image (np.ndarray) - 原始图像
#       mask (np.ndarray)           - 二值掩膜
# 返回：np.ndarray - 提取出的前景图像
# ------------------------------------------------------------------------------
def extract_segmented_foreground(
    original_image: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    return cv2.bitwise_and(original_image, original_image, mask=mask)


# ------------------------------------------------------------------------------
# 函数：generate_sample_image
# 功能：生成测试用的合成样本图像（当用户未指定输入图像时自动调用）
# 参数：output_path (str) - 样本图像保存路径
# 返回：str - 保存的文件路径
# ------------------------------------------------------------------------------
def generate_sample_image(output_path: str = "sample_input.jpg") -> str:
    canvas = np.full((400, 500, 3), 40, dtype=np.uint8)

    # 绘制不同几何前景目标
    cv2.circle(canvas, (150, 200), 80, (230, 210, 180), -1)
    cv2.rectangle(canvas, (280, 100), (430, 300), (120, 220, 140), -1)
    cv2.circle(canvas, (350, 200), 40, (50, 70, 220), -1)

    # 添加轻微高斯白噪声
    noise = np.random.normal(0, 10, canvas.shape).astype(np.int16)
    noisy_canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    save_image(noisy_canvas, output_path)
    return output_path


# ------------------------------------------------------------------------------
# 函数：main
# 功能：主执行流程（依次执行 读图 -> 预处理 -> 分割 -> 保存 -> 绘制对比图）
# ------------------------------------------------------------------------------
def main(input_path: str = input_image_path, output_dir: str = output_dir):
    # 检查输入图像路径
    if not os.path.exists(input_path):
        if input_path == "sample_input.jpg":
            print(f"未检测到本地图像，正在自动生成测试图像: {input_path}")
            generate_sample_image(input_path)
        else:
            raise FileNotFoundError(f"找不到待处理图像: '{input_path}'，请在文件顶部的【参数配置区】检查路径！")

    print("================== 基础图像分割任务启动 ==================")

    # 1. 读图
    print(f"[1/4] 正在读取图像: {input_path}")
    image = read_image(input_path)
    print(f"      图像尺寸: {image.shape[1]}x{image.shape[0]}, 通道数: {image.shape[2]}")

    # 2. 预处理
    print("[2/4] 正在进行图像预处理 (灰度化与高斯滤波去噪)...")
    gray, blurred = preprocess(image)

    # 3. 分割
    print("[3/4] 正在执行图像分割 (Otsu阈值、自适应阈值及形态学滤波)...")
    segment_results = segment_image(gray, blurred)
    print(f"      Otsu 自动计算的最佳阈值: {segment_results['otsu_threshold_value']:.1f}")

    # 提取分割后的前景
    foreground = extract_segmented_foreground(image, segment_results["cleaned_mask"])

    # 4. 保存
    print(f"[4/4] 正在保存分割结果到目录: {output_dir}/")
    save_image(gray, os.path.join(output_dir, "1_gray.png"))
    save_image(blurred, os.path.join(output_dir, "2_blurred.png"))
    save_image(segment_results["otsu_mask"], os.path.join(output_dir, "3_otsu_mask.png"))
    save_image(
        segment_results["adaptive_mask"], os.path.join(output_dir, "4_adaptive_mask.png")
    )
    save_image(
        segment_results["cleaned_mask"], os.path.join(output_dir, "5_cleaned_mask.png")
    )
    save_image(foreground, os.path.join(output_dir, "6_segmented_foreground.png"))

    # 5. 生成对比总览图并保存
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    # 原图
    axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("1. 原图 (Original)")
    axes[0, 0].axis("off")

    # 滤波图
    axes[0, 1].imshow(blurred, cmap="gray")
    axes[0, 1].set_title("2. 灰度与高斯平滑 (Preprocessed)")
    axes[0, 1].axis("off")

    # Otsu 阈值分割结果
    axes[0, 2].imshow(segment_results["otsu_mask"], cmap="gray")
    axes[0, 2].set_title(
        f"3. Otsu 阈值分割 (阈值={segment_results['otsu_threshold_value']:.1f})"
    )
    axes[0, 2].axis("off")

    # 自适应阈值分割结果
    axes[1, 0].imshow(segment_results["adaptive_mask"], cmap="gray")
    axes[1, 0].set_title("4. 自适应阈值分割 (Adaptive)")
    axes[1, 0].axis("off")

    # 形态学后处理掩膜
    axes[1, 1].imshow(segment_results["cleaned_mask"], cmap="gray")
    axes[1, 1].set_title("5. 形态学滤波掩膜 (Morphological)")
    axes[1, 1].axis("off")

    # 最终分割前景
    axes[1, 2].imshow(cv2.cvtColor(foreground, cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title("6. 分割提取目标 (Foreground)")
    axes[1, 2].axis("off")

    plt.tight_layout()
    comparison_chart_path = os.path.join(output_dir, "segmentation_comparison.png")
    plt.savefig(comparison_chart_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"      对比总览图已保存: {comparison_chart_path}")
    print("================== 图像分割任务全部完成 ==================")


if __name__ == "__main__":
    main()
