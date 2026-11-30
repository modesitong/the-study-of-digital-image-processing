from collections import deque
import os
import numpy as np
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2

base_dir = os.path.dirname(os.path.abspath(__file__))

# 1: 直方图均衡化   2: 均值滤波(高斯噪声)  3: 中值滤波(椒盐噪声)  4: 陷波滤波(周期噪声)
# 5: 拉普拉斯锐化   6: 车牌识别(定位提取)  7: 种子点分割(区域生长) 8: 霍夫变换(直线检测)

choice = 8


def main():
    match choice:
        case 1:
            result = hist_equalize()
        case 2:
            result = mean_denoise()
        case 3:
            result = median_denoise()
        case 4:
            result = notch_filter()
        case 5:
            result = laplacian_sharpen()
        case 6:
            result = detect_license_plate()
        case 7:
            result = region_growing()
        case 8:
            result = hough_lines()
        case _:
            raise ValueError(f"无效选项: {choice}，请填写 1-8")

    output_dir = os.path.join(base_dir, "output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{choice}_ps.tif")
    cv2.imwrite(output_path, result)
    print("结果已保存至:", output_path)


def read_gray(rel_path):
    img_path = os.path.join(base_dir, rel_path)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {img_path}")
    return img


# ======================= 1 直方图均衡化 =======================
def hist_equalize():
    img = read_gray("image/1.tif")
    result = cv2.equalizeHist(img)
    return result


# ======================= 2 均值滤波去高斯噪声 =======================
def mean_denoise():
    img = read_gray("image/2.tif")
    result = cv2.blur(img, (5, 5))
    return result


# ======================= 3 中值滤波去椒盐噪声 =======================
def median_denoise():
    img = read_gray("image/3.tif")
    result = cv2.medianBlur(img, 3)
    return result


# ======================= 4 陷波滤波器去周期噪声 =======================
def notch_filter():
    img = read_gray("image/4.tif")
    h, w = img.shape
    fft_raw = np.fft.fft2(img.astype(np.float64))
    F = np.fft.fftshift(fft_raw)
    spectrum = np.log1p(np.abs(F))

    cy, cx = h // 2, w // 2
    search = spectrum.copy()
    search[cy - 15:cy + 15, cx - 15:cx + 15] = 0
    local_max = search == cv2.dilate(search, np.ones((9, 9), np.uint8))
    is_peak = local_max & (search > search.max() - 3.5)
    peak_ys, peak_xs = np.nonzero(is_peak)
    peaks = list(zip(peak_ys, peak_xs))
    print("检测到噪声峰个数:", len(peaks))

    D0 = 6
    v, u = np.mgrid[0:h, 0:w]
    notch = np.ones((h, w), dtype=np.float64)
    for (py, px) in peaks:
        d2 = (v - py) ** 2 + (u - px) ** 2
        notch *= 1.0 - np.exp(-d2 / (2.0 * D0 ** 2))

    F_filtered = np.fft.ifftshift(F * notch)
    filtered = np.real(np.fft.ifft2(F_filtered))
    result = np.clip(filtered, 0, 255).astype(np.uint8)
    return result


# ======================= 5 拉普拉斯算子锐化 =======================
def laplacian_sharpen():
    img = read_gray("image/5.tif")
    img_f = img.astype(np.float64)

    kernel8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float64)
    lap = cv2.filter2D(img_f, cv2.CV_64F, kernel8)

    result = np.clip(img_f - lap, 0, 255).astype(np.uint8)
    return result


# ======================= 6 车牌识别（定位与字符切分） =======================
def detect_license_plate():
    img = read_gray("image/6.tif")
    blur = cv2.GaussianBlur(img, (3, 3), 0)
    sobel_x = cv2.convertScaleAbs(cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3))

    tophat = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (180, 90)))
    _, binary = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))


    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / float(h)
        area = w * h
        if 1.5 <= aspect_ratio <= 4.5 and 2000 <= area <= 25000:
            edge_score = float(sobel_x[y:y + h, x:x + w].mean())
            candidates.append((edge_score, x, y, w, h))

    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if not candidates:
        print("未检测到符合条件的车牌区域")
        return vis

    candidates.sort(reverse=True)
    _, x, y, w, h = candidates[0]
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)


    roi = img[y:y + h, x:x + w]
    roi_bin = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 10)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(roi_bin)
    char_count = 0
    for i in range(1, num_labels):
        cx, cy, cw, ch, carea = stats[i]
        if 0.25 * h <= ch <= 0.45 * h and 4 <= cw <= 0.20 * w and carea >= 25:
            cv2.rectangle(vis, (x + cx, y + cy), (x + cx + cw, y + cy + ch), (0, 0, 255), 1)
            char_count += 1

    print(f"定位到车牌区域: x={x}, y={y}, w={w}, h={h} | 切分字符数: {char_count}")
    return vis


# ======================= 7 种子点分割（区域生长） =======================
def region_growing(seed_thresh=254, grow_thresh=60):
    img = read_gray("image/7.tif")
    h, w = img.shape
    seed_ys, seed_xs = np.nonzero(img >= seed_thresh)
    seeds = list(zip(seed_ys, seed_xs))
    print("初始种子点数量:", len(seeds))

    visited = np.zeros((h, w), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    queue = deque()
    for sy, sx in seeds:
        visited[sy, sx] = 1
        mask[sy, sx] = 255
        queue.append((sy, sx))

    # 8 邻域广度优先区域生长
    while queue:
        cy, cx = queue.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                    if abs(int(img[ny, nx]) - 255) <= grow_thresh:
                        visited[ny, nx] = 1
                        mask[ny, nx] = 255
                        queue.append((ny, nx))

    print("区域生长分割像素数:", int((mask > 0).sum()))

    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    vis[mask > 0] = (0, 0, 255)
    return vis


# ======================= 8 霍夫变换（直线检测） =======================
def hough_lines():
    img = read_gray("image/8.tif")
    blur = cv2.GaussianBlur(img, (5, 5), 1.0)

    edges = cv2.Canny(blur, 70, 170)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=110, minLineLength=100, maxLineGap=12)

    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if lines is not None:
        segments = lines.reshape(-1, 4)
        print("霍夫变换检测到直线段数:", len(segments))
        for x1, y1, x2, y2 in segments:
            cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
    else:
        print("未检测到满足阈值的直线")
    return vis


if __name__ == "__main__":
    main()
