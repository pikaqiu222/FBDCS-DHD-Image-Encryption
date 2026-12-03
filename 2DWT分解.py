import cv2
import numpy as np
import pywt


def normalize_to_uint8(x: np.ndarray, use_abs: bool = False) -> np.ndarray:
    """
    将任意浮点数组归一化到 [0,255]
    高频子带可选先取绝对值再显示
    """
    x = np.asarray(x, dtype=np.float64)
    if use_abs:
        x = np.abs(x)

    mn = np.min(x)
    mx = np.max(x)
    if mx - mn < 1e-12:
        return np.zeros_like(x, dtype=np.uint8)

    x = (x - mn) / (mx - mn)
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def add_label(img: np.ndarray, text: str, font_scale: float = 0.45, thickness: int = 1) -> np.ndarray:
    """
    给图像左上角加小号标签
    输入可以是灰度图或BGR图，输出统一为BGR图
    """
    if len(img.shape) == 2:
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        canvas = img.copy()

    font = cv2.FONT_HERSHEY_SIMPLEX
    margin = 6
    pad_x = 5
    pad_y = 4

    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    x1, y1 = margin, margin
    x2, y2 = x1 + tw + 2 * pad_x, y1 + th + baseline + 2 * pad_y

    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 0), -1)

    text_x = x1 + pad_x
    text_y = y1 + th + pad_y
    cv2.putText(canvas, text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return canvas


def dwt2_gray_decompose(image_path: str, wavelet: str = "haar", mode: str = "periodization"):
    """
    灰度图二维DWT分解
    返回：
        img_gray   : 原始灰度图 uint8
        LL, LH, HL, HH : 原始小波子带系数
    """
    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")

    img = img_gray.astype(np.float64) / 255.0
    LL, (LH, HL, HH) = pywt.dwt2(img, wavelet=wavelet, mode=mode)

    return img_gray, LL, LH, HL, HH


def build_subband_images(LL, LH, HL, HH):
    """
    将四个子带变成可显示的 uint8 图像
    """
    LL_img = normalize_to_uint8(LL, use_abs=False)
    LH_img = normalize_to_uint8(LH, use_abs=True)
    HL_img = normalize_to_uint8(HL, use_abs=True)
    HH_img = normalize_to_uint8(HH, use_abs=True)

    return LL_img, LH_img, HL_img, HH_img


def build_labeled_subband_grid(LL_img, LH_img, HL_img, HH_img):
    """
    构建带标签的2×2子带拼图
    布局:
        LL | LH
        HL | HH
    """
    LL_lab = add_label(LL_img, "LL")
    LH_lab = add_label(LH_img, "LH")
    HL_lab = add_label(HL_img, "HL")
    HH_lab = add_label(HH_img, "HH")

    top = np.hstack((LL_lab, LH_lab))
    bottom = np.hstack((HL_lab, HH_lab))
    merged = np.vstack((top, bottom))

    return merged


def build_total_display(original_gray: np.ndarray, merged_subbands: np.ndarray):
    """
    把原图缩放后与子带拼图横向拼接
    左边：Original
    右边：DWT 2x2拼图
    """
    h_merge, w_merge = merged_subbands.shape[:2]

    # 原图缩放到和拼图同样大小，便于展示
    original_resized = cv2.resize(original_gray, (w_merge, h_merge), interpolation=cv2.INTER_AREA)
    original_labeled = add_label(original_resized, "Original")

    total = np.hstack((original_labeled, merged_subbands))
    total = add_label(total, "Original", font_scale=0.5, thickness=1)

    return total


def save_results(prefix: str,
                 LL_img: np.ndarray,
                 LH_img: np.ndarray,
                 HL_img: np.ndarray,
                 HH_img: np.ndarray,
                 merged_subbands: np.ndarray,
                 total_display: np.ndarray):
    """
    保存所有结果
    """
    cv2.imwrite(f"{prefix}_LL.png", LL_img)
    cv2.imwrite(f"{prefix}_LH.png", LH_img)
    cv2.imwrite(f"{prefix}_HL.png", HL_img)
    cv2.imwrite(f"{prefix}_HH.png", HH_img)
    cv2.imwrite(f"{prefix}_merged.png", merged_subbands)
    cv2.imwrite(f"{prefix}_overview.png", total_display)

    print("已保存文件：")
    print(f"{prefix}_LL.png")
    print(f"{prefix}_LH.png")
    print(f"{prefix}_HL.png")
    print(f"{prefix}_HH.png")
    print(f"{prefix}_merged.png")
    print(f"{prefix}_overview.png")


def main():
    image_path = "E:\Dataset\cameraman.tif"   # 改成你的图像路径
    wavelet = "haar"          # 可改为 db2、sym4 等
    prefix = "gray_dwt"

    # 1. 灰度图DWT分解
    img_gray, LL, LH, HL, HH = dwt2_gray_decompose(
        image_path=image_path,
        wavelet=wavelet,
        mode="periodization"
    )

    # 2. 生成四个可视化子带图
    LL_img, LH_img, HL_img, HH_img = build_subband_images(LL, LH, HL, HH)

    # 3. 构建带标签的2×2拼图
    merged_subbands = build_labeled_subband_grid(LL_img, LH_img, HL_img, HH_img)

    # 4. 构建“原图 + 拼图”的总展示图
    total_display = build_total_display(img_gray, merged_subbands)

    # 5. 保存
    save_results(prefix, LL_img, LH_img, HL_img, HH_img, merged_subbands, total_display)

    # 6. 显示
    cv2.imshow("Original Gray Image", img_gray)
    cv2.imshow("DWT Subbands", merged_subbands)
    cv2.imshow("Original + DWT Overview", total_display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()