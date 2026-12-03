# -*- coding: utf-8 -*-
"""
Security metrics for fdcs_dh_ref512.py

Metrics:
1. Information entropy
2. Adjacent pixel correlation: horizontal / vertical / diagonal
3. NPCR
4. UACI

Run:
    python run_security_metrics.py

Output:
    results_security/security_metrics.csv
    results_security/cipher_phase/
"""

import csv
import time
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pywt

import fdcs_dh_ref512 as base


# =========================
# Experiment settings
# =========================

IMAGE_LIST = [
    ("lena", r"E:\Dataset\lena.tif"),
    ("baboon", r"E:\Dataset\Baboon.tiff"),
    ("cameraman", r"E:\Dataset\cameraman.tif"),
    ("peppers", r"E:\Dataset\Peppers.tiff"),
    ("boat", r"E:\Dataset\boat.512.tiff"),
]

# 安全性实验一般固定 CR=0.90
CR_LIST = [0.90]

X0 = 0.123456
R = 3.99
SEED = 1234

OUT_ROOT = Path("results_security")
PHASE_DIR = OUT_ROOT / "cipher_phase"


# =========================
# Proposed key-guided sampling
# 如果你的主代码已经有这个函数，也没问题；这里重新定义一份，保证脚本独立可跑。
# =========================

def key_guided_lowfreq_sampling_phi(
    m: int,
    p: int,
    x0: float,
    r: float,
    lowfreq_ratio: float = 0.85,
    discard: int = 15000
) -> np.ndarray:
    """
    密钥引导的低频优先混沌采样矩阵：
    不依赖明文能量，只由密钥、CR 和低频优先规则决定。
    """
    p = max(1, min(int(p), m))

    n_low = int(round(p * lowfreq_ratio))
    n_low = max(1, min(n_low, p))

    low_rows = np.arange(n_low)

    remain_num = p - n_low

    if remain_num > 0:
        candidates = np.arange(n_low, m)

        seq = base.logistic_seq((x0 + 0.271828) % 1.0, r, candidates.size, discard=discard)
        order = np.argsort(seq)

        extra_rows = candidates[order[:remain_num]]
        selected = np.concatenate([low_rows, extra_rows])
    else:
        selected = low_rows

    seq_order = base.logistic_seq((x0 + 0.618033) % 1.0, r, selected.size, discard=discard + 999)
    selected = selected[np.argsort(seq_order)]

    Phi = np.zeros((p, m), dtype=np.float64)
    Phi[np.arange(p), selected] = 1.0

    return Phi


def proposed_cs_measure_LL(LL: np.ndarray, cr: float, x0: float, r: float) -> Dict:
    """
    强制使用你的 proposed 低频采样方式，防止主文件被其他实验 monkey patch 影响。
    """
    m, n = LL.shape

    coeffs = pywt.wavedec2(LL, 'haar', level=2, mode='periodization')
    X, slices = pywt.coeffs_to_array(coeffs)
    X = X[:m, :n]

    if abs(cr - 1.0) < 1e-12:
        Phi = np.eye(m, dtype=np.float64)
        Y = X.copy()
    else:
        p = max(1, int(round(cr * m)))
        p = min(p, m)

        Phi = key_guided_lowfreq_sampling_phi(
            m, p, x0, r,
            lowfreq_ratio=0.85,
            discard=15000
        )

        Y = Phi @ X

    return {
        "Y": Y,
        "Phi": Phi,
        "LL_shape": (m, n),
        "X_shape": (m, n),
        "slices": slices
    }


# 强制使用 proposed 采样方式
base.cs_measure_LL = proposed_cs_measure_LL


# =========================
# Basic helpers
# =========================

def read_gray_uint8_512(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)

    img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
    return img.astype(np.uint8)


def uint8_to_float01(img_u8: np.ndarray) -> np.ndarray:
    return img_u8.astype(np.float64) / 255.0


def cr_to_tag(cr: float) -> str:
    return f"cr{int(round(cr * 100)):03d}"


def cipher_phase_uint8(Hc: np.ndarray) -> np.ndarray:
    """
    将复数全息密文转换为相位密文图。
    相位映射是固定的，不依赖单图 min-max 归一化，适合计算 NPCR/UACI。
    """
    phase = np.angle(Hc)
    phase01 = (phase + np.pi) / (2.0 * np.pi)
    phase_u8 = np.clip(phase01 * 255.0, 0, 255).astype(np.uint8)
    return phase_u8


def modify_one_pixel(img_u8: np.ndarray) -> np.ndarray:
    """
    明文敏感性测试：
    修改中心位置 1 个灰度值。
    """
    mod = img_u8.copy()

    h, w = mod.shape
    y, x = h // 2, w // 2

    mod[y, x] = np.uint8((int(mod[y, x]) + 1) % 256)

    return mod


# =========================
# Security metrics
# =========================

def information_entropy(img_u8: np.ndarray) -> float:
    hist = np.bincount(img_u8.reshape(-1), minlength=256).astype(np.float64)
    prob = hist / np.sum(hist)

    prob = prob[prob > 0]
    entropy = -np.sum(prob * np.log2(prob))

    return float(entropy)


def adjacent_correlation(img_u8: np.ndarray, direction: str = "horizontal") -> float:
    """
    计算相邻像素相关性。
    direction:
        horizontal: (i,j) and (i,j+1)
        vertical:   (i,j) and (i+1,j)
        diagonal:   (i,j) and (i+1,j+1)
    """
    img = img_u8.astype(np.float64)

    if direction == "horizontal":
        x = img[:, :-1].reshape(-1)
        y = img[:, 1:].reshape(-1)

    elif direction == "vertical":
        x = img[:-1, :].reshape(-1)
        y = img[1:, :].reshape(-1)

    elif direction == "diagonal":
        x = img[:-1, :-1].reshape(-1)
        y = img[1:, 1:].reshape(-1)

    else:
        raise ValueError(f"Unknown direction: {direction}")

    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0

    corr = np.corrcoef(x, y)[0, 1]
    return float(corr)


def npcr_uaci(cipher1_u8: np.ndarray, cipher2_u8: np.ndarray) -> Tuple[float, float]:
    """
    NPCR / UACI。
    输入必须是两张同尺寸 uint8 密文图。
    """
    c1 = cipher1_u8.astype(np.int16)
    c2 = cipher2_u8.astype(np.int16)

    diff = (c1 != c2)

    npcr = np.sum(diff) / diff.size * 100.0
    uaci = np.mean(np.abs(c1 - c2) / 255.0) * 100.0

    return float(npcr), float(uaci)


# =========================
# Run one image
# =========================

def run_one(image_name: str, image_path: str, cr: float) -> Dict:
    cr_tag = cr_to_tag(cr)

    plain_u8 = read_gray_uint8_512(image_path)
    plain01 = uint8_to_float01(plain_u8)

    # 修改 1 个像素，用于 NPCR/UACI
    plain_mod_u8 = modify_one_pixel(plain_u8)
    plain_mod01 = uint8_to_float01(plain_mod_u8)

    t0 = time.perf_counter()

    # 加密原图
    Hc1, Phi1, key1 = base.encrypt(
        plain01,
        cr=cr,
        x0=X0,
        r=R,
        seed=SEED
    )

    # 加密单像素修改后的图
    Hc2, Phi2, key2 = base.encrypt(
        plain_mod01,
        cr=cr,
        x0=X0,
        r=R,
        seed=SEED
    )

    cipher1_phase = cipher_phase_uint8(Hc1)
    cipher2_phase = cipher_phase_uint8(Hc2)

    # 保存相位密文图，方便后面放论文图
    PHASE_DIR.mkdir(parents=True, exist_ok=True)

    phase1_path = PHASE_DIR / f"{image_name}_{cr_tag}_cipher_phase.png"
    phase2_path = PHASE_DIR / f"{image_name}_{cr_tag}_cipher_phase_one_pixel_changed.png"

    cv2.imwrite(str(phase1_path), cipher1_phase)
    cv2.imwrite(str(phase2_path), cipher2_phase)

    # 明文指标
    plain_entropy = information_entropy(plain_u8)
    plain_corr_h = adjacent_correlation(plain_u8, "horizontal")
    plain_corr_v = adjacent_correlation(plain_u8, "vertical")
    plain_corr_d = adjacent_correlation(plain_u8, "diagonal")

    # 密文指标
    cipher_entropy = information_entropy(cipher1_phase)
    cipher_corr_h = adjacent_correlation(cipher1_phase, "horizontal")
    cipher_corr_v = adjacent_correlation(cipher1_phase, "vertical")
    cipher_corr_d = adjacent_correlation(cipher1_phase, "diagonal")

    # 差分攻击指标
    npcr_value, uaci_value = npcr_uaci(cipher1_phase, cipher2_phase)

    elapsed = time.perf_counter() - t0

    print(
        f"{image_name:10s} | {cr_tag} | "
        f"Entropy={cipher_entropy:.4f} | "
        f"Corr(H/V/D)=({cipher_corr_h:.4f}, {cipher_corr_v:.4f}, {cipher_corr_d:.4f}) | "
        f"NPCR={npcr_value:.4f}% | UACI={uaci_value:.4f}% | "
        f"time={elapsed:.2f}s"
    )

    return {
        "image": image_name,
        "image_path": image_path,
        "cr": cr,

        "plain_entropy": plain_entropy,
        "plain_corr_h": plain_corr_h,
        "plain_corr_v": plain_corr_v,
        "plain_corr_d": plain_corr_d,

        "cipher_entropy": cipher_entropy,
        "cipher_corr_h": cipher_corr_h,
        "cipher_corr_v": cipher_corr_v,
        "cipher_corr_d": cipher_corr_d,

        "npcr": npcr_value,
        "uaci": uaci_value,

        "cipher_phase_path": str(phase1_path),
        "cipher_phase_changed_path": str(phase2_path),
        "time_sec": elapsed,
    }


# =========================
# Main
# =========================

def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    PHASE_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUT_ROOT / "security_metrics.csv"

    rows = []

    for image_name, image_path in IMAGE_LIST:
        if not Path(image_path).exists():
            print(f"[SKIP] Image not found: {image_path}")
            continue

        for cr in CR_LIST:
            row = run_one(image_name, image_path, cr)
            rows.append(row)

            with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "image",
                        "image_path",
                        "cr",

                        "plain_entropy",
                        "plain_corr_h",
                        "plain_corr_v",
                        "plain_corr_d",

                        "cipher_entropy",
                        "cipher_corr_h",
                        "cipher_corr_v",
                        "cipher_corr_d",

                        "npcr",
                        "uaci",

                        "cipher_phase_path",
                        "cipher_phase_changed_path",
                        "time_sec",
                    ]
                )
                writer.writeheader()
                writer.writerows(rows)

    print("\nFinished.")
    print("CSV saved to:", csv_path)


if __name__ == "__main__":
    main()