# -*- coding: utf-8 -*-
"""
Ablation experiments for fdcs_dh_ref512.py

Run:
    python run_ablation_experiments.py

Output:
    results_ablation/
        ablation_results.csv
        image_cr_method/
            encrypted/
            decrypted/
            keys/
"""

import json
import csv
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pywt

import fdcs_dh_ref512 as base


# =========================
# 1. Experiment settings
# =========================

IMAGE_LIST = [
    ("lena", r"E:\Dataset\lena.tif"),
    ("baboon", r"E:\Dataset\Baboon.tiff"),
    ("cameraman", r"E:\Dataset\cameraman.tif"),
    ("peppers", r"E:\Dataset\Peppers.tiff"),
    ("boat", r"E:\Dataset\boat.512.tiff"),
]

# 先只跑 CR=0.90 做消融实验
# 后面如果想跑全压缩率，改成 [0.95, 0.90, 0.85, 0.80]
CR_LIST = [0.90]

X0 = 0.123456
R = 3.99
SEED = 1234

OUT_ROOT = Path("results_ablation")


METHODS = {
    "baseline": {
        "hf_threshold": "bayes",
        "sampling": "logistic",
    },

    "orthogonal_baseline": {
        "hf_threshold": "bayes",
        "sampling": "orthogonal",
    },

    "adaptive_only": {
        "hf_threshold": "adaptive",
        "sampling": "logistic",
    },

    "sampling_only": {
        "hf_threshold": "bayes",
        "sampling": "keyguided",
    },

    "proposed": {
        "hf_threshold": "adaptive",
        "sampling": "keyguided",
    },
}


# =========================
# 2. Threshold variants
# =========================

ORIGINAL_THRESHOLD_AND_MASK = base.threshold_and_mask


def bayes_threshold_and_mask(LH: np.ndarray, HL: np.ndarray, HH: np.ndarray) -> Dict[str, Any]:
    """
    Baseline 高频处理：
    使用原始 BayesShrink 阈值，不加入局部纹理能量自适应调节。
    """
    sigma_n = float(np.median(np.abs(HH)) / 0.6745)

    out = {
        "sigma_n": sigma_n,
        "threshold_mode": "bayes",
        "alpha": 1.0,
        "beta": 0.0,
        "ksize": 0,
        "min_keep_ratio": 0.0,
    }

    for name, band in [("LH", LH), ("HL", HL), ("HH", HH)]:
        T = base.bayes_shrink_threshold(band, sigma_n)

        abs_band = np.abs(band)
        mask = (abs_band > T).astype(np.uint8)

        band_f = band.copy()
        band_f[mask == 0] = 0.0

        keep_ratio = float(np.mean(mask))

        out[name] = band_f
        out[name + "_mask"] = mask

        # 为了兼容主程序 key_struct 中需要的字段
        out[name + "_T"] = float(T)
        out[name + "_T_mean"] = float(T)
        out[name + "_T_min"] = float(T)
        out[name + "_T_max"] = float(T)
        out[name + "_keep_ratio"] = keep_ratio

    return out


def get_threshold_func(mode: str):
    if mode == "bayes":
        return bayes_threshold_and_mask
    elif mode == "adaptive":
        return ORIGINAL_THRESHOLD_AND_MASK
    else:
        raise ValueError(f"Unknown threshold mode: {mode}")


# =========================
# 3. Sampling variants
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
    1. 不使用明文 X 的能量信息；
    2. 优先保留前部低频行；
    3. 剩余行由 logistic 混沌序列选择；
    4. 最终采样顺序再由混沌序列打乱。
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


def make_cs_measure_LL(sampling_mode: str):
    """
    根据 sampling_mode 生成不同的低频采样函数。
    """

    def cs_measure_LL_variant(LL: np.ndarray, cr: float, x0: float, r: float) -> Dict[str, Any]:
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

            if sampling_mode == "logistic":
                # 原始 logistic 随机测量矩阵
                Phi = base.logistic_matrix_phi(m, p, x0, r, discard=15000)

            elif sampling_mode == "orthogonal":
                # 更强 baseline：混沌正交测量矩阵
                Phi = base.chaotic_orthogonal_matrix_phi(
                    m, p, x0, r,
                    discard=15000
                )

            elif sampling_mode == "keyguided":
                # 你的正式方法：密钥引导的低频优先采样
                Phi = key_guided_lowfreq_sampling_phi(
                    m, p, x0, r,
                    lowfreq_ratio=0.85,
                    discard=15000
                )

            else:
                raise ValueError(f"Unknown sampling mode: {sampling_mode}")

            Y = Phi @ X

        return {
            "Y": Y,
            "Phi": Phi,
            "LL_shape": (m, n),
            "X_shape": (m, n),
            "slices": slices
        }

    return cs_measure_LL_variant


# =========================
# 4. Reconstruction safeguard
# =========================

def is_partial_identity_phi(Phi: np.ndarray, atol: float = 1e-12) -> bool:
    if Phi.ndim != 2:
        return False

    row_sum = np.sum(Phi, axis=1)
    row_nnz = np.sum(np.abs(Phi) > atol, axis=1)

    return (
        np.allclose(row_sum, 1.0, atol=atol)
        and np.all(row_nnz == 1)
        and np.all((np.abs(Phi) < atol) | (np.abs(Phi - 1.0) < atol))
    )


def cs_reconstruct_LL_for_ablation(
    Y: np.ndarray,
    Phi: np.ndarray,
    LL_shape: Tuple[int, int],
    lam: float = 2e-3,
    iters: int = 250
) -> np.ndarray:
    """
    统一低频重构逻辑：
    1. 单位阵：直接恢复；
    2. 部分单位采样：直接回填；
    3. 方阵：线性求解；
    4. 随机测量：ridge 最小范数恢复。
    """
    m = Phi.shape[1]
    p, n = Y.shape

    if Phi.shape[0] == Phi.shape[1] and np.allclose(Phi, np.eye(m), atol=1e-12):
        X_hat = Y.copy()

    elif is_partial_identity_phi(Phi):
        X_hat = np.zeros((m, n), dtype=np.float64)
        sampled_rows = np.argmax(Phi, axis=1)
        X_hat[sampled_rows, :] = Y

    elif Phi.shape[0] == Phi.shape[1]:
        X_hat = np.linalg.solve(Phi, Y)

    else:
        ridge = 1e-6
        A = Phi @ Phi.T + ridge * np.eye(Phi.shape[0], dtype=np.float64)
        X_hat = Phi.T @ np.linalg.solve(A, Y)

    coeffs0 = pywt.wavedec2(np.zeros(LL_shape), 'haar', level=2, mode='periodization')
    arr0, slices0 = pywt.coeffs_to_array(coeffs0)
    arr0 = np.zeros_like(arr0)
    arr0[:LL_shape[0], :LL_shape[1]] = X_hat

    coeffs_hat = pywt.array_to_coeffs(arr0, slices0, output_format='wavedec2')
    LL_hat = pywt.waverec2(coeffs_hat, 'haar', mode='periodization')

    return LL_hat[:LL_shape[0], :LL_shape[1]]


# 让主程序解密时使用这个统一重构逻辑
base.cs_reconstruct_LL = cs_reconstruct_LL_for_ablation


# =========================
# 5. Run one experiment
# =========================

def cr_to_tag(cr: float) -> str:
    return f"cr{int(round(cr * 100)):03d}"


def run_one(image_name: str, image_path: str, cr: float, method_name: str, method_cfg: Dict[str, str]):
    threshold_mode = method_cfg["hf_threshold"]
    sampling_mode = method_cfg["sampling"]

    # monkey patch：临时替换主程序中的两个模块
    base.threshold_and_mask = get_threshold_func(threshold_mode)
    base.cs_measure_LL = make_cs_measure_LL(sampling_mode)

    plain = base.read_gray_512(image_path)

    cr_tag = cr_to_tag(cr)
    prefix_name = f"{image_name}_{cr_tag}_{method_name}"

    root_dir = OUT_ROOT / prefix_name
    enc_dir = root_dir / "encrypted"
    dec_dir = root_dir / "decrypted"
    key_dir = root_dir / "keys"

    enc_dir.mkdir(parents=True, exist_ok=True)
    dec_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    Hc, Phi, key = base.encrypt(
        plain,
        cr=cr,
        x0=X0,
        r=R,
        seed=SEED
    )

    key["method"] = {
        "hf_threshold": threshold_mode,
        "measurement_matrix": sampling_mode,
        "mask_embedding": "2lsb_fixedpoint",
        "experiment": method_name
    }

    cipher_path = enc_dir / f"{prefix_name}_cipher_hologram.npy"
    phi_path = key_dir / f"{prefix_name}_Phi.npy"
    key_path = key_dir / f"{prefix_name}_keystruct.json"
    dec_path = dec_dir / f"{prefix_name}_dec.png"

    np.save(str(cipher_path), Hc)
    np.save(str(phi_path), Phi)

    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(key, f, ensure_ascii=False, indent=2)

    base.save_cipher_visualizations(Hc, str(enc_dir / prefix_name))

    dec = base.decrypt(
        Hc,
        Phi,
        key,
        fista_lam=2e-3,
        fista_iters=400
    )

    base.write_gray(str(dec_path), dec)

    psnr_value = float(base.psnr(plain, dec))
    ssim_value = float(base.ssim(plain, dec))

    elapsed = time.perf_counter() - t0

    print(
        f"{image_name:10s} | {cr_tag} | {method_name:15s} | "
        f"PSNR={psnr_value:.4f} | SSIM={ssim_value:.6f} | time={elapsed:.2f}s"
    )

    return {
        "image": image_name,
        "image_path": image_path,
        "cr": cr,
        "method": method_name,
        "hf_threshold": threshold_mode,
        "sampling": sampling_mode,
        "psnr": psnr_value,
        "ssim": ssim_value,
        "time_sec": elapsed,
        "output_dir": str(root_dir)
    }


# =========================
# 6. Main
# =========================

def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    csv_path = OUT_ROOT / "ablation_results.csv"

    rows = []

    for image_name, image_path in IMAGE_LIST:
        if not Path(image_path).exists():
            print(f"[SKIP] Image not found: {image_path}")
            continue

        for cr in CR_LIST:
            for method_name, method_cfg in METHODS.items():
                row = run_one(image_name, image_path, cr, method_name, method_cfg)
                rows.append(row)

                # 每跑完一次就保存，防止中途出错数据丢失
                with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=[
                            "image",
                            "image_path",
                            "cr",
                            "method",
                            "hf_threshold",
                            "sampling",
                            "psnr",
                            "ssim",
                            "time_sec",
                            "output_dir"
                        ]
                    )
                    writer.writeheader()
                    writer.writerows(rows)

    print("\nFinished.")
    print("CSV saved to:", csv_path)


if __name__ == "__main__":
    main()