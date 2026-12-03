# -*- coding: utf-8 -*-
"""
Key sensitivity experiment for fdcs_dh_ref512.py

Test:
1. Correct key decryption
2. Wrong dynamic hologram key: x0_hologram + 1e-14
3. Wrong r key: r + 1e-12

Output:
    results_key_sensitivity/key_sensitivity_results.csv
    results_key_sensitivity/<image_name>_cr090/
"""

import csv
import json
import copy
import time
from pathlib import Path

import numpy as np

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

CR = 0.90

X0 = 0.123456
R = 3.99
SEED = 1234

EPS_X0 = 1e-14
EPS_R = 1e-12

OUT_ROOT = Path("results_key_sensitivity")


# =========================
# Helper functions
# =========================

def cr_to_tag(cr: float) -> str:
    return f"cr{int(round(cr * 100)):03d}"


def safe_metric(plain, dec):
    """
    计算 PSNR / SSIM。如果错误密钥导致解密失败，则返回 None。
    """
    if dec is None:
        return None, None

    try:
        psnr_value = float(base.psnr(plain, dec))
        ssim_value = float(base.ssim(plain, dec))
        return psnr_value, ssim_value
    except Exception:
        return None, None


def make_wrong_hologram_x0_key(key: dict, eps: float) -> dict:
    """
    只扰动动态全息相位初值 x0_hologram。
    这是最干净的密钥敏感性测试，不影响 mask 解压流程。
    """
    wrong_key = copy.deepcopy(key)

    if "dynamic_hologram" in wrong_key and "x0_hologram" in wrong_key["dynamic_hologram"]:
        x = float(wrong_key["dynamic_hologram"]["x0_hologram"])
        wrong_key["dynamic_hologram"]["x0_hologram"] = float((x + eps) % 1.0)
    else:
        # 兼容旧版本，没有 dynamic_hologram 时直接扰动 logistic x0
        x = float(wrong_key["logistic"]["x0"])
        wrong_key["logistic"]["x0"] = float((x + eps) % 1.0)

    return wrong_key


def make_wrong_r_key(key: dict, eps: float) -> dict:
    """
    扰动 r。该错误会同时影响 mask 解密和全息逆变换，
    可能导致解密失败。失败本身也说明密钥敏感。
    """
    wrong_key = copy.deepcopy(key)
    wrong_key["logistic"]["r"] = float(wrong_key["logistic"]["r"] + eps)
    return wrong_key


def try_decrypt(Hc, Phi, key, plain, out_path: Path):
    """
    尝试解密并保存图像。
    """
    try:
        dec = base.decrypt(
            Hc,
            Phi,
            key,
            fista_lam=2e-3,
            fista_iters=400
        )

        base.write_gray(str(out_path), dec)

        psnr_value, ssim_value = safe_metric(plain, dec)

        return {
            "success": True,
            "psnr": psnr_value,
            "ssim": ssim_value,
            "error": "",
            "output_path": str(out_path),
        }

    except Exception as e:
        return {
            "success": False,
            "psnr": None,
            "ssim": None,
            "error": str(e),
            "output_path": "",
        }


# =========================
# Run one image
# =========================

def run_one(image_name: str, image_path: str):
    cr_tag = cr_to_tag(CR)
    prefix = f"{image_name}_{cr_tag}_key_sensitivity"

    root_dir = OUT_ROOT / prefix
    enc_dir = root_dir / "encrypted"
    dec_dir = root_dir / "decrypted"
    key_dir = root_dir / "keys"

    enc_dir.mkdir(parents=True, exist_ok=True)
    dec_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)

    plain = base.read_gray_512(image_path)

    t0 = time.perf_counter()

    # 正确加密
    Hc, Phi, key = base.encrypt(
        plain,
        cr=CR,
        x0=X0,
        r=R,
        seed=SEED
    )

    # 保存密文和 key
    cipher_path = enc_dir / f"{prefix}_cipher_hologram.npy"
    phi_path = key_dir / f"{prefix}_Phi.npy"
    key_path = key_dir / f"{prefix}_correct_keystruct.json"

    np.save(str(cipher_path), Hc)
    np.save(str(phi_path), Phi)

    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(key, f, ensure_ascii=False, indent=2)

    base.save_cipher_visualizations(Hc, str(enc_dir / prefix))

    # 1. 正确密钥解密
    correct_path = dec_dir / f"{prefix}_correct_dec.png"
    correct_result = try_decrypt(Hc, Phi, key, plain, correct_path)

    # 2. 错误 x0_hologram 解密
    wrong_x0_key = make_wrong_hologram_x0_key(key, EPS_X0)
    wrong_x0_key_path = key_dir / f"{prefix}_wrong_x0_hologram_keystruct.json"

    with open(wrong_x0_key_path, "w", encoding="utf-8") as f:
        json.dump(wrong_x0_key, f, ensure_ascii=False, indent=2)

    wrong_x0_path = dec_dir / f"{prefix}_wrong_x0_hologram_dec.png"
    wrong_x0_result = try_decrypt(Hc, Phi, wrong_x0_key, plain, wrong_x0_path)

    # 3. 错误 r 解密
    wrong_r_key = make_wrong_r_key(key, EPS_R)
    wrong_r_key_path = key_dir / f"{prefix}_wrong_r_keystruct.json"

    with open(wrong_r_key_path, "w", encoding="utf-8") as f:
        json.dump(wrong_r_key, f, ensure_ascii=False, indent=2)

    wrong_r_path = dec_dir / f"{prefix}_wrong_r_dec.png"
    wrong_r_result = try_decrypt(Hc, Phi, wrong_r_key, plain, wrong_r_path)

    elapsed = time.perf_counter() - t0

    print("============================================================")
    print(f"{image_name} | CR={CR}")
    print("Correct key:")
    print(f"  success={correct_result['success']} | PSNR={correct_result['psnr']} | SSIM={correct_result['ssim']}")
    print(f"Wrong x0_hologram + {EPS_X0}:")
    print(f"  success={wrong_x0_result['success']} | PSNR={wrong_x0_result['psnr']} | SSIM={wrong_x0_result['ssim']} | error={wrong_x0_result['error']}")
    print(f"Wrong r + {EPS_R}:")
    print(f"  success={wrong_r_result['success']} | PSNR={wrong_r_result['psnr']} | SSIM={wrong_r_result['ssim']} | error={wrong_r_result['error']}")
    print(f"time={elapsed:.2f}s")

    return {
        "image": image_name,
        "image_path": image_path,
        "cr": CR,

        "correct_success": correct_result["success"],
        "correct_psnr": correct_result["psnr"],
        "correct_ssim": correct_result["ssim"],

        "wrong_x0_eps": EPS_X0,
        "wrong_x0_success": wrong_x0_result["success"],
        "wrong_x0_psnr": wrong_x0_result["psnr"],
        "wrong_x0_ssim": wrong_x0_result["ssim"],
        "wrong_x0_error": wrong_x0_result["error"],

        "wrong_r_eps": EPS_R,
        "wrong_r_success": wrong_r_result["success"],
        "wrong_r_psnr": wrong_r_result["psnr"],
        "wrong_r_ssim": wrong_r_result["ssim"],
        "wrong_r_error": wrong_r_result["error"],

        "output_dir": str(root_dir),
        "time_sec": elapsed,
    }


# =========================
# Main
# =========================

def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    csv_path = OUT_ROOT / "key_sensitivity_results.csv"

    rows = []

    for image_name, image_path in IMAGE_LIST:
        if not Path(image_path).exists():
            print(f"[SKIP] Image not found: {image_path}")
            continue

        row = run_one(image_name, image_path)
        rows.append(row)

        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "image",
                    "image_path",
                    "cr",

                    "correct_success",
                    "correct_psnr",
                    "correct_ssim",

                    "wrong_x0_eps",
                    "wrong_x0_success",
                    "wrong_x0_psnr",
                    "wrong_x0_ssim",
                    "wrong_x0_error",

                    "wrong_r_eps",
                    "wrong_r_success",
                    "wrong_r_psnr",
                    "wrong_r_ssim",
                    "wrong_r_error",

                    "output_dir",
                    "time_sec",
                ]
            )
            writer.writeheader()
            writer.writerows(rows)

    print("\nFinished.")
    print("CSV saved to:", csv_path)


if __name__ == "__main__":
    main()