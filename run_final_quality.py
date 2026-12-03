# -*- coding: utf-8 -*-
"""
Run final reconstruction-quality experiments.

Images:
    Lena, Baboon, Cameraman, Peppers, Boat

CR:
    1.00, 0.95, 0.90, 0.85, 0.80

Output:
    results_final_quality/final_quality_results.csv
"""

import csv
import time
from pathlib import Path

import numpy as np

import fdcs_dh_ref512 as base


IMAGE_LIST = [
    ("lena", r"E:\Dataset\lena.tif"),
    ("baboon", r"E:\Dataset\Baboon.tiff"),
    ("cameraman", r"E:\Dataset\cameraman.tif"),
    ("peppers", r"E:\Dataset\Peppers.tiff"),
    ("boat", r"E:\Dataset\boat.512.tiff"),
]

CR_LIST = [1.00, 0.95, 0.90, 0.85, 0.80]

X0 = 0.123456
R = 3.99
SEED = 1234

OUT_ROOT = Path("results_final_quality")


def cr_to_tag(cr: float) -> str:
    return f"cr{int(round(cr * 100)):03d}"


def run_one(image_name: str, image_path: str, cr: float):
    cr_tag = cr_to_tag(cr)
    prefix = f"{image_name}_{cr_tag}_final"

    root_dir = OUT_ROOT / prefix
    enc_dir = root_dir / "encrypted"
    dec_dir = root_dir / "decrypted"
    key_dir = root_dir / "keys"

    enc_dir.mkdir(parents=True, exist_ok=True)
    dec_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)

    plain = base.read_gray_512(image_path)

    t0 = time.perf_counter()

    Hc, Phi, key = base.encrypt(
        plain,
        cr=cr,
        x0=X0,
        r=R,
        seed=SEED
    )

    cipher_path = enc_dir / f"{prefix}_cipher_hologram.npy"
    phi_path = key_dir / f"{prefix}_Phi.npy"
    key_path = key_dir / f"{prefix}_keystruct.json"
    dec_path = dec_dir / f"{prefix}_dec.png"

    np.save(str(cipher_path), Hc)
    np.save(str(phi_path), Phi)

    import json
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(key, f, ensure_ascii=False, indent=2)

    base.save_cipher_visualizations(Hc, str(enc_dir / prefix))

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
        f"{image_name:10s} | {cr_tag} | "
        f"PSNR={psnr_value:.4f} | SSIM={ssim_value:.6f} | "
        f"time={elapsed:.2f}s"
    )

    return {
        "image": image_name,
        "image_path": image_path,
        "cr": cr,
        "psnr": psnr_value,
        "ssim": ssim_value,
        "time_sec": elapsed,
        "output_dir": str(root_dir),
    }


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    csv_path = OUT_ROOT / "final_quality_results.csv"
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
                        "psnr",
                        "ssim",
                        "time_sec",
                        "output_dir",
                    ]
                )
                writer.writeheader()
                writer.writerows(rows)

    print("\nFinished.")
    print("CSV saved to:", csv_path)


if __name__ == "__main__":
    main()