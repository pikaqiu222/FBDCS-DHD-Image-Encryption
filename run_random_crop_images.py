import csv
from pathlib import Path

import cv2
import numpy as np

import fdcs_dh_ref512 as base


# ==========================================
# 1. 实验参数
# ==========================================

IMAGE_LIST = [
    ("Cameraman", r"E:\Dataset\cameraman.tif"),
    ("Peppers", r"E:\Dataset\Peppers.tiff"),
    ("Boat", r"E:\Dataset\boat.512.tiff"),
    ("Baboon", r"E:\Dataset\Baboon.tiff"),
]

CROP_RATIOS = [0.05, 0.10, 0.20, 0.50]

CR = 0.90
X0 = 0.123456
R = 3.99
SEED = 1234

# 单独保存本次实验结果
OUT_DIR = Path(
    "results_revision_new/random_crop_images"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. 保存灰度图像
# ==========================================

def save_gray(path, image):

    image_u8 = np.clip(
        np.rint(image * 255.0),
        0, 255
    ).astype(np.uint8)

    if not cv2.imwrite(str(path), image_u8):
        raise IOError(f"Save failed: {path}")


# ==========================================
# 3. 保存密文相位图
# ==========================================

def save_phase(path, hologram, crop_mask=None):

    phase = np.angle(hologram)

    phase_u8 = np.clip(
        np.rint(
            (phase + np.pi)
            / (2 * np.pi) * 255.0
        ),
        0, 255
    ).astype(np.uint8)

    # 被裁剪的位置显示为黑色
    if crop_mask is not None:
        phase_u8[crop_mask] = 0

    if not cv2.imwrite(str(path), phase_u8):
        raise IOError(f"Save failed: {path}")


# ==========================================
# 4. 随机裁剪攻击
# ==========================================

def random_crop(Hc, ratio, seed):

    attacked = Hc.copy()

    rng = np.random.default_rng(seed)

    total = Hc.size
    count = int(round(total * ratio))

    indices = rng.choice(
        total,
        size=count,
        replace=False
    )

    crop_mask = np.zeros(
        Hc.shape, dtype=bool
    )

    crop_mask.flat[indices] = True

    attacked[crop_mask] = 0.0 + 0.0j

    return attacked, crop_mask


# ==========================================
# 5. 使用正确支撑掩膜进行条件重建
# ==========================================

def conditional_decrypt(
        attacked, Phi, key, masks):

    optical = key["optical"]

    x0_holo = key["dynamic_hologram"][
        "x0_hologram"
    ]

    r = key["logistic"]["r"]

    H_base = base.clear_2lsb_fixedpoint(
        attacked
    )

    fused_rec = base.hologram_inverse_to_fused(
        H_base,
        x0_holo,
        r,
        wavelength=optical["wavelength"],
        dx=optical["dx"],
        d1=optical["d1"],
        d2=optical["d2"],
        d3=optical["d3"]
    )

    meta = key["fused_meta"]

    nY = int(meta["nY"])
    nH = int(meta["nH"])

    flat = fused_rec.reshape(-1)

    Y = flat[:nY].reshape(
        tuple(key["Y_shape"])
    )

    Hvec = flat[nY:nY + nH]

    m, n = key["LL_shape"]
    sub_size = m * n

    LH = Hvec[:sub_size].reshape(m, n)

    HL = Hvec[
        sub_size:2 * sub_size
    ].reshape(m, n)

    HH = Hvec[
        2 * sub_size:3 * sub_size
    ].reshape(m, n)

    LH = LH * masks["LH_mask"]
    HL = HL * masks["HL_mask"]
    HH = HH * masks["HH_mask"]

    LL = base.cs_reconstruct_LL(
        Y,
        Phi,
        (m, n),
        lam=2e-3,
        iters=400
    )

    recovered = base.idwt2_haar(
        LL, LH, HL, HH
    )

    return np.clip(recovered, 0, 1)


# ==========================================
# 6. 主实验
# ==========================================

def main():

    results = []

    for image_name, image_path in IMAGE_LIST:

        if not Path(image_path).exists():
            print("Image not found:", image_path)
            continue

        print("\nProcessing:", image_name)

        image_dir = OUT_DIR / image_name

        encrypted_dir = image_dir / "encrypted"
        decrypted_dir = image_dir / "decrypted"

        encrypted_dir.mkdir(
            parents=True, exist_ok=True
        )

        decrypted_dir.mkdir(
            parents=True, exist_ok=True
        )

        # 读取原始图像
        plain = base.read_gray_512(image_path)

        # 原始算法加密
        Hc, Phi, key = base.encrypt(
            plain,
            cr=CR,
            x0=X0,
            r=R,
            seed=SEED
        )

        # 获取正确的高频支撑掩膜
        LL, LH, HL, HH = base.dwt2_haar(plain)

        th = base.threshold_and_mask(
            LH, HL, HH
        )

        masks = {
            "LH_mask": th["LH_mask"],
            "HL_mask": th["HL_mask"],
            "HH_mask": th["HH_mask"]
        }

        # 保存原始图像
        save_gray(
            image_dir / "original.png",
            plain
        )

        # 保存未裁剪加密图
        save_phase(
            encrypted_dir / "encrypted_original.png",
            Hc
        )

        # 分别进行四种比例的随机裁剪
        for ratio in CROP_RATIOS:

            tag = f"{int(ratio * 100):02d}"

            attacked, crop_mask = random_crop(
                Hc, ratio, SEED
            )

            # 单独保存裁剪后的加密图
            save_phase(
                encrypted_dir
                / f"encrypted_crop_{tag}.png",
                attacked,
                crop_mask
            )

            # 条件重建
            recovered = conditional_decrypt(
                attacked, Phi, key, masks
            )

            # 单独保存裁剪后的重建图
            save_gray(
                decrypted_dir
                / f"decrypted_crop_{tag}.png",
                recovered
            )

            # 计算评价指标
            psnr = base.psnr(
                plain, recovered
            )

            ssim = base.ssim(
                plain, recovered
            )

            results.append({
                "Image": image_name,
                "Cropping_ratio": ratio,
                "Actual_ratio": float(crop_mask.mean()),
                "Seed": SEED,
                "Condition": "Correct support masks",
                "PSNR": psnr,
                "SSIM": ssim
            })

            print(
                f"{image_name:10s} | "
                f"Crop={ratio * 100:5.1f}% | "
                f"PSNR={psnr:.4f} dB | "
                f"SSIM={ssim:.6f}"
            )

    # 保存实验数据
    if results:

        csv_path = (
            OUT_DIR / "random_crop_results.csv"
        )

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(results[0].keys())
            )

            writer.writeheader()
            writer.writerows(results)

    print("\nAll experiments completed.")
    print("Results:", OUT_DIR.resolve())


if __name__ == "__main__":
    main()