
# -*- coding: utf-8 -*-
"""
动态全息相位调制消融实验
Reviewer 1 - Technical novelty

D1: Fixed holographic phase
D2: Frozen plaintext-dependent phase
D3: Dynamic plaintext-dependent phase (Proposed)

不修改原始核心算法。
"""

import csv
from pathlib import Path
from contextlib import contextmanager

import cv2
import numpy as np
import matplotlib.pyplot as plt

import fdcs_dh_ref512 as base


# ==========================================================
# 1. 实验参数
# ==========================================================

IMAGE_LIST = [
    ("Cameraman", r"E:\Dataset\cameraman.tif"),
    ("Peppers", r"E:\Dataset\Peppers.tiff"),
    ("Boat", r"E:\Dataset\boat.512.tiff"),
    ("Baboon", r"E:\Dataset\Baboon.tiff"),
]

LFMR = 0.90

X0 = 0.123456
R = 3.99
SEED = 1234

N_TRIALS = 5

FISTA_LAM = 2e-3
FISTA_ITERS = 400

OUT_ROOT = Path("results_dynamic_hologram_ablation")

SAVE_IMAGES = True

MODELS = [
    "D1_Fixed",
    "D2_Frozen",
    "D3_Dynamic",
]

ORIGINAL_DYNAMIC_FUNC = base.dynamic_x0_from_offset


# ==========================================================
# 2. 临时切换动态全息初值生成函数
# ==========================================================

@contextmanager
def hologram_mode(fixed_x0=None):
    """
    fixed_x0=None:
        使用原始动态全息初值生成函数。

    fixed_x0为指定数值:
        固定全息初值，不随当前明文变化。

    实验结束后自动恢复原始函数。
    """

    old_func = base.dynamic_x0_from_offset

    try:
        if fixed_x0 is None:
            base.dynamic_x0_from_offset = ORIGINAL_DYNAMIC_FUNC
        else:
            def fixed_func(x0, offset):
                return float(fixed_x0)

            base.dynamic_x0_from_offset = fixed_func

        yield

    finally:
        base.dynamic_x0_from_offset = old_func


# ==========================================================
# 3. 调用原始加密算法
# ==========================================================

def encrypt_variant(img, model, frozen_x0):

    if model == "D1_Fixed":
        fixed_x0 = X0

    elif model == "D2_Frozen":
        fixed_x0 = frozen_x0

    elif model == "D3_Dynamic":
        fixed_x0 = None

    else:
        raise ValueError(f"Unknown model: {model}")

    with hologram_mode(fixed_x0):

        Hc, Phi, key = base.encrypt(
            img,
            cr=LFMR,
            x0=X0,
            r=R,
            seed=SEED
        )

    # 更新实验模型标识，不改变解密参数
    key["method"]["hologram_diffusion"] = model

    return Hc, Phi, key


# ==========================================================
# 4. 原论文一致的相位图转换方式
# ==========================================================

def phase_to_uint8(Hc):

    phase = np.angle(Hc)

    phase01 = (phase + np.pi) / (2.0 * np.pi)

    phase_img = np.clip(
        phase01 * 255.0,
        0,
        255
    ).astype(np.uint8)

    return phase_img


# ==========================================================
# 5. NPCR与UACI计算
# ==========================================================

def calculate_npcr_uaci(cipher1, cipher2):

    if cipher1.shape != cipher2.shape:
        raise ValueError("Ciphertext shapes do not match.")

    a = cipher1.astype(np.int16)
    b = cipher2.astype(np.int16)

    npcr = np.mean(a != b) * 100.0

    uaci = np.mean(
        np.abs(a - b) / 255.0
    ) * 100.0

    return float(npcr), float(uaci)


# ==========================================================
# 6. 复数密文相对变化量
# ==========================================================

def complex_relative_change(H1, H2):

    numerator = np.linalg.norm(H2 - H1)

    denominator = np.linalg.norm(H1)

    return float(
        numerator / max(denominator, 1e-15)
    )


# ==========================================================
# 7. 相位图信息熵
# ==========================================================

def calculate_entropy(img_u8):

    hist = np.bincount(
        img_u8.ravel(),
        minlength=256
    ).astype(np.float64)

    prob = hist / hist.sum()

    prob = prob[prob > 0]

    return float(
        -np.sum(prob * np.log2(prob))
    )


# ==========================================================
# 8. 获取单像素扰动位置
# ==========================================================

def get_perturbation_positions(shape, image_index):

    h, w = shape

    # 第一次采用中心像素
    center = (h // 2, w // 2)

    positions = [center]

    rng = np.random.default_rng(
        SEED + image_index * 1000
    )

    # 其余试验采用随机像素位置
    while len(positions) < N_TRIALS:

        row = int(rng.integers(0, h))
        col = int(rng.integers(0, w))

        position = (row, col)

        if position not in positions:
            positions.append(position)

    return positions


# ==========================================================
# 9. 单像素灰度扰动
# ==========================================================

def perturb_single_pixel(img, row, col):

    modified = img.copy()

    # 与原核心代码的哈希输入转换保持一致
    original_u8 = np.clip(
        img * 255.0,
        0,
        255
    ).astype(np.uint8)

    old_value = int(original_u8[row, col])

    if old_value < 255:
        new_value = old_value + 1
    else:
        new_value = old_value - 1

    modified[row, col] = new_value / 255.0

    # 避免浮点舍入导致哈希输入灰度值异常
    actual_value = int(
        np.clip(modified[row, col] * 255.0, 0, 255)
    )

    if actual_value != new_value:
        modified[row, col] = np.nextafter(
            modified[row, col],
            1.0
        )

    modified_u8 = np.clip(
        modified * 255.0,
        0,
        255
    ).astype(np.uint8)

    difference = (
        modified_u8.astype(np.int16)
        - original_u8.astype(np.int16)
    )

    changed_count = int(
        np.count_nonzero(difference)
    )

    if changed_count != 1:
        raise RuntimeError(
            "单像素扰动检查失败：变化像素数量不等于1。"
        )

    if abs(int(difference[row, col])) != 1:
        raise RuntimeError(
            "单像素扰动检查失败：灰度变化量不等于1。"
        )

    return modified, old_value, new_value


# ==========================================================
# 10. 调用原解密算法
# ==========================================================

def decrypt_variant(Hc, Phi, key):

    recovered = base.decrypt(
        Hc,
        Phi,
        key,
        fista_lam=FISTA_LAM,
        fista_iters=FISTA_ITERS
    )

    if not np.all(np.isfinite(recovered)):
        raise ValueError(
            "Recovered image contains NaN or Inf."
        )

    return recovered


# ==========================================================
# 11. 保存实验结果
# ==========================================================

def save_csv(path, rows):

    if not rows:
        return

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = list(rows[0].keys())

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def save_png(path, img):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = cv2.imwrite(
        str(path),
        img
    )

    if not success:
        raise IOError(
            f"Failed to save image: {path}"
        )


def save_reconstructed_image(path, img):

    img_u8 = np.clip(
        img * 255.0,
        0,
        255
    ).astype(np.uint8)

    save_png(path, img_u8)


# ==========================================================
# 12. 计算平均值和标准差
# ==========================================================

METRICS = [
    "NPCR",
    "UACI",
    "PSNR_original",
    "SSIM_original",
    "PSNR_perturbed",
    "SSIM_perturbed",
    "Entropy_original",
    "Entropy_perturbed",
    "Complex_relative_change",
    "Hologram_x0_change",
]


def summarize_group(group):

    result = {
        "N_trials": len(group)
    }

    for metric in METRICS:

        values = np.asarray(
            [float(row[metric]) for row in group],
            dtype=np.float64
        )

        result[metric + "_mean"] = float(
            np.mean(values)
        )

        result[metric + "_std"] = float(
            np.std(values, ddof=1)
            if len(values) > 1
            else 0.0
        )

    return result


def summarize_by_image(rows):

    output = []

    for image_name, _ in IMAGE_LIST:

        for model in MODELS:

            group = [
                row for row in rows
                if row["Image"] == image_name
                and row["Model"] == model
            ]

            if not group:
                continue

            result = {
                "Image": image_name,
                "Model": model,
                "LFMR": LFMR,
            }

            result.update(
                summarize_group(group)
            )

            output.append(result)

    return output


def summarize_overall(rows):

    output = []

    for model in MODELS:

        group = [
            row for row in rows
            if row["Model"] == model
        ]

        if not group:
            continue

        result = {
            "Model": model,
            "LFMR": LFMR,
        }

        result.update(
            summarize_group(group)
        )

        output.append(result)

    return output


# ==========================================================
# 13. 绘制实验对比图
# ==========================================================

def plot_metric(summary, metric, ideal_value, filename):

    labels = [
        "Fixed phase",
        "Frozen phase",
        "Dynamic phase"
    ]

    values = [
        row[metric + "_mean"]
        for row in summary
    ]

    errors = [
        row[metric + "_std"]
        for row in summary
    ]

    x = np.arange(len(values))

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 12

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    bars = ax.bar(
        x,
        values,
        yerr=errors,
        capsize=5,
        edgecolor="black",
        width=0.55,
        color=["#9DB4CE", "#BCBFC4", "#E5A77B"]
    )

    ax.axhline(
        ideal_value,
        color="red",
        linestyle="--",
        linewidth=1.2,
        label=f"Ideal reference: {ideal_value:.4f}%"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylabel(f"{metric} (%)")

    ax.set_ylim(
        0,
        max(
            max(
                v + e
                for v, e in zip(values, errors)
            ),
            ideal_value
        ) * 1.15
    )

    for bar, value, error in zip(
        bars,
        values,
        errors
    ):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + error + ax.get_ylim()[1] * 0.015,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=11
        )

    ax.legend(
        loc="best",
        fontsize=10
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        OUT_ROOT / f"{filename}.png",
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        OUT_ROOT / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# 14. 主实验程序
# ==========================================================

def main():

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    detail_rows = []

    # 检查图像路径，避免缺失图像导致统计不完整
    for name, path in IMAGE_LIST:

        if not Path(path).exists():

            raise FileNotFoundError(
                f"{name}图像不存在: {path}"
            )

    print("=" * 75)

    print("Dynamic hologram ablation experiment")

    print(f"LFMR = {LFMR}")

    print(f"Trials per image = {N_TRIALS}")

    print("=" * 75)

    for image_index, (image_name, image_path) in enumerate(
        IMAGE_LIST
    ):

        print("\n" + "=" * 75)

        print(f"Processing image: {image_name}")

        print("=" * 75)

        plain = base.read_gray_512(image_path)

        positions = get_perturbation_positions(
            plain.shape,
            image_index
        )

        # 根据原始图像生成动态全息初值
        original_offset = base.plaintext_hash_offset(
            plain
        )

        frozen_x0 = ORIGINAL_DYNAMIC_FUNC(
            X0,
            original_offset
        )

        # 同一图像下，各模型的原始加密结果只需计算一次
        original_results = {}

        for model in MODELS:

            Hc, Phi, key = encrypt_variant(
                plain,
                model,
                frozen_x0
            )

            recovered = decrypt_variant(
                Hc,
                Phi,
                key
            )

            phase_img = phase_to_uint8(Hc)

            original_results[model] = {
                "Hc": Hc,
                "Phi": Phi,
                "key": key,
                "phase": phase_img,
                "PSNR": float(
                    base.psnr(plain, recovered)
                ),
                "SSIM": float(
                    base.ssim(plain, recovered)
                ),
                "entropy": calculate_entropy(
                    phase_img
                )
            }

            if SAVE_IMAGES:

                save_dir = (
                    OUT_ROOT
                    / "images"
                    / image_name
                    / model
                )

                save_png(
                    save_dir / "original_cipher_phase.png",
                    phase_img
                )

                save_reconstructed_image(
                    save_dir / "original_decrypted.png",
                    recovered
                )

        # 检验D2与D3的原始密文是否一致
        H_frozen = original_results[
            "D2_Frozen"
        ]["Hc"]

        H_dynamic = original_results[
            "D3_Dynamic"
        ]["Hc"]

        if not np.array_equal(
            H_frozen,
            H_dynamic
        ):

            raise RuntimeError(
                "D2与D3的原始密文不一致，"
                "无法保证严格配对比较。"
            )

        # 每张图像进行5次单像素扰动试验
        for trial, (row, col) in enumerate(
            positions,
            start=1
        ):

            modified, old_value, new_value = (
                perturb_single_pixel(
                    plain,
                    row,
                    col
                )
            )

            modified_offset = (
                base.plaintext_hash_offset(
                    modified
                )
            )

            print(
                f"\nTrial {trial}/{N_TRIALS}, "
                f"position=({row}, {col}), "
                f"pixel={old_value}->{new_value}"
            )

            for model in MODELS:

                original = original_results[model]

                H1 = original["Hc"]
                phase1 = original["phase"]
                key1 = original["key"]

                H2, Phi2, key2 = encrypt_variant(
                    modified,
                    model,
                    frozen_x0
                )

                # 确认两个样本采用相同低频测量矩阵
                if not np.array_equal(
                    original["Phi"],
                    Phi2
                ):

                    raise RuntimeError(
                        "扰动前后低频采样矩阵发生变化。"
                    )

                phase2 = phase_to_uint8(H2)

                npcr, uaci = calculate_npcr_uaci(
                    phase1,
                    phase2
                )

                recovered2 = decrypt_variant(
                    H2,
                    Phi2,
                    key2
                )

                xh1 = float(
                    key1["dynamic_hologram"][
                        "x0_hologram"
                    ]
                )

                xh2 = float(
                    key2["dynamic_hologram"][
                        "x0_hologram"
                    ]
                )

                # 固定相位模型不应改变全息初值
                if model in [
                    "D1_Fixed",
                    "D2_Frozen"
                ]:

                    if xh1 != xh2:

                        raise RuntimeError(
                            "固定相位模型的全息初值发生变化。"
                        )

                relative_change = (
                    complex_relative_change(
                        H1,
                        H2
                    )
                )

                result = {
                    "Image": image_name,
                    "Model": model,
                    "LFMR": LFMR,
                    "Trial": trial,
                    "Row": row,
                    "Column": col,
                    "Original_pixel": old_value,
                    "Modified_pixel": new_value,

                    "Original_hash_offset":
                        original_offset,

                    "Modified_hash_offset":
                        modified_offset,

                    "Original_hologram_x0": xh1,

                    "Modified_hologram_x0": xh2,

                    "Hologram_x0_change":
                        abs(xh2 - xh1),

                    "NPCR": npcr,

                    "UACI": uaci,

                    "Complex_relative_change":
                        relative_change,

                    "PSNR_original":
                        original["PSNR"],

                    "SSIM_original":
                        original["SSIM"],

                    "PSNR_perturbed":
                        float(
                            base.psnr(
                                modified,
                                recovered2
                            )
                        ),

                    "SSIM_perturbed":
                        float(
                            base.ssim(
                                modified,
                                recovered2
                            )
                        ),

                    "Entropy_original":
                        original["entropy"],

                    "Entropy_perturbed":
                        calculate_entropy(
                            phase2
                        )
                }

                detail_rows.append(result)

                print(
                    f"{model:15s} | "
                    f"NPCR = {npcr:9.4f}% | "
                    f"UACI = {uaci:9.4f}% | "
                    f"PSNR = "
                    f"{result['PSNR_perturbed']:.4f} dB"
                )

                # 保存中心像素扰动试验的图片
                if SAVE_IMAGES and trial == 1:

                    save_dir = (
                        OUT_ROOT
                        / "images"
                        / image_name
                        / model
                    )

                    save_png(
                        save_dir
                        / "perturbed_cipher_phase.png",
                        phase2
                    )

                    phase_difference = np.abs(
                        phase2.astype(np.int16)
                        - phase1.astype(np.int16)
                    ).astype(np.uint8)

                    save_png(
                        save_dir
                        / "cipher_phase_difference.png",
                        phase_difference
                    )

                    save_reconstructed_image(
                        save_dir
                        / "perturbed_decrypted.png",
                        recovered2
                    )

                # 每完成一组立即保存，防止数据丢失
                save_csv(
                    OUT_ROOT
                    / "dynamic_hologram_detail.csv",
                    detail_rows
                )

    # ======================================================
    # 15. 检查试验数量
    # ======================================================

    expected_count = (
        len(IMAGE_LIST)
        * N_TRIALS
        * len(MODELS)
    )

    if len(detail_rows) != expected_count:

        raise RuntimeError(
            f"试验数量不完整: "
            f"{len(detail_rows)}/{expected_count}"
        )

    # ======================================================
    # 16. 保存统计结果
    # ======================================================

    by_image = summarize_by_image(
        detail_rows
    )

    overall = summarize_overall(
        detail_rows
    )

    save_csv(
        OUT_ROOT
        / "dynamic_hologram_by_image.csv",
        by_image
    )

    save_csv(
        OUT_ROOT
        / "dynamic_hologram_summary.csv",
        overall
    )

    # ======================================================
    # 17. 绘图
    # ======================================================

    # 独立均匀8-bit灰度变量的理论参考值
    ideal_npcr = 100.0 * (1.0 - 1.0 / 256.0)

    ideal_uaci = (
        100.0 * 257.0 / (3.0 * 256.0)
    )

    plot_metric(
        overall,
        "NPCR",
        ideal_npcr,
        "dynamic_hologram_NPCR"
    )

    plot_metric(
        overall,
        "UACI",
        ideal_uaci,
        "dynamic_hologram_UACI"
    )

    # ======================================================
    # 18. 控制台输出最终结果
    # ======================================================

    print("\n" + "=" * 90)

    print("FINAL ABLATION RESULTS")

    print("=" * 90)

    print(
        f"{'Model':<18}"
        f"{'NPCR (%)':>14}"
        f"{'UACI (%)':>14}"
        f"{'PSNR (dB)':>14}"
        f"{'SSIM':>14}"
    )

    for result in overall:

        print(
            f"{result['Model']:<18}"
            f"{result['NPCR_mean']:>14.4f}"
            f"{result['UACI_mean']:>14.4f}"
            f"{result['PSNR_original_mean']:>14.4f}"
            f"{result['SSIM_original_mean']:>14.4f}"
        )

    print("=" * 90)

    print(
        f"Completed experiments: "
        f"{len(detail_rows)}"
    )

    print(
        "Results saved to:",
        OUT_ROOT.resolve()
    )


if __name__ == "__main__":

    main()
