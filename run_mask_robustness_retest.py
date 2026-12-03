
# -*- coding: utf-8 -*-
"""
Reviewer 3 - Comment 4
Support mask robustness retest

1. Bottom cropping
2. Random cropping
3. Direct phase salt-and-pepper noise
4. Payload-preserved phase noise

The original encryption/decryption algorithm is unchanged.
"""

import csv
from pathlib import Path
from contextlib import contextmanager

import numpy as np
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

FISTA_LAM = 2e-3
FISTA_ITERS = 400

CROP_RATIOS = [0.05, 0.10, 0.20, 0.50]
NOISE_DENSITIES = [0.001, 0.01, 0.10, 0.50]

RANDOM_REPEATS = 5

# 是否保存每种攻击第一次试验的重建图像
SAVE_IMAGES = True

OUT_DIR = (
    Path(__file__).resolve().parent
    / "results_mask_robustness_retest"
)

MASK_NAMES = (
    "LH_mask",
    "HL_mask",
    "HH_mask",
)

NAN = float("nan")


# ==========================================================
# 2. CSV文件保存
# ==========================================================

def save_csv(path, rows):

    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    fields = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row
        )
    )

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


# ==========================================================
# 3. 捕获原始掩膜及真实加密比特流
# ==========================================================

def encrypt_capture(image):

    original_func = base.masks_compress_encrypt

    captured = {}

    def capture(masks, *args, **kwargs):

        captured["masks"] = {
            name: masks[name].copy()
            for name in MASK_NAMES
        }

        result = original_func(
            masks,
            *args,
            **kwargs
        )

        captured["bits"] = result["S_enc"]

        return result

    base.masks_compress_encrypt = capture

    try:

        cipher, phi, key = base.encrypt(
            image,
            cr=LFMR,
            x0=X0,
            r=R,
            seed=SEED
        )

    finally:

        base.masks_compress_encrypt = original_func

    ref_masks = captured["masks"]
    ref_bits = captured["bits"]

    # 验证未受攻击时的掩膜嵌入是否正确
    extracted_bits = base.extract_2lsb_fixedpoint(
        cipher,
        nbits=int(key["mask_plain_len"])
    )

    if extracted_bits != ref_bits:

        raise RuntimeError(
            "Baseline payload verification failed."
        )

    return cipher, phi, key, ref_masks, ref_bits


# ==========================================================
# 4. RLE解码安全检查
# ==========================================================

@contextmanager
def guarded_rle_decoder(key):

    """
    仅增加数组长度检查，防止攻击后的错误游程
    导致异常内存分配。

    不纠正错误，不替换掩膜，
    不改变合法比特流的解码结果。
    """

    original_func = base.rle_opt_decode

    expected_size = int(
        np.prod(key["LL_shape"])
    )

    def checked_decode(start, runs):

        if any(int(v) <= 0 for v in runs):

            raise ValueError(
                "Invalid run length."
            )

        total = sum(int(v) for v in runs)

        if total != expected_size:

            raise ValueError(
                f"Invalid RLE length: "
                f"{total}, expected {expected_size}"
            )

        return original_func(start, runs)

    base.rle_opt_decode = checked_decode

    try:

        yield

    finally:

        base.rle_opt_decode = original_func


# ==========================================================
# 5. 掩膜提取及解码
# ==========================================================

def decode_masks(bits, key):

    return base.masks_decrypt_decompress(
        bits,
        key["mask_meta"],
        int(key["mask_plain_len"]),
        key["logistic"]["x0"],
        key["logistic"]["r"]
    )


# ==========================================================
# 6. 掩膜评价指标
# ==========================================================

def calculate_ber(ref_bits, extracted_bits):

    if len(ref_bits) != len(extracted_bits):

        raise ValueError(
            "Bitstream lengths do not match."
        )

    errors = sum(
        a != b
        for a, b in zip(
            ref_bits,
            extracted_bits
        )
    )

    return errors, errors / len(ref_bits)


def calculate_mask_metrics(ref_masks, masks):

    ref = np.concatenate([
        ref_masks[name].ravel()
        for name in MASK_NAMES
    ]).astype(bool)

    rec = np.concatenate([
        masks[name].ravel()
        for name in MASK_NAMES
    ]).astype(bool)

    if ref.shape != rec.shape:

        raise ValueError(
            "Mask shapes do not match."
        )

    accuracy = float(
        np.mean(ref == rec)
    )

    intersection = np.count_nonzero(
        ref & rec
    )

    union = np.count_nonzero(
        ref | rec
    )

    iou = (
        intersection / union
        if union > 0
        else 1.0
    )

    exact = int(
        np.array_equal(ref, rec)
    )

    return accuracy, iou, exact


# ==========================================================
# 7. 底部裁剪攻击
# ==========================================================

def bottom_crop(cipher, ratio):

    attacked = cipher.copy()

    h, w = cipher.shape

    rows = int(round(h * ratio))

    attack_mask = np.zeros(
        cipher.shape,
        dtype=bool
    )

    if rows > 0:

        attacked[-rows:, :] = 0j
        attack_mask[-rows:, :] = True

    return attacked, attack_mask


# ==========================================================
# 8. 随机裁剪攻击
# ==========================================================

def random_crop(cipher, ratio, seed):

    rng = np.random.default_rng(seed)

    attacked = cipher.copy()

    n = cipher.size

    count = int(round(n * ratio))

    indices = rng.choice(
        n,
        size=count,
        replace=False
    )

    attacked.flat[indices] = 0j

    attack_mask = np.zeros(
        cipher.shape,
        dtype=bool
    )

    attack_mask.flat[indices] = True

    return attacked, attack_mask


# ==========================================================
# 9. 相位椒盐噪声攻击
# ==========================================================

def phase_noise(cipher, density, seed):

    """
    与原论文噪声相位定义保持一致：
    pepper: -pi
    salt: nextafter(pi, 0)

    仅修改被选中的复数采样点。
    未选中的采样点保持完全不变。
    被选中采样点的幅值在噪声注入时保持不变。
    """

    rng = np.random.default_rng(seed)

    attacked = cipher.copy()

    n = cipher.size

    count = int(round(n * density))

    indices = rng.choice(
        n,
        size=count,
        replace=False
    )

    rng.shuffle(indices)

    half = count // 2

    pepper_indices = indices[:half]
    salt_indices = indices[half:]

    pepper_amplitude = np.abs(
        cipher.flat[pepper_indices]
    )

    salt_amplitude = np.abs(
        cipher.flat[salt_indices]
    )

    attacked.flat[pepper_indices] = (
        pepper_amplitude
        * np.exp(-1j * np.pi)
    )

    salt_phase = np.nextafter(
        np.pi,
        0.0
    )

    attacked.flat[salt_indices] = (
        salt_amplitude
        * np.exp(1j * salt_phase)
    )

    attack_mask = np.zeros(
        cipher.shape,
        dtype=bool
    )

    attack_mask.flat[indices] = True

    # 确保未受攻击的复数采样点没有发生变化
    if not np.array_equal(
        attacked[~attack_mask],
        cipher[~attack_mask]
    ):

        raise RuntimeError(
            "Unselected ciphertext samples changed."
        )

    return attacked, attack_mask


# ==========================================================
# 10. 计算攻击与掩膜嵌入位置的重合率
# ==========================================================

def payload_overlap(attack_mask, payload_length):

    """
    核心代码采用：
    先嵌入实部，每个元素2 bit；
    再嵌入虚部，每个元素2 bit。
    """

    affected_real = np.repeat(
        attack_mask.ravel(),
        2
    )

    affected_imag = affected_real.copy()

    affected_bits = np.concatenate([
        affected_real,
        affected_imag
    ])

    affected_payload = affected_bits[
        :payload_length
    ]

    return float(
        np.mean(affected_payload)
    )


# ==========================================================
# 11. 逆全息传播
# ==========================================================

def inverse_hologram(cipher, key):

    cleared = base.clear_2lsb_fixedpoint(
        cipher
    )

    fused = base.hologram_inverse_to_fused(
        cleared,
        key["dynamic_hologram"]["x0_hologram"],
        key["logistic"]["r"],
        **key["optical"]
    )

    if not np.all(np.isfinite(fused)):

        raise ValueError(
            "Nonfinite inverse hologram."
        )

    return fused


# ==========================================================
# 12. 对照重建
# ==========================================================

def reconstruct(fused, phi, key, masks=None):

    """
    masks不为None：采用指定支撑掩膜。
    masks为None：不施加支撑掩膜约束。

    其他处理与原始解密算法保持一致。
    """

    flat = fused.reshape(-1)

    m, n = key["LL_shape"]

    sub_size = m * n

    ny = int(
        key["fused_meta"]["nY"]
    )

    nh = int(
        key["fused_meta"]["nH"]
    )

    if nh != 3 * sub_size:

        raise ValueError(
            "Unexpected high-frequency dimensions."
        )

    y = flat[:ny].reshape(
        tuple(key["Y_shape"])
    )

    hvec = flat[ny:ny + nh]

    lh = hvec[
        0:sub_size
    ].reshape(m, n)

    hl = hvec[
        sub_size:2 * sub_size
    ].reshape(m, n)

    hh = hvec[
        2 * sub_size:3 * sub_size
    ].reshape(m, n)

    if masks is not None:

        lh = lh * masks["LH_mask"]
        hl = hl * masks["HL_mask"]
        hh = hh * masks["HH_mask"]

    ll = base.cs_reconstruct_LL(
        y,
        phi,
        (m, n),
        lam=FISTA_LAM,
        iters=FISTA_ITERS
    )

    image = base.idwt2_haar(
        ll, lh, hl, hh
    )

    if not np.all(np.isfinite(image)):

        raise ValueError(
            "Nonfinite reconstructed image."
        )

    return np.clip(image, 0, 1)


# ==========================================================
# 13. PSNR与SSIM
# ==========================================================

def image_quality(original, recovered):

    if recovered is None:
        return NAN, NAN

    return (
        float(
            base.psnr(original, recovered)
        ),
        float(
            base.ssim(original, recovered)
        )
    )


# ==========================================================
# 14. 单次攻击综合评价
# ==========================================================

def evaluate(
    name,
    original,
    attacked,
    phi,
    key,
    ref_masks,
    ref_bits,
    attack_type,
    ratio,
    attack_mask,
    trial,
    seed
):

    row = {
        "Image": name,
        "LFMR": LFMR,
        "Attack": attack_type,
        "Target_ratio": ratio,
        "Actual_ratio": float(
            np.mean(attack_mask)
        ),
        "Trial": trial,
        "Seed": seed,

        "Payload_bits": len(ref_bits),

        "Payload_overlap_percent": (
            100 * payload_overlap(
                attack_mask,
                len(ref_bits)
            )
        ),

        "Bit_errors": 0,
        "BER_percent": NAN,

        "Mask_decode_success": 0,
        "Mask_accuracy_percent": NAN,
        "Mask_IoU": NAN,
        "Mask_exact": 0,

        "Direct_success": 0,
        "Direct_PSNR": NAN,
        "Direct_SSIM": NAN,

        "Correct_mask_PSNR": NAN,
        "Correct_mask_SSIM": NAN,

        "No_mask_PSNR": NAN,
        "No_mask_SSIM": NAN,

        "Mask_PSNR_gain": NAN,
        "Mask_SSIM_gain": NAN,

        "Correct_minus_direct_PSNR": NAN,

        "Mask_error": "",
        "Direct_error": "",
        "Control_error": "",
    }

    direct_image = None
    correct_image = None
    no_mask_image = None

    # ------------------------------------------------------
    # A. 直接从受攻击密文中提取掩膜比特流
    # ------------------------------------------------------

    extracted_bits = base.extract_2lsb_fixedpoint(
        attacked,
        nbits=len(ref_bits)
    )

    errors, ber = calculate_ber(
        ref_bits,
        extracted_bits
    )

    row["Bit_errors"] = errors
    row["BER_percent"] = ber * 100

    # ------------------------------------------------------
    # B. 掩膜真实解码及准确率
    # ------------------------------------------------------

    try:

        with guarded_rle_decoder(key):

            decoded_masks = decode_masks(
                extracted_bits,
                key
            )

        acc, iou, exact = calculate_mask_metrics(
            ref_masks,
            decoded_masks
        )

        row["Mask_decode_success"] = 1
        row["Mask_accuracy_percent"] = acc * 100
        row["Mask_IoU"] = iou
        row["Mask_exact"] = exact

    except Exception as e:

        row["Mask_error"] = str(e)

    # ------------------------------------------------------
    # C. 调用原始完整解密函数
    # ------------------------------------------------------

    try:

        with guarded_rle_decoder(key):

            direct_image = base.decrypt(
                attacked,
                phi,
                key,
                fista_lam=FISTA_LAM,
                fista_iters=FISTA_ITERS
            )

        if not np.all(np.isfinite(direct_image)):

            raise ValueError(
                "Nonfinite direct reconstruction."
            )

        p, s = image_quality(
            original,
            direct_image
        )

        row["Direct_success"] = 1
        row["Direct_PSNR"] = p
        row["Direct_SSIM"] = s

    except Exception as e:

        direct_image = None
        row["Direct_error"] = str(e)

    # ------------------------------------------------------
    # D. 正确掩膜与无掩膜对照重建
    # ------------------------------------------------------

    try:

        fused = inverse_hologram(
            attacked,
            key
        )

        # 使用原始正确掩膜
        correct_image = reconstruct(
            fused,
            phi,
            key,
            masks=ref_masks
        )

        p, s = image_quality(
            original,
            correct_image
        )

        row["Correct_mask_PSNR"] = p
        row["Correct_mask_SSIM"] = s

        # 不使用掩膜
        no_mask_image = reconstruct(
            fused,
            phi,
            key,
            masks=None
        )

        p, s = image_quality(
            original,
            no_mask_image
        )

        row["No_mask_PSNR"] = p
        row["No_mask_SSIM"] = s

        row["Mask_PSNR_gain"] = (
            row["Correct_mask_PSNR"]
            - row["No_mask_PSNR"]
        )

        row["Mask_SSIM_gain"] = (
            row["Correct_mask_SSIM"]
            - row["No_mask_SSIM"]
        )

        if row["Direct_success"] == 1:

            row["Correct_minus_direct_PSNR"] = (
                row["Correct_mask_PSNR"]
                - row["Direct_PSNR"]
            )

    except Exception as e:

        row["Control_error"] = str(e)

    # ------------------------------------------------------
    # E. 核对真实解密与正确掩膜对照结果
    # ------------------------------------------------------

    if (
        row["Mask_exact"] == 1
        and direct_image is not None
        and correct_image is not None
    ):

        if not np.allclose(
            direct_image,
            correct_image,
            rtol=1e-9,
            atol=1e-10
        ):

            raise RuntimeError(
                "Direct and correct-mask reconstructions "
                "differ despite exact mask recovery."
            )

    # ------------------------------------------------------
    # F. 保存图像
    # ------------------------------------------------------

    if SAVE_IMAGES and trial == 0:

        folder = (
            OUT_DIR
            / "images"
            / name
            / attack_type
            / str(ratio)
        )

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        if direct_image is not None:

            base.write_gray(
                str(folder / "direct.png"),
                direct_image
            )

        if correct_image is not None:

            base.write_gray(
                str(folder / "correct_mask.png"),
                correct_image
            )

        if no_mask_image is not None:

            base.write_gray(
                str(folder / "no_mask.png"),
                no_mask_image
            )

        # 攻击后的密文相位可视化
        phase = np.angle(attacked)

        phase01 = (
            (phase + np.pi)
            / (2 * np.pi)
        )

        base.write_gray(
            str(folder / "cipher_phase.png"),
            phase01
        )

    print(
        f"{name:10s} | "
        f"{attack_type:16s} | "
        f"{ratio:6.3f} | "
        f"trial={trial} | "
        f"BER={row['BER_percent']:8.4f}% | "
        f"Exact={row['Mask_exact']} | "
        f"Direct={row['Direct_success']} | "
        f"PSNR={row['Direct_PSNR']:8.4f} | "
        f"Correct={row['Correct_mask_PSNR']:8.4f} | "
        f"NoMask={row['No_mask_PSNR']:8.4f}"
    )

    return row


# ==========================================================
# 15. 单张图像的全部实验
# ==========================================================

def run_one_image(name, path):

    if not Path(path).is_file():

        raise FileNotFoundError(path)

    original = base.read_gray_512(path)

    cipher, phi, key, ref_masks, ref_bits = (
        encrypt_capture(original)
    )

    print("\n" + "=" * 100)
    print("Image:", name)
    print("Original shape:", original.shape)
    print("Cipher shape:", cipher.shape)
    print("Payload bits:", len(ref_bits))

    for mask_name in MASK_NAMES:

        print(
            mask_name,
            "keep ratio =",
            float(
                np.mean(ref_masks[mask_name])
            )
        )

    print("=" * 100)

    rows = []

    # 保存原始图像
    if SAVE_IMAGES:

        folder = OUT_DIR / "images" / name

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        base.write_gray(
            str(folder / "original.png"),
            original
        )

    # 统一评价入口
    def record(
        attacked,
        attack_type,
        ratio,
        attack_mask,
        trial,
        seed
    ):

        row = evaluate(
            name,
            original,
            attacked,
            phi,
            key,
            ref_masks,
            ref_bits,
            attack_type,
            ratio,
            attack_mask,
            trial,
            seed
        )

        rows.append(row)

    # ------------------------------------------------------
    # 实验1：无攻击基准
    # ------------------------------------------------------

    zero_mask = np.zeros(
        cipher.shape,
        dtype=bool
    )

    record(
        cipher.copy(),
        "Baseline",
        0.0,
        zero_mask,
        0,
        SEED
    )

    baseline = rows[-1]

    # 基准实验必须全部正确
    if (
        baseline["BER_percent"] != 0
        or baseline["Mask_exact"] != 1
        or baseline["Direct_success"] != 1
        or baseline["Control_error"]
    ):

        raise RuntimeError(
            f"{name}: baseline validation failed."
        )

    # ------------------------------------------------------
    # 实验2：底部裁剪
    # ------------------------------------------------------

    for ratio in CROP_RATIOS:

        attacked, mask = bottom_crop(
            cipher,
            ratio
        )

        record(
            attacked,
            "Bottom_crop",
            ratio,
            mask,
            0,
            SEED
        )

    # ------------------------------------------------------
    # 实验3：随机裁剪
    # ------------------------------------------------------

    for ratio in CROP_RATIOS:

        for trial in range(RANDOM_REPEATS):

            seed = SEED + trial

            attacked, mask = random_crop(
                cipher,
                ratio,
                seed
            )

            record(
                attacked,
                "Random_crop",
                ratio,
                mask,
                trial,
                seed
            )

    # ------------------------------------------------------
    # 实验4和5：噪声攻击
    # ------------------------------------------------------

    for density in NOISE_DENSITIES:

        for trial in range(RANDOM_REPEATS):

            seed = SEED + trial

            attacked, mask = phase_noise(
                cipher,
                density,
                seed
            )

            # 实验4：直接攻击完整复数密文
            record(
                attacked,
                "Direct_noise",
                density,
                mask,
                trial,
                seed
            )

            # 实验5：采用相同攻击位置，
            # 重新嵌入原始掩膜比特流，作为对照
            protected = base.embed_2lsb_fixedpoint(
                attacked.copy(),
                ref_bits
            )

            record(
                protected,
                "Protected_noise",
                density,
                mask,
                trial,
                seed
            )

    return rows


# ==========================================================
# 16. 统计平均值与标准差
# ==========================================================

def finite_values(rows, key):

    values = np.asarray(
        [float(r[key]) for r in rows],
        dtype=np.float64
    )

    return values[np.isfinite(values)]


def mean_value(rows, key):

    values = finite_values(rows, key)

    if len(values) == 0:
        return NAN

    return float(np.mean(values))


def std_value(rows, key):

    values = finite_values(rows, key)

    if len(values) < 2:
        return NAN

    return float(
        np.std(values, ddof=1)
    )


# ==========================================================
# 17. 汇总实验数据
# ==========================================================

def summarize(rows, by_image=False):

    groups = {}

    for row in rows:

        group_key = (
            row["Attack"],
            row["Target_ratio"]
        )

        if by_image:

            group_key = (
                row["Image"],
                *group_key
            )

        groups.setdefault(
            group_key, []
        ).append(row)

    summaries = []

    for group_key, items in groups.items():

        if by_image:

            image_name, attack, ratio = group_key

        else:

            attack, ratio = group_key
            image_name = "All_images"

        n = len(items)

        decode_count = sum(
            r["Mask_decode_success"]
            for r in items
        )

        exact_count = sum(
            r["Mask_exact"]
            for r in items
        )

        success_count = sum(
            r["Direct_success"]
            for r in items
        )

        total_bits = sum(
            r["Payload_bits"]
            for r in items
        )

        total_errors = sum(
            r["Bit_errors"]
            for r in items
        )

        # 只有实际解密失败的试验
        failed = [
            r for r in items
            if r["Direct_success"] == 0
        ]

        summary = {
            "Image": image_name,
            "Attack": attack,
            "Ratio": ratio,

            "N_trials": n,

            "Actual_ratio_mean": mean_value(
                items, "Actual_ratio"
            ),

            "Payload_overlap_mean_percent": mean_value(
                items,
                "Payload_overlap_percent"
            ),

            "BER_mean_percent": mean_value(
                items,
                "BER_percent"
            ),

            "BER_std_percent": std_value(
                items,
                "BER_percent"
            ),

            "BER_pooled_percent": (
                100 * total_errors / total_bits
            ),

            "Mask_decode_count": decode_count,

            "Mask_decode_rate_percent": (
                100 * decode_count / n
            ),

            "Mask_accuracy_valid_mean_percent": (
                mean_value(
                    items,
                    "Mask_accuracy_percent"
                )
            ),

            "Mask_accuracy_valid_count": len(
                finite_values(
                    items,
                    "Mask_accuracy_percent"
                )
            ),

            "Mask_IoU_valid_mean": mean_value(
                items,
                "Mask_IoU"
            ),

            "Exact_mask_count": exact_count,

            "Exact_mask_rate_percent": (
                100 * exact_count / n
            ),

            "Direct_success_count": success_count,

            "Direct_success_rate_percent": (
                100 * success_count / n
            ),

            "Direct_PSNR_mean": mean_value(
                items,
                "Direct_PSNR"
            ),

            "Direct_PSNR_std": std_value(
                items,
                "Direct_PSNR"
            ),

            "Direct_SSIM_mean": mean_value(
                items,
                "Direct_SSIM"
            ),

            "Correct_mask_PSNR_mean": mean_value(
                items,
                "Correct_mask_PSNR"
            ),

            "Correct_mask_SSIM_mean": mean_value(
                items,
                "Correct_mask_SSIM"
            ),

            "No_mask_PSNR_mean": mean_value(
                items,
                "No_mask_PSNR"
            ),

            "No_mask_SSIM_mean": mean_value(
                items,
                "No_mask_SSIM"
            ),

            "Mask_PSNR_gain_mean": mean_value(
                items,
                "Mask_PSNR_gain"
            ),

            "Mask_SSIM_gain_mean": mean_value(
                items,
                "Mask_SSIM_gain"
            ),

            "Correct_minus_direct_PSNR_mean": (
                mean_value(
                    items,
                    "Correct_minus_direct_PSNR"
                )
            ),

            "Failed_trial_count": len(failed),

            "Failed_no_mask_PSNR_mean": mean_value(
                failed,
                "No_mask_PSNR"
            ),

            "Failed_no_mask_SSIM_mean": mean_value(
                failed,
                "No_mask_SSIM"
            ),

            "Control_valid_count": len(
                finite_values(
                    items,
                    "Mask_PSNR_gain"
                )
            ),
        }

        summaries.append(summary)

    return summaries


# ==========================================================
# 18. 主程序
# ==========================================================

def main():

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_rows = []

    for name, path in IMAGE_LIST:

        rows = run_one_image(
            name,
            path
        )

        all_rows.extend(rows)

        # 每完成一张图像立即保存结果
        save_csv(
            OUT_DIR / "robustness_detail.csv",
            all_rows
        )

        save_csv(
            OUT_DIR / "robustness_summary.csv",
            summarize(all_rows)
        )

        save_csv(
            OUT_DIR / "robustness_by_image.csv",
            summarize(
                all_rows,
                by_image=True
            )
        )

    print("\n" + "=" * 100)
    print("All experiments completed.")
    print("Total trials:", len(all_rows))
    print("Output directory:", OUT_DIR)
    print("=" * 100)

    for row in summarize(all_rows):

        print(
            f"{row['Attack']:16s} | "
            f"ratio={row['Ratio']:6.3f} | "
            f"N={row['N_trials']:3d} | "
            f"BER={row['BER_mean_percent']:.4f}% | "
            f"Exact="
            f"{row['Exact_mask_rate_percent']:.2f}% | "
            f"Success="
            f"{row['Direct_success_rate_percent']:.2f}% | "
            f"Gain="
            f"{row['Mask_PSNR_gain_mean']:.4f} dB"
        )


if __name__ == "__main__":

    main()
