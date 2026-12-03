# -*- coding: utf-8 -*-

import copy
import csv
from pathlib import Path

import numpy as np
import fdcs_dh_ref512 as base

from revision_common import decode_masks_safe


# =========================
# 1. 实验参数
# =========================

IMAGE_LIST = [
    ("Peppers", r"E:\Dataset\Peppers.tiff"),
    ("Boat", r"E:\Dataset\boat.512.tiff"),
    ("Baboon", r"E:\Dataset\Baboon.tiff"),
]

LFMR = 0.90

X0 = 0.123456
R = 3.99
SEED = 1234

DELTAS = [
    0,
    1e-15,
    1e-14,
    1e-13,
    1e-12,
    1e-10,
    1e-8,
]

MASK_NAMES = [
    "LH_mask",
    "HL_mask",
    "HH_mask",
]

OUT_DIR = Path(
    "results_revision_new/mask_security"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================
# 2. 获取参考掩膜
# =========================

def reference_masks(img):

    LL, LH, HL, HH = base.dwt2_haar(img)

    result = base.threshold_and_mask(
        LH, HL, HH
    )

    return {
        name: result[name]
        for name in MASK_NAMES
    }


# =========================
# 3. 掩膜准确率
# =========================

def mask_accuracy(reference, recovered):

    correct = 0
    total = 0

    for name in MASK_NAMES:

        a = reference[name]
        b = recovered[name]

        correct += np.sum(a == b)
        total += a.size

    return float(correct / total)


# =========================
# 4. 进行实验
# =========================

rows = []

for image_name, image_path in IMAGE_LIST:

    print("\n" + "=" * 60)
    print("Image:", image_name)

    img = base.read_gray_512(image_path)

    ref_masks = reference_masks(img)

    Hc, Phi, key = base.encrypt(
        img,
        cr=LFMR,
        x0=X0,
        r=R,
        seed=SEED
    )

    length = int(key["mask_plain_len"])

    # 从真实密文中提取加密掩膜
    encrypted_bits = base.extract_2lsb_fixedpoint(
        Hc,
        nbits=length
    )

    # 正确混沌序列
    correct_sequence = base.logistic_bits(
        X0,
        R,
        length,
        discard=15000
    )

    for delta in DELTAS:

        wrong_x0 = X0 + delta

        test_key = copy.deepcopy(key)

        # 仅修改掩膜解密密钥
        test_key["logistic"]["x0"] = wrong_x0

        wrong_sequence = base.logistic_bits(
            wrong_x0,
            R,
            length,
            discard=15000
        )

        # 正确与错误解密比特流的错误率
        ber = float(
            np.mean(
                correct_sequence != wrong_sequence
            )
        )

        row = {
            "Image": image_name,
            "LFMR": LFMR,
            "Delta": delta,
            "BER": ber,
            "Mask_accuracy": np.nan,
            "Decode_success": 0,
            "Mask_exact": 0,
            "Error": "",
        }

        try:

            recovered_masks = decode_masks_safe(
                encrypted_bits,
                test_key
            )

            accuracy = mask_accuracy(
                ref_masks,
                recovered_masks
            )

            row["Mask_accuracy"] = accuracy

            row["Decode_success"] = 1

            row["Mask_exact"] = int(
                all(
                    np.array_equal(
                        ref_masks[name],
                        recovered_masks[name]
                    )
                    for name in MASK_NAMES
                )
            )

        except Exception as exc:

            row["Error"] = str(exc)

        rows.append(row)

        print(
            f"Delta={delta:.1e} | "
            f"BER={ber:.6f} | "
            f"Accuracy={row['Mask_accuracy']} | "
            f"Success={row['Decode_success']} | "
            f"Exact={row['Mask_exact']}"
        )


# =========================
# 5. 保存实验结果
# =========================

csv_path = (
    OUT_DIR / "mask_security_results.csv"
)

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "Image",
            "LFMR",
            "Delta",
            "BER",
            "Mask_accuracy",
            "Decode_success",
            "Mask_exact",
            "Error",
        ]
    )

    writer.writeheader()
    writer.writerows(rows)

print("\nFinished.")
print("Saved:", csv_path)