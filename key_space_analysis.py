# -*- coding: utf-8 -*-
"""
Key space analysis for the proposed image encryption scheme.

This script estimates the key space from two parts:
1. Chaotic key space:
   x0, x0_hologram, r

2. Optical Fresnel key space:
   wavelength, dx, d1, d2, d3

Run:
    python key_space_analysis.py

Output:
    results_key_space/key_space_analysis.txt
"""

import math
from pathlib import Path


def main():
    out_dir = Path("results_key_space")
    out_dir.mkdir(parents=True, exist_ok=True)

    # =========================
    # 1. Chaotic key parameters
    # =========================
    # x0 and x0_hologram belong to (0, 1)
    # effective key resolution: 1e-14
    x0_range = 1.0
    x0_resolution = 1e-14
    x0_choices = x0_range / x0_resolution

    x0_holo_range = 1.0
    x0_holo_resolution = 1e-14
    x0_holo_choices = x0_holo_range / x0_holo_resolution

    # Logistic chaotic behavior is usually considered in r ∈ (3.57, 4)
    # effective key resolution: 1e-12
    r_range = 4.0 - 3.57
    r_resolution = 1e-12
    r_choices = r_range / r_resolution

    chaotic_key_space = x0_choices * x0_holo_choices * r_choices
    chaotic_log10 = math.log10(chaotic_key_space)
    chaotic_log2 = math.log2(chaotic_key_space)

    # =========================
    # 2. Optical Fresnel parameters
    # =========================
    # Following common optical encryption key-space estimation:
    # wavelength: 10^9
    # dx:         10^3
    # d1,d2,d3:  10^3 each
    wavelength_choices = 10 ** 9
    dx_choices = 10 ** 3
    d1_choices = 10 ** 3
    d2_choices = 10 ** 3
    d3_choices = 10 ** 3

    optical_key_space = (
        wavelength_choices
        * dx_choices
        * d1_choices
        * d2_choices
        * d3_choices
    )

    optical_log10 = math.log10(optical_key_space)
    optical_log2 = math.log2(optical_key_space)

    # =========================
    # 3. Total key space
    # =========================
    total_key_space = chaotic_key_space * optical_key_space
    total_log10 = math.log10(total_key_space)
    total_log2 = math.log2(total_key_space)

    txt_path = out_dir / "key_space_analysis.txt"

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Key Space Analysis\n")
        f.write("==================\n\n")

        f.write("1. Chaotic key parameters\n")
        f.write("-------------------------\n")
        f.write("The chaotic key parameters include:\n")
        f.write(" - x0\n")
        f.write(" - x0_hologram\n")
        f.write(" - r\n\n")

        f.write("According to the key sensitivity experiments:\n")
        f.write(" - x0_hologram is sensitive to a perturbation of 1e-14.\n")
        f.write(" - r is sensitive to a perturbation of 1e-12.\n\n")

        f.write("Therefore, the effective key resolutions are set as:\n")
        f.write(f" - x0 resolution: {x0_resolution:.0e}\n")
        f.write(f" - x0_hologram resolution: {x0_holo_resolution:.0e}\n")
        f.write(f" - r resolution: {r_resolution:.0e}\n\n")

        f.write("The chaotic key space is estimated as:\n")
        f.write("Kc = 10^14 × 10^14 × (0.43 × 10^12)\n")
        f.write(f"Kc = {chaotic_key_space:.4e}\n")
        f.write(f"Kc ≈ 10^{chaotic_log10:.2f}\n")
        f.write(f"Kc ≈ 2^{chaotic_log2:.2f}\n\n")

        f.write("2. Optical Fresnel key parameters\n")
        f.write("---------------------------------\n")
        f.write("The optical Fresnel key parameters include:\n")
        f.write(" - wavelength λ\n")
        f.write(" - sampling interval dx\n")
        f.write(" - propagation distance d1\n")
        f.write(" - propagation distance d2\n")
        f.write(" - propagation distance d3\n\n")

        f.write("The optical key space is estimated as:\n")
        f.write("Ko = 10^9 × 10^3 × 10^3 × 10^3 × 10^3\n")
        f.write(f"Ko = {optical_key_space:.4e}\n")
        f.write(f"Ko ≈ 10^{optical_log10:.2f}\n")
        f.write(f"Ko ≈ 2^{optical_log2:.2f}\n\n")

        f.write("3. Total key space\n")
        f.write("------------------\n")
        f.write("K = Kc × Ko\n")
        f.write("K = (4.3 × 10^39) × 10^21\n")
        f.write(f"K = {total_key_space:.4e}\n")
        f.write(f"K ≈ 10^{total_log10:.2f}\n")
        f.write(f"K ≈ 2^{total_log2:.2f}\n\n")

        f.write("Conclusion:\n")
        f.write(
            f"The total key space of the proposed scheme is approximately "
            f"2^{total_log2:.2f}, which is much larger than 2^100. "
            "Therefore, the proposed scheme has sufficient resistance "
            "against brute-force attacks.\n"
        )

    print("Finished.")
    print("Saved to:", txt_path)
    print()
    print("Chaotic key space:")
    print(f"  Kc = {chaotic_key_space:.4e}")
    print(f"  Kc ≈ 2^{chaotic_log2:.2f}")
    print()
    print("Optical key space:")
    print(f"  Ko = {optical_key_space:.4e}")
    print(f"  Ko ≈ 2^{optical_log2:.2f}")
    print()
    print("Total key space:")
    print(f"  K = {total_key_space:.4e}")
    print(f"  K ≈ 2^{total_log2:.2f}")


if __name__ == "__main__":
    main()