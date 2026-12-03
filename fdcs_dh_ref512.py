import json
import math
import heapq
import hashlib
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Optional
from skimage.metrics import structural_similarity as skimage_ssim
import numpy as np
import cv2
import pywt
from scipy.fft import fft2, ifft2



# =========================
# Basic metrics (optional)
# =========================
def psnr(img01_a: np.ndarray, img01_b: np.ndarray) -> float:
    a = np.clip(img01_a, 0, 1)
    b = np.clip(img01_b, 0, 1)
    mse = np.mean((a - b) ** 2)
    if mse < 1e-12:
        return 99.0
    return 10 * np.log10(1.0 / mse)


def ssim(img01_a: np.ndarray, img01_b: np.ndarray) -> float:
    a = np.clip(img01_a, 0, 1).astype(np.float64)
    b = np.clip(img01_b, 0, 1).astype(np.float64)
    return float(skimage_ssim(a, b, data_range=1.0))


# =========================
# Logistic map utilities
# =========================
def logistic_seq(x0: float, r: float, n: int, discard: int = 1000) -> np.ndarray:
    x = float(x0)
    out = np.empty(n + discard, dtype=np.float64)
    for i in range(n + discard):
        x = r * x * (1.0 - x)
        out[i] = x
    return out[discard:]
def plaintext_hash_offset(img01: np.ndarray) -> float:
    """
    根据明文图像生成动态扰动因子。
    明文只要改变 1 个像素，该 offset 就会发生明显变化。
    """
    img_u8 = np.clip(img01 * 255.0, 0, 255).astype(np.uint8)
    digest = hashlib.sha256(img_u8.tobytes()).digest()

    # 取前 8 字节转成整数
    val = int.from_bytes(digest[:8], byteorder="big", signed=False)

    # 映射到 (0, 1)
    offset = (val % (10 ** 12)) / float(10 ** 12)

    # 避免 offset 太靠近 0
    offset = 1e-6 + 0.999998 * offset

    return float(offset)


def dynamic_x0_from_offset(x0: float, offset: float) -> float:
    """
    将原始 x0 和明文 hash offset 组合成动态初值。
    """
    x_dyn = (float(x0) + float(offset)) % 1.0

    if x_dyn < 1e-6:
        x_dyn += 1e-6
    if x_dyn > 1.0 - 1e-6:
        x_dyn = 1.0 - 1e-6

    return float(x_dyn)


def logistic_bits(x0: float, r: float, nbits: int, discard: int = 1000) -> np.ndarray:
    seq = logistic_seq(x0, r, nbits, discard=discard)
    return (seq > 0.5).astype(np.uint8)


def logistic_matrix_phi(m: int, p: int, x0: float, r: float, discard: int = 15000) -> np.ndarray:
    seq = logistic_seq(x0, r, m * p, discard=discard)
    Phi = seq.reshape(p, m).astype(np.float64)
    Phi = Phi - 0.5
    norms = np.linalg.norm(Phi, axis=1, keepdims=True) + 1e-12
    return Phi / norms
def chaotic_orthogonal_matrix_phi(
    m: int,
    p: int,
    x0: float,
    r: float,
    discard: int = 15000
) -> np.ndarray:
    """
    混沌正交测量矩阵：
    1. 使用 logistic 序列生成初始随机矩阵；
    2. 使用另一段混沌序列进行列置乱，增强密钥敏感性；
    3. 通过 QR 分解得到近似行正交测量矩阵；
    4. 用于改善传统 logistic 测量矩阵的条件性和恢复稳定性。
    """
    p = min(p, m)

    # 生成初始混沌矩阵，映射到 [-1, 1]
    seq = logistic_seq(x0, r, m * p, discard=discard)
    A = seq.reshape(p, m).astype(np.float64)
    A = 2.0 * A - 1.0

    # 混沌列置乱
    x_perm = (x0 + 0.314159265) % 1.0
    seq_perm = logistic_seq(x_perm, r, m, discard=discard + 777)
    col_perm = np.argsort(seq_perm)
    A = A[:, col_perm]

    # 行正交化：对 A.T 做 QR，得到 m×p 的 Q，再转回 p×m
    Q, _ = np.linalg.qr(A.T)
    Phi = Q[:, :p].T

    # 防止极小数值误差
    Phi = Phi.astype(np.float64)

    return Phi
def energy_guided_sampling_phi(
    X: np.ndarray,
    p: int,
    x0: float,
    r: float,
    discard: int = 15000
) -> np.ndarray:
    """
    能量优先混沌采样矩阵：
    1. 根据稀疏域系数 X 的行能量选择最重要的 p 行；
    2. 使用 logistic 混沌序列对选中行进行置乱；
    3. 构造 p×m 的部分单位测量矩阵 Phi；
    4. 解密时可通过 Phi 直接回填被采样行，未采样行置零。
    """
    m = X.shape[0]
    p = max(1, min(int(p), m))

    # 计算每一行的能量
    row_energy = np.mean(X ** 2, axis=1)

    # 选择能量最高的 p 行
    selected = np.argsort(row_energy)[-p:]

    # 用混沌序列打乱选中行顺序，增强密钥敏感性
    seq = logistic_seq((x0 + 0.271828) % 1.0, r, p, discard=discard)
    order = np.argsort(seq)
    selected = selected[order]

    # 构造部分单位测量矩阵
    Phi = np.zeros((p, m), dtype=np.float64)
    Phi[np.arange(p), selected] = 1.0

    return Phi
def key_guided_lowfreq_sampling_phi(
    m: int,
    p: int,
    x0: float,
    r: float,
    lowfreq_ratio: float = 0.85,
    discard: int = 15000
) -> np.ndarray:
    """
    密钥引导的低频优先采样矩阵：
    1. 不使用明文 X 的能量信息；
    2. 优先保留低频区域对应的前若干行；
    3. 剩余采样行由 logistic 混沌序列决定；
    4. 采样顺序再由混沌序列打乱。
    """
    p = max(1, min(int(p), m))

    # 低频优先保留部分，不依赖图像内容
    n_low = int(round(p * lowfreq_ratio))
    n_low = max(1, min(n_low, p))

    low_rows = np.arange(n_low)

    # 剩余行用混沌序列从后续行中选择
    remain_num = p - n_low
    if remain_num > 0:
        candidates = np.arange(n_low, m)

        seq = logistic_seq((x0 + 0.271828) % 1.0, r, candidates.size, discard=discard)
        order = np.argsort(seq)
        extra_rows = candidates[order[:remain_num]]

        selected = np.concatenate([low_rows, extra_rows])
    else:
        selected = low_rows

    # 用混沌序列打乱最终采样顺序
    seq_order = logistic_seq((x0 + 0.618033) % 1.0, r, selected.size, discard=discard + 999)
    selected = selected[np.argsort(seq_order)]

    Phi = np.zeros((p, m), dtype=np.float64)
    Phi[np.arange(p), selected] = 1.0

    return Phi


def is_partial_identity_phi(Phi: np.ndarray, atol: float = 1e-12) -> bool:
    """
    判断 Phi 是否为部分单位采样矩阵。
    每一行只有一个 1，其余为 0。
    """
    if Phi.ndim != 2:
        return False

    row_sum = np.sum(Phi, axis=1)
    row_nnz = np.sum(np.abs(Phi) > atol, axis=1)

    return (
        np.allclose(row_sum, 1.0, atol=atol)
        and np.all(row_nnz == 1)
        and np.all((np.abs(Phi) < atol) | (np.abs(Phi - 1.0) < atol))
    )


# =========================
# DWT (haar)
# =========================
def dwt2_haar(img01: np.ndarray):
    LL, (LH, HL, HH) = pywt.dwt2(img01, 'haar', mode='periodization')
    return LL, LH, HL, HH


def idwt2_haar(LL: np.ndarray, LH: np.ndarray, HL: np.ndarray, HH: np.ndarray) -> np.ndarray:
    return pywt.idwt2((LL, (LH, HL, HH)), 'haar', mode='periodization')


# =========================
# BayesShrink threshold
# =========================
def bayes_shrink_threshold(subband: np.ndarray, sigma_n: float) -> float:
    sigma_y2 = float(np.mean(subband ** 2))
    sigma_s = math.sqrt(max(sigma_y2 - sigma_n ** 2, 0.0))
    if sigma_s < 1e-12:
        return float(np.max(np.abs(subband)))
    return (sigma_n ** 2) / sigma_s


def local_rms_energy(band: np.ndarray, ksize: int = 7) -> np.ndarray:
    """
    计算局部纹理能量，用于自适应调节高频阈值。
    能量越高，说明该区域边缘/纹理越明显，应降低阈值以保留更多细节。
    """
    band2 = (band ** 2).astype(np.float64)
    energy = cv2.blur(band2, (ksize, ksize))
    return np.sqrt(np.maximum(energy, 0.0))


def threshold_and_mask(
    LH: np.ndarray,
    HL: np.ndarray,
    HH: np.ndarray,
    alpha: float = 1.0,
    beta: float = 0.45,
    ksize: int = 7,
    min_keep_ratio: float = 0.02
) -> Dict[str, Any]:
    """
    自适应高频保留机制：
    1. 先用 BayesShrink 得到基础阈值 T0；
    2. 再根据局部纹理能量 E(i,j) 调整阈值；
    3. 纹理越强，阈值越低，保留更多边缘细节；
    4. 加入 min_keep_ratio，防止某些子带保留过少。
    """
    sigma_n = float(np.median(np.abs(HH)) / 0.6745)

    out = {
        "sigma_n": sigma_n,
        "threshold_mode": "adaptive_texture",
        "alpha": float(alpha),
        "beta": float(beta),
        "ksize": int(ksize),
        "min_keep_ratio": float(min_keep_ratio)
    }

    for name, band in [("LH", LH), ("HL", HL), ("HH", HH)]:
        abs_band = np.abs(band)

        # 原 BayesShrink 基础阈值
        T0 = bayes_shrink_threshold(band, sigma_n)

        # 局部纹理能量
        E = local_rms_energy(band, ksize=ksize)
        E_norm = E / (float(np.mean(E)) + 1e-12)

        # 自适应阈值图：纹理越强，阈值越低
        T_map = alpha * T0 / (1.0 + beta * E_norm)

        mask = (abs_band > T_map).astype(np.uint8)

        # 防止保留过少：至少保留 min_keep_ratio 的最大幅值系数
        if np.mean(mask) < min_keep_ratio:
            q = np.quantile(abs_band, 1.0 - min_keep_ratio)
            mask = (abs_band >= q).astype(np.uint8)

        band_f = band.copy()
        band_f[mask == 0] = 0.0

        out[name] = band_f
        out[name + "_mask"] = mask
        out[name + "_T"] = float(T0)
        out[name + "_T_mean"] = float(np.mean(T_map))
        out[name + "_T_min"] = float(np.min(T_map))
        out[name + "_T_max"] = float(np.max(T_map))
        out[name + "_keep_ratio"] = float(np.mean(mask))

    return out


# =========================
# CS: approximate BP via FISTA(LASSO)
# =========================
def soft_threshold(x: np.ndarray, thr: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - thr, 0.0)


def fista_lasso(
    Phi: np.ndarray,
    y: np.ndarray,
    lam: float = 1e-5,
    iters: int = 500,
    x_init: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    稳定版 ISTA：
    1. 支持 warm start；
    2. 默认 lam 降低，减轻稀疏收缩导致的低频失真；
    3. 用于 cr<1 时低频 LL 的压缩感知恢复。
    """
    m = Phi.shape[1]

    if x_init is None:
        x = np.zeros(m, dtype=np.float64)
    else:
        x = x_init.astype(np.float64).copy()

    L = (np.linalg.norm(Phi, 2) ** 2) + 1e-8
    PhiT = Phi.T

    for _ in range(iters):
        grad = PhiT @ (Phi @ x - y)
        x = soft_threshold(x - grad / L, lam / L)

        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    return x
def ista_lasso_matrix(
    Phi: np.ndarray,
    Y: np.ndarray,
    lam: float = 1e-5,
    iters: int = 500,
    X_init: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    矩阵版 ISTA：
    一次性恢复所有列，比逐列循环更快。
    """
    m = Phi.shape[1]

    if X_init is None:
        X = np.zeros((m, Y.shape[1]), dtype=np.float64)
    else:
        X = X_init.astype(np.float64).copy()

    L = (np.linalg.norm(Phi, 2) ** 2) + 1e-8
    PhiT = Phi.T

    for _ in range(iters):
        grad = PhiT @ (Phi @ X - Y)
        X = soft_threshold(X - grad / L, lam / L)

        if not np.all(np.isfinite(X)):
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    return X


def cs_measure_LL(LL: np.ndarray, cr: float, x0: float, r: float) -> Dict[str, Any]:
    m, n = LL.shape

    # 用 2-level wavelet coeff array 作为稀疏域表示
    coeffs = pywt.wavedec2(LL, 'haar', level=2, mode='periodization')
    X, slices = pywt.coeffs_to_array(coeffs)
    X = X[:m, :n]

    # CR=1.0 时不做压缩测量，直接保存稀疏域系数，用于无压缩重构
    if abs(cr - 1.0) < 1e-12:
        Phi = np.eye(m, dtype=np.float64)
        Y = X.copy()
    else:
        p = max(1, int(round(cr * m)))
        p = min(p, m)

        # 使用能量优先混沌采样矩阵
        Phi = key_guided_lowfreq_sampling_phi(m, p, x0, r, lowfreq_ratio=0.85, discard=15000)

        # 部分单位采样，本质是保留重要行
        Y = Phi @ X



    return {
        "Y": Y, "Phi": Phi,
        "LL_shape": (m, n),
        "X_shape": (m, n),
        "slices": slices
    }


def cs_reconstruct_LL(Y: np.ndarray, Phi: np.ndarray, LL_shape: Tuple[int, int],
                      lam: float = 2e-3, iters: int = 250) -> np.ndarray:
    m = Phi.shape[1]
    p, n = Y.shape

    # 情况1：Phi是单位阵，直接返回
    if Phi.shape[0] == Phi.shape[1] and np.allclose(Phi, np.eye(m), atol=1e-12):
        X_hat = Y.copy()

    # 情况2：Phi是部分单位采样矩阵，直接回填采样行
    elif is_partial_identity_phi(Phi):
        X_hat = np.zeros((m, n), dtype=np.float64)
        sampled_rows = np.argmax(Phi, axis=1)
        X_hat[sampled_rows, :] = Y

    # 情况3：方阵，直接线性求解
    elif Phi.shape[0] == Phi.shape[1]:
        X_hat = np.linalg.solve(Phi, Y)

    # 情况4：其他随机压缩测量矩阵，使用 ridge 最小范数重构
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


# =========================
# Step4: fuse low/high + padding
# =========================
def fuse_data(Y: np.ndarray, LHf: np.ndarray, HLf: np.ndarray, HHf: np.ndarray, rng: np.random.Generator):
    Yvec = Y.reshape(-1)
    Hvec = np.concatenate([LHf.reshape(-1), HLf.reshape(-1), HHf.reshape(-1)], axis=0)
    nY, nH = Yvec.size, Hvec.size
    L = int(math.ceil(math.sqrt(nY + nH)))
    npad = L * L - (nY + nH)
    pad = rng.random(npad, dtype=np.float64)
    fused = np.concatenate([Yvec, Hvec, pad], axis=0).reshape(L, L)
    return {"fused": fused, "L": L, "nY": int(nY), "nH": int(nH), "npad": int(npad)}


# =========================
# Step5: Digital hologram (complex) via Fresnel in freq domain
# =========================
def fresnel_propagate(U: np.ndarray, wavelength: float, z: float, dx: float) -> np.ndarray:
    M, N = U.shape
    fx = np.fft.fftfreq(N, d=dx)
    fy = np.fft.fftfreq(M, d=dx)
    FX, FY = np.meshgrid(fx, fy)
    H = np.exp(-1j * np.pi * wavelength * z * (FX ** 2 + FY ** 2))
    return ifft2(fft2(U) * H)


def random_phase_mask(shape: Tuple[int, int], x0: float, r: float, discard: int = 15000) -> np.ndarray:
    seq = logistic_seq(x0, r, shape[0] * shape[1], discard=discard)
    phase = (2 * np.pi * seq).reshape(shape)
    return np.exp(1j * phase)


def hologram_two_step(U1: np.ndarray, x0: float, r: float,
                      wavelength: float = 632.8e-9,
                      dx: float = 9.3e-6,
                      d1: float = 0.05, d2: float = 0.05, d3: float = 0.05) -> Dict[str, Any]:
    R1 = random_phase_mask(U1.shape, x0, r)
    R2 = random_phase_mask(U1.shape, (x0 + 0.123456) % 1.0, r)

    U = fresnel_propagate(U1.astype(np.complex128), wavelength, d1, dx)
    U = R1 * U
    U = fresnel_propagate(U, wavelength, d2, dx)
    U = R2 * U
    U2 = fresnel_propagate(U, wavelength, d3, dx)

    # 直接把复场作为“全息密文载体”
    return {"H": U2}


def hologram_inverse_to_fused(H: np.ndarray, x0: float, r: float,
                              wavelength: float = 632.8e-9,
                              dx: float = 9.3e-6,
                              d1: float = 0.05, d2: float = 0.05, d3: float = 0.05) -> np.ndarray:
    R1 = random_phase_mask(H.shape, x0, r)
    R2 = random_phase_mask(H.shape, (x0 + 0.123456) % 1.0, r)

    U = fresnel_propagate(H, wavelength, -d3, dx)
    U = np.conj(R2) * U
    U = fresnel_propagate(U, wavelength, -d2, dx)
    U = np.conj(R1) * U
    U = fresnel_propagate(U, wavelength, -d1, dx)

    # 这里绝对不要再做 min-max 归一化
    return np.real(U)


# =========================
# Step6: mask compress (RLEopt+Huffman) + chaotic XOR
# =========================
def flatten_mask(mask: np.ndarray) -> np.ndarray:
    return mask.astype(np.uint8).reshape(-1)


def rle_opt_encode(bits: np.ndarray) -> Tuple[int, List[int]]:
    if bits.size == 0:
        return 0, []
    start = int(bits[0])
    runs = []
    cur = bits[0]
    cnt = 1
    for b in bits[1:]:
        if b == cur:
            cnt += 1
        else:
            runs.append(cnt)
            cur = b
            cnt = 1
    runs.append(cnt)
    return start, runs


def rle_opt_decode(start: int, runs: List[int]) -> np.ndarray:
    out = []
    cur = start
    for ln in runs:
        out.extend([cur] * ln)
        cur = 1 - cur
    return np.array(out, dtype=np.uint8)


@dataclass
class HuffNode:
    freq: int
    sym: Optional[int] = None
    left: Any = None
    right: Any = None


def huffman_build(freq: Dict[int, int]) -> HuffNode:
    heap = []
    uid = 0
    for s, f in freq.items():
        heapq.heappush(heap, (f, uid, HuffNode(freq=f, sym=s)))
        uid += 1

    if len(heap) == 1:
        f, _, node = heap[0]
        return HuffNode(freq=f, left=node, right=None)

    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        parent = HuffNode(freq=f1 + f2, left=n1, right=n2)
        heapq.heappush(heap, (parent.freq, uid, parent))
        uid += 1
    return heap[0][2]


def huffman_codes(root: HuffNode) -> Dict[int, str]:
    codes = {}

    def dfs(node: HuffNode, path: str):
        if node is None:
            return
        if node.sym is not None:
            codes[node.sym] = path if path else "0"
            return
        dfs(node.left, path + "0")
        dfs(node.right, path + "1")

    dfs(root, "")
    return codes


def huffman_encode(symbols: List[int], code: Dict[int, str]) -> str:
    return "".join(code[s] for s in symbols)


def huffman_decode(bitstr: str, root: HuffNode, nsymbols: int) -> List[int]:
    # single-symbol edge case
    if root.right is None and root.left is not None and root.left.sym is not None:
        return [root.left.sym] * nsymbols

    out = []
    node = root
    i = 0
    while i < len(bitstr) and len(out) < nsymbols:
        node = node.left if bitstr[i] == "0" else node.right
        if node is None:
            raise ValueError("Bad Huffman bitstream.")
        if node.sym is not None:
            out.append(node.sym)
            node = root
        i += 1
    if len(out) != nsymbols:
        raise ValueError("Huffman decode length mismatch.")
    return out


def masks_compress_encrypt(masks: Dict[str, np.ndarray], x0: float, r: float) -> Dict[str, Any]:
    meta = {"per_mask": {}}
    streams = {}

    for name in ["LH_mask", "HL_mask", "HH_mask"]:
        bits = flatten_mask(masks[name])
        start, runs = rle_opt_encode(bits)

        freq = {}
        for s in runs:
            freq[s] = freq.get(s, 0) + 1
        root = huffman_build(freq)
        code = huffman_codes(root)
        huff_bits = huffman_encode(runs, code)

        meta["per_mask"][name] = {
            "shape": list(masks[name].shape),
            "start": int(start),
            "nsymbols": int(len(runs)),
            "freq": {str(k): int(v) for k, v in freq.items()},
            "huff_len": int(len(huff_bits)),
        }
        streams[name] = huff_bits

    # concatenate in fixed order
    full_plain = streams["LH_mask"] + streams["HL_mask"] + streams["HH_mask"]
    plain_bits = np.fromiter((1 if c == "1" else 0 for c in full_plain), dtype=np.uint8)

    D = logistic_bits(x0, r, plain_bits.size, discard=15000)  # Eq.(25)-(27) :contentReference[oaicite:2]{index=2}
    enc = plain_bits ^ D
    enc_bitstream = "".join("1" if b else "0" for b in enc.tolist())

    return {"S_enc": enc_bitstream, "meta": meta, "plain_len": int(plain_bits.size)}


def masks_decrypt_decompress(S_enc: str, meta: Dict[str, Any], plain_len: int, x0: float, r: float) -> Dict[str, np.ndarray]:
    enc_bits = np.fromiter((1 if c == "1" else 0 for c in S_enc[:plain_len]), dtype=np.uint8)
    D = logistic_bits(x0, r, enc_bits.size, discard=15000)
    plain_bits = enc_bits ^ D
    plain_str = "".join("1" if b else "0" for b in plain_bits.tolist())

    # split by per-mask huff_len
    order = ["LH_mask", "HL_mask", "HH_mask"]
    pos = 0
    out_masks = {}
    for name in order:
        info = meta["per_mask"][name]
        hlen = int(info["huff_len"])
        seg = plain_str[pos:pos + hlen]
        pos += hlen

        freq = {int(k): int(v) for k, v in info["freq"].items()}
        root = huffman_build(freq)
        runs = huffman_decode(seg, root, int(info["nsymbols"]))
        bits = rle_opt_decode(int(info["start"]), runs)
        shape = tuple(info["shape"])
        out_masks[name] = bits.reshape(shape).astype(np.uint8)

    return out_masks


# =========================
# Step7: 2-bit LSB embed/extract (fixed-point practical)
# =========================
def embed_2lsb_fixedpoint(H: np.ndarray, bitstream: str, scale_pow: int = 50) -> np.ndarray:
    bits = np.fromiter((1 if c == "1" else 0 for c in bitstream), dtype=np.uint8)
    cap = 4 * H.size
    if bits.size > cap:
        raise ValueError(f"Bitstream too long: {bits.size} > capacity {cap}")

    Hr = np.real(H).copy().reshape(-1)
    Hi = np.imag(H).copy().reshape(-1)

    def embed_flat(arr: np.ndarray, bits2: np.ndarray) -> np.ndarray:
        sign = np.sign(arr)
        sign[sign == 0] = 1.0
        scaled = np.floor(np.abs(arr) * (2 ** scale_pow)).astype(np.int64)
        scaled = (scaled >> 2) << 2  # clear 2 LSB

        pairs = min(arr.size, bits2.size // 2)
        b0 = bits2[0:2 * pairs:2].astype(np.int64)
        b1 = bits2[1:2 * pairs:2].astype(np.int64)
        scaled[:pairs] += (b0 * 2 + b1)

        return (scaled.astype(np.float64) / (2 ** scale_pow)) * sign

    need = 2 * H.size
    br = np.zeros(need, dtype=np.uint8)
    bi = np.zeros(need, dtype=np.uint8)
    br[:min(need, bits.size)] = bits[:min(need, bits.size)]
    if bits.size > need:
        bi[:bits.size - need] = bits[need:]

    Hr2 = embed_flat(Hr, br)
    Hi2 = embed_flat(Hi, bi)
    return Hr2.reshape(H.shape) + 1j * Hi2.reshape(H.shape)


def extract_2lsb_fixedpoint(H: np.ndarray, nbits: int, scale_pow: int = 50) -> str:
    Hr = np.real(H).reshape(-1)
    Hi = np.imag(H).reshape(-1)

    def extract_flat(arr: np.ndarray) -> np.ndarray:
        scaled = np.floor(np.abs(arr) * (2 ** scale_pow)).astype(np.int64)
        two = (scaled & 0b11).astype(np.uint8)  # lowest 2 bits
        # expand each into two bits: [b0,b1] where two=b0*2+b1
        b0 = (two >> 1) & 1
        b1 = two & 1
        out = np.empty(arr.size * 2, dtype=np.uint8)
        out[0::2] = b0
        out[1::2] = b1
        return out

    br = extract_flat(Hr)
    bi = extract_flat(Hi)
    all_bits = np.concatenate([br, bi], axis=0)  # real first then imag
    all_bits = all_bits[:nbits]
    return "".join("1" if b else "0" for b in all_bits.tolist())

def clear_2lsb_fixedpoint(H: np.ndarray, scale_pow: int = 50) -> np.ndarray:
    Hr = np.real(H).copy().reshape(-1)
    Hi = np.imag(H).copy().reshape(-1)

    def clear_flat(arr: np.ndarray) -> np.ndarray:
        sign = np.sign(arr)
        sign[sign == 0] = 1.0
        scaled = np.floor(np.abs(arr) * (2 ** scale_pow)).astype(np.int64)
        scaled = (scaled >> 2) << 2   # 清掉最低 2 bit
        return (scaled.astype(np.float64) / (2 ** scale_pow)) * sign

    Hr2 = clear_flat(Hr)
    Hi2 = clear_flat(Hi)
    return Hr2.reshape(H.shape) + 1j * Hi2.reshape(H.shape)


# =========================
# IO helpers
# =========================
def read_gray_512(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
    return (img.astype(np.float64) / 255.0)


def write_gray(path: str, img01: np.ndarray):
    x = np.clip(img01 * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(path, x)
def normalize_to_uint8(x: np.ndarray, use_log: bool = False) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if use_log:
        x = np.log1p(np.abs(x))
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < 1e-12:
        return np.zeros_like(x, dtype=np.uint8)
    x01 = (x - mn) / (mx - mn)
    return np.clip(x01 * 255.0, 0, 255).astype(np.uint8)


def save_cipher_visualizations(Hc: np.ndarray, out_prefix: str):
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # 1) 实部可视化
    real_img = normalize_to_uint8(np.real(Hc), use_log=False)
    cv2.imwrite(str(out_prefix.parent / f"{out_prefix.name}_cipher_real.png"), real_img)

    # 2) 幅值可视化
    amp_img = normalize_to_uint8(np.abs(Hc), use_log=True)
    cv2.imwrite(str(out_prefix.parent / f"{out_prefix.name}_cipher_amp.png"), amp_img)

    # 3) 相位可视化
    phase = np.angle(Hc)
    phase01 = (phase + np.pi) / (2 * np.pi)
    phase_img = np.clip(phase01 * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(out_prefix.parent / f"{out_prefix.name}_cipher_phase.png"), phase_img)

# =========================
# End-to-end encrypt/decrypt
# =========================
def encrypt(img01: np.ndarray, cr: float, x0: float, r: float, seed: int = 1234):
    rng = np.random.default_rng(seed)

    # Step1: DWT decomposition
    LL, LH, HL, HH = dwt2_haar(img01)

    # Step2: CS measurement for LL
    cs = cs_measure_LL(LL, cr, x0, r)
    Y = cs["Y"]
    Phi = cs["Phi"]

    # Step3: threshold high-frequency subbands and generate masks
    th = threshold_and_mask(LH, HL, HH)

    # Step4: fuse low-frequency measurements and high-frequency coefficients
    fused = fuse_data(Y, th["LH"], th["HL"], th["HH"], rng)

    # Step5: plaintext-sensitive dynamic hologram encryption
    plain_offset = plaintext_hash_offset(img01)
    x0_holo = dynamic_x0_from_offset(x0, plain_offset)

    holo = hologram_two_step(
        fused["fused"], x0_holo, r,
        wavelength=632.8e-9, dx=9.3e-6,
        d1=0.05, d2=0.05, d3=0.05
    )
    H = holo["H"]

    # Step6: compress and encrypt masks
    masks = {
        "LH_mask": th["LH_mask"],
        "HL_mask": th["HL_mask"],
        "HH_mask": th["HH_mask"]
    }
    mask_payload = masks_compress_encrypt(masks, x0, r)

    # Step7: embed encrypted mask bitstream into hologram
    Hc = embed_2lsb_fixedpoint(H, mask_payload["S_enc"])

    key_struct = {
        "cr": float(cr),
        "method": {
            "hf_threshold": "adaptive_texture",
            "measurement_matrix": "key_guided_lowfreq_chaotic_sampling",
            "hologram_diffusion": "plaintext_sensitive_dynamic_phase",
            "mask_embedding": "2lsb_fixedpoint"
        },
        "logistic": {
            "x0": float(x0),
            "r": float(r)
        },
        "dynamic_hologram": {
            "plain_hash_offset": float(plain_offset),
            "x0_hologram": float(x0_holo)
        },
        "optical": {
            "wavelength": 632.8e-9,
            "dx": 9.3e-6,
            "d1": 0.05,
            "d2": 0.05,
            "d3": 0.05
        },
        "LL_shape": list(LL.shape),
        "Y_shape": list(Y.shape),
        "Phi_shape": list(Phi.shape),
        "fused_meta": {
            "L": int(fused["L"]),
            "nY": int(fused["nY"]),
            "nH": int(fused["nH"]),
            "npad": int(fused["npad"])
        },
        "mask_meta": mask_payload["meta"],
        "mask_plain_len": int(mask_payload["plain_len"]),
        "thresholds": {
            "mode": th.get("threshold_mode", "adaptive_texture"),

            "LH_T": float(th["LH_T"]),
            "HL_T": float(th["HL_T"]),
            "HH_T": float(th["HH_T"]),

            "LH_T_mean": float(th["LH_T_mean"]),
            "HL_T_mean": float(th["HL_T_mean"]),
            "HH_T_mean": float(th["HH_T_mean"]),

            "LH_keep_ratio": float(th["LH_keep_ratio"]),
            "HL_keep_ratio": float(th["HL_keep_ratio"]),
            "HH_keep_ratio": float(th["HH_keep_ratio"])
        },

    }

    return Hc, Phi, key_struct





def decrypt(cipher_holo: np.ndarray, Phi: np.ndarray, key_struct: Dict[str, Any],
            fista_lam: float = 2e-3, fista_iters: int = 250):
    x0 = key_struct["logistic"]["x0"]
    r = key_struct["logistic"]["r"]
    x0_holo = key_struct.get("dynamic_hologram", {}).get("x0_hologram", x0)
    LL_shape = tuple(key_struct["LL_shape"])
    Y_shape = tuple(key_struct["Y_shape"])
    fused_meta = key_struct["fused_meta"]

    # Step7: extract embedded encrypted mask bitstream
    plain_len = int(key_struct["mask_plain_len"])
    S_enc = extract_2lsb_fixedpoint(cipher_holo, nbits=plain_len)

    # Clear embedded payload before inverse hologram reconstruction
    H_base = clear_2lsb_fixedpoint(cipher_holo)

    # Step6: decrypt and decompress masks
    masks = masks_decrypt_decompress(
        S_enc, key_struct["mask_meta"], plain_len, x0, r
    )
    LH_mask = masks["LH_mask"]
    HL_mask = masks["HL_mask"]
    HH_mask = masks["HH_mask"]

    # Step5: inverse hologram reconstruction
    optical = key_struct["optical"]
    fused_rec = hologram_inverse_to_fused(
        H_base, x0_holo, r,
        wavelength=optical["wavelength"],
        dx=optical["dx"],
        d1=optical["d1"],
        d2=optical["d2"],
        d3=optical["d3"]
    )

    # Step4: split fused data into Y and high-frequency coefficients
    nY = int(fused_meta["nY"])
    nH = int(fused_meta["nH"])

    flat = fused_rec.reshape(-1)
    Yvec = flat[:nY]
    Hvec = flat[nY:nY + nH]

    Y = Yvec.reshape(Y_shape)

    if not np.all(np.isfinite(Y)):
        raise ValueError("Recovered Y contains NaN/Inf before CS reconstruction.")

    # Recover high-frequency coefficients
    m, n = LL_shape
    sub_sz = m * n

    LHf = Hvec[0:sub_sz].reshape((m, n))
    HLf = Hvec[sub_sz:2 * sub_sz].reshape((m, n))
    HHf = Hvec[2 * sub_sz:3 * sub_sz].reshape((m, n))

    # Apply recovered masks
    LHf = LHf * LH_mask
    HLf = HLf * HL_mask
    HHf = HHf * HH_mask

    # Step2: reconstruct LL
    LL_hat = cs_reconstruct_LL(
        Y, Phi, LL_shape,
        lam=fista_lam,
        iters=fista_iters
    )

    if not np.all(np.isfinite(LL_hat)):
        raise ValueError("LL_hat contains NaN/Inf after CS reconstruction.")

    # Step1: inverse DWT
    img_hat = idwt2_haar(LL_hat, LHf, HLf, HHf)

    return np.clip(img_hat, 0, 1)


# =========================
# CLI
# =========================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_enc = sub.add_parser("encrypt")
    p_enc.add_argument("--input", type=str, required=True)
    p_enc.add_argument("--cr", type=float, default=0.8)
    p_enc.add_argument("--x0", type=float, default=0.123456)
    p_enc.add_argument("--r", type=float, default=3.99)
    p_enc.add_argument("--seed", type=int, default=1234)
    p_enc.add_argument("--out_prefix", type=str, default="demo")

    p_dec = sub.add_parser("decrypt")
    p_dec.add_argument("--input_plain", type=str, required=True, help="original image (for PSNR/SSIM report)")
    p_dec.add_argument("--cipher_holo", type=str, required=True)
    p_dec.add_argument("--phi", type=str, required=True)
    p_dec.add_argument("--key", type=str, required=True)
    p_dec.add_argument("--out_img", type=str, default="demo_dec.png")
    p_dec.add_argument("--lam", type=float, default=2e-3)
    p_dec.add_argument("--iters", type=int, default=250)

    args = parser.parse_args()

    if args.cmd == "encrypt":
        img = read_gray_512(args.input)
        Hc, Phi, key = encrypt(img, args.cr, args.x0, args.r, seed=args.seed)

        prefix_name = Path(args.out_prefix).name

        root_dir = Path("results") / prefix_name
        enc_dir = root_dir / "encrypted"
        key_dir = root_dir / "keys"

        enc_dir.mkdir(parents=True, exist_ok=True)
        key_dir.mkdir(parents=True, exist_ok=True)

        cipher_path = enc_dir / f"{prefix_name}_cipher_hologram.npy"
        phi_path = key_dir / f"{prefix_name}_Phi.npy"
        key_path = key_dir / f"{prefix_name}_keystruct.json"

        np.save(str(cipher_path), Hc)
        np.save(str(phi_path), Phi)

        with open(key_path, "w", encoding="utf-8") as f:
            json.dump(key, f, ensure_ascii=False, indent=2)

        # 保存密文可视化图到 encrypted 文件夹
        save_cipher_visualizations(Hc, str(enc_dir / prefix_name))

        print("Saved:")
        print(" -", cipher_path)
        print(" -", phi_path)
        print(" -", key_path)
        print(" -", enc_dir / f"{prefix_name}_cipher_real.png")
        print(" -", enc_dir / f"{prefix_name}_cipher_amp.png")
        print(" -", enc_dir / f"{prefix_name}_cipher_phase.png")


    elif args.cmd == "decrypt":

        plain = read_gray_512(args.input_plain)

        Hc = np.load(args.cipher_holo)

        Phi = np.load(args.phi)

        with open(args.key, "r", encoding="utf-8") as f:

            key = json.load(f)

        dec = decrypt(Hc, Phi, key, fista_lam=args.lam, fista_iters=args.iters)

        cipher_path = Path(args.cipher_holo)

        # 如果密文来自 results/xxx/encrypted/，则自动保存到 results/xxx/decrypted/

        if cipher_path.parent.name == "encrypted":

            root_dir = cipher_path.parent.parent

            dec_dir = root_dir / "decrypted"

        else:

            dec_dir = Path("results") / "decrypted"

        dec_dir.mkdir(parents=True, exist_ok=True)

        out_img_path = dec_dir / Path(args.out_img).name

        write_gray(str(out_img_path), dec)

        print("Decrypted saved:", out_img_path)

        print("PSNR:", psnr(plain, dec))

        print("SSIM:", ssim(plain, dec))


if __name__ == "__main__":
    main()