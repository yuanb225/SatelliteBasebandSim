"""解调器：复基带符号 -> 比特判决 (硬判决 + 软判决LLR)

LLR 计算使用 Max-Log-MAP 近似:
    LLR(b_k) ≈ min_{s∈S_0^k} |y-s|^2 - min_{s∈S_1^k} |y-s|^2
    (在 AWGN 信道下，噪声方差 σ² 作为比例因子)
"""

import numpy as np
from .constellation import get_constellation, get_bits_per_symbol


class Demodulator:
    """DVB-S2 解调器

    支持硬判决解调和 Max-Log-MAP 软判决 LLR 输出。
    LLR 输出可直接送入 LDPC/BCH 译码器。

    Usage:
        demod = Demodulator('QPSK')
        llr = demod.demodulate_soft(symbols, noise_var=1.0)
        bits_hard = demod.demodulate_hard(symbols)
    """

    def __init__(self, modulation='QPSK', code_rate='1/2'):
        self.modulation = modulation.upper()
        self.code_rate = code_rate
        self.bits_per_symbol = get_bits_per_symbol(self.modulation)
        self.constellation = get_constellation(self.modulation, self.code_rate)

        # Pre-compute bit-masks for each constellation point
        self._n_points = len(self.constellation)
        self._point_bits = np.zeros((self._n_points, self.bits_per_symbol), dtype=np.int8)
        for i in range(self._n_points):
            for b in range(self.bits_per_symbol):
                self._point_bits[i, b] = (i >> (self.bits_per_symbol - 1 - b)) & 1

        # Pre-compute sets S0 and S1 for each bit position
        self._s0_mask = self._point_bits == 0  # [n_points, bits_per_sym]
        self._s1_mask = self._point_bits == 1

    def demodulate_hard(self, symbols):
        """硬判决解调：最小欧氏距离判决

        Args:
            symbols: 1-D array of complex symbols

        Returns:
            bits: 1-D array of 0/1 values
        """
        symbols = np.asarray(symbols, dtype=complex).flatten()
        dist_sq = np.abs(symbols[:, np.newaxis] - self.constellation[np.newaxis, :]) ** 2
        indices = np.argmin(dist_sq, axis=1)

        # Extract bits
        bits = np.zeros(len(symbols) * self.bits_per_symbol, dtype=np.uint8)
        for i, idx in enumerate(indices):
            start = i * self.bits_per_symbol
            for b in range(self.bits_per_symbol):
                bits[start + b] = (idx >> (self.bits_per_symbol - 1 - b)) & 1
        return bits

    def demodulate_soft(self, symbols, noise_var=1.0):
        """软判决解调：Max-Log-MAP LLR

        LLR(b_k | y) = 1/σ² * ( min_{s∈S1} |y-s|² - min_{s∈S0} |y-s|² )

        Args:
            symbols: 1-D array of complex symbols
            noise_var: 噪声方差 σ² = N0/2

        Returns:
            llr: 1-D array of LLR values. 正值表示 bit=0 更可能，
                 负值表示 bit=1 更可能。幅度代表置信度。
        """
        symbols = np.asarray(symbols, dtype=complex).flatten()

        # Distance matrix: [n_symbols, n_constellation_points]
        dist_sq = np.abs(symbols[:, np.newaxis] - self.constellation[np.newaxis, :]) ** 2

        llr = np.zeros(len(symbols) * self.bits_per_symbol, dtype=np.float64)
        llr_idx = 0

        for d_sq in dist_sq:
            for b in range(self.bits_per_symbol):
                s0_dist = np.min(d_sq[self._s0_mask[:, b]])
                s1_dist = np.min(d_sq[self._s1_mask[:, b]])
                llr[llr_idx] = (s1_dist - s0_dist) / noise_var
                llr_idx += 1

        return llr
