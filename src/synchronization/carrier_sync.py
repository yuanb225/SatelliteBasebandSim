"""载波同步 - 频偏估计与相位跟踪

算法:
  1. 粗频偏估计: M&M (Mengali & Morelli) / FFT-based
  2. 精频偏估计: PLL 锁相环跟踪
  3. 相位恢复: 数字 Costas 环

Reference:
  - U. Mengali, M. Morelli, "Data-Aided Frequency Estimation for Burst Digital Transmission"
  - J.P. Costas, "Synchronous Communications"
"""

import numpy as np


class CarrierSynchronizer:
    """载波同步器

    级联结构:
      1. 粗频偏估计 (data-aided, 使用已知前导)
      2. 细频偏/相位跟踪 (decision-directed PLL)

    Usage:
        cs = CarrierSynchronizer(pll_bw=0.01, damping=0.707)
        corrected = cs.correct_frequency(symbols, preamble)
        tracked = cs.track_phase(corrected)
    """

    def __init__(self, pll_bw=0.01, damping=0.707):
        self.pll_bw = pll_bw
        self.damping = damping

        # PLL loop filter coefficients
        theta = pll_bw / (damping + 0.25 / damping)
        d = 1.0 + 2.0 * damping * theta + theta ** 2
        self.kp = 4.0 * damping * theta / d
        self.ki = 4.0 * theta ** 2 / d

    def mm_freq_estimate(self, signal, L=32):
        """M&M 频偏估计算法 (data-aided)

        f_est = 1/(2πT) × Σ w(m) × arg[R(m)·R*(m-1)]

        where R(m) = 1/(N-m) × Σ_k z(k)·z*(k-m)

        Args:
            signal: 接收复数符号序列
            L: 最大自相关延迟

        Returns:
            freq_offset: 归一化频率偏移估计 (rad/symbol)
        """
        signal = np.asarray(signal, dtype=complex)
        N = len(signal)

        if N < 2 * L:
            return 0.0

        # Compute autocorrelation R(m) for m = 1..L
        R = np.zeros(L, dtype=complex)
        for m in range(1, L + 1):
            R[m - 1] = np.sum(signal[m:] * np.conj(signal[:-m])) / (N - m)

        # Compute correlation differences: arg(R(m) * R*(m-1))
        delta_phi = np.zeros(L - 1)
        for m in range(1, L):
            delta_phi[m - 1] = np.angle(R[m] * np.conj(R[m - 1]))

        # M&M weights
        w = np.zeros(L - 1)
        for m in range(1, L):
            w[m - 1] = (3.0 * ((L - m) * (L - m + 1) - L * (L - 1))
                        / (L * (4.0 * L * L - 6.0 * L + 2.0)))

        freq_offset = np.sum(w * delta_phi)
        return freq_offset

    def fft_freq_estimate(self, signal):
        """基于 FFT 的频偏粗估计

        M次方非线性去调制 + FFT 峰值搜索。

        Args:
            signal: 接收符号序列 (M-PSK 调制)

        Returns:
            freq_offset: 归一化频率偏移 (rad/symbol)
        """
        signal = np.asarray(signal, dtype=complex)
        N = len(signal)

        # QPSK: raise to 4th power to remove modulation
        z = signal ** 4

        # FFT with zero-padding
        fft_len = max(4096, 2 ** int(np.ceil(np.log2(N * 4))))
        spectrum = np.abs(np.fft.fft(z, fft_len))
        spectrum = np.fft.fftshift(spectrum)

        # Find peak
        peak_idx = np.argmax(spectrum)
        freq = (peak_idx - fft_len / 2) / fft_len  # Normalized frequency
        return 2.0 * np.pi * freq / 4.0  # Divide by 4 for QPSK

    def correct_frequency(self, symbols, freq_offset):
        """频偏补偿

        Args:
            symbols: 复数符号序列
            freq_offset: 归一化频率偏移 (rad/symbol)

        Returns:
            corrected: 频偏补偿后的符号序列
        """
        symbols = np.asarray(symbols, dtype=complex)
        n = np.arange(len(symbols))
        return symbols * np.exp(-1j * freq_offset * n)

    def track_phase(self, symbols):
        """决策导向 PLL 相位跟踪

        使用 2nd-order Costas loop 跟踪残留相位误差。

        Args:
            symbols: 已频偏补偿的符号序列

        Returns:
            tracked: 相位跟踪后的符号序列
            phase_estimates: 每次迭代的相位估计值
        """
        symbols = np.asarray(symbols, dtype=complex)

        phase = 0.0
        freq = 0.0
        integral = 0.0
        tracked = np.zeros(len(symbols), dtype=complex)
        phase_estimates = np.zeros(len(symbols))

        for i, sym in enumerate(symbols):
            # Apply current phase correction
            corrected = sym * np.exp(-1j * phase)
            tracked[i] = corrected

            # Decision-directed phase error
            # For QPSK: phase_error = Im{ corrected^4 } / 4 (simplified)
            phase_error = np.imag(corrected ** 4) / 4.0

            # Loop filter
            integral += self.ki * phase_error
            freq_out = self.kp * phase_error + integral
            freq += freq_out
            phase += freq

            # Wrap phase
            phase = np.arctan2(np.sin(phase), np.cos(phase))
            phase_estimates[i] = phase

        return tracked, phase_estimates
