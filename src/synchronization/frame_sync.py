"""帧同步

基于已知前导序列 (PLHEADER / SOF) 的相关检测实现帧同步。

DVB-S2 PLHEADER 包含:
  - SOF (Start of Frame): 26 符号, π/2-BPSK, 已知序列
  - PLS (Physical Layer Signaling): 64 符号, π/2-BPSK, 经(7,64)Reed-Muller编码

帧同步通过将接收信号与本地SOF/PLHEADER做滑动相关来实现。
"""

import numpy as np


class FrameSynchronizer:
    """基于互相关的帧同步器

    在接收信号中搜索已知前导序列，找到帧起始位置。

    Usage:
        sync = FrameSynchronizer(preamble_symbols)
        frame_start = sync.find_frame(received_signal, threshold=0.7)
    """

    def __init__(self, preamble):
        """初始化帧同步器

        Args:
            preamble: 已知前导复数符号序列 (如 DVB-S2 SOF + PLS = 90 symbols)
        """
        self.preamble = np.asarray(preamble, dtype=complex)
        self.preamble_len = len(self.preamble)

    def find_frame(self, signal, threshold=0.5, search_window=None):
        """在接收信号中搜索帧起始位置

        使用归一化互相关检测:
          corr[k] = |sum_n signal[k+n] * conj(preamble[n])| / (|signal| * |preamble|)

        Args:
            signal: 接收复数基带信号
            threshold: 检测阈值 (0~1), 相关峰值高于此值则判定为帧起始
            search_window: 搜索窗口长度 (None = 全程搜索)

        Returns:
            frame_start: 帧起始样本索引, 或 -1 (未检测到)
        """
        signal = np.asarray(signal, dtype=complex)
        N = len(signal)
        L = self.preamble_len

        if L > N:
            return -1

        search_len = min(search_window or N, N - L + 1)

        # Fast correlation using FFT
        sig_rev = signal[:search_len + L - 1]
        preamble_rev = np.conj(self.preamble[::-1])
        correlation = np.abs(np.convolve(sig_rev, preamble_rev, mode='valid'))

        # Normalize: divide by signal power in the correlation window
        signal_power = np.zeros(search_len)
        for i in range(search_len):
            signal_power[i] = np.sum(np.abs(signal[i:i+L]) ** 2)

        preamble_power = np.sum(np.abs(self.preamble) ** 2)
        # Avoid division by zero
        signal_power[signal_power < 1e-10] = 1e-10
        norm_corr = correlation / np.sqrt(signal_power * preamble_power)

        if np.max(norm_corr) < threshold:
            return -1

        return int(np.argmax(norm_corr))

    def coarse_frequency_offset(self, signal, frame_start):
        """利用前导序列粗估载波频偏

        使用 L&R (Luise & Reggiannini) 算法或相关相位差估计。

        Args:
            signal: 接收信号
            frame_start: 帧起始索引

        Returns:
            freq_offset: 归一化频偏估计值 (rad/sample)
        """
        signal = np.asarray(signal, dtype=complex)
        preamble = self.preamble

        if frame_start < 0 or frame_start + self.preamble_len > len(signal):
            return 0.0

        segment = signal[frame_start:frame_start + self.preamble_len]

        # Cross-correlation then phase difference
        x = segment * np.conj(preamble)
        # Autocorrelation with lag 1
        R = np.sum(x[1:] * np.conj(x[:-1]))
        freq_est = np.angle(R)  # rad per sample

        return freq_est


def generate_sof_sequence():
    """生成 DVB-S2 SOF 序列 (26 symbols, π/2-BPSK)

    SOF 固定为 18D2E82 (hex) 对应的 26-bit 序列
    """
    # DVB-S2 SOF: 0x18D2E82 = 1100011010010111010000010 (MSB first)
    sof_hex = 0x18D2E82
    bits = np.zeros(26, dtype=np.uint8)
    for i in range(26):
        bits[i] = (sof_hex >> (25 - i)) & 1

    # π/2-BPSK modulation: each bit mapped, then rotated by π/2 each symbol
    symbols = np.zeros(26, dtype=complex)
    for i in range(26):
        phase = (np.pi / 2) * i + (np.pi if bits[i] == 0 else 0)
        symbols[i] = np.exp(1j * phase) / np.sqrt(2)

    return symbols
