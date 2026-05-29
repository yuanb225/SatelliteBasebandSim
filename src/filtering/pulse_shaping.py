"""脉冲成形滤波器 - RRC (Root Raised Cosine)

Reference: ETSI EN 302 307-1 V1.4.1

DVB-S2 使用 RRC 滤波器进行脉冲成形:
  - 滚降系数 α = 0.20, 0.25, 0.35 (可配置)
  - 时域截断避免无限长度

滤波器设计基于频域定义:
  H(f) = 1                            for |f| <= f_N(1-α)
  H(f) = cos(π/(4α)(|f|/f_N - 1+α))  for f_N(1-α) < |f| <= f_N(1+α)
  H(f) = 0                            for |f| > f_N(1+α)

where f_N = 1/(2T) = R_s/2 is the Nyquist frequency.
"""

import numpy as np


def _rrc_impulse_response(sps, alpha, span):
    """Compute RRC filter impulse response.

    Args:
        sps: Samples per symbol
        alpha: Roll-off factor (0 < α <= 1)
        span: Filter span in symbols (truncation length)

    Returns:
        h: 1-D array of filter coefficients, length = 2*span*sps + 1
    """
    N = 2 * span * sps + 1
    t = np.arange(-span * sps, span * sps + 1) / sps
    t = t.astype(np.float64)

    h = np.zeros(N, dtype=np.float64)

    for i, ti in enumerate(t):
        if abs(ti) < 1e-10:
            # Limit case t → 0
            h[i] = 1.0 + alpha * (4.0 / np.pi - 1.0)
        elif abs(alpha * abs(ti) - 0.25) < 1e-10:
            # Limit case |t| = T/(4α)
            h[i] = (alpha / np.sqrt(2)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * alpha))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * alpha))
            )
        else:
            h[i] = (
                np.sin(np.pi * ti * (1.0 - alpha))
                + 4.0 * alpha * ti * np.cos(np.pi * ti * (1.0 + alpha))
            ) / (np.pi * ti * (1.0 - (4.0 * alpha * ti) ** 2))

    # Normalize to unit energy
    h /= np.sqrt(np.sum(h ** 2))
    return h


class RRCFilter:
    """RRC 脉冲成形滤波器

    Usage:
        rrc = RRCFilter(sps=8, alpha=0.25, span=6)
        shaped = rrc.apply(symbols)  # upsample + filter
    """

    def __init__(self, sps=8, alpha=0.25, span=6):
        self.sps = sps
        self.alpha = alpha
        self.span = span
        self.coefficients = _rrc_impulse_response(sps, alpha, span)

    def apply(self, symbols):
        """上采样 + RRC 脉冲成形

        Args:
            symbols: 1-D array of complex symbols

        Returns:
            waveform: 1-D array of complex samples at sps * symbol_rate
        """
        symbols = np.asarray(symbols, dtype=complex)

        # Upsample: insert sps-1 zeros between each symbol
        upsampled = np.zeros(len(symbols) * self.sps, dtype=complex)
        upsampled[::self.sps] = symbols

        # Convolve with RRC filter
        waveform = np.convolve(upsampled, self.coefficients, mode='same')
        return waveform

    def get_filter_delay(self):
        """返回滤波器的群延迟 (采样点数)"""
        return self.span * self.sps


class MatchedFilter:
    """匹配滤波器 (接收端 RRC)

    与发射端的 RRC 滤波器匹配，整体响应为 RC (无 ISI)。

    Usage:
        mf = MatchedFilter(sps=8, alpha=0.25, span=6)
        filtered = mf.apply(waveform)
        symbols = mf.downsample(filtered, timing_offset=0)
    """

    def __init__(self, sps=8, alpha=0.25, span=6):
        self.sps = sps
        self.alpha = alpha
        self.span = span
        self.coefficients = _rrc_impulse_response(sps, alpha, span)

    def apply(self, waveform):
        """匹配滤波"""
        waveform = np.asarray(waveform, dtype=complex)
        return np.convolve(waveform, self.coefficients, mode='same')

    def downsample(self, filtered, timing_offset=0):
        """下采样：从 sps 采样/符号 降为 1 采样/符号

        Args:
            filtered: 匹配滤波后的信号
            timing_offset: 采样相位偏移 (0..sps-1)

        Returns:
            symbols: 1-D array of recovered complex symbols
        """
        filtered = np.asarray(filtered, dtype=complex)
        # Account for combined filter delay
        delay = 2 * self.span * self.sps
        start = timing_offset + delay
        return filtered[start::self.sps]

    def get_filter_delay(self):
        return self.span * self.sps
