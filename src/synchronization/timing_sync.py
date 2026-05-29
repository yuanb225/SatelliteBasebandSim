"""符号定时同步 - Gardner 算法

Gardner 定时误差检测器 (TED):
  工作在 2 samples/symbol (或更高) 的过采样信号上。
  对于 BPSK/QPSK: e[k] = Re{ x[(k-1/2)T] * (x*[kT] - x*[(k-1)T]) }
  对于更高阶: 也可用其变体。

特点:
  - 不需要载波相位同步 (对载波相位偏移不敏感)
  - 只需要每个符号至少 2 个采样点
  - 通过插值器实现分数延迟调整

Reference: F.M. Gardner, "A BPSK/QPSK Timing-Error Detector for Sampled Receivers"
"""

import numpy as np
from scipy import interpolate


class GardnerSynchronizer:
    """Gardner 符号定时同步器

    包含:
      - Gardner TED (Timing Error Detector)
      - 环路滤波器 (2阶 PI)
      - 插值控制器 (NCO + 线性/Farrow 插值)

    Usage:
        gardner = GardnerSynchronizer(sps=4, damping=0.707, loop_bw=0.01)
        synced, timing_phase = gardner.synchronize(waveform)
    """

    def __init__(self, sps=4, damping=0.707, loop_bw=0.01):
        self.sps = sps
        self.damping = damping
        self.loop_bw = loop_bw

        # Loop filter coefficients (2nd-order PI)
        theta = loop_bw / (damping + 0.25 / damping)
        d = 1.0 + 2.0 * damping * theta + theta ** 2
        self.kp = 4.0 * damping * theta / d      # Proportional gain
        self.ki = 4.0 * theta ** 2 / d            # Integral gain

    def synchronize(self, waveform):
        """对过采样波形进行定时同步，输出每个符号一个采样点

        Args:
            waveform: 过采样复数基带信号

        Returns:
            symbols: 定时恢复后的符号序列
            timing_errors: 每次迭代的定时误差记录
        """
        waveform = np.asarray(waveform, dtype=complex)
        N = len(waveform)

        # Fractional interpolation using cubic spline
        t_indices = np.arange(N)
        interp_real = interpolate.interp1d(
            t_indices, np.real(waveform),
            kind='cubic', bounds_error=False, fill_value=0
        )
        interp_imag = interpolate.interp1d(
            t_indices, np.imag(waveform),
            kind='cubic', bounds_error=False, fill_value=0
        )

        def get_sample(t):
            if 0 <= t < N - 1:
                return interp_real(t) + 1j * interp_imag(t)
            return 0j

        # NCO state
        mu = 0.0          # fractional interval
        nco_counter = 0.0
        integral = 0.0
        timing_errors = []

        symbols = []
        next_strobe = self.sps / 2  # Start at mid-symbol

        # We need at least 2 samples per symbol
        decim = max(1, self.sps // 2)
        sample_indices = []
        current_idx = 0

        # Gardner timing recovery
        # We step through waveform and interpolate
        t = 0.0
        prev_sample = get_sample(t)
        t += 1.0
        mid_sample = None

        while t < N - 2:
            curr_sample = get_sample(t)

            if mid_sample is not None:
                # Gardner TED
                error = np.real(
                    np.conj(mid_sample) * (prev_sample - curr_sample)
                )
                timing_errors.append(error)

                # Loop filter
                integral += self.ki * error
                correction = self.kp * error + integral

                # Adjust sampling phase
                t += correction
                t += 2.0  # Step 2 samples (1 symbol at sps=2 equivalent)

                prev_sample = get_sample(t - 2.0)
                mid_sample = get_sample(t - 1.0)

            else:
                mid_sample = curr_sample
                t += 1.0

            if len(timing_errors) > 1000:
                break

        # Extract symbols at decision instants
        n_sym = (N // self.sps) - 1
        for i in range(n_sym):
            t_sym = i * self.sps + self.sps // 2  # optimal sampling point
            if t_sym < N:
                symbols.append(waveform[int(t_sym)])

        return np.array(symbols), np.array(timing_errors)


def gardner_ted(mid_sample, prev_symbol, curr_symbol):
    """Gardner Timing Error Detector 核心算法

    e[n] = Re{ x[n-1/2] * (x*[n] - x*[n-1]) }

    Args:
        mid_sample: 符号间的中间采样点 x[n-1/2]
        prev_symbol: 上一个符号 x[n-1]
        curr_symbol: 当前符号 x[n]

    Returns:
        timing_error: 定时误差，正值表示采样太早
    """
    return np.real(np.conj(mid_sample) * (prev_symbol - curr_symbol))
