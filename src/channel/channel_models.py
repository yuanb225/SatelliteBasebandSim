"""卫星信道模型

包含:
  - AWGN (加性高斯白噪声)
  - 相位噪声 (LO 相噪模型)
  - 多普勒频移 (LEO 卫星场景)
  - 雨衰模型 (Ku/Ka 频段, ITU-R P.618)
"""

import numpy as np


class AWGNChannel:
    """AWGN 信道

    添加复高斯白噪声。

    Usage:
        awgn = AWGNChannel()
        noisy = awgn.add_noise(signal, snr_db=10.0)
    """

    def add_noise(self, signal, snr_db):
        """对复数信号添加 AWGN

        Args:
            signal: 复数基带信号
            snr_db: 信噪比 Es/N0 (dB)

        Returns:
            noisy_signal: signal + noise
            noise_power: 实际使用的噪声功率
        """
        signal = np.asarray(signal, dtype=complex)
        signal_power = np.mean(np.abs(signal) ** 2)
        snr_linear = 10.0 ** (snr_db / 10.0)
        noise_power = signal_power / snr_linear

        # Complex AWGN: variance = noise_power (total for I+Q)
        noise = np.sqrt(noise_power / 2.0) * (
            np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape)
        )
        return signal + noise, noise_power

    def get_ebn0_from_esn0(self, esn0_db, code_rate, bits_per_symbol):
        """Es/N0 转 Eb/N0

        Eb/N0 (dB) = Es/N0 (dB) - 10*log10(code_rate * bits_per_symbol)
        """
        return esn0_db - 10.0 * np.log10(code_rate * bits_per_symbol)


class PhaseNoiseChannel:
    """相位噪声信道模型

    模拟本振 (LO) 的相位噪声，典型模型为:
      - 白频率噪声 (f^-2): 随机游走相位
      - 闪烁相位噪声 (f^-1)
      - 白相位噪声 (f^0)

    简化模型: 高斯随机游走 + 高斯白噪声

    Usage:
        pn = PhaseNoiseChannel(phase_noise_dbc_hz=-60, corner_freq=100e3)
        signal_with_pn = pn.apply(signal, fs=1e6)
    """

    def __init__(self, phase_noise_dbc_hz=-60.0, corner_freq=100e3):
        """相位噪声模型

        Args:
            phase_noise_dbc_hz: 相位噪声水平 (dBc/Hz @ corner_freq)
            corner_freq: 拐角频率 (Hz)
        """
        self.pn_dbc_hz = phase_noise_dbc_hz
        self.corner_freq = corner_freq

    def apply(self, signal, fs):
        """对信号施加相位噪声

        Args:
            signal: 复数基带信号
            fs: 采样率 (Hz)

        Returns:
            signal_with_pn: 受相位噪声影响的信号
        """
        signal = np.asarray(signal, dtype=complex)
        N = len(signal)

        # Phase noise variance per sample
        # Simplified: white phase noise model
        pn_magnitude = 10.0 ** (self.pn_dbc_hz / 10.0)

        # Generate phase noise process
        # Combination of random walk and white noise
        phase_noise_std = np.sqrt(pn_magnitude * fs / 2.0)

        # Random walk component (f^-2)
        rw = np.cumsum(np.random.randn(N) * phase_noise_std / np.sqrt(fs))

        # White component (f^0)
        white = np.random.randn(N) * phase_noise_std * 0.1

        phase = rw + white

        return signal * np.exp(1j * phase)


class DopplerChannel:
    """多普勒频移信道

    模拟 LEO 卫星运动引起的多普勒频移。

    Usage:
        doppler = DopplerChannel()
        signal_with_doppler = doppler.apply(signal, fs=1e6, doppler_shift=200e3, doppler_rate=1e3)
    """

    def apply(self, signal, fs, doppler_shift=0.0, doppler_rate=0.0):
        """施加多普勒频移

        Args:
            signal: 复数基带信号
            fs: 采样率 (Hz)
            doppler_shift: 初始多普勒频移 (Hz)
            doppler_rate: 多普勒变化率 (Hz/s)，模拟LEO过顶场景

        Returns:
            signal_with_doppler: 受多普勒影响的信号
        """
        signal = np.asarray(signal, dtype=complex)
        N = len(signal)
        t = np.arange(N) / fs

        # Instantaneous frequency: f(t) = doppler_shift + doppler_rate * t
        df = doppler_shift + 0.5 * doppler_rate * t
        phase = 2.0 * np.pi * df * t

        return signal * np.exp(1j * phase)


class RainAttenuation:
    """雨衰模型 (ITU-R P.618)

    适用于 Ku/Ka 频段卫星通信链路预算。

    Usage:
        rain = RainAttenuation()
        attenuation_db = rain.compute(freq_ghz=12.0, elevation_deg=30, availability=99.9)
    """

    def compute(self, freq_ghz, elevation_deg, availability=99.9):
        """计算雨衰值

        Args:
            freq_ghz: 载波频率 (GHz), 范围 1-55 GHz
            elevation_deg: 仰角 (degrees)
            availability: 链路可用度 (%), 典型值 99.5-99.99

        Returns:
            attenuation_db: 雨衰 (dB)
        """
        import numpy as np

        # ITU-R P.618 simplified model
        # Step 1: Specific attenuation γ_R = k * R_0.01^α
        # For Ku-band (12 GHz), approximate coefficients
        k_h = 0.0188 * freq_ghz ** 0.5
        alpha_h = 1.217 * freq_ghz ** 0.1

        # Rain rate exceeded 0.01% of time (depends on rain climate zone)
        # ITU-R recommends lookup tables; here use a representative value
        p_outage = 100.0 - availability  # outage %
        if p_outage <= 0.001:
            R_p = 100  # mm/h
        elif p_outage <= 0.01:
            R_p = 60
        elif p_outage <= 0.1:
            R_p = 30
        elif p_outage <= 1.0:
            R_p = 12
        else:
            R_p = 5

        # Specific attenuation
        gamma_r = k_h * (R_p ** alpha_h)  # dB/km

        # Effective path length through rain
        # Simplified: slant path = rain_height / sin(elevation)
        h_r = 4.0  # rain height km (typical)
        elev_rad = np.radians(max(elevation_deg, 5.0))
        L_s = h_r / np.sin(elev_rad)

        # Reduction factor
        L0 = 35 * np.exp(-0.015 * R_p)
        r = 1.0 / (1.0 + L_s / L0)

        return gamma_r * L_s * r
