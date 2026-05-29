"""调制器：比特流 -> DVB-S2 复基带符号"""

import numpy as np
from .constellation import get_constellation, get_bits_per_symbol


class Modulator:
    """DVB-S2 调制器

    将比特序列映射为复数基带符号，支持 QPSK/8PSK/16APSK/32APSK。
    星座点按 DVB-S2 标准归一化至单位平均功率。

    Usage:
        mod = Modulator('QPSK')
        symbols = mod.modulate(np.array([0,1,1,0,1,0,0,1]))
    """

    def __init__(self, modulation='QPSK', code_rate='1/2'):
        self.modulation = modulation.upper()
        self.code_rate = code_rate
        self.bits_per_symbol = get_bits_per_symbol(self.modulation)
        self.constellation = get_constellation(self.modulation, self.code_rate)

    def modulate(self, bits):
        """将比特映射为调制符号。

        Args:
            bits: 1-D numpy array of 0/1 values. 长度必须为 bits_per_symbol 的整数倍。

        Returns:
            symbols: 1-D numpy array of complex symbols
        """
        bits = np.asarray(bits, dtype=np.uint8)
        if len(bits) % self.bits_per_symbol != 0:
            pad_len = self.bits_per_symbol - (len(bits) % self.bits_per_symbol)
            bits = np.concatenate([bits, np.zeros(pad_len, dtype=np.uint8)])

        # Reshape: each row is a group of bits_per_symbol bits
        bit_groups = bits.reshape(-1, self.bits_per_symbol)
        # Convert bit groups to integer indices
        indices = bit_groups.dot(1 << np.arange(self.bits_per_symbol)[::-1])
        return self.constellation[indices]

    def get_constellation_points(self):
        """返回归一化星座点数组"""
        return self.constellation
