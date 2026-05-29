"""物理层扰码器

DVB-S2 物理层扰码:
  - 使用 PN (Pseudo-Noise) 序列对数据比特进行随机化
  - 生成多项式: g(x) = 1 + x^14 + x^15
  - 序列长度: 2^15 - 1 = 32767

每个 PLFRAME 开始前扰码器重新初始化。
初始化序列:
  100101010000000 (对应寄存器初始值)

扰码器与解扰器使用相同的 PN 序列 (XOR 操作自逆)。
"""

import numpy as np


class Scrambler:
    """DVB-S2 物理层扰码器/解扰器

    Usage:
        scr = Scrambler()
        scrambled = scr.scramble(data_bits)
        descrambled = scr.scramble(scrambled)  # 自逆
    """

    def __init__(self):
        # PN generator polynomial: g(x) = 1 + x^14 + x^15
        self.gen_poly = (1 << 14) | (1 << 15)
        # Initial sequence per DVB-S2: 100101010000000
        self.init_state = 0b100101010000000  # 15-bit LFSR

    def scramble(self, bits):
        """扰码/解扰 (自逆操作)

        XOR input bits with PN sequence.

        Args:
            bits: 1-D array of data bits (0/1)

        Returns:
            scrambled: 1-D array of scrambled bits
        """
        bits = np.asarray(bits, dtype=np.uint8)
        pn = self._generate_pn(len(bits))
        return bits ^ pn

    def _generate_pn(self, length):
        """生成 PN 序列

        LFSR: x[n+15] = x[n+14] XOR x[n]
        """
        lfsr = self.init_state & 0x7FFF  # 15-bit mask
        pn = np.zeros(length, dtype=np.uint8)

        for i in range(length):
            pn[i] = lfsr & 1  # Output LSB
            # Update LFSR
            feedback = ((lfsr >> 14) & 1) ^ ((lfsr >> 13) & 1)
            lfsr = ((lfsr >> 1) | (feedback << 14)) & 0x7FFF

        return pn
