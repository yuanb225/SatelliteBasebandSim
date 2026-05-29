"""DVB-S2 比特交织器

Reference: ETSI EN 302 307-1 V1.4.1, Section 5.4.4

DVB-S2 使用块交织 (block interleaver):
  - 对于8PSK/16APSK/32APSK: 列写行读, 列数 = bits_per_symbol
  - QPSK没有交织 (bits_per_symbol = 2, 不需要)
"""

import numpy as np


class BitInterleaver:
    """DVB-S2 比特交织器

    将编码后的比特按列写入、按行读出，打破连续比特的相关性。

    Usage:
        ilv = BitInterleaver('8PSK')
        interleaved = ilv.interleave(bits)
        deinterleaved = ilv.deinterleave(interleaved)
    """

    def __init__(self, modulation='8PSK'):
        self.modulation = modulation.upper()
        self.columns = {
            'QPSK': 2,
            '8PSK': 3,
            '16APSK': 4,
            '32APSK': 5,
        }[self.modulation]

    def interleave(self, bits):
        """比特交织

        将比特序列排列成 N_rows x N_cols 的矩阵:
        - 按列写入 (column-by-column)
        - 按行读出 (row-by-row)

        Args:
            bits: 1-D array of bits

        Returns:
            interleaved: 1-D array of interleaved bits
        """
        bits = np.asarray(bits, dtype=np.uint8)
        total = len(bits)

        if self.columns == 2:
            return bits.copy()  # QPSK: no interleaving per DVB-S2

        rows = total // self.columns
        if total % self.columns != 0:
            pad = self.columns - (total % self.columns)
            bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])

        rows = len(bits) // self.columns

        # Reshape to matrix, write column by column
        matrix = bits.reshape(self.columns, rows).T  # [rows, cols]

        # Read row by row
        return matrix.flatten()

    def deinterleave(self, bits):
        """比特解交织"""
        bits = np.asarray(bits, dtype=np.uint8)

        if self.columns == 2:
            return bits.copy()

        total = len(bits)
        rows = total // self.columns

        # Write row by row
        matrix = bits.reshape(rows, self.columns)

        # Read column by column
        deinterleaved = matrix.T.flatten()

        return deinterleaved
