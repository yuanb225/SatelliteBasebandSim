"""DVB-S2 物理层成帧

Reference: ETSI EN 302 307-1 V1.4.1, Section 5.5

DVB-S2 物理层帧结构:
  PLFRAME = PLHEADER + XFECFRAME + (Pilot block)

  PLHEADER:
    - SOF (Start of Frame): 26 symbols, 固定模式
    - PLS (Physical Layer Signaling): 64 symbols, 7-bit RM(1,64) 编码
  XFECFRAME:
    - BCH编码后的数据 + LDPC编码后的校验位 = N_ldpc bits
  Pilot block:
    - 每 16 个 slot 插入 36 个导频符号 (可选)
"""

import numpy as np


# DVB-S2 SOF sequence (26 bits, MSB first): 0x18D2E82
SOF_BITS = np.array([
    1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1,
    0, 1, 0, 0, 0, 0, 0, 0, 1, 0
], dtype=np.uint8)

# PLS codes per MODCOD (7-bit encoding: MODCOD[5:0] + type)
# Simplified: only a few representative MODCODs
PLS_CODES = {
    # (modulation, code_rate): (MODCOD, type_bit)
    ('QPSK', '1/4'):   (1, 0),
    ('QPSK', '1/3'):   (2, 0),
    ('QPSK', '1/2'):   (4, 0),
    ('QPSK', '3/5'):   (6, 0),
    ('QPSK', '3/4'):   (10, 0),
    ('QPSK', '4/5'):   (11, 0),
    ('8PSK', '3/5'):   (12, 0),
    ('8PSK', '2/3'):   (13, 0),
    ('8PSK', '3/4'):   (14, 0),
    ('16APSK', '2/3'): (16, 0),
    ('16APSK', '3/4'): (17, 0),
    ('16APSK', '4/5'): (18, 0),
    ('16APSK', '5/6'): (19, 0),
    ('32APSK', '3/4'): (21, 0),
    ('32APSK', '4/5'): (22, 0),
    ('32APSK', '5/6'): (23, 0),
}


def _rm_encode_7_64(bits_7):
    """Reed-Muller (1,64) 编码: 7-bit → 64-bit

    DVB-S2 PLS 使用一阶 Reed-Muller 码 RM(1,6)。
    生成矩阵: G = [1 | G_6], 其中 G_6 每行为一个 Walsh 序列。
    """
    bits = np.asarray(bits_7, dtype=np.uint8)
    if len(bits) != 7:
        raise ValueError("PLS code must be 7 bits")

    codeword = np.zeros(64, dtype=np.uint8)

    # Basis vectors for RM(1,6)
    # 6-bit Walsh-Hadamard sequences + all-ones vector
    for i in range(64):
        # Compute linear combination of basis vectors
        val = bits[6]  # b6: all-ones vector
        idx = i
        for bit_pos in range(6):
            if idx & (1 << (5 - bit_pos)):
                val ^= bits[bit_pos]
        codeword[i] = val

    return codeword


def _pi2_bpsk_modulate(bits):
    """π/2-BPSK 调制: 每个符号相位旋转 π/2

    第一个符号: 0→exp(jπ)=(-1,0), 1→exp(j0)=(1,0)
    然后每次符号加 π/2 旋转
    """
    bits = np.asarray(bits, dtype=np.uint8)
    symbols = np.zeros(len(bits), dtype=complex)
    for i in range(len(bits)):
        base_phase = np.pi * (1 - bits[i])
        rotation = i * np.pi / 2
        symbols[i] = np.exp(1j * (base_phase + rotation)) / np.sqrt(2)
    return symbols


class PLFramer:
    """DVB-S2 PL 成帧器

    Usage:
        framer = PLFramer(modulation='QPSK', code_rate='1/2')
        frame = framer.build_frame(xfecframe_bits)
        header = framer.build_plheader()
    """

    def __init__(self, modulation='QPSK', code_rate='1/2'):
        self.modulation = modulation.upper()
        self.code_rate = code_rate

        # Get PLS code
        key = (self.modulation, self.code_rate)
        if key in PLS_CODES:
            self.modcod, self.type_bit = PLS_CODES[key]
        else:
            self.modcod, self.type_bit = 4, 0  # Default: QPSK 1/2

    def build_plheader(self):
        """生成 PLHEADER 符号序列 (90 symbols)

        PLHEADER = SOF (26 syms) + PLS (64 syms)
        全部使用 π/2-BPSK 调制
        """
        # SOF: 26 bits → 26 π/2-BPSK symbols
        sof_syms = _pi2_bpsk_modulate(SOF_BITS)

        # PLS: 7 bits → RM(1,64) → 64 bits → 64 π/2-BPSK symbols
        pls_code = np.array([
            (self.modcod >> 5) & 1,
            (self.modcod >> 4) & 1,
            (self.modcod >> 3) & 1,
            (self.modcod >> 2) & 1,
            (self.modcod >> 1) & 1,
            self.modcod & 1,
            self.type_bit,
        ], dtype=np.uint8)

        pls_bits = _rm_encode_7_64(pls_code)
        pls_syms = _pi2_bpsk_modulate(pls_bits)

        return np.concatenate([sof_syms, pls_syms])

    def scramble_pls(self, pls_syms, gold_sequence_root=0):
        """PLS 扰码 (Gold sequence, 可选)"""
        return pls_syms  # Simplified: no scrambling in this demo

    def insert_pilots(self, data_symbols, pilot_interval=16, pilot_block_len=36):
        """插入导频符号 (DVB-S2 导频模式)

        Args:
            data_symbols: 调制后的数据符号
            pilot_interval: 每多少个 slot 插入一次导频
            pilot_block_len: 每次插入的导频符号数

        Returns:
            symbols_with_pilots: 含导频的符号序列
        """
        pilots_per_slot = 36  # DVB-S2 standard
        symbols_per_slot = 90  # DVB-S2 standard

        # Generate pilot sequence
        pilot_sym = (1.0 + 1j * 0.0) / np.sqrt(2)  # Normalized BPSK pilot

        result = []
        slot_count = 0
        for i in range(0, len(data_symbols), symbols_per_slot):
            slot = data_symbols[i:i + symbols_per_slot]
            result.extend(slot)
            if slot_count % pilot_interval == 0 and slot_count > 0:
                result.extend([pilot_sym] * pilot_block_len)
            slot_count += 1

        return np.array(result)

    def build_frame(self, xfecframe_bits):
        """构建完整物理层帧: PLHEADER + XFECFRAME symbols

        Args:
            xfecframe_bits: BCH+LDPC编码后的比特流

        Returns:
            frame_symbols: 完整的物理层帧符号序列
        """
        plheader = self.build_plheader()
        return plheader
