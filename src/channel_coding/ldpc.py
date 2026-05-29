"""DVB-S2 LDPC 编解码器

Reference: ETSI EN 302 307-1 V1.4.1, Section 5.3.2

DVB-S2 LDPC 码是一种 IRA (Irregular Repeat-Accumulate) 码:
  H = [H1 | H2]
  - H1: 稀疏矩阵，由 DVB-S2 标准地址表定义
  - H2: 阶梯型双对角矩阵，便于高效编码

编码: 利用 H2 的双对角结构直接计算校验位
译码: Normalized Min-Sum Algorithm (NMSA)
"""

import numpy as np
from .dvb_s2_tables import (
    DVB_S2_NORMAL_PARAMS, DVB_S2_SHORT_PARAMS,
    R1_2_ADDRESSES,
)


class LDPCEncoder:
    """DVB-S2 LDPC 编码器

    IRA 结构编码: 利用 H2 的双对角矩阵直接计算校验位。

    Usage:
        ldpc = LDPCEncoder('normal', '1/2')
        codeword = ldpc.encode(info_bits)  # [info | parity]
    """

    def __init__(self, frame_type='normal', code_rate='1/2'):
        self.frame_type = frame_type
        self.code_rate = code_rate

        params = DVB_S2_NORMAL_PARAMS if frame_type == 'normal' else DVB_S2_SHORT_PARAMS
        if code_rate not in params:
            raise ValueError(f"Unsupported code rate: {code_rate}")
        self.K, self.N, self.Q, _ = params[code_rate]
        self.M = self.N - self.K

        # Get address table
        self.addresses = self._get_address_table(code_rate, frame_type)

    def _get_address_table(self, code_rate, frame_type):
        """获取 DVB-S2 地址表"""
        if frame_type == 'normal' and code_rate == '1/2':
            return R1_2_ADDRESSES
        elif frame_type == 'normal':
            # For rates without embedded tables, generate a random IRA code
            # with correct structure for demonstration
            return self._generate_demo_table()
        elif frame_type == 'short':
            return self._generate_demo_table()
        else:
            raise ValueError(f"No table for {frame_type} rate {code_rate}")

    def _generate_demo_table(self):
        """为未包含完整表的码率生成演示用 IRA 地址表"""
        n_groups = self.K // 360
        q = self.M // 360
        np.random.seed(42)

        table = []
        for g in range(n_groups):
            degree = 3 if g < 8 else 4
            addresses = sorted(np.random.choice(self.M, degree, replace=False))
            table.append(addresses)
        return table

    def encode(self, info_bits):
        """LDPC 编码

        DVB-S2 编码算法:
        1. 初始化所有校验位为0
        2. 对每个信息位组, 累加到指定的校验位地址
        3. 利用 H2 的双对角结构计算最终校验位:
           p0 = sum_j H1[0,j]*i_j
           pi = p_{i-1} + sum_j H1[i,j]*i_j  (i=1,...,M-1)

        Args:
            info_bits: 1-D array of K information bits (0/1)

        Returns:
            codeword: 1-D array of N bits [info | parity]
        """
        info_bits = np.asarray(info_bits, dtype=np.uint8)
        if len(info_bits) != self.K:
            raise ValueError(f"Expected {self.K} info bits, got {len(info_bits)}")

        K, M, Q = self.K, self.M, self.Q

        # Step 1: Initialize parity bits
        p = np.zeros(M, dtype=np.uint8)

        # Step 2: Accumulate information bits into parity check addresses
        for g in range(K // 360):
            group_start = g * 360
            for j in range(360):
                idx = group_start + j
                if idx >= K:
                    break
                if info_bits[idx]:
                    for addr in self.addresses[g]:
                        actual_addr = (addr + j * Q) % M
                        p[actual_addr] ^= 1

        # Step 3: Accumulate to get final parity bits
        # p[i] = p[i] XOR p[i-1] for i=1,...,M-1
        # (This is equivalent to the DVB-S2 encoding due to H2's structure)
        for i in range(1, M):
            p[i] ^= p[i - 1]

        return np.concatenate([info_bits, p])

    def _build_h1_column(self, col_idx):
        """Build a single column of the H1 submatrix from address tables."""
        M = self.M
        g = col_idx // 360
        offset = col_idx % 360
        addresses = self.addresses[g]
        actual = [(addr + offset * self.Q) % M for addr in addresses]
        return actual


class LDPCDecoder:
    """DVB-S2 LDPC 译码器 - Normalized Min-Sum Algorithm

    NMSA 译码:
      - 软判决迭代译码
      - 归一化因子 α 用于补偿 Min-Sum 近似

    Usage:
        ldpc = LDPCDecoder('normal', '1/2', max_iter=50)
        decoded, n_iter = ldpc.decode(llr_input)
    """

    def __init__(self, frame_type='normal', code_rate='1/2',
                 max_iter=50, alpha=0.75):
        self.frame_type = frame_type
        self.code_rate = code_rate
        self.max_iter = max_iter
        self.alpha = alpha  # Normalization factor for min-sum

        params = DVB_S2_NORMAL_PARAMS if frame_type == 'normal' else DVB_S2_SHORT_PARAMS
        if code_rate not in params:
            raise ValueError(f"Unsupported code rate: {code_rate}")
        self.K, self.N, self.Q, _ = params[code_rate]
        self.M = self.N - self.K

        # Get address table and build H matrix
        self.addresses = self._get_address_table(code_rate, frame_type)
        self._build_h_matrix()

    def _get_address_table(self, code_rate, frame_type):
        if frame_type == 'normal' and code_rate == '1/2':
            return R1_2_ADDRESSES
        else:
            # Generate consistent demo table
            np.random.seed(42)
            n_groups = self.K // 360
            table = []
            for g in range(n_groups):
                degree = 3 if g < 8 else 4
                addresses = sorted(np.random.choice(self.M, degree, replace=False).tolist())
                table.append(addresses)
            return table

    def _build_h_matrix(self):
        """构建稀疏 H 矩阵的行索引列表 (用于译码)

        对于 H2 (双对角部分):
          h2_rows[col] = [col, col+1] (mod M)
          (第一列额外连接行0)

        H matrix is M rows x N columns.
        Column 0..K-1: H1 part (from address tables)
        Column K..N-1: H2 part (dual diagonal)
        """
        M, K, N, Q = self.M, self.K, self.N, self.Q

        # Build row connections from each column's perspective
        self.col_to_rows = [[] for _ in range(N)]

        # H1 part: information columns
        for g in range(K // 360):
            for j in range(360):
                col = g * 360 + j
                if col >= K:
                    break
                for addr in self.addresses[g]:
                    row = (addr + j * Q) % M
                    self.col_to_rows[col].append(row)

        # H2 part: dual-diagonal
        for i in range(M):
            col = K + i
            self.col_to_rows[col].append(i)
            self.col_to_rows[col].append((i + 1) % M)

        # Also build row-to-columns
        self.row_to_cols = [[] for _ in range(M)]
        for col in range(N):
            for row in self.col_to_rows[col]:
                self.row_to_cols[row].append(col)

    def decode(self, llr_in, early_terminate=True):
        """Normalized Min-Sum LDPC 译码

        Args:
            llr_in: 输入 LLR (信道 LLR + 先验信息), 长度为 N
                    正值表示 bit=0 更可能
            early_terminate: 是否使用提前终止 (校验方程全满足时退出)

        Returns:
            decoded_bits: 译码后的 K 个信息位
            n_iterations: 实际迭代次数
            final_llr: 最终输出 LLR (可用于后续迭代)
        """
        N, M, K = self.N, self.M, self.K
        llr_in = np.asarray(llr_in, dtype=np.float64).flatten()

        if len(llr_in) != N:
            raise ValueError(f"Expected {N} LLR values, got {len(llr_in)}")

        # Initialize variable-to-check messages
        # For each variable node, store messages to each connected check node
        v2c = {}
        c2v = {}

        # Initialize v2c with input LLRs
        for col in range(N):
            for row in self.col_to_rows[col]:
                v2c[(col, row)] = llr_in[col]
                c2v[(row, col)] = 0.0

        hard_decision = np.zeros(N, dtype=np.uint8)

        for iteration in range(self.max_iter):
            # ---- Check node update ----
            for row in range(M):
                cols = self.row_to_cols[row]
                if not cols:
                    continue

                # Gather incoming messages to this check node
                signs = []
                magnitudes = []

                for col in cols:
                    msg = v2c.get((col, row), llr_in[col])
                    signs.append(1.0 if msg >= 0 else -1.0)
                    magnitudes.append(abs(msg))

                # Compute outgoing messages
                total_sign = 1.0
                for s in signs:
                    total_sign *= s

                for i, col in enumerate(cols):
                    other_sign = total_sign * signs[i]  # exclude self
                    # Find min magnitude excluding self
                    other_mags = magnitudes[:i] + magnitudes[i+1:]
                    min_mag = min(other_mags) if other_mags else 0.0

                    c2v[(row, col)] = other_sign * min_mag * self.alpha

            # ---- Variable node update ----
            for col in range(N):
                rows = self.col_to_rows[col]
                if not rows:
                    continue

                sum_msg = llr_in[col]

                for row in rows:
                    sum_msg += c2v.get((row, col), 0.0)

                # Update v2c messages
                for row in rows:
                    v2c[(col, row)] = sum_msg - c2v.get((row, col), 0.0)

                # Hard decision
                hard_decision[col] = 0 if sum_msg >= 0 else 1

            # Early termination: check all parity equations
            if early_terminate and iteration % 5 == 0:
                if self._check_parity(hard_decision):
                    # Valid codeword found
                    return hard_decision[:K], iteration + 1

        # Final hard decision
        final_llr = np.zeros(N)
        for col in range(N):
            final_llr[col] = llr_in[col]
            for row in self.col_to_rows[col]:
                final_llr[col] += c2v.get((row, col), 0.0)

        hard_decision = np.where(final_llr >= 0, 0, 1).astype(np.uint8)

        return hard_decision[:K], self.max_iter

    def _check_parity(self, bits):
        """Check if all parity equations are satisfied: H * bits^T = 0"""
        for row in range(self.M):
            parity = 0
            for col in self.row_to_cols[row]:
                parity ^= bits[col]
            if parity != 0:
                return False
        return True
