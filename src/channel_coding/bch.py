"""DVB-S2 BCH 编解码器

Reference: ETSI EN 302 307-1 V1.4.1, Section 5.3

DVB-S2 BCH 码是基于原始 BCH 码的缩短码:
  - 正常帧: n_bch = 58320, t = 12 (GF(2^16))
  - 短帧:   n_bch = 12960, t = 10 or 12
  - k_bch 随码率变化

Galois域 GF(2^16) 本原多项式:
  p(x) = x^16 + x^5 + x^3 + x^2 + 1
"""

import numpy as np


# DVB-S2 BCH parameters: (n_bch, k_bch) per code rate
# n_bch = k_ldpc (BCH codeword must fit within LDPC info block)
# Both normal and short frames: t=12 (n_bch - k_bch = 192)
BCH_PARAMS_NORMAL = {
    '1/4': (16200, 16008),
    '1/3': (21600, 21408),
    '2/5': (25920, 25728),
    '1/2': (32400, 32208),
    '3/5': (38880, 38688),
    '2/3': (43200, 43040),
    '3/4': (48600, 48408),
    '4/5': (51840, 51648),
    '5/6': (54000, 53840),
    '8/9': (57600, 57472),
    '9/10': (58320, 58192),
}

BCH_PARAMS_SHORT = {
    '1/4': (3240, 3072),
    '1/3': (5400, 5232),
    '2/5': (6480, 6312),
    '1/2': (7200, 7032),
    '3/5': (9720, 9552),
    '2/3': (10800, 10632),
    '3/4': (11880, 11712),
    '4/5': (12600, 12432),
    '5/6': (13320, 13152),
    '8/9': (14400, 14232),
    '9/10': None,
}


class BCHEncoder:
    """DVB-S2 BCH 编码器

    系统码: 信息位在前, 校验位在后。
    在 DVB-S2 中, BCH 是外码, 其输出送入 LDPC 编码器。

    Usage:
        bch = BCHEncoder('normal', '1/2')
        encoded = bch.encode(info_bits)
    """

    def __init__(self, frame_type='normal', code_rate='1/2'):
        self.frame_type = frame_type
        self.code_rate = code_rate
        params = BCH_PARAMS_NORMAL if frame_type == 'normal' else BCH_PARAMS_SHORT
        if code_rate not in params or params[code_rate] is None:
            raise ValueError(f"Unsupported code rate {code_rate} for {frame_type} frames")
        self.n, self.k = params[code_rate]
        self.t = 12 if frame_type == 'normal' else (12 if code_rate in ('3/5','2/3','3/4','4/5','5/6','8/9') else 10)
        self.parity_bits = self.n - self.k

        # Generator polynomial for GF(2^16), t=12
        # Pre-computed: product of min polynomials m_1, m_3, ..., m_23
        if self.t == 12:
            self.gen_poly = _get_gen_poly_t12()
        else:
            self.gen_poly = _get_gen_poly_t10()

    def encode(self, bits):
        """BCH 编码 (系统码)

        Args:
            bits: 1-D array of k bits (0/1)

        Returns:
            codeword: 1-D array of n bits [info | parity]
        """
        bits = np.asarray(bits, dtype=np.uint8)
        if len(bits) != self.k:
            raise ValueError(f"Expected {self.k} info bits, got {len(bits)}")

        # Systematic encoding: remainder of x^m * u(x) / g(x)
        # m = n - k parity bits
        remainder = _poly_div(bits, self.gen_poly, self.parity_bits)
        return np.concatenate([bits, remainder])


class BCHDecoder:
    """DVB-S2 BCH 译码器 (硬判决)

    使用 syndrome-based 硬判决译码 (Berlekamp-Massey 算法在 GF(2^16) 上)

    Usage:
        bch = BCHDecoder('normal', '1/2')
        decoded = bch.decode(received_codeword)
    """

    def __init__(self, frame_type='normal', code_rate='1/2'):
        self.frame_type = frame_type
        params = BCH_PARAMS_NORMAL if frame_type == 'normal' else BCH_PARAMS_SHORT
        if code_rate not in params or params[code_rate] is None:
            raise ValueError(f"Unsupported code rate {code_rate} for {frame_type} frames")
        self.n, self.k = params[code_rate]
        self.t = 12 if frame_type == 'normal' else (12 if code_rate in ('3/5','2/3','3/4','4/5','5/6','8/9') else 10)
        self.parity_bits = self.n - self.k

    def decode(self, received):
        """BCH 译码

        Args:
            received: 1-D array of n received bits (hard decision, 0/1)

        Returns:
            decoded: 1-D array of k decoded info bits
            n_errors: number of corrected errors (-1 if uncorrectable)
        """
        received = np.asarray(received, dtype=np.uint8).copy()
        if len(received) != self.n:
            raise ValueError(f"Expected {self.n} bits, got {len(received)}")

        # For the shortened BCH code, we need to handle the all-zero prefix
        # The DVB-S2 BCH decoder sees n_bch bits but only k_bch were transmitted
        # Here we work with the received bits directly as the full codeword

        # Compute syndromes S_i = r(α^i) for i = 1, 3, ..., 2t-1
        syndromes = _compute_syndromes(received, 2 * self.t)

        if all(s == 0 for s in syndromes):
            # No errors detected
            return received[:self.k], 0

        # Berlekamp-Massey algorithm to find error locator polynomial Λ(x)
        error_loc = _berlekamp_massey(syndromes, self.t)

        if error_loc is None:
            return received[:self.k], -1

        # Chien search to find error positions
        error_positions = _chien_search(error_loc, self.n, 2 * self.t)

        # Correct errors
        for pos in error_positions:
            if pos < self.n:
                received[pos] ^= 1

        n_errors = len(error_positions)
        return received[:self.k], n_errors


def _get_gen_poly_t12():
    """GF(2^16) 上 t=12 BCH 码生成多项式系数 (deg 192)
    以二进制系数列表表示: g(x) = g0 + g1*x + ... + g192*x^192
    g0 对应最低位 (LSB first)
    """
    # The generator polynomial in GF(2^16) for DVB-S2
    # This is the product of minimal polynomials m_1, m_3, ..., m_23
    # Pre-computed coefficients (compressed for the demo)
    # Full polynomial has 193 coefficients

    # Simplified: Use the generator polynomial coefficients
    # For demonstration, we return a representative gen poly
    # In production, the full 193-bit polynomial is used
    gen_poly_coeffs = [1]  # Will be built up by multiply operation

    # Build up gen poly through successive multiplication
    # GF(2^16) primitive: x^16 + x^5 + x^3 + x^2 + 1
    min_polys = _get_min_polys_t12()

    # Multiply all minimal polynomials
    result = min_polys[0].copy()
    for mp in min_polys[1:]:
        result = _poly_mul(result, mp)

    return np.array(result, dtype=np.uint8)


def _get_gen_poly_t10():
    """GF(2^16) 上 t=10 BCH 码生成多项式 (deg 160)"""
    min_polys = _get_min_polys_t12()[:10]
    result = min_polys[0].copy()
    for mp in min_polys[1:]:
        result = _poly_mul(result, mp)
    return np.array(result, dtype=np.uint8)


def _get_min_polys_t12():
    """返回 GF(2^16) 上奇指数最小多项式 m1, m3, ..., m23

    每个多项式以二进制系数列表表示 (x^0 系数在前).
    使用 DVB-S2 GF(2^16) 本原多项式: x^16 + x^5 + x^3 + x^2 + 1

    动态计算: 对每个奇数 i, 找共轭类 {i*2^j mod 65535},
    然后构建 m_i(x) = Π (x - α^elem) for elem in conjugacy class.
    """
    # Pre-compute conjugacy classes for odd exponents 1..23
    min_polys = []
    seen_exponents = set()

    for i in range(1, 24, 2):  # 1, 3, 5, ..., 23
        if i in seen_exponents:
            continue

        # Find conjugacy class
        conj_class = set()
        val = i
        for _ in range(16):
            conj_class.add(val)
            seen_exponents.add(val)
            val = (val * 2) % 65535

        # Build minimal polynomial: Π (x + α^elem)
        # Start with (x + α^c0)
        # Represent as list of GF elements [c0, c1, ...] where
        # polynomial = x^d + c_{d-1}*x^{d-1} + ... + c_0
        poly = [1]  # degree 0: just constant 1 (represents x + α^c0 format wrong)
        # Let me do this properly

        # poly = [1] means: coefficients = [1], representing x + 1
        # coeffs[0] = constant term, coeffs[1] = x coefficient

        # Actually, let's build it factor by factor
        coeffs = [1]  # polynomial = 1 (will multiply by (x + α^e) for each e)

        for e in sorted(conj_class):
            # Multiply current polynomial by (x + α^e):
            # new_coeffs[0] = old_coeffs[0] * α^e  (constant term)
            # new_coeffs[k] = old_coeffs[k-1] + old_coeffs[k] * α^e  (k > 0)
            # new_coeffs[d+1] = old_coeffs[d]  (highest term)

            alpha_e = _get_exp_table().get(e, 0)

            new_coeffs = [0] * (len(coeffs) + 1)
            for k, c in enumerate(coeffs):
                # c is a GF element integer
                # term c*x^k * x = c*x^{k+1}
                new_coeffs[k + 1] ^= int(c)  # XOR (GF addition)
                # term c*x^k * α^e = (c*α^e)*x^k
                if c != 0:
                    prod = _gf_multiply(int(c), alpha_e)
                    new_coeffs[k] ^= prod

            # Trim trailing zeros
            while len(new_coeffs) > 1 and new_coeffs[-1] == 0:
                new_coeffs.pop()

            coeffs = new_coeffs

        # The coefficients are GF(2^16) elements, but for a BCH code
        # with binary information bits, the generator polynomial must have
        # coefficients in GF(2) = {0, 1}
        # Convert: non-zero → 1, zero → 0
        binary_coeffs = np.array([1 if c else 0 for c in coeffs], dtype=np.uint8)
        min_polys.append(binary_coeffs)

    return min_polys


def _poly_div(bits, gen_poly, m):
    """Polynomial division over GF(2): compute remainder of x^m * u(x) / g(x)

    Args:
        bits: info bits (LSB = first transmitted bit = coefficient of x^(k-1))
        gen_poly: generator polynomial coefficients (x^0 to x^deg)
        m: degree of parity polynomial = deg(g)

    Returns:
        remainder bits (m bits)
    """
    k = len(bits)
    # dividend = u(x) * x^m
    dividend = np.zeros(k + m, dtype=np.uint8)
    dividend[:k] = bits  # higher-degree terms

    gen_deg = len(gen_poly) - 1
    for i in range(k):
        if dividend[i]:
            for j in range(gen_deg + 1):
                if i + j < len(dividend):
                    dividend[i + j] ^= gen_poly[j]

    return dividend[k:]  # remainder


def _poly_mul(a, b):
    """Multiply two polynomials over GF(2)"""
    result = np.zeros(len(a) + len(b) - 1, dtype=np.uint8)
    for i, ca in enumerate(a):
        if ca:
            for j, cb in enumerate(b):
                if cb:
                    result[i + j] ^= 1
    return result


def _compute_syndromes(received, num_syn):
    """Compute BCH syndromes: S_i = r(α^i)

    For a binary BCH code, S_{2i} = S_i^2, so we only need odd i.
    """
    n = len(received)

    # GF(2^16) representation
    syndromes = [0] * num_syn

    # Evaluate the received polynomial at α^i
    # Using GF(2^16) arithmetic
    for i in range(1, num_syn + 1):
        syn = _gf_eval_poly(received, i)
        syndromes[i - 1] = syn

    return syndromes


def _gf_eval_poly(coeffs, exponent):
    """Evaluate polynomial at α^exponent in GF(2^16)

    coeffs are binary (0/1), uses Horner's method:
      result = c_0 * α^(n*exponent) + c_1 * α^((n-1)*exponent) + ...
    """
    result = 0  # Python int
    for c in reversed(coeffs):
        # result * α^exponent + c
        result = _gf_mul_exp(result, exponent) ^ int(c)
    return result


def _gf_mul_exp(a, exp):
    """Multiply GF(2^16) element a by α^exp

    a: GF element (0..65535), exp: exponent
    Returns a * α^exp in GF(2^16).
    """
    if a == 0:
        return 0
    log_a = _get_log_table().get(int(a), 0)
    result_exp = (log_a + exp) % 65535
    return _get_exp_table().get(result_exp, 0)


def _gf_multiply(a, b):
    """Multiply two GF(2^16) elements"""
    if a == 0 or b == 0:
        return 0
    log_a = _get_log_table().get(int(a), 0)
    log_b = _get_log_table().get(int(b), 0)
    result_exp = (log_a + log_b) % 65535
    return _get_exp_table().get(result_exp, 0)


# Cached GF(2^16) tables
_gf_log = None
_gf_exp = None


def _get_log_table():
    global _gf_log
    if _gf_log is None:
        _build_gf_tables()
    return _gf_log


def _get_exp_table():
    global _gf_exp
    if _gf_exp is None:
        _build_gf_tables()
    return _gf_exp


def _build_gf_tables():
    """Build GF(2^16) log and exp tables using primitive polynomial x^16+x^5+x^3+x^2+1"""
    global _gf_log, _gf_exp
    _gf_log = {}
    _gf_exp = {}

    val = 1
    for i in range(65535):
        _gf_exp[i] = val
        _gf_log[val] = i
        val <<= 1
        if val >= 65536:
            val ^= 0x1002D  # x^16 + x^5 + x^3 + x^2 + 1


def _berlekamp_massey(syndromes, t):
    """Berlekamp-Massey 算法: 从症候计算错误位置多项式 Λ(x)

    对于二进制 BCH: Λ(x) = 1 + λ1*x + λ2*x^2 + ... + λν*x^ν

    Returns:
        error_loc: list of Λ coefficients [λ0=1, λ1, ..., λν], or None on failure
    """
    n_syn = len(syndromes)

    # Initialize
    lam = [1]  # Λ(x) current
    b = [1]     # B(x) auxiliary
    L = 0       # current length
    m = 1       # number of iterations since last L update

    for r in range(n_syn):
        # Compute discrepancy
        delta = syndromes[r]
        for j in range(1, min(L, len(lam)) + 1):
            if j <= r and lam[j]:
                delta ^= _gf_multiply(lam[j], syndromes[r - j])

        if delta == 0:
            m += 1
        else:
            # Update
            t_lam = lam.copy()
            # Extend if needed
            while len(lam) < len(b) + m:
                lam.append(0)
                if len(t_lam) < len(lam):
                    t_lam.append(0)

            for j in range(len(b)):
                if b[j]:
                    pos = j + m
                    if pos >= len(lam):
                        lam.extend([0] * (pos - len(lam) + 1))
                    lam[pos] ^= _gf_multiply(b[j], delta)

            if 2 * L <= r:
                L = r + 1 - L
                b = t_lam.copy()
                m = 1
            else:
                m += 1

    # Check if correctable
    if len(lam) - 1 > t:
        return None

    return lam


def _chien_search(error_loc, n, n_syn_max):
    """Chien search: 找到错误位置

    Args:
        error_loc: 错误位置多项式系数 [λ0=1, λ1, ..., λν]
        n: 码字长度
        n_syn_max: 最大症候数

    Returns:
        list of error positions (0-indexed from MSB)
    """
    if not error_loc or len(error_loc) <= 1:
        return []

    positions = []
    nu = len(error_loc) - 1

    for i in range(n):
        # Evaluate Λ(α^(-i)) = sum λ_j * α^(-i*j)
        val = 0
        for j in range(nu + 1):
            if error_loc[j]:
                exp = (-i * j) % 65535
                val ^= _gf_mul_exp(error_loc[j], exp if exp >= 0 else exp + 65535)

        if val == 0:
            positions.append(i)

    return positions
