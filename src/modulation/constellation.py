"""DVB-S2/S2X 星座映射表

Reference: ETSI EN 302 307-1 V1.4.1, Section 5.4
"""

import numpy as np

# DVB-S2 constellation parameters: ring ratios per MODCOD
# Format: {modulation: {code_rate: ring_ratio(s)}}
# For QPSK and 8PSK, all points on unit circle
# For 16APSK: γ = R2/R1 (outer ring / inner ring)
# For 32APSK: γ1 = R2/R1, γ2 = R3/R1

DVB_S2_PARAMS = {
    'QPSK': {
        '1/4': {'rings': [1.0], 'pts_per_ring': [4]},
        '1/3': {'rings': [1.0], 'pts_per_ring': [4]},
        '2/5': {'rings': [1.0], 'pts_per_ring': [4]},
        '1/2': {'rings': [1.0], 'pts_per_ring': [4]},
        '3/5': {'rings': [1.0], 'pts_per_ring': [4]},
        '2/3': {'rings': [1.0], 'pts_per_ring': [4]},
        '3/4': {'rings': [1.0], 'pts_per_ring': [4]},
        '4/5': {'rings': [1.0], 'pts_per_ring': [4]},
        '5/6': {'rings': [1.0], 'pts_per_ring': [4]},
        '8/9': {'rings': [1.0], 'pts_per_ring': [4]},
        '9/10': {'rings': [1.0], 'pts_per_ring': [4]},
    },
    '8PSK': {
        '3/5':  {'rings': [1.0], 'pts_per_ring': [8]},
        '2/3':  {'rings': [1.0], 'pts_per_ring': [8]},
        '3/4':  {'rings': [1.0], 'pts_per_ring': [8]},
        '5/6':  {'rings': [1.0], 'pts_per_ring': [8]},
        '8/9':  {'rings': [1.0], 'pts_per_ring': [8]},
        '9/10': {'rings': [1.0], 'pts_per_ring': [8]},
    },
    '16APSK': {
        # DVB-S2: 4 inner + 12 outer = 16 points
        '2/3':  {'rings': [0.447, 1.0], 'pts_per_ring': [4, 12]},
        '3/4':  {'rings': [0.333, 1.0], 'pts_per_ring': [4, 12]},
        '4/5':  {'rings': [0.250, 1.0], 'pts_per_ring': [4, 12]},
        '5/6':  {'rings': [0.200, 1.0], 'pts_per_ring': [4, 12]},
        '8/9':  {'rings': [0.154, 1.0], 'pts_per_ring': [4, 12]},
        '9/10': {'rings': [0.125, 1.0], 'pts_per_ring': [4, 12]},
    },
    '32APSK': {
        # DVB-S2: 4 inner + 12 middle + 16 outer = 32 points
        '3/4':  {'rings': [0.250, 0.500, 1.0], 'pts_per_ring': [4, 12, 16]},
        '4/5':  {'rings': [0.200, 0.400, 1.0], 'pts_per_ring': [4, 12, 16]},
        '5/6':  {'rings': [0.167, 0.333, 1.0], 'pts_per_ring': [4, 12, 16]},
        '8/9':  {'rings': [0.125, 0.250, 1.0], 'pts_per_ring': [4, 12, 16]},
        '9/10': {'rings': [0.111, 0.222, 1.0], 'pts_per_ring': [4, 12, 16]},
    },
}


def _qpsk_mapping():
    """QPSK Gray mapping: bits (b0,b1) -> symbol (I,Q)
    b0b1: 00->(1,1), 01->(1,-1), 11->(-1,-1), 10->(-1,1)
    Normalized so E[|s|^2] = 1
    """
    a = 1.0 / np.sqrt(2)
    return np.array([a + 1j*a, a - 1j*a, -a - 1j*a, -a + 1j*a])


def _psk_mapping(M):
    """M-PSK Gray mapping, points on unit circle.
    Angle offset π/M for QPSK to match DVB-S2 convention.
    """
    bits_per_sym = int(np.log2(M))
    gray = np.arange(M) ^ (np.arange(M) >> 1)
    if M == 4:
        return _qpsk_mapping()
    phi = 2 * np.pi * gray / M
    return np.exp(1j * phi)


def _apsk_mapping(bits_per_sym, ring_config):
    """DVB-S2 APSK星座映射

    ring_config keys:
      - 'rings': 各环的半径比 (归一化前)
      - 'pts_per_ring': 各环的点数 (DVB-S2: 16APSK=[4,12], 32APSK=[4,12,16])
    """
    gamma = ring_config['rings']
    pts_per_ring = ring_config['pts_per_ring']
    n_rings = len(gamma)
    total = 1 << bits_per_sym

    assert sum(pts_per_ring) == total, \
        f"Ring point sum {sum(pts_per_ring)} != {total}"

    constellation = np.zeros(total, dtype=complex)
    idx = 0
    ring_total_energy = 0.0

    for r, (ratio, n_pts) in enumerate(zip(gamma, pts_per_ring)):
        phase_offset = 0.0
        if n_pts == 4:
            phase_offset = np.pi / 4  # QPSK-like
        elif r > 0:
            phase_offset = np.pi / n_pts  # rotate outer rings

        for k in range(n_pts):
            # Gray coding within each ring
            gray_k = k ^ (k >> 1)
            phi = 2 * np.pi * gray_k / n_pts + phase_offset
            constellation[idx] = ratio * np.exp(1j * phi)
            idx += 1

        ring_total_energy += n_pts * ratio**2

    # Normalize to unit average energy
    norm = np.sqrt(total / ring_total_energy)
    return constellation * norm


def get_constellation(modulation, code_rate='1/2'):
    """返回指定调制方式和码率对应的归一化星座点。

    Args:
        modulation: 'QPSK', '8PSK', '16APSK', '32APSK'
        code_rate: DVB-S2码率字符串

    Returns:
        np.ndarray of complex symbols, normalized to E[|s|^2] = 1
    """
    modulation = modulation.upper()
    if modulation == 'QPSK':
        return _qpsk_mapping()
    elif modulation == '8PSK':
        return _psk_mapping(8)
    elif modulation in ('16APSK', '32APSK'):
        bits = 4 if modulation == '16APSK' else 5
        if code_rate not in DVB_S2_PARAMS[modulation]:
            code_rate = list(DVB_S2_PARAMS[modulation].keys())[0]
        return _apsk_mapping(bits, DVB_S2_PARAMS[modulation][code_rate])
    else:
        raise ValueError(f"Unsupported modulation: {modulation}")


def get_bits_per_symbol(modulation):
    """返回调制方式对应的每符号比特数"""
    return {
        'QPSK': 2, '8PSK': 3, '16APSK': 4, '32APSK': 5
    }[modulation.upper()]
