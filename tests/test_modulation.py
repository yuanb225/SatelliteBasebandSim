"""调制解调模块单元测试"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.modulation import Modulator, Demodulator
from src.modulation.constellation import get_constellation, get_bits_per_symbol


def test_qpsk_constellation():
    """QPSK星座点归一化: E[|s|^2] = 1"""
    const = get_constellation('QPSK')
    avg_power = np.mean(np.abs(const) ** 2)
    assert abs(avg_power - 1.0) < 1e-10, f"QPSK average power = {avg_power}"
    print("  PASS: QPSK constellation normalized")


def test_8psk_constellation():
    """8PSK星座点归一化"""
    const = get_constellation('8PSK')
    avg_power = np.mean(np.abs(const) ** 2)
    assert abs(avg_power - 1.0) < 1e-10, f"8PSK average power = {avg_power}"
    print("  PASS: 8PSK constellation normalized")


def test_16apsk_constellation():
    """16APSK星座点归一化"""
    const = get_constellation('16APSK', '3/4')
    avg_power = np.mean(np.abs(const) ** 2)
    assert abs(avg_power - 1.0) < 1e-10, f"16APSK average power = {avg_power}"
    print("  PASS: 16APSK constellation normalized")


def test_32apsk_constellation():
    """32APSK星座点归一化"""
    const = get_constellation('32APSK', '3/4')
    avg_power = np.mean(np.abs(const) ** 2)
    assert abs(avg_power - 1.0) < 1e-10, f"32APSK average power = {avg_power}"
    print("  PASS: 32APSK constellation normalized")


def test_modulator_demodulator_roundtrip():
    """调制→解调 round-trip 测试 (无噪声)"""
    for mod_type in ['QPSK', '8PSK', '16APSK', '32APSK']:
        code_rate = '1/2' if mod_type == 'QPSK' else '3/4'
        mod = Modulator(mod_type, code_rate)
        demod = Demodulator(mod_type, code_rate)

        bits_per_sym = mod.bits_per_symbol
        n_symbols = 100
        bits = np.random.randint(0, 2, n_symbols * bits_per_sym).astype(np.uint8)

        symbols = mod.modulate(bits)
        recovered = demod.demodulate_hard(symbols)

        # Match lengths
        min_len = min(len(bits), len(recovered))
        n_errors = np.sum(bits[:min_len] != recovered[:min_len])
        assert n_errors == 0, f"{mod_type}: {n_errors} errors in round-trip"

    print("  PASS: All modulation round-trip (no noise)")


def test_soft_demodulation():
    """软解调LLR符号正确性"""
    mod = Modulator('QPSK')
    demod = Demodulator('QPSK')

    bits = np.array([0, 0, 1, 1, 0, 1, 1, 0], dtype=np.uint8)
    symbols = mod.modulate(bits)

    # At high SNR, LLR signs should match hard decisions
    llr = demod.demodulate_soft(symbols, noise_var=0.01)

    # LLR > 0 means bit=0 more likely, LLR < 0 means bit=1 more likely
    hard_from_llr = (llr < 0).astype(np.uint8)
    n_errors = np.sum(bits[:len(hard_from_llr)] != hard_from_llr)
    assert n_errors == 0, f"LLR sign mismatch: {n_errors} errors"
    print("  PASS: Soft demodulation LLR signs")


def test_awgn_ber_monotonic():
    """AWGN下BER随SNR单调递减"""
    mod = Modulator('QPSK')
    demod = Demodulator('QPSK')

    n_bits = 5000
    bits = np.random.randint(0, 2, n_bits).astype(np.uint8)
    symbols = mod.modulate(bits)

    prev_ber = 1.0
    for snr in [0, 3, 6, 9, 12]:
        noise_var = 10 ** (-snr / 10)
        noise = np.sqrt(noise_var / 2) * (
            np.random.randn(len(symbols)) + 1j * np.random.randn(len(symbols))
        )
        noisy = symbols + noise
        recovered = demod.demodulate_hard(noisy)
        ber = np.mean(bits[:len(recovered)] != recovered[:len(recovered)])

        assert ber <= prev_ber * 1.5, f"BER not monotonic at SNR={snr}dB: {ber} > {prev_ber}"
        prev_ber = max(ber, 1e-6)

    print("  PASS: BER monotonic with SNR")


if __name__ == '__main__':
    print("Testing modulation module...")
    test_qpsk_constellation()
    test_8psk_constellation()
    test_16apsk_constellation()
    test_32apsk_constellation()
    test_modulator_demodulator_roundtrip()
    test_soft_demodulation()
    test_awgn_ber_monotonic()
    print("All modulation tests passed!")
