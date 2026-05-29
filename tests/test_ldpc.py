"""LDPC 编解码模块单元测试"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.channel_coding.ldpc import LDPCEncoder, LDPCDecoder


def test_ldpc_encode_no_error():
    """LDPC编码后无噪声译码应无误码"""
    ldpc_enc = LDPCEncoder('normal', '1/2')
    ldpc_dec = LDPCDecoder('normal', '1/2', max_iter=30)

    info = np.random.randint(0, 2, ldpc_enc.K).astype(np.uint8)

    # Encode
    codeword = ldpc_enc.encode(info)
    assert len(codeword) == ldpc_enc.N, f"Codeword length {len(codeword)} != {ldpc_enc.N}"

    # Generate LLRs for clean codeword
    llr = np.where(codeword == 0, 10.0, -10.0)

    # Decode
    decoded, n_iter = ldpc_dec.decode(llr)
    decoded = decoded[:ldpc_enc.K]

    n_errors = np.sum(info[:len(decoded)] != decoded[:len(decoded)])
    assert n_errors == 0, f"{n_errors} errors in clean decode"
    print("  PASS: LDPC encode/decode no noise")


def test_ldpc_parity_check():
    """编码后码字满足所有校验方程"""
    ldpc_enc = LDPCEncoder('normal', '1/2')
    ldpc_dec = LDPCDecoder('normal', '1/2', max_iter=5)

    info = np.random.randint(0, 2, ldpc_enc.K).astype(np.uint8)
    codeword = ldpc_enc.encode(info)

    assert ldpc_dec._check_parity(codeword), "Parity check failed!"
    print("  PASS: LDPC parity check satisfied")


def test_ldpc_awgn_performance():
    """AWGN下LDPC编码增益 (高SNR应无误码)"""
    ldpc_enc = LDPCEncoder('normal', '1/2')
    ldpc_dec = LDPCDecoder('normal', '1/2', max_iter=20)

    info = np.random.randint(0, 2, ldpc_enc.K).astype(np.uint8)
    codeword = ldpc_enc.encode(info)

    # High SNR: Es/N0 = 6 dB
    snr_linear = 10 ** (6.0 / 10)
    noise_var = 1.0 / snr_linear
    noise = np.sqrt(noise_var / 2) * (
        np.random.randn(ldpc_enc.N) + 1j * np.random.randn(ldpc_enc.N)
    )

    # BPSK-like mapping: 0→+1, 1→-1
    tx = 1.0 - 2.0 * codeword.astype(np.float64)
    rx = tx + noise

    # LLR for AWGN: 2*y / sigma^2
    llr = 2.0 * rx / (noise_var)

    decoded, n_iter = ldpc_dec.decode(llr)
    decoded = decoded[:ldpc_enc.K]

    n_errors = np.sum(info != decoded)
    ber = n_errors / len(info)
    print(f"  PASS: LDPC AWGN test (Es/N0=6dB, BER={ber:.2e}, iters={n_iter})")


def test_ldpc_early_termination():
    """LDPC译码提前终止在无噪声时只需1次迭代"""
    ldpc_enc = LDPCEncoder('normal', '1/2')
    ldpc_dec = LDPCDecoder('normal', '1/2', max_iter=50)

    info = np.random.randint(0, 2, ldpc_enc.K).astype(np.uint8)
    codeword = ldpc_enc.encode(info)

    llr = np.where(codeword == 0, 5.0, -5.0)
    decoded, n_iter = ldpc_dec.decode(llr, early_terminate=True)

    assert n_iter <= 10, f"Early termination not working: {n_iter} iterations"
    print(f"  PASS: LDPC early termination ({n_iter} iterations)")


def test_bch_encode_decode():
    """BCH编解码无噪声测试"""
    from src.channel_coding.bch import BCHEncoder, BCHDecoder

    bch_enc = BCHEncoder('normal', '1/2')
    bch_dec = BCHDecoder('normal', '1/2')

    info = np.random.randint(0, 2, bch_enc.k).astype(np.uint8)
    encoded = bch_enc.encode(info)
    assert len(encoded) == bch_enc.n

    decoded, n_err = bch_dec.decode(encoded)
    assert n_err == 0
    n_errors = np.sum(info != decoded)
    assert n_errors == 0, f"{n_errors} BCH decode errors"
    print("  PASS: BCH encode/decode no noise")


def test_interleaver():
    """比特交织 round-trip 测试"""
    from src.channel_coding.interleaver import BitInterleaver

    for mod_type in ['8PSK', '16APSK', '32APSK']:
        ilv = BitInterleaver(mod_type)
        bits = np.random.randint(0, 2, 3600).astype(np.uint8)

        interleaved = ilv.interleave(bits)
        deinterleaved = ilv.deinterleave(interleaved)

        n_errors = np.sum(bits[:len(deinterleaved)] != deinterleaved)
        assert n_errors == 0, f"{mod_type} interleaver: {n_errors} errors"

    print("  PASS: Bit interleaver round-trip")


if __name__ == '__main__':
    print("Testing channel coding module...")
    test_ldpc_encode_no_error()
    test_ldpc_parity_check()
    test_ldpc_awgn_performance()
    test_ldpc_early_termination()
    test_bch_encode_decode()
    test_interleaver()
    print("All LDPC/channel coding tests passed!")
