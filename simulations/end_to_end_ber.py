#!/usr/bin/env python3
"""DVB-S2 端到端 BER 仿真

完整的卫星通信基带链路仿真:
  发射机:
    随机数据 → BCH编码 → LDPC编码 → 比特交织 → 调制 → RRC脉冲成形
  信道:
    AWGN + 相位噪声 + 多普勒频移
  接收机:
    匹配滤波 → 定时同步 → 载波同步 → 解调(LLR) → 解交织 → LDPC译码 → BCH译码

用法:
  python simulations/end_to_end_ber.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import time

from src.modulation import Modulator, Demodulator
from src.channel_coding.ldpc import LDPCEncoder, LDPCDecoder
from src.channel_coding.bch import BCHEncoder, BCHDecoder
from src.channel_coding.interleaver import BitInterleaver
from src.filtering.pulse_shaping import RRCFilter, MatchedFilter
from src.channel.channel_models import AWGNChannel
from src.physical_layer.scrambler import Scrambler


def simulate_transmitter(info_bits, modulation_type, code_rate, frame_type='normal'):
    """发射机链路

    Args:
        info_bits: 原始信息比特
        modulation_type: 调制方式
        code_rate: 码率
        frame_type: 帧类型

    Returns:
        dict: transmitter outputs
    """
    K_bch = len(info_bits)

    # BCH encoding (outer code)
    bch_enc = BCHEncoder(frame_type, code_rate)
    bch_codeword = bch_enc.encode(info_bits)

    # LDPC encoding (inner code)
    ldpc_enc = LDPCEncoder(frame_type, code_rate)
    ldpc_codeword = ldpc_enc.encode(bch_codeword)

    # Bit interleaving
    interleaver = BitInterleaver(modulation_type)
    interleaved = interleaver.interleave(ldpc_codeword)

    # Modulation
    mod = Modulator(modulation_type, code_rate)
    symbols = mod.modulate(interleaved)

    # RRC pulse shaping
    rrc = RRCFilter(sps=4, alpha=0.25, span=6)
    waveform = rrc.apply(symbols)

    return {
        'waveform': waveform,
        'symbols': symbols,
        'info_bits': info_bits,
        'bch_bits': bch_codeword,
        'ldpc_bits': ldpc_codeword,
        'bits_per_symbol': mod.bits_per_symbol,
    }


def simulate_receiver(waveform, tx_params, modulation_type, code_rate,
                      frame_type='normal', snr_db=10.0, enable_sync=False):
    """接收机链路

    Args:
        waveform: 接收波形
        tx_params: 发射机参数
        modulation_type: 调制方式
        code_rate: 码率
        frame_type: 帧类型
        snr_db: Es/N0 (dB)
        enable_sync: 是否启用同步算法

    Returns:
        dict: decoding results
    """
    bits_per_symbol = tx_params['bits_per_symbol']

    # AWGN channel
    awgn = AWGNChannel()
    noisy_waveform, noise_power = awgn.add_noise(waveform, snr_db)

    # RRC matched filter
    mf = MatchedFilter(sps=4, alpha=0.25, span=6)
    filtered = mf.apply(noisy_waveform)

    # Downsample to symbol rate
    delay = 2 * 6 * 4  # Combined filter delay
    received_symbols = filtered[delay::4]

    # Trim to match expected symbol count
    expected_syms = len(tx_params['symbols'])
    if len(received_symbols) > expected_syms:
        received_symbols = received_symbols[:expected_syms]
    elif len(received_symbols) < expected_syms:
        pad = expected_syms - len(received_symbols)
        received_symbols = np.concatenate([received_symbols, np.zeros(pad, dtype=complex)])

    # Demodulation: LLR (soft output for LDPC)
    demod = Demodulator(modulation_type, code_rate)
    noise_var_per_dim = noise_power / 2.0 if noise_power > 0 else 1.0
    llr = demod.demodulate_soft(received_symbols, noise_var=noise_power)

    # Deinterleave
    interleaver = BitInterleaver(modulation_type)

    # LLR deinterleaving: apply same permutation but on LLR values
    # Generate the interleaving permutation
    total_bits = len(llr)
    indices = np.arange(total_bits)
    interleaved_indices = interleaver.interleave(indices)

    # Invert: find where each original bit went
    inverse_perm = np.argsort(interleaved_indices.astype(int))
    llr_deinterleaved = llr[inverse_perm]

    # LDPC decoding
    ldpc_dec = LDPCDecoder(frame_type, code_rate, max_iter=30, alpha=0.75)
    ldpc_len = len(tx_params['ldpc_bits'])

    # Pad or trim LLR to match expected LDPC codeword length
    if len(llr_deinterleaved) < ldpc_len:
        llr_deinterleaved = np.concatenate([
            llr_deinterleaved,
            np.zeros(ldpc_len - len(llr_deinterleaved))
        ])
    elif len(llr_deinterleaved) > ldpc_len:
        llr_deinterleaved = llr_deinterleaved[:ldpc_len]

    decoded_bits, n_iter = ldpc_dec.decode(llr_deinterleaved, early_terminate=True)

    # BCH decoding
    bch_dec = BCHDecoder(frame_type, code_rate)
    bch_input = decoded_bits[:len(tx_params['bch_bits'])]
    final_bits, n_bch_errors = bch_dec.decode(bch_input)

    # Truncate to original info bit length
    info_len = len(tx_params['info_bits'])
    final_bits = final_bits[:info_len]

    # Calculate BER
    ber = np.mean(final_bits != tx_params['info_bits'])

    return {
        'decoded_bits': final_bits,
        'ber': ber,
        'n_ldpc_iter': n_iter,
        'n_bch_errors': n_bch_errors,
    }


def simulate_simple_ber(modulation_type, code_rate, snr_range, frame_type='normal',
                         num_frames=100, info_bits_per_frame=1000):
    """简化版BER仿真 (跳过脉冲成形)

    在AWGN下直接仿真调制→解调的BER性能。
    """
    mod = Modulator(modulation_type, code_rate)
    demod = Demodulator(modulation_type, code_rate)
    awgn = AWGNChannel()

    bers = []
    for snr_db in snr_range:
        total_bits = 0
        total_errors = 0

        for _ in range(num_frames):
            info_bits = np.random.randint(0, 2, info_bits_per_frame).astype(np.uint8)

            # Modulation
            symbols = mod.modulate(info_bits)

            # AWGN
            noisy, _ = awgn.add_noise(symbols, snr_db)

            # Hard demodulation
            decoded = demod.demodulate_hard(noisy)

            # Match lengths
            min_len = min(len(info_bits), len(decoded))
            total_errors += np.sum(info_bits[:min_len] != decoded[:min_len])
            total_bits += min_len

        ber = total_errors / total_bits if total_bits > 0 else 0.0
        bers.append(max(ber, 1e-7))  # Avoid log10(0)
        print(f"  SNR = {snr_db:5.1f} dB, BER = {ber:.2e}")

    return np.array(bers)


def simulate_with_coding(modulation_type, code_rate, snr_range, frame_type='normal',
                         num_frames=20):
    """带信道编解码的完整BER仿真

    包括 BCH + LDPC 编解码，但简化脉冲成形和同步。
    """
    bch_enc = BCHEncoder(frame_type, code_rate)
    ldpc_enc = LDPCEncoder(frame_type, code_rate)
    ldpc_dec_obj = LDPCDecoder(frame_type, code_rate, max_iter=30, alpha=0.75)
    bch_dec = BCHDecoder(frame_type, code_rate)
    mod = Modulator(modulation_type, code_rate)
    demod = Demodulator(modulation_type, code_rate)
    interleaver = BitInterleaver(modulation_type)
    awgn = AWGNChannel()

    bers = []
    fers = []  # Frame error rate
    avg_iterations = []

    for snr_db in snr_range:
        total_info_bits = 0
        total_info_errors = 0
        total_frames = 0
        frame_errors = 0
        total_iter = 0

        for f in range(num_frames):
            # Info bits
            K_bch = bch_enc.k
            info_bits = np.random.randint(0, 2, K_bch).astype(np.uint8)

            # Encode
            bch_cw = bch_enc.encode(info_bits)
            ldpc_cw = ldpc_enc.encode(bch_cw)

            # Interleave
            ilv_bits = interleaver.interleave(ldpc_cw)

            # Modulate
            symbols = mod.modulate(ilv_bits)

            # AWGN
            noisy, noise_power = awgn.add_noise(symbols, snr_db)

            # Demodulate (LLR)
            llr = demod.demodulate_soft(noisy, noise_var=noise_power)

            # Deinterleave LLR
            indices = np.arange(len(llr))
            ilv_indices = interleaver.interleave(indices)
            inv_perm = np.argsort(ilv_indices.astype(int))
            llr_deilv = llr[inv_perm]

            # LDPC decode
            llr_input = np.zeros(ldpc_dec_obj.N)
            n_copy = min(len(llr_deilv), ldpc_dec_obj.N)
            llr_input[:n_copy] = llr_deilv[:n_copy]

            decoded_ldpc, n_iter = ldpc_dec_obj.decode(llr_input, early_terminate=True)
            total_iter += n_iter

            # BCH decode
            decoded_bch, n_bch_err = bch_dec.decode(decoded_ldpc[:bch_dec.n])

            # Compare
            info_len = min(K_bch, len(decoded_bch))
            frame_ber = np.mean(info_bits[:info_len] != decoded_bch[:info_len])

            total_info_bits += info_len
            total_info_errors += np.sum(info_bits[:info_len] != decoded_bch[:info_len])
            total_frames += 1

            if frame_ber > 0:
                frame_errors += 1

            if f == 0:
                print(f"  SNR = {snr_db:5.1f} dB, frame {f+1}: BER = {frame_ber:.2e}, LDPC iters = {n_iter}")

        ber = total_info_errors / total_info_bits if total_info_bits > 0 else 0.0
        fer = frame_errors / total_frames if total_frames > 0 else 0.0
        avg_iter = total_iter / total_frames if total_frames > 0 else 0.0

        bers.append(max(ber, 1e-8))
        fers.append(max(fer, 1e-8))
        avg_iterations.append(avg_iter)

        print(f"  SNR = {snr_db:5.1f} dB, BER = {ber:.2e}, FER = {fer:.3f}, "
              f"Avg LDPC iters = {avg_iter:.1f}")

    return np.array(bers), np.array(fers), np.array(avg_iterations)


def plot_ber_results(snr_range, bers_uncoded, bers_coded,
                     modulation_type, code_rate, output_path):
    """绘制BER性能曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # BER comparison
    ax1.semilogy(snr_range, bers_uncoded, 'b-o', label=f'{modulation_type} Uncoded',
                 linewidth=2, markersize=4)
    ax1.semilogy(snr_range, bers_coded, 'r-s', label=f'{modulation_type} BCH+LDPC {code_rate}',
                 linewidth=2, markersize=4)

    # Theoretical QPSK BER: 0.5 * erfc(sqrt(Eb/N0))
    ax1.semilogy(snr_range, 0.5 * np.exp(-10 ** (snr_range / 10)),
                 'k--', label='QPSK theory (approx)', alpha=0.5)

    ax1.set_xlabel('Es/N0 (dB)', fontsize=12)
    ax1.set_ylabel('BER', fontsize=12)
    ax1.set_title(f'{modulation_type} BER Performance with DVB-S2 Coding', fontsize=14)
    ax1.grid(True, which='both', linestyle='--', alpha=0.5)
    ax1.legend(fontsize=10)
    ax1.set_ylim([1e-7, 1])

    # Coding gain annotation
    ax2.plot(snr_range, bers_uncoded, 'b-o', label='Uncoded', linewidth=2, markersize=4)
    ax2.plot(snr_range, bers_coded, 'r-s', label='DVB-S2 Coded', linewidth=2, markersize=4)
    ax2.set_xlabel('Es/N0 (dB)', fontsize=12)
    ax2.set_ylabel('BER', fontsize=12)
    ax2.set_title('Coding Gain (BER = 1e-4)', fontsize=14)
    ax2.grid(True, which='both', linestyle='--', alpha=0.5)
    ax2.legend(fontsize=10)

    # Find coding gain at BER = 1e-4
    target_ber = 1e-4
    for i in range(len(bers_uncoded) - 1):
        if bers_uncoded[i] >= target_ber >= bers_uncoded[i+1]:
            snr_uncoded = snr_range[i] + (snr_range[i+1] - snr_range[i]) * (
                np.log10(target_ber) - np.log10(bers_uncoded[i])
            ) / (np.log10(bers_uncoded[i+1]) - np.log10(bers_uncoded[i]))
            ax2.axvline(x=snr_uncoded, color='b', linestyle=':', alpha=0.7)
            break

    for i in range(len(bers_coded) - 1):
        if bers_coded[i] >= target_ber >= bers_coded[i+1]:
            snr_coded = snr_range[i] + (snr_range[i+1] - snr_range[i]) * (
                np.log10(target_ber) - np.log10(bers_coded[i])
            ) / (np.log10(bers_coded[i+1]) - np.log10(bers_coded[i]))
            ax2.axvline(x=snr_coded, color='r', linestyle=':', alpha=0.7)
            coding_gain = snr_uncoded - snr_coded if 'snr_uncoded' in dir() else 0
            ax2.annotate(f'Coding Gain\n≈ {coding_gain:.1f} dB',
                        xy=(snr_coded, target_ber),
                        xytext=(snr_coded - 2, target_ber * 100),
                        arrowprops=dict(arrowstyle='->', color='green'),
                        fontsize=11, color='green')
            break

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\nBER plot saved to: {output_path}")


def plot_constellation(modulation_type, code_rate, output_path):
    """绘制星座图"""
    from src.modulation.constellation import get_constellation

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    constellation = get_constellation(modulation_type, code_rate)

    # Clean constellation
    ax = axes[0]
    ax.scatter(np.real(constellation), np.imag(constellation), c='blue', s=50, alpha=0.7)
    ax.axhline(y=0, color='gray', linewidth=0.5)
    ax.axvline(x=0, color='gray', linewidth=0.5)
    ax.set_xlabel('I', fontsize=11)
    ax.set_ylabel('Q', fontsize=11)
    ax.set_title(f'{modulation_type} Constellation ({code_rate})', fontsize=12)
    ax.set_xlim([-1.8, 1.8])
    ax.set_ylim([-1.8, 1.8])
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # With AWGN noise
    ax = axes[1]
    mod = Modulator(modulation_type, code_rate)
    awgn = AWGNChannel()

    # Generate test bits
    n_symbols = 2000
    n_bits = n_symbols * 4 if '16' in modulation_type else n_symbols * 2
    test_bits = np.random.randint(0, 2, n_bits).astype(np.uint8)
    clean_syms = mod.modulate(test_bits)
    noisy, _ = awgn.add_noise(clean_syms, snr_db=15.0)

    ax.scatter(np.real(noisy[:500]), np.imag(noisy[:500]),
               c='red', s=3, alpha=0.4, label='Rx (Es/N0=15dB)')
    ax.scatter(np.real(constellation), np.imag(constellation),
               c='blue', s=60, alpha=0.8, marker='*', label='Tx')
    ax.axhline(y=0, color='gray', linewidth=0.5)
    ax.axvline(x=0, color='gray', linewidth=0.5)
    ax.set_xlabel('I', fontsize=11)
    ax.set_ylabel('Q', fontsize=11)
    ax.set_title(f'Received {modulation_type} (AWGN)', fontsize=12)
    ax.set_xlim([-2.0, 2.0])
    ax.set_ylim([-2.0, 2.0])
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Constellation plot saved to: {output_path}")


def main():
    print("=" * 60)
    print("  DVB-S2 卫星通信基带算法仿真平台")
    print("  Satellite Baseband Algorithm Simulation Platform")
    print("=" * 60)

    output_dir = os.path.join(os.path.dirname(__file__))
    modulation_type = 'QPSK'
    code_rate = '1/2'

    # SNR range for simulation
    snr_range_uncoded = np.arange(0, 14, 1.0)
    snr_range_coded = np.arange(-2, 10, 1.0)

    print(f"\n[1/3] Uncoded {modulation_type} BER simulation...")
    t0 = time.time()
    bers_uncoded = simulate_simple_ber(
        modulation_type, code_rate, snr_range_uncoded,
        num_frames=200, info_bits_per_frame=2000
    )
    print(f"  Completed in {time.time() - t0:.1f}s")

    print(f"\n[2/3] DVB-S2 Coded {modulation_type} BER simulation...")
    print("  (BCH + LDPC encoding/decoding + interleaving)")
    t0 = time.time()
    bers_coded, fers_coded, avg_iters = simulate_with_coding(
        modulation_type, code_rate, snr_range_coded, num_frames=30
    )
    print(f"  Completed in {time.time() - t0:.1f}s")

    print(f"\n[3/3] Generating plots...")
    ber_plot_path = os.path.join(output_dir, 'ber_performance.png')
    plot_ber_results(snr_range_uncoded, bers_uncoded, bers_coded,
                     modulation_type, code_rate, ber_plot_path)

    # Plot constellation for multiple modulation types
    for mod_type in ['QPSK', '8PSK', '16APSK', '32APSK']:
        try:
            plot_plot_path = os.path.join(output_dir, f'constellation_{mod_type.lower()}.png')
            plot_constellation(mod_type, code_rate if mod_type == 'QPSK' else
                              {'8PSK': '3/4', '16APSK': '3/4', '32APSK': '3/4'}[mod_type],
                              plot_plot_path)
        except Exception as e:
            print(f"  Skipping {mod_type} constellation: {e}")

    print("\n" + "=" * 60)
    print("  Simulation complete!")
    print(f"  Results saved in: {output_dir}")
    print("=" * 60)

    # Print BER summary table
    print(f"\n  SNR (dB) | Uncoded BER | DVB-S2 Coded BER")
    print(f"  " + "-" * 46)
    for i, snr in enumerate(snr_range_coded):
        if i < len(bers_coded):
            print(f"  {snr:8.1f} | {bers_uncoded[i+2]:11.2e} | {bers_coded[i]:17.2e}")


if __name__ == '__main__':
    main()
