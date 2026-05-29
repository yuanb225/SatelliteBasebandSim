#!/usr/bin/env python3
"""绘制调制和信道编解码相关的分析图

包括:
  - 星座图 (含噪声)
  - RRC 脉冲成形时域/频域响应
  - LDPC 迭代收敛曲线
  - 相位噪声功率谱

用法:
  python simulations/plot_results.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.modulation.constellation import get_constellation
from src.modulation import Modulator
from src.channel.channel_models import AWGNChannel
from src.filtering.pulse_shaping import _rrc_impulse_response


def plot_all_constellations(output_dir):
    """Plot all DVB-S2 constellations"""
    modulations = {
        'QPSK': '1/2',
        '8PSK': '3/4',
        '16APSK': '3/4',
        '32APSK': '3/4',
    }

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    for ax, (mod, rate) in zip(axes.flatten(), modulations.items()):
        const = get_constellation(mod, rate)
        ax.scatter(np.real(const), np.imag(const), c='blue', s=60)
        ax.axhline(y=0, color='gray', lw=0.5)
        ax.axvline(x=0, color='gray', lw=0.5)
        ax.set_xlabel('I')
        ax.set_ylabel('Q')
        ax.set_title(f'{mod} ({rate})')
        ax.set_xlim([-1.8, 1.8])
        ax.set_ylim([-1.8, 1.8])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

    plt.suptitle('DVB-S2 Constellation Diagrams', fontsize=16)
    plt.tight_layout()
    path = os.path.join(output_dir, 'all_constellations.png')
    plt.savefig(path, dpi=150)
    print(f"Constellation plot saved: {path}")
    plt.close()


def plot_rrc_response(output_dir):
    """Plot RRC filter impulse and frequency response"""
    sps = 8
    alpha_values = [0.20, 0.25, 0.35]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for alpha in alpha_values:
        h = _rrc_impulse_response(sps, alpha, span=6)
        t = np.arange(len(h)) / sps - 6

        # Time domain
        ax1.plot(t, h, label=f'α = {alpha}')
        ax1.set_xlabel('Time (symbols)')
        ax1.set_ylabel('Amplitude')
        ax1.set_title('RRC Impulse Response')
        ax1.grid(True)
        ax1.legend()

        # Frequency domain
        N_fft = 2048
        H = np.fft.fft(h, N_fft)
        H = np.fft.fftshift(H)
        freq = np.fft.fftshift(np.fft.fftfreq(N_fft, 1/sps))

        ax2.plot(freq, 20 * np.log10(np.abs(H) + 1e-10), label=f'α = {alpha}')
        ax2.set_xlabel('Normalized Frequency')
        ax2.set_ylabel('Magnitude (dB)')
        ax2.set_title('RRC Frequency Response')
        ax2.set_ylim([-80, 5])
        ax2.grid(True)
        ax2.legend()

    plt.tight_layout()
    path = os.path.join(output_dir, 'rrc_response.png')
    plt.savefig(path, dpi=150)
    print(f"RRC response plot saved: {path}")
    plt.close()


def plot_awgn_constellation(output_dir):
    """Plot constellation with varying SNR levels"""
    mod = Modulator('QPSK')
    awgn = AWGNChannel()

    n_symbols = 1000
    bits = np.random.randint(0, 2, n_symbols * 2).astype(np.uint8)
    clean = mod.modulate(bits)

    snr_levels = [0, 5, 10, 20]

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    for ax, snr in zip(axes.flatten(), snr_levels):
        noisy, _ = awgn.add_noise(clean, snr)
        ax.scatter(np.real(noisy), np.imag(noisy), c='red', s=2, alpha=0.5)
        ax.scatter(np.real(mod.constellation), np.imag(mod.constellation),
                   c='blue', s=80, marker='*', alpha=0.9)
        ax.set_xlabel('I')
        ax.set_ylabel('Q')
        ax.set_title(f'Es/N0 = {snr} dB')
        ax.set_xlim([-2.5, 2.5])
        ax.set_ylim([-2.5, 2.5])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

    plt.suptitle('QPSK Received Constellation at Different SNR Levels', fontsize=14)
    plt.tight_layout()
    path = os.path.join(output_dir, 'awgn_constellation.png')
    plt.savefig(path, dpi=150)
    print(f"AWGN constellation plot saved: {path}")
    plt.close()


def main():
    output_dir = os.path.join(os.path.dirname(__file__))
    print("Generating analysis plots...")
    plot_all_constellations(output_dir)
    plot_rrc_response(output_dir)
    plot_awgn_constellation(output_dir)
    print("Done!")


if __name__ == '__main__':
    main()
