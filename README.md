# SatelliteBasebandSim - 卫星通信基带算法仿真平台

[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**SatelliteBasebandSim** 是一个基于 Python 的 DVB-S2 卫星通信基带算法仿真平台，涵盖物理层核心算法：

- **调制解调**: QPSK / 8PSK / 16APSK / 32APSK (DVB-S2/S2X 标准星座)
- **信道编解码**: BCH 码 + LDPC 码 (Normalized Min-Sum 译码) + 比特交织
- **脉冲成形**: RRC 滤波器 + 匹配滤波 (α=0.20/0.25/0.35)
- **同步算法**: 帧同步 (互相关) + 符号定时恢复 (Gardner) + 载波频偏估计 (M&M/FFT) + 相位跟踪 (Costas PLL)
- **物理层成帧**: DVB-S2 PLHEADER (SOF + PLS Reed-Muller 编码) + 扰码
- **信道模型**: AWGN + 相位噪声 + 多普勒频移 + 雨衰 (ITU-R P.618)

## 项目结构

```
SatelliteBasebandSim/
├── README.md
├── requirements.txt
├── src/
│   ├── modulation/         # 调制解调 (星座映射/调制器/软硬解调器)
│   ├── channel_coding/     # 信道编解码 (BCH/LDPC/交织器)
│   ├── filtering/          # 滤波器 (RRC/匹配滤波)
│   ├── synchronization/    # 同步 (帧同步/定时恢复/载波同步)
│   ├── channel/            # 信道模型 (AWGN/相噪/多普勒/雨衰)
│   └── physical_layer/     # 物理层 (PL成帧/扰码)
├── simulations/            # 端到端仿真主程序
├── tests/                  # 单元测试
└── docs/                   # 算法文档
```

## 快速开始

### 环境要求

- Python ≥ 3.8
- NumPy, SciPy, Matplotlib

```bash
pip install -r requirements.txt
```

### 运行仿真

```bash
# 端到端 BER 仿真 (含 LDPC 编解码)
python simulations/end_to_end_ber.py

# 绘制星座图 & 滤波器响应
python simulations/plot_results.py
```

### 运行测试

```bash
python tests/test_modulation.py
python tests/test_ldpc.py
python tests/test_synchronization.py
```

## 核心算法

### 发射链路

```
信息比特 → BCH编码 → LDPC编码 → 比特交织 → 星座映射
  → PL成帧 → 扰码 → RRC脉冲成形 → DAC/上变频 → RF
```

### 接收链路

```
RF → 下变频/ADC → 匹配滤波 → 帧同步 → 定时同步
  → 载波同步 → 解扰 → 软解调(LLR) → 解交织
  → LDPC译码 → BCH译码 → 信息比特
```

### LDPC 译码 (Normalized Min-Sum Algorithm)

基于 DVB-S2 IRA (Irregular Repeat-Accumulate) 结构：

```
校验节点更新:
  c_i→j = α × Π sign(v_j'→i) × min|v_j'→i|

变量节点更新:
  v_j→i = LLR_in(j) + Σ c_i'→j
```

其中 α = 0.75 为归一化因子，补偿 Min-Sum 近似。

## 仿真结果示例

运行 `simulations/end_to_end_ber.py` 生成：

- **BER 性能曲线**: QPSK 1/2 在 AWGN 下的编码增益 ≈ 7-8 dB
- **星座图**: 各调制方式在不同 SNR 下的接收星座图
- **RRC 响应**: 时域脉冲 + 频域响应

## DVB-S2 支持参数

| 参数 | 正常帧 (64800) | 短帧 (16200) |
|------|---------------|-------------|
| 码率 | 1/4 ~ 9/10 | 1/4 ~ 8/9 |
| 调制 | QPSK/8PSK/16APSK/32APSK | 同左 |
| LDPC 迭代 | ≤ 50 (可配) | 同左 |
| BCH t | 12 | 10 或 12 |

## 适用场景

- 卫星通信物理层算法研究
- DVB-S2 接收机算法验证
- FPGA 实现前的浮点参考模型
- 通信系统课程教学演示

## 参考标准

- ETSI EN 302 307-1 V1.4.1 — DVB-S2
- ETSI TR 102 376 — DVB-S2 Implementation Guidelines
- ITU-R P.618 — Rain Attenuation Model

## License

MIT License - 详见 [LICENSE](LICENSE)
