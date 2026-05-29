# 卫星通信基带算法详解

## 目录
1. [DVB-S2 系统概述](#1-dvb-s2-系统概述)
2. [调制与星座映射](#2-调制与星座映射)
3. [信道编码](#3-信道编码)
4. [脉冲成形与匹配滤波](#4-脉冲成形与匹配滤波)
5. [同步算法](#5-同步算法)
6. [物理层成帧](#6-物理层成帧)
7. [性能指标与链路预算](#7-性能指标与链路预算)

---

## 1. DVB-S2 系统概述

DVB-S2 (ETSI EN 302 307-1) 是第二代卫星数字视频广播标准，也是宽带卫星通信的主流标准。

### 发射链路

```
信息比特 → BCH编码 → LDPC编码 → 比特交织 → 星座映射
  → PL成帧 → 扰码 → RRC脉冲成形 → 上变频 → RF发射
```

### 接收链路

```
RF接收 → 下变频 → 匹配滤波 → 帧同步 → 定时同步 → 载波同步
  → 解扰 → 解映射(LLR) → 解交织 → LDPC译码 → BCH译码 → 信息比特
```

### 关键技术参数

| 参数 | 正常帧 | 短帧 |
|------|--------|------|
| LDPC码长 | 64800 | 16200 |
| BCH信息位 | 32208-58320 | 3240-12960 |
| 码率范围 | 1/4 ~ 9/10 | 1/4 ~ 8/9 |
| 调制方式 | QPSK/8PSK/16APSK/32APSK |
| 滚降系数 | 0.20 / 0.25 / 0.35 |

---

## 2. 调制与星座映射

### 2.1 QPSK (2 bits/symbol)

Gray 映射, 星座点在单位圆上均匀分布:

```
       Q
       |
  10   |   00
   *   |   *
       |
-------+------- I
       |
  11   |   01
   *   |   *
       |
```

归一化后 E[|s|²] = 1。

### 2.2 8PSK (3 bits/symbol)

8个星座点在单位圆上均匀分布, 间隔 π/4, Gray 映射。

### 2.3 16APSK (4 bits/symbol)

双环结构, 内环4点 (QPSK-like), 外环12点 (12-PSK-like)。

环半径比 γ = R₂/R₁ 随码率变化:

| 码率 | γ |
|------|---|
| 2/3 | 2.23 |
| 3/4 | 3.00 |
| 4/5 | 4.00 |
| 5/6 | 5.00 |
| 8/9 | 6.50 |

### 2.4 32APSK (5 bits/symbol)

三环结构: 内环4点, 中环12点, 外环16点。

### 2.5 软解调 (Max-Log-MAP)

LLR 计算:

```
LLR(b_k | y) = (1/σ²) × [ min_{s∈S₁^k} |y-s|² - min_{s∈S₀^k} |y-s|² ]
```

原理: 比较指定比特为0和为1的最近星座点的欧氏距离。

---

## 3. 信道编码

### 3.1 DVB-S2 编码结构

DVB-S2 使用级联码: BCH (外码) + LDPC (内码)。

### 3.2 BCH 码

- 基于 GF(2¹⁶) 的原始 BCH 码
- 正常帧: n_bch = 58320, t = 12, n-k = 192
- 缩短至实际需要的 k_bch
- 系统码: c(x) = u(x)*x^(n-k) + [u(x)*x^(n-k) mod g(x)]

### 3.3 LDPC 码

DVB-S2 LDPC 码是 IRA (Irregular Repeat-Accumulate) 码:

```
H = [H₁ | H₂]
```

H₂ 具有双对角结构:
```
[1 1 0 0 ... 0]
[0 1 1 0 ... 0]
[0 0 1 1 ... 0]
[     ...      ]
[1 0 0 ... 1 1]
```

#### 编码算法

利用 H₂ 的双对角结构, 直接累加计算校验位:

```
p₀ = Σⱼ H₁[0,j]·iⱼ
pₖ = p_{k-1} + Σⱼ H₁[k,j]·iⱼ   (k=1,...,M-1)
```

计算复杂度 O(N), 可用 FPGA 流水线实现。

#### 译码算法: Normalized Min-Sum

**变量节点更新:**
```
v_j→i = L_j + Σ_{i'∈C(j)\i} c_{i'→j}
```

**校验节点更新:**
```
c_i→j = α × Π_{j'∈V(i)\j} sign(v_{j'→i}) × min_{j'∈V(i)\j} |v_{j'→i}|
```

其中 α = 0.75 是归一化因子, 补偿 Min-Sum 近似。

**迭代过程:**
1. 初始化 v_j→i = LLR_in(j)
2. 校验节点更新 → 变量节点更新
3. 硬判决 + 校验方程验证
4. 全部满足或达到最大迭代次数 → 输出

**FPGA实现考虑:**
- 校验节点: 比较树 + 符号 XOR
- 变量节点: 累加器
- 存储: 2 × |E| × (LLR位宽) bits
- 吞吐率: 可通过部分并行架构提高

---

## 4. 脉冲成形与匹配滤波

### 4.1 RRC 滤波器

Root Raised Cosine 频域响应:

```
H_RRC(f) =
  sqrt(T)                                    |f| ≤ (1-α)/(2T)
  sqrt(T × cos²(πT(|f|-(1-α)/(2T))/(2α)))    (1-α)/(2T) < |f| ≤ (1+α)/(2T)
  0                                          |f| > (1+α)/(2T)
```

时域脉冲:
```
h(t) = sin(πt(1-α)/T) + 4α(t/T)cos(πt(1+α)/T)
       ─────────────────────────────────────────
           π(t/T)(1 - (4αt/T)²)
```

滚降系数 α 的选择:
- α = 0.20: 带宽效率高, 对定时误差敏感
- α = 0.25: DVB-S2 常用值
- α = 0.35: 对定时误差不敏感, 但带宽利用率低

### 4.2 匹配滤波

接收端匹配滤波器 = RRC 滤波器。级联响应为 RC (Raised Cosine), 无 ISI。

---

## 5. 同步算法

### 5.1 帧同步 (Frame Synchronization)

**算法: 滑动互相关**

在接收信号中搜索已知前导序列 (DVB-S2 SOF/PLHEADER):

```
corr[k] = |Σ_n r[k+n] · s*[n]|² / (Σ_n|r|² · Σ_n|s|²)
```

检测: corr[k] > threshold → 帧起始在位置 k。

**FPGA 实现:** 流水线匹配滤波器 + 峰值检测。

### 5.2 载波频偏估计 (M&M 算法)

**Mengali & Morelli (M&M) 算法:**

1. 计算自相关: R(m) = (1/(N-m)) Σ_{k=m}^{N-1} z(k)·z*(k-m)
2. 加权相位平均: f̂ = (1/2π) Σ_{m=1}^{L} w(m)·arg(R(m)R*(m-1))

**加权系数:**
```
w(m) = 3[(L-m)(L-m+1) - L(L-1)] / [L(4L² - 6L + 2)]
```

适用于中高 SNR, 精度高。

### 5.3 符号定时恢复 (Gardner 算法)

**Gardner Timing Error Detector (TED):**

```
e[n] = Re{ x[n-1/2] · (x*[n] - x*[n-1]) }
```

- 需要 ≥ 2 samples/symbol
- 对载波相位偏移不敏感
- 通过 2阶 PI 环路滤波器控制插值相位

**NCO 控制:**
```
μ_{k+1} = (μ_k + T_i/T_s) mod 1
```

### 5.4 载波相位跟踪 (数字 PLL)

**决策导向 Costas 环:**

1. 判决: â(k) = Q(z(k))  (硬判决)
2. 相位误差: e(k) = Im{z(k)·â*(k)}
3. 环路滤波: θ̂(k+1) = θ̂(k) + Kp·e(k) + Ki·Σe(k)

---

## 6. 物理层成帧

### 6.1 DVB-S2 PLFRAME 结构

```
┌──────────────────┬─────────────────────────────┐
│    PLHEADER      │       XFECFRAME             │
├────────┬─────────┼─────────────────────────────┤
│  SOF   │   PLS   │  Data symbols (n slots)     │
│ 26 sym │ 64 sym  │  S × 90 syms               │
│π/2BPSK │π/2BPSK  │  QPSK/8PSK/16APSK/32APSK   │
└────────┴─────────┴─────────────────────────────┘
```

### 6.2 SOF 序列

固定 26-bit 序列: 0x18D2E82

### 6.3 PLS 编码

- 7 bits: MODCOD (6 bits) + Frame Type (1 bit)
- Reed-Muller (1,64) 编码 → 64 bits
- π/2-BPSK 调制 → 64 symbols

### 6.4 物理层扰码

PN 序列生成多项式: g(x) = 1 + x¹⁴ + x¹⁵

每个 PLFRAME 开始前 LFSR 复位为初始状态。

---

## 7. 性能指标与链路预算

### 7.1 BER 性能

DVB-S2 QPSK 1/2 AWGN 理论性能:
- Es/N0 = 1.0 dB → BER ≈ 1e-5 (with LDPC)
- 编码增益 ≈ 7-8 dB (vs uncoded QPSK at BER=1e-5)

### 7.2 链路预算公式

```
C/N0 = EIRP - L_fs - L_atm + G/T + 228.6  (dB-Hz)

Es/N0 = C/N0 - 10·log10(R_s)  (dB)

Eb/N0 = Es/N0 - 10·log10(η)    (dB)
```

其中:
- EIRP: 等效全向辐射功率 (dBW)
- L_fs: 自由空间路径损耗 (dB)
- L_atm: 大气损耗 (dB)
- G/T: 接收系统品质因数 (dB/K)
- R_s: 符号率 (sps)
- η: 频谱效率 = code_rate × bits_per_symbol

### 7.3 典型链路预算 (Ku波段, QPSK 1/2)

| 参数 | 值 |
|------|-----|
| 频率 | 12 GHz |
| EIRP | 52 dBW |
| 自由空间损耗 | 206 dB |
| G/T | 20 dB/K |
| C/N0 | 94.6 dB-Hz |
| 符号率 | 27.5 Mbaud |
| Es/N0 | 20.2 dB |
| 余量 | >15 dB |

---

## 参考资料

1. ETSI EN 302 307-1 V1.4.1 - DVB-S2 Standard
2. ETSI TR 102 376 - DVB-S2 Implementation Guidelines
3. J. Proakis, "Digital Communications", 5th Ed.
4. S. Lin, D. Costello, "Error Control Coding", 2nd Ed.
5. F.M. Gardner, "Phaselock Techniques", 3rd Ed.
6. U. Mengali, A. D'Andrea, "Synchronization Techniques for Digital Receivers"
