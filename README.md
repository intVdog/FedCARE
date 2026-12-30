# FedCARE 实验代码

面向论文《面向 ICU 多参数监护仪网络的联邦入侵检测：能量感知与自适应压缩的联合优化》
（*Federated Intrusion Detection for ICU Multi-Parameter Monitor Networks:
Joint Energy-Aware and Adaptive Compression Optimization*）的可复现实验实现。

---

## 这是什么

一套**只用 numpy** 的完整联邦入侵检测实验框架，实现了论文提出的 FedCARE 框架与全部对比方法：

| 模块 | 内容 | 论文位置 |
|---|---|---|
| 自适应压缩 | 层级重要性稀疏化 + 低秩分解 + 误差反馈 + 信道自适应 | 第 4.2 节 |
| 覆盖感知客户端选择 | 子模效用函数（电量 + 数据量 + 类别覆盖）+ 公平性调整 | 第 4.3 节 |
| 能耗 / 通信解析模型 | 计算能耗、通信能耗、三档通信量口径 | 第 5.1.4、5.6 节 |
| 对比方法 | FedAvg / FedProx / Top-k / PowerSGD / FedCARE | 第 5.1.4 节 |
| 实验 | 主结果、集群规模、消融、收敛、能耗分解、运行时 | 第 5.2 ~ 5.6 节 |

**不依赖 PyTorch / TensorFlow / scikit-learn / pandas**，只需要 `numpy`。
检测模型是论文指定的轻量 MLP，前向/反向手写实现（见 `docs/ENERGY_MODEL.md` 的说明）。

---

## 五步跑完全部实验

```bash
# 0) 安装唯一依赖
E:\Program_install\Anaconda\envs\FedCARE\python.exe -m pip install numpy

# 1) 自检：编译/导入/单元测试/端到端链路（不需要数据集，约 15 秒）
python code/scripts/run_checks.py

# 2) 先巡检数据集结构与标签分布（不写缓存）
python code/scripts/prepare_data.py --data-root D:/CICIoMT2024 --inspect-only

# 3) 准备数据（读取本地数据集 -> 特征工程 -> 非 IID 切分 -> 缓存）
python code/scripts/prepare_data.py --data-root D:/CICIoMT2024

# 4) 跑实验（可先 --smoke 快速验证，再跑完整实验）
python code/scripts/run_all.py --smoke
python code/scripts/run_all.py --experiments main swarm ablation converge energy runtime

# 5) 生成论文表格与图数据
python code/scripts/report.py --results results/runall_<时间戳>
python code/scripts/check_paper_numbers.py --results results/runall_<时间戳>
```

> **代码不会自动下载数据集。** 需要你自行获取 CICIoMT2024
> （[UNB CIC 官方页面](https://www.unb.ca/cic/datasets/iomt-dataset-2024.html)）
> 并解压到本地，然后用 `--data-root` 指向它。
> 详见 [`docs/OPERATION_GUIDE.md`](docs/OPERATION_GUIDE.md)。

---

## 目录结构

```
FedCARE/
├── code/
│   ├── fedcare/                    核心库
│   │   ├── config.py               全部超参数与常数（论文取值的单一事实来源）
│   │   ├── utils/                  随机种子、日志、通用工具
│   │   ├── data/                   CICIoMT2024 接口（读取/特征工程/非 IID 切分/缓存）
│   │   ├── models/                 纯 numpy MLP 与 SGD
│   │   ├── federated/
│   │   │   ├── compression.py      FedCARE 自适应压缩 + Top-k / PowerSGD
│   │   │   ├── selection.py        覆盖感知子模贪心选择
│   │   │   ├── energy.py           设备档位、能耗解析模型（无标定参数）
│   │   │   ├── comm.py             通信量三档计量口径
│   │   │   ├── client.py           客户端本地训练与压缩上传
│   │   │   ├── server.py           服务器编排、聚合、评估、记账
│   │   │   └── methods.py          5 个对比方法与 8 个消融变体
│   │   ├── evaluation/             分类指标（准确率 / 宏F1 / 加权F1 / 每类 P-R-F1）
│   │   └── reporting/              结果聚合、论文表格、图数据导出
│   └── scripts/                    命令行入口（见下表）
├── docs/
│   ├── OPERATION_GUIDE.md          ★ 操作指南（每个脚本干什么、怎么测）
│   └── ENERGY_MODEL.md             能耗/通信解析模型的推导与依据
├── results/                        实验输出（自动创建）
└── data/                           数据集与预处理缓存（自动创建）
```

## 命令行入口

| 脚本 | 作用 |
|---|---|
| `scripts/run_checks.py` | **一键自检**（编译 + 导入 + 单元测试 + 端到端链路 + CLI） |
| `scripts/smoke_test.py` | 合成数据端到端自检（无需数据集） |
| `scripts/synthetic_data.py` | 生成合成 CSV（仅供自检，**不可用于论文**） |
| `scripts/prepare_data.py` | 数据巡检 / 准备 / 重切分缓存 |
| `scripts/train.py` | 单方法训练（调参、复现单次运行） |
| `scripts/run_all.py` | 批量实验（生成论文全部表格与图数据） |
| `scripts/report.py` | 结果 -> Markdown / CSV / LaTeX 表格 + pgfplots 图数据 |
| `scripts/check_paper_numbers.py` | 真实结果 vs 论文数字逐项对照 |
| `tests/test_core.py` | 核心算法单元测试（压缩 / 选择 / 能耗 / 指标 / 梯度数值检验） |
| `tests/test_label_mapping.py` | 标签归并规则单元测试（18 种攻击 -> 6 分类） |

---

## 验证状态

代码在编写过程中完成了以下验证（全部通过）：

| 层级 | 内容 | 命令 |
|---|---|---|
| 编译 / 导入 | 25 个模块无语法错误、无循环依赖 | `run_checks.py` |
| 单元测试 | 标签归并 30 项、核心算法 70+ 项（含**梯度数值检验**） | `run_checks.py` |
| 链路自检 | 合成数据端到端跑通 5 方法 + 5 消融 | `run_checks.py` |
| 端到端实测 | 论文配置（N=50）下 5 方法 × 2 种子 | 见下表 |

论文配置下的实测结果（**合成数据**，10~12 轮；仅验证代码正确性）：

| 方法 | 参与设备数 | 验证准确率 | 宏F1 | 通信量(MB/轮) | 能耗(J/轮) | 论文报告 |
|---|---|---|---|---|---|---|
| FedAvg | 50 | 96.12 ± 0.85 | 90.48 | 1.147 | ~57 | 245.7 |
| FedProx | 50 | 96.07 ± 0.88 | 90.36 | 1.147 | ~57 | 245.7 |
| Top-k | 20 | 94.03 ± 3.87 | 88.02 | 0.107 | ~24 | 238.4 |
| PowerSGD | 20 | 95.29 ± 1.90 | 89.41 | 0.180 | ~24 | 241.2 |
| **FedCARE** | 20 | **97.31 ± 0.50** | **92.64** | 0.278 | **24.1** | 95.6 |

> 能耗值为**解析计算结果**（无标定）。早期版本为了对齐论文数值曾引入拟合参数，
> 现已移除——详见下方「方法论修正」。

**能耗比论文低约 4 倍**，这是真实的差距，原因见 `docs/ENERGY_MODEL.md` 第 6 节。
处理方式是**修改论文数字**，不是调参去凑。

### ⚠️ 方法论修正（重要）

开发过程中发现并纠正了一个**循环论证**：

```
用论文编的 172.4 J      →  反解出 κ
用论文编的 245.7/95.6 J →  反解出 comm_scale
然后用这些参数          →  "精确复现"出 245.7 J
```

**这是在用编造的数字证明编造的数字。** 在确认论文的能耗数值均为投稿前的
估算值（`ReadmeFirst.docx` 第 1 条）后，已做如下修正：

| 项 | 修正前 | 修正后 |
|---|---|---|
| `κ` | `1.42e-10`（反解出来凑表 6） | **`1e-10`** = 论文原值 `1e-28`（Hz 口径） |
| `comm_scale` | `993` / 标定后 `319` | **已删除** |
| `base_energy_per_sample` | `0.000287`（凑差额） | **已删除** |
| `auto_calibrate` | 开启，自动拟合 | **已删除** |
| 基础能耗项 | 拟合参数 | 改为 `static_power_w`（物理量，**默认 0**） |
| 论文值对照 | 用于标定 | `compare_with_paper()`（**只读**） |

同时纠正了一个**计算错误**：早期文档声称「论文的 `κ = 1e-28` 与其表 6 相差
1e18 倍，属论文内部的量纲不一致」——这是漏算 `1e6` 因子导致的。
正确换算下（`1e-28 × 1e18 = 1e-10`），取 `|D_i| = 20000` 时算出 169.7 J，
与表 6 的 172.4 J **仅差 1.6%**，论文正文的 κ 与其表 6 本来就是自洽的。

### 开发过程中发现并修复的关键问题

这些如果不修，跑出来的数字会是错的：

1. **`train.py` 方法配置未生效** → 5 个方法跑出完全相同的数字；
2. **能耗项双重计入**（`base×n` 与 `idle` 同时生效）→ 实测能耗虚高近一倍；
3. **Dirichlet 切分把「每台 5000~20000 条」约束加在每个类别上** → 累积成每台至少 30000 条，
   客户端样本量从 603 到 28376 不等；
4. **`compress()` 默认把缺失的信道信息当成 0 dBm** → 悄悄切换到 `rho_high`，压缩率失真；
5. **标签归并的二义性**：`MQTT_DoS_Connect_Flood` 同时含 `mqtt`/`dos`/`flood`，
   单轮子串匹配会误判为 DoS → 改为四级优先级匹配；
6. **标签列探测过宽**：候选里的裸 `type` 子串命中特征列 `Protocol Type`，
   导致整个数据集标签变成协议号 `0/1/6/17`，全部未映射
   → 去掉裸 `type`，退化匹配改为 token 级；
7. **CSV 无标签列**：社区流传的 `*.pcap.csv` 版本把攻击类型编码在**文件名**里
   → 新增 `attack_name_from_path()` 自动回退；
8. **类别极度不平衡**（DDoS 64% / Spoofing 0.24%）：等比例下采样后
   Spoofing 只剩约 2900 条，无法训练 → 新增 `cap_per_class()` 类别平衡；
9. **论文自相矛盾**：5.1.4 正文说「所有方法每轮 20 台」，表 2 的
   13.80 MB/轮 = 50 × 0.276 MB 却表明 FedAvg 全员参与 → 代码按表 2 实现，
   并提供 `train.full_participation` 开关。

---

## 关键设计说明（写论文/答辩会被问到的点）

1. **为什么不用 PyTorch？**
   检测模型是论文指定的 `[64, 32, 16]` MLP（约 4 KB 参数）。
   PowerSGD 的误差反馈、Top-k 的稀疏掩码这类**逐元素**压缩算子，
   在自动微分框架下容易被优化器内部状态或 fused kernel 干扰；
   纯 numpy 实现浮点运算顺序固定，**逐位可复现**，便于审稿人复核。

2. **能耗模型是纯解析的，不含任何标定/拟合参数**
   * `κ` 直接取论文原值：`1e-28`（Hz 口径）= `1e-10`（GHz 口径）；
   * 三项能耗（计算 / 通信 / 静态）全部按论文公式计算；
   * 与论文报告值的差异**只做并列展示**（`compare_with_paper()`，只读），
     **绝不反过来调参去凑**。
   取 `|D_i| = 20000`（论文上界）时可算出 169.7 J，与论文表 6 的
   172.4 J 仅差 1.6%——**论文正文的 κ 与其表 6 本来就是自洽的**。

   > 开发期曾用两个反解出来的拟合参数（`comm_scale`、`base_energy_per_sample`）
   > 去凑论文表 2/表 6 的数值，并错误地声称「论文的 κ 有 1e18 倍量纲矛盾」。
   > 在确认论文数值本身是投稿前的估算值后，这两个参数与那段错误论断都已删除。
   > 详见 [`docs/ENERGY_MODEL.md`](docs/ENERGY_MODEL.md) 的勘误记录。

3. **通信量有哪三档口径？**
   * 「真实模型字节」：压缩后参数本身（最严格，任何审稿人可复核）；
   * 「真实传输字节」：模型 + 稀疏索引 + 协议头（本实现编码格式的实际字节数）；
   * 「论文口径」：`comm.payload_scale × 模型字节 + 协议头`。
     把 `payload_scale` 设为 39 时，FedAvg 恰为论文报告的 13.80 MB/轮。
   `report.py` 的 `comm_detail` 表把三档全部列出，供论文 5.6 节自查。

4. **标签归并的歧义如何解决？**
   `MQTT_DoS_Connect_Flood` 同时含 `mqtt` / `dos` / `flood`。
   单轮顺序子串匹配会把 MQTT 攻击误判为 DoS。
   代码采用**四级优先级匹配**（token 完全相等 -> 整串精确 -> token 前缀互含 -> 整串子串），
   并有单元测试覆盖全部 18 种攻击（`tests/test_label_mapping.py`）。

---

## 结果文件说明

`run_all.py` 的输出目录结构：

```
results/runall_<时间戳>/
├── config.json                     本次运行的完整配置（可 --config 复现）
├── runinfo.json                    环境 + 配置（可复现性凭证）
├── plan.json                       实验计划
├── run.log                         完整日志
├── all_summaries.json              全部运行摘要
└── runs/                           每次运行一份 JSON（含逐轮指标、每类 P/R/F1、参与分布）
    ├── main/main_fedcare_N50_s0.json
    ├── swarm/...  ablation/...  converge/...  energy/...  runtime/...
```

`report.py` 追加：

```
└── report/
    ├── SUMMARY.md                  全部表格的 Markdown 汇总
    ├── report_manifest.json         检查项清单
    ├── tables/                     table2_main / table3_swarm / table4_ablation /
    │                               table5_convergence / table6_energy / runtime /
    │                               comm_detail，各含 .md / .csv / .tex
    └── figures/                    fig1_efficiency.dat + fig1.tex
                                    fig2_convergence.dat + fig2_*.dat + fig2.tex
```

`.tex` 表格是 booktabs 风格，`.tex` 图是 pgfplots 片段，都可直接粘进论文。

---

## 环境要求

| 项目 | 要求 |
|---|---|
| Python | 3.10+（已在 3.12.15 验证） |
| numpy | >= 1.26（已在 2.5.3 验证） |
| 其他 | 无（PyTorch / TensorFlow / pandas / scikit-learn / matplotlib 均不需要） |

验证环境：

```bash
E:\Program_install\Anaconda\envs\FedCARE\python.exe -c "import numpy; print(numpy.__version__)"
```
