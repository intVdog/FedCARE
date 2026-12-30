# FedCARE 实验代码

Federated Intrusion Detection for ICU Multi-Parameter Monitor Networks:
Joint Energy-Aware and Adaptive Compression Optimization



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
