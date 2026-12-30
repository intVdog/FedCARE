# 紧急模式（ICU 突发断电）实验配置

本目录的 `emergency.json` 用于 `run_all.py --experiments emergency`，
模拟 **ICU 突发断电**：监护仪失去市电、仅靠电池续航，且无回充。

## 用法

```bash
python code/scripts/run_all.py \
    --config code/configs/emergency.json \
    --experiments emergency \
    --seeds 0,1,2,3,4 --rounds 100 \
    --data-root "code/fedcare/data/Dataset" --cache-dir "data/prepared" \
    --parallel-clients 10
```

> `emergency` **不在** `run_all.py` 的默认实验列表里，必须用 `--config` 显式指定
> 本文件；否则能量侧没有被收紧，跑出来的不是断电场景（脚本会打印警告）。

## 参数依据（均来自实测标定，非估值）

标定命令：

```bash
python code/scripts/calibrate_emergency.py --rounds 6 --seed 0 --cache-dir data/prepared
```

在真实 CICIoMT2024 切分上量得 **每台每轮能耗**：

| 档位 | 频率 | 台数 | 每台每轮能耗 |
|---|---|---|---|
| 0（高） | 1.2 GHz | 9 | 0.868 J |
| 1（中） | 0.8 GHz | 13 | 0.854 J |
| 2（低） | 0.5 GHz | 28 | 0.917 J |

注意三档几乎相同——因为通信能耗与下行广播是**共模项**，不随 \(f^2\) 缩放
（计算能耗 ∝ f²，但它在总能耗中的占比很小）。这与主实验表 6 的结论一致。

### 电量池的标定基准：按"全员参与"的消耗速率定，而不是按 FedCARE 的

这是本配置最容易搞错的一点。基线的部署口径是**全员 50 台每轮参与**，
每轮耗电约 45 J；而 FedCARE 只选 20 台，每轮约 18 J。若电量按后者标定，
基线两轮就会全员枯竭——那测量到的是"参与台数差异"，而不是"选择策略的优劣"，
结论会被污染。

因此电量池按**前者的消耗速率**标定：让全员参与的基线在 100 轮中运行到
约第 50 轮枯竭，而每轮只动用 20 台的 FedCARE 能够撑满全程。这才是
"同样的电池、不同的用电策略"这一可比的比较。

| 档位 | 取整后电池 | 设计意图 |
|---|---|---|
| 0（高） | **60 J** | 全员参与下约 52 轮枯竭 |
| 1（中） | **52 J** | 约 45 轮枯竭 |
| 2（低） | **45 J** | 约 39 轮枯竭 |

即 `tier_battery_kj = [0.06, 0.052, 0.045]`。

### 每轮能量预算取 60 J

`enforce_energy_budget` 的判定按**绝对焦耳**，而全员参与 50 台每轮约 45 J。
预算必须高于这个量级，否则它会先把全员参与的基线截断到约 20 台，
使基线不再是"全员参与"，比较失去意义。取 60 J 后预算在正常轮次不 binding，
只在设备枯竭、可行集合缩小的阶段起兜底作用；断电场景的主要机制是
**电池容量耗尽**，这一点在论文中需明确区分。

`battery_recharge_j_per_round = 0` 是断电场景的定义；`use_energy_adaptation = true`
启用论文 4.2.4 的能量自适应分支（低电量设备切换到更强的压缩），
主实验默认关闭以严格对齐正文公式，紧急模式下启用。

## 与主实验的关系

* 共用同一份数据与切分缓存（`data/prepared`），因此结果可与表 2 直接对照；
* 数据准备不走 `_resize_clients`，缓存目录**不会**被加上 `_N<n>` 后缀；
* 输出到 `results/runall_<时间戳>/runs/emergency/`，报告表为
  `tables/table7_emergency.*`。
