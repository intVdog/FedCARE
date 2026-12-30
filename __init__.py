# -*- coding: utf-8 -*-
"""FedCARE：面向 ICU 多参数监护仪网络的联邦入侵检测实验框架。

顶层包只暴露配置对象与版本号，具体功能按子模块导入，避免循环依赖：

- ``fedcare.config``            : 全部超参数与解析模型常数的集中定义
- ``fedcare.data``              : CICIoMT2024 数据接口（读取 / 特征工程 / 非 IID 切分）
- ``fedcare.models``            : 纯 numpy 轻量 MLP 与优化器
- ``fedcare.federated``         : 压缩、客户端选择、服务器聚合、各对比方法
- ``fedcare.evaluation``        : 分类指标与实验记录
- ``fedcare.reporting``         : 论文表格 / 图数据生成
- ``fedcare.utils``             : 随机种子、日志、通用工具
"""

from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["__version__", "config"]

from . import config  # noqa: F401  (便于 `from fedcare import config`)
