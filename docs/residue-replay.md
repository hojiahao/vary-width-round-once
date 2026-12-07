# 用 C++17 复核预乘与余数停止规则

这个 CPU 工具读取两次 PCA 调用保存的原始 binary64 矩阵，实际相乘 INT8 余数平面，按顺序加入中国剩余定理重建。每个输出都与文件中的正确舍入参考位模式比较。它回答“这一整块要算几次”，GPU 端的编码、调度和完整调用时间需要单独测量。

在项目根目录运行以下命令。需要 C++17 编译器、Boost.Multiprecision 头文件及 CMake。生成输入还需要 Python 3.10+ 和 scikit-learn。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target residue_replay -j2
python3 runbooks/residue-storage/make_inputs.py runs/gram-inputs
build/residue_replay runs/gram-inputs/breast_cancer-call0.bin \
                     runs/gram-inputs/digits-call0.bin
```

| 输入 | 检查输出数 | 单用范数界的余数通道 | 高位预乘 + 余数通道 | 填充后乘加数，范数 / 预乘方案 |
|---|---:|---:|---:|---:|
| Wisconsin Diagnostic Breast Cancer，内维 569 | 900 | 18 | 1 + 17 | 10,616,832 / 10,616,832 |
| Digits，内维 1797 | 4,096 | 3 | 1 + 0 | 22,413,312 / 7,471,104 |

每次预乘和每个余数通道各算一次整数矩阵乘。计算乘加数时，行和列补齐到 16 的倍数，内维补齐到 32 的倍数。Digits 的原始输入经二次幂缩放后已能用 INT8 无损表示。两项数据合计核对了 4,996 个输出。误差、重复坐标、缺失参考值或证书区间不一致会令进程返回非零状态。

## 三项相互核对

1. 用项目的 `residue::encode` 无损地把每条输入向量写成整数向量乘以一个二次幂。每个精确点积以多精度整数累加后，用 `exact::round_binary` 按最近偶数规则一次舍入，核对归档的 64 位值。
2. 对高位预乘，把整数向零截断至七个幅值位。以 x = h + u 和 y = g + v 表示两条向量。预乘给出整数中心 hᵀg。误差半径取 ‖u‖‖y‖ + ‖h‖‖v‖ 与 ‖x‖‖v‖ + ‖u‖‖g‖ 中较小者。程序将每个范数向上取整，再把这个区间与输入位宽、原向量范数给出的区间相交，并检查真值落在其中。
3. 对每个候选质数，程序从两个已编码平面计算模点积，再更新剩余类。取当前闭区间内与该剩余类相符的最小和最大整数。如果它们经相应二次幂缩放后舍入到同一位模式，即可停止。此判定只用区间和已算的余数。历史参考值和多精度真值只用于验证。CSV 的 `norm_round_stop`、`head_residue_round_stop` 是全块最迟完成的输出所需的通道数。

文件按小端序存放。开头是四个无符号 32 位整数 m、n、k、c，其中 c = m × n。随后是 m × k 个左矩阵元素和 n × k 个按列连续存放的右矩阵元素。最后有 c 对无符号 64 位数，各为行主序输出下标与参考位模式。回放要求预乘的 k × 127² 不超过 INT32 上界，且至少可用现有质数表证明整数区间中的唯一解。本文两项输入都满足条件。

可用[输入生成器与复现记录](../runbooks/residue-storage/README.md)重建两组输入。C++ 回放使用[数值基础代码](../include/residue.hpp)以及[独立舍入实现](../include/exact.hpp)。
