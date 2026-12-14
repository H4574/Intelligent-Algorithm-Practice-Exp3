# 角色 B：ONNX 导出、静态 QDQ INT8 量化与 CPU 推理评估

## 1. 任务与实现路线

角色 B 以实验二提取的 SimpleCNN 公共权重为起点，不需要重新训练模型。实现路线如下：

```text
simplecnn.pt
→ PyTorch 冻结并切换 eval 模式
→ 导出动态批量 FP32 ONNX
→ 检查 PyTorch 与 ORT FP32 输出一致性
→ 使用 512 张训练图片进行 MinMax 校准
→ 生成 QDQ 静态 INT8 ONNX
→ 在完整 CIFAR-10 测试集上进行 CPU 准确率和延迟评估
```

入口命令：

```powershell
.\.venv\Scripts\python.exe -m onnx_lab.run_all
```

主要代码位于 `onnx_lab/`。`export_onnx.py` 负责导出，`consistency.py` 负责 FP32 输出核对，`quantize_onnx.py` 负责校准与 QDQ 量化，`evaluate_onnx.py` 负责完整测试集评估和单线程延迟测试。

## 2. ONNX 导出

使用 `torch.onnx.export`，参数为 `opset=17`、`dynamo=False`、`do_constant_folding=True`。输入名为 `images`，输出名为 `logits`，输入和输出的第 0 维均设置为动态维度 `batch`：

```python
dynamic_axes={
    "images": {0: "batch"},
    "logits": {0: "batch"},
}
```

导出的 FP32 ONNX 文件为 1,429,791 字节，支持批量大小 1、32 以及任意合法 `N`。

## 3. FP32 一致性检查

固定测试集前 32 张图片分别送入 PyTorch 和 ONNX Runtime FP32 模型，比较 logits：

- 输出形状均为 `[32, 10]`
- 最大绝对误差：`7.62939453125×10⁻⁶`
- 平均绝对误差：`1.2857490219175816×10⁻⁶`
- Top-1 一致率：`100%`

误差处于正常浮点计算精度范围内，说明动态批量导出没有改变模型语义。

## 4. 静态 QDQ INT8 量化

静态量化需要校准激活范围。校准数据仅使用：

```python
dataset(train=True)
calibration_ids()
```

入口返回 512 张训练图片，它在实验二随机种子 42 的索引排列中从第 5001 张开始，因此跳过了 5000 张验证集。校准样本输入形状为 `[512, 3, 32, 32]`，数据类型为 `float32`。三个通道的校准均值和标准差接近 0 和 1，符合 CIFAR-10 标准化后的预期。

量化设置为：

```text
格式：QDQ
激活类型：QInt8
权重类型：QInt8
权重：per-channel
校准方法：MinMax
```

FP32 与 INT8 模型大小分别为：

| 模型 | 文件大小 | 相对 FP32 |
|---|---:|---:|
| `ort_fp32` | 1,429,791 B | 100.00% |
| `ort_int8` | 372,546 B | 26.06% |

静态 INT8 模型大小降低约 73.94%。

## 5. 量化算子分析

FP32 图中需要计算的算子是 3 个 `Conv` 和 2 个 `Gemm`。QDQ 静态量化后，`Conv1`、`Conv2`、`Conv3`、`fc1/Gemm` 和 `fc2/Gemm` 均被 `DequantizeLinear → 原始算子 → QuantizeLinear` 的 QDQ 形态包裹，因此五个主要带权计算层全部完成静态量化。

QDQ 图中共有 10 个 `QuantizeLinear`、20 个 `DequantizeLinear`，并产生 10 个量化权重张量。`BatchNorm` 在推理导出时被折叠进相邻卷积，`ReLU` 被吸收到量化激活流程中，因此不再作为独立的 FP32 计算节点出现。

没有转换为 INT8 计算的节点主要是 `MaxPool(3)`、`Reshape(1)`、`Shape(1)`、`Concat(1)`、`Gather(1)`、`Unsqueeze(1)` 和 `Constant(3)`。这些节点主要用于池化、形状与索引处理，不包含主要矩阵乘法，因此留在 FP32 不会抵消卷积和全连接层的量化收益。

## 6. 测试集准确率与 CPU 延迟

评估使用完整 CIFAR-10 测试集 10000 张图片，固定顺序、不使用数据增强、不丢弃尾批。ONNX Runtime 使用 `CPUExecutionProvider`，`intra_op_num_threads=1`、`inter_op_num_threads=1`。延迟测试排除数据读取和预处理，使用同一组前 1 张和前 32 张连续输入；每种批量预热 20 次，再测量 100 次，记录 `perf_counter_ns` 的中位数。

| model | bytes | correct | total | top1_pct | b1_ms | b32_ms | b32_ms_per_image |
|---|---:|---:|---:|---:|---:|---:|---:|
| ort_fp32 | 1429791 | 8260 | 10000 | 82.60% | 0.170400 | 5.126500 | 0.160203 |
| ort_int8 | 372546 | 8265 | 10000 | 82.65% | 0.105950 | 2.949750 | 0.092180 |

结果分析：

- 静态 INT8 相比 ORT FP32，测试准确率提高 0.05 个百分点，没有出现精度下降。
- 单张延迟从 0.1704 ms 降至 0.1060 ms，约加快 1.61 倍。
- 32 张批量延迟从 5.1265 ms 降至 2.9498 ms，约加快 1.74 倍。
- 32 张批量场景下平均每张从 0.1602 ms 降至 0.0922 ms。
- 模型文件大小减少约 73.94%，同时单张和批量 CPU 推理均明显加速。

静态 INT8 的收益来自卷积和全连接权重及激活均以量化形式执行，并针对当前 CPU 对部分矩阵运算采用 INT8 路径。MaxPool 和形状算子仍为 FP32，但它们不是模型的主要计算量。

## 7. 运行环境

本次本地调试和验证环境：

```text
系统：Windows 10/11，Build 26300
CPU：Intel64 Family 6 Model 186 Stepping 2
逻辑 CPU：16
内存：31.73 GB
GPU：未使用（纯 CPU 推理）
显存：未使用（纯 CPU 推理）
Python：3.11.18
PyTorch：2.5.1+cu121
torchvision：0.20.1+cu121
ONNX：1.18.0
ONNX Runtime：1.22.1
```

正式提交前应在仓库规定的 `.venv` 环境中重新运行同一命令，使 Python 3.12、PyTorch 2.8.0 CPU、ONNX 1.18.0 和 ONNX Runtime 1.22.1 的版本与全组一致。不同电脑的绝对延迟只作调试，最终表格由组长在同一台电脑上复测汇总。

## 8. 已生成文件

```text
onnx_lab/artifacts/simplecnn_fp32.onnx
onnx_lab/artifacts/simplecnn_int8_qdq.onnx
onnx_lab/results/metrics.csv
onnx_lab/results/consistency_report.json
onnx_lab/results/calibration_report.json
onnx_lab/results/quantization_report.json
onnx_lab/results/timing_raw.json
onnx_lab/results/run_environment.json
onnx_lab/results/run_summary.json
```
