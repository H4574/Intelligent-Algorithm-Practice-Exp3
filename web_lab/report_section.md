# C · 组员二：本地 Gradio 网页实现与部署分析

## 1. 任务范围与实现路线

C 分工负责方向四的本地演示：使用公共 FP32 SimpleCNN 对单张图片分类，
并把预测结果接入 Gradio。C 不做模型训练、动态量化和 ONNX 切换；
模型权重、预处理、标签和类别顺序全部来自仓库公共的 `common.py`。

实现链路如下：

```text
simplecnn.pt（公共 FP32 权重）
→ common.load_model()（启动时加载一次，并校验权重摘要）
→ common.preprocess(image)（RGB、32×32、标准化）
→ model(...).softmax(1)
→ LABELS 对应的中文类别和置信度
→ Gradio Image / Label 页面
```

入口文件是 `web_lab/app.py`，可用以下命令从仓库根目录启动：

```powershell
.\.venv\Scripts\python.exe -m web_lab.app
```

## 2. 本地网页实现

- 输入组件使用 `gr.Image(type="pil")`，预览区为 256×256。
- 输出组件使用 `gr.Label(num_top_classes=3)`，显示 Top-3 类别和百分比。
- `common.load_model()` 在模块导入（网页启动）时只调用一次；`predict(image)` 中不重新加载模型。
- `predict(image)` 在 `torch.inference_mode()` 下执行，使用 `common.preprocess(image).unsqueeze(0)`，输出 10 个 label 的 softmax 分数；图像为空时返回 `{}`。
- 启动参数包括 `server_name="127.0.0.1"` 和 `share=False`，只监听本机，不生成公网分享链接。
- 32×32 的 CIFAR-10 测试图在浏览器中按最近邻放大显示，便于截图查看；放大只改变 CSS 显示，不改变传入预处理流程的图像内容。

以下是页面初始状态和启动后的实际截图：

![空输入页面](screenshots/empty_input.png)

## 3. 运行环境与运行方式

本地验证环境如下：

| 项目 | 值 |
|---|---|
| 操作系统 | Windows 11 Home China（Build 26200） |
| CPU | Intel Core i7-14650HX，16 核 / 24 逻辑处理器 |
| 内存 | 15.71 GB |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8 GB（本实验**未使用**） |
| Python | 3.12.4 |
| PyTorch | 2.8.0+cpu |
| torchvision | 0.23.0+cpu |
| Gradio | 6.33.0 |
| NumPy / Pillow | 2.2.6 / 12.3.0 |
| CUDA | 未使用（CPU 版 PyTorch，`torch.cuda.is_available()` 为 `False`） |
| PyTorch 默认线程数 | 16 |

环境自检命令与结果：

```powershell
.\.venv\Scripts\python.exe prepare.py C --check
```

```text
READY C CPU [1, 10]
```

接口测试与样例预测记录：

```powershell
.\.venv\Scripts\python.exe -m web_lab.check_examples
```

全部样例断言通过，详细数值写入 `results/example_predictions.json`。
样例截图由本机 `http://127.0.0.1:7860/` 页面实际运行生成。

## 4. 正确与误判案例

测试样例来自 CIFAR-10 测试集，真实标签由数据集标签确认。截图中保留输入图像、
Top-3 类别和置信度；页面百分比按整数显示，下表使用未舍入的原始 softmax 值。

| 文件 | 真实类别 | Top-1 预测 | Top-1 置信度 | Top-2 / 置信度 | 结果 |
|---|---|---|---:|---|---|
| `correct_horse.png` | 马 | 马 | 99.9996% | 狗 / 0.0002% | 正确 |
| `correct_ship.png` | 船 | 船 | 99.9999% | 飞机 / 0.0001% | 正确 |
| `wrong_bird_pred_airplane.png` | 鸟 | 飞机 | 99.0940% | 鸟 / 0.5960% | 误判 |
| `wrong_car_pred_ship.png` | 汽车 | 船 | 97.6042% | 汽车 / 1.3890% | 误判 |

正确案例：

![正确：马](screenshots/correct_horse.png)

![正确：船](screenshots/correct_ship.png)

误判案例：

![误判：鸟预测为飞机](screenshots/wrong_bird_pred_airplane.png)

![误判：汽车预测为船](screenshots/wrong_car_pred_ship.png)

两个误判样本中，真实类别都排在 Top-2，说明即使 Top-1 错，Top-3 输出仍保留了
正确的候选类别。但两个误判的 Top-1 置信度都在 97% 以上，网页上的高置信度
不能直接当作“预测必然正确”的保证。

## 5. 异常输入测试

| 输入 | 图像模式 | 预测结果 | 页面表现 |
|---|---|---|---|
| 灰度图 `horse_grayscale.png` | L | 马 / 99.5756% | 上传、预测正常 |
| 透明 PNG `horse_transparent.png` | RGBA | 马 / 99.9996% | 上传、预测正常；透明通道不参与模型计算 |
| 空输入 | 无图像 | `predict(None)` 返回 `{}` | 点击预测后无类别输出，无异常提示 |

灰度图：

![灰度图](screenshots/grayscale.png)

透明 PNG：

![透明 PNG](screenshots/transparent.png)

空输入：

![空输入](screenshots/empty_input.png)

补充说明：`common.preprocess` 内部使用 `image.convert("RGB")`，因此灰度图被
转换为三通道 RGB；透明 PNG 的 alpha 通道被丢弃，只使用 RGB 内容。空输入在
接口层直接返回空字典，页面不显示预测结果。三种输入都没有导致服务报错；
但当前网页没有额外的输入有效性校验或分布外检测。

## 6. 部署分析

### 6.1 本地部署形态

- 页面只绑定 `127.0.0.1`，关闭分享链接，适合本地演示，不会自动暴露到公网。
- 依赖安装在仓库自己的 `.venv` 中，模型权重直接复用根目录的 `simplecnn.pt`，C 目录不重复保存权重。
- 模型加载发生在导入阶段，每个网页进程只加载一次；单次请求只做预处理和推理。
- 分类接口只接受单张图片，不提供批量输入；Top-3 置信度来自 softmax，不代表测试集准确率。

### 6.2 网页链路耗时

使用 `web_lab.benchmark` 在本机记录（包含预处理、前向计算和 softmax，
不包含浏览器网络和页面渲染）：

| 项目 | 中位数 | 说明 |
|---|---:|---|
| 模型加载 | 5.782 ms | 连续加载 10 次；包含权重摘要校验 |
| 单张 `predict`，默认 16 线程 | 1.8269 ms | 200 次测量，P95 为 2.1491 ms |
| 单张 `predict`，单线程 | 1.0091 ms | 200 次测量，P95 为 1.2557 ms |

这里的数据仅用于 C 的网页演示调试；A/B 的正式指标由组长按 README 的单线程
协议复测并填入 `metrics.csv`，不能把本表与正式指标混用。

对于 32×32 的单张图片，默认多线程并没有比单线程快；如果以后要以最小延迟为
目标，可以在网页进程启动时将 PyTorch 线程数设为 1。本实现保持 PyTorch 默认
线程设置，以保留部署环境的默认行为。

### 6.3 安全、质量与局限

- **只适合作为本地演示**：Gradio 当前没有登录认证和访问控制，虽然只监听回环地址，也不能当作生产服务直接对外使用。
- **类别范围固定**：只能输出 CIFAR-10 的十类。对于模型不认识的图片，它仍会给出一个 Top-1 类别，没有拒识机制。
- **分辨率有限**：输入会被统一降到 32×32，细小物体和背景结构容易影响结果；本报告中的两个误判样本都反映了这一点可能带来的影响。
- **置信度未校准**：误判样本的 Top-1 置信度可超过 99%，因此需要结合人工检查或额外的校准/OOD 检测，不能把置信度当作准确率。
- **透明图和灰度图的行为**：透明通道被丢弃，灰度图被转成 RGB；这些处理能保证接口不报错，但不会保留透明度语义。
- **后续扩展方向**：可以加入批量图片、输入提示、模型置信度校准、分布外检测、访问控制、日志记录，以及复用 B 的 ONNX/量化推理路径；当前版本按 C 的任务边界实现 FP32 本地网页。

## 7. 报告指标表占位

按 README 最终复测约定，C 仅预填表头；A、B 的数据由对应成员和组长在同机复测后填写：

| model | bytes | correct | total | top1_pct | b1_ms | b32_ms | b32_ms_per_image |
|---|---:|---:|---:|---:|---:|---:|---:|
| torch_fp32 |  |  |  |  |  |  |  |
| torch_dynamic |  |  |  |  |  |  |  |
| ort_fp32 |  |  |  |  |  |  |  |
| ort_int8 |  |  |  |  |  |  |  |

## 8. 参考

- 实验三仓库 `README.md` 与公共接口 `common.py`
- [Gradio Quickstart](https://www.gradio.app/guides/quickstart)
