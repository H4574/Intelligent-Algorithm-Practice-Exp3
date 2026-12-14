# C · 组员二：本地 Gradio 网页演示

本目录负责实验三方向四（模型轻量化与本地部署）中的 C 分工：使用仓库公共的
FP32 SimpleCNN，对单张图片做本地图像分类演示。

C 不训练模型，不使用 ONNX，也不做动态量化；模型权重、预处理和标签全部复用
仓库根目录的 `common.py`。

## 启动前准备

在仓库根目录执行：

```powershell
python prepare.py C
```

脚本创建项目专用 `.venv`，安装 CPU 依赖和 Gradio 6.x，并验证权重与预处理。
成功标记为：

```text
READY C CPU [1, 10]
```

环境已经准备好时也可以用以下命令只做自检：

```powershell
.\.venv\Scripts\python.exe prepare.py C --check
```

## 启动网页

必须在仓库根目录执行（`common` 需要从仓库根目录导入）：

```powershell
.\.venv\Scripts\python.exe -m web_lab.app
```

浏览器打开终端提示的本地地址，默认是：

```text
http://127.0.0.1:7860/
```

启动参数固定为 `server_name="127.0.0.1"`、`share=False`，不生成公网分享链接。
终端按 `Ctrl+C` 停止服务。

## 页面说明

- 输入组件：`gr.Image(type="pil")`，在浏览器中显示 256×256 的预览区。
- 输出组件：`gr.Label(num_top_classes=3)`，显示 Top-3 中文类别及百分比。
- `common.load_model()` 在网页启动（模块导入）时只调用一次，不在每次预测时重新加载。
- `predict(image)` 使用 `common.preprocess` 做 32×32 缩放、RGB 转换和标准化，
  `torch.inference_mode()` 下计算 logits，再对展示用的概率做 softmax。
- 图像为空时返回空字典；页面不显示预测结果，也不会报错。
- 32×32 的 CIFAR-10 样本在页面上按最近邻放大显示，只改变浏览器呈现，
  不改变传给模型的文件和数据。
- 置信度是单张图片的 softmax 预测分数，不是测试集准确率。

## 测试

样例均位于 `examples/`，截图位于 `screenshots/`。先运行接口冒烟测试：

```powershell
.\.venv\Scripts\python.exe -m web_lab.check_examples
```

测试覆盖两张正确样本、两张误判样本、灰度图、透明 PNG 和空输入。
结果写入 `results/example_predictions.json`。

本地页面链路耗时（模型加载、单张 `predict`）可以用以下命令记录：

```powershell
.\.venv\Scripts\python.exe -m web_lab.benchmark
```

结果写入 `results/web_benchmark.json`。它只用于网页部署链路的本地调试，
不替代 README 中 A/B 的正式单线程 `metrics.csv`。

截图清单：

| 文件 | 内容 |
|---|---|
| `screenshots/correct_horse.png` | 正确：马 → 马 |
| `screenshots/correct_ship.png` | 正确：船 → 船 |
| `screenshots/wrong_bird_pred_airplane.png` | 误判：鸟 → 飞机 |
| `screenshots/wrong_car_pred_ship.png` | 误判：汽车 → 船 |
| `screenshots/grayscale.png` | 灰度图输入 |
| `screenshots/transparent.png` | 透明 PNG 输入 |
| `screenshots/empty_input.png` | 空输入 |

示例图片来自 CIFAR-10 测试集；它们只用于网页演示和案例截图，不能代表
正式测试集准确率。

## 本目录文件

```text
web_lab/
├── __init__.py
├── app.py
├── README.md
├── report_section.md
├── check_examples.py
├── benchmark.py
├── examples/
├── screenshots/
└── results/
```

提交时不要把 `data/`、`.venv/`、缓存或完整数据集带入版本库。
