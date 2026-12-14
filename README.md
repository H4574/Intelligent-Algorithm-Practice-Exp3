# 实验三 · 模型轻量化与本地部署

智能算法设计与实践｜方向四｜CIFAR-10 × SimpleCNN

三组共用实验二的 SimpleCNN 权重。比较模型大小、单张和批量推理耗时、分类准确率，无需重新训练。

## 本地网页部署

首次配置使用 `python prepare.py ALL`。在 Windows 上双击 `start_web.cmd`，或从仓库根目录运行 `.\.venv-all\Scripts\python.exe -s -m web_lab.deploy`。重复启动会复用已运行的网页。默认地址为 [本机网页](http://127.0.0.1:7860/)，端口被其他程序占用时会自动选择可用端口，以启动窗口显示的地址为准。在原启动窗口按 Ctrl+C 停止。仅监听本机，无需下载 CIFAR-10 即可使用仓库中的样例。

Vision Lab 默认用 ONNX 静态 INT8 识别首张实景示例。上传、拖放、粘贴图片或切换模型时自动预测。选择「四模型对比」查看四个模型的首选类别与单次耗时，点开任意一行查看前三项置信度。图片左上角可切换原图和缩放后的 32 × 32 输入。原六张测试图在「全部示例」中，新增的[实景照片](web_lab/ui/photos/credits.md)仅用于演示。原有的 `web_lab.app` 仍用于独立的 PyTorch FP32 演示，两种入口请分开启动。

## 同机复测

在实验三根目录运行。首次配置执行 `python prepare.py ALL`，组长复测环境使用 `.venv-all`，与单个模块的开发环境 `.venv` 分开。已有复测环境可直接执行下面两行。

~~~powershell
.\.venv-all\Scripts\python.exe -s prepare.py ALL --check
.\.venv-all\Scripts\python.exe -s compare.py
~~~

使用 Python 3.12 x64、PyTorch 2.5.1 CPU、torchvision 0.20.1、NumPy 2.2.6、Pillow 11.3.0、ONNX 1.18.0、ONNX Runtime 1.22.1、Gradio 6.33.0 和 socksio 1.0.0。优先读取本目录的 `data`，也能复用上一级的 `data`。如果尚无 CIFAR-10，请先运行 `.\.venv-all\Scripts\python.exe -s prepare.py ALL --data`。

`compare.py` 重新生成 PyTorch 动态量化模型，直接加载仓库内两个 ONNX 文件。脚本用同一批输入评估四个模型，再单独检查网页预测函数的六张样例和空输入。网页仍调用 PyTorch FP32。两个误判样例用于检查输出是否可复现。

每次结果写到独立的 `comparison/<时间戳>/` 下。打开 `metrics.csv` 比较四个模型，`b32_ms` 为整批 32 张的耗时。用 `classes.csv` 查看各类召回率和最常见的误判，用 `changes.csv` 查看相对 PyTorch FP32 改变的预测数、由对变错数和由错变对数。逐图预测、原始耗时、运行环境、FP32 最大绝对误差与网页样例分别保存在 `predictions.csv`、`timing.csv`、`environment.json`、`consistency.json` 与 `web.csv`。

## 三人同时开工

| 负责人 | 独立分支与目录 | 第一个可验收任务 | 最终交付及报告分工 |
|---|---|---|---|
| A · 组长 | `exp3/torch` → `torch_lab/` | 用原模型跑通一个批次，检查两个 Linear 层能否动态量化 | PyTorch FP32 和动态 INT8 两行数据、模型大小和延迟分析、同机复测与汇总 |
| B · 组员一 | `exp3/onnx` → `onnx_lab/` | 直接加载公共权重，自行导出可变批量 ONNX，核对输出 | ONNX FP32 和静态 INT8 两行数据、校准记录、导出误差和算子分析 |
| C · 组员二 | `exp3/web` → `web_lab/` | 用公共模型预测一张本地图片，再接入 Gradio | 本地网页、启动说明、正确及误判截图、异常输入测试和部署分析 |

B 无需等 A 提供模型。C 直接使用 FP32，切换 ONNX 属于后续扩展。每人把代码、运行命令、结果和本节报告放在自己目录。公共文件如需变更请单独提 PR。只在最终同机复测和报告合并时集中协作。

## Windows 从零配置

1. 使用收到邀请的 GitHub 账号接受私有仓库邀请。安装 [Python 3.12 64 位](https://www.python.org/downloads/release/python-31210/)（Windows installer 64-bit，勾选 Add python.exe to PATH）和 [Git for Windows](https://git-scm.com/download/win)。可用 [VS Code](https://code.visualstudio.com/) 编辑，装 Microsoft 的 Python 扩展即可。无需 PyCharm、Anaconda、独显或 CUDA。
2. 重新打开 PowerShell，在希望存放项目的目录执行以下命令。首次访问按浏览器提示登录。已有仓库的同学直接在项目根目录操作。

~~~powershell
git --version
git clone https://github.com/H4574/Intelligent-Algorithm-Practice-Exp3.git
cd Intelligent-Algorithm-Practice-Exp3
python --version
~~~

3. 确认显示 Python 3.12.x。**下表只运行自己的一行**。如果默认版本不对，可将开头的 `python` 换为 `py -3.12`。脚本创建独立的 `.venv`，联网安装 CPU 版依赖，核验权重并用合成图检查输出。无需激活环境。

| 角色 | 安装与自检 | 成功标记 |
|---|---|---|
| A | `python prepare.py A` | `READY A CPU [1, 10]` |
| B | `python prepare.py B` | `READY B CPU [1, 10]` |
| C | `python prepare.py C` | `READY C CPU [1, 10]` |

公共版本见 [requirements.txt](requirements.txt)。B 额外安装 ONNX 1.18.0 和 ONNX Runtime 1.22.1，C 额外安装 Gradio 6.x。组长最终复测用 `python prepare.py ALL`。VS Code 用 Ctrl+Shift+P → Python: Select Interpreter，选择项目中的 `.venv\Scripts\python.exe`。

4. A、B 在根目录执行下列命令，B 将 A 改成 B。看到 DATA OK 即可。C 只需准备几张有明确类别的本地图片。已有数据可直接将整个 `cifar-10-batches-py` 文件夹复制到项目的 `data` 下，再执行检查。

~~~powershell
.\.venv\Scripts\python.exe prepare.py A --data
~~~

5. 按分工创建自己的分支。以下以 B 为例。已经创建过分支时去掉 `-c`。完成一个可运行版本后再提交，随后在 GitHub 选择 Compare & pull request，目标为 main。

~~~powershell
git switch -c exp3/onnx
mkdir onnx_lab
# 完成代码和说明后
git add onnx_lab
git status --short
git commit -m "实验三：添加 ONNX 导出与一致性检查"
git push -u origin HEAD
~~~

不要提交 data、.venv、个人图片、缓存或重复权重。无 Git 时可先用 Code → Download ZIP，解压到本地后在含 prepare.py 的文件夹打开 PowerShell 做自检，正式提交前再克隆并复制自己的目录。

## 共用接口

[common.py](common.py) 提供模型、预处理、标签、数据集与校准索引。各自从仓库根目录用 ` .\.venv\Scripts\python.exe -m web_lab.app` 这样的方式运行自己编写的模块。以下是 C 的预测接口示例，模型在网页启动时只加载一次。

~~~python
import torch
from common import LABELS, load_model, preprocess

model = load_model()

@torch.inference_mode()
def predict(image):
    if image is None:
        return {}
    scores = model(preprocess(image).unsqueeze(0)).softmax(1)[0]
    return dict(zip(LABELS, scores.tolist()))
~~~

Gradio 输入用 `gr.Image(type="pil")`，输出用 `gr.Label(num_top_classes=3)`，启动时用 `server_name="127.0.0.1", share=False`。截图保留原图、预测类别和置信度。另测灰度图、透明 PNG 和空输入。置信度表示单张预测分数，不能代替测试集准确率。

- 模型来自实验二 cosine40_from_20261214_013658_609936/best.pth，只提取 model_state_dict。原文件 SHA-256 为 `1813052b94bab1cfad3f092ac95fe97d11d776bbe98355b28248acd16c1dc72b`。仓库 simplecnn.pt 的独立摘要由加载函数检查。
- 输入 images 为 RGB、float32、[N,3,32,32]。统一按 common.preprocess 做缩放与标准化。输出 logits 为 [N,10]，顺序见 LABELS。仅展示时做 softmax。
- A 对副本用 torch.ao.quantization.quantize_dynamic 指定 {torch.nn.Linear} 和 torch.qint8，核查 fc1、fc2，卷积仍为浮点。分别保存可重载的推理 state_dict。
- B 用 torch.onnx.export，建议 dynamo=False、opset 17，输入输出第 0 维设为动态。先对同一批输入检查 FP32 最大绝对误差和 Top-1 一致率，再做 QDQ 静态量化。校准只用 dataset(train=True) 中 calibration_ids() 返回的 512 张，按实验二 seed 42 排列跳过验证集 5000 张。记录实际量化的层及未转换的层。

## 最终复测约定

A、B 各提交可独立运行的评估入口及 metrics.csv。四行按 torch_fp32、torch_dynamic、ort_fp32、ort_int8 命名。增加 ORT FP32 是为了单独判断换推理框架的影响。C 可按同一表头提前制作报告表格，缺失值留空。

~~~csv
model,bytes,correct,total,top1_pct,b1_ms,b32_ms,b32_ms_per_image
~~~

- 完整测试集用 dataset()，固定顺序、无增强、不丢尾批，准确率为正确数除以 10000 再乘 100。实验二的 82.60% 仅供排查，实验三必须重测。文件大小按可部署文件实际字节数统计，外部权重一并计入。
- 同一台电脑、相同电源模式、CPU 单线程。PyTorch 设置 set_num_threads(1) 和 inference_mode，ORT 指定 CPUExecutionProvider、intra_op_num_threads 和 inter_op_num_threads 均为 1。先准备相同的前 1 和 32 张连续输入，排除读图、预处理、模型加载、网页与后处理。
- 每种批量预热 20 次，再用 perf_counter_ns 逐次测 100 次，保留原始记录，填每批中位毫秒数。最后一列为每批中位数除以 32。准确率变化用百分点。不同电脑的数据只作调试。
- 每人记录操作系统、CPU、内存、GPU 型号与显存容量、Python 和依赖版本、命令、关键步骤耗时。纯 CPU 推理的 CUDA 与显存占用填“未使用”，不要编造测量值。报告讨论为何动态量化后卷积仍占主要耗时，并结合实测回答手册第 8 题。剪枝和蒸馏暂不列入必做项。

## 常见问题

- 找不到 prepare.py 时执行 `Get-ChildItem`，确认当前文件夹同时包含 common.py 和 simplecnn.pt。
- 出现 WinError 5 或版本冲突，关闭占用环境的程序，使用普通用户可写目录，在项目根目录重跑安装。不要改系统环境或覆盖 Anaconda base。
- 下载中断后重跑相同命令。只复查环境用 `.\.venv\Scripts\python.exe prepare.py B --check`，按角色替换 B。报错时将角色、版本和末尾错误信息发给组长，隐去个人路径和凭据。
- 仓库显示 404 时确认登录账号和邀请状态。只做网页的同学可以跳过数据下载。

核心阅读选用 [ONNX Runtime 量化文档](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)，重点比较动态与静态激活量化、校准和误差排查。另见 [PyTorch 安装版本表](https://pytorch.org/get-started/previous-versions/) 与 [Gradio 快速入门](https://www.gradio.app/guides/quickstart)。
