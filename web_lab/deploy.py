"""实验三本地部署。在仓库根目录运行 python -m web_lab.deploy。"""
import os
import http.client
import json
import subprocess
import webbrowser
from pathlib import Path
from time import perf_counter_ns

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"

TITLE = "实验三 · 图像分类"
PORT_FILE = Path(__file__).resolve().parents[1] / "comparison" / ".web-port"
OPEN = os.environ.get("EXP3_OPEN") == "1"


def existing_url():
    ports = [int(os.environ.get("GRADIO_SERVER_PORT", "7860"))]
    try:
        ports.insert(0, int(PORT_FILE.read_text(encoding="ascii")))
    except (OSError, ValueError):
        pass
    for port in dict.fromkeys(ports):
        if not 1 <= port <= 65535:
            continue
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            conn.request("GET", "/config")
            response = conn.getresponse()
            if response.status != 200:
                continue
            config = json.loads(response.read(1024 * 1024))
            if config.get("title") == TITLE and any(
                item.get("api_name") == "classify" for item in config["dependencies"]
            ):
                return f"http://127.0.0.1:{port}/"
        except (OSError, http.client.HTTPException, ValueError, KeyError, AttributeError, TypeError):
            continue
        finally:
            conn.close()


def open_page(url):
    print("网页地址（如果没有自动打开，请复制到浏览器）", url, flush=True)
    if not OPEN:
        return
    if os.name == "nt":
        for root, relative in [
            ("ProgramFiles", "Google/Chrome/Application/chrome.exe"),
            ("ProgramFiles(x86)", "Google/Chrome/Application/chrome.exe"),
            ("LOCALAPPDATA", "Google/Chrome/Application/chrome.exe"),
            ("ProgramFiles", "Mozilla Firefox/firefox.exe"),
        ]:
            if not os.environ.get(root):
                continue
            browser = Path(os.environ[root]) / relative
            if browser.is_file():
                try:
                    flag = "-new-window" if browser.name == "firefox.exe" else "--new-window"
                    subprocess.Popen([str(browser), flag, url])
                    return
                except OSError as exc:
                    print("浏览器启动失败", exc)
        print("请复制上方地址到已打开的浏览器。")
        return
    try:
        if not webbrowser.open_new(url):
            print("请手动打开上方地址。")
    except (OSError, webbrowser.Error) as exc:
        print("请手动打开上方地址。", exc)


def reuse_server():
    url = existing_url()
    if url:
        print("实验三已在运行。关闭这个提示窗口不会停止原服务。")
        open_page(url)
        raise SystemExit(0)


if __name__ == "__main__":
    reuse_server()

import torch
import gradio as gr
from common import LABELS, load_model, preprocess
from web_lab.vision_routes import routes
from threading import Lock
from onnx_lab.consistency import make_session
from onnx_lab.paths import FP32_MODEL, INT8_QDQ_MODEL

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
DEFAULT = "ONNX 静态 INT8"
ALL = "四个模型对比"
EXAMPLES = Path(__file__).resolve().parent / "examples"


def ort_model(path):
    session = make_session(path)
    key = session.get_inputs()[0].name
    return lambda x: torch.from_numpy(session.run(None, {key: x.numpy()})[0])


fp = load_model()
models = {
    DEFAULT: ort_model(INT8_QDQ_MODEL),
    "ONNX FP32": ort_model(FP32_MODEL),
    "PyTorch 动态 INT8": torch.ao.quantization.quantize_dynamic(
        fp, {torch.nn.Linear}, dtype=torch.qint8, inplace=False),
    "PyTorch FP32": fp,
}
with torch.inference_mode():
    for model in models.values():
        model(torch.zeros(1, 3, 32, 32))


inference_lock = Lock()


@torch.inference_mode()
def infer(image, choice):
    x = preprocess(image).unsqueeze(0).contiguous()
    results = []
    for name in models if choice == ALL else [choice]:
        model = models[name]
        with inference_lock:
            start = perf_counter_ns()
            logits = model(x)
            ms = (perf_counter_ns() - start) / 1e6
        scores = dict(zip(LABELS, logits[0].softmax(0).tolist()))
        results.append(dict(name=name, scores=scores, ms=ms))
    return results


def classify(image, choice):
    if image is None:
        raise gr.Error("请先上传图片或选择示例。")
    results = infer(image, choice)
    rows = []
    for item in results:
        name, scores, ms = item["name"], item["scores"], item["ms"]
        top = sorted(scores, key=scores.get, reverse=True)[:3]
        rows.append([name, *[f"{k} {scores[k]:.2%}" for k in top], f"{ms:.4f}"])
    return results[0]["scores"], rows


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown("# 实验三 · 图像分类与模型对比\n上传图片或选择一个示例，再点击「开始预测」。模型只识别以下十类，其他图片也会被归入其中一类。\n\n" + "　·　".join(LABELS))
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="输入图片", sources=["upload", "clipboard"], height=280)
            choice = gr.Dropdown([*models, ALL], value=DEFAULT, label="推理模型")
            with gr.Row():
                submit = gr.Button("开始预测", variant="primary")
                clear = gr.ClearButton(value="清空")
        with gr.Column():
            scores = gr.Label(num_top_classes=3, label="前三项预测 · 对比时显示 ONNX 静态 INT8")
            gr.Examples([[str(EXAMPLES / f)] for f in (
                "correct_horse.png", "correct_ship.png", "wrong_bird_pred_airplane.png",
                "wrong_car_pred_ship.png", "horse_grayscale.png", "horse_transparent.png")],
                inputs=[image], label="试一试 · 包含两张容易误判的图片")
    table = gr.Dataframe(headers=["模型", "第一名", "第二名", "第三名", "耗时 (ms)"],
                         datatype="str", interactive=False, label="本次预测", value=[])
    gr.Markdown("CPU 单线程 · 输入统一缩放到 32 × 32。耗时只计本次模型调用，正式性能比较请使用 compare.py 的多次测量中位数。百分比表示模型置信度。")
    clear.add([image, scores, table])
    submit.click(classify, [image, choice], [scores, table], api_name="classify")
    for component in (image, choice):
        component.input(lambda: (None, []), outputs=[scores, table], queue=False, api_name=False)

if __name__ == "__main__":
    reuse_server()
    demo.launch(server_name="127.0.0.1", share=False, prevent_thread_lock=True,
                app_kwargs={"routes": routes(infer, [*models, ALL])},
                inbrowser=False, footer_links=[], run_history=False)
    try:
        PORT_FILE.parent.mkdir(exist_ok=True)
        PORT_FILE.write_text(str(demo.server_port), encoding="ascii")
    except OSError:
        print("未能保存本地端口，请使用上方地址。")
    print("本窗口正在运行服务，请保持开启。按 Ctrl+C 停止。")
    open_page(f"http://127.0.0.1:{demo.server_port}/")
    demo.block_thread()
