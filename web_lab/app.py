"""C.组员二：使用公共 FP32 SimpleCNN 的本地 Gradio 演示。"""

import torch
import gradio as gr

from common import LABELS, load_model, preprocess

# 网页启动时只加载一次；不要把这个调用放进 predict()。
MODEL = load_model()

# 32×32 的 CIFAR-10 图片直接显示时太小；仅在浏览器中放大并关闭平滑，
# 不改变提交给 common.preprocess 的输入。
CSS = """
.demo-image img {
    object-fit: contain !important;
    image-rendering: pixelated;
}
"""


@torch.inference_mode()
def predict(image):
    """返回 {中文类别: softmax 置信度}；空输入返回空字典。"""
    if image is None:
        return {}

    logits = MODEL(preprocess(image).unsqueeze(0))
    scores = logits.softmax(1)[0]
    return {
        label: float(score)
        for label, score in zip(LABELS, scores.tolist())
    }


def build_demo():
    return gr.Interface(
        fn=predict,
        inputs=gr.Image(
            type="pil",
            label="输入图片",
            height=256,
            width=256,
            elem_classes="demo-image",
        ),
        outputs=gr.Label(num_top_classes=3, label="Top-3 预测"),
        title="实验三 · SimpleCNN 本地图像分类演示",
        description=(
            "方向四：模型轻量化与本地部署。上传图片后点击“预测”，"
            "输出 CIFAR-10 十类中的 Top-3 类别及置信度。"
            "输入会统一缩放到 32×32；置信度是单张图片的预测分布，"
            "不代表测试集准确率。"
        ),
        submit_btn="预测",
        clear_btn="清空",
        flagging_mode="never",
        analytics_enabled=False,
    )


demo = build_demo()


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        share=False,
        inbrowser=False,
        footer_links=[],
        run_history=False,
        css=CSS,
    )
