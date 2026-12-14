"""Local UI and image-only inference endpoints for the Gradio server."""
import base64
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

UI = Path(__file__).parent / "ui"
MAX_BYTES = 12 * 1024 * 1024


def routes(infer, choices):
    async def index(request):
        return FileResponse(UI / "index.html", headers={"Cache-Control": "no-store"})

    def process(data, choice):
        try:
            with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP", "BMP", "GIF")) as raw:
                if raw.width * raw.height > 25000000:
                    return JSONResponse({"error": "图片超过 2500 万像素，请缩小后重试。"}, 413)
                image = ImageOps.exif_transpose(raw).convert("RGB")
        except (Image.DecompressionBombError, OSError, ValueError, SyntaxError):
            return JSONResponse({"error": "无法读取图片，请换一张 JPG、PNG 或 WebP。"}, 400)
        buf = BytesIO()
        image.resize((32, 32), Image.Resampling.BILINEAR).save(buf, format="PNG")
        return JSONResponse({"pixel": base64.b64encode(buf.getvalue()).decode("ascii"),
                             "models": infer(image, choice)}, headers={"Cache-Control": "no-store"})

    async def predict(request):
        choice = request.query_params.get("model")
        if choice not in choices or not request.headers.get("content-type", "").startswith("image/"):
            return JSONResponse({"error": "请重新选择图片和模型。"}, 400)
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_BYTES:
                return JSONResponse({"error": "请选择 12 MB 以内的图片。"}, 413)
            data.extend(chunk)
        return await run_in_threadpool(process, data, choice)

    return [Route("/", index), Route("/vision/predict", predict, methods=["POST"]),
            Mount("/ui", app=StaticFiles(directory=UI)),
            Mount("/samples", app=StaticFiles(directory=UI.parent / "examples"))]
