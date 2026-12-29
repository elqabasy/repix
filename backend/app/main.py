import io
import time

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image

from .inpainting import inpaint

app = FastAPI(title="Repix Core API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/inpaint")
async def inpaint_image(
    image: UploadFile = File(...),
    mask: UploadFile = File(...),
    method: str = Form("tv"),
):
    if method not in {"isotropic", "anisotropic", "tv"}:
        raise HTTPException(status_code=400, detail="Unsupported inpainting method")

    try:
        source = np.asarray(Image.open(io.BytesIO(await image.read())).convert("RGB"), dtype=np.float32) / 255.0
        mask_image = Image.open(io.BytesIO(await mask.read())).convert("L")
        if mask_image.size != (source.shape[1], source.shape[0]):
            mask_image = mask_image.resize((source.shape[1], source.shape[0]), Image.Resampling.NEAREST)
        mask_array = np.asarray(mask_image) > 127
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image or mask: {exc}") from exc

    if not mask_array.any():
        raise HTTPException(status_code=400, detail="The mask is empty")

    output_height, output_width = source.shape[:2]
    height, width = output_height, output_width
    if height > 512:
        scale = 512 / height
        processing_width = max(1, round(width * scale))
        source_image = Image.fromarray(np.clip(source * 255, 0, 255).astype(np.uint8))
        source = np.asarray(
            source_image.resize((processing_width, 512), Image.Resampling.LANCZOS),
            dtype=np.float32,
        ) / 255.0
        mask_image = Image.fromarray(mask_array.astype(np.uint8) * 255)
        mask_array = np.asarray(
            mask_image.resize((processing_width, 512), Image.Resampling.NEAREST),
            dtype=np.uint8,
        ) > 127

    started = time.perf_counter()
    result = inpaint(source, mask_array, method)
    elapsed_ms = round((time.perf_counter() - started) * 1000)

    result_image = Image.fromarray(np.clip(result * 255, 0, 255).astype(np.uint8))
    if result_image.size != (output_width, output_height):
        result_image = result_image.resize((output_width, output_height), Image.Resampling.LANCZOS)

    output = io.BytesIO()
    result_image.save(output, format="PNG")
    return Response(
        content=output.getvalue(),
        media_type="image/png",
        headers={
            "X-Inpaint-Method": method,
            "X-Processing-Ms": str(elapsed_ms),
            "Cache-Control": "no-store",
        },
    )
