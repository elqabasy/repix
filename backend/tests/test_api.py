import io

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def image_bytes(color):
    output = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(output, format="PNG")
    return output.getvalue()


def test_health():
    assert client.get("/api/health").json() == {"status": "ok"}


def test_inpaint_returns_png():
    image = io.BytesIO(image_bytes((120, 130, 140)))
    mask = io.BytesIO(image_bytes((255, 255, 255)))
    response = client.post(
        "/api/inpaint",
        files={"image": ("image.png", image, "image/png"), "mask": ("mask.png", mask, "image/png")},
        data={"method": "tv"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG")
