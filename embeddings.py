import base64
import io
import json
import logging
import math
import time

import httpx
from PIL import Image

from config import HF_API_TOKEN, HF_SIGLIP_URL, HF_GEMINI_URL

log = logging.getLogger(__name__)

EMBEDDING_DIM = 768
IMAGE_DELAY = 0.5
TEXT_DELAY = 0.5


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return vec
    return [v / norm for v in vec]


def _prepare_image(image_bytes: bytes) -> bytes:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    max_side = max(w, h)
    if max_side > 1280:
        scale = 1280 / max_side
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


async def _hf_request(payload: dict, url: str, delay: float) -> list[float]:
    if not HF_API_TOKEN:
        log.warning("No HF_API_TOKEN set — skipping embedding")
        return []
    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    for attempt in range(3):
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                resp = await client.post(url, json=payload, headers=headers)
                if resp.status_code == 503:
                    model_info = resp.json()
                    wait = model_info.get("estimated_time", 30)
                    log.info("Model loading, waiting %.0fs", wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                data = resp.json()
                time.sleep(delay)
                if isinstance(data, list) and len(data) > 0:
                    vec = data
                    if isinstance(vec[0], list):
                        vec = vec[0]
                    if len(vec) == EMBEDDING_DIM:
                        return _l2_normalize(vec)
                    log.warning("Unexpected embedding dim: %d", len(vec))
                    return []
                return []
        except Exception as e:
            log.error("HF request attempt %d failed: %s", attempt + 1, e)
            time.sleep(2 ** attempt)
    return []


async def embed_image(image_bytes: bytes) -> list[float]:
    processed = _prepare_image(image_bytes)
    b64 = base64.b64encode(processed).decode()
    payload = {
        "inputs": f"data:image/jpeg;base64,{b64}",
        "options": {"wait_for_model": True},
    }
    return await _hf_request(payload, HF_SIGLIP_URL, IMAGE_DELAY)


async def embed_text(text: str) -> list[float]:
    if not text.strip():
        return []
    payload = {
        "inputs": text[:8000],
        "options": {"wait_for_model": True},
    }
    return await _hf_request(payload, HF_GEMINI_URL, TEXT_DELAY)


async def download_image(url: str) -> bytes | None:
    if not url:
        return None
    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.content
    except Exception as e:
        log.error("Failed to download image %s: %s", url, e)
        return None


def build_info_text(product: dict) -> str:
    parts = []
    parts.append(f"Brand: {product.get('brand', 'NewYorker')}")
    if product.get("title"):
        parts.append(f"Title: {product['title']}")
    if product.get("description"):
        parts.append(f"Description: {product['description']}")
    if product.get("category"):
        parts.append(f"Category: {product['category']}")
    if product.get("gender"):
        parts.append(f"Gender: {product['gender']}")
    if product.get("price"):
        parts.append(f"Price: {product['price']}")
    if product.get("sale"):
        parts.append(f"Sale: {product['sale']}")
    meta_str = product.get("metadata", "{}")
    try:
        meta = json.loads(meta_str) if isinstance(meta_str, str) else meta_str
    except (json.JSONDecodeError, TypeError):
        meta = {}
    if meta.get("color_name"):
        parts.append(f"Color: {meta['color_name']}")
    if meta.get("material_composition"):
        parts.append(f"Material: {meta['material_composition']}")
    return " | ".join(parts)
