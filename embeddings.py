import io
import logging
import math

import requests
import torch
from PIL import Image

try:
    from transformers import SiglipImageProcessorPil as SiglipImageProcessor
except ImportError:
    from transformers import SiglipImageProcessor
from transformers import SiglipModel, SiglipTokenizer

log = logging.getLogger(__name__)

MODEL_NAME = "google/siglip-base-patch16-384"
EMBEDDING_DIM = 768

_model = None
_image_processor = None
_tokenizer = None
_device = None


def _get_device():
    global _device
    if _device is None:
        _device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    return _device


def _load_model():
    global _model, _image_processor, _tokenizer
    if _model is None:
        log.info("Loading SigLIP model %s...", MODEL_NAME)
        _image_processor = SiglipImageProcessor.from_pretrained(MODEL_NAME)
        _tokenizer = SiglipTokenizer.from_pretrained(MODEL_NAME)
        _model = SiglipModel.from_pretrained(MODEL_NAME)
        _model.to(_get_device())
        _model.eval()
    return _model, _image_processor, _tokenizer


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm < 1e-10:
        return vec
    return [v / norm for v in vec]


def _prepare_image(image_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    max_side = max(w, h)
    if max_side > 1280:
        scale = 1280 / max_side
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return img


def download_image(url: str) -> Image.Image | None:
    if not url:
        return None
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Referer": "https://www.newyorker.de/",
    }
    try:
        resp = requests.get(url, timeout=15, headers=headers)
        resp.raise_for_status()
        return _prepare_image(resp.content)
    except Exception as e:
        log.warning("Failed to download image %s: %s", url, e)
        return None


def get_image_embedding(image_url: str) -> list[float] | None:
    image = download_image(image_url)
    if image is None:
        return None

    model, image_processor, _ = _load_model()
    device = _get_device()

    try:
        inputs = image_processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.get_image_features(**inputs)

        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            emb_tensor = outputs.pooler_output
        elif hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            emb_tensor = outputs.last_hidden_state[:, 0, :]
        else:
            emb_tensor = outputs

        embedding = emb_tensor.cpu().float().numpy().flatten().tolist()
        if len(embedding) != EMBEDDING_DIM:
            log.warning("Unexpected image embedding dim %d", len(embedding))
            return None
        return _l2_normalize(embedding)
    except Exception as e:
        log.warning("Failed to embed image: %s", e)
        return None


def get_text_embedding(text: str) -> list[float] | None:
    if not text or not text.strip():
        return None

    model, _, tokenizer = _load_model()
    device = _get_device()

    try:
        inputs = tokenizer(
            text=[text],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=64,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.get_text_features(**inputs)

        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            emb_tensor = outputs.pooler_output
        elif hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            emb_tensor = outputs.last_hidden_state[:, 0, :]
        else:
            emb_tensor = outputs

        embedding = emb_tensor.cpu().float().numpy().flatten().tolist()
        if len(embedding) != EMBEDDING_DIM:
            log.warning("Unexpected text embedding dim %d", len(embedding))
            return None
        return _l2_normalize(embedding)
    except Exception as e:
        log.warning("Failed to embed text: %s", e)
        return None


def build_info_text(product: dict) -> str:
    import json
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
