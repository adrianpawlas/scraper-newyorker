import hashlib
import json
import logging
import re
from typing import Any

import httpx

from config import (
    API_BASE,
    COUNTRY,
    GENDERS,
    IMAGE_BASE,
    QUERY_LIMIT,
)

log = logging.getLogger(__name__)

URL_RE = re.compile(r"back|rear|_B\.|BACK", re.IGNORECASE)


def _md5(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def build_product_id(source: str, product_url: str) -> str:
    return _md5(f"{source}:{product_url}")


def build_product_url(product_id: str) -> str:
    return f"https://www.newyorker.de/{COUNTRY}/products/detail/{product_id}"


def build_image_url(key: str) -> str:
    return f"{IMAGE_BASE}/image/public/{key}"


def classify_image(angle: str, img_type: str, key: str) -> str:
    if angle == "BACK" or (img_type == "CUTOUT" and URL_RE.search(key)):
        return "back"
    if angle == "FRONT" and img_type == "CUTOUT":
        return "front_cutout"
    if angle == "FRONT":
        return "front_outfit"
    if angle == "KEY_VISUAL":
        return "front_outfit"
    return "other"


def parse_size_list(sizes: list[dict]) -> str:
    return ", ".join(s.get("size_name", s.get("size_value", "")) for s in sizes if s)


def parse_components(components: list[dict]) -> str:
    parts = []
    for comp in components:
        label = comp.get("id", "")
        mats = []
        for m in comp.get("materials", []):
            mid = m.get("id", "")
            val = m.get("value", 0)
            mats.append(f"{val}% {mid}")
        if mats:
            parts.append(f"{label}: {', '.join(mats)}")
    return "; ".join(parts)


def parse_descriptions(descriptions: list[dict], prefer_lang: str = "EN") -> str:
    for d in descriptions:
        if d.get("language") == prefer_lang:
            return d.get("description", "")
    for d in descriptions:
        if d.get("language") == "DE":
            return d.get("description", "")
    return ""


def parse_category_name(maintenance_group: str) -> str:
    if not maintenance_group:
        return ""
    cleaned = maintenance_group.strip()
    cleaned = re.sub(r"\s*&\s*", ", ", cleaned)
    cleaned = re.sub(r"\s+-\s+", ", ", cleaned)
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    seen = set()
    unique = []
    for p in parts:
        if p.lower() not in seen:
            seen.add(p.lower())
            unique.append(p)
    return ", ".join(unique)


def format_price(price_val: Any, currency: str) -> str | None:
    if price_val is None or currency is None:
        return None
    return f"{price_val:.2f}{currency}"


def parse_variant(variant: dict, product_id: str) -> dict:
    images = variant.get("images", [])

    front_img = None
    back_img = None
    additional_image_keys = []

    for img in sorted(images, key=lambda x: x.get("position", 99)):
        cls = classify_image(img.get("angle", ""), img.get("type", ""), img.get("key", ""))
        if cls == "front_cutout":
            front_img = img
        elif cls == "front_outfit" and front_img is None:
            front_img = img
        elif cls == "back":
            back_img = img
        elif cls == "other":
            additional_image_keys.append(img.get("key", ""))

    if front_img is None and images:
        front_img = images[0]

    image_url = build_image_url(front_img["key"]) if front_img else None
    back_image_url = build_image_url(back_img["key"]) if back_img else None

    additional_urls = []
    for key in additional_image_keys:
        additional_urls.append(build_image_url(key))
    if back_image_url:
        additional_urls.append(back_image_url)

    sizes = parse_size_list(variant.get("sizes", []))
    components = parse_components(variant.get("components", []))
    color_name = variant.get("color_name", "") or variant.get("pantone_color_name", "")

    currency = variant.get("currency", "EUR")
    original_price = variant.get("original_price")
    current_price = variant.get("current_price")
    on_sale = variant.get("sale", False)

    price_str = format_price(original_price, currency)
    sale_str = None
    if on_sale and current_price is not None and current_price != original_price:
        sale_str = format_price(current_price, currency)

    metadata = {
        "sku": product_id,
        "variant_id": variant.get("id"),
        "color_name": color_name,
        "pantone_color": variant.get("pantone_color_name", ""),
        "basic_color": variant.get("basic_color", ""),
        "color_group": variant.get("color_group", ""),
        "new_in": variant.get("new_in", False),
        "coming_soon": variant.get("coming_soon", False),
        "highlight": variant.get("highlight", False),
        "fabrication_country": variant.get("fabrication_country", ""),
        "enhancement_country": variant.get("enhancement_country", ""),
        "assembling_country": variant.get("assembling_country", ""),
        "material_composition": components,
        "recycled_material": variant.get("contains_recycled_material", False),
        "high_microplastic": variant.get("contains_high_microplastic", False),
    }

    return {
        "image_url": image_url,
        "back_image_url": back_image_url,
        "additional_images": " , ".join(additional_urls) if additional_urls else None,
        "size": sizes,
        "price": price_str,
        "sale": sale_str,
        "metadata": metadata,
    }


def parse_product(raw: dict, gender: str) -> dict:
    product_id = raw.get("id", "")
    product_url = build_product_url(product_id)
    source = "scraper-newyorker"

    variant = raw.get("variants", [{}])[0] if raw.get("variants") else {}
    parsed = parse_variant(variant, product_id)

    description = parse_descriptions(raw.get("descriptions", []))
    category = parse_category_name(raw.get("maintenance_group", ""))

    title = f"{raw.get('brand', '')} - {category}"
    if parsed.get("size"):
        title = f"{title} ({parsed['size']})"

    return {
        "id": build_product_id(source, product_url),
        "source": source,
        "product_url": product_url,
        "affiliate_url": None,
        "image_url": parsed["image_url"],
        "compressed_image_url": None,
        "back_image_url": parsed["back_image_url"],
        "brand": "NewYorker",
        "title": title,
        "description": description,
        "category": category,
        "gender": gender,
        "price": parsed["price"],
        "sale": parsed["sale"],
        "metadata": json.dumps(parsed["metadata"], ensure_ascii=False),
        "size": parsed["size"],
        "second_hand": False,
        "country": COUNTRY.upper(),
        "tags": None,
        "additional_images": parsed["additional_images"],
        "other": raw.get("brand", ""),
    }


async def fetch_product_page(
    client: httpx.AsyncClient, gender: str, offset: int
) -> tuple[int, list[dict]]:
    params = {
        "filters[country]": COUNTRY,
        "filters[gender]": gender,
        "limit": QUERY_LIMIT,
        "offset": offset,
    }
    resp = await client.get(f"{API_BASE}/query", params=params)
    resp.raise_for_status()
    data = resp.json()
    return data.get("totalCount", 0), data.get("items", [])


async def scrape_all_products() -> list[dict]:
    all_products = []
    async with httpx.AsyncClient(
        timeout=30.0,
        follow_redirects=True,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            "Accept": "application/json",
            "Referer": "https://www.newyorker.de/",
        },
    ) as client:
        for gender in GENDERS:
            offset = 0
            total = None
            log.info("Scraping gender=%s", gender)
            while True:
                try:
                    t, items = await fetch_product_page(client, gender, offset)
                except Exception as e:
                    log.error("Failed to fetch offset=%d gender=%s: %s", offset, gender, e)
                    break
                if total is None:
                    total = t
                    log.info("Total products for %s: %d", gender, total)
                for item in items:
                    try:
                        parsed = parse_product(item, gender)
                        all_products.append(parsed)
                    except Exception as e:
                        log.error("Failed to parse product %s: %s", item.get("id"), e)
                offset += QUERY_LIMIT
                if offset >= total or not items:
                    break
    log.info("Total scraped products: %d", len(all_products))
    return all_products
