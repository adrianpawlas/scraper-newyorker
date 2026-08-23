import json
import logging

from supabase import create_client

from config import BATCH_SIZE, SOURCE, SUPABASE_KEY, SUPABASE_URL

log = logging.getLogger(__name__)

_upsert_url = f"{SUPABASE_URL}/rest/v1/products"
_headers = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
    "Prefer": "resolution=merge-duplicates",
}


def _get_client():
    return create_client(SUPABASE_URL, SUPABASE_KEY)


async def fetch_existing_products() -> dict[str, dict]:
    client = _get_client()
    result = (
        client.table("products")
        .select(
            "id,source,product_url,title,description,price,sale,category,gender,"
            "image_url,back_image_url,additional_images,metadata,affiliate_url,"
            "back_image_embedding,info_embedding,image_embedding"
        )
        .eq("source", SOURCE)
        .execute()
    )
    existing = {}
    for row in result.data:
        key = (row["source"], row["product_url"])
        existing[key] = row
    log.info("Fetched %d existing products from DB", len(existing))
    return existing


def _changed(product: dict, existing: dict) -> bool:
    fields = [
        "title", "description", "price", "sale", "category", "gender",
        "image_url", "back_image_url", "additional_images", "metadata",
        "affiliate_url", "size", "country", "tags", "other",
    ]
    for f in fields:
        if str(product.get(f, "")) != str(existing.get(f, "")):
            return True
    return False


def _needs_image_embed(product: dict, existing: dict) -> bool:
    if not existing.get("image_embedding"):
        return True
    return product.get("image_url") != existing.get("image_url")


def _needs_back_embed(product: dict, existing: dict) -> bool:
    new_back = product.get("back_image_url")
    old_back = existing.get("back_image_url")
    if not new_back and not old_back:
        return False
    if new_back and not old_back:
        return True
    if not new_back and old_back:
        return True
    return new_back != old_back


def _needs_info_embed(product: dict, existing: dict) -> bool:
    if not existing.get("info_embedding"):
        return True
    text_fields = ["title", "description", "category", "gender", "price", "sale", "metadata"]
    for f in text_fields:
        if str(product.get(f, "")) != str(existing.get(f, "")):
            return True
    return False


async def upsert_batch(products: list[dict], existing: dict[str, dict]) -> dict:
    stats = {
        "new": 0, "updated": 0, "unchanged": 0,
        "front_embeds": 0, "back_embeds": 0, "info_embeds": 0,
        "errors": 0,
    }
    to_upsert = []
    for p in products:
        key = (p["source"], p["product_url"])
        if key in existing:
            ex = existing[key]
            if not _changed(p, ex):
                stats["unchanged"] += 1
                continue
            stats["updated"] += 1
            _prepare_row(p, ex, stats)
        else:
            stats["new"] += 1
            _prepare_row(p, None, stats)
        to_upsert.append(p)

    for i in range(0, len(to_upsert), BATCH_SIZE):
        batch = to_upsert[i : i + BATCH_SIZE]
        for attempt in range(3):
            try:
                client = _get_client()
                client.table("products").upsert(batch).execute()
                log.info("Upserted batch %d-%d", i, i + len(batch))
                break
            except Exception as e:
                log.error("Upsert batch failed (attempt %d): %s", attempt + 1, e)
                if attempt == 2:
                    stats["errors"] += len(batch)
                    _log_failed([p["id"] for p in batch])

    return stats


def _prepare_row(product: dict, existing: dict | None, stats: dict):
    if existing:
        if _needs_image_embed(product, existing):
            stats["front_embeds"] += 1
        else:
            product["image_embedding"] = existing.get("image_embedding")

        if _needs_back_embed(product, existing):
            stats["back_embeds"] += 1
        else:
            product["back_image_embedding"] = existing.get("back_image_embedding")

        if _needs_info_embed(product, existing):
            stats["info_embeds"] += 1
        else:
            product["info_embedding"] = existing.get("info_embedding")
    else:
        stats["front_embeds"] += 1
        if product.get("back_image_url"):
            stats["back_embeds"] += 1
        stats["info_embeds"] += 1


def _log_failed(ids: list[str]):
    import os
    from config import LOG_DIR
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "failed_products.log"), "a") as f:
        for pid in ids:
            f.write(f"{pid}\n")


async def handle_stale_products(seen_urls: set[str]) -> int:
    client = _get_client()
    result = (
        client.table("products")
        .select("id,product_url,metadata")
        .eq("source", SOURCE)
        .execute()
    )
    deleted = 0
    for row in result.data:
        if row["product_url"] not in seen_urls:
            meta = {}
            try:
                meta = json.loads(row.get("metadata") or "{}")
            except (json.JSONDecodeError, TypeError):
                pass
            miss = meta.get("scrape_miss_count", 0) + 1
            if miss >= 2:
                client.table("products").delete().eq("id", row["id"]).execute()
                deleted += 1
                log.info("Deleted stale product: %s", row["product_url"])
            else:
                meta["scrape_miss_count"] = miss
                client.table("products").update({"metadata": json.dumps(meta)}).eq(
                    "id", row["id"]
                ).execute()
    log.info("Stale cleanup: %d deleted", deleted)
    return deleted


async def reset_miss_counts(seen_urls: set[str]):
    client = _get_client()
    result = (
        client.table("products")
        .select("id,product_url,metadata")
        .eq("source", SOURCE)
        .execute()
    )
    for row in result.data:
        if row["product_url"] in seen_urls:
            meta = {}
            try:
                meta = json.loads(row.get("metadata") or "{}")
            except (json.JSONDecodeError, TypeError):
                pass
            if meta.get("scrape_miss_count", 0) > 0:
                meta["scrape_miss_count"] = 0
                client.table("products").update({"metadata": json.dumps(meta)}).eq(
                    "id", row["id"]
                ).execute()
