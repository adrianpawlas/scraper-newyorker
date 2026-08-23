import asyncio
import json
import logging
import os
import sys
import time

from config import LOG_DIR, SOURCE
from embeddings import (
    build_info_text,
    download_image,
    embed_image,
    embed_text,
)
from parser import scrape_all_products
from supabase_client import (
    fetch_existing_products,
    handle_stale_products,
    reset_miss_counts,
    upsert_batch,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(LOG_DIR, "scraper.log"), mode="a"),
    ],
)
log = logging.getLogger("newyorker_scraper")


async def process_embeddings(products: list[dict], stats: dict):
    for p in products:
        if p.get("image_embedding"):
            continue

        img_bytes = await download_image(p.get("image_url"))
        if img_bytes:
            vec = await embed_image(img_bytes)
            if vec:
                p["image_embedding"] = vec
        else:
            log.warning("No image for %s", p["product_url"])

        if p.get("back_image_url") and not p.get("back_image_embedding"):
            back_bytes = await download_image(p["back_image_url"])
            if back_bytes:
                bvec = await embed_image(back_bytes)
                if bvec:
                    p["back_image_embedding"] = bvec

        info_text = build_info_text(p)
        if info_text and not p.get("info_embedding"):
            tvec = await embed_text(info_text)
            if tvec:
                p["info_embedding"] = tvec


async def run():
    os.makedirs(LOG_DIR, exist_ok=True)
    start = time.time()
    log.info("=== NewYorker Scraper Started ===")

    products = await scrape_all_products()
    if not products:
        log.error("No products scraped, aborting")
        return

    existing = await fetch_existing_products()
    seen_urls = set()
    for p in products:
        seen_urls.add(p["product_url"])

    stats = {"new": 0, "updated": 0, "unchanged": 0,
             "front_embeds": 0, "back_embeds": 0, "info_embeds": 0, "errors": 0}

    needs_embed = [p for p in products if p.get("image_embedding") is None
                   or p.get("info_embedding") is None]
    log.info("Products needing embeddings: %d / %d", len(needs_embed), len(products))

    embed_stats = await process_embeddings(products, stats)

    upsert_stats = await upsert_batch(products, existing)
    stats.update(upsert_stats)

    stale_deleted = await handle_stale_products(seen_urls)
    await reset_miss_counts(seen_urls)

    elapsed = time.time() - start
    log.info("=== RUN SUMMARY ===")
    log.info("New products added: %d", stats.get("new", 0))
    log.info("Products updated: %d", stats.get("updated", 0))
    log.info("Products unchanged (skipped): %d", stats.get("unchanged", 0))
    log.info("Front embeddings generated: %d", stats.get("front_embeds", 0))
    log.info("Back embeddings generated: %d", stats.get("back_embeds", 0))
    log.info("Text embeddings generated: %d", stats.get("info_embeds", 0))
    log.info("Stale products deleted: %d", stale_deleted)
    log.info("Errors / failures: %d", stats.get("errors", 0))
    log.info("Elapsed: %.1fs", elapsed)


if __name__ == "__main__":
    asyncio.run(run())
