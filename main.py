import logging
import os
import sys
import time

from config import LOG_DIR
from embeddings import (
    build_info_text,
    get_image_embedding,
    get_text_embedding,
)
from parser import scrape_all_products
from supabase_client import (
    fetch_existing_products,
    handle_stale_products,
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

EMBEDDING_DELAY = 0.5


def process_embeddings(products: list[dict], existing: dict):
    for p in products:
        key = (p["source"], p["product_url"])
        ex = existing.get(key)

        needs_front = ex is None or ex.get("image_url") != p.get("image_url")
        needs_back = False
        if p.get("back_image_url"):
            needs_back = ex is None or ex.get("back_image_url") != p.get("back_image_url")
        needs_info = ex is None or not ex.get("info_embedding")

        if needs_front:
            time.sleep(EMBEDDING_DELAY)
            vec = get_image_embedding(p.get("image_url"))
            if vec:
                p["image_embedding"] = vec
            else:
                log.warning("No image embedding for %s", p["product_url"])

        if needs_back and p.get("back_image_url"):
            time.sleep(EMBEDDING_DELAY)
            bvec = get_image_embedding(p["back_image_url"])
            if bvec:
                p["back_image_embedding"] = bvec

        if needs_info:
            time.sleep(EMBEDDING_DELAY)
            info_text = build_info_text(p)
            tvec = get_text_embedding(info_text)
            if tvec:
                p["info_embedding"] = tvec

        if ex and not needs_front:
            p["image_embedding"] = ex.get("image_embedding")
        if ex and not needs_back:
            p["back_image_embedding"] = ex.get("back_image_embedding")
        if ex and not needs_info:
            p["info_embedding"] = ex.get("info_embedding")


def run():
    os.makedirs(LOG_DIR, exist_ok=True)
    start = time.time()
    log.info("=== NewYorker Scraper Started ===")

    products = scrape_all_products()
    if not products:
        log.error("No products scraped, aborting")
        return

    existing = fetch_existing_products()
    seen_urls = set()
    for p in products:
        seen_urls.add(p["product_url"])

    stats = {"new": 0, "updated": 0, "unchanged": 0,
             "front_embeds": 0, "back_embeds": 0, "info_embeds": 0, "errors": 0}

    process_embeddings(products, existing)

    upsert_stats = upsert_batch(products, existing)
    stats.update(upsert_stats)

    stale_deleted = handle_stale_products(seen_urls)

    stats["front_embeds"] = sum(1 for p in products if p.get("image_embedding"))
    stats["back_embeds"] = sum(1 for p in products if p.get("back_image_embedding"))
    stats["info_embeds"] = sum(1 for p in products if p.get("info_embedding"))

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
    run()
