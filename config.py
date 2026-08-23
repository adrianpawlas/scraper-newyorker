import os
from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]
HF_API_TOKEN = os.environ.get("HF_API_TOKEN", "")

BRAND = "NewYorker"
SOURCE = "scraper-newyorker"
GENDER_COLUMN = "NewYorker"
SECOND_HAND = False

API_BASE = "https://api.newyorker.de/csp/products/public"
IMAGE_BASE = "https://api.newyorker.de/csp/images"
COUNTRY = "nl"
CATEGORY_URLS = [
    "https://www.newyorker.de/nl/products/?gender=FEMALE",
    "https://www.newyorker.de/nl/products/?gender=MALE",
]
GENDERS = ["FEMALE", "MALE"]
QUERY_LIMIT = 30
BATCH_SIZE = 50
SIGLIP_MODEL = "google/siglip-base-patch16-384"
GEMINI_MODEL = "models/text-embedding-004"
HF_SIGLIP_URL = "https://api-inference.huggingface.co/models/google/siglip-base-patch16-384"
HF_GEMINI_URL = "https://api-inference.huggingface.co/models/google/text-embedding-004"

LOG_DIR = "logs"
