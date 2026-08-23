import os
from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]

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

LOG_DIR = "logs"
