import os

BACKEND_URL = (
    os.getenv("BACKEND_URL")
    or os.getenv("API_BASE_URL")
    or "http://127.0.0.1:8000"
).rstrip("/")

REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "180"))
BOT_NAME = os.getenv("BOT_NAME", "Altron")
