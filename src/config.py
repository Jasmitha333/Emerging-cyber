from pathlib import Path
import os
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"

RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

for directory in (
    RAW_DATA_DIR,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    KNOWLEDGE_BASE_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    VISUALIZATIONS_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)
