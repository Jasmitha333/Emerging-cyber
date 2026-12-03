from pathlib import Path

from src.config import (
    PROJECT_ROOT,
    RAW_DATA_DIR,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    RANDOM_STATE,
)
from src.logging_config import get_logger


def test_project_root_exists():
    assert PROJECT_ROOT.exists()
    assert PROJECT_ROOT.is_dir()


def test_required_directories_exist():
    directories = [
        RAW_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
    ]

    for directory in directories:
        assert directory.exists()
        assert directory.is_dir()


def test_random_state_is_integer():
    assert isinstance(RANDOM_STATE, int)


def test_logger_can_be_created():
    logger = get_logger("test.foundation")
    assert logger.name == "test.foundation"
    assert logger.handlers
