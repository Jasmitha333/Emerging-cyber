import csv
import gzip
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.logging_config import get_logger

logger = get_logger(__name__)


def _open_text_file(path: Path):
    """Open a plain-text or gzip-compressed Zeek log."""
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _parse_json_lines(path: Path) -> pd.DataFrame:
    """Read a newline-delimited JSON Zeek log."""
    records: list[dict[str, Any]] = []

    with _open_text_file(path) as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object in {path} at line {line_number}."
                )

            records.append(record)

    if not records:
        raise ValueError(f"No records found in JSON log: {path}")

    return pd.DataFrame.from_records(records)


def _convert_zeek_value(value: str, zeek_type: str) -> Any:
    """Convert common Zeek TSV field types into Python values."""
    if value in {"-", "(empty)"}:
        return None

    try:
        if zeek_type == "bool":
            if value == "T":
                return True
            if value == "F":
                return False
            return value

        if zeek_type in {"count", "port"}:
            return int(value)

        if zeek_type == "int":
            return int(value)

        if zeek_type in {"double", "time", "interval"}:
            return float(value)

    except ValueError:
        return value

    return value


def _parse_zeek_tsv(path: Path, first_line: str) -> pd.DataFrame:
    """Read a standard Zeek TSV log with #fields and #types headers."""
    separator = "\t"
    fields: list[str] | None = None
    types: list[str] = []

    with _open_text_file(path) as file:
        for line in file:
            line = line.rstrip("\r\n")

            if line.startswith("#separator"):
                encoded_separator = line[len("#separator"):].strip()
                separator = bytes(
                    encoded_separator, "utf-8"
                ).decode("unicode_escape")

            elif line.startswith("#fields"):
                fields = line[len("#fields"):].strip().split(separator)

            elif line.startswith("#types"):
                types = line[len("#types"):].strip().split(separator)

            elif line.startswith("#"):
                continue

            elif line:
                if fields is None:
                    raise ValueError(
                        f"Missing #fields header in Zeek TSV file: {path}"
                    )

                values = next(csv.reader([line], delimiter=separator))

                if len(values) != len(fields):
                    raise ValueError(
                        f"Column count mismatch in {path}: "
                        f"expected {len(fields)}, received {len(values)}."
                    )

                if types and len(types) != len(fields):
                    raise ValueError(
                        f"Field/type count mismatch in Zeek TSV file: {path}"
                    )

                record = {}
                for index, field_name in enumerate(fields):
                    field_type = types[index] if types else "string"
                    record[field_name] = _convert_zeek_value(
                        values[index], field_type
                    )

                yield_record = record
                if "records" not in locals():
                    records = []
                records.append(yield_record)

    if "records" not in locals() or not records:
        raise ValueError(f"No records found in Zeek TSV log: {path}")

    return pd.DataFrame.from_records(records)


def read_zeek_log(file_path: str | Path) -> pd.DataFrame:
    """
    Read a Zeek connection log in JSONL or standard TSV format.

    Supports plain-text files and gzip-compressed files.
    Returns one pandas DataFrame containing the parsed records.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Zeek log file does not exist: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file, received a directory: {path}")

    with _open_text_file(path) as file:
        first_line = ""
        for line in file:
            if line.strip():
                first_line = line.strip()
                break

    if not first_line:
        raise ValueError(f"Zeek log file is empty: {path}")

    if first_line.startswith("{"):
        dataframe = _parse_json_lines(path)
        detected_format = "JSONL"
    elif first_line.startswith("#") or "\t" in first_line:
        dataframe = _parse_zeek_tsv(path, first_line)
        detected_format = "TSV"
    else:
        raise ValueError(
            f"Could not identify the Zeek log format: {path}"
        )

    logger.info(
        "Loaded %s records from %s (%s)",
        len(dataframe),
        path.name,
        detected_format,
    )

    return dataframe
