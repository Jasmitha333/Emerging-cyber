import gzip
import json

import pandas as pd
import pytest

from src.data_processing.zeek_reader import read_zeek_log


def test_read_jsonl_file(tmp_path):
    log_file = tmp_path / "sample.log"
    records = [
        {"ts": 1714348805.5, "proto": "tcp", "id.orig_p": 1234},
        {"ts": 1714348806.5, "proto": "udp", "id.orig_p": 5678},
    ]

    log_file.write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8",
    )

    dataframe = read_zeek_log(log_file)

    assert isinstance(dataframe, pd.DataFrame)
    assert len(dataframe) == 2
    assert dataframe.loc[0, "proto"] == "tcp"
    assert dataframe.loc[1, "id.orig_p"] == 5678


def test_read_gzip_jsonl_file(tmp_path):
    log_file = tmp_path / "sample.log.gz"

    records = [
        {"ts": 1714348805.5, "proto": "tcp"},
        {"ts": 1714348806.5, "proto": "udp"},
    ]

    with gzip.open(log_file, "wt", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    dataframe = read_zeek_log(log_file)

    assert len(dataframe) == 2
    assert dataframe["proto"].tolist() == ["tcp", "udp"]


def test_read_zeek_tsv_file(tmp_path):
    log_file = tmp_path / "sample.log"

    content = (
        "#separator \\x09\n"
        "#set_separator\t,\n"
        "#empty_field\t(empty)\n"
        "#unset_field\t-\n"
        "#path\tconn\n"
        "#open\t2024-04-29-00-00-00\n"
        "#fields\tts\tid.orig_p\tproto\tconn_state\n"
        "#types\ttime\tport\tenum\tstring\n"
        "1714348805.5\t1234\ttcp\tSF\n"
        "1714348806.5\t5678\tudp\t-\n"
        "#close\t2024-04-29-01-00-00\n"
    )

    log_file.write_text(content, encoding="utf-8")

    dataframe = read_zeek_log(log_file)

    assert len(dataframe) == 2
    assert dataframe.loc[0, "id.orig_p"] == 1234
    assert dataframe.loc[0, "ts"] == 1714348805.5
    assert pd.isna(dataframe.loc[1, "conn_state"])


def test_missing_file_raises_error(tmp_path):
    missing_file = tmp_path / "does_not_exist.log"

    with pytest.raises(FileNotFoundError):
        read_zeek_log(missing_file)


def test_invalid_json_raises_error(tmp_path):
    log_file = tmp_path / "invalid.log"
    log_file.write_text('{"ts": 123}\nnot-valid-json\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        read_zeek_log(log_file)


def test_empty_file_raises_error(tmp_path):
    log_file = tmp_path / "empty.log"
    log_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        read_zeek_log(log_file)

