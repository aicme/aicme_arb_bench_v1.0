from pathlib import Path

import pytest

from aicme_arb_bench import room


@pytest.fixture
def index(tmp_path: Path) -> Path:
    record = tmp_path / "record"
    (record / "2014-06-30_memorial").mkdir(parents=True)
    (record / "2014-06-30_memorial" / "memorial.txt").write_text(
        "Memorial of the Claimant\n\nThe promise utility doctrine changed Canadian patent law after 2005."
    )
    (record / "2015-01-27_counter-memorial").mkdir()
    (record / "2015-01-27_counter-memorial" / "counter.txt").write_text(
        "Counter-Memorial of the Respondent\n\nThe law of utility evolved incrementally; nothing changed abruptly."
    )
    out = tmp_path / "room.sqlite"
    room.build_index(record, out, log=lambda _: None)
    return out


def test_list(index: Path) -> None:
    listing = room.list_documents(room.connect(index))
    assert "2014-06-30_memorial/memorial.txt" in listing
    assert room.list_documents(room.connect(index), "2015").count("\n") == 0


def test_search_full_text_and_regex(index: Path) -> None:
    db = room.connect(index)
    assert "2014-06-30_memorial/memorial.txt @ 0" in room.search_documents(db, '"promise utility"')
    assert "counter.txt" in room.search_documents(db, r"evolv\w+", regex=True)
    assert room.search_documents(db, "arbitrage") == "No matches."


def test_read_with_offset(index: Path) -> None:
    db = room.connect(index)
    text = room.read_document(db, "2014-06-30_memorial/memorial.txt", offset=0, max_chars=10)
    assert text.splitlines()[1] == "Memorial o"
    assert "continue with offset=10" in text
    with pytest.raises(room.NotFound):
        room.read_document(db, "missing.txt")


def test_fts_query() -> None:
    assert room.to_fts_query('"merger agreement" OR 8,162,903 NOT') == '"merger agreement" OR "8 162 903"'
