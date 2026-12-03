import io
import zipfile

import pytest

from src.data_loading import _find_csv_in_zip, load_uci_student_performance

CSV = b'school;G3\n"GP";10\n"MS";12\n'


def _zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_finds_csv_at_top_level():
    assert _find_csv_in_zip(_zip({"student-por.csv": CSV}), "student-por.csv") == CSV


def test_finds_csv_inside_nested_zip():
    inner = _zip({"student-por.csv": CSV})
    outer = _zip({"student.zip": inner, ".student.zip_old": b"ignore"})
    assert _find_csv_in_zip(outer, "student-por.csv") == CSV


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        _find_csv_in_zip(_zip({"other.csv": CSV}), "student-por.csv")


def test_reads_cached_file_without_download(tmp_path):
    (tmp_path / "student-mat.csv").write_bytes(CSV)
    df = load_uci_student_performance("mat", data_dir=tmp_path)
    assert list(df.columns) == ["school", "G3"]
    assert len(df) == 2


def test_rejects_unknown_subject():
    with pytest.raises(ValueError):
        load_uci_student_performance("bio")


def test_uses_local_zip_without_network(tmp_path, monkeypatch):
    inner = _zip({"student-por.csv": CSV})
    (tmp_path / "student_performance.zip").write_bytes(_zip({"student.zip": inner}))

    def no_network(*args, **kwargs):
        raise AssertionError("should not download when a local zip exists")

    monkeypatch.setattr("urllib.request.urlopen", no_network)
    df = load_uci_student_performance("por", data_dir=tmp_path)
    assert len(df) == 2
    assert (tmp_path / "student-por.csv").exists()
