"""Loaders for public datasets used in the example notebooks."""

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

UCI_STUDENT_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"


def _find_csv_in_zip(zip_bytes: bytes, filename: str) -> bytes:
    """Return the bytes of ``filename`` from a zip, searching nested zips too.

    The UCI download is a zip that contains another zip (student.zip), so this
    looks one level deeper if the file is not found at the top level.
    """
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            if Path(name).name == filename:
                return zf.read(name)
        for name in zf.namelist():
            if name.endswith(".zip") and not Path(name).name.startswith("."):
                try:
                    return _find_csv_in_zip(zf.read(name), filename)
                except FileNotFoundError:
                    continue
    raise FileNotFoundError(f"{filename} not found in the zip archive")


def _from_local_zip(data_dir: Path, filename: str):
    """Return ``filename`` from the first zip in ``data_dir`` that contains it, or None."""
    for zip_path in sorted(data_dir.glob("*.zip")):
        try:
            return _find_csv_in_zip(zip_path.read_bytes(), filename)
        except (FileNotFoundError, zipfile.BadZipFile):
            continue
    return None


def load_uci_student_performance(subject: str = "por", data_dir="data") -> pd.DataFrame:
    """Load the UCI Student Performance dataset (Cortez & Silva, 2008).

    Parameters
    ----------
    subject : "por" (Portuguese, 649 students) or "mat" (Math, 395 students)
    data_dir : folder where the CSV is cached. If a copy of the UCI zip is in this
        folder (the repository includes one), the CSV is extracted from it;
        otherwise it is downloaded from UCI.

    Source: https://archive.ics.uci.edu/dataset/320/student+performance
    License: CC BY 4.0. DOI: 10.24432/C5TG7T
    """
    if subject not in ("por", "mat"):
        raise ValueError("subject must be 'por' or 'mat'")

    filename = f"student-{subject}.csv"
    path = Path(data_dir) / filename

    if not path.exists():
        csv_bytes = _from_local_zip(Path(data_dir), filename)
        if csv_bytes is None:
            with urllib.request.urlopen(UCI_STUDENT_URL, timeout=60) as response:
                csv_bytes = _find_csv_in_zip(response.read(), filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(csv_bytes)

    return pd.read_csv(path, sep=";")
