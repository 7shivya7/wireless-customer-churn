"""Download, check and clean the Cell2Cell file."""

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

URL = (
    "https://raw.githubusercontent.com/carlconste/cell2cell/"
    "feb0837046e2fb083596670164fae5369b30e24e/cell2cell.csv"
)
SHA256 = "92770e61ca8f4921de0139d9bb70e22b7dbc07220334c23f26f6699e7e6482bf"
PATH = Path("data/cell2cell.csv")
NOT_FEATURES = ["customer", "churn", "calibrat", "churndep"]


def download() -> None:
    """Fetch the file, and refuse any version other than the one this was built on."""
    with urllib.request.urlopen(URL, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("Downloaded file does not match the expected checksum")
    PATH.parent.mkdir(exist_ok=True)
    PATH.write_bytes(content)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The training half was built to be 50% churners. The holdout keeps the real 2%."""
    if not PATH.exists():
        download()
    df = pd.read_csv(PATH)
    ages = df[["age1", "age2"]]
    df[["age1", "age2"]] = ages.mask(ages == 0)  # 0 means the age is unknown
    in_training = df["calibrat"] == 1
    return df[in_training].reset_index(drop=True), df[~in_training].reset_index(drop=True)
