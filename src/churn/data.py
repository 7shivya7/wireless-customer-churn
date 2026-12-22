"""Download, check and clean the Cell2Cell file."""

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

URL = (
    "https://raw.githubusercontent.com/carlconste/cell2cell/"
    "feb0837046e2fb083596670164fae5369b30e24e/cell2cell.csv"
)
SHA256 = "92770e61ca8f4921de0139d9bb70e22b7dbc07220334c23f26f6699e7e6482bf"
DATA_PATH = Path("data/cell2cell.csv")

ID, TARGET, SAMPLE_FLAG = "customer", "churn", "calibrat"
NOT_FEATURES = [ID, TARGET, SAMPLE_FLAG, "churndep"]


@dataclass(frozen=True)
class ChurnData:
    """`train` was built to be half churners. `holdout` keeps the real rate of about 2%."""

    train: pd.DataFrame
    holdout: pd.DataFrame

    @property
    def features(self) -> list[str]:
        return [c for c in self.train.columns if c not in NOT_FEATURES]


def download(path: Path = DATA_PATH) -> Path:
    """Fetch the file once, and refuse any version other than the one this was built on."""
    if path.exists():
        return path
    with urllib.request.urlopen(URL, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("Downloaded file does not match the expected checksum")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    if raw[ID].duplicated().any():
        raise ValueError("Customer IDs should be unique")
    ages = raw[["age1", "age2"]]
    return raw.assign(**ages.mask(ages == 0))  # 0 means the age is unknown


def load(path: Path = DATA_PATH) -> ChurnData:
    df = clean(pd.read_csv(download(path)))
    in_train = df[SAMPLE_FLAG] == 1
    return ChurnData(
        train=df[in_train].reset_index(drop=True),
        holdout=df[~in_train].reset_index(drop=True),
    )
