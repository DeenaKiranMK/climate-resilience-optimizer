from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from cro.config import get_settings


@dataclass(frozen=True)
class ClimateDataset:
    assets: pd.DataFrame
    hazards: pd.DataFrame
    dependencies: pd.DataFrame
    policies: pd.DataFrame
    socioeconomics: pd.DataFrame
    events: pd.DataFrame


def _read_csv(data_dir: Path, name: str) -> pd.DataFrame:
    path = data_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Missing sample data file: {path}")
    return pd.read_csv(path)


def load_sample_dataset(data_dir: Path | None = None) -> ClimateDataset:
    base = data_dir or get_settings().data_dir
    return ClimateDataset(
        assets=_read_csv(base, "assets.csv"),
        hazards=_read_csv(base, "hazards.csv"),
        dependencies=_read_csv(base, "dependencies.csv"),
        policies=_read_csv(base, "policies.csv"),
        socioeconomics=_read_csv(base, "socioeconomics.csv"),
        events=_read_csv(base, "events.csv"),
    )

