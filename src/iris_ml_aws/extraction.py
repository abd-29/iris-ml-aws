import base64
from datetime import UTC, datetime
from io import BytesIO

import pandas as pd
import requests

from iris_ml_aws.config import FEATURES, OWNER, REPOSITORY, TARGET, TIMEOUT


def fetch_dataset(url):
    """get iris data"""
    response = requests.get(url, timeout=TIMEOUT)
    response.raise_for_status() 
    return response.json()


def decode_content(data):
    """decode base64 content"""
    return base64.b64decode(data["content"])


def extract_metadata(data):
    """Retourne les métadonnées du fichier."""
    return {
        "source": "GitHub API",
        "repository": f"{OWNER}/{REPOSITORY}",
        "filename": data["name"],
        "size_bytes": data["size"],
        "sha": data["sha"],
        "source_encoding": data["encoding"],
        "extraction_timestamp": datetime.now(UTC).isoformat(),
    }


def parse_dataset(content):
    """Parse the CSV content into a pandas DataFrame."""
    return pd.read_csv(BytesIO(content))


def validate_dataset(df):
    """validate the dataset structure and content"""
    if df.empty:
        raise ValueError("The dataset is empty.")

    if list(df.columns) != FEATURES + [TARGET]:
        raise ValueError("Unexpected columns in the dataset.")

    if df.isna().any().any():
        raise ValueError("missing values detected.")
