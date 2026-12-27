import base64

import pandas as pd
import pytest

from iris_ml_aws.extraction import (
    decode_content,
    extract_metadata,
    parse_dataset,
    validate_dataset,
)


def test_decode_content():
    """Test the decode_content function."""
    data = {"content": base64.b64encode(b"hello")}

    assert decode_content(data) == b"hello"


def test_extract_metadata():
    """Test the extract_metadata function."""
    data = {
        "name": "iris.csv",
        "size": 3858,
        "sha": "abc123",
        "encoding": "base64",
    }

    metadata = extract_metadata(data)

    assert metadata["filename"] == "iris.csv"
    assert metadata["size_bytes"] == 3858
    assert metadata["sha"] == "abc123"
    assert metadata["source_encoding"] == "base64"
    assert "extraction_timestamp" in metadata


def test_parse_dataset():
    """Test the parse_dataset function."""
    content = b"x,y\n1,2\n3,4"

    df = parse_dataset(content)

    assert df.shape == (2, 2)
    assert list(df.columns) == ["x", "y"]
    assert df.iloc[0, 0] == 1


@pytest.fixture
def dataset():
    """Return a sample dataset for testing."""
    return pd.DataFrame(
        {
            "sepal_length": [5.1, 4.9],
            "sepal_width": [3.5, 3.0],
            "petal_length": [1.4, 1.4],
            "petal_width": [0.2, 0.2],
            "species": ["setosa", "setosa"],
        }
    )


def test_valid_dataset(dataset):
    """Test the validate_dataset function with a valid dataset."""
    validate_dataset(dataset)


def test_empty_dataset():
    """Rejecte an empty dataset."""
    with pytest.raises(ValueError):
        validate_dataset(pd.DataFrame())


def test_missing_column(dataset):
    """Reject an incomplete dataset."""
    df = dataset.drop(columns=["species"])

    with pytest.raises(ValueError):
        validate_dataset(df)


def test_missing_value(dataset):
    """Reject datasets with missing values."""
    dataset.loc[0, "sepal_length"] = float("nan")

    with pytest.raises(ValueError):
        validate_dataset(dataset)
