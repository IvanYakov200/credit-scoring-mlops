import numpy as np
import pandas as pd
import pytest

from api.schemas import ClientFeatures
from src.schema import DATA_PATH, FEATURES


def test_feature_names():
    schema_features = list(ClientFeatures.model_fields)

    assert len(schema_features) == 23
    assert set(schema_features) == set(FEATURES)


@pytest.mark.artifacts
def test_dataset_validation():
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]

    records = X.to_dict(orient="records")

    for record in records:
        ClientFeatures.model_validate(record)

    print(f"Успешно проверено клиентов: {len(records)}")

@pytest.mark.artifacts
def test_model_input():
    df = pd.read_csv(DATA_PATH)

    record = df[FEATURES].iloc[0].to_dict()

    client = ClientFeatures.model_validate(record)

    model_input = client.to_model_input()

    print("\nРазмер входных данных:")
    print(model_input.shape)

    print("\nТип данных:")
    print(model_input.dtype)

    print("\nПервый клиент:")
    print(model_input)

    assert model_input.shape == (1, 23)
    assert model_input.dtype == np.float32

    expected = df[FEATURES].iloc[0].to_numpy(
        dtype=np.float32
    )

    np.testing.assert_array_equal(
        model_input[0],
        expected
    )


if __name__ == "__main__":
    test_feature_names()
    test_dataset_validation()
    test_model_input()

    print("\nВсе проверки успешно пройдены!")