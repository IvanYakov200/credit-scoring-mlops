import numpy as np
import onnxruntime as ort
import hashlib
import json

from src.schema import FEATURES, ONNX_MODEL_PATH


def load_model() -> tuple[ort.InferenceSession, str]:

    if not ONNX_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Модель не найдена: {ONNX_MODEL_PATH}"
        )

    model_bytes = ONNX_MODEL_PATH.read_bytes()

    model_sha256 = hashlib.sha256(
        model_bytes
    ).hexdigest()

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1

    session = ort.InferenceSession(
        model_bytes,
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    metadata = session.get_modelmeta().custom_metadata_map

    if not metadata.get("model_name"):
        raise ValueError("Отсутствует название модели")

    if not metadata.get("model_version"):
        raise ValueError("Отсутствует версия модели")

    model_features = json.loads(
        metadata.get("features", "[]")
    )

    if model_features != list(FEATURES):
        raise ValueError(
            "Признаки модели не соответствуют схеме API"
        )

    test_input = np.zeros(
        (1, len(FEATURES)),
        dtype=np.float32
    )

    predict_probabilities(session, test_input)

    return session, model_sha256

def predict_probabilities(
    session: ort.InferenceSession,
    model_input: np.ndarray
) -> list[float]:

    if (
        model_input.ndim != 2
        or model_input.shape[1] != len(FEATURES)
        or model_input.shape[0] == 0
    ):
        raise ValueError(
            "Некорректная размерность входных данных"
        )

    batch_size = model_input.shape[0]

    result = session.run(
        ["probability"],
        {"features": model_input}
    )[0]

    if result.shape != (batch_size, 1):
        raise ValueError(
            "Некорректная размерность выхода модели"
        )

    if not np.isfinite(result).all():
        raise ValueError(
            "Модель вернула NaN или Inf"
        )

    if np.any((result < 0) | (result > 1)):
        raise ValueError(
            "Некорректные вероятности дефолта"
        )

    return result[:, 0].tolist()