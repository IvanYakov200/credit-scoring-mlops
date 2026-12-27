import joblib
import numpy as np
import onnxruntime as ort

from src.data.prepare_data import (
    load_data,
    split_features_target,
    split_data,
)

from src.models.evaluate_model import load_model, predict

from src.schema import (
    FEATURES,
    SCALER_PATH,
    ONNX_MODEL_PATH,
)

def prepare_test_inputs():
    df = load_data()

    X, y = split_features_target(df)

    _, _, X_test, _, _, _ = split_data(X, y)

    X_test = X_test.loc[:, FEATURES]

    scaler = joblib.load(SCALER_PATH)

    X_scaled = scaler.transform(X_test).astype(np.float32)

    X_raw = X_test.to_numpy(dtype=np.float32)

    return X_scaled, X_raw

def load_onnx_model():
    session = ort.InferenceSession(
        str(ONNX_MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )

    print("\nONNX-модель успешно загружена!")

    print("Устройство:", session.get_providers())

    print("Вход:", session.get_inputs()[0].name)
    print("Выход:", session.get_outputs()[0].name)

    return session

def predict_onnx(session, X):
    input_name = session.get_inputs()[0].name

    output_name = session.get_outputs()[0].name

    predictions = session.run(
        [output_name],
        {input_name: X}
    )

    probabilities = predictions[0]

    return probabilities.squeeze(axis=1)

def compare_predictions(pytorch_probs, onnx_probs):
    differences = np.abs(pytorch_probs - onnx_probs)

    print("\nПервые 10 предсказаний PyTorch:")
    print(pytorch_probs[:10])

    print("\nПервые 10 предсказаний ONNX:")
    print(onnx_probs[:10])

    print("\nРазница между предсказаниями:")

    print(f"Максимальная: {differences.max():.10f}")
    print(f"Средняя:      {differences.mean():.10f}")

    pytorch_classes = (pytorch_probs >= 0.5).astype(int)
    onnx_classes = (onnx_probs >= 0.5).astype(int)

    mismatches = np.sum(pytorch_classes != onnx_classes)

    print(f"\nНесовпадений классов: {mismatches}")

    np.testing.assert_allclose(
        pytorch_probs,
        onnx_probs,
        rtol=0,
        atol=1e-5,
        equal_nan=False
    )

    print("\nПроверка эквивалентности вероятностей пройдена!")
    
    
if __name__ == "__main__":
    X_scaled, X_raw = prepare_test_inputs()

    pytorch_model = load_model()

    onnx_session = load_onnx_model()

    pytorch_probs = predict(
        pytorch_model,
        X_scaled
    )

    onnx_probs = predict_onnx(
        onnx_session,
        X_raw
    )

    print("\nРазмеры результатов:")
    print("PyTorch:", pytorch_probs.shape)
    print("ONNX:", onnx_probs.shape)

    compare_predictions(
        pytorch_probs,
        onnx_probs
    )

    print("\nПроверка динамического размера батча:")

    for batch_size in (1, 64, 6000):
        batch_probs = predict_onnx(
            onnx_session,
            X_raw[:batch_size]
        )

        np.testing.assert_allclose(
            batch_probs,
            pytorch_probs[:batch_size],
            rtol=0,
            atol=1e-5,
            equal_nan=False
        )

        print(f"Batch size {batch_size}: OK")