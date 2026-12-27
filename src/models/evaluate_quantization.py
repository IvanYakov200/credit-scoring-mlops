import json

import numpy as np
import onnxruntime as ort

from src.data.prepare_data import (
    load_data,
    split_features_target,
    split_data,
)

from src.models.evaluate_model import calculate_metrics
from src.models.verify_onnx import predict_onnx

from src.schema import (
    ROOT,
    FEATURES,
    ONNX_MODEL_PATH,
    ONNX_INT8_PATH,
)

def load_test_data():
    df = load_data()

    X, y = split_features_target(df)

    _, _, X_test, _, _, y_test = split_data(X, y)

    X_raw = X_test.loc[:, FEATURES].to_numpy(
        dtype=np.float32
    )

    return np.ascontiguousarray(X_raw), y_test.to_numpy()


def predict_batches(session, X, batch_size):
    predictions = []

    for start in range(0, len(X), batch_size):
        batch = X[start:start + batch_size]

        probabilities = predict_onnx(session, batch)

        predictions.append(probabilities)

    return np.concatenate(predictions)

def compare_quality(y_true, fp32_probs, int8_probs):
    threshold = 0.5

    fp32_metrics = calculate_metrics(
        y_true,
        fp32_probs,
        threshold
    )

    int8_metrics = calculate_metrics(
        y_true,
        int8_probs,
        threshold
    )

    differences = np.abs(fp32_probs - int8_probs)

    fp32_classes = fp32_probs >= threshold
    int8_classes = int8_probs >= threshold

    changed_classes = np.sum(
        fp32_classes != int8_classes
    )

    results = {
        "fp32": fp32_metrics,
        "int8": int8_metrics,
        "mean_abs_difference": float(differences.mean()),
        "max_abs_difference": float(differences.max()),
        "changed_classes": int(changed_classes),
        "changed_percent": float(
            changed_classes / len(y_true) * 100
        )
    }

    return results

def print_results(results):
    print(
        f"{'Metric':<15}"
        f"{'FP32':>12}"
        f"{'INT8':>12}"
        f"{'Difference':>15}"
    )

    print("-" * 54)

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc"
    ]

    for metric in metrics:
        fp32 = results["fp32"][metric]
        int8 = results["int8"][metric]

        difference = int8 - fp32

        print(
            f"{metric:<15}"
            f"{fp32:>12.6f}"
            f"{int8:>12.6f}"
            f"{difference:>+15.6f}"
        )

    print("\nРазница вероятностей:")

    print(
        f"Средняя: "
        f"{results['mean_abs_difference']:.8f}"
    )

    print(
        f"Максимальная: "
        f"{results['max_abs_difference']:.8f}"
    )

    print(
        f"\nИзменилось классов: "
        f"{results['changed_classes']}"
    )

    print(
        f"Процент изменений: "
        f"{results['changed_percent']:.2f}%"
    )

    print("\nConfusion Matrix FP32:")
    print(np.array(results["fp32"]["confusion_matrix"]))

    print("\nConfusion Matrix INT8:")
    print(np.array(results["int8"]["confusion_matrix"]))
    

def main():
    X_test, y_test = load_test_data()

    fp32_session = ort.InferenceSession(
        str(ONNX_MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )

    int8_session = ort.InferenceSession(
        str(ONNX_INT8_PATH),
        providers=["CPUExecutionProvider"]
    )

    all_results = {}

    for batch_size in (1, 64, len(X_test)):
        print("\n" + "=" * 54)
        print(f"Batch size: {batch_size}")
        print("=" * 54)

        fp32_probs = predict_batches(
            fp32_session,
            X_test,
            batch_size
        )

        int8_probs = predict_batches(
            int8_session,
            X_test,
            batch_size
        )

        results = compare_quality(
            y_test,
            fp32_probs,
            int8_probs
        )

        print_results(results)

        all_results[str(batch_size)] = results

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / "quantization_metrics.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            all_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nМетрики сохранены в {report_path}")


if __name__ == "__main__":
    main()