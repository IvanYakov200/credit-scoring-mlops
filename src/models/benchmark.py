from copy import deepcopy
from time import perf_counter_ns

import joblib
import numpy as np
import onnxruntime as ort
import torch

from src.models.evaluate_model import load_model
from src.models.export_onnx import CreditScoringONNX
from src.models.verify_onnx import prepare_test_inputs
from src.schema import (
    ONNX_MODEL_PATH,
    ONNX_INT8_PATH,
    SCALER_PATH,
)


def benchmark_model(
    predict_function,
    batch,
    warmup=50,
    iterations=1000
):
    # Прогрев модели
    for _ in range(warmup):
        predict_function(batch)

    times = []

    # Измерение времени
    for _ in range(iterations):
        start = perf_counter_ns()

        predict_function(batch)

        end = perf_counter_ns()

        elapsed_ms = (end - start) / 1_000_000

        times.append(elapsed_ms)

    times = np.array(times)

    results = {
        "mean_ms": float(np.mean(times)),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "throughput": float(len(batch) * 1000 / np.mean(times))
    }

    return results

@torch.inference_mode()
def main():
    torch.set_num_threads(1)

    _, X_raw = prepare_test_inputs()

    X_raw = np.ascontiguousarray(X_raw)

    model = load_model()

    scaler = joblib.load(SCALER_PATH)

    cpu_model = CreditScoringONNX(
        model,
        scaler
    ).eval()

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1

    session = ort.InferenceSession(
        str(ONNX_MODEL_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )
    
    int8_session = ort.InferenceSession(
        str(ONNX_INT8_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )
    
    def predict_cpu(batch):
        x = torch.from_numpy(batch)

        return cpu_model(x).numpy()

    def predict_onnx(batch):
        return session.run(
            ["probability"],
            {"features": batch}
        )[0]

    def predict_int8(batch):
        return int8_session.run(
            ["probability"],
            {"features": batch}
        )[0]

    models = {
        "PyTorch CPU": predict_cpu,
        "ONNX FP32": predict_onnx,
        "ONNX INT8": predict_int8
    }
    
    if torch.backends.mps.is_available():
        mps_model = deepcopy(cpu_model).to("mps")

        def predict_mps(batch):
            x = torch.from_numpy(batch).to("mps")

            result = mps_model(x)

            return result.cpu().numpy()

        models["PyTorch MPS"] = predict_mps
        
    batch_sizes = [1, 32, 64, 256, 1024, 6000]

    for batch_size in batch_sizes:
        batch = X_raw[:batch_size]

        print("\n" + "=" * 85)
        print(f"Batch size: {batch_size}")
        print("=" * 85)

        reference = predict_cpu(batch)

        batch_results = {}

        print(
            f"{'Model':<16}"
            f"{'Mean (ms)':>12}"
            f"{'P50 (ms)':>12}"
            f"{'P95 (ms)':>12}"
            f"{'P99 (ms)':>12}"
            f"{'Clients/sec':>16}"
        )

        print("-" * 85)

        for name, predict_function in models.items():

            predictions = predict_function(batch)

            if predictions.shape != reference.shape:
                raise ValueError(
                    f"{name}: неправильный размер выхода"
                )

            if not np.isfinite(predictions).all():
                raise ValueError(
                    f"{name}: обнаружены NaN или Inf"
                )

            if np.any((predictions < 0) | (predictions > 1)):
                raise ValueError(
                    f"{name}: некорректные вероятности"
                )

            if predict_function is not predict_int8:
                np.testing.assert_allclose(
                    predictions,
                    reference,
                    atol=1e-5,
                    rtol=0,
                    equal_nan=False
                )

            results = benchmark_model(
                predict_function,
                batch
            )

            batch_results[name] = results

            print(
                f"{name:<16}"
                f"{results['mean_ms']:>12.6f}"
                f"{results['p50_ms']:>12.6f}"
                f"{results['p95_ms']:>12.6f}"
                f"{results['p99_ms']:>12.6f}"
                f"{results['throughput']:>16.2f}"
            )

        fp32_time = batch_results["ONNX FP32"]["mean_ms"]

        int8_time = batch_results["ONNX INT8"]["mean_ms"]

        speedup = fp32_time / int8_time

        print("\nСравнение ONNX FP32 и INT8:")

        print(f"Speedup: {speedup:.3f}x")


if __name__ == "__main__":
    main()