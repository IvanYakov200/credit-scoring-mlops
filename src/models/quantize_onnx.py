from pathlib import Path
from tempfile import TemporaryDirectory

import onnx

from onnxruntime.quantization import (
    QuantType,
    quantize_dynamic,
)

from onnxruntime.quantization.shape_inference import quant_pre_process

from src.schema import ONNX_MODEL_PATH, ONNX_INT8_PATH

def quantize_model():
    print("Начало квантизации модели...")

    with TemporaryDirectory() as temp_dir:
        prepared_model = Path(temp_dir) / "prepared.onnx"

        quant_pre_process(
            input_model=ONNX_MODEL_PATH,
            output_model_path=prepared_model,
            skip_optimization=True
        )

        quantize_dynamic(
            model_input=prepared_model,
            model_output=ONNX_INT8_PATH,
            weight_type=QuantType.QInt8,
            per_channel=False
        )

    print("Квантизация завершена!")

    print(f"Модель сохранена в {ONNX_INT8_PATH}")
    
def check_quantized_model():
    model = onnx.load(ONNX_INT8_PATH)

    onnx.checker.check_model(model)

    print("\nСтруктура INT8-модели корректна!")

    print("\nОперации квантизированной модели:")

    for node in model.graph.node:
        print(node.op_type)

    quantized_layers = sum(
        node.op_type == "MatMulInteger"
        for node in model.graph.node
    )

    print(f"\nКвантизированных слоёв: {quantized_layers}")

    if quantized_layers != 3:
        raise ValueError(
            "Ожидалось три квантизированных слоя"
        )
        
def compare_model_sizes():
    original_size = ONNX_MODEL_PATH.stat().st_size
    quantized_size = ONNX_INT8_PATH.stat().st_size

    reduction = (
        (original_size - quantized_size)
        / original_size
        * 100
    )

    compression_ratio = original_size / quantized_size

    print("\nСравнение размеров моделей:")

    print(f"FP32: {original_size / 1024:.2f} KiB")
    print(f"INT8: {quantized_size / 1024:.2f} KiB")

    print(f"\nУменьшение размера: {reduction:.2f}%")

    print(f"Коэффициент сжатия: {compression_ratio:.2f}x")
    
if __name__ == "__main__":
    quantize_model()

    check_quantized_model()

    compare_model_sizes()