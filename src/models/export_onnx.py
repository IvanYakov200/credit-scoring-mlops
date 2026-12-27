import joblib
import onnx
import torch
import torch.nn as nn
import json

from src.models.evaluate_model import load_model
from src.schema import (
    FEATURES,
    SCALER_PATH,
    ONNX_MODEL_PATH,
    MODEL_VERSION_PATH,
)


class CreditScoringONNX(nn.Module):

    def __init__(self, model, scaler):
        super().__init__()

        self.model = model

        self.register_buffer(
            "mean",
            torch.tensor(scaler.mean_, dtype=torch.float32)
        )

        self.register_buffer(
            "scale",
            torch.tensor(scaler.scale_, dtype=torch.float32)
        )

    def forward(self, x):
        x = (x - self.mean) / self.scale

        logits = self.model(x)

        probabilities = torch.sigmoid(logits)

        return probabilities
    
def add_model_metadata():
    model = onnx.load(ONNX_MODEL_PATH)

    version = MODEL_VERSION_PATH.read_text(
        encoding="utf-8"
    ).strip()

    if not version:
        raise ValueError("Версия модели не указана")

    metadata = {
        item.key: item.value
        for item in model.metadata_props
    }

    metadata.update({
        "model_name": "credit_scoring_nn",
        "model_version": version,
        "features": json.dumps(list(FEATURES)),
    })

    onnx.helper.set_model_props(model, metadata)

    onnx.checker.check_model(model)

    onnx.save(model, ONNX_MODEL_PATH)

    print("\nМетаданные успешно сохранены!")
    print(f"Название модели: {metadata['model_name']}")
    print(f"Версия модели: {version}")
    print(f"Количество признаков: {len(FEATURES)}")    
    
    
def export_to_onnx():
    model = load_model()

    scaler = joblib.load(SCALER_PATH)

    export_model = CreditScoringONNX(model, scaler)

    export_model.eval()

    dummy_input = torch.zeros(
        2, len(FEATURES),
        dtype=torch.float32
    )

    torch.onnx.export(
        export_model,
        (dummy_input,),
        ONNX_MODEL_PATH,
        input_names=["features"],
        output_names=["probability"],
        dynamo=True,
        opset_version=18,
        external_data=False,
        dynamic_shapes=(
            {0: torch.export.Dim("batch_size", min=1)},
        )
    )

    print(f"\nONNX-модель сохранена в {ONNX_MODEL_PATH}")
    

def check_onnx_model():
    model = onnx.load(ONNX_MODEL_PATH)

    onnx.checker.check_model(model)

    print("\nONNX-модель успешно прошла проверку!")

    print("\nВход модели:")
    for input_node in model.graph.input:
        print(input_node.name)
        print(input_node.type.tensor_type.shape)

    print("\nВыход модели:")
    for output_node in model.graph.output:
        print(output_node.name)
        print(output_node.type.tensor_type.shape)

    print("\nОперации модели:")
    for node in model.graph.node:
        print(node.op_type)

    size_kb = ONNX_MODEL_PATH.stat().st_size / 1024

    print(f"\nРазмер ONNX-модели: {size_kb:.2f} KB")
    
    
if __name__ == "__main__":
    export_to_onnx()
    add_model_metadata()
    check_onnx_model()