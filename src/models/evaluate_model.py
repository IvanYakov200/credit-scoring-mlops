import json
import joblib
import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from src.models.neural_network import CreditScoringNN

from src.data.prepare_data import (
    load_data,
    split_features_target,
    split_data
)

from src.schema import (
    ROOT,
    FEATURES,
    NN_MODEL_PATH,
    SCALER_PATH
)


def load_model():
    """Загрузка обученной нейронной сети."""

    # Загружаем checkpoint
    checkpoint = torch.load(
        NN_MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    # Проверяем соответствие признаков
    if checkpoint["features"] != list(FEATURES):
        raise ValueError("Порядок признаков модели изменился")

    # Создаём архитектуру модели
    model = CreditScoringNN(
        input_size=checkpoint["input_size"]
    )

    # Загружаем обученные веса
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Переключаем модель в режим инференса
    model.eval()

    print("Модель успешно загружена!")
    print("Лучшая эпоха:", checkpoint["epoch"])
    print("Validation Loss:", checkpoint["val_loss"])

    return model


def load_test_data():
    """Подготовка тестовой выборки для оценки модели."""

    # Загружаем исходные данные
    df = load_data()

    # Разделяем признаки и целевую переменную
    X, y = split_features_target(df)

    # Получаем тестовую выборку
    _, _, X_test, _, _, y_test = split_data(X, y)

    # Загружаем сохранённый StandardScaler
    scaler = joblib.load(SCALER_PATH)

    # Стандартизируем тестовые данные
    X_test_scaled = scaler.transform(X_test)

    # Приводим к float32
    X_test_scaled = X_test_scaled.astype(np.float32)

    return X_test_scaled, y_test.to_numpy()


def predict(model, X_test):
    """Получение вероятностей дефолта."""

    # Преобразуем NumPy в Tensor
    X_tensor = torch.from_numpy(X_test)

    # Выполняем инференс
    with torch.no_grad():

        logits = model(X_tensor)

        probabilities = torch.sigmoid(logits)

    # Возвращаем одномерный массив вероятностей
    return probabilities.squeeze(1).numpy()


def calculate_metrics(y_true, y_prob, threshold=0.5):
    """Расчёт метрик бинарной классификации."""

    # Преобразуем вероятности в классы
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "threshold": threshold,

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),

        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),

        "f1_score": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),

        "roc_auc": float(
            roc_auc_score(y_true, y_prob)
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).tolist()
    }

    return metrics


def save_metrics(metrics):
    """Сохранение метрик качества модели."""

    reports_dir = ROOT / "reports"

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics_path = reports_dir / "pytorch_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nМетрики сохранены в {metrics_path}")
    
    
if __name__ == "__main__":

    # Загрузка обученной модели
    model = load_model()

    # Загрузка тестовой выборки
    X_test, y_test = load_test_data()

    print("\nРазмер тестовой выборки:")
    print(X_test.shape)

    # Получение вероятностей
    y_prob = predict(model, X_test)

    print("\nПервые 10 вероятностей:")
    print(y_prob[:10])

    # Расчёт метрик
    metrics = calculate_metrics(
        y_true=y_test,
        y_prob=y_prob,
        threshold=0.5
    )

    # Вывод результатов
    print("\nМетрики качества PyTorch:")

    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")

    print("\nConfusion Matrix:")

    print(np.array(metrics["confusion_matrix"]))

    # Сохранение метрик
    save_metrics(metrics)