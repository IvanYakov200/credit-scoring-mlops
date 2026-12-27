import torch
import torch.nn as nn
import torch.optim as optim

from src.models.neural_network import CreditScoringNN
from src.schema import FEATURES, NN_MODEL_PATH
from src.data.prepare_data import prepare_dataloaders, save_scaler

def get_device():
    """Определение устройства для обучения модели."""

    if torch.cuda.is_available():
        device = torch.device("cuda")

    elif torch.backends.mps.is_available():
        device = torch.device("mps")

    else:
        device = torch.device("cpu")

    return device

def initialize_model(device, learning_rate=0.001):
    """Инициализация модели, функции потерь и оптимизатора."""

    # Создание нейронной сети
    model = CreditScoringNN(
        input_size=len(FEATURES)
    ).to(device)

    # Функция потерь
    criterion = nn.BCEWithLogitsLoss()

    # Оптимизатор
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    return model, criterion, optimizer

def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Обучение нейронной сети в течение одной эпохи."""

    model.train()

    total_loss = 0.0

    for X_batch, y_batch in train_loader:

        # Перенос данных на устройство
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # Обнуление градиентов
        optimizer.zero_grad()

        # Прямое распространение
        logits = model(X_batch)

        # Вычисление функции потерь
        loss = criterion(logits, y_batch)

        # Обратное распространение ошибки
        loss.backward()

        # Обновление весов модели
        optimizer.step()

        # Накопление ошибки
        total_loss += loss.item() * X_batch.size(0)

    # Средняя ошибка за эпоху
    epoch_loss = total_loss / len(train_loader.dataset)

    return epoch_loss

def validate(model, val_loader, criterion, device):
    """Оценка модели на валидационной выборке."""

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            # Перенос данных на устройство
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            # Получение предсказаний
            logits = model(X_batch)

            # Вычисление ошибки
            loss = criterion(logits, y_batch)

            # Накопление ошибки
            total_loss += loss.item() * X_batch.size(0)

    # Средняя ошибка на валидационной выборке
    val_loss = total_loss / len(val_loader.dataset)

    return val_loss

def save_checkpoint(model, epoch, val_loss):
    """Сохранение весов модели и метаданных обучения."""

    NN_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "val_loss": val_loss,
        "input_size": len(FEATURES),
        "features": list(FEATURES)
    }

    torch.save(checkpoint, NN_MODEL_PATH)


if __name__ == "__main__":

    # Фиксируем генератор случайных чисел
    torch.manual_seed(42)

    # Гиперпараметры
    batch_size = 64
    learning_rate = 0.001
    epochs = 30
    patience = 6

    # Параметры Early Stopping
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    
    # Определение устройства
    device = get_device()

    print(f"Используемое устройство: {device}")

    # Подготовка данных
    train_loader, val_loader, test_loader, scaler = prepare_dataloaders(
        batch_size=batch_size
    )

    # Инициализация модели
    model, criterion, optimizer = initialize_model(
        device=device,
        learning_rate=learning_rate
    )

    print("\nНачало обучения...\n")

    # Основной цикл обучения
    for epoch in range(1, epochs + 1):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss = validate(
            model,
            val_loader,
            criterion,
            device
        )

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        # Проверяем улучшение качества
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch

            epochs_without_improvement = 0

            # Сохраняем лучшую модель
            save_checkpoint(
                model,
                epoch,
                val_loss
            )

            # Сохраняем соответствующий scaler
            save_scaler(scaler)

            print("Лучшая модель сохранена!")

        else:

            epochs_without_improvement += 1

            print(
                f"Нет улучшений: "
                f"{epochs_without_improvement}/{patience}"
            )

        # Проверяем условие досрочной остановки
        if epochs_without_improvement >= patience:

            print("\nEarly Stopping!")
            break

    print("\nОбучение завершено!")

    print(f"Лучшая эпоха: {best_epoch}")
    print(f"Лучший Val Loss: {best_val_loss:.4f}")
    print(f"Путь к модели: {NN_MODEL_PATH}")