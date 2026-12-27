import pandas as pd
import torch
from src.schema import DATA_PATH, FEATURES, TARGET, SCALER_PATH
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
import joblib
import numpy as np

def load_data():
    """Загрузка исходного датасета."""

    df = pd.read_csv(DATA_PATH)

    return df


def split_features_target(df):
    """Разделение данных на признаки и целевую переменную."""

    X = df[FEATURES]
    y = df[TARGET]

    return X, y

def split_data(X, y):
    """Разделение данных на Train, Validation и Test."""

    # Выделяем 20% данных на тестирование
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Выделяем 10% оставшихся данных на валидацию
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=0.1,
        random_state=42,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_features(X_train, X_val, X_test):
    """Стандартизация входных признаков."""

    scaler = StandardScaler()

    # Вычисляем параметры и преобразуем Train
    X_train_scaled = scaler.fit_transform(X_train)

    # Используем полученные параметры для Validation
    X_val_scaled = scaler.transform(X_val)

    # Используем полученные параметры для Test
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler

def convert_to_tensors(X, y):
    """Преобразование признаков и целевой переменной в тензоры PyTorch."""

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y.to_numpy(),
        dtype=torch.float32
    ).unsqueeze(1)

    return X_tensor, y_tensor

def create_dataloader(X_tensor, y_tensor, batch_size=64, shuffle=False):
    """Создание Dataset и DataLoader для нейронной сети."""

    dataset = TensorDataset(X_tensor, y_tensor)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False
    )

    return dataloader

def save_scaler(scaler):
    """Сохранение обученного StandardScaler."""

    SCALER_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(scaler, SCALER_PATH)

    print(f"StandardScaler сохранён в {SCALER_PATH}")
    
def prepare_dataloaders(batch_size=64):
    """Полный процесс подготовки данных для обучения."""

    # 1. Загрузка данных
    df = load_data()

    # 2. Разделение признаков и целевой переменной
    X, y = split_features_target(df)

    # 3. Разделение на Train, Validation и Test
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # 4. Стандартизация признаков
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = scale_features(
        X_train,
        X_val,
        X_test
    )

    # 5. Преобразование в тензоры
    X_train_tensor, y_train_tensor = convert_to_tensors(
        X_train_scaled, y_train
    )

    X_val_tensor, y_val_tensor = convert_to_tensors(
        X_val_scaled, y_val
    )

    X_test_tensor, y_test_tensor = convert_to_tensors(
        X_test_scaled, y_test
    )

    # 6. Создание DataLoader
    train_loader = create_dataloader(
        X_train_tensor,
        y_train_tensor,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = create_dataloader(
        X_val_tensor,
        y_val_tensor,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = create_dataloader(
        X_test_tensor,
        y_test_tensor,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader, scaler

if __name__ == "__main__":

    train_loader, val_loader, test_loader, scaler = prepare_dataloaders(
        batch_size=64
    )

    # Сохранение StandardScaler
    save_scaler(scaler)

    # Проверка сохранённого объекта
    loaded_scaler = joblib.load(SCALER_PATH)

    np.testing.assert_allclose(
        scaler.mean_,
        loaded_scaler.mean_
    )

    np.testing.assert_allclose(
        scaler.scale_,
        loaded_scaler.scale_
    )

    print("Данные успешно подготовлены!")

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Test batches:", len(test_loader))