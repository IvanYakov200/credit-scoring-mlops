import torch
import torch.nn as nn

from src.schema import FEATURES


class CreditScoringNN(nn.Module):
    """Нейронная сеть для кредитного скоринга."""

    def __init__(self, input_size):
        super().__init__()

        # Первый полносвязный слой
        self.fc1 = nn.Linear(input_size, 128)

        # Функция активации
        self.relu = nn.ReLU()

        # Регуляризация
        self.dropout = nn.Dropout(p=0.2)

        # Второй полносвязный слой
        self.fc2 = nn.Linear(128, 64)

        # Выходной слой
        self.fc3 = nn.Linear(64, 1)
        
        
    def forward(self, x):

        # Первый скрытый слой
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)

        # Второй скрытый слой
        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)

        # Выходной слой
        x = self.fc3(x)

        return x
    
    

if __name__ == "__main__":

    # Фиксируем генератор случайных чисел
    torch.manual_seed(42)

    # Создание модели
    input_size = len(FEATURES)

    model = CreditScoringNN(input_size)

    print("Архитектура модели:")
    print(model)

    # Создание тестового батча
    X_batch = torch.randn(64, input_size)

    # Подсчёт обучаемых параметров
    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nКоличество обучаемых параметров:")
    print(total_params)

    # Проверка режима обучения
    model.train()

    output_1 = model(X_batch)
    output_2 = model(X_batch)

    print("\nРежим обучения:")
    print("Совпадают ли результаты:", torch.equal(output_1, output_2))

    # Проверка режима инференса
    model.eval()

    with torch.no_grad():
        output_3 = model(X_batch)
        output_4 = model(X_batch)

        probabilities = torch.sigmoid(output_3)

    print("\nРежим инференса:")
    print("Совпадают ли результаты:", torch.equal(output_3, output_4))

    print("\nРазмер входных данных:")
    print(X_batch.shape)

    print("\nРазмер выходных данных:")
    print(output_3.shape)

    print("\nПервые 5 логитов:")
    print(output_3[:5])

    print("\nПервые 5 вероятностей:")
    print(probabilities[:5])