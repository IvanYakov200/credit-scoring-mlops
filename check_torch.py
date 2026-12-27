import torch

# Проверяем версию PyTorch
print("PyTorch version:", torch.__version__)

# Проверяем доступность GPU
print("CUDA available:", torch.cuda.is_available())
print("MPS available:", torch.backends.mps.is_available())

# Выбираем устройство
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Selected device:", device)

# Создаём тензор
x = torch.tensor([1.0, 2.0, 3.0], device=device)

# Выполняем вычисления
y = x * 2

print("Tensor:", x)
print("Result:", y)