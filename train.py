import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


def train_model(
    model, X_train, y_train, X_val, y_val, epochs=80, batch_size=64, learning_rate=0.001
):
    """Обучение нейронной сети методом обратного распространения ошибки"""

    # DataLoader автоматически разбивает данные на мини-батчи и перемешивает
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Функция потерь: кросс-энтропия
    criterion = nn.CrossEntropyLoss()

    # Оптимизатор Adam — адаптивный градиентный спуск
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_X, batch_y in train_loader:
            # Шаг 1: ПРЯМОЙ ПРОХОД (forward pass)
            outputs = model(batch_X)

            # Шаг 2: ВЫЧИСЛЕНИЕ ОШИБКИ
            loss = criterion(outputs, batch_y)

            # Шаг 3: ОБРАТНОЕ РАСПРОСТРАНЕНИЕ
            optimizer.zero_grad()
            loss.backward()

            # Шаг 4: ОБНОВЛЕНИЕ ВЕСОВ
            optimizer.step()

            total_loss += loss.item() * batch_X.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == batch_y).sum().item()
            total += batch_y.size(0)

        train_loss = total_loss / total
        train_acc = correct / total

        val_loss, val_acc = evaluate_model(model, X_val, y_val)

        # Сохраняем историю
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if (epoch + 1) % 10 == 0:
            print(
                f"  Эпоха {epoch+1:3d}/{epochs}: "
                f"Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
                f"Val_Loss={val_loss:.4f}, Val_Acc={val_acc:.4f}"
            )

    return history


def evaluate_model(model, X, y):
    """Оценка модели на данных (без обновления весов)"""

    model.eval()

    with torch.no_grad():
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)

        outputs = model(X_t)
        loss = nn.CrossEntropyLoss()(outputs, y_t).item()

        # predicted — индекс нейрона с максимальным значением на выходе
        _, predicted = torch.max(outputs, 1)
        acc = (predicted == y_t).sum().item() / len(y)

    return loss, acc
