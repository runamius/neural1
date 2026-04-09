from model import FFNN
from train import train_model, evaluate_model


def run_experiments(X_train, y_train, X_val, y_val, X_test, y_test, K):
    """
    Возвращает список словарей с результатами каждого запуска:
        - 'experiment' — название эксперимента
        - 'param'      — значение изменяемого параметра
        - 'test_acc'   — точность на тестовой выборке
        - 'history'    — история обучения (для графиков)
        - 'model'      — обученная модель
    """
    input_size = X_train.shape[1]
    results = []

    # ==================== ЭКСПЕРИМЕНТ 1 ====================
    # Влияние числа нейронов в скрытом слое (Ns)
    # Передаточная функция зафиксирована: ReLU
    # =======================================================

    print("\nЭКСПЕРИМЕНТ 1")

    # Набор значений Ns для перебора
    hidden_sizes = [32, 64, 128, 256, 512, 1024, 2048, 4096]

    for Ns in hidden_sizes:
        print(f"\n--- Ns = {Ns} ---")

        # Создаём новую модель с заданным числом нейронов
        model = FFNN(
            input_size=input_size, hidden_size=[Ns], output_size=K, activation="relu"
        )

        # Обучаем модель
        history = train_model(
            model,
            X_train,
            y_train,
            X_val,
            y_val,
            epochs=200,
            batch_size=64,
            learning_rate=0.001,
        )

        # Оцениваем на тестовой выборке
        _, test_acc = evaluate_model(model, X_test, y_test)
        print(f"  >>> Точность на тесте: {test_acc:.4f}")

        results.append(
            {
                "experiment": "hidden_size",
                "param": Ns,
                "test_acc": test_acc,
                "history": history,
                "model": model,
            }
        )

    # ==================== ЭКСПЕРИМЕНТ 2 ====================
    # Влияние передаточной функции нейронов
    # Число нейронов зафиксировано: Ns = 256
    # =======================================================

    print("\nЭКСПЕРИМЕНТ 2")

    # Набор передаточных функций для перебора
    activations = ["sigmoid", "tanh", "relu", "leaky_relu"]

    for act in activations:
        print(f"\n--- Активация: {act} ---")

        # Создаём новую модель с заданной функцией активации
        model = FFNN(
            input_size=input_size, hidden_size=[256], output_size=K, activation=act
        )

        # Обучаем модель
        history = train_model(
            model,
            X_train,
            y_train,
            X_val,
            y_val,
            epochs=80,
            batch_size=64,
            learning_rate=0.001,
        )

        # Оцениваем на тестовой выборке
        _, test_acc = evaluate_model(model, X_test, y_test)
        print(f"  >>> Точность на тесте: {test_acc:.4f}")

        results.append(
            {
                "experiment": "activation",
                "param": act,
                "test_acc": test_acc,
                "history": history,
                "model": model,
            }
        )

    # ==================== ЭКСПЕРИМЕНТ 3 ====================
    # Влияние количества скрытых слоёв
    # Число нейронов зафиксировано: Ns = 512
    # =======================================================
    print("\nЭКСПЕРИМЕНТ 3")

    depth_configs = [
        [512],
        [256, 256],
        [128, 128, 128, 128],
        [64, 64, 64, 64, 64, 64, 64, 64],
    ]

    for hs in depth_configs:
        print(f"\n--- Скрытые слои: {hs} ---")

        # Создаём новую модель с заданной функцией активации
        model = FFNN(
            input_size=input_size, hidden_size=hs, output_size=K, activation="relu"
        )

        # Обучаем модель
        history = train_model(
            model,
            X_train,
            y_train,
            X_val,
            y_val,
            epochs=80,
            batch_size=64,
            learning_rate=0.001,
        )

        # Оцениваем на тестовой выборке
        _, test_acc = evaluate_model(model, X_test, y_test)
        print(f"  >>> Точность на тесте: {test_acc:.4f}")

        results.append(
            {
                "experiment": "depth",
                "param": len(hs),
                "test_acc": test_acc,
                "history": history,
                "model": model,
            }
        )

    # ==================== ЭКСПЕРИМЕНТ 4 ====================
    # Влияние скорости обучения
    # =======================================================
    print("\nЭКСПЕРИМЕНТ 4")

    lrs = [0.1, 0.01, 0.001, 0.0001, 0.00001]

    for lr in lrs:
        print(f"\n--- Lr = {lr} ---")

        # Создаём новую модель с заданным числом нейронов
        model = FFNN(
            input_size=input_size, hidden_size=[256], output_size=K, activation="relu"
        )

        # Обучаем модель
        history = train_model(
            model,
            X_train,
            y_train,
            X_val,
            y_val,
            epochs=80,
            batch_size=64,
            learning_rate=lr,
        )

        # Оцениваем на тестовой выборке
        _, test_acc = evaluate_model(model, X_test, y_test)
        print(f"  >>> Точность на тесте: {test_acc:.4f}")

        results.append(
            {
                "experiment": "lr",
                "param": lr,
                "test_acc": test_acc,
                "history": history,
                "model": model,
            }
        )

    print("\nВСЕ ЭКСПЕРИМЕНТЫ ЗАВЕРШЕНЫ")

    best = max(results, key=lambda r: r["test_acc"])
    print(
        f"Лучший результат: {best['experiment']}={best['param']}, "
        f"точность={best['test_acc']:.4f}"
    )

    return results
