# Создаёт графики:
#   1. Точность vs число нейронов (Ns) + кривые обучения
#   2. Точность vs функция активации + скорость сходимости
#   3. Матрица ошибок (confusion matrix) лучшей модели
#   4. Текстовый отчёт классификации (precision, recall, f1-score)

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report


def plot_results(results, label_map, X_test, y_test):
    # ===== ГРАФИК 1: Эксперимент с Ns (число нейронов) =====
    _plot_hidden_size_experiment(results)

    # ===== ГРАФИК 2: Эксперимент с функциями активации =====
    _plot_activation_experiment(results)

    # ===== ГРАФИК 3: Эксперимент со скрытыми слоями =====
    _plot_depth_experiment(results)

    # ===== ГРАФИК 4: Эксперимент со скростью обучения =====
    _plot_lr_experiment(results)

    # ===== ГРАФИК 5: Матрица ошибок лучшей модели =====
    _plot_confusion_matrix(results, label_map, X_test, y_test)

    # ===== ТЕКСТОВЫЙ ОТЧЁТ =====
    _print_classification_report(results, label_map, X_test, y_test)


def _plot_hidden_size_experiment(results):
    """
    График 1: Влияние числа нейронов в скрытом слое.

    Левый подграфик:  Точность на тесте vs Ns (столбчатая + линейная)
    Правый подграфик: Кривые обучения (точность на валидации по эпохам)
    """
    exp1 = [r for r in results if r["experiment"] == "hidden_size"]
    if not exp1:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Левый: Точность vs Ns ---
    sizes = [r["param"] for r in exp1]
    accs = [r["test_acc"] for r in exp1]

    axes[0].plot(sizes, accs, "bo-", linewidth=2, markersize=8)
    axes[0].set_xlabel("Ns (число нейронов в скрытом слое)", fontsize=12)
    axes[0].set_ylabel("Точность на тесте", fontsize=12)
    axes[0].set_title("Эксперимент 1: Влияние Ns на точность", fontsize=13)
    axes[0].grid(True, alpha=0.3)

    for s, a in zip(sizes, accs):
        axes[0].annotate(
            f"{a:.3f}",
            (s, a),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
        )

    for r in exp1:
        axes[1].plot(r["history"]["val_acc"], label=f"Ns={r['param']}")

    axes[1].set_xlabel("Эпоха", fontsize=12)
    axes[1].set_ylabel("Точность (валидация)", fontsize=12)
    axes[1].set_title("Кривые обучения для разных Ns", fontsize=13)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("./exp1_hidden_size.png", dpi=150, bbox_inches="tight")
    plt.show()


def _plot_activation_experiment(results):
    """
    График 2: Влияние передаточной функции.

    Левый подграфик:  Столбчатая диаграмма точности для каждой функции
    Правый подграфик: Кривые потерь (Loss) по эпохам — показывает скорость сходимости
    """
    exp2 = [r for r in results if r["experiment"] == "activation"]
    if not exp2:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    acts = [r["param"] for r in exp2]
    accs = [r["test_acc"] for r in exp2]
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

    bars = axes[0].bar(acts, accs, color=colors, edgecolor="black", linewidth=0.5)
    axes[0].set_ylabel("Точность на тесте", fontsize=12)
    axes[0].set_title("Эксперимент 2: Влияние функции активации", fontsize=13)
    axes[0].set_ylim([0, 1])
    axes[0].grid(axis="y", alpha=0.3)

    for bar, acc in zip(bars, accs):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{acc:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    for r, color in zip(exp2, colors):
        axes[1].plot(
            r["history"]["train_loss"], label=r["param"], color=color, linewidth=2
        )

    axes[1].set_xlabel("Эпоха", fontsize=12)
    axes[1].set_ylabel("Loss (обучение)", fontsize=12)
    axes[1].set_title("Скорость сходимости", fontsize=13)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("./exp2_activation.png", dpi=150, bbox_inches="tight")
    plt.show()


def _plot_confusion_matrix(results, label_map, X_test, y_test):
    """
    График 3: Матрица ошибок (Confusion Matrix) лучшей модели.

    Матрица показывает:
    - Диагональ — правильные классификации
    - Внедиагональные элементы — ошибки (какие буквы путаются)
    """
    # Находим лучшую модель
    best = max(results, key=lambda r: r["test_acc"])
    model = best["model"]

    # Получаем предсказания
    model.eval()
    with torch.no_grad():
        outputs = model(torch.tensor(X_test, dtype=torch.float32))
        _, predicted = torch.max(outputs, 1)

    pred_np = predicted.numpy()

    # Строим матрицу ошибок
    cm = confusion_matrix(y_test, pred_np)
    n_classes = len(label_map)

    fig_size = max(12, n_classes * 0.45)
    plt.figure(figsize=(fig_size, fig_size * 0.85))

    show_numbers = n_classes <= 20

    unique_labels = np.unique(y_test)

    sns.heatmap(
        cm,
        annot=show_numbers,
        fmt="d",
        cmap="Blues",
        xticklabels=[label_map[i] for i in unique_labels],
        yticklabels=[label_map[i] for i in unique_labels],
        square=True,
        linewidths=0.5,
        linecolor="gray",
    )

    plt.xlabel("Предсказанная буква", fontsize=12)
    plt.ylabel("Истинная буква", fontsize=12)
    plt.title(
        f"Матрица ошибок\n"
        f'Лучшая модель: {best["experiment"]}={best["param"]}, '
        f'точность={best["test_acc"]:.4f}',
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig("./confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.show()


def _print_classification_report(results, label_map, X_test, y_test):
    """
    Текстовый отчёт классификации лучшей модели.

    Для каждой буквы показывает:
    - precision — из всех предсказаний «А», сколько реально были «А»
    - recall    — из всех реальных «А», сколько были найдены
    - f1-score  — гармоническое среднее precision и recall
    - support   — количество примеров в тестовой выборке
    """
    best = max(results, key=lambda r: r["test_acc"])
    model = best["model"]

    model.eval()
    with torch.no_grad():
        outputs = model(torch.tensor(X_test, dtype=torch.float32))
        _, predicted = torch.max(outputs, 1)

    pred_np = predicted.numpy()

    unique_labels = np.unique(y_test)
    target_names_subset = [label_map[i] for i in unique_labels]

    print(f"\nПараметры: {best['experiment']}={best['param']}")
    print(
        classification_report(
            y_test,
            pred_np,
            labels=unique_labels,
            target_names=target_names_subset,
            zero_division=0,
        )
    )


def _plot_depth_experiment(results):
    exp = [r for r in results if r["experiment"] == "depth"]
    if not exp:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Левый график: точность vs глубина
    depths = [r["param"] for r in exp]
    accs = [r["test_acc"] for r in exp]

    axes[0].bar(depths, accs, color="skyblue", edgecolor="black")
    axes[0].set_ylabel("Точность на тесте")
    axes[0].set_xticks(depths)
    axes[0].set_title("Эксперимент 3: Влияние глубины сети")

    # Правый график: кривые обучения
    for r in exp:
        axes[1].plot(r["history"]["val_acc"], label=r["param"])
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Точность на валидации")
    axes[1].legend()
    axes[1].set_title("Кривые обучения для разной глубины")
    plt.tight_layout()
    plt.savefig("./exp3_depth.png")
    plt.show()

def _plot_lr_experiment(results):
    exp = [r for r in results if r['experiment'] == 'lr']
    if not exp:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Левый график: точность vs learning rate
    lrs = [r['param'] for r in exp]
    accs = [r['test_acc'] for r in exp]

    axes[0].semilogx(lrs, accs, 'bo-', linewidth=2, markersize=8)  # полулогарифмический масштаб по x
    axes[0].set_xlabel('Learning rate', fontsize=12)
    axes[0].set_ylabel('Точность на тесте', fontsize=12)
    axes[0].set_title('Эксперимент 4: Влияние learning rate на точность', fontsize=13)
    axes[0].grid(True, alpha=0.3)

    # Подписи значений
    for lr, acc in zip(lrs, accs):
        axes[0].annotate(f'{acc:.3f}', (lr, acc), textcoords="offset points",
                         xytext=(0, 10), ha='center', fontsize=9)

    # Правый график: кривые обучения (точность на валидации) для всех LR
    for r in exp:
        axes[1].plot(r['history']['val_acc'], label=f'LR={r["param"]}')

    axes[1].set_xlabel('Эпоха', fontsize=12)
    axes[1].set_ylabel('Точность на валидации', fontsize=12)
    axes[1].set_title('Кривые обучения для разных learning rate', fontsize=13)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('./exp4_lr.png', dpi=150, bbox_inches='tight')
    plt.show()
