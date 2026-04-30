import numpy as np

# Таблица случайных индексов для расчета CR
RI_DICT = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41}


def get_ahp_weights(matrix: np.ndarray) -> tuple[np.ndarray, float, float]:
    n = matrix.shape[0]
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    max_index = np.argmax(np.real(eigenvalues))
    lambda_max = np.real(eigenvalues[max_index])

    weights = np.real(eigenvectors[:, max_index])
    weights = weights / np.sum(weights)

    ci = (lambda_max - n) / (n - 1)
    ri = RI_DICT.get(n, 1.49)
    cr = ci / ri if ri > 0 else 0

    return weights, ci, cr


def input_comparison_matrix(items: list[str], prompt_msg: str) -> np.ndarray:
    n = len(items)
    while True:
        print(f"\n{prompt_msg}")
        print(
            "Используйте шкалу Саати (1-9). Если первый элемент хуже, вводите дробь, например 0.2."
        )
        matrix = np.ones((n, n))

        for i in range(n):
            for j in range(i + 1, n):
                try:
                    val = float(
                        input(f"Сравните '{items[i]}' относительно '{items[j]}': ")
                    )
                    matrix[i, j] = val
                    matrix[j, i] = 1.0 / val
                except ValueError:
                    print("Некорректный ввод, по умолчанию установлено 1.0")
                    matrix[i, j] = 1.0
                    matrix[j, i] = 1.0

        weights, ci, cr = get_ahp_weights(matrix)
        print(f"CR (Отношение согласованности) = {cr:.4f}")

        if cr <= 0.1:
            return weights
        else:
            print(
                "Отношение согласованности CR > 0.1. Суждения не согласованы! Повторите ввод матрицы."
            )


def main_ahp():
    print("--- Метод Анализа Иерархий (AHP) ---")
    goal = "Выбор СУБД для микросервиса"
    criteria = [
        "Производительность",
        "Стоимость",
        "Масштабируемость",
        "Простота",
    ]
    alternatives = [
        "PostgreSQL",
        "MongoDB",
        "Redis",
        "Cassandra",
        "MySQL",
        "DynamoDB",
    ]

    print(f"\nШаг 1: Оценка важности критериев относительно цели '{goal}'")
    criteria_weights = input_comparison_matrix(criteria, "Сравнение критериев:")

    alt_weights_matrix = np.zeros((len(criteria), len(alternatives)))
    for i, criterion in enumerate(criteria):
        print(f"\nШаг 2.{i+1}: Оценка альтернатив по критерию '{criterion}'")
        alt_weights_matrix[i] = input_comparison_matrix(
            alternatives, f"Сравнение альтернатив ({criterion}):"
        )

    global_weights = np.dot(criteria_weights, alt_weights_matrix)

    print("\nИтоговый рейтинг альтернатив")
    results = sorted(
        zip(alternatives, global_weights), key=lambda x: x[1], reverse=True
    )
    for i, (alt, weight) in enumerate(results):
        print(f"{i+1}. {alt:<15} : {weight:.4f}")

    print(f"\nЛучшая альтернатива: {results[0][0]} с весом {results[0][1]:.4f}")


if __name__ == "__main__":
    main_ahp()
