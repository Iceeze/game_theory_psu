import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

np.random.seed(42)


def solve_game_linprog(
    payoff_matrix: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    n_rows, n_cols = payoff_matrix.shape

    min_val = np.min(payoff_matrix)
    shift = abs(min_val) + 1 if min_val <= 0 else 0
    A = payoff_matrix + shift

    # Стратегия игрока 1 (строки)
    c1 = np.ones(n_rows)
    A_ub1 = -A.T
    b_ub1 = -np.ones(n_cols)
    res1 = linprog(c1, A_ub=A_ub1, b_ub=b_ub1, bounds=(0, None), method="highs")
    if not res1.success:
        raise RuntimeError(f"ЛП для игрока 1: {res1.message}")

    v_shifted = 1.0 / np.sum(res1.x)
    strategy1 = res1.x * v_shifted

    # Стратегия игрока 2 (столбцы)
    c2 = -np.ones(n_cols)
    A_ub2 = A
    b_ub2 = np.ones(n_rows)
    res2 = linprog(c2, A_ub=A_ub2, b_ub=b_ub2, bounds=(0, None), method="highs")
    if not res2.success:
        raise RuntimeError(f"ЛП для игрока 2: {res2.message}")

    strategy2 = res2.x / np.sum(res2.x)

    game_value = v_shifted - shift
    return game_value, strategy1, strategy2


def brown_robinson_method(matrix: np.ndarray, iterations: int = 5000) -> None:
    n, m = matrix.shape

    x_wins = np.zeros(n)
    y_losses = np.zeros(m)

    p1_freq = np.zeros(n)
    p2_freq = np.zeros(m)

    lower_bounds = []
    upper_bounds = []

    p1_choice = np.random.randint(n)
    p2_choice = np.random.randint(m)

    for i in range(1, iterations + 1):
        p1_freq[p1_choice] += 1
        p2_freq[p2_choice] += 1

        y_losses += matrix[p1_choice, :]
        x_wins += matrix[:, p2_choice]

        lower_bound = np.min(y_losses) / i
        upper_bound = np.max(x_wins) / i

        lower_bounds.append(lower_bound)
        upper_bounds.append(upper_bound)

        p1_choice = np.argmax(x_wins)
        p2_choice = np.argmin(y_losses)

    p1_strategy = p1_freq / iterations
    p2_strategy = p2_freq / iterations
    game_value_approx = (lower_bounds[-1] + upper_bounds[-1]) / 2

    print("Метод Брауна-Робинсона:")
    print(f"Приближенная цена игры: {game_value_approx:.4f}")
    print(f"Стратегия Игрока 1: {np.round(p1_strategy, 3)}")
    print(f"Стратегия Игрока 2: {np.round(p2_strategy, 3)}")

    exact_val, s1, s2 = solve_game_linprog(matrix)
    print("\nМетод Линейного Программирования:")
    print(f"Стратегия Игрока 1: {np.round(s1, 3)}")
    print(f"Стратегия Игрока 2: {np.round(s2, 3)}")
    print(f"Точная цена игры: {exact_val:.4f}")

    plt.figure(figsize=(10, 6))
    plt.plot(lower_bounds, label="Нижняя цена (Максимин)", color="blue", alpha=0.7)
    plt.plot(upper_bounds, label="Верхняя цена (Минимакс)", color="red", alpha=0.7)
    plt.axhline(y=exact_val, color="green", linestyle="--", label="Точная цена (ЛП)")
    plt.title("Сходимость метода Брауна-Робинсона")
    plt.xlabel("Итерация")
    plt.ylabel("Цена игры")
    plt.legend()
    plt.grid(True)
    plt.savefig("lab1/brown_robinson.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    A = np.random.randint(-100, 101, size=(12, 15))
    print(f"Матрица выигрышей A ({A.shape[0]}x{A.shape[1]}):")
    print(A)
    brown_robinson_method(A, iterations=5000)
