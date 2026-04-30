import numpy as np
from scipy.optimize import linprog

np.random.seed(42)


def solve_stackelberg_security_game():
    N = 6  # Количество узлов
    B = 100.0  # Бюджет защитника

    V = np.random.uniform(50, 200, N)  # Ценность
    C = np.random.uniform(10, 40, N)  # Стоимость защиты
    P_succ_def = np.random.uniform(0.1, 0.3, N)  # Вер. успеха при защите
    P_succ_no_def = np.random.uniform(0.7, 0.9, N)  # Вер. успеха без защиты

    print("--- Параметры сети ---")
    for i in range(N):
        print(
            f"Узел {i+1}: Ценность={V[i]:.1f}, Стоимость защиты={C[i]:.1f}, "
            f"P(атаки|защита)={P_succ_def[i]:.2f}, P(атаки|без_защиты)={P_succ_no_def[i]:.2f}"
        )

    # Формулировка ЛП
    c = np.zeros(N + 1)
    c[-1] = 1.0  # Минимизируем z

    A_ub = np.zeros((N + 1, N + 1))
    b_ub = np.zeros(N + 1)

    for k in range(N):
        A_ub[k, k] = -V[k] * (P_succ_no_def[k] - P_succ_def[k])
        A_ub[k, -1] = -1.0
        b_ub[k] = -V[k] * P_succ_no_def[k]

    # Ограничение бюджета: sum(C_i * p_i) <= B
    A_ub[N, :N] = C
    A_ub[N, -1] = 0.0
    b_ub[N] = B

    bounds = [(0, 1) for _ in range(N)] + [(0, None)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    if res.success:
        optimal_p = res.x[:N]
        expected_damage = res.x[-1]

        damages = [
            V[k]
            * (optimal_p[k] * P_succ_def[k] + (1 - optimal_p[k]) * P_succ_no_def[k])
            for k in range(N)
        ]
        attacker_target = np.argmax(damages)

        print("\nРезультаты (Равновесие Штакельберга):")
        print(f"Оптимальные вероятности защиты: {np.round(optimal_p, 3)}")
        print(f"Минимаксный ожидаемый ущерб по модели: {expected_damage:.2f}")
        print(f"Ожидаемый ущерб по всем узлам: {np.round(damages, 2)}")
        print(f"Фактический макс. ущерб по узлам: {np.max(damages):.2f}")
        print(
            f"Атакующий выберет узел: {attacker_target + 1} (ущерб {damages[attacker_target]:.2f})"
        )
    else:
        print("Не удалось найти решение.")


if __name__ == "__main__":
    solve_stackelberg_security_game()
