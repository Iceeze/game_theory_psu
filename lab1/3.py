import numpy as np
import graphviz


def calculate_tree_metrics():
    tree_data = {
        "Быстрый релиз": [
            ("Стабильная нагрузка", 0.6, "Успех", 5000),
            ("Пиковая нагрузка", 0.3, "Частичный успех", 1500),
            ("Сбой зависимости", 0.1, "Провал", -3000),
        ],
        "Тестирование": [
            ("Стабильная нагрузка", 0.8, "Успех", 3000),
            ("Пиковая нагрузка", 0.15, "Частичный успех", 1000),
            ("Сбой зависимости", 0.05, "Провал", -1000),
        ],
        "Отмена": [("Стабильная нагрузка", 1.0, "Статус-кво", 0)],
    }

    dot = graphviz.Digraph("DecisionTree", format="png")
    dot.attr(rankdir="LR")
    dot.node("Root", "Решение менеджера", shape="box")

    results = {}

    for strategy, scenarios in tree_data.items():
        dot.node(strategy, strategy, shape="box")
        dot.edge("Root", strategy)

        emv = 0.0
        values = []
        probs = []

        for state, prob, result, payoff in scenarios:
            state_node = f"{strategy}_{state}"
            result_node = f"{strategy}_{state}_{result}"

            dot.node(state_node, f"{state}\np={prob}", shape="ellipse")
            dot.node(result_node, f"{result}\n$ {payoff}", shape="plaintext")

            dot.edge(strategy, state_node)
            dot.edge(state_node, result_node)

            emv += prob * payoff
            values.append(payoff)
            probs.append(prob)

        # Расчет риска (среднеквадратичное отклонение σ)
        variance = sum(p * (v - emv) ** 2 for p, v in zip(probs, values))
        sigma = np.sqrt(variance)

        results[strategy] = {"EMV": emv, "Sigma": sigma}

    print(f"{'Стратегия':<20} | {'EMV ($)':<10} | {'Риск σ ($)':<10}")
    print("-" * 45)
    for s, metrics in results.items():
        print(f"{s:<20} | {metrics['EMV']:<10.2f} | {metrics['Sigma']:<10.2f}")

    # Выбор стратегии: максимизация EMV с учетом терпимости к риску
    print("\nОбоснование выбора:")
    print(
        "Стратегия 'Тестирование' является оптимальной, так как она предлагает существенную ожидаемую прибыль (EMV) при значительно сниженном риске (σ) по сравнению с 'Быстрым релизом'."
    )

    dot.render("lab1/decision_tree", view=False)


if __name__ == "__main__":
    calculate_tree_metrics()
