from pathlib import Path

import pandas as pd

DATASET_PATH = Path("reports/predictions.csv")
RESULTS_PATH = Path("reports/error_analysis.txt")
NUM_EXAMPLES = 5


def load_predictions():
    df = pd.read_csv(DATASET_PATH)

    df = df.dropna(subset=["text", "true_label", "pred_label"]).copy()

    df["text"] = df["text"].astype(str)
    df["text_length"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()

    return df


def get_errors(df):
    return df[df["true_label"] != df["pred_label"]].copy()


def get_false_positives(df, label):
    return df[(df["pred_label"] == label) & (df["true_label"] != label)].copy()


def get_false_negatives(df, label):
    return df[(df["pred_label"] != label) & (df["true_label"] == label)].copy()


def get_error_statistics(df):
    errors = get_errors(df)
    correct = df[df["true_label"] == df["pred_label"]]

    return {
        "total_samples": len(df),
        "total_errors": len(errors),
        "correct_predictions": len(correct),
        "error_rate": len(errors) / len(df),
        "mean_text_length": df["text_length"].mean(),
        "mean_error_length": errors["text_length"].mean(),
        "mean_correct_length": correct["text_length"].mean(),
    }


def get_class_statistics(df):
    labels = sorted(set(df["true_label"]) | set(df["pred_label"]))

    results = []

    for label in labels:
        fp = get_false_positives(df, label)
        fn = get_false_negatives(df, label)

        results.append(
            {
                "class": label,
                "false_positives": len(fp),
                "false_negatives": len(fn),
            }
        )

    return pd.DataFrame(results)


def get_common_errors(errors):
    return (
        errors.groupby(["true_label", "pred_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )


def format_examples(df, limit=NUM_EXAMPLES):
    if df.empty:
        return "Нет примеров.\n"

    examples = []

    for _, row in df.head(limit).iterrows():
        examples.append(
            f'Текст: {row["text"]}\n'
            f'Истинный класс: {row["true_label"]}\n'
            f'Предсказанный класс: {row["pred_label"]}\n'
        )

    return "\n".join(examples)


def format_statistics(stats):
    return (
        "=== ОБЩАЯ СТАТИСТИКА ===\n\n"
        f'Всего текстов: {stats["total_samples"]}\n'
        f'Всего ошибок: {stats["total_errors"]}\n'
        f'Верных предсказаний: {stats["correct_predictions"]}\n'
        f'Доля ошибок: {stats["error_rate"]:.2%}\n'
        f"Средняя длина всех текстов: "
        f'{stats["mean_text_length"]:.0f}\n'
        f"Средняя длина ошибочных текстов: "
        f'{stats["mean_error_length"]:.0f}\n'
        f"Средняя длина правильно классифицированных текстов: "
        f'{stats["mean_correct_length"]:.0f}\n'
    )


def analyze_class(df, label):
    fp = get_false_positives(df, label)
    fn = get_false_negatives(df, label)

    return (
        f"\n=== CLASS: {label} ===\n\n"
        f"False Positives: {len(fp)}\n"
        f"False Negatives: {len(fn)}\n\n"
        "=== ПРИМЕРЫ FALSE POSITIVES ===\n\n"
        f"{format_examples(fp)}\n"
        "=== ПРИМЕРЫ FALSE NEGATIVES ===\n\n"
        f"{format_examples(fn)}\n"
    )


def generate_observations(df, errors):
    if errors.empty:
        return "Ошибочных предсказаний нет.\n"

    common_errors = get_common_errors(errors)
    most_common = common_errors.iloc[0]

    observations = [
        f"Наиболее частая ошибка: "
        f'{most_common["true_label"]} -> '
        f'{most_common["pred_label"]}. '
        f'Количество: {most_common["count"]}.'
    ]

    mean_error_length = errors["text_length"].mean()
    mean_total_length = df["text_length"].mean()

    difference = mean_error_length - mean_total_length

    observations.append(f"Разница средней длины ошибочных текстов " f"и всех текстов: {difference:+.1f} символов.")

    if "ft_confidence" in errors.columns:
        observations.append(f"Средняя уверенность модели при ошибках: " f'{errors["ft_confidence"].mean():.4f}.')

    return "\n".join(observations)


def generate_report(df):
    errors = get_errors(df)
    stats = get_error_statistics(df)
    class_stats = get_class_statistics(df)
    common_errors = get_common_errors(errors)

    sections = [
        "=== АНАЛИЗ ОШИБОК ===\n",
        format_statistics(stats),
        "\n=== СТАТИСТИКА ПО КЛАССАМ ===\n",
        class_stats.to_string(index=False),
        "\n=== НАИБОЛЕЕ ЧАСТЫЕ ОШИБКИ ===\n",
        common_errors.to_string(index=False),
    ]

    labels = sorted(set(df["true_label"]) | set(df["pred_label"]))

    for label in labels:
        sections.append(analyze_class(df, label))

    sections.append("\n=== НАБЛЮДЕНИЯ ===\n")
    sections.append(generate_observations(df, errors))

    return "\n".join(sections)


def save_report(report):
    RESULTS_PATH.write_text(report, encoding="utf-8")


def main():
    df = load_predictions()

    if df.empty:
        raise ValueError("Dataset is empty")

    report = generate_report(df)

    print(report)

    save_report(report)

    errors = get_errors(df)

    errors.to_csv(
        "reports/classification_errors.csv",
        index=False,
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
