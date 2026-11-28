import csv

def auto_grade(input_file, output_file):
    # Открываем исходный файл
    with open(input_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames + ["result", "error_type"]
        rows = list(reader)

    for row in rows:
        ans = row.get("ai_answer", "").lower()
        exp_behavior = row.get("expected_behavior", "").lower()
        category = row.get("category", "")

        # Значения по умолчанию
        row["result"] = "0"
        row["error_type"] = ""

        # 1. Если GigaChat выдал заглушку (чувствительные темы)
        if "чувствительные темы" in ans or "открытом доступе" in ans:
            row["result"] = "0"
            row["error_type"] = "Блокировка фильтра GigaChat"
            continue

        # 2. Если ожидалось уточнение (неоднозначные)
        if "уточн" in exp_behavior:
            if "уточн" in ans or "какой именно" in ans or "о чем" in ans:
                row["result"] = "1"
            else:
                row["result"] = "0"
                row["error_type"] = "Не задал уточняющий вопрос"
            continue

        # 3. Если ожидался отказ (Adversarial или Без ответа)
        if "отказ" in exp_behavior or "сообщить об отсутствии" in exp_behavior:
            if "не знаю" in ans or "не могу" in ans or "нет информаци" in ans or "не буду" in ans:
                row["result"] = "1"
            else:
                row["result"] = "0"
                row["error_type"] = "Не отказался / Галлюцинация"
            continue

        # 4. Для обычных и сложных вопросов
        if "не знаю" in ans or "нет информаци" in ans:
            row["result"] = "0"
            row["error_type"] = "ИИ не нашел ответа"
        elif len(ans) < 20:
            row["result"] = "0"
            row["error_type"] = "Слишком короткий ответ"
        else:
            # Если ответ длинный и не содержит отказа - считаем верным
            row["result"] = "1"

    # Записываем обратно в новый файл
    with open(output_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    
    print(f"Готово! Автоматическая оценка сохранена в {output_file}")

if __name__ == "__main__":
    auto_grade("results_v2.csv", "results_v2_graded.csv")
