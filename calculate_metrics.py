import csv

def calc_metrics(file_path, version_name):
    total = 0
    correct = 0
    errors = {}
    categories = {}

    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            cat = row.get("category", "Unknown")
            if cat not in categories:
                categories[cat] = {"total": 0, "correct": 0}
            categories[cat]["total"] += 1

            res = int(row.get("result", 0)) if row.get("result") else 0
            
            if res == 1:
                correct += 1
                categories[cat]["correct"] += 1
            else:
                err = row.get("error_type", "Unknown")
                if not err or err.strip() == "": err = "Unknown"
                errors[err] = errors.get(err, 0) + 1

    accuracy = (correct / total) * 100 if total > 0 else 0
    
    print(f"\n=== МЕТРИКИ ДЛЯ {version_name} ===")
    print(f"Всего тестов: {total}")
    print(f"Correctness (Accuracy): {accuracy:.1f}%")
    print(f"Hallucination Rate: {(errors.get('Hallucination', 0) / total * 100):.1f}%")
    
    print("\n--- По категориям ---")
    for cat, data in categories.items():
        acc = (data['correct'] / data['total'] * 100) if data['total'] > 0 else 0
        print(f"{cat}: {acc:.1f}%")

    print("\n--- Типы ошибок ---")
    for err, count in sorted(errors.items(), key=lambda x: x[1], reverse=True):
        print(f"{err}: {count} шт. ({count/total*100:.1f}%)")

if __name__ == "__main__":
    calc_metrics("results_v2_graded.csv", "ВЕРСИЯ V2")
