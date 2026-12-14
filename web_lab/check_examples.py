"""C.组员二：本地网页演示所用样例的接口冒烟测试。"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from .app import predict

EXAMPLES = Path(__file__).resolve().parent / "examples"
RESULTS = Path(__file__).resolve().parent / "results"

CASES = [
    ("correct_horse.png", "马", "马"),
    ("correct_ship.png", "船", "船"),
    ("wrong_bird_pred_airplane.png", "鸟", "飞机"),
    ("wrong_car_pred_ship.png", "汽车", "船"),
    ("horse_grayscale.png", "马", "马"),
    ("horse_transparent.png", "马", "马"),
]


def rank(scores):
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def main():
    records = []
    for filename, true_label, expected_top1 in CASES:
        image = Image.open(EXAMPLES / filename)
        scores = predict(image)
        assert len(scores) == 10
        assert abs(sum(scores.values()) - 1.0) < 1e-4
        top3 = rank(scores)[:3]
        assert top3[0][0] == expected_top1, (filename, top3)
        records.append({
            "file": filename,
            "mode": image.mode,
            "size": list(image.size),
            "true_label": true_label,
            "predicted_label": top3[0][0],
            "top3": [
                {"label": label, "probability": probability}
                for label, probability in top3
            ],
        })

    empty_result = predict(None)
    assert empty_result == {}

    RESULTS.mkdir(parents=True, exist_ok=True)
    output = {
        "cases": records,
        "empty_input": empty_result,
    }
    (RESULTS / "example_predictions.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("file | mode | true | predicted | top1 | top2 | top3")
    for record in records:
        top3 = record["top3"]
        print(
            f"{record['file']} | {record['mode']} | {record['true_label']} | "
            f"{record['predicted_label']} | "
            + " | ".join(
                f"{item['label']} {item['probability'] * 100:.4f}%"
                for item in top3
            )
        )
    print("empty_input =>", empty_result)
    print("PASS")


if __name__ == "__main__":
    main()
