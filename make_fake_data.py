import random, sys
import numpy as np
import pandas as pd
import config
from core import FEATURES, get_paths

USAGE = """사용법:
  python make_fake_data.py timetable   -> data/FAKE_timetable.csv (가짜 시간표)
  python make_survey.py --fake         -> 가짜 시간표로 문항 생성
  python make_fake_data.py responses   -> data/FAKE_survey_responses.csv (가짜 응답 60명)
  python train.py --fake / optimize.py --fake / sensitivity.py --fake"""

TRUE = {"move": 0.03, "sci_run": 0.7, "blocks": 0.3, "p1_theory": 0.5, "p5_theory": 0.8}   # 가짜 정답 계수
HOURS = {
    "AP일반물리Ⅰ": 4, "AP일반화학": 4, "AP일반생물학": 4, "지구과학": 3, "심화수학": 5, "통합사회2": 2,
    "영어 독해와 작문": 3, "문학": 3, "정보과학": 2, "체육": 2, "음악": 1, "창체": 2,
}


def fake_timetable(path):
    rng = random.Random(1)
    rows = []

    order = []
    for subject, hours in HOURS.items():
        if subject == "창체":
            continue
        for _ in range(hours):
            order.append(subject)

    for cls in config.CLASSES:
        while True:
            rng.shuffle(order)
            slots = []
            for d in range(5):
                for p in range(1, 8):
                    if (d, p) not in [(2, 6), (2, 7)]:
                        slots.append((d, p))
            mine = dict(zip(slots, order))

            overlap = False
            for (d, p), subject in mine.items():
                for r in rows:
                    if r[1] == d and r[2] == p and r[3] == subject:
                        overlap = True
            if not overlap:
                break

        for (d, p), subject in mine.items():
            rows.append((cls, d, p, subject))
        rows.append((cls, 2, 6, "창체"))
        rows.append((cls, 2, 7, "창체"))

    df = pd.DataFrame(rows, columns=["cls", "day", "period", "subject"])
    df.sort_values(["cls", "day", "period"]).to_csv(path, index=False)


def fake_responses(items_path, path, n=60):
    rng = np.random.default_rng(0)
    items = pd.read_csv(items_path, dtype={"cls": str})
    rows = []

    for i in range(n):
        cls = config.CLASSES[i % 3]
        bias = rng.normal(0, 0.8)
        row = {"타임스탬프": "FAKE", "반": cls}

        for item in items.itertuples():
            if item.type == "real":
                continue
            total = 0
            for f in FEATURES:
                total += TRUE[f] * getattr(item, f)
            y = 2.0 + bias + total + rng.normal(0, 1.0)
            row[f"[{item.item_id}] 얼마나 힘든가요?"] = int(np.clip(round(y), 1, 10))

        rows.append(row)

    pd.DataFrame(rows).to_csv(path, index=False)


def main():
    tt_path, items_path, resp_path, _ = get_paths(fake=True)

    if sys.argv[1:] == ["timetable"]:
        fake_timetable(tt_path)
    elif sys.argv[1:] == ["responses"]:
        fake_responses(items_path, resp_path)
    else:
        raise SystemExit(USAGE)


if __name__ == "__main__":
    main()
