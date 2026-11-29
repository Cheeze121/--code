import csv, os, sys
from core import DATA_DIR

N_ITEMS = 10


def to_scores(line):
    scores = []
    for cell in line:
        try:
            scores.append(int(float(cell)))
        except ValueError:
            pass
    return scores[-N_ITEMS:]


def main(reverse):
    rows = []
    with open(os.path.join(DATA_DIR, "form_responses.csv"), encoding="utf-8-sig") as f:
        for line in csv.reader(f):
            scores = to_scores(line)
            if len(scores) != N_ITEMS:
                continue
            if not all(1 <= v <= 10 for v in scores):
                print("[ERROR] 1~10 밖의 값이 있어 건너뜀:", line)
                continue
            if reverse:
                scores = [11 - v for v in scores]
            rows.append(scores)

    with open(os.path.join(DATA_DIR, "survey_responses.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([f"[V{i:02d}]" for i in range(1, N_ITEMS + 1)])
        writer.writerows(rows)


if __name__ == "__main__":
    main("--reverse" in sys.argv)
