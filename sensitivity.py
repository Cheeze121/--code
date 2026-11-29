import os, sys
from core import FEATURES, Distance, load_timetable, get_paths
from optimize import make_scorer
from train import build_dataset, fit_linear

SETTINGS = [(2, 1), (1, 1), (3, 1), (2, 0), (2, 3), (1, 0)] 


def total_score(tt, score):
    total = 0
    for (c, _), day in tt.items():
        total += score(day, c)
    return total


def main(fake):
    tt_path, items_path, resp_path, out_dir = get_paths(fake)
    cur = load_timetable(tt_path)
    new = load_timetable(os.path.join(out_dir, "optimized_timetable.csv"))

    L = ["# 지도 가중치 민감도", "",
         "| 계단 | 동간 | 테스트 R² | 현재 예측 피로도 합 | 생성 예측 피로도 합 | 변화 |",
         "| --- | --- | --- | --- | --- | --- |"]

    for floor, transfer in SETTINGS:
        dist = Distance(floor, transfer)
        _, lin, _ = fit_linear(build_dataset(items_path, resp_path, dist))

        coef = {}
        for k in FEATURES:
            coef[k] = max(lin["coef"][k], 0)
        score = make_scorer(coef, lin["intercept"], dist)

        b = total_score(cur, score)
        a = total_score(new, score)
        L.append(f"| {floor} | {transfer} | {lin['test_r2']:.3f} | {b:.2f} | {a:.2f} | {(a - b) / b * 100:+.1f}% |")

    text = "\n".join(L)
    with open(os.path.join(out_dir, "sensitivity.md"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main("--fake" in sys.argv)
