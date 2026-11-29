import os, random, sys
import numpy as np
import pandas as pd
import config
from core import (DATA_DIR, DAYS, FEATURES, Distance, day_features, decode, describe_day, encode,
                  is_fixed, get_kind, load_timetable, get_paths)

N_VIRTUAL = 15   # 가상 시간표 개수
N_PERIODS = 7    # 하루 교시 수
REF_CLS = "2"    # 가상 시간표는 2-2 교실에서 출발한다고 봄


##################################
#                                #
#        Virtual schedule        #
#                                #
##################################
def random_day(pool, science, rng):
    day = {}
    for p in range(1, N_PERIODS+1):
        prev = day.get(p-1)
        if prev and rng.random() < 0.3 and list(day.values()).count(prev) < 2:
            day[p] = prev   # 블록수업 (앞 교시 과목 한 번 더)
        else:
            if science and rng.random() < 0.4:
                src = science
            else:
                src = pool
            # Logic : 하루에 같은 과목은 2번까지만
            cand = [s for s in src if list(day.values()).count(s) < 2]
            if not cand:
                cand = pool
            day[p] = rng.choice(cand)
    return day


def pick_virtual(tt, real, dist, rng):
    # Logic : 무작위 하루 600개 중에서 특성 상관이 가장 낮은 15개 조합 찾기
    pool = sorted({s for day in tt.values() for s in day.values() if not is_fixed(s)})
    science = [s for s in pool if get_kind(s) == "science"]

    cands = []
    for _ in range(600):
        cands.append(random_day(pool, science, rng))

    feats = []
    for d in cands:
        f = day_features(d, REF_CLS, dist)
        feats.append([f[name] for name in FEATURES])
    feats = np.array(feats, float)

    best = None
    best_score = -1
    for _ in range(4000):
        idx = rng.sample(range(len(cands)), N_VIRTUAL)
        X = np.vstack([real, feats[idx]])
        if (X.std(axis=0) == 0).any():   # 값이 하나뿐인 특성이 있으면 상관계수 계산 불가
            continue
        score = np.linalg.det(np.corrcoef(X.T))   # 상관이 낮을수록 1에 가까움
        if score > best_score:
            best = idx
            best_score = score

    return [cands[i] for i in best]


##################################
#                                #
#          Survey form           #
#                                #
##################################
def write_form(items, dist, path):
    L = ["# 피로도 설문 (구글 폼에 그대로 옮기기)", "",
         "- 모든 피로도 문항은 **선형 배율 1~10** (1 = 전혀 안 힘듦, 10 = 매우 힘듦)",
         "- 질문 제목은 대괄호 코드로 시작해야 한다. 예: `[V01] 이 하루는 얼마나 힘들까요?`",
         "- 첫 질문 제목은 `반` (객관식 1 / 2 / 3). 답에 따라 그 반의 섹션으로 이동시킨다.",
         "- 응답 → 스프레드시트 → CSV로 내려받아 `data/survey_responses.csv`로 저장", ""]

    for c in config.CLASSES:
        L += [f"## 섹션: 2학년 {c}반 — 이번 학기 평소 요일별 피로도", ""]
        for it in items:
            if it["type"] == "real" and it["cls"] == c:
                L += [f"**[{it['item_id']}] 평소 {it['item_id'][-1]}요일은 얼마나 힘든가요?**", ""]

    L += ["## 섹션: 가상 시간표 (전원 응답) — 2-2 교실에서 출발한다고 생각하고 답하기", ""]
    for it in items:
        if it["type"] == "virtual":
            text = describe_day(decode(it["schedule"]), REF_CLS, dist)
            L += [f"**[{it['item_id']}] 이 시간표의 하루는 얼마나 힘들까요?**", "", "```", text, "```", ""]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


##################################
#                                #
#              Main              #
#                                #
##################################
def make_item(item_id, typ, cls, day, dist):
    item = {"item_id": item_id, "type": typ, "cls": cls, "schedule": encode(day)}
    item.update(day_features(day, cls, dist))
    return item


def main(fake):
    tt_path, items_path, _, out_dir = get_paths(fake)
    tt = load_timetable(tt_path)
    dist = Distance()
    rng = random.Random(config.RANDOM_STATE)

    # Logic : 실제 시간표 문항 (반 x 요일)
    items = []
    for (c, d) in sorted(tt.keys()):
        items.append(make_item(f"R{c}-{DAYS[d]}", "real", c, tt[(c, d)], dist))
    real = np.array([[it[f] for f in FEATURES] for it in items], float)

    # Logic : 가상 시간표 문항 (이미 배포한 가상 문항이 있으면 그대로 사용)
    prefix = "FAKE_" if fake else ""
    virt_path = os.path.join(DATA_DIR, prefix + "virtual_items.csv")
    if os.path.exists(virt_path):
        chosen = [decode(s) for s in pd.read_csv(virt_path)["schedule"]]
    else:
        chosen = pick_virtual(tt, real, dist, rng)
        pd.DataFrame({
            "item_id": [f"V{n:02d}" for n in range(1, N_VIRTUAL+1)],
            "schedule": [encode(d) for d in chosen],
        }).to_csv(virt_path, index=False)

    for n, day in enumerate(chosen, 1):
        items.append(make_item(f"V{n:02d}", "virtual", REF_CLS, day, dist))

    df = pd.DataFrame(items)
    df.to_csv(items_path, index=False)
    write_form(items, dist, os.path.join(out_dir, "survey_form.md"))


if __name__ == "__main__":
    main("--fake" in sys.argv)
