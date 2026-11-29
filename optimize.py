import collections, copy, json, os, random, sys
import pandas as pd
import config
from core import (DATA_DIR, FEATURES, LABEL, Distance, is_adjacent, day_features, is_fixed, load_timetable,
                  get_paths, get_room, get_subject, get_teacher, save_timetable, week_table)

STEPS = 50000
RESTARTS = 30
SHAKE = 40
PAIR_RATE = 0.3


##################################
#                                #
#             Model              #
#                                #
##################################
def load_model(out_dir):
    with open(os.path.join(out_dir, "model.json"), encoding="utf-8") as f:
        model = json.load(f)

    coef = {}
    for name, value in model["coef"].items():
        if value < 0:
            print(f"※ {LABEL[name]} 계수가 음수({value:.3f}) → 0으로 두고 최적화")
        coef[name] = max(value, 0.0)
    return coef, model["intercept"]


def make_scorer(coef, intercept, dist):
    def score(lessons, cls):
        f = day_features(lessons, cls, dist)
        total = 0
        for name in FEATURES:
            total += coef[name] * f[name]
        return intercept + total
    return score


##################################
#                                #
#          Constraints           #
#                                #
##################################
def block_counts(tt, cls):
    cnt = collections.Counter()
    for (c, d), day in tt.items():
        if c != cls:
            continue
        for p in day:
            if p+1 in day and is_adjacent(p, p+1) and day[p] == day[p+1]:
                cnt[day[p]] += 1
    return cnt


class Constraints:
    def __init__(self, tt):
        self.homerooms = set(config.HOMEROOM.values())
        self.busy = set()
        busy_path = os.path.join(DATA_DIR, "teacher_busy.csv")
        if os.path.exists(busy_path):
            for row in pd.read_csv(busy_path).itertuples():
                self.busy.add((row.teacher, int(row.day), int(row.period)))

        self.cap_subj = collections.Counter()
        self.cap_room = collections.Counter()
        for d in range(5):
            for p in range(1, 12):
                subj, room, _ = self.usage(tt, d, p)
                for k, v in subj.items():
                    self.cap_subj[k] = max(self.cap_subj[k], v)
                for k, v in room.items():
                    self.cap_room[k] = max(self.cap_room[k], v)

        self.blocks = {}
        for c in config.CLASSES:
            self.blocks[c] = block_counts(tt, c)

        self.day_cap = collections.Counter()
        for (c, _), day in tt.items():
            for s, n in collections.Counter(get_subject(x) for x in day.values()).items():
                self.day_cap[(c, s)] = max(self.day_cap[(c, s)], n)

    def usage(self, tt, d, p):
        subj = collections.Counter()
        room = collections.Counter()
        teach = collections.Counter()
        for c in config.CLASSES:
            s = tt.get((c, d), {}).get(p)
            if s is None:
                continue

            t = get_teacher(s)
            if t:
                teach[t] += 1
                if (t, d, p) in self.busy:
                    teach[t] += 1
            else:
                subj[s] += 1

            r = get_room(s, c)
            if r not in self.homerooms:
                room[r] += 1
        return subj, room, teach

    def ok(self, tt, cls, slots):
        for d, p in slots:
            subj, room, teach = self.usage(tt, d, p)
            for v in teach.values():
                if v > 1:
                    return False
            for k, v in subj.items():
                if v > max(self.cap_subj[k], 1):
                    return False
            for k, v in room.items():
                if v > max(self.cap_room[k], 1):
                    return False

        for d in {d for d, _ in slots}:
            for s, n in collections.Counter(get_subject(x) for x in tt[(cls, d)].values()).items():
                if n > self.day_cap[(cls, s)]:
                    return False

        if config.KEEP_BLOCKS and block_counts(tt, cls) != self.blocks[cls]:
            return False
        return True

    def violations(self, tt):
        count = 0
        for c in config.CLASSES:
            for d in range(5):
                for p in tt.get((c, d), {}):
                    if not self.ok(tt, c, [(d, p)]):
                        count += 1
        return count


##################################
#                                #
#             Search             #
#                                #
##################################
def climb(tt0, score, cons, rng, steps, shake=0):
    tt = copy.deepcopy(tt0)

    movable = {}
    for c in config.CLASSES:
        movable[c] = []
        for (cc, d), day in tt.items():
            if cc != c:
                continue
            for p, s in day.items():
                if not is_fixed(s):
                    movable[c].append((d, p))

    pairs = {}
    for c in config.CLASSES:
        pairs[c] = []
        for (d, p) in movable[c]:
            if (d, p + 1) in movable[c] and is_adjacent(p, p + 1):
                pairs[c].append((d, p))

    cur = {}
    for key, day in tt.items():
        cur[key] = score(day, key[0])

    for step in range(shake + steps):
        c = rng.choice(config.CLASSES)
        if rng.random() < PAIR_RATE and len(pairs[c]) >= 2:
            (d1, p1), (d2, p2) = rng.sample(pairs[c], 2)
            if d1 == d2 and abs(p1 - p2) < 2:
                continue
            swaps = [((d1, p1), (d2, p2)), ((d1, p1 + 1), (d2, p2 + 1))]
        else:
            swaps = [tuple(rng.sample(movable[c], 2))]

        same = True
        for (da, pa), (db, pb) in swaps:
            if tt[(c, da)][pa] != tt[(c, db)][pb]:
                same = False
        if same:
            continue

        for (da, pa), (db, pb) in swaps:
            tt[(c, da)][pa], tt[(c, db)][pb] = tt[(c, db)][pb], tt[(c, da)][pa]

        slots = []
        for sw in swaps:
            slots.extend(sw)

        if cons.ok(tt, c, slots):
            new = {}
            for d in {d for d, _ in slots}:
                new[(c, d)] = score(tt[(c, d)], c)

            new_sum = sum(new.values())
            old_sum = sum(cur[k] for k in new)

            if step < shake or new_sum < old_sum - 1e-9:
                cur.update(new)
                continue

        for (da, pa), (db, pb) in reversed(swaps):
            tt[(c, da)][pa], tt[(c, db)][pb] = tt[(c, db)][pb], tt[(c, da)][pa]

    return tt, sum(cur.values())


def summary(tt, score, dist):
    feats = []
    scores = []
    for (c, _), day in tt.items():
        feats.append(day_features(day, c, dist))
        scores.append(score(day, c))

    return {
        "예측 피로도 합": sum(scores),
        "가장 힘든 날의 예측 피로도": max(scores),
        "총 이동거리": sum(x["move"] for x in feats),
        "과학 최대 연강": max(x["sci_run"] for x in feats),
        "과학 3연강 이상인 날 수": sum(x["sci_run"] >= 3 for x in feats),
        "1교시 이론인 날 수": sum(x["p1_theory"] for x in feats),
        "5교시 이론인 날 수": sum(x["p5_theory"] for x in feats),
    }


def subjects_of(tt, cls):
    subjects = []
    for (c, _), day in tt.items():
        if c == cls:
            subjects.extend(day.values())
    return sorted(subjects)


##################################
#                                #
#              Main              #
#                                #
##################################
def main(fake):
    tt_path, _, _, out_dir = get_paths(fake)
    tt0 = load_timetable(tt_path)
    dist = Distance()
    rng = random.Random(config.RANDOM_STATE)

    coef, intercept = load_model(out_dir)
    score = make_scorer(coef, intercept, dist)
    cons = Constraints(tt0)

    best = None
    best_score = float("inf")
    for r in range(RESTARTS):
        shake = 0 if r == 0 else SHAKE
        tt, s = climb(tt0, score, cons, rng, STEPS, shake)
        if s < best_score:
            best = tt
            best_score = s
    save_timetable(best, os.path.join(out_dir, "optimized_timetable.csv"))

    before = summary(tt0, score, dist)
    after = summary(best, score, dist)
    title = "# 현재 시간표 vs 생성 시간표"
    if fake:
        title += " (※ 가짜 테스트 데이터)"
    L = [title, "", "| 지표 | 현재 | 생성 | 변화 |", "| --- | --- | --- | --- |"]
    for k in before:
        b = before[k]
        a = after[k]
        if b:
            L.append(f"| {k} | {b:.2f} | {a:.2f} | {(a - b) / b * 100:+.1f}% |")
        else:
            L.append(f"| {k} | {b} | {a} | - |")

    same_hours = True
    for c in config.CLASSES:
        if subjects_of(tt0, c) != subjects_of(best, c):
            same_hours = False

    L += ["", f"- 제약 위반: 현재 {cons.violations(tt0)}건, 생성 {cons.violations(best)}건",
          f"- 과목별 시수 동일: {same_hours}", ""]
    for c in config.CLASSES:
        L += [f"## 2학년 {c}반 — 현재", "", week_table(tt0, c), "",
              f"## 2학년 {c}반 — 생성", "", week_table(best, c), ""]
    text = "\n".join(L)
    with open(os.path.join(out_dir, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(text)

    flip = rng.random() < 0.5
    if flip:
        A, B = best, tt0
    else:
        A, B = tt0, best

    sections = []
    for c in config.CLASSES:
        sections.append(f"## 2학년 {c}반\n\n**시간표 A**\n\n{week_table(A, c)}\n\n**시간표 B**\n\n{week_table(B, c)}")
    with open(os.path.join(out_dir, "blind_AB.md"), "w", encoding="utf-8") as f:
        f.write("# 어느 시간표가 더 마음에 드나요?\n\n" + "\n\n".join(sections))
    with open(os.path.join(out_dir, "blind_key.txt"), "w", encoding="utf-8") as f:
        f.write(f"생성 시간표 = {'A' if flip else 'B'}\n")


if __name__ == "__main__":
    main("--fake" in sys.argv)
