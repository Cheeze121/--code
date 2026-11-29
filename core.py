import heapq, json, os
import pandas as pd
import config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

DAYS = ["월", "화", "수", "목", "금"]
FEATURES = ["move", "sci_run", "blocks", "p1_theory", "p5_theory"]
LABEL = {
    "move": "이동거리",
    "sci_run": "과학 최대 연강",
    "blocks": "블록수업 수",
    "p1_theory": "1교시 이론",
    "p5_theory": "5교시 이론",
    "fatigue": "피로도",
}
OFFSET = {"m": 0.0, "c": -0.5, "e": 0.5}   # (m: 본관, c: 창의융합동, e: 실험동)
SEP = "@"


##################################
#                                #
#              Map               #
#                                #
##################################
def get_building(node):
    if node[0] in OFFSET:
        return node[0]
    return "o"


def get_height(node):
    if node[0] in OFFSET and node[1].isdigit():
        return int(node[1]) + OFFSET[node[0]]
    return None


class Distance:

    def __init__(self, floor=None, transfer=None):
        if floor is None:
            floor = config.FLOOR
        if transfer is None:
            transfer = config.TRANSFER

        with open(os.path.join(DATA_DIR, "topology_map.json"), encoding="utf-8") as f:
            raw = json.load(f)
        with open(os.path.join(DATA_DIR, "map_node_info.json"), encoding="utf-8") as f:
            node_info = json.load(f)

        self.names = {}
        for node in node_info:
            self.names[node] = node_info[node]["name"]

        self.graph = {}
        for u in raw:
            for v in raw[u]:
                acc = raw[u][v]["accessibility"]   # 0: 계단, 1: 복도, 2/3: 엘리베이터
                if acc == 2 or acc == 3:
                    continue

                hu = get_height(u)
                hv = get_height(v)
                if hu is not None and hv is not None:
                    dh = abs(hu - hv)
                elif acc == 0:
                    dh = 0.5
                else:
                    dh = 0

                weight = 1 + floor * dh
                if get_building(u) != get_building(v):
                    weight += transfer

                self.graph.setdefault(u, {})[v] = weight
                self.graph.setdefault(v, {})[u] = weight

        self.cache = {}   # dijkstra 결과

    def dijkstra(self, start):
        distance = {start: 0}
        pq = [(0, start)]

        while pq:
            dist, now = heapq.heappop(pq)
            if dist > distance[now]:
                continue
            for neighbor, weight in self.graph[now].items():
                cost = dist + weight
                if cost < distance.get(neighbor, float("inf")):
                    distance[neighbor] = cost
                    heapq.heappush(pq, (cost, neighbor))

        return distance

    def get_distance(self, a, b):
        if a == b:
            return 0
        if a not in self.cache:
            self.cache[a] = self.dijkstra(a)
        return self.cache[a][b]


##################################
#                                #
#            Subjects            #
#                                #
##################################
def get_subject(lesson):
    return lesson.split(SEP)[0]


def get_teacher(lesson):
    if SEP in lesson:
        return lesson.split(SEP)[1]
    return None


def get_room(subject, cls):
    subject = get_subject(subject)
    for keyword, node in config.ROOM_RULES:
        if keyword in subject:
            return node
    return config.HOMEROOM[str(cls)]


def has_keyword(subject, keywords):
    for keyword in keywords:
        if keyword in subject:
            return True
    return False


def get_kind(subject):
    subject = get_subject(subject)
    if has_keyword(subject, config.ACTIVE_KEYWORDS):
        return "active"
    if has_keyword(subject, config.SCIENCE_KEYWORDS):
        return "science"
    return "theory"


def is_fixed(subject):
    return has_keyword(get_subject(subject), config.FIXED_KEYWORDS)


##################################
#                                #
#           Time table           #
#                                #
##################################

def load_timetable(path):
    df = pd.read_csv(path, dtype={"cls": str, "teacher": str}, keep_default_na=False)
    tt = {}
    for row in df.itertuples():
        key = (row.cls, int(row.day))
        if key not in tt:
            tt[key] = {}
        lesson = row.subject
        teacher = getattr(row, "teacher", "")
        if teacher:
            lesson += SEP + teacher
        tt[key][int(row.period)] = lesson
    return tt


def save_timetable(tt, path):
    rows = []
    for (cls, day) in sorted(tt.keys()):
        lessons = tt[(cls, day)]
        for period in sorted(lessons.keys()):
            lesson = lessons[period]
            rows.append((cls, day, period, get_subject(lesson), get_teacher(lesson) or ""))
    pd.DataFrame(rows, columns=["cls", "day", "period", "subject", "teacher"]).to_csv(path, index=False)


def is_adjacent(p, q):
    if q != p + 1:
        return False
    if config.LUNCH_BREAKS_RUN and p == config.LUNCH_AFTER:
        return False
    return True


def is_theory(lessons, p):
    if p in lessons and get_kind(lessons[p]) != "active":
        return 1
    return 0


def day_features(lessons, cls, dist):
    periods = sorted(lessons.keys())

    move = 0
    here = config.HOMEROOM[str(cls)]
    for p in periods:
        there = get_room(lessons[p], cls)
        move += dist.get_distance(here, there)
        here = there

    sci_run = 0
    run = 0
    blocks = 0
    prev = None
    for p in periods:
        linked = prev is not None and is_adjacent(prev, p)

        if get_kind(lessons[p]) == "science":
            if linked and get_kind(lessons[prev]) == "science":
                run += 1
            else:
                run = 1
            sci_run = max(sci_run, run)
        else:
            run = 0

        if linked and lessons[p] == lessons[prev]:
            blocks += 1
        prev = p

    return {
        "move": move,
        "sci_run": sci_run,
        "blocks": blocks,
        "p1_theory": is_theory(lessons, 1),
        "p5_theory": is_theory(lessons, config.LUNCH_AFTER + 1),
    }


def describe_day(lessons, cls, dist):
    lines = []
    for p in sorted(lessons.keys()):
        room = get_room(lessons[p], cls)
        name = dist.names[room].split(" ", 2)[-1]
        lines.append(f"{p}교시 {lessons[p]} ({name})")
    return "\n".join(lines)


def encode(lessons):
    parts = []
    for p in sorted(lessons.keys()):
        parts.append(f"{p}:{lessons[p]}")
    return "|".join(parts)


def decode(text):
    lessons = {}
    for part in text.split("|"):
        _temp = part.split(":", 1)
        lessons[int(_temp[0])] = _temp[1]
    return lessons


def week_table(tt, cls):
    periods = set()
    for (c, d) in tt:
        if c == cls:
            periods.update(tt[(c, d)].keys())

    lines = ["| 교시 | " + " | ".join(DAYS) + " |", "| --- |" + " --- |" * 5]
    for p in sorted(periods):
        cells = []
        for d in range(5):
            lesson = tt.get((cls, d), {}).get(p, "")
            if lesson and get_teacher(lesson):
                cells.append(f"{get_subject(lesson)} ({get_teacher(lesson)})")
            else:
                cells.append(get_subject(lesson))
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


##################################
#                                #
#             Paths              #
#                                #
##################################
def get_paths(fake=False):
    if fake:
        prefix = "FAKE_"
        out_dir = os.path.join(BASE_DIR, "outputs_FAKE")
    else:
        prefix = ""
        out_dir = os.path.join(BASE_DIR, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    tt_path = os.path.join(DATA_DIR, prefix + "timetable.csv")
    items_path = os.path.join(DATA_DIR, prefix + "survey_items.csv")
    resp_path = os.path.join(DATA_DIR, prefix + "survey_responses.csv")
    return tt_path, items_path, resp_path, out_dir
