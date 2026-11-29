import os, re, sys
import openpyxl
import pandas as pd
import config
from core import DATA_DIR

SUBJECT = {
    "일물1": "AP일반물리Ⅰ",
    "일화": "AP일반화학Ⅰ",
    "일생": "AP일반생물학",
    "선대": "AP 선형대수학",
    "행성": "행성우주과학",
    "데이터": "데이터 과학",
    "영독": "영어 독해와 작문",
    "통사2": "통합사회2",
    "체육2": "체육2",
    "동아리": "동아리활동",
    "과제": "선택과목",
}
NO_TEACHER = {"동아리", "과제연구"}


def clean(value):
    if value is None:
        return ""
    return re.sub(r"_x000D_|\r", "", str(value)).strip()


def read(path):
    ws = openpyxl.load_workbook(path, data_only=True).active
    rows = []
    grade = None
    cls = None
    for row in ws.iter_rows(values_only=True):
        head = clean(row[0])

        m = re.match(r"(\d)학년 (\d+)반", head)
        if m:
            grade, cls = m.group(1), m.group(2)
            continue

        m = re.match(r"(\d+)교시", head)
        if not m or grade is None:
            continue

        for day, cell in enumerate(row[1:6]):
            parts = clean(cell).split("\n")
            subject = parts[0].strip()
            if not subject:
                continue
            teacher = ""
            if len(parts) > 1 and parts[1].strip() not in NO_TEACHER:
                teacher = parts[1].strip()
            rows.append((grade, cls, day, int(m.group(1)), subject, teacher))

    return pd.DataFrame(rows, columns=["grade", "cls", "day", "period", "abbr", "teacher"])


def main():
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = os.path.join(DATA_DIR, "school_timetable_2026-2.xlsx")
    df = read(path)

    mine = df[(df.grade == config.GRADE) & (df.cls.isin(config.CLASSES))].copy()
    unknown = sorted(set(mine.abbr) - set(SUBJECT))
    if unknown:
        raise SystemExit(f"[ERROR] SUBJECT에 없는 과목: {unknown}")
    mine["subject"] = mine.abbr.map(SUBJECT)
    mine = mine.sort_values(["cls", "day", "period"])
    mine[["cls", "day", "period", "subject", "teacher"]].to_csv(os.path.join(DATA_DIR, "timetable.csv"), index=False)

    others = df[(df.grade != config.GRADE) & (df.teacher != "")]
    busy = others[others.teacher.isin(set(mine.teacher))][["teacher", "day", "period"]].drop_duplicates()
    busy = busy.sort_values(["teacher", "day", "period"])
    busy.to_csv(os.path.join(DATA_DIR, "teacher_busy.csv"), index=False)


if __name__ == "__main__":
    main()
