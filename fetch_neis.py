import datetime, json, os, sys
import urllib.parse, urllib.request
import pandas as pd
import config
from core import DATA_DIR

URL = "https://open.neis.go.kr/hub/hisTimetable"
USAGE = "인증키"


def fetch(key):
    rows = []
    page = 1

    while True:
        query = {
            "KEY": key,
            "Type": "json",
            "pIndex": page,
            "pSize": 1000,
            "ATPT_OFCDC_SC_CODE": config.ATPT_CODE,
            "SD_SCHUL_CODE": config.SCHOOL_CODE,
            "GRADE": config.GRADE,
            "TI_FROM_YMD": config.WEEK_FROM,
            "TI_TO_YMD": config.WEEK_TO,
        }
        with urllib.request.urlopen(URL + "?" + urllib.parse.urlencode(query), timeout=30) as response:
            body = json.load(response)

        if "hisTimetable" not in body:
            raise SystemExit(f"[ERROR] NEIS 오류: {body}")

        total = body["hisTimetable"][0]["head"][0]["list_total_count"]
        rows += body["hisTimetable"][1]["row"]

        if len(rows) >= total:
            return rows
        page += 1


def main():
    if len(sys.argv) < 2:
        raise SystemExit(USAGE)

    lessons = []
    for row in fetch(sys.argv[1]):
        if row["CLASS_NM"] not in config.CLASSES:
            continue
        day = datetime.datetime.strptime(row["ALL_TI_YMD"], "%Y%m%d").weekday()   # 월요일 = 0
        lessons.append((row["CLASS_NM"], day, int(row["PERIO"]), row["ITRT_CNTNT"].strip()))

    df = pd.DataFrame(lessons, columns=["cls", "day", "period", "subject"]).drop_duplicates()

    subject_count = df.groupby(["cls", "day", "period"])["subject"].transform("nunique")
    df.loc[subject_count > 1, "subject"] = "선택과목"
    df = df.drop_duplicates(["cls", "day", "period"])
    df = df.sort_values(["cls", "day", "period"])

    df.to_csv(os.path.join(DATA_DIR, "timetable.csv"), index=False)


if __name__ == "__main__":
    main()
