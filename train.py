import json, os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, precision_score, r2_score, recall_score
from sklearn.model_selection import train_test_split
import config
from core import FEATURES, LABEL, Distance, day_features, decode, get_paths

# 그래프 한글 폰트
try:
    import koreanize_matplotlib
except ImportError:
    plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR",
                                   "Noto Sans CJK JP", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


##################################
#                                #
#            Dataset             #
#                                #
##################################
def build_dataset(items_path, resp_path, dist):
    items = pd.read_csv(items_path, dtype={"cls": str})
    feats = []
    for row in items.itertuples():
        feats.append(day_features(decode(row.schedule), row.cls, dist))
    feats = pd.DataFrame(feats)
    items = pd.concat([items[["item_id", "type"]], feats], axis=1)

    resp = pd.read_csv(resp_path)
    cols = {}
    for c in resp.columns:
        match = re.match(r"\s*\[([^\]]+)\]", c)
        if match:
            cols[c] = match.group(1)

    long = resp[list(cols)].rename(columns=cols)
    long = long.melt(var_name="item_id", value_name="fatigue", ignore_index=False)
    long["fatigue"] = pd.to_numeric(long["fatigue"], errors="coerce")
    long = long.dropna().reset_index(names="respondent")
    return long.merge(items, on="item_id", how="inner")


##################################
#                                #
#             Models             #
#                                #
##################################
def fit_linear(df):
    X = df[FEATURES]
    y = df["fatigue"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=config.RANDOM_STATE)
    df.loc[X_test.index, "split"] = "test"

    model = LinearRegression().fit(X_train, y_train)
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    result = {
        "coef": dict(zip(FEATURES, model.coef_.tolist())),
        "intercept": float(model.intercept_),
        "train_mse": mean_squared_error(y_train, pred_train),
        "test_mse": mean_squared_error(y_test, pred_test),
        "train_r2": r2_score(y_train, pred_train),
        "test_r2": r2_score(y_test, pred_test),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    return model, result, (X_test, y_test)


def fit_logistic(df):
    X = df[FEATURES]
    y = (df["fatigue"] >= config.HARD_DAY_THRESHOLD).astype(int)
    if y.nunique() < 2:   # 힘든 날 / 아닌 날이 한쪽만 있으면 학습 불가
        return None

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=config.RANDOM_STATE, stratify=y)
    model = LogisticRegression(max_iter=2000).fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    i = int(abs(proba - 0.5).argmax())
    example = {
        "item_id": df.loc[X_test.index[i], "item_id"],
        "proba": float(proba[i]),
        "pred": int(pred[i]),
        "actual": int(y_test.iloc[i]),
        "fatigue": float(df.loc[X_test.index[i], "fatigue"]),
    }

    return {
        "example": example,
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "hard_ratio": float(y.mean()),
    }


##################################
#                                #
#             Graphs             #
#                                #
##################################
def draw_heatmap(k, names, out_dir):
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(k[names + ["피로도"]].corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1)
    plt.title("특성과 피로도의 상관관계")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "heatmap.png"), dpi=150)
    plt.close()


def draw_scatter(k, names, out_dir):
    mean = k.groupby("item_id")[names + ["피로도"]].mean()
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.4))
    for i in range(len(names)):
        ax[i].scatter(mean[names[i]], mean["피로도"])
        ax[i].set_xlabel(names[i])
        ax[i].set_ylabel("평균 피로도")
    fig.suptitle("문항별 평균 피로도와 각 특성")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "scatter.png"), dpi=150)
    plt.close(fig)


def draw_pred_vs_actual(model, X_test, y_test, out_dir):
    plt.figure(figsize=(4.8, 4.8))
    plt.scatter(y_test, model.predict(X_test), alpha=0.4)
    plt.plot([1, 10], [1, 10], "k--")
    plt.xlabel("실제 피로도")
    plt.ylabel("예측 피로도")
    plt.title("테스트 데이터: 실제 vs 예측")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pred_vs_actual.png"), dpi=150)
    plt.close()


##################################
#                                #
#            Reports             #
#                                #
##################################
def make_results(df, lin, log, item_r2, fake):
    title = "# 학습 결과"
    if fake:
        title += " (※ 가짜 테스트 데이터 — 보고서에 쓰지 말 것)"

    R = [title, "",
         f"- 응답자 {df.respondent.nunique()}명, 문항 {df.item_id.nunique()}개, 데이터 {len(df)}줄 "
         f"(훈련 {lin['n_train']} / 테스트 {lin['n_test']})", ""]

    R += ["## 다중 선형 회귀", "", "| 특성 | 계수 |", "| --- | --- |"]
    for f in FEATURES:
        R.append(f"| {LABEL[f]} | {lin['coef'][f]:+.3f} |")
    R += [f"| 절편 b | {lin['intercept']:.3f} |", "",
          "| 지표 | 훈련 | 테스트 |", "| --- | --- | --- |",
          f"| MSE | {lin['train_mse']:.3f} | {lin['test_mse']:.3f} |",
          f"| R² | {lin['train_r2']:.3f} | {lin['test_r2']:.3f} |", "",
          f"- 시간표별 평균 피로도 기준 R² (테스트 데이터): {item_r2:.3f}"]

    neg = [LABEL[f] for f in FEATURES if lin["coef"][f] < 0]
    if neg:
        R.append(f"- ※ 계수가 음수인 특성: {', '.join(neg)} → 해석 주의 (최적화에서는 0으로 처리)")

    if lin["coef"]["move"] > 0:
        R += ["", "이동거리 1칸을 기준으로 환산한 영향:", ""]
        for f in FEATURES[1:]:
            R.append(f"- {LABEL[f]} 1 증가 = 이동거리 {lin['coef'][f] / lin['coef']['move']:.1f}칸")

    R += ["", f"## 로지스틱 회귀 (피로도 {config.HARD_DAY_THRESHOLD} 이상 = 힘든 날)", ""]
    if log is None:
        R.append("- 힘든 날/아닌 날이 한쪽만 있어 학습할 수 없음 (기준값 HARD_DAY_THRESHOLD 조정 필요)")
    else:
        (tn, fp), (fn, tp) = log["confusion"]
        R += [f"- 전체 데이터 중 힘든 날 비율: {log['hard_ratio']:.1%}", "",
              "| 실제 \\ 예측 | 힘들지 않음 | 힘듦 |", "| --- | --- | --- |",
              f"| 힘들지 않음 | {tn} | {fp} |", f"| 힘듦 | {fn} | {tp} |", "",
              f"- 정확도 {log['accuracy']:.3f}, 정밀도 {log['precision']:.3f}, 재현율 {log['recall']:.3f}"]
    return "\n".join(R)


def make_report_values(df, model, lin, log, item_r2, fake):
    title = "# 보고서 빈칸에 옮길 값"
    if fake:
        title += " (※ 가짜 데이터)"

    formula = []
    for f in FEATURES:
        formula.append(f"({lin['coef'][f]:.3f})·{LABEL[f]}")

    V = [title, "",
         f"- 2-1 분석에 사용한 데이터 수: 응답자 {df.respondent.nunique()}명 × 문항 {df.item_id.nunique()}개 = {len(df)}줄",
         f"- 3-2 학습용 {lin['n_train']}줄, 테스트용 {lin['n_test']}줄",
         "- 3-3 회귀식: 피로도 = " + " + ".join(formula) + f" + ({lin['intercept']:.3f})",
         f"- 4-1 테스트 MSE {lin['test_mse']:.3f}, 테스트 R² {lin['test_r2']:.3f}, 훈련 R² {lin['train_r2']:.3f}, 시간표별 평균 기준 R²(테스트) {item_r2:.3f}"]

    if log:
        e = log["example"]
        V.append(f"- 3-3 분류 예시: {e['item_id']} 응답(실제 피로도 {e['fatigue']:.0f}) → 힘든 날일 확률 {e['proba']:.2f}, 기준 0.5 → 예측 {e['pred']}, 실제 {e['actual']}")
        V.append(f"- 4-1 로지스틱: 정확도 {log['accuracy']:.3f}, 정밀도 {log['precision']:.3f}, 재현율 {log['recall']:.3f}, 혼동행렬 {log['confusion']}")

    # Logic : 4-2 사례 두 개 (테스트 데이터에서 오차가 가장 작은 / 큰 사례)
    test = df[df["split"] == "test"].copy()
    test["pred"] = model.predict(test[FEATURES])
    test["err"] = (test["pred"] - test["fatigue"]).abs()
    good = test.loc[test["err"].idxmin()]
    bad = test.loc[test["err"].idxmax()]

    for name, r in [("사례 1 (오차 최소)", good), ("사례 2 (오차 최대)", bad)]:
        feats = ", ".join(f"{LABEL[f]} {r[f]:g}" for f in FEATURES)
        item_mean = df[df.item_id == r["item_id"]]["fatigue"].mean()
        V.append(f"- 4-2 {name}: 문항 {r['item_id']} ({feats}) → 실제 {r['fatigue']:.0f}, 예측 {r['pred']:.2f}, 차이 {r['pred'] - r['fatigue']:+.2f}")
        V.append(f"    - 이 문항의 전체 응답 평균: {item_mean:.2f}")
    return "\n".join(V)


##################################
#                                #
#              Main              #
#                                #
##################################
def main(fake):
    _, items_path, resp_path, out_dir = get_paths(fake)
    df = build_dataset(items_path, resp_path, Distance())
    if len(df) < 30:
        print(f"※ 데이터가 {len(df)}줄뿐입니다. 결과를 믿기 어렵습니다.")

    k = df.rename(columns=LABEL)
    names = [LABEL[f] for f in FEATURES]
    draw_heatmap(k, names, out_dir)
    draw_scatter(k, names, out_dir)

    model, lin, (X_test, y_test) = fit_linear(df)
    log = fit_logistic(df)
    draw_pred_vs_actual(model, X_test, y_test, out_dir)

    test_items = df[df["split"] == "test"].groupby("item_id")
    item_r2 = r2_score(test_items["fatigue"].mean(), model.predict(test_items[FEATURES].first()))

    with open(os.path.join(out_dir, "model.json"), "w", encoding="utf-8") as f:
        json.dump({"coef": lin["coef"], "intercept": lin["intercept"]}, f, ensure_ascii=False, indent=2)

    values = make_report_values(df, model, lin, log, item_r2, fake)
    with open(os.path.join(out_dir, "report_values.md"), "w", encoding="utf-8") as f:
        f.write(values)

    results = make_results(df, lin, log, item_r2, fake)
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write(results)


if __name__ == "__main__":
    main("--fake" in sys.argv)
