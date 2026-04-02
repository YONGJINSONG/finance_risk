"""
PMC (Parsimonious Model with SHAP + Borda Count)
역사적 위기 5개로 학습하는 완전한 파이프라인

커버 위기:
  1. 1980s S&L Crisis      (1984-01 ~ 1992-12)
  2. 1997 Asian Crisis     (1997-01 ~ 1999-06)
  3. 2008 GFC              (2007-06 ~ 2009-12)
  4. 2010 Euro Debt Crisis (2010-01 ~ 2012-12)
  5. 2023 SVB Collapse     (2022-09 ~ 2023-06)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import shap
import joblib
from pathlib import Path
from finance_risk_config import MODELS_DIR, PLOTS_DIR

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import (
    classification_report, roc_auc_score,
    roc_curve, precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.calibration import CalibratedClassifierCV

# ─────────────────────────────────────────────────────────────────
# 1. CRISIS PERIOD DEFINITIONS
# ─────────────────────────────────────────────────────────────────

CRISIS_PERIODS = {
    "SL_Crisis": {
        "label":   "1980s S&L Crisis",
        "crisis":  [("1984-01", "1992-12")],
        "pre":     ("1980-01", "1983-12"),
        "color":   "#ff6b35",
    },
    "Asian_Crisis": {
        "label":   "1997 Asian Crisis",
        "crisis":  [("1997-07", "1999-06")],
        "pre":     ("1995-01", "1997-06"),
        "color":   "#f7c59f",
    },
    "GFC": {
        "label":   "2008 Global Financial Crisis",
        "crisis":  [("2007-06", "2009-12")],
        "pre":     ("2005-01", "2007-05"),
        "color":   "#e63946",
    },
    "Euro_Debt": {
        "label":   "2010 European Debt Crisis",
        "crisis":  [("2010-04", "2012-12")],
        "pre":     ("2008-01", "2010-03"),
        "color":   "#457b9d",
    },
    "SVB": {
        "label":   "2023 SVB Collapse",
        "crisis":  [("2022-09", "2023-06")],
        "pre":     ("2021-01", "2022-08"),
        "color":   "#9b2226",
    },
}

# ─────────────────────────────────────────────────────────────────
# 2. SYNTHETIC HISTORICAL DATA GENERATOR
#    실제 환경에서는 FRED API / Bloomberg 데이터로 교체
#    각 위기별 실증적 특성(평균, 표준편차)을 반영한 파라미터 사용
# ─────────────────────────────────────────────────────────────────

FEATURE_NAMES = [
    # 시장 리스크
    "vix_level",                # VIX 공포 지수
    "vix_slope",                # VIX 기간 구조 기울기
    "equity_return_1m",         # 1개월 주식 수익률
    "equity_volatility_realized",# 실현 변동성 (30일)
    "cross_sector_correlation", # 섹터 간 상관관계 (SRR 연결)

    # 신용 리스크
    "credit_spread_ig",         # 투자등급 신용 스프레드 (bps)
    "credit_spread_hy",         # 하이일드 스프레드 (bps)
    "cds_sovereign",            # 국채 CDS 스프레드
    "libor_ois_spread",         # LIBOR-OIS 스프레드 (은행간 신뢰)
    "ted_spread",               # TED 스프레드

    # 거시경제
    "yield_curve_2s10s",        # 장단기 금리차 (역전 = 경고)
    "yield_curve_3m10y",        # 3개월-10년 금리차
    "real_gdp_growth_yoy",      # 실질 GDP 성장률
    "unemployment_rate_delta",  # 실업률 변화분
    "inflation_cpi",            # CPI 인플레이션

    # 유동성/은행
    "bank_tier1_ratio",         # 은행 Tier-1 자본 비율
    "bank_tier1_delta",         # Tier-1 변화율 (전분기 대비)
    "interbank_volume_delta",   # 은행간 거래량 변화
    "m2_growth",                # M2 통화 증가율
    "loan_deposit_ratio",       # 대출/예금 비율

    # 금융 네트워크 / 감성
    "news_sentiment_entropy",   # 뉴스 감성 엔트로피 (SRR 연결)
    "financial_stress_index",   # 종합 금융 스트레스 지수
    "sovereign_debt_gdp",       # 국가부채/GDP
    "current_account_balance",  # 경상수지 (아시아 위기 핵심)
    "fx_reserve_delta",         # 외환보유고 변화 (아시아 위기)
]

N_FEATURES = len(FEATURE_NAMES)


def _crisis_params(crisis_name: str, is_crisis: bool) -> dict:
    """
    각 위기별 핵심 지표의 실증적 파라미터.
    is_crisis=True: 위기 국면, False: 안정 국면
    """
    # 공통 안정 기준선
    stable = {
        "vix_level": (15, 3),
        "vix_slope": (0.5, 0.3),
        "equity_return_1m": (0.8, 2.0),
        "equity_volatility_realized": (12, 3),
        "cross_sector_correlation": (0.3, 0.08),
        "credit_spread_ig": (80, 20),
        "credit_spread_hy": (350, 60),
        "cds_sovereign": (30, 10),
        "libor_ois_spread": (10, 5),
        "ted_spread": (20, 8),
        "yield_curve_2s10s": (1.2, 0.4),
        "yield_curve_3m10y": (1.5, 0.5),
        "real_gdp_growth_yoy": (2.5, 0.8),
        "unemployment_rate_delta": (-0.05, 0.1),
        "inflation_cpi": (2.2, 0.5),
        "bank_tier1_ratio": (12.0, 1.2),
        "bank_tier1_delta": (0.1, 0.15),
        "interbank_volume_delta": (2.0, 5.0),
        "m2_growth": (4.5, 1.2),
        "loan_deposit_ratio": (75, 5),
        "news_sentiment_entropy": (0.8, 0.15),
        "financial_stress_index": (0.2, 0.08),
        "sovereign_debt_gdp": (65, 8),
        "current_account_balance": (1.0, 1.5),
        "fx_reserve_delta": (2.0, 3.0),
    }

    # 위기별 파라미터 오버라이드
    crisis_overrides = {
        "SL_Crisis": {
            "vix_level": (28, 6),
            "credit_spread_hy": (700, 120),
            "bank_tier1_ratio": (7.5, 1.5),    # S&L 자본 부족
            "bank_tier1_delta": (-0.8, 0.3),
            "loan_deposit_ratio": (95, 8),      # 과도한 대출
            "yield_curve_2s10s": (-0.3, 0.4),  # 장단기 역전
            "real_gdp_growth_yoy": (0.5, 1.2),
            "interbank_volume_delta": (-15, 8),
            "financial_stress_index": (0.65, 0.12),
        },
        "Asian_Crisis": {
            "vix_level": (35, 10),
            "cds_sovereign": (280, 80),         # 신흥국 국채 CDS 폭등
            "current_account_balance": (-5.5, 2.0),  # 경상적자 핵심
            "fx_reserve_delta": (-18, 8),       # 외환보유고 급감
            "cross_sector_correlation": (0.75, 0.08),
            "credit_spread_hy": (900, 200),
            "equity_return_1m": (-8.5, 5.0),
            "financial_stress_index": (0.78, 0.10),
            "sovereign_debt_gdp": (85, 12),
        },
        "GFC": {
            "vix_level": (55, 18),             # 2008년 VIX 89 기록
            "libor_ois_spread": (180, 60),     # 은행간 신뢰 붕괴
            "ted_spread": (350, 80),
            "credit_spread_ig": (450, 100),
            "credit_spread_hy": (1800, 400),
            "cross_sector_correlation": (0.88, 0.05),
            "bank_tier1_ratio": (7.0, 1.8),
            "bank_tier1_delta": (-1.2, 0.5),
            "equity_return_1m": (-12.0, 8.0),
            "equity_volatility_realized": (65, 20),
            "yield_curve_2s10s": (-0.5, 0.6),
            "real_gdp_growth_yoy": (-3.5, 1.5),
            "unemployment_rate_delta": (0.6, 0.2),
            "financial_stress_index": (0.92, 0.05),
            "news_sentiment_entropy": (1.85, 0.20),
        },
        "Euro_Debt": {
            "cds_sovereign": (550, 150),        # PIIGS 국채 CDS
            "sovereign_debt_gdp": (135, 20),
            "credit_spread_ig": (280, 70),
            "credit_spread_hy": (1100, 200),
            "yield_curve_2s10s": (0.2, 0.5),
            "vix_level": (32, 10),
            "bank_tier1_ratio": (9.0, 1.5),
            "interbank_volume_delta": (-10, 6),
            "financial_stress_index": (0.72, 0.11),
            "real_gdp_growth_yoy": (-0.8, 1.0),
        },
        "SVB": {
            "vix_level": (26, 7),
            "yield_curve_2s10s": (-0.95, 0.25),  # 역전 심화
            "yield_curve_3m10y": (-1.1, 0.3),
            "bank_tier1_delta": (-0.9, 0.4),    # 미실현 손실 반영
            "libor_ois_spread": (35, 12),
            "credit_spread_hy": (520, 90),
            "news_sentiment_entropy": (1.62, 0.22),
            "financial_stress_index": (0.58, 0.10),
            "m2_growth": (-3.5, 1.5),           # M2 감소 (이례적)
            "interbank_volume_delta": (-8, 5),
        },
    }

    params = stable.copy()
    if is_crisis:
        params.update(crisis_overrides.get(crisis_name, {}))
    return params


def generate_crisis_dataset(n_stable=200, n_crisis=120, random_state=42):
    """
    5개 위기 × (안정기 + 위기기) 합성 데이터셋 생성
    실제 환경: FRED API, Bloomberg 로 교체
    """
    rng = np.random.default_rng(random_state)
    records, labels, meta = [], [], []

    for crisis_name, info in CRISIS_PERIODS.items():
        # 안정 국면
        params_stable = _crisis_params(crisis_name, is_crisis=False)
        for _ in range(n_stable):
            row = [rng.normal(params_stable[f][0], params_stable[f][1])
                   for f in FEATURE_NAMES]
            records.append(row)
            labels.append(0)
            meta.append(crisis_name + "_stable")

        # 위기 국면
        params_crisis = _crisis_params(crisis_name, is_crisis=True)
        for _ in range(n_crisis):
            row = [rng.normal(params_crisis[f][0], params_crisis[f][1])
                   for f in FEATURE_NAMES]
            records.append(row)
            labels.append(1)
            meta.append(crisis_name + "_crisis")

    df = pd.DataFrame(records, columns=FEATURE_NAMES)
    df["label"] = labels
    df["crisis_source"] = meta

    print(f"[Dataset] 총 {len(df)}행 생성")
    print(f"  안정(0): {(df['label']==0).sum()}  |  위기(1): {(df['label']==1).sum()}")
    for cn in CRISIS_PERIODS:
        sub = df[df["crisis_source"].str.startswith(cn)]
        c = (sub["label"]==1).sum()
        s = (sub["label"]==0).sum()
        print(f"  {CRISIS_PERIODS[cn]['label']:42s}  안정={s}  위기={c}")
    return df


# ─────────────────────────────────────────────────────────────────
# 3. PMC PIPELINE
# ─────────────────────────────────────────────────────────────────

class PMCCrisisModel:
    """
    PMC (Parsimonious Model with SHAP + Borda Count)
    논문: Purnell Jr et al. (2024), George Washington University
    """

    def __init__(self, top_k: int = 14, n_splits: int = 5, random_state: int = 42):
        self.top_k        = top_k
        self.n_splits     = n_splits
        self.random_state = random_state

        # 앙상블 모델 (Borda Count에 사용)
        self.ensemble = {
            "RandomForest": RandomForestClassifier(
                n_estimators=300, max_depth=8,
                class_weight="balanced", random_state=random_state),
            "GradientBoosting": GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05,
                max_depth=4, random_state=random_state),
            "ExtraTrees": ExtraTreesClassifier(
                n_estimators=300, max_depth=8,
                class_weight="balanced", random_state=random_state),
        }

        self.scaler           = StandardScaler()
        self.selected_features = None
        self.selected_idx     = None
        self.final_model      = None   # 해석 가능한 선형 모델
        self.borda_scores_    = None
        self.shap_values_     = {}     # 모델별 SHAP 저장
        self.fitted_ensemble_ = {}

    # ── SHAP 계산 ─────────────────────────────────────────────────
    def _compute_shap(self, model, X_arr: np.ndarray, model_name: str):
        """TreeExplainer로 SHAP 절댓값 평균 → 변수 순위"""
        explainer   = shap.TreeExplainer(model)
        shap_vals   = explainer.shap_values(X_arr)
        # 이진 분류: list[2], 2-D array, or 3-D array (samples, features, classes)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]           # class=1
        if shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]     # (samples, features, classes) → class=1
        mean_shap = np.abs(shap_vals).mean(axis=0).ravel()
        ranking   = np.argsort(-mean_shap).astype(int)
        self.shap_values_[model_name] = mean_shap
        return ranking, mean_shap

    # ── 수정 Borda Count ─────────────────────────────────────────
    def _borda_count(self, rankings: dict) -> np.ndarray:
        """
        각 모델의 순위를 Borda 점수로 집계
        점수 = Σ (N - rank_position)   높을수록 중요
        """
        scores = np.zeros(N_FEATURES)
        for ranking in rankings.values():
            for pos, feat_idx in enumerate(ranking):
                scores[feat_idx] += (N_FEATURES - pos)
        return scores

    # ── 학습 ─────────────────────────────────────────────────────
    def fit(self, X: pd.DataFrame, y: pd.Series):
        print("\n" + "═"*60)
        print("  PMC 학습 파이프라인 시작")
        print("═"*60)

        X_arr = self.scaler.fit_transform(X)

        # ── Step 1: 앙상블 학습 ──────────────────────────────────
        print("\n[Step 1] 앙상블 모델 학습 중...")
        shap_rankings = {}
        for name, model in self.ensemble.items():
            model.fit(X_arr, y)
            self.fitted_ensemble_[name] = model
            ranking, mean_shap = self._compute_shap(model, X_arr, name)
            shap_rankings[name] = ranking
            top5 = [FEATURE_NAMES[int(i)] for i in ranking[:5]]
            print(f"  [{name:20s}] Top-5: {top5}")

        # ── Step 2: Borda Count 집계 ─────────────────────────────
        print("\n[Step 2] 수정 Borda Count 집계...")
        self.borda_scores_ = self._borda_count(shap_rankings)
        top_idx = np.argsort(-self.borda_scores_)[:self.top_k]
        self.selected_idx      = top_idx
        self.selected_features = [FEATURE_NAMES[int(i)] for i in top_idx]

        print(f"\n  ★ 선택된 {self.top_k}개 변수 (총 {N_FEATURES}개 중):")
        for rank, (idx, fname) in enumerate(
                zip(top_idx, self.selected_features), 1):
            score = self.borda_scores_[int(idx)]
            avg_shap = np.mean([self.shap_values_[m][int(idx)]
                                for m in self.shap_values_])
            print(f"    {rank:2d}. {fname:38s} Borda={score:6.0f}  SHAP={avg_shap:.4f}")

        # ── Step 3: 해석 가능한 선형 모델 ────────────────────────
        print("\n[Step 3] 해석 가능한 Logistic Regression 피팅...")
        X_sel = X_arr[:, top_idx]
        base_lr = LogisticRegression(
            C=0.5, max_iter=2000,
            class_weight="balanced", solver="lbfgs")
        # 확률 보정 (Platt Scaling)
        self.final_model = CalibratedClassifierCV(base_lr, cv=5, method="sigmoid")
        self.final_model.fit(X_sel, y)

        # ── Step 4: 시계열 교차검증 ──────────────────────────────
        print("\n[Step 4] Time-Series Cross Validation (5-Fold)...")
        tscv   = TimeSeriesSplit(n_splits=self.n_splits)
        cv_auc = cross_val_score(
            self.final_model, X_sel, y,
            cv=tscv, scoring="roc_auc")
        print(f"  CV AUC: {cv_auc}")
        print(f"  평균 AUC = {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")

        print("\n  [완료] PMC 모델 학습 완료 ✓")
        return self

    # ── 예측 ─────────────────────────────────────────────────────
    def _sanitize_inference_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        safe_X = X.copy()
        safe_X = safe_X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return safe_X

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_arr = self.scaler.transform(self._sanitize_inference_frame(X))
        X_sel = X_arr[:, self.selected_idx]
        return self.final_model.predict_proba(X_sel)

    def predict_crisis_level(self, X: pd.DataFrame) -> dict:
        prob = self.predict_proba(X)[0, 1]
        level = ("🟢 NORMAL"   if prob < 0.25 else
                 "🟡 CAUTION"  if prob < 0.50 else
                 "🟠 WARNING"  if prob < 0.75 else
                 "🔴 CRISIS")
        return {"probability": round(prob, 4), "level": level}

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        """변수별 위기 기여도 반환"""
        X_arr = self.scaler.transform(self._sanitize_inference_frame(X))
        # 앙상블 평균 SHAP
        avg_shap = np.mean(
            [self.shap_values_[m] for m in self.shap_values_], axis=0)
        df_exp = pd.DataFrame({
            "feature":    self.selected_features,
            "borda_rank": range(1, self.top_k + 1),
            "avg_shap":   avg_shap[self.selected_idx],
            "value":      X_arr[0, self.selected_idx],
        }).sort_values("avg_shap", ascending=False)
        return df_exp

    def save(self, path: str = "pmc_model.joblib"):
        joblib.dump(self, path)
        print(f"[Save] 모델 저장 완료 → {path}")

    @staticmethod
    def load(path: str = "pmc_model.joblib"):
        return joblib.load(path)


# ─────────────────────────────────────────────────────────────────
# 4. EVALUATION & VISUALIZATION
# ─────────────────────────────────────────────────────────────────

def evaluate_model(model: PMCCrisisModel,
                   X_test: pd.DataFrame,
                   y_test: pd.Series,
                   save_dir: str = "."):
    Path(save_dir).mkdir(exist_ok=True)

    proba    = model.predict_proba(X_test)[:, 1]
    y_pred   = (proba >= 0.5).astype(int)
    auc_roc  = roc_auc_score(y_test, proba)

    print("\n" + "═"*60)
    print(f"  평가 결과  |  AUC-ROC = {auc_roc:.4f}")
    print("═"*60)
    print(classification_report(y_test, y_pred,
          target_names=["안정(0)", "위기(1)"]))

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.patch.set_facecolor("#050c12")

    def ax_style(ax, title):
        ax.set_facecolor("#0a1520")
        ax.set_title(title, color="#00e5ff", fontsize=10,
                     fontfamily="monospace", pad=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#122030")
        ax.tick_params(colors="#5a7a8a", labelsize=8)
        ax.xaxis.label.set_color("#5a7a8a")
        ax.yaxis.label.set_color("#5a7a8a")

    # ── Plot 1: ROC Curve ─────────────────────────────────────────
    ax = axes[0, 0]
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, color="#00e5ff", lw=2, label=f"AUC = {auc_roc:.3f}")
    ax.plot([0,1],[0,1], color="#3a5068", lw=1, ls="--")
    ax.fill_between(fpr, tpr, alpha=0.1, color="#00e5ff")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(facecolor="#0a1520", edgecolor="#122030",
              labelcolor="white", fontsize=9)
    ax_style(ax, "ROC Curve")

    # ── Plot 2: Borda Count 순위 ──────────────────────────────────
    ax = axes[0, 1]
    scores = model.borda_scores_[model.selected_idx]
    feats  = [f[:22] for f in model.selected_features]
    colors_bar = ["#00e5ff" if i < 7 else "#b388ff" for i in range(len(feats))]
    bars = ax.barh(range(len(feats)), scores, color=colors_bar, alpha=0.8)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats, fontfamily="monospace", fontsize=7)
    ax.invert_yaxis()
    ax_style(ax, f"Borda Count Top-{model.top_k}")

    # ── Plot 3: SHAP 평균 중요도 (앙상블) ────────────────────────
    ax = axes[0, 2]
    avg_shap = np.mean([model.shap_values_[m][model.selected_idx]
                        for m in model.shap_values_], axis=0)
    order = np.argsort(avg_shap)
    ax.barh([feats[i] for i in order], avg_shap[order],
            color="#b388ff", alpha=0.8)
    ax_style(ax, "평균 SHAP 기여도")

    # ── Plot 4: 위기별 예측 확률 분포 ─────────────────────────────
    ax = axes[1, 0]
    X_test_df = X_test.copy()
    X_test_df["__prob__"] = proba
    X_test_df["__label__"] = y_test.values

    stable_proba = X_test_df[X_test_df["__label__"]==0]["__prob__"]
    crisis_proba = X_test_df[X_test_df["__label__"]==1]["__prob__"]
    ax.hist(stable_proba, bins=30, color="#00e676", alpha=0.6, label="안정(0)")
    ax.hist(crisis_proba, bins=30, color="#ff3d5a", alpha=0.6, label="위기(1)")
    ax.axvline(0.5, color="white", ls="--", lw=1)
    ax.legend(facecolor="#0a1520", edgecolor="#122030",
              labelcolor="white", fontsize=9)
    ax_style(ax, "예측 확률 분포")

    # ── Plot 5: 혼동 행렬 ────────────────────────────────────────
    ax = axes[1, 1]
    cm = confusion_matrix(y_test, y_pred)
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white", fontsize=14, fontweight="bold",
                    fontfamily="monospace")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["안정(예측)","위기(예측)"])
    ax.set_yticklabels(["안정(실제)","위기(실제)"])
    ax_style(ax, "혼동 행렬")

    # ── Plot 6: Precision-Recall Curve ───────────────────────────
    ax = axes[1, 2]
    prec, rec, _ = precision_recall_curve(y_test, proba)
    ax.plot(rec, prec, color="#ffb300", lw=2)
    ax.fill_between(rec, prec, alpha=0.1, color="#ffb300")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax_style(ax, "Precision-Recall Curve")

    plt.suptitle("PMC Crisis Model — 5-Crisis Evaluation",
                 color="#00e5ff", fontsize=13, fontfamily="monospace",
                 y=1.01)
    plt.tight_layout()
    out = Path(save_dir) / "pmc_evaluation.png"
    plt.savefig(out, dpi=150, bbox_inches="tight",
                facecolor="#050c12")
    plt.close()
    print(f"[Plot] 저장 완료 → {out}")
    return auc_roc


# ─────────────────────────────────────────────────────────────────
# 5. BACKTEST: 각 위기별 조기경보 성능
# ─────────────────────────────────────────────────────────────────

def backtest_per_crisis(model: PMCCrisisModel,
                        X_test: pd.DataFrame,
                        y_test: pd.Series,
                        meta_test: pd.Series,
                        save_dir: str = "."):
    """
    위기별 AUC / 조기경보 적중률 산출
    """
    print("\n" + "═"*60)
    print("  위기별 백테스트 결과")
    print("═"*60)
    print(f"  {'위기명':42s}  {'AUC':>6}  {'탐지율':>7}  {'오경보율':>8}")
    print("  " + "─"*70)

    results = {}
    X_test_r  = X_test.reset_index(drop=True)
    y_test_r  = y_test.reset_index(drop=True)

    for cn, info in CRISIS_PERIODS.items():
        mask = meta_test.str.startswith(cn)
        if mask.sum() == 0:
            continue
        X_sub = X_test_r[mask]
        y_sub = y_test_r[mask]
        proba  = model.predict_proba(X_sub)[:, 1]
        y_pred = (proba >= 0.5).astype(int)

        # 위기 데이터만 있는 경우 AUC 계산 불가
        if len(y_sub.unique()) < 2:
            auc = np.nan
        else:
            auc = roc_auc_score(y_sub, proba)

        crisis_mask = y_sub == 1
        detect_rate = y_pred[crisis_mask].mean() if crisis_mask.sum() > 0 else np.nan
        stable_mask = y_sub == 0
        false_alarm = y_pred[stable_mask].mean() if stable_mask.sum() > 0 else np.nan

        results[cn] = {
            "label": info["label"],
            "auc": auc, "detect": detect_rate, "false_alarm": false_alarm
        }
        auc_str = f"{auc:.3f}" if not np.isnan(auc) else "N/A "
        det_str = f"{detect_rate:.1%}" if not np.isnan(detect_rate) else "N/A "
        fa_str  = f"{false_alarm:.1%}" if not np.isnan(false_alarm) else "N/A "
        print(f"  {info['label']:42s}  {auc_str:>6}  {det_str:>7}  {fa_str:>8}")

    print("═"*60)

    # 시각화
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("#050c12")
    labels = [r["label"].split(" ")[0] + "\n" + " ".join(r["label"].split(" ")[1:])
              for r in results.values()]
    cols   = [CRISIS_PERIODS[cn]["color"] for cn in results]

    def ax_style2(ax, title):
        ax.set_facecolor("#0a1520")
        ax.set_title(title, color="#00e5ff", fontsize=10,
                     fontfamily="monospace", pad=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#122030")
        ax.tick_params(colors="#5a7a8a", labelsize=7)
        ax.yaxis.label.set_color("#5a7a8a")

    for ax, key, title in zip(
        axes,
        ["auc", "detect", "false_alarm"],
        ["AUC-ROC by Crisis", "탐지율 (Recall)", "오경보율 (FPR)"]
    ):
        vals = [r[key] if not np.isnan(r[key]) else 0 for r in results.values()]
        ax.bar(labels, vals, color=cols, alpha=0.85, width=0.6)
        ax.set_ylim(0, 1.05)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8,
                    color="white", fontfamily="monospace")
        ax_style2(ax, title)

    plt.suptitle("PMC — 위기별 조기경보 성능 백테스트",
                 color="#00e5ff", fontsize=12, fontfamily="monospace")
    plt.tight_layout()
    out = Path(save_dir) / "pmc_backtest.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#050c12")
    plt.close()
    print(f"[Plot] 저장 완료 → {out}")
    return results


# ─────────────────────────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────────────────────────

def run_training(quick: bool = False):
    plot_dir = str(PLOTS_DIR)
    model_file = MODELS_DIR / "pmc_model.joblib"

    n_stable = 60 if quick else 200
    n_crisis = 30 if quick else 120

    # ── 데이터 생성 ───────────────────────────────────────────────
    df = generate_crisis_dataset(n_stable=n_stable, n_crisis=n_crisis)

    # 학습/테스트 분리 (시계열 고려: 앞 80% → 학습)
    split = int(len(df) * 0.80)
    df_train = df.iloc[:split]
    df_test  = df.iloc[split:]

    X_train = df_train[FEATURE_NAMES]
    y_train = df_train["label"]
    X_test  = df_test[FEATURE_NAMES]
    y_test  = df_test["label"]
    meta_test = df_test["crisis_source"].reset_index(drop=True)

    # ── PMC 학습 ─────────────────────────────────────────────────
    pmc = PMCCrisisModel(top_k=14, n_splits=5)
    pmc.fit(X_train, y_train)

    # ── 평가 ─────────────────────────────────────────────────────
    auc = evaluate_model(pmc, X_test, y_test, save_dir=plot_dir)

    # ── 위기별 백테스트 ──────────────────────────────────────────
    backtest_per_crisis(pmc, X_test, y_test,
                        meta_test.reset_index(drop=True),
                        save_dir=plot_dir)

    # ── 모델 저장 ─────────────────────────────────────────────────
    pmc.save(str(model_file))

    # ── 실시간 예측 데모 ─────────────────────────────────────────
    print("\n" + "═"*60)
    print("  실시간 예측 데모 (SVB 위기 수준 입력)")
    print("═"*60)
    demo_input = pd.DataFrame([{f: 0.0 for f in FEATURE_NAMES}])
    demo_input["vix_level"]           = 27.0
    demo_input["yield_curve_2s10s"]   = -0.95
    demo_input["yield_curve_3m10y"]   = -1.10
    demo_input["bank_tier1_delta"]    = -0.90
    demo_input["libor_ois_spread"]    = 38.0
    demo_input["credit_spread_hy"]    = 530.0
    demo_input["news_sentiment_entropy"] = 1.65
    demo_input["financial_stress_index"] = 0.60
    demo_input["m2_growth"]           = -3.5

    result = pmc.predict_crisis_level(demo_input)
    print(f"\n  입력: SVB 위기 수준 거시 변수")
    print(f"  예측: {result['level']}")
    print(f"  위기 확률: {result['probability']:.1%}")

    expl = pmc.explain(demo_input)
    print("\n  Top-5 기여 변수:")
    for _, row in expl.head(5).iterrows():
        direction = "▲ 위기↑" if row["avg_shap"] > 0 else "▼ 위기↓"
        print(f"    {direction}  {row['feature']:38s}  SHAP={row['avg_shap']:.4f}")

    print(f"\n[완료] 모든 결과 저장 위치: {PLOTS_DIR}/")
    return {
        "model": pmc,
        "auc": auc,
        "artifacts": {
            "pmc_model": model_file,
            "pmc_evaluation": PLOTS_DIR / "pmc_evaluation.png",
            "pmc_backtest": PLOTS_DIR / "pmc_backtest.png",
        },
        "message": f"PMC training completed (quick={quick}, auc={auc:.4f})",
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="PMC crisis model training")
    parser.add_argument("--quick", action="store_true",
                        help="Run a smaller smoke-test training job.")
    args = parser.parse_args()
    return run_training(quick=args.quick)


if __name__ == "__main__":
    training_result = main()
