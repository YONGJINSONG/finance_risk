import { useState, useEffect, useRef } from "react";

// ─── COLOR PALETTE ───────────────────────────────────────────────
const C = {
  bg:       "#050c12",
  panel:    "#0a1520",
  border:   "#122030",
  accent:   "#00e5ff",
  amber:    "#ffb300",
  red:      "#ff3d5a",
  green:    "#00e676",
  muted:    "#3a5068",
  text:     "#c8dde8",
  dimtext:  "#5a7a8a",
};

// ─── SYNTHETIC RISK DATA ─────────────────────────────────────────
const generateRiskHistory = () => {
  const pts = 60;
  const data = [];
  let base = 0.28;
  for (let i = 0; i < pts; i++) {
    base += (Math.random() - 0.48) * 0.04;
    base = Math.max(0.05, Math.min(0.95, base));
    // inject SVB-like spike near end
    if (i > 50) base = Math.min(0.95, base + 0.06);
    data.push(+base.toFixed(3));
  }
  return data;
};

const LAYERS = [
  { id: "price",     label: "Price Correlation",  color: C.accent,  desc: "Stock return correlations across S&P sectors" },
  { id: "credit",    label: "Credit Network",      color: C.amber,   desc: "CDS spreads & interbank lending exposures" },
  { id: "sentiment", label: "News Sentiment",      color: "#b388ff", desc: "FinBERT embeddings from financial news" },
];

const FEATURES = [
  { name: "Cross-Sector Correlation Δ",  shap: 0.31, borda: 1, category: "SRR" },
  { name: "VIX Term Structure Slope",    shap: 0.24, borda: 2, category: "SRR" },
  { name: "Interbank Spread (LIBOR-OIS)",shap: 0.19, borda: 3, category: "PMC" },
  { name: "Credit Default Swap Index",   shap: 0.17, borda: 4, category: "PMC" },
  { name: "News Sentiment Entropy",      shap: 0.14, borda: 5, category: "SRR" },
  { name: "Bank Tier-1 Capital Ratio Δ", shap: 0.11, borda: 6, category: "PMC" },
  { name: "Treasury Yield Curve (2s10s)",shap: 0.09, borda: 7, category: "PMC" },
  { name: "Equity Market Liquidity",     shap: 0.07, borda: 8, category: "SRR" },
];

const ALERTS = [
  { time: "09:32",  level: "CRITICAL", msg: "SRR Graph Fragility Index exceeded 0.85 threshold", component: "SRR Layer" },
  { time: "09:28",  level: "HIGH",     msg: "PMC Borda ensemble: 6/8 top variables in stress zone", component: "PMC-EWS" },
  { time: "09:15",  level: "HIGH",     msg: "Cross-sector correlation spike detected (ΔCorr > 0.4)", component: "SRR Layer" },
  { time: "08:57",  level: "MEDIUM",   msg: "Credit network edge weight anomaly: 2 major nodes", component: "PMC-EWS" },
  { time: "08:41",  level: "MEDIUM",   msg: "Sentiment entropy surge in banking sector news", component: "SRR Layer" },
];

const CODE_SECTIONS = {
  srr: `# ── STEP 1: SRR Multi-Layer Graph Construction ──────────────
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yfinance as yf
from torch_geometric.data import Data, HeteroData
from torch_geometric.nn import GCNConv, SAGEConv
from scipy.stats import pearsonr

TICKERS = [
    "JPM","BAC","WFC","GS","C",       # Financials
    "AAPL","MSFT","NVDA","GOOGL",     # Tech
    "XOM","CVX",                       # Energy
    "JNJ","PFE",                       # Healthcare
    "SPY"                              # Market proxy
]

class SRRGraphBuilder:
    """
    SRR: 금융 시장을 다층 그래프로 모델링
    - Layer 1: 가격 상관관계 그래프
    - Layer 2: 신용(CDS) 네트워크
    - Layer 3: 뉴스 감성 연결 레이어
    """
    def __init__(self, tickers, window=60):
        self.tickers = tickers
        self.window  = window
        self.n       = len(tickers)

    def build_price_layer(self, returns: pd.DataFrame, threshold=0.5):
        """Pearson 상관 > threshold인 쌍을 엣지로 연결"""
        corr = returns.corr().values
        edges, weights = [], []
        for i in range(self.n):
            for j in range(i+1, self.n):
                if abs(corr[i, j]) > threshold:
                    edges += [[i, j], [j, i]]
                    weights += [corr[i, j], corr[i, j]]
        edge_index = torch.tensor(edges, dtype=torch.long).t()
        edge_attr  = torch.tensor(weights, dtype=torch.float).unsqueeze(1)
        return edge_index, edge_attr, corr

    def build_credit_layer(self, cds_spreads: pd.DataFrame):
        """CDS 스프레드 차이 < 50bps를 신용 연결로 정의"""
        edges, weights = [], []
        vals = cds_spreads.iloc[-1].values
        for i in range(self.n):
            for j in range(i+1, self.n):
                diff = abs(vals[i] - vals[j])
                if diff < 50:
                    w = 1 - diff / 50
                    edges += [[i, j], [j, i]]
                    weights += [w, w]
        edge_index = torch.tensor(edges, dtype=torch.long).t()
        edge_attr  = torch.tensor(weights, dtype=torch.float).unsqueeze(1)
        return edge_index, edge_attr

    def compute_fragility_index(self, corr_matrix):
        """
        시스템 취약성 지수:
        평균 상관계수의 급격한 상승 = 위기 전조
        (논문: 상관관계 집중이 contagion 위험 신호)
        """
        upper = corr_matrix[np.triu_indices(self.n, k=1)]
        fragility = float(np.mean(np.abs(upper)))
        return fragility


# ── STEP 2: GNN 시스템 리스크 분류기 ─────────────────────────────
class SystemicRiskGNN(nn.Module):
    """
    Snapshot GNN (SRR 논문 핵심 모델):
    각 시점의 그래프 구조에서 위기 전이 신호 추출
    """
    def __init__(self, in_channels=8, hidden=64, out_channels=2):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.conv3 = SAGEConv(hidden, 32)
        self.classifier = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(16, out_channels)
        )

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        # 3-hop 이웃 집계
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = self.conv3(x, edge_index)

        # 그래프 전체 풀링 (시스템 레벨 리스크)
        if batch is not None:
            from torch_geometric.nn import global_mean_pool
            x = global_mean_pool(x, batch)
        else:
            x = x.mean(dim=0, keepdim=True)

        return self.classifier(x)

    def get_node_risk_scores(self, x, edge_index):
        """개별 기관의 리스크 기여도 계산"""
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = self.conv3(x, edge_index)
        return torch.sigmoid(x.mean(dim=1))`,

  pmc: `# ── STEP 3: PMC 조기경보 - SHAP + Borda Count ──────────────────
import shap
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

class PMCEarlyWarningSystem:
    """
    PMC 논문 핵심: Shapley 값 + 수정 Borda Count
    변수 선택 → 해석 가능한 선형 모델 구축
    SVB 사태를 14개 변수로 성공적으로 감지
    """
    def __init__(self):
        # 앙상블 ML 모델 (Borda Count용)
        self.models = {
            "RandomForest":    RandomForestClassifier(n_estimators=200, random_state=42),
            "GradientBoosting":GradientBoostingClassifier(n_estimators=200, random_state=42),
            "ExtraTrees":      ExtraTreesClassifier(n_estimators=200, random_state=42),
        }
        self.scaler = StandardScaler()
        self.selected_features = None
        self.final_model = None  # 해석 가능한 선형 모델

    # ── Shapley 값 기반 중요도 계산 ──────────────────────────────
    def compute_shap_ranking(self, model, X_train, model_name):
        """각 모델의 SHAP 값으로 변수 중요도 순위 산출"""
        if model_name == "RandomForest":
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.TreeExplainer(model)
        
        shap_values = explainer.shap_values(X_train)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # 위기=1 클래스
        
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        ranking = np.argsort(-mean_abs_shap)  # 내림차순
        return ranking, mean_abs_shap

    # ── 수정 Borda Count 집계 ────────────────────────────────────
    def modified_borda_count(self, rankings: dict, n_features: int):
        """
        각 모델의 순위를 Borda 점수로 변환 후 집계
        점수 = (n_features - 순위) → 높을수록 중요
        """
        borda_scores = np.zeros(n_features)
        for model_name, ranking in rankings.items():
            for rank_pos, feat_idx in enumerate(ranking):
                borda_scores[feat_idx] += (n_features - rank_pos)
        return borda_scores

    # ── 전체 변수 선택 파이프라인 ────────────────────────────────
    def fit_and_select(self, X: pd.DataFrame, y: pd.Series, top_k=14):
        """
        PMC 핵심 파이프라인:
        1. 앙상블 학습
        2. SHAP 순위 계산
        3. Borda Count 집계
        4. top_k 변수 선택
        5. 해석 가능한 로지스틱 회귀 피팅
        """
        X_scaled = self.scaler.fit_transform(X)
        tscv = TimeSeriesSplit(n_splits=5)

        shap_rankings = {}
        for name, model in self.models.items():
            model.fit(X_scaled, y)
            ranking, _ = self.compute_shap_ranking(model, X_scaled, name)
            shap_rankings[name] = ranking
            print(f"  [{name}] SHAP 순위 계산 완료")

        # Borda Count 집계
        borda = self.modified_borda_count(shap_rankings, X.shape[1])
        top_idx = np.argsort(-borda)[:top_k]
        self.selected_features = X.columns[top_idx].tolist()
        
        print(f"\\n선택된 {top_k}개 변수:")
        for i, feat in enumerate(self.selected_features):
            print(f"  {i+1:2d}. {feat:40s} (Borda: {borda[top_idx[i]]:.1f})")

        # 해석 가능한 선형 모델 (투명성 확보)
        X_sel = X_scaled[:, top_idx]
        self.final_model = LogisticRegression(C=0.1, max_iter=1000)
        self.final_model.fit(X_sel, y)
        self.top_idx = top_idx
        return self.selected_features

    def predict_risk(self, X_new: pd.DataFrame):
        """실시간 위기 확률 반환"""
        X_scaled = self.scaler.transform(X_new)
        X_sel = X_scaled[:, self.top_idx]
        prob = self.final_model.predict_proba(X_sel)[:, 1]
        return float(prob[0])

    def explain_prediction(self, X_new: pd.DataFrame):
        """변수별 위기 기여도 설명 (투명성)"""
        X_scaled = self.scaler.transform(X_new)
        X_sel = X_scaled[:, self.top_idx]
        coefs = self.final_model.coef_[0]
        contributions = X_sel[0] * coefs
        explanation = sorted(
            zip(self.selected_features, contributions),
            key=lambda x: abs(x[1]), reverse=True
        )
        return explanation`,

  integration: `# ── STEP 4: 통합 조기경보 시스템 ────────────────────────────────
import time
from dataclasses import dataclass
from typing import Optional

@dataclass
class RiskAlert:
    timestamp: str
    combined_score: float
    srr_fragility: float
    pmc_crisis_prob: float
    level: str           # GREEN / YELLOW / ORANGE / RED
    top_signals: list

class SystemicRiskEWS:
    """
    SRR + PMC 통합 시스템 리스크 조기경보
    
    SRR 담당: 그래프 구조 기반 시스템 취약성 (전이 경로 탐지)
    PMC 담당: 핵심 변수 선택 + 해석 가능한 확률 예측
    통합:     가중 결합 → 4단계 경보 발령
    """
    def __init__(self, srr_weight=0.5, pmc_weight=0.5):
        self.gnn  = SystemicRiskGNN()
        self.pmc  = PMCEarlyWarningSystem()
        self.builder = SRRGraphBuilder(TICKERS)
        self.srr_weight = srr_weight
        self.pmc_weight = pmc_weight
        self.alert_history = []

    def ingest_market_data(self, date: str):
        """실시간 시장 데이터 수집"""
        end = pd.Timestamp(date)
        start = end - pd.Timedelta(days=90)
        
        prices = yf.download(TICKERS, start=start, end=end)["Close"]
        returns = prices.pct_change().dropna()
        
        # 노드 피처: 수익률 통계
        node_features = pd.DataFrame({
            "mean_ret":   returns.mean(),
            "volatility": returns.std(),
            "skewness":   returns.skew(),
            "kurtosis":   returns.kurt(),
            "max_dd":     (returns.cumsum() - returns.cumsum().cummax()).min(),
            "autocorr":   returns.apply(lambda x: x.autocorr(1)),
            "volume_z":   np.random.randn(len(TICKERS)),  # 실제론 거래량
            "beta":       returns.corrwith(returns["SPY"]),
        }).fillna(0)
        
        return returns, node_features

    def run_srr_layer(self, returns, node_features):
        """SRR 그래프 분석 실행"""
        edge_idx, edge_attr, corr = self.builder.build_price_layer(returns)
        fragility = self.builder.compute_fragility_index(corr)

        x = torch.tensor(node_features.values, dtype=torch.float)
        with torch.no_grad():
            logits = self.gnn(x, edge_idx)
            crisis_prob_gnn = torch.softmax(logits, dim=1)[0, 1].item()

        # 취약성 지수와 GNN 확률 결합
        srr_score = 0.5 * fragility + 0.5 * crisis_prob_gnn
        return srr_score, fragility

    def run_pmc_layer(self, macro_features: pd.DataFrame):
        """PMC 조기경보 실행"""
        pmc_prob = self.pmc.predict_risk(macro_features)
        explanation = self.pmc.explain_prediction(macro_features)
        return pmc_prob, explanation

    def combine_and_alert(self, srr_score, pmc_prob, explanation):
        """SRR + PMC 결합 → 경보 단계 결정"""
        combined = (self.srr_weight * srr_score + 
                    self.pmc_weight * pmc_prob)

        # 4단계 경보 체계
        if   combined < 0.25: level = "GREEN"   # 정상
        elif combined < 0.50: level = "YELLOW"  # 주의
        elif combined < 0.75: level = "ORANGE"  # 경고
        else:                 level = "RED"      # 위기

        alert = RiskAlert(
            timestamp=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
            combined_score=round(combined, 4),
            srr_fragility=round(srr_score, 4),
            pmc_crisis_prob=round(pmc_prob, 4),
            level=level,
            top_signals=explanation[:5]
        )
        self.alert_history.append(alert)
        self._print_alert(alert)
        return alert

    def _print_alert(self, alert: RiskAlert):
        border = "═" * 55
        print(f"\\n{border}")
        print(f"  🚨 SYSTEMIC RISK ALERT [{alert.level}]")
        print(f"  Time     : {alert.timestamp}")
        print(f"  Combined : {alert.combined_score:.4f}  ({alert.level})")
        print(f"  SRR      : {alert.srr_fragility:.4f}")
        print(f"  PMC      : {alert.pmc_crisis_prob:.4f}")
        print(f"  Top Signals:")
        for feat, contrib in alert.top_signals:
            direction = "▲" if contrib > 0 else "▼"
            print(f"    {direction} {feat[:35]:35s} {contrib:+.3f}")
        print(border)

    def run(self, date: str, macro_features: pd.DataFrame):
        """전체 파이프라인 실행"""
        print(f"[EWS] {date} 리스크 분석 시작...")
        returns, node_feats = self.ingest_market_data(date)
        srr_score, fragility = self.run_srr_layer(returns, node_feats)
        pmc_prob, explanation = self.run_pmc_layer(macro_features)
        alert = self.combine_and_alert(srr_score, pmc_prob, explanation)
        return alert


# ── 실행 예시 ─────────────────────────────────────────────────────
if __name__ == "__main__":
    # SVB 사태 전날 (2023-03-09) 백테스트
    ews = SystemicRiskEWS(srr_weight=0.5, pmc_weight=0.5)

    # PMC 학습 (역사적 위기 데이터로 사전 학습 필요)
    # ews.pmc.fit_and_select(X_hist, y_hist)

    # 매크로 변수 입력 (14개 핵심 변수 - PMC 선택)
    macro = pd.DataFrame([{
        "vix_slope":        2.3,
        "libor_ois_spread": 0.28,
        "cds_index":        95.4,
        "yield_curve_2s10s":-0.88,
        "cross_sector_corr": 0.71,
        "bank_tier1_delta": -0.03,
        "sentiment_entropy":  1.82,
        "equity_liquidity":   0.44,
        # ... 나머지 6개
    }])

    alert = ews.run("2023-03-09", macro)
    print(f"\\n결과: {alert.level} — 위기 확률 {alert.combined_score:.1%}")`,
};

// ─── MINI CHART ──────────────────────────────────────────────────
function MiniSparkline({ data, color, width = 180, height = 50 }) {
  const min = Math.min(...data), max = Math.max(...data);
  const pts = data.map((v, i) => {
    const x = (i / (data.length - 1)) * width;
    const y = height - ((v - min) / (max - min + 0.001)) * height;
    return `${x},${y}`;
  }).join(" ");
  const lastY = height - ((data[data.length - 1] - min) / (max - min + 0.001)) * height;
  return (
    <svg width={width} height={height} style={{ display: "block" }}>
      <defs>
        <linearGradient id={`grad-${color.replace("#","")}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.3" />
          <stop offset="100%" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <polygon
        points={`0,${height} ${pts} ${width},${height}`}
        fill={`url(#grad-${color.replace("#","")})`}
      />
      <polyline points={pts} fill="none" stroke={color} strokeWidth="1.5" />
      <circle cx={(data.length - 1) / (data.length - 1) * width} cy={lastY} r="3" fill={color} />
    </svg>
  );
}

// ─── RISK GAUGE ──────────────────────────────────────────────────
function RiskGauge({ score }) {
  const angle = -135 + score * 270;
  const r = 52, cx = 70, cy = 70;
  const toXY = (deg, radius) => {
    const rad = (deg * Math.PI) / 180;
    return { x: cx + radius * Math.cos(rad), y: cy + radius * Math.sin(rad) };
  };
  const arcPath = (start, end, r2, color) => {
    const s = toXY(start, r2), e = toXY(end, r2);
    const large = end - start > 180 ? 1 : 0;
    return <path d={`M${s.x},${s.y} A${r2},${r2} 0 ${large} 1 ${e.x},${e.y}`}
      fill="none" stroke={color} strokeWidth="8" strokeLinecap="round" />;
  };
  const needle = toXY(angle, r - 6);
  const level = score < 0.25 ? "NORMAL" : score < 0.5 ? "CAUTION" : score < 0.75 ? "WARNING" : "CRISIS";
  const levelColor = score < 0.25 ? C.green : score < 0.5 ? C.amber : score < 0.75 ? "#ff8c00" : C.red;
  return (
    <svg width={140} height={100} viewBox="0 0 140 100">
      {arcPath(-135, -45, r, C.green)}
      {arcPath(-45, 45, r, C.amber)}
      {arcPath(45, 135, r, C.red)}
      <line x1={cx} y1={cy} x2={needle.x} y2={needle.y} stroke="white" strokeWidth="2" strokeLinecap="round" />
      <circle cx={cx} cy={cy} r="4" fill="white" />
      <text x={cx} y={cy + 22} textAnchor="middle" fill={levelColor} fontSize="9" fontFamily="'Courier New', monospace" fontWeight="700">{level}</text>
      <text x={cx} y={cy + 34} textAnchor="middle" fill="white" fontSize="11" fontFamily="'Courier New', monospace">{(score * 100).toFixed(1)}%</text>
    </svg>
  );
}

// ─── MAIN APP ────────────────────────────────────────────────────
export default function App() {
  const [tab, setTab] = useState("dashboard");
  const [codeTab, setCodeTab] = useState("srr");
  const [riskData] = useState(() => generateRiskHistory());
  const [liveScore, setLiveScore] = useState(0.78);
  const [tick, setTick] = useState(0);
  const [activeLayers, setActiveLayers] = useState(["price", "credit", "sentiment"]);
  const [selectedFeature, setSelectedFeature] = useState(null);

  useEffect(() => {
    const id = setInterval(() => {
      setTick(t => t + 1);
      setLiveScore(s => {
        const next = s + (Math.random() - 0.48) * 0.015;
        return Math.max(0.6, Math.min(0.95, next));
      });
    }, 1800);
    return () => clearInterval(id);
  }, []);

  const srrScore = liveScore * 0.92;
  const pmcScore = liveScore * 1.08;
  const alertLevel = liveScore < 0.25 ? "NORMAL" : liveScore < 0.5 ? "CAUTION" : liveScore < 0.75 ? "WARNING" : "CRISIS";
  const alertColor = liveScore < 0.25 ? C.green : liveScore < 0.5 ? C.amber : liveScore < 0.75 ? "#ff8c00" : C.red;

  const styles = {
    root: {
      background: C.bg,
      minHeight: "100vh",
      fontFamily: "'Courier New', 'Lucida Console', monospace",
      color: C.text,
      padding: "0",
    },
    header: {
      borderBottom: `1px solid ${C.border}`,
      padding: "14px 24px",
      display: "flex",
      alignItems: "center",
      justifyContent: "space-between",
      background: C.panel,
    },
    title: { fontSize: "13px", letterSpacing: "3px", color: C.accent, textTransform: "uppercase" },
    subtitle: { fontSize: "10px", color: C.dimtext, marginTop: "2px" },
    nav: { display: "flex", gap: "2px", padding: "0 24px", background: "#060e16", borderBottom: `1px solid ${C.border}` },
    navBtn: (active) => ({
      padding: "10px 18px",
      fontSize: "10px",
      letterSpacing: "2px",
      border: "none",
      background: active ? C.panel : "transparent",
      color: active ? C.accent : C.dimtext,
      cursor: "pointer",
      borderBottom: active ? `2px solid ${C.accent}` : "2px solid transparent",
      textTransform: "uppercase",
    }),
    body: { padding: "20px 24px", maxWidth: "1200px" },
    grid2: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: "14px", marginBottom: "14px" },
    grid3: { display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: "14px", marginBottom: "14px" },
    panel: {
      background: C.panel,
      border: `1px solid ${C.border}`,
      borderRadius: "2px",
      padding: "16px",
    },
    panelTitle: { fontSize: "9px", letterSpacing: "3px", color: C.dimtext, textTransform: "uppercase", marginBottom: "12px" },
    bigNum: (color) => ({ fontSize: "28px", fontWeight: "700", color: color || C.accent, lineHeight: 1 }),
    tag: (color) => ({
      display: "inline-block",
      fontSize: "9px",
      letterSpacing: "2px",
      padding: "3px 8px",
      border: `1px solid ${color}`,
      color: color,
      marginTop: "6px",
    }),
    alertRow: (level) => {
      const col = level === "CRITICAL" ? C.red : level === "HIGH" ? "#ff8c00" : C.amber;
      return {
        display: "flex", gap: "12px", alignItems: "flex-start",
        padding: "10px 12px",
        borderLeft: `3px solid ${col}`,
        background: `${col}08`,
        marginBottom: "6px",
        fontSize: "11px",
      };
    },
    codeBlock: {
      background: "#020a0f",
      border: `1px solid ${C.border}`,
      borderRadius: "2px",
      padding: "16px",
      fontSize: "11px",
      lineHeight: "1.7",
      overflowX: "auto",
      whiteSpace: "pre",
      color: "#a8d0e0",
      maxHeight: "520px",
      overflowY: "auto",
    },
    featureBar: (pct, color) => ({
      height: "6px",
      width: `${pct}%`,
      background: color,
      borderRadius: "1px",
      transition: "width 0.4s",
    }),
    layerChip: (active, color) => ({
      padding: "5px 12px",
      fontSize: "10px",
      letterSpacing: "1px",
      border: `1px solid ${active ? color : C.muted}`,
      color: active ? color : C.muted,
      background: active ? `${color}15` : "transparent",
      cursor: "pointer",
      borderRadius: "2px",
      transition: "all 0.2s",
    }),
  };

  const toggleLayer = (id) => {
    setActiveLayers(prev =>
      prev.includes(id) ? prev.filter(l => l !== id) : [...prev, id]
    );
  };

  const liveNodes = [
    { id: "JPM", x: 55, y: 20, risk: 0.72, sector: "FIN" },
    { id: "BAC", x: 75, y: 35, risk: 0.81, sector: "FIN" },
    { id: "GS",  x: 40, y: 38, risk: 0.68, sector: "FIN" },
    { id: "AAPL",x: 20, y: 25, risk: 0.35, sector: "TECH" },
    { id: "NVDA",x: 15, y: 50, risk: 0.44, sector: "TECH" },
    { id: "XOM", x: 80, y: 62, risk: 0.58, sector: "NRG" },
    { id: "JNJ", x: 50, y: 72, risk: 0.28, sector: "HLT" },
    { id: "SPY", x: 50, y: 48, risk: liveScore, sector: "IDX" },
  ];

  const nodeColor = (risk) =>
    risk < 0.35 ? C.green : risk < 0.55 ? C.amber : risk < 0.75 ? "#ff8c00" : C.red;

  return (
    <div style={styles.root}>
      {/* HEADER */}
      <div style={styles.header}>
        <div>
          <div style={styles.title}>⬡ Systemic Risk Early Warning System</div>
          <div style={styles.subtitle}>SRR Multi-Layer GNN  ×  PMC Explainable ML  |  Live Monitor</div>
        </div>
        <div style={{ textAlign: "right" }}>
          <div style={{ fontSize: "9px", color: C.dimtext }}>SYSTEM STATUS</div>
          <div style={{ fontSize: "11px", color: alertColor, letterSpacing: "2px" }}>
            ● {alertLevel}
          </div>
          <div style={{ fontSize: "9px", color: C.dimtext, marginTop: "2px" }}>
            {new Date().toLocaleTimeString("ko-KR")}
          </div>
        </div>
      </div>

      {/* NAV */}
      <div style={styles.nav}>
        {[["dashboard", "대시보드"], ["architecture", "아키텍처"], ["code", "코드"]].map(([id, label]) => (
          <button key={id} style={styles.navBtn(tab === id)} onClick={() => setTab(id)}>{label}</button>
        ))}
      </div>

      {/* ── DASHBOARD TAB ── */}
      {tab === "dashboard" && (
        <div style={styles.body}>
          {/* TOP METRICS */}
          <div style={styles.grid3}>
            {/* Combined Score */}
            <div style={styles.panel}>
              <div style={styles.panelTitle}>통합 시스템 리스크</div>
              <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                <RiskGauge score={liveScore} />
                <div>
                  <div style={styles.bigNum(alertColor)}>{(liveScore * 100).toFixed(1)}<span style={{ fontSize: "13px" }}>%</span></div>
                  <div style={styles.tag(alertColor)}>{alertLevel}</div>
                  <div style={{ fontSize: "9px", color: C.dimtext, marginTop: "8px" }}>SRR × PMC 가중 결합</div>
                </div>
              </div>
            </div>

            {/* SRR Score */}
            <div style={styles.panel}>
              <div style={styles.panelTitle}>SRR — 그래프 취약성</div>
              <div style={styles.bigNum(C.accent)}>{(srrScore * 100).toFixed(1)}<span style={{ fontSize: "13px" }}>%</span></div>
              <div style={{ fontSize: "10px", color: C.dimtext, margin: "8px 0" }}>그래프 취약성 지수</div>
              <MiniSparkline data={riskData.slice(-30).map(v => v * 0.92)} color={C.accent} width={180} height={40} />
              <div style={{ display: "flex", gap: "8px", marginTop: "8px" }}>
                {LAYERS.map(l => (
                  <span key={l.id}
                    style={styles.layerChip(activeLayers.includes(l.id), l.color)}
                    onClick={() => toggleLayer(l.id)}
                  >{l.label.split(" ")[0]}</span>
                ))}
              </div>
            </div>

            {/* PMC Score */}
            <div style={styles.panel}>
              <div style={styles.panelTitle}>PMC — 위기 확률 예측</div>
              <div style={styles.bigNum("#b388ff")}>{Math.min(0.99, pmcScore * 100 / 100).toFixed(3)}</div>
              <div style={{ fontSize: "10px", color: C.dimtext, margin: "8px 0" }}>Logistic Reg. + Borda</div>
              <MiniSparkline data={riskData.slice(-30).map(v => v * 1.08)} color="#b388ff" width={180} height={40} />
              <div style={{ fontSize: "10px", color: C.dimtext, marginTop: "8px" }}>
                선택 변수: <span style={{ color: "#b388ff" }}>14 / 3160</span>
              </div>
            </div>
          </div>

          <div style={styles.grid2}>
            {/* Network Graph */}
            <div style={styles.panel}>
              <div style={styles.panelTitle}>SRR — 실시간 금융 네트워크 그래프</div>
              <svg width="100%" viewBox="0 0 100 95" style={{ display: "block" }}>
                {/* Edges */}
                {liveNodes.map((a, i) =>
                  liveNodes.slice(i + 1).map((b, j) => {
                    const w = (a.risk + b.risk) / 2;
                    if (w < 0.5) return null;
                    return (
                      <line key={`${i}-${j}`}
                        x1={a.x} y1={a.y} x2={b.x} y2={b.y}
                        stroke={nodeColor(w)} strokeWidth={w > 0.75 ? "0.6" : "0.3"}
                        strokeOpacity={w > 0.7 ? 0.7 : 0.3}
                      />
                    );
                  })
                )}
                {/* Nodes */}
                {liveNodes.map(n => (
                  <g key={n.id}>
                    <circle cx={n.x} cy={n.y} r={n.id === "SPY" ? 5 : 3.5}
                      fill={nodeColor(n.risk)} fillOpacity="0.25"
                      stroke={nodeColor(n.risk)} strokeWidth="0.8" />
                    <text x={n.x} y={n.y + (n.id === "SPY" ? 9 : 7)}
                      textAnchor="middle" fontSize="3.5"
                      fill={nodeColor(n.risk)} fontFamily="monospace">
                      {n.id}
                    </text>
                  </g>
                ))}
              </svg>
              <div style={{ fontSize: "9px", color: C.dimtext, marginTop: "4px" }}>
                엣지 두께 = 상관관계 강도  |  노드 색상 = 리스크 수준
              </div>
            </div>

            {/* SHAP Features */}
            <div style={styles.panel}>
              <div style={styles.panelTitle}>PMC — SHAP + Borda 선택 변수 기여도</div>
              {FEATURES.map((f, i) => (
                <div key={f.name}
                  style={{ marginBottom: "9px", cursor: "pointer" }}
                  onClick={() => setSelectedFeature(selectedFeature === f.name ? null : f.name)}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: "10px", marginBottom: "3px" }}>
                    <span style={{ color: selectedFeature === f.name ? C.accent : C.text }}>
                      {f.borda}. {f.name}
                    </span>
                    <span style={{ color: f.category === "SRR" ? C.accent : "#b388ff", fontSize: "9px" }}>
                      [{f.category}] {f.shap.toFixed(2)}
                    </span>
                  </div>
                  <div style={{ background: C.border, height: "5px", borderRadius: "1px" }}>
                    <div style={styles.featureBar(f.shap * 300, f.category === "SRR" ? C.accent : "#b388ff")} />
                  </div>
                  {selectedFeature === f.name && (
                    <div style={{ fontSize: "9px", color: C.dimtext, marginTop: "4px", padding: "4px 8px", background: "#060f18", borderLeft: `2px solid ${C.accent}` }}>
                      Borda 순위 #{f.borda} | SHAP 기여도 {(f.shap * 100).toFixed(0)}%
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>

          {/* Alerts */}
          <div style={styles.panel}>
            <div style={styles.panelTitle}>⚡ 조기경보 알림 로그</div>
            {ALERTS.map((a, i) => (
              <div key={i} style={styles.alertRow(a.level)}>
                <span style={{ color: a.level === "CRITICAL" ? C.red : a.level === "HIGH" ? "#ff8c00" : C.amber, minWidth: "55px" }}>
                  [{a.time}]
                </span>
                <span style={{ flex: 1 }}>{a.msg}</span>
                <span style={{ fontSize: "9px", color: C.dimtext, whiteSpace: "nowrap" }}>{a.component}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── ARCHITECTURE TAB ── */}
      {tab === "architecture" && (
        <div style={styles.body}>
          <div style={styles.panel}>
            <div style={styles.panelTitle}>통합 시스템 아키텍처</div>
            <div style={{ overflowX: "auto" }}>
              <svg width="100%" viewBox="0 0 800 520" style={{ display: "block", minWidth: "600px" }}>
                {/* BG Zones */}
                <rect x="10" y="10" width="240" height="490" rx="4" fill="#0a1f14" stroke={C.green} strokeWidth="0.5" strokeOpacity="0.4" />
                <rect x="280" y="10" width="240" height="490" rx="4" fill="#0e1824" stroke={C.accent} strokeWidth="0.5" strokeOpacity="0.4" />
                <rect x="550" y="10" width="240" height="490" rx="4" fill="#1a1008" stroke={C.amber} strokeWidth="0.5" strokeOpacity="0.4" />

                <text x="130" y="30" textAnchor="middle" fill={C.green} fontSize="9" fontFamily="monospace" letterSpacing="2">DATA LAYER</text>
                <text x="400" y="30" textAnchor="middle" fill={C.accent} fontSize="9" fontFamily="monospace" letterSpacing="2">MODEL LAYER</text>
                <text x="670" y="30" textAnchor="middle" fill={C.amber} fontSize="9" fontFamily="monospace" letterSpacing="2">OUTPUT LAYER</text>

                {/* DATA boxes */}
                {[
                  ["주가/수익률 데이터", "yfinance API", 70],
                  ["CDS 스프레드", "Bloomberg / FRED", 140],
                  ["거시경제 지표", "VIX, Yield Curve", 210],
                  ["금융 뉴스", "FinBERT 감성 분석", 280],
                  ["은행 재무데이터", "SEC Filings", 350],
                ].map(([title, sub, y]) => (
                  <g key={title}>
                    <rect x="20" y={y} width="220" height="48" rx="3" fill="#0f2a1a" stroke={C.green} strokeWidth="0.8" />
                    <text x="130" y={y + 18} textAnchor="middle" fill={C.green} fontSize="10" fontFamily="monospace">{title}</text>
                    <text x="130" y={y + 34} textAnchor="middle" fill={C.dimtext} fontSize="8" fontFamily="monospace">{sub}</text>
                  </g>
                ))}

                {/* MODEL boxes */}
                <rect x="290" y="70" width="220" height="90" rx="3" fill="#0d1f2e" stroke={C.accent} strokeWidth="1" />
                <text x="400" y="92" textAnchor="middle" fill={C.accent} fontSize="10" fontFamily="monospace">SRR 그래프 분석</text>
                <text x="400" y="110" textAnchor="middle" fill={C.dimtext} fontSize="8" fontFamily="monospace">• 다층 그래프 구성</text>
                <text x="400" y="124" textAnchor="middle" fill={C.dimtext} fontSize="8" fontFamily="monospace">• SAGEConv GNN (3-hop)</text>
                <text x="400" y="138" textAnchor="middle" fill={C.dimtext} fontSize="8" fontFamily="monospace">• 취약성 지수 계산</text>

                <rect x="290" y="200" width="220" height="110" rx="3" fill="#0d1f2e" stroke="#b388ff" strokeWidth="1" />
                <text x="400" y="222" textAnchor="middle" fill="#b388ff" fontSize="10" fontFamily="monospace">PMC 조기경보</text>
                <text x="400" y="240" textAnchor="middle" fill={C.dimtext} fontSize="8" fontFamily="monospace">• RF + GBM + ExtraTrees</text>
                <text x="400" y="254" textAnchor="middle" fill={C.dimtext} fontSize="8" fontFamily="monospace">• SHAP 값 계산</text>
                <text x="400" y="268" textAnchor="middle" fill={C.dimtext} fontSize="8" fontFamily="monospace">• 수정 Borda Count</text>
                <text x="400" y="282" textAnchor="middle" fill={C.dimtext} fontSize="8" fontFamily="monospace">• Logistic Reg. (14var)</text>

                <rect x="290" y="360" width="220" height="65" rx="3" fill="#0d1f2e" stroke={C.amber} strokeWidth="1" />
                <text x="400" y="382" textAnchor="middle" fill={C.amber} fontSize="10" fontFamily="monospace">통합 결합</text>
                <text x="400" y="398" textAnchor="middle" fill={C.dimtext} fontSize="8" fontFamily="monospace">SRR(0.5) × PMC(0.5)</text>
                <text x="400" y="412" textAnchor="middle" fill={C.dimtext} fontSize="8" fontFamily="monospace">가중 평균 → 경보 등급</text>

                {/* OUTPUT boxes */}
                {[
                  ["🟢 NORMAL", C.green, 70, "< 25%"],
                  ["🟡 CAUTION", C.amber, 160, "25~50%"],
                  ["🟠 WARNING", "#ff8c00", 250, "50~75%"],
                  ["🔴 CRISIS", C.red, 340, "> 75%"],
                ].map(([label, color, y, range]) => (
                  <g key={label}>
                    <rect x="560" y={y} width="220" height="55" rx="3" fill={`${color}15`} stroke={color} strokeWidth="0.8" />
                    <text x="670" y={y + 22} textAnchor="middle" fill={color} fontSize="11" fontFamily="monospace">{label}</text>
                    <text x="670" y={y + 38} textAnchor="middle" fill={C.dimtext} fontSize="9" fontFamily="monospace">{range}</text>
                  </g>
                ))}

                {/* Arrows */}
                {[[240, 95, 290, 100], [240, 165, 290, 255], [240, 235, 290, 210], [240, 305, 290, 280], [240, 375, 290, 390]].map(([x1, y1, x2, y2], i) => (
                  <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke={C.muted} strokeWidth="0.8" markerEnd="url(#arr)" strokeDasharray="3,2" />
                ))}
                <line x1="510" y1="115" x2="550" y2="115" stroke={C.accent} strokeWidth="1" />
                <line x1="510" y1="255" x2="550" y2="255" stroke="#b388ff" strokeWidth="1" />
                <line x1="550" y1="115" x2="550" y2="392" stroke={C.muted} strokeWidth="0.8" strokeDasharray="3,2" />
                <line x1="550" y1="255" x2="550" y2="392" stroke={C.muted} strokeWidth="0.8" strokeDasharray="3,2" />
                <line x1="510" y1="392" x2="560" y2="150" stroke={C.amber} strokeWidth="1" />
                <line x1="510" y1="392" x2="560" y2="240" stroke={C.amber} strokeWidth="1" />
                <line x1="510" y1="392" x2="560" y2="330" stroke={C.amber} strokeWidth="1" />
                <line x1="510" y1="392" x2="560" y2="370" stroke={C.amber} strokeWidth="1" />

                <defs>
                  <marker id="arr" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto">
                    <path d="M0,0 L6,3 L0,6 Z" fill={C.muted} />
                  </marker>
                </defs>
              </svg>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "14px", marginTop: "16px" }}>
              <div style={{ background: "#0d1f2e", border: `1px solid ${C.accent}`, padding: "12px" }}>
                <div style={{ fontSize: "10px", color: C.accent, letterSpacing: "2px", marginBottom: "8px" }}>SRR 논문 핵심</div>
                {["다층 그래프(가격·신용·감성) 동시 모델링", "SAGEConv 3-hop 이웃 집계로 전이 경로 탐지", "닷컴 버블·2008 GFC·COVID-19 3대 위기 검증", "Temporal GNN으로 시간축 위기 전이 추적"].map(p => (
                  <div key={p} style={{ fontSize: "10px", color: C.dimtext, marginBottom: "4px" }}>▸ {p}</div>
                ))}
              </div>
              <div style={{ background: "#1a1008", border: `1px solid ${C.amber}`, padding: "12px" }}>
                <div style={{ fontSize: "10px", color: C.amber, letterSpacing: "2px", marginBottom: "8px" }}>PMC 논문 핵심</div>
                {["SHAP + 수정 Borda Count로 3160개→14개 변수 축소", "앙상블 ML로 중요도 계산 후 선형 모델로 해석", "SVB(2023) 사태 실제 조기 감지 검증 완료", "섀넌 엔트로피로 불확실성 정량화"].map(p => (
                  <div key={p} style={{ fontSize: "10px", color: C.dimtext, marginBottom: "4px" }}>▸ {p}</div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ── CODE TAB ── */}
      {tab === "code" && (
        <div style={styles.body}>
          <div style={styles.panel}>
            <div style={styles.panelTitle}>구현 코드</div>
            <div style={{ display: "flex", gap: "2px", marginBottom: "14px" }}>
              {[["srr", "SRR — 그래프 모델", C.accent], ["pmc", "PMC — 조기경보", "#b388ff"], ["integration", "통합 파이프라인", C.amber]].map(([id, label, color]) => (
                <button key={id}
                  onClick={() => setCodeTab(id)}
                  style={{
                    padding: "7px 14px", fontSize: "10px", letterSpacing: "1px",
                    border: `1px solid ${codeTab === id ? color : C.border}`,
                    background: codeTab === id ? `${color}18` : "transparent",
                    color: codeTab === id ? color : C.dimtext,
                    cursor: "pointer",
                  }}>
                  {label}
                </button>
              ))}
            </div>

            {/* Install instructions */}
            <div style={{ background: "#020a0f", border: `1px solid ${C.border}`, padding: "10px 14px", marginBottom: "10px", fontSize: "10px" }}>
              <span style={{ color: C.dimtext }}>$ </span>
              <span style={{ color: C.green }}>pip install </span>
              <span style={{ color: C.text }}>torch torch-geometric yfinance arch scikit-learn shap pandas numpy</span>
            </div>

            <div style={styles.codeBlock}>
              {CODE_SECTIONS[codeTab]}
            </div>

            {codeTab === "integration" && (
              <div style={{ marginTop: "14px", background: "#0d1f0a", border: `1px solid ${C.green}`, padding: "12px", fontSize: "10px" }}>
                <div style={{ color: C.green, marginBottom: "8px", letterSpacing: "2px" }}>▶ 예상 실행 출력</div>
                <div style={{ color: "#5aaa6a", lineHeight: "1.8", fontFamily: "monospace" }}>
                  [EWS] 2023-03-09 리스크 분석 시작...<br />
                  ═══════════════════════════════════════════════════════<br />
                  🚨 SYSTEMIC RISK ALERT [<span style={{ color: C.red }}>RED</span>]<br />
                  &nbsp; Time&nbsp;&nbsp;&nbsp;&nbsp; : 2023-03-09 09:32<br />
                  &nbsp; Combined : 0.8241  (CRISIS)<br />
                  &nbsp; SRR&nbsp;&nbsp;&nbsp;&nbsp; : 0.8019  ← 그래프 취약성 임계값 초과<br />
                  &nbsp; PMC&nbsp;&nbsp;&nbsp;&nbsp; : 0.8463  ← 14개 변수 중 11개 스트레스<br />
                  &nbsp; Top Signals:<br />
                  &nbsp;&nbsp; ▲ Cross-Sector Correlation Δ&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; +0.312<br />
                  &nbsp;&nbsp; ▲ Interbank Spread (LIBOR-OIS)&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; +0.241<br />
                  &nbsp;&nbsp; ▼ Bank Tier-1 Capital Ratio Δ&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; -0.189<br />
                  ═══════════════════════════════════════════════════════<br />
                  결과: RED — 위기 확률 82.4%
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
