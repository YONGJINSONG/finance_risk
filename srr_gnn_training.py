"""
SRR (Systemic Risk Radar) — GNN 학습 루프
논문: Neela (2025) arXiv:2512.17185

구현 내용:
  ① 다층 그래프 생성 (가격 / 신용 / 감성)
  ② 5개 위기 스냅샷 데이터셋 구성
  ③ SAGEConv GNN 학습 + 조기종료 + LR 스케줄링
  ④ 위기별 백테스트 & 취약성 지수 추적
  ⑤ 노드별 리스크 기여도 시각화
"""

import warnings, random
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from finance_risk_config import MODELS_DIR, PLOTS_DIR

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from torch_geometric.data import Data, DataLoader as PyGLoader
from torch_geometric.nn import SAGEConv, global_mean_pool, global_max_pool

from sklearn.metrics import roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────────────────────────
# 0. 재현성 고정
# ─────────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────────
# 1. 금융 네트워크 노드 정의
#    실제: S&P 500 섹터 대표 종목 / 주요 은행
# ─────────────────────────────────────────────────────────────────

NODES = [
    # (id, 이름,         섹터)
    (0,  "JPMorgan",     "BANK"),
    (1,  "BankAmerica",  "BANK"),
    (2,  "Goldman",      "BANK"),
    (3,  "WellsFargo",   "BANK"),
    (4,  "Citigroup",    "BANK"),
    (5,  "Apple",        "TECH"),
    (6,  "Microsoft",    "TECH"),
    (7,  "Nvidia",       "TECH"),
    (8,  "ExxonMobil",   "ENERGY"),
    (9,  "Chevron",      "ENERGY"),
    (10, "JohnsonJohn",  "HEALTH"),
    (11, "Pfizer",       "HEALTH"),
    (12, "Amazon",       "CONSUMER"),
    (13, "WalMart",      "CONSUMER"),
    (14, "SPY_INDEX",    "INDEX"),
]
N_NODES   = len(NODES)
NODE_IDS  = [n[0] for n in NODES]
NODE_NAMES= [n[1] for n in NODES]
NODE_SECS = [n[2] for n in NODES]
SECTORS   = ["BANK","TECH","ENERGY","HEALTH","CONSUMER","INDEX"]
SEC_COLOR = {"BANK":"#ff3d5a","TECH":"#00e5ff","ENERGY":"#ffb300",
             "HEALTH":"#00e676","CONSUMER":"#b388ff","INDEX":"#ffffff"}

# 노드 피처 이름
NODE_FEAT_NAMES = [
    "return_1m",         # 1개월 수익률
    "volatility_30d",    # 30일 변동성
    "momentum_3m",       # 3개월 모멘텀
    "volume_zscore",     # 거래량 z-score
    "skewness",          # 수익률 비대칭도
    "max_drawdown",      # 최대 낙폭
    "beta_market",       # 시장 베타
    "cds_spread",        # CDS 스프레드 (은행: 실제값, 기타: 프록시)
]
N_NODE_FEATS = len(NODE_FEAT_NAMES)

# ─────────────────────────────────────────────────────────────────
# 2. 위기별 파라미터 (노드 피처 분포)
# ─────────────────────────────────────────────────────────────────

CRISIS_CONFIGS = {
    "SL_Crisis_1987": {
        "label": "1980s S&L Crisis",
        "color": "#ff6b35",
        # (mean, std) per feature — crisis vs stable
        "crisis": {
            "return_1m":       (-3.5, 3.0),
            "volatility_30d":  (35.0, 8.0),
            "momentum_3m":     (-12.0, 5.0),
            "volume_zscore":   (2.5, 0.8),
            "skewness":        (-1.2, 0.5),
            "max_drawdown":    (-22.0, 5.0),
            "beta_market":     (1.35, 0.25),
            "cds_spread":      (280.0, 60.0),
        },
        "stable": {
            "return_1m":       (1.2, 1.5),
            "volatility_30d":  (14.0, 3.0),
            "momentum_3m":     (4.5, 2.5),
            "volume_zscore":   (0.1, 0.5),
            "skewness":        (-0.1, 0.3),
            "max_drawdown":    (-5.0, 2.0),
            "beta_market":     (0.95, 0.15),
            "cds_spread":      (55.0, 15.0),
        },
        "corr_crisis":  0.72,   # 위기 시 평균 상관계수
        "corr_stable":  0.28,
        "n_snapshots":  40,
    },
    "Asian_Crisis_1997": {
        "label": "1997 Asian Crisis",
        "color": "#f7c59f",
        "crisis": {
            "return_1m":       (-8.5, 5.0),
            "volatility_30d":  (55.0, 15.0),
            "momentum_3m":     (-28.0, 8.0),
            "volume_zscore":   (3.2, 1.0),
            "skewness":        (-1.8, 0.6),
            "max_drawdown":    (-42.0, 10.0),
            "beta_market":     (1.55, 0.35),
            "cds_spread":      (520.0, 120.0),
        },
        "stable": {
            "return_1m":       (1.5, 1.8),
            "volatility_30d":  (16.0, 4.0),
            "momentum_3m":     (5.0, 3.0),
            "volume_zscore":   (0.0, 0.6),
            "skewness":        (-0.05, 0.3),
            "max_drawdown":    (-6.0, 2.5),
            "beta_market":     (0.90, 0.18),
            "cds_spread":      (45.0, 12.0),
        },
        "corr_crisis":  0.81,
        "corr_stable":  0.25,
        "n_snapshots":  50,
    },
    "GFC_2008": {
        "label": "2008 Global Financial Crisis",
        "color": "#e63946",
        "crisis": {
            "return_1m":       (-12.0, 8.0),
            "volatility_30d":  (72.0, 20.0),
            "momentum_3m":     (-35.0, 12.0),
            "volume_zscore":   (4.0, 1.2),
            "skewness":        (-2.2, 0.8),
            "max_drawdown":    (-58.0, 12.0),
            "beta_market":     (1.65, 0.40),
            "cds_spread":      (850.0, 200.0),
        },
        "stable": {
            "return_1m":       (0.9, 1.5),
            "volatility_30d":  (12.0, 3.0),
            "momentum_3m":     (3.5, 2.0),
            "volume_zscore":   (-0.1, 0.5),
            "skewness":        (0.0, 0.25),
            "max_drawdown":    (-4.5, 1.8),
            "beta_market":     (0.92, 0.12),
            "cds_spread":      (48.0, 12.0),
        },
        "corr_crisis":  0.91,   # GFC: 거의 완전 동조화
        "corr_stable":  0.30,
        "n_snapshots":  70,
    },
    "Euro_Debt_2010": {
        "label": "2010 Euro Debt Crisis",
        "color": "#457b9d",
        "crisis": {
            "return_1m":       (-5.5, 4.0),
            "volatility_30d":  (40.0, 10.0),
            "momentum_3m":     (-18.0, 6.0),
            "volume_zscore":   (2.8, 0.9),
            "skewness":        (-1.4, 0.5),
            "max_drawdown":    (-30.0, 8.0),
            "beta_market":     (1.40, 0.30),
            "cds_spread":      (620.0, 150.0),
        },
        "stable": {
            "return_1m":       (1.1, 1.6),
            "volatility_30d":  (15.0, 3.5),
            "momentum_3m":     (4.0, 2.5),
            "volume_zscore":   (0.0, 0.55),
            "skewness":        (-0.08, 0.28),
            "max_drawdown":    (-5.5, 2.2),
            "beta_market":     (0.93, 0.14),
            "cds_spread":      (52.0, 14.0),
        },
        "corr_crisis":  0.78,
        "corr_stable":  0.27,
        "n_snapshots":  55,
    },
    "SVB_2023": {
        "label": "2023 SVB Collapse",
        "color": "#9b2226",
        "crisis": {
            "return_1m":       (-6.0, 4.5),
            "volatility_30d":  (38.0, 10.0),
            "momentum_3m":     (-22.0, 7.0),
            "volume_zscore":   (3.0, 1.0),
            "skewness":        (-1.6, 0.6),
            "max_drawdown":    (-35.0, 9.0),
            "beta_market":     (1.45, 0.32),
            "cds_spread":      (420.0, 100.0),
        },
        "stable": {
            "return_1m":       (1.0, 1.4),
            "volatility_30d":  (16.0, 3.8),
            "momentum_3m":     (3.8, 2.2),
            "volume_zscore":   (0.05, 0.52),
            "skewness":        (-0.05, 0.28),
            "max_drawdown":    (-5.0, 2.0),
            "beta_market":     (0.94, 0.13),
            "cds_spread":      (50.0, 13.0),
        },
        "corr_crisis":  0.76,
        "corr_stable":  0.29,
        "n_snapshots":  35,
    },
}


# ─────────────────────────────────────────────────────────────────
# 3. 다층 그래프 스냅샷 생성기
# ─────────────────────────────────────────────────────────────────

class MultiLayerGraphBuilder:
    """
    SRR 논문 핵심: 3개 레이어를 합쳐 단일 이종 그래프로 표현
    - Layer 1 (Price):     수익률 상관관계
    - Layer 2 (Credit):    CDS 스프레드 유사도
    - Layer 3 (Sentiment): 뉴스 감성 동조화 (proxy)
    """

    def __init__(self, n_nodes: int, corr_thresh: float = 0.45):
        self.n_nodes    = n_nodes
        self.corr_thresh = corr_thresh
        self.scaler     = StandardScaler()

    # ── 레이어별 엣지 생성 ────────────────────────────────────────
    def _price_edges(self, corr_matrix: np.ndarray):
        """상관계수 > threshold인 쌍 → 엣지"""
        edges, weights = [], []
        for i in range(self.n_nodes):
            for j in range(i + 1, self.n_nodes):
                w = corr_matrix[i, j]
                if w > self.corr_thresh:
                    edges += [[i, j], [j, i]]
                    weights += [w, w]
        if not edges:
            return torch.zeros((2, 0), dtype=torch.long), torch.zeros(0)
        return (torch.tensor(edges, dtype=torch.long).t().contiguous(),
                torch.tensor(weights, dtype=torch.float))

    def _credit_edges(self, cds: np.ndarray, thresh_bps: float = 200.0):
        """CDS 스프레드 차이 < thresh → 유사 신용 위험 연결"""
        edges, weights = [], []
        for i in range(self.n_nodes):
            for j in range(i + 1, self.n_nodes):
                diff = abs(cds[i] - cds[j])
                if diff < thresh_bps:
                    w = 1.0 - diff / thresh_bps
                    edges += [[i, j], [j, i]]
                    weights += [w, w]
        if not edges:
            return torch.zeros((2, 0), dtype=torch.long), torch.zeros(0)
        return (torch.tensor(edges, dtype=torch.long).t().contiguous(),
                torch.tensor(weights, dtype=torch.float))

    def _sentiment_edges(self, vol: np.ndarray, thresh: float = 0.8):
        """
        변동성 수준이 비슷한 노드끼리 뉴스 감성 동조 가정
        (실제: FinBERT 임베딩 코사인 유사도로 교체)
        """
        vol_norm = (vol - vol.mean()) / (vol.std() + 1e-8)
        edges, weights = [], []
        for i in range(self.n_nodes):
            for j in range(i + 1, self.n_nodes):
                sim = np.exp(-abs(vol_norm[i] - vol_norm[j]))
                if sim > thresh:
                    edges += [[i, j], [j, i]]
                    weights += [sim, sim]
        if not edges:
            return torch.zeros((2, 0), dtype=torch.long), torch.zeros(0)
        return (torch.tensor(edges, dtype=torch.long).t().contiguous(),
                torch.tensor(weights, dtype=torch.float))

    def _merge_layers(self, *layer_edges):
        """3개 레이어 엣지를 하나로 합침 (중복 허용 → max pooling 효과)"""
        all_ei, all_ew = [], []
        for ei, ew in layer_edges:
            if ei.shape[1] > 0:
                all_ei.append(ei)
                all_ew.append(ew)
        if not all_ei:
            return torch.zeros((2, 0), dtype=torch.long), torch.zeros(0)
        edge_index = torch.cat(all_ei, dim=1)
        edge_weight = torch.cat(all_ew, dim=0)
        return edge_index, edge_weight

    # ── 취약성 지수 ───────────────────────────────────────────────
    def fragility_index(self, corr_matrix: np.ndarray) -> float:
        """
        SRR 논문 핵심 지표:
        상관계수 상위 삼각행렬의 평균 절댓값
        → 위기 전 급상승 → 조기경보 신호
        """
        upper = corr_matrix[np.triu_indices(self.n_nodes, k=1)]
        return float(np.mean(np.abs(upper)))

    # ── 단일 스냅샷 PyG Data 객체 생성 ───────────────────────────
    def build_snapshot(self,
                       node_feats: np.ndarray,
                       corr_matrix: np.ndarray,
                       label: int) -> Data:
        # 노드 피처 정규화
        x_norm = torch.tensor(
            self.scaler.fit_transform(node_feats),
            dtype=torch.float)

        # 레이어별 엣지
        cds = node_feats[:, 7]          # cds_spread column
        vol = node_feats[:, 1]          # volatility column

        ei_price, ew_price = self._price_edges(corr_matrix)
        ei_credit, ew_credit = self._credit_edges(cds)
        ei_sent, ew_sent = self._sentiment_edges(vol)

        edge_index, edge_weight = self._merge_layers(
            (ei_price, ew_price),
            (ei_credit, ew_credit),
            (ei_sent, ew_sent),
        )

        frag = self.fragility_index(corr_matrix)

        return Data(
            x=x_norm,
            edge_index=edge_index,
            edge_attr=edge_weight.unsqueeze(1) if edge_weight.numel() > 0
                      else torch.zeros((0, 1)),
            y=torch.tensor([label], dtype=torch.long),
            fragility=torch.tensor([frag], dtype=torch.float),
            num_nodes=self.n_nodes,
        )


# ─────────────────────────────────────────────────────────────────
# 4. 데이터셋 생성
# ─────────────────────────────────────────────────────────────────

def _sample_node_feats(cfg: dict, is_crisis: bool, rng) -> np.ndarray:
    """노드 피처 행렬 샘플링 (N_NODES × N_FEATS)"""
    phase = "crisis" if is_crisis else "stable"
    rows = []
    for _ in range(N_NODES):
        row = [rng.normal(cfg[phase][f][0], cfg[phase][f][1])
               for f in NODE_FEAT_NAMES]
        rows.append(row)
    return np.array(rows, dtype=np.float32)


def _sample_corr(avg_corr: float, rng, jitter: float = 0.08) -> np.ndarray:
    """
    평균 상관계수 avg_corr 기반 대칭 상관행렬 생성
    위기 시 corr 높음 → 섹터 경계 붕괴 (전이 효과)
    """
    mat = np.full((N_NODES, N_NODES), avg_corr)
    np.fill_diagonal(mat, 1.0)
    noise = rng.normal(0, jitter, (N_NODES, N_NODES))
    noise = (noise + noise.T) / 2
    np.fill_diagonal(noise, 0)
    mat = np.clip(mat + noise, -0.99, 0.99)
    np.fill_diagonal(mat, 1.0)
    return mat.astype(np.float32)


def build_dataset(ratio_crisis: float = 0.4) -> tuple:
    """
    5개 위기 × (안정/위기) 스냅샷 리스트 반환
    Returns: (train_list, val_list, test_list, meta_list)
    """
    rng     = np.random.default_rng(SEED)
    builder = MultiLayerGraphBuilder(N_NODES)

    all_data, all_meta = [], []

    for crisis_key, cfg in CRISIS_CONFIGS.items():
        n_total  = cfg["n_snapshots"]
        n_crisis = int(n_total * ratio_crisis)
        n_stable = n_total - n_crisis

        # 안정 국면 스냅샷
        for _ in range(n_stable):
            feats = _sample_node_feats(cfg, is_crisis=False, rng=rng)
            corr  = _sample_corr(cfg["corr_stable"], rng)
            snap  = builder.build_snapshot(feats, corr, label=0)
            all_data.append(snap)
            all_meta.append({"crisis": crisis_key, "phase": "stable"})

        # 위기 국면 스냅샷
        for _ in range(n_crisis):
            feats = _sample_node_feats(cfg, is_crisis=True, rng=rng)
            corr  = _sample_corr(cfg["corr_crisis"], rng)
            snap  = builder.build_snapshot(feats, corr, label=1)
            all_data.append(snap)
            all_meta.append({"crisis": crisis_key, "phase": "crisis"})

    # 시계열 보존: 앞 70% 학습 / 15% 검증 / 15% 테스트
    n     = len(all_data)
    i_val = int(n * 0.70)
    i_tst = int(n * 0.85)

    train = all_data[:i_val]
    val   = all_data[i_val:i_tst]
    test  = all_data[i_tst:]
    meta  = all_meta[i_tst:]

    # 통계 출력
    def _stats(lst, name):
        labels = [d.y.item() for d in lst]
        print(f"  {name:8s}: {len(lst):4d} 스냅샷  "
              f"(안정={labels.count(0)} / 위기={labels.count(1)})")
    print(f"\n[Dataset] 총 {n}개 스냅샷 (노드={N_NODES}, 피처={N_NODE_FEATS})")
    _stats(train, "Train")
    _stats(val,   "Val")
    _stats(test,  "Test")
    return train, val, test, meta


# ─────────────────────────────────────────────────────────────────
# 5. GNN 모델 (SRR 논문 아키텍처)
# ─────────────────────────────────────────────────────────────────

class SRRModel(nn.Module):
    """
    Snapshot GNN — SAGEConv 3층
    논문: 각 시점의 그래프 구조에서 시스템 위기 전이 신호 추출

    forward() → 그래프 레벨 이진 분류 (안정 vs 위기)
    node_risk() → 노드별 리스크 기여도 (해석가능성)
    """

    def __init__(self,
                 in_ch: int = N_NODE_FEATS,
                 hidden: int = 64,
                 out_ch: int = 2,
                 dropout: float = 0.35):
        super().__init__()
        # 3-hop SAGEConv 이웃 집계
        self.conv1 = SAGEConv(in_ch,  hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.conv3 = SAGEConv(hidden, hidden // 2)

        self.bn1   = nn.BatchNorm1d(hidden)
        self.bn2   = nn.BatchNorm1d(hidden)
        self.bn3   = nn.BatchNorm1d(hidden // 2)

        self.dropout = nn.Dropout(dropout)

        # 그래프 풀링 후 분류기
        # global_mean + global_max 결합 → 더 풍부한 표현
        pool_dim = (hidden // 2) * 2
        self.classifier = nn.Sequential(
            nn.Linear(pool_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, out_ch),
        )

    def encode(self, x, edge_index):
        """노드 임베딩 계산 (3-hop 집계)"""
        x = self.dropout(F.relu(self.bn1(self.conv1(x, edge_index))))
        x = self.dropout(F.relu(self.bn2(self.conv2(x, edge_index))))
        x = F.relu(self.bn3(self.conv3(x, edge_index)))
        return x

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        h = self.encode(x, edge_index)

        # 그래프 레벨 표현 (mean + max 결합)
        g_mean = global_mean_pool(h, batch)
        g_max  = global_max_pool(h, batch)
        g      = torch.cat([g_mean, g_max], dim=1)

        return self.classifier(g)

    @torch.no_grad()
    def node_risk_scores(self, data) -> np.ndarray:
        """
        노드별 리스크 기여도 (0~1):
        임베딩 L2 놈 → 정규화
        높을수록 시스템 위기에 더 많이 기여
        """
        self.eval()
        x, edge_index = data.x.to(DEVICE), data.edge_index.to(DEVICE)
        h = self.encode(x, edge_index)
        scores = h.norm(dim=1).cpu().numpy()
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        return scores


# ─────────────────────────────────────────────────────────────────
# 6. 학습 루프
# ─────────────────────────────────────────────────────────────────

class Trainer:

    def __init__(self,
                 model: SRRModel,
                 lr: float = 1e-3,
                 weight_decay: float = 1e-4,
                 patience: int = 15,
                 max_epochs: int = 120):
        self.model       = model.to(DEVICE)
        self.optimizer   = Adam(model.parameters(),
                                lr=lr, weight_decay=weight_decay)
        self.scheduler   = CosineAnnealingLR(
                                self.optimizer, T_max=max_epochs)
        # 클래스 불균형 보정 가중치
        self.criterion   = nn.CrossEntropyLoss(
                                weight=torch.tensor([1.0, 2.5]).to(DEVICE))
        self.patience    = patience
        self.max_epochs  = max_epochs

        # 로그
        self.train_losses, self.val_losses   = [], []
        self.train_aucs,   self.val_aucs     = [], []
        self.fragility_log                   = []

    # ── 1 에폭 학습 ───────────────────────────────────────────────
    def _train_epoch(self, loader) -> tuple:
        self.model.train()
        total_loss, all_y, all_prob = 0.0, [], []

        for batch in loader:
            batch = batch.to(DEVICE)
            self.optimizer.zero_grad()

            logits = self.model(batch)
            loss   = self.criterion(logits, batch.y)
            loss.backward()

            # 그래디언트 클리핑 (안정적 학습)
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()
            total_loss += loss.item()
            all_y   += batch.y.cpu().tolist()
            all_prob += logits.softmax(-1)[:, 1].detach().cpu().tolist()

        auc = roc_auc_score(all_y, all_prob) if len(set(all_y)) > 1 else 0.0
        return total_loss / len(loader), auc

    # ── 검증/테스트 ───────────────────────────────────────────────
    @torch.no_grad()
    def _eval(self, loader) -> tuple:
        self.model.eval()
        total_loss, all_y, all_prob = 0.0, [], []

        for batch in loader:
            batch = batch.to(DEVICE)
            logits = self.model(batch)
            loss   = self.criterion(logits, batch.y)
            total_loss += loss.item()
            all_y   += batch.y.cpu().tolist()
            all_prob += logits.softmax(-1)[:, 1].detach().cpu().tolist()

        auc = roc_auc_score(all_y, all_prob) if len(set(all_y)) > 1 else 0.0
        return total_loss / len(loader), auc, all_y, all_prob

    # ── 전체 학습 루프 ────────────────────────────────────────────
    def fit(self, train_data, val_data, batch_size: int = 16):
        train_loader = PyGLoader(train_data, batch_size=batch_size,
                                 shuffle=True)
        val_loader   = PyGLoader(val_data,   batch_size=batch_size,
                                 shuffle=False)

        best_val_auc = 0.0
        best_epoch   = 0
        no_improve   = 0

        print("\n" + "═"*65)
        print("  SRR GNN 학습 시작")
        print(f"  디바이스: {DEVICE}  |  에폭: {self.max_epochs}  "
              f"|  배치: {batch_size}")
        print("═"*65)
        print(f"  {'Epoch':>6}  {'TrainLoss':>10}  {'TrainAUC':>9}  "
              f"{'ValLoss':>9}  {'ValAUC':>8}  {'LR':>9}")
        print("  " + "─"*63)

        for epoch in range(1, self.max_epochs + 1):
            tr_loss, tr_auc = self._train_epoch(train_loader)
            va_loss, va_auc, _, _ = self._eval(val_loader)
            self.scheduler.step()

            self.train_losses.append(tr_loss)
            self.val_losses.append(va_loss)
            self.train_aucs.append(tr_auc)
            self.val_aucs.append(va_auc)

            lr_now = self.optimizer.param_groups[0]["lr"]

            # 체크포인트 저장
            if va_auc > best_val_auc:
                best_val_auc = va_auc
                best_epoch   = epoch
                no_improve   = 0
                torch.save(self.model.state_dict(),
                           MODELS_DIR / "srr_best.pt")
                marker = " ★"
            else:
                no_improve += 1
                marker = ""

            if epoch % 10 == 0 or epoch <= 5 or marker:
                print(f"  {epoch:>6}  {tr_loss:>10.4f}  {tr_auc:>9.4f}  "
                      f"{va_loss:>9.4f}  {va_auc:>8.4f}  {lr_now:>9.2e}{marker}")

            # 조기종료
            if no_improve >= self.patience:
                print(f"\n  [Early Stop] {epoch} 에폭 — "
                      f"Best Val AUC: {best_val_auc:.4f} @ {best_epoch} 에폭")
                break

        print("═"*65)
        print(f"  학습 완료  |  Best Val AUC = {best_val_auc:.4f}")

        # 최적 가중치 복원
        self.model.load_state_dict(
            torch.load(MODELS_DIR / "srr_best.pt", map_location=DEVICE))
        return best_val_auc


# ─────────────────────────────────────────────────────────────────
# 7. 백테스트 & 취약성 지수 추적
# ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def backtest(model: SRRModel,
             test_data: list,
             test_meta: list) -> dict:
    model.eval()
    loader = PyGLoader(test_data, batch_size=1, shuffle=False)

    results = {}   # crisis_key → {y, prob, frag}

    for snap, meta in zip(test_data, test_meta):
        ck = meta["crisis"]
        if ck not in results:
            results[ck] = {"y": [], "prob": [], "frag": []}

        snap_gpu = snap.to(DEVICE)
        # batch 속성 추가 (단일 그래프)
        snap_gpu.batch = torch.zeros(snap_gpu.num_nodes,
                                     dtype=torch.long).to(DEVICE)
        logit = model(snap_gpu)
        prob  = logit.softmax(-1)[0, 1].item()
        frag  = snap.fragility.item()

        results[ck]["y"].append(snap.y.item())
        results[ck]["prob"].append(prob)
        results[ck]["frag"].append(frag)

    print("\n" + "═"*72)
    print("  위기별 백테스트 결과")
    print("═"*72)
    print(f"  {'위기':42s}  {'AUC':>6}  {'탐지율':>7}  "
          f"{'오경보율':>8}  {'평균취약성':>10}")
    print("  " + "─"*70)

    for ck, cfg in CRISIS_CONFIGS.items():
        if ck not in results:
            continue
        r   = results[ck]
        y   = np.array(r["y"])
        prb = np.array(r["prob"])
        frg = np.array(r["frag"])

        if len(np.unique(y)) < 2:
            auc = np.nan
        else:
            auc = roc_auc_score(y, prb)

        pred   = (prb >= 0.5).astype(int)
        detect = pred[y == 1].mean() if (y == 1).sum() > 0 else np.nan
        fa     = pred[y == 0].mean() if (y == 0).sum() > 0 else np.nan
        avg_f  = frg.mean()

        auc_s = f"{auc:.3f}" if not np.isnan(auc) else "N/A "
        det_s = f"{detect:.1%}" if not np.isnan(detect) else "N/A "
        fa_s  = f"{fa:.1%}"    if not np.isnan(fa)     else "N/A "
        print(f"  {cfg['label']:42s}  {auc_s:>6}  {det_s:>7}  "
              f"{fa_s:>8}  {avg_f:>10.4f}")

    print("═"*72)
    return results


# ─────────────────────────────────────────────────────────────────
# 8. 시각화
# ─────────────────────────────────────────────────────────────────

def plot_all(trainer: Trainer,
             test_results: dict,
             test_data: list,
             test_meta: list,
             model: SRRModel):

    fig = plt.figure(figsize=(20, 18), facecolor="#050c12")
    gs  = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.35)

    def ax_style(ax, title, xlabel="", ylabel=""):
        ax.set_facecolor("#0a1520")
        ax.set_title(title, color="#00e5ff", fontsize=9,
                     fontfamily="monospace", pad=7)
        ax.set_xlabel(xlabel, color="#5a7a8a", fontsize=8)
        ax.set_ylabel(ylabel, color="#5a7a8a", fontsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#122030")
        ax.tick_params(colors="#5a7a8a", labelsize=7)
        ax.grid(True, color="#122030", alpha=0.5, lw=0.5)

    # ── (0,0) 학습 곡선 ──────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    ep = range(1, len(trainer.train_losses) + 1)
    ax.plot(ep, trainer.train_losses, color="#00e5ff", lw=1.5, label="Train Loss")
    ax.plot(ep, trainer.val_losses,   color="#ff3d5a", lw=1.5, label="Val Loss")
    ax.legend(facecolor="#0a1520", edgecolor="#122030",
              labelcolor="white", fontsize=8)
    ax_style(ax, "학습/검증 Loss", "Epoch", "Loss")

    # ── (0,1) AUC 곡선 ───────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(ep, trainer.train_aucs, color="#00e676", lw=1.5, label="Train AUC")
    ax.plot(ep, trainer.val_aucs,   color="#ffb300", lw=1.5, label="Val AUC")
    ax.axhline(0.5, color="#3a5068", ls="--", lw=1)
    ax.set_ylim(0, 1.05)
    ax.legend(facecolor="#0a1520", edgecolor="#122030",
              labelcolor="white", fontsize=8)
    ax_style(ax, "AUC-ROC 학습 곡선", "Epoch", "AUC")

    # ── (0,2) 위기별 AUC 막대 ────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    ck_list  = list(CRISIS_CONFIGS.keys())
    auc_vals, colors_bar = [], []
    for ck in ck_list:
        if ck not in test_results:
            auc_vals.append(0); colors_bar.append("#3a5068"); continue
        y   = np.array(test_results[ck]["y"])
        prb = np.array(test_results[ck]["prob"])
        auc = roc_auc_score(y, prb) if len(np.unique(y)) > 1 else 0.5
        auc_vals.append(auc)
        colors_bar.append(CRISIS_CONFIGS[ck]["color"])
    short = [c[:3] + "\n" + CRISIS_CONFIGS[c]["label"].split(" ")[0]
             for c in ck_list]
    bars = ax.bar(short, auc_vals, color=colors_bar, alpha=0.85, width=0.6)
    for bar, v in zip(bars, auc_vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.01,
                f"{v:.3f}", ha="center", fontsize=8,
                color="white", fontfamily="monospace")
    ax.set_ylim(0, 1.12)
    ax_style(ax, "위기별 AUC-ROC", "", "AUC")

    # ── (1,0~1) 취약성 지수 시계열 ───────────────────────────────
    ax = fig.add_subplot(gs[1, :2])
    t = 0
    crisis_spans = []
    for ck in ck_list:
        if ck not in test_results:
            continue
        r    = test_results[ck]
        n    = len(r["frag"])
        ts   = list(range(t, t + n))
        frgs = r["frag"]
        ys   = r["y"]
        col  = CRISIS_CONFIGS[ck]["color"]

        ax.plot(ts, frgs, color=col, lw=1.5, alpha=0.9,
                label=CRISIS_CONFIGS[ck]["label"][:15])
        # 위기 구간 음영
        crisis_ts = [ts[i] for i, y in enumerate(ys) if y == 1]
        if crisis_ts:
            ax.axvspan(min(crisis_ts), max(crisis_ts),
                       color=col, alpha=0.08)
        t += n

    ax.axhline(0.55, color="white", ls="--", lw=1, alpha=0.5,
               label="경보 임계값 (0.55)")
    ax.set_ylim(0, 1)
    ax.legend(facecolor="#0a1520", edgecolor="#122030",
              labelcolor="white", fontsize=7, ncol=3)
    ax_style(ax, "취약성 지수 (Fragility Index) 시계열",
             "스냅샷 인덱스", "취약성")

    # ── (1,2) 예측 확률 분포 ─────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    all_y   = sum([r["y"]    for r in test_results.values()], [])
    all_prb = sum([r["prob"] for r in test_results.values()], [])
    stable_p = [p for p, y in zip(all_prb, all_y) if y == 0]
    crisis_p = [p for p, y in zip(all_prb, all_y) if y == 1]
    ax.hist(stable_p, bins=20, color="#00e676", alpha=0.65, label="안정(0)")
    ax.hist(crisis_p, bins=20, color="#ff3d5a", alpha=0.65, label="위기(1)")
    ax.axvline(0.5, color="white", ls="--", lw=1)
    ax.legend(facecolor="#0a1520", edgecolor="#122030",
              labelcolor="white", fontsize=8)
    ax_style(ax, "위기 확률 분포", "P(Crisis)", "Count")

    # ── (2,0~1) 네트워크 그래프 — 노드 리스크 기여도 ─────────────
    ax = fig.add_subplot(gs[2, :2])
    ax.set_facecolor("#0a1520")
    ax.set_title("노드별 리스크 기여도 (테스트 마지막 위기 스냅샷)",
                 color="#00e5ff", fontsize=9, fontfamily="monospace", pad=7)

    # 마지막 위기 스냅샷 찾기
    last_crisis = None
    for snap, meta in zip(reversed(test_data), reversed(test_meta)):
        if meta["phase"] == "crisis":
            last_crisis = snap
            break

    if last_crisis is not None:
        scores = model.node_risk_scores(last_crisis)
        # 원형 레이아웃
        angles  = np.linspace(0, 2 * np.pi, N_NODES, endpoint=False)
        xs = np.cos(angles) * 3
        ys = np.sin(angles) * 3

        # 엣지 그리기 (상위 엣지만)
        ei = last_crisis.edge_index.numpy()
        ew = last_crisis.edge_attr[:, 0].numpy() if last_crisis.edge_attr.shape[0] > 0 else np.array([])
        if ew.size > 0:
            top_mask = ew > np.percentile(ew, 60)
            for k in range(ei.shape[1]):
                if not top_mask[k]: continue
                i, j = ei[0, k], ei[1, k]
                alpha = float(ew[k]) * 0.5
                ax.plot([xs[i], xs[j]], [ys[i], ys[j]],
                        color="#3a5068", alpha=min(alpha, 0.7),
                        lw=ew[k] * 1.2, zorder=1)

        # 노드 그리기
        cmap = plt.cm.RdYlGn_r
        for ni, (x, y, sec) in enumerate(zip(xs, ys, NODE_SECS)):
            c = scores[ni]
            color = cmap(c)
            size  = 150 + c * 400
            ax.scatter(x, y, s=size, c=[color], zorder=3,
                       edgecolors="white", linewidths=0.5, alpha=0.9)
            ax.text(x, y - 0.45, NODE_NAMES[ni], ha="center",
                    fontsize=7, color="white", fontfamily="monospace")
            ax.text(x, y + 0.42, f"{c:.2f}", ha="center",
                    fontsize=6.5, color=color, fontfamily="monospace")

        # 컬러바
        sm = plt.cm.ScalarMappable(cmap=cmap,
                                   norm=plt.Normalize(0, 1))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
        cbar.set_label("리스크 기여도", color="#5a7a8a",
                       fontsize=8, fontfamily="monospace")
        cbar.ax.yaxis.set_tick_params(color="#5a7a8a", labelsize=7)

    ax.set_xlim(-4.5, 4.5); ax.set_ylim(-4.5, 4.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#122030")

    # ── (2,2) 분류 보고서 텍스트 ─────────────────────────────────
    ax = fig.add_subplot(gs[2, 2])
    ax.set_facecolor("#020a0f")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#122030")

    y_true = np.array(all_y)
    y_pred = (np.array(all_prb) >= 0.5).astype(int)
    auc_all = roc_auc_score(y_true, all_prb)
    report  = classification_report(y_true, y_pred,
                  target_names=["안정", "위기"])

    text = f"전체 AUC-ROC: {auc_all:.4f}\n\n{report}"
    ax.text(0.05, 0.95, text, transform=ax.transAxes,
            va="top", ha="left", fontsize=7.5,
            fontfamily="monospace", color="#a8d0e0",
            linespacing=1.6)
    ax.set_title("전체 분류 성능 요약",
                 color="#00e5ff", fontsize=9,
                 fontfamily="monospace", pad=7)

    plt.suptitle("SRR — Systemic Risk Radar GNN  |  학습 결과 종합",
                 color="#00e5ff", fontsize=13,
                 fontfamily="monospace", y=1.01)

    out = PLOTS_DIR / "srr_results.png"
    plt.savefig(out, dpi=150, bbox_inches="tight",
                facecolor="#050c12")
    plt.close()
    print(f"\n[Plot] 시각화 저장 → {out}")


# ─────────────────────────────────────────────────────────────────
# 9. MAIN
# ─────────────────────────────────────────────────────────────────

def run_training(quick: bool = False):
    print("═"*65)
    print("  SRR — Systemic Risk Radar GNN Training Pipeline")
    print("  논문: Neela (2025) arXiv:2512.17185")
    print("═"*65)

    # ── 데이터셋 구성 ─────────────────────────────────────────────
    train_data, val_data, test_data, test_meta = build_dataset(
        ratio_crisis=0.40)

    # ── 모델 초기화 ───────────────────────────────────────────────
    model = SRRModel(
        in_ch   = N_NODE_FEATS,
        hidden  = 64,
        out_ch  = 2,
        dropout = 0.35,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n[Model] 파라미터 수: {total_params:,}")

    # ── 학습 ─────────────────────────────────────────────────────
    trainer = Trainer(
        model       = model,
        lr          = 1e-3,
        weight_decay= 1e-4,
        patience    = 3 if quick else 15,
        max_epochs  = 6 if quick else 120,
    )
    best_auc = trainer.fit(train_data, val_data, batch_size=16)

    # ── 백테스트 ─────────────────────────────────────────────────
    test_results = backtest(model, test_data, test_meta)

    # ── 시각화 ───────────────────────────────────────────────────
    plot_all(trainer, test_results, test_data, test_meta, model)

    # ── 모델 저장 ─────────────────────────────────────────────────
    torch.save({
        "model_state": model.state_dict(),
        "config": {
            "in_ch": N_NODE_FEATS,
            "hidden": 64,
            "out_ch": 2,
            "dropout": 0.35,
        },
    }, MODELS_DIR / "srr_model_final.pt")
    print(f"[Save] 모델 저장 → {MODELS_DIR}/srr_model_final.pt")

    # ── 실시간 추론 데모 ──────────────────────────────────────────
    print("\n" + "═"*65)
    print("  실시간 추론 데모 (GFC 위기 수준 스냅샷)")
    print("═"*65)
    builder    = MultiLayerGraphBuilder(N_NODES)
    rng        = np.random.default_rng(999)
    demo_feats = _sample_node_feats(CRISIS_CONFIGS["GFC_2008"],
                                    is_crisis=True, rng=rng)
    demo_corr  = _sample_corr(0.88, rng)
    demo_snap  = builder.build_snapshot(demo_feats, demo_corr, label=1)

    model.eval()
    with torch.no_grad():
        d = demo_snap.to(DEVICE)
        d.batch = torch.zeros(d.num_nodes, dtype=torch.long).to(DEVICE)
        prob = model(d).softmax(-1)[0, 1].item()
        frag = demo_snap.fragility.item()

    level = ("🟢 NORMAL"  if prob < 0.25 else
             "🟡 CAUTION" if prob < 0.50 else
             "🟠 WARNING" if prob < 0.75 else
             "🔴 CRISIS")

    node_scores = model.node_risk_scores(demo_snap)
    top3 = np.argsort(-node_scores)[:3]

    print(f"  위기 확률:   {prob:.1%}")
    print(f"  경보 레벨:   {level}")
    print(f"  취약성 지수: {frag:.4f}")
    print(f"\n  Top-3 고위험 노드:")
    for idx in top3:
        print(f"    [{NODE_NAMES[idx]:12s} | {NODE_SECS[idx]:8s}]  "
              f"리스크 기여도: {node_scores[idx]:.4f}")

    print(f"\n[완료] 모든 결과 → {PLOTS_DIR}/")
    return {
        "model": model,
        "trainer": trainer,
        "test_results": test_results,
        "best_auc": best_auc,
        "artifacts": {
            "srr_best": MODELS_DIR / "srr_best.pt",
            "srr_model": MODELS_DIR / "srr_model_final.pt",
            "srr_results": PLOTS_DIR / "srr_results.png",
        },
        "message": f"SRR training completed (quick={quick}, best_auc={best_auc:.4f})",
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="SRR GNN training")
    parser.add_argument("--quick", action="store_true",
                        help="Run a smaller smoke-test training job.")
    args = parser.parse_args()
    return run_training(quick=args.quick)


if __name__ == "__main__":
    training_result = main()
