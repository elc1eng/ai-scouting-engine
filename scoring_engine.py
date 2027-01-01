"""
Bireysel Kalite Skorlama Motoru (Scoring Engine).

Forvet adaylarını 3 ana boyutta (Bitiricilik, Bağlantı & Yaratıcılık, Fizik & Pres)
percentile rank (yüzdelik dilim) yöntemiyle değerlendirir ve lig zorluk katsayısı
(`league_coefficient`) ile düzeltilmiş 0-100 arası Bireysel Kalite Skoru üretir.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Alt boyut ağırlıkları (toplam = 1.00)
FINISHING_WEIGHTS: Dict[str, float] = {
    "npxg_p90": 0.42,
    "goals_minus_xg_p90": 0.18,
    "shots_on_target_pct": 0.18,
    "touches_in_box_p90": 0.22,
}

LINKUP_WEIGHTS: Dict[str, float] = {
    "xa_p90": 0.35,
    "progressive_passes_p90": 0.28,
    "key_passes_p90": 0.22,
    "pass_completion_pct": 0.15,
}

PHYSICAL_WEIGHTS: Dict[str, float] = {
    "speed_score": 0.42,
    "pressures_p90": 0.30,
    "aerial_duels_won_pct": 0.28,
}

# Bireysel Kalite Skoru ana kategori ağırlıkları
CATEGORY_WEIGHTS: Dict[str, float] = {
    "finishing_score": 0.50,
    "linkup_score": 0.28,
    "physical_score": 0.22,
}


def _compute_weighted_percentile(df: pd.DataFrame, weights: Dict[str, float]) -> pd.Series:
    """Belirtilen sütunların 0-100 ölçeğindeki ağırlıklı yüzdelik dilim skorunu hesaplar."""
    score = pd.Series(0.0, index=df.index, dtype=float)
    for col, weight in weights.items():
        pct_rank = df[col].rank(pct=True, method="average") * 100.0
        score += pct_rank * weight
    return score


def _classify_striker_archetype(row: pd.Series) -> str:
    """Oyuncunun alt skorlarına göre okunabilir bir taktiksel forvet rolü etiketi üretir."""
    if row["linkup_score"] >= 70 and row["progressive_passes_p90"] >= 3.3:
        return "Sahte 9 / Bağlantı"
    if row["aerial_duels_won_pct"] >= 55 and row["touches_in_box_p90"] >= 6.3:
        return "Ceza Sahası Pivotu"
    if row["speed_score"] >= 83 and row["npxg_p90"] >= 0.45:
        return "Savunma Arkası Koşucusu"
    if row["finishing_score"] >= 65 and row["linkup_score"] >= 55:
        return "Komple Forvet"
    if row["pressures_p90"] >= 18.0:
        return "Pres Odaklı Forvet"
    return "Çok Yönlü Santrfor"


def calculate_quality_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Forvet veri seti için Bireysel Kalite Skoru (`quality_score`, 0-100) ve
    alt performans skorlarını (`finishing_score`, `linkup_score`, `physical_score`) hesaplar.

    Lig katsayısı düzeltmesi:
    Ham yüzdelik skor, lig zorluk çarpanı `(0.70 + 0.30 * league_coefficient)` ile
    ağırlıklandırılır; böylece üst düzey liglerde benzer istatistik üreten oyuncular
    daha yüksek kalite skoru alır.
    """
    result = df.copy()
    if result.empty:
        for col in ["finishing_score", "linkup_score", "physical_score", "quality_score", "striker_archetype"]:
            result[col] = pd.Series(dtype=float if col != "striker_archetype" else object)
        return result

    result["finishing_score"] = _compute_weighted_percentile(result, FINISHING_WEIGHTS).round(1)
    result["linkup_score"] = _compute_weighted_percentile(result, LINKUP_WEIGHTS).round(1)
    result["physical_score"] = _compute_weighted_percentile(result, PHYSICAL_WEIGHTS).round(1)

    raw_quality = (
        result["finishing_score"] * CATEGORY_WEIGHTS["finishing_score"]
        + result["linkup_score"] * CATEGORY_WEIGHTS["linkup_score"]
        + result["physical_score"] * CATEGORY_WEIGHTS["physical_score"]
    )

    # Lig katsayısı düzeltmesi (ör. PL 1.00 -> 1.00 çarpan, Süper Lig 0.78 -> 0.934 çarpan)
    league_multiplier = 0.70 + 0.30 * result["league_coefficient"].clip(0.50, 1.00)
    adjusted_quality = raw_quality * league_multiplier

    # 0-100 bandında dengeli ve okunabilir ölçekleme (en iyi adaylar ~90-95, en düşükler ~25-35)
    if len(result) > 1 and adjusted_quality.nunique() > 1:
        scaler = MinMaxScaler(feature_range=(28.0, 96.0))
        scaled_quality = scaler.fit_transform(adjusted_quality.to_numpy().reshape(-1, 1)).ravel()
        result["quality_score"] = np.round(scaled_quality, 1)
    else:
        result["quality_score"] = np.round(adjusted_quality.clip(0.0, 100.0), 1)

    result["striker_archetype"] = result.apply(_classify_striker_archetype, axis=1)
    return result
