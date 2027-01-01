"""
Çiftli Uyum Motoru (Synergy Engine).

Mevcut kilit oyuncu profili ile aday forvetler arasındaki taktiksel tamamlayıcılığı
ölçer (0-100) ve nihai karar skorunu hesaplar:

    Final_Skor = (Kalite_Skoru * 0.45) + (Çiftli_Uyum_Skoru * 0.55)
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Desteklenen 3 ana kilit oyuncu taktik profili
KEY_PLAYER_PROFILES: Dict[str, Dict[str, Any]] = {
    "İçe Kat Eden Skorer Kanat": {
        "short_desc": "Ceza sahasına içe kat eden skorer kanat için duvar olan, boşluk açan Sahte 9 / bağlantı forvetini ödüllendirir.",
        "ideal_archetype": "Sahte 9 / Bağlantı Forveti",
        "avoid_archetype": "Sabit Ceza Sahası Pivotu",
        "reward_weights": {
            "xa_p90": 0.34,
            "progressive_passes_p90": 0.30,
            "key_passes_p90": 0.18,
            "pass_completion_pct": 0.10,
            "pressures_p90": 0.08,
        },
        # Sabit ceza sahası pivotu cezası (yüksek hava topu + yüksek kutu içi temas + düşük yaratıcılık)
        "penalty_weights": {
            "aerial_duels_won_pct": 0.45,
            "touches_in_box_p90": 0.55,
        },
        "penalty_strength": 0.28,
    },
    "Çizgiye İnen & Orta Kesen Kanat": {
        "short_desc": "Çizgiden yüksek hacimli orta kesen kanat için hava topu hakimiyeti ve ceza sahası bitiriciliği yüksek 9 numarayı ödüllendirir.",
        "ideal_archetype": "Ceza Sahası Pivotu / Hedef Santrfor",
        "avoid_archetype": "Derine İnen Gezgin Forvet",
        "reward_weights": {
            "aerial_duels_won_pct": 0.36,
            "touches_in_box_p90": 0.32,
            "npxg_p90": 0.22,
            "goals_minus_xg_p90": 0.10,
        },
        # Derine inip kutuyu boşaltan gezgin forvet cezası
        "penalty_weights": {
            "progressive_passes_p90": 0.55,
            "xa_p90": 0.45,
        },
        "penalty_strength": 0.26,
    },
    "Ara Pası Atan 10 Numara": {
        "short_desc": "Savunma arkasına ara pası bırakan 10 numara için patlayıcı hızlı, yüksek isabetli koşucu santrforu ödüllendirir.",
        "ideal_archetype": "Savunma Arkası Koşucusu",
        "avoid_archetype": "Ağır ve Sırtı Dönük Pivot",
        "reward_weights": {
            "speed_score": 0.40,
            "shots_on_target_pct": 0.24,
            "npxg_p90": 0.26,
            "pressures_p90": 0.10,
        },
        # Ağır ve sırtı dönük hedef forvet cezası (düşük hız + yüksek statik hava topu)
        "penalty_weights": {
            "aerial_duels_won_pct": 0.45,
            "slowness_index": 0.55,
        },
        "penalty_strength": 0.30,
    },
}

QUALITY_WEIGHT = 0.45
SYNERGY_WEIGHT = 0.55


def get_available_profiles() -> List[str]:
    """Kullanıcının seçebileceği kilit oyuncu profillerinin listesini döndürür."""
    return list(KEY_PLAYER_PROFILES.keys())


def calculate_synergy_and_final_scores(
    df: pd.DataFrame,
    key_player_profile: str,
) -> pd.DataFrame:
    """
    Seçilen kilit oyuncu profiline göre her forvet için:
      - `synergy_score` (0-100): Çiftli Uyum / Tamamlayıcılık Skoru
      - `final_score` (0-100): (quality_score * 0.45) + (synergy_score * 0.55)
      - `synergy_tag`: Kısa taktik uyum etiketi

    hesaplar ve `final_score` azalan sırayla döndürür.
    """
    if key_player_profile not in KEY_PLAYER_PROFILES:
        valid = ", ".join(KEY_PLAYER_PROFILES.keys())
        raise ValueError(f"Geçersiz kilit oyuncu profili: '{key_player_profile}'. Geçerli seçenekler: {valid}")

    result = df.copy()
    if result.empty:
        for col in ["synergy_score", "final_score", "synergy_tag"]:
            result[col] = pd.Series(dtype=float if col != "synergy_tag" else object)
        return result

    if "quality_score" not in result.columns:
        raise ValueError("Önce `calculate_quality_scores` çalıştırılarak `quality_score` üretilmelidir.")

    config = KEY_PLAYER_PROFILES[key_player_profile]

    # Yardımcı sütun: yavaşlık indeksi (sadece hesaplama sırasında kullanılır)
    working = result.copy()
    working["slowness_index"] = 100.0 - working["speed_score"]

    # 1) Ödül (Tamamlayıcılık) Skoru (0-100)
    reward_score = pd.Series(0.0, index=working.index, dtype=float)
    for col, weight in config["reward_weights"].items():
        pct = working[col].rank(pct=True, method="average") * 100.0
        reward_score += pct * weight

    # 2) Taktiksel Uyumsuzluk Cezası (0-100)
    penalty_score = pd.Series(0.0, index=working.index, dtype=float)
    for col, weight in config["penalty_weights"].items():
        pct = working[col].rank(pct=True, method="average") * 100.0
        penalty_score += pct * weight

    # Profil bazlı net ham uyum puanı
    raw_synergy = reward_score - (penalty_score * config["penalty_strength"])

    # 0-100 ölçeğine normalize et (ayrıştırıcı ve karar destek için net aralık)
    if len(result) > 1 and raw_synergy.nunique() > 1:
        scaler = MinMaxScaler(feature_range=(22.0, 98.0))
        scaled_synergy = scaler.fit_transform(raw_synergy.to_numpy().reshape(-1, 1)).ravel()
        result["synergy_score"] = np.round(scaled_synergy, 1)
    else:
        result["synergy_score"] = np.round(raw_synergy.clip(0.0, 100.0), 1)

    # Nihai Karar Skoru: Final_Skor = (Kalite_Skoru * 0.45) + (Çiftli_Uyum_Skoru * 0.55)
    result["final_score"] = np.round(
        (result["quality_score"] * QUALITY_WEIGHT) + (result["synergy_score"] * SYNERGY_WEIGHT),
        1,
    )

    result["synergy_tag"] = np.where(
        result["synergy_score"] >= 80,
        "Elit Uyum",
        np.where(
            result["synergy_score"] >= 65,
            "Yüksek Uyum",
            np.where(result["synergy_score"] >= 48, "Orta Uyum", "Düşük Uyum"),
        ),
    )

    return result.sort_values(by=["final_score", "synergy_score"], ascending=False).reset_index(drop=True)
