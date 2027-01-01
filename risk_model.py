"""
Transfer ve Fiziksel Risk Modeli (Risk Model).

Yaş eğrisi, sezonluk dakika yükü ve son 2 yıldaki sakatlık geçmişi metriklerini
birleştirerek 0-100 arası sayısal Risk Skoru ve kategorik Risk Seviyesi
("Düşük", "Orta", "Yüksek") üretir.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def _evaluate_player_risk(row: pd.Series) -> Tuple[float, str, str]:
    """
    Tek bir forvet için risk puanı, risk seviyesi ve kısa açıklama üretir.
    Yüksek puan = daha yüksek transfer/fiziksel risk.
    """
    factors: List[str] = []

    # 1) Yaş Riski (0 - 35 puan)
    age = float(row["age"])
    if age <= 20:
        age_risk = 12.0
        factors.append("Genç yaş adaptasyon süreci")
    elif age <= 26:
        age_risk = 6.0
    elif age <= 28:
        age_risk = 14.0
    elif age <= 30:
        age_risk = 23.0
        factors.append("29-30 yaş bandı (yeniden satış değeri düşüşü)")
    else:
        age_risk = 33.0
        factors.append(f"{int(age)} yaş (fiziksel düşüş ve yeniden satış riski)")

    # 2) Dakika Yükü / Örneklem Riski (0 - 20 puan)
    minutes = float(row["minutes_played"])
    if minutes < 900:
        load_risk = 18.0
        factors.append(f"Düşük dakika örneklemi ({int(minutes)} dk)")
    elif minutes < 1400:
        load_risk = 11.0
        factors.append(f"Sınırlı maç ritmi ({int(minutes)} dk)")
    elif minutes <= 2900:
        load_risk = 4.0
    elif minutes <= 3250:
        load_risk = 10.0
    else:
        load_risk = 16.0
        factors.append(f"Yüksek dakika yükü / yorgunluk riski ({int(minutes)} dk)")

    # 3) Sakatlık Geçmişi Riski (0 - 45 puan)
    days_injured = float(row["days_injured_last_2y"])
    missed_pct = float(row["missed_matches_pct"])

    injury_days_risk = min(25.0, (days_injured / 180.0) * 25.0)
    missed_match_risk = min(20.0, (missed_pct / 30.0) * 20.0)
    injury_risk = injury_days_risk + missed_match_risk

    if days_injured >= 110 or missed_pct >= 20.0:
        factors.append(f"Yoğun sakatlık geçmişi (2 yılda {int(days_injured)} gün, %{missed_pct:.1f} kaçırılan maç)")
    elif days_injured >= 60 or missed_pct >= 12.0:
        factors.append(f"Orta düzey sakatlık geçmişi (2 yılda {int(days_injured)} gün)")

    total_risk = float(np.clip(round(age_risk + load_risk + injury_risk, 1), 0.0, 100.0))

    if total_risk < 33.0:
        risk_level = "Düşük"
    elif total_risk < 58.0:
        risk_level = "Orta"
    else:
        risk_level = "Yüksek"

    if not factors:
        summary = "Yaş, dakika istikrarı ve sakatlık geçmişi açısından sağlıklı profil."
    else:
        summary = "; ".join(factors) + "."

    return total_risk, risk_level, summary


def calculate_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Forvet veri setine `risk_score` (0-100), `risk_level` ("Düşük"/"Orta"/"Yüksek")
    ve `risk_summary` sütunlarını ekler.
    """
    result = df.copy()
    if result.empty:
        result["risk_score"] = pd.Series(dtype=float)
        result["risk_level"] = pd.Series(dtype=object)
        result["risk_summary"] = pd.Series(dtype=object)
        return result

    evaluated = result.apply(_evaluate_player_risk, axis=1)
    result["risk_score"] = [item[0] for item in evaluated]
    result["risk_level"] = [item[1] for item in evaluated]
    result["risk_summary"] = [item[2] for item in evaluated]
    return result
