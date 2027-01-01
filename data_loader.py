"""
Veri Yükleyici (Data Loader) Modülü.

`data/raw/` klasöründe gerçek bir Kaggle / FBref CSV dosyası varsa onu okur,
sütun eşleştirmesi ve temel veri temizliği uygular.
Gerçek dosya yoksa test ve MVP prototiplemesi için gerçekçi taktiksel arketiplere
sahip sentetik veri setleri (60 forvet + 12 kilit oyun kurucu/kanat) üretir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Proje kök dizini ve veri klasörleri
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

DEFAULT_STRIKERS_CSV = RAW_DATA_DIR / "strikers.csv"
DEFAULT_KEY_PLAYERS_CSV = RAW_DATA_DIR / "key_players.csv"

# Çekirdek forvet veri modeli için zorunlu sütun listesi
REQUIRED_STRIKER_COLUMNS: List[str] = [
    # Kimlik
    "player_id",
    "name",
    "age",
    "club",
    "league",
    "league_coefficient",
    "market_value_eur",
    "contract_end_year",
    "minutes_played",
    # Bitiricilik (per 90)
    "npxg_p90",
    "goals_minus_xg_p90",
    "shots_on_target_pct",
    "touches_in_box_p90",
    # Bağlantı & Yaratıcılık (per 90)
    "xa_p90",
    "progressive_passes_p90",
    "key_passes_p90",
    "pass_completion_pct",
    # Fizik, Pres & Risk
    "pressures_p90",
    "aerial_duels_won_pct",
    "speed_score",
    "days_injured_last_2y",
    "missed_matches_pct",
]

# İleride Kaggle / FBref CSV'lerini kolayca bağlamak için örnek sütun eşleştirme sözlüğü
FBREF_COLUMN_MAPPING: Dict[str, str] = {
    "Player": "name",
    "Age": "age",
    "Squad": "club",
    "Comp": "league",
    "Min": "minutes_played",
    "npxG": "npxg_p90",
    "G-xG": "goals_minus_xg_p90",
    "SoT%": "shots_on_target_pct",
    "Att Pen": "touches_in_box_p90",
    "xAG": "xa_p90",
    "PrgP": "progressive_passes_p90",
    "KP": "key_passes_p90",
    "Cmp%": "pass_completion_pct",
    "AerWon%": "aerial_duels_won_pct",
}

# Lig zorluk katsayıları (UEFA / Opta benzeri referans ölçek)
LEAGUE_COEFFICIENTS: Dict[str, float] = {
    "Premier League": 1.00,
    "La Liga": 0.96,
    "Serie A": 0.94,
    "Bundesliga": 0.93,
    "Ligue 1": 0.88,
    "Liga Portugal": 0.82,
    "Eredivisie": 0.80,
    "Championship": 0.79,
    "Süper Lig": 0.78,
    "Belgian Pro League": 0.76,
}

LEAGUE_CLUBS: Dict[str, List[str]] = {
    "Premier League": ["Aston Villa", "Newcastle Utd", "Brighton", "West Ham", "Fulham", "Brentford"],
    "La Liga": ["Villarreal", "Real Sociedad", "Real Betis", "Athletic Club", "Girona", "Valencia"],
    "Serie A": ["Atalanta", "Bologna", "Fiorentina", "Lazio", "Torino", "Roma"],
    "Bundesliga": ["RB Leipzig", "Stuttgart", "Eintracht Frankfurt", "Freiburg", "Hoffenheim", "Wolfsburg"],
    "Ligue 1": ["Lille", "Monaco", "Lyon", "Rennes", "Nice", "Lens"],
    "Liga Portugal": ["Sporting CP", "Benfica", "Porto", "Braga", "Vitoria SC"],
    "Eredivisie": ["PSV", "Feyenoord", "AZ Alkmaar", "Twente", "Ajax"],
    "Championship": ["Leeds United", "Burnley", "Coventry", "Middlesbrough", "Sunderland"],
    "Süper Lig": ["Galatasaray", "Fenerbahçe", "Beşiktaş", "Trabzonspor", "Başakşehir"],
    "Belgian Pro League": ["Club Brugge", "Union SG", "Genk", "Anderlecht", "Gent"],
}

# Sentetik veri üretimi için gerçekçi, benzersiz 60 forvet ismi
SYNTHETIC_STRIKER_NAMES: List[str] = [
    "Lukas Lindqvist", "Mateo Valdes", "Kieran Gallagher", "Yusuf Demirhan",
    "Enzo Mercier", "Diogo Tavares", "Tomasz Kowalczyk", "Sander Vermeulen",
    "Marco Bellini", "Jonas Richter", "Ibrahim Diallo", "Rafael Nogueira",
    "Emre Karahan", "Niklas Bergstrom", "Hugo Delacroix", "Callum Fraser",
    "Diego Salgado", "Filip Novak", "Bram van Dijk", "Lorenzo Conti",
    "Moussa Traore", "Tiago Ferreira", "Kerem Yalcin", "Viktor Holm",
    "Antoine Chevalier", "Liam O'Connor", "Carlos Mendoza", "Luka Petrovic",
    "Daan Bakker", "Alessandro Greco", "Samuel Mensah", "Pedro Almeida",
    "Arda Ozkan", "Henrik Solberg", "Theo Laurent", "Owen Pritchard",
    "Javier Navarro", "Martin Horvat", "Stijn De Vries", "Matteo Russo",
    "Cheikh Ndiaye", "Goncalo Ribeiro", "Baris Aydin", "Oskar Nyman",
    "Romain Lefevre", "Declan Byrne", "Alvaro Serrano", "Jakub Zielinski",
    "Koen Janssen", "Federico Moretti", "Amadou Bamba", "Andre Costa",
    "Semih Kaya", "Kasper Madsen", "Bastien Girard", "Rory McAllister",
    "Sergio Morales", "Stefan Jankovic", "Timo Peeters", "Davide Ferri",
]


def _clean_and_validate_strikers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Harici (Kaggle/FBref) veya sentetik forvet veri setini normalize eder,
    eksik sütunları güvenli varsayılanlarla tamamlar ve veri tiplerini düzenler.
    """
    cleaned = df.copy()

    # Bilinen FBref sütun adları varsa çekirdek şemaya eşleştir
    rename_map = {
        src: dst
        for src, dst in FBREF_COLUMN_MAPPING.items()
        if src in cleaned.columns and dst not in cleaned.columns
    }
    if rename_map:
        cleaned = cleaned.rename(columns=rename_map)

    if "player_id" not in cleaned.columns:
        cleaned["player_id"] = [f"STR_{idx + 1:03d}" for idx in range(len(cleaned))]

    if "league_coefficient" not in cleaned.columns:
        cleaned["league_coefficient"] = (
            cleaned.get("league", pd.Series(["Süper Lig"] * len(cleaned)))
            .map(LEAGUE_COEFFICIENTS)
            .fillna(0.75)
        )

    # Eksik zorunlu sayısal sütunlar varsa medyan veya nötr varsayılan değer ata
    numeric_defaults = {
        "age": 24,
        "league_coefficient": 0.80,
        "market_value_eur": 12_000_000,
        "contract_end_year": 2028,
        "minutes_played": 1800,
        "npxg_p90": 0.42,
        "goals_minus_xg_p90": 0.00,
        "shots_on_target_pct": 40.0,
        "touches_in_box_p90": 5.5,
        "xa_p90": 0.14,
        "progressive_passes_p90": 2.4,
        "key_passes_p90": 1.1,
        "pass_completion_pct": 74.0,
        "pressures_p90": 14.0,
        "aerial_duels_won_pct": 46.0,
        "speed_score": 72.0,
        "days_injured_last_2y": 35,
        "missed_matches_pct": 8.0,
    }
    for col, default_val in numeric_defaults.items():
        if col not in cleaned.columns:
            cleaned[col] = default_val
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(default_val)

    for text_col, fallback in [("name", "Bilinmeyen Oyuncu"), ("club", "Bilinmeyen Kulüp"), ("league", "Diğer")]:
        if text_col not in cleaned.columns:
            cleaned[text_col] = fallback
        cleaned[text_col] = cleaned[text_col].astype(str).str.strip()

    # Sütun sırasını standartlaştır (ek sütunlar varsa koru)
    extra_cols = [c for c in cleaned.columns if c not in REQUIRED_STRIKER_COLUMNS]
    return cleaned[REQUIRED_STRIKER_COLUMNS + extra_cols]


def generate_synthetic_strikers(n_players: int = 60, seed: int = 42) -> pd.DataFrame:
    """
    Farklı taktiksel arketiplere (Sahte 9, Pivot Santrfor, Savunma Arkası Koşucusu,
    Komple Forvet, Genç Pres Forveti) sahip gerçekçi sentetik forvet veri seti üretir.
    """
    rng = np.random.default_rng(seed)
    leagues = list(LEAGUE_COEFFICIENTS.keys())
    league_weights = np.array([0.14, 0.12, 0.12, 0.12, 0.11, 0.09, 0.08, 0.08, 0.08, 0.06])
    league_weights = league_weights / league_weights.sum()

    # Her arketip için istatistik dağılım ortalamaları ve standart sapmaları
    archetype_profiles = {
        "Sahte 9 / Bağlantı": {
            "npxg_p90": (0.42, 0.09),
            "goals_minus_xg_p90": (0.03, 0.07),
            "shots_on_target_pct": (43.0, 5.5),
            "touches_in_box_p90": (4.8, 0.9),
            "xa_p90": (0.28, 0.06),
            "progressive_passes_p90": (4.6, 0.9),
            "key_passes_p90": (2.1, 0.45),
            "pass_completion_pct": (82.5, 3.8),
            "pressures_p90": (17.5, 3.0),
            "aerial_duels_won_pct": (36.0, 7.0),
            "speed_score": (76.0, 7.5),
        },
        "Ceza Sahası Pivotu": {
            "npxg_p90": (0.58, 0.11),
            "goals_minus_xg_p90": (0.05, 0.08),
            "shots_on_target_pct": (46.0, 6.0),
            "touches_in_box_p90": (7.8, 1.1),
            "xa_p90": (0.09, 0.04),
            "progressive_passes_p90": (1.6, 0.5),
            "key_passes_p90": (0.8, 0.3),
            "pass_completion_pct": (69.0, 4.5),
            "pressures_p90": (11.5, 2.5),
            "aerial_duels_won_pct": (64.0, 6.5),
            "speed_score": (61.0, 7.0),
        },
        "Savunma Arkası Koşucusu": {
            "npxg_p90": (0.56, 0.11),
            "goals_minus_xg_p90": (0.04, 0.08),
            "shots_on_target_pct": (49.5, 5.5),
            "touches_in_box_p90": (6.4, 1.0),
            "xa_p90": (0.14, 0.05),
            "progressive_passes_p90": (2.1, 0.6),
            "key_passes_p90": (1.0, 0.35),
            "pass_completion_pct": (73.5, 4.5),
            "pressures_p90": (18.0, 3.2),
            "aerial_duels_won_pct": (41.0, 7.5),
            "speed_score": (90.0, 4.8),
        },
        "Komple Forvet": {
            "npxg_p90": (0.54, 0.10),
            "goals_minus_xg_p90": (0.05, 0.07),
            "shots_on_target_pct": (46.5, 5.0),
            "touches_in_box_p90": (6.6, 0.9),
            "xa_p90": (0.20, 0.05),
            "progressive_passes_p90": (3.2, 0.7),
            "key_passes_p90": (1.5, 0.35),
            "pass_completion_pct": (77.5, 3.5),
            "pressures_p90": (16.0, 2.8),
            "aerial_duels_won_pct": (53.0, 6.5),
            "speed_score": (81.0, 6.0),
        },
        "Genç Pres Forveti": {
            "npxg_p90": (0.44, 0.10),
            "goals_minus_xg_p90": (-0.02, 0.08),
            "shots_on_target_pct": (41.5, 6.0),
            "touches_in_box_p90": (5.6, 1.0),
            "xa_p90": (0.17, 0.05),
            "progressive_passes_p90": (2.8, 0.7),
            "key_passes_p90": (1.3, 0.35),
            "pass_completion_pct": (75.0, 4.5),
            "pressures_p90": (21.0, 2.8),
            "aerial_duels_won_pct": (45.0, 7.5),
            "speed_score": (84.0, 5.5),
        },
    }

    archetypes = list(archetype_profiles.keys())
    records: List[Dict[str, object]] = []

    for i in range(n_players):
        name = (
            SYNTHETIC_STRIKER_NAMES[i]
            if i < len(SYNTHETIC_STRIKER_NAMES)
            else f"Forvet Adayı {i + 1}"
        )
        archetype = archetypes[i % len(archetypes)]
        spec = archetype_profiles[archetype]

        league = str(rng.choice(leagues, p=league_weights))
        league_coeff = LEAGUE_COEFFICIENTS[league]
        club = str(rng.choice(LEAGUE_CLUBS[league]))

        # Yaşı arketipe göre gerçekçi aralıkta üret
        if archetype == "Genç Pres Forveti":
            age = int(rng.integers(19, 24))
        elif archetype == "Ceza Sahası Pivotu":
            age = int(rng.integers(23, 33))
        else:
            age = int(rng.integers(20, 32))

        # Yetenek çarpanı (lig seviyesine hafif bağlı)
        talent_factor = float(np.clip(rng.normal(1.0 + (league_coeff - 0.85) * 0.35, 0.12), 0.72, 1.28))

        npxg_p90 = round(float(np.clip(rng.normal(*spec["npxg_p90"]) * talent_factor, 0.18, 0.92)), 2)
        goals_minus_xg_p90 = round(float(np.clip(rng.normal(*spec["goals_minus_xg_p90"]), -0.20, 0.25)), 2)
        shots_on_target_pct = round(float(np.clip(rng.normal(*spec["shots_on_target_pct"]), 26.0, 68.0)), 1)
        touches_in_box_p90 = round(float(np.clip(rng.normal(*spec["touches_in_box_p90"]) * talent_factor, 2.5, 11.2)), 2)

        xa_p90 = round(float(np.clip(rng.normal(*spec["xa_p90"]) * talent_factor, 0.03, 0.48)), 2)
        progressive_passes_p90 = round(float(np.clip(rng.normal(*spec["progressive_passes_p90"]) * talent_factor, 0.6, 7.2)), 2)
        key_passes_p90 = round(float(np.clip(rng.normal(*spec["key_passes_p90"]) * talent_factor, 0.3, 3.6)), 2)
        pass_completion_pct = round(float(np.clip(rng.normal(*spec["pass_completion_pct"]), 58.0, 91.0)), 1)

        pressures_p90 = round(float(np.clip(rng.normal(*spec["pressures_p90"]), 7.0, 28.0)), 1)
        aerial_duels_won_pct = round(float(np.clip(rng.normal(*spec["aerial_duels_won_pct"]), 22.0, 78.0)), 1)
        speed_score = round(float(np.clip(rng.normal(*spec["speed_score"]), 45.0, 98.0)), 1)

        # Sakatlık geçmişi ve dakika yükü (gerçekçi sağa çarpık dağılım)
        injury_prone = rng.random() < 0.22
        if injury_prone:
            days_injured = int(np.clip(rng.normal(135, 55), 55, 290))
            missed_matches_pct = round(float(np.clip(days_injured / 6.2 + rng.normal(0, 3.0), 10.0, 48.0)), 1)
            minutes_played = int(np.clip(rng.normal(1350, 480), 480, 2400))
        else:
            days_injured = int(np.clip(rng.exponential(28), 0, 95))
            missed_matches_pct = round(float(np.clip(days_injured / 7.5 + rng.normal(1.5, 2.0), 0.0, 18.0)), 1)
            minutes_played = int(np.clip(rng.normal(2350, 520), 850, 3450))

        # Piyasa değeri: kalite, lig katsayısı ve yaş eğrisine göre hesaplanır
        age_multiplier = 1.25 if 20 <= age <= 25 else (1.0 if age <= 28 else max(0.35, 1.0 - (age - 28) * 0.14))
        raw_value_m = (
            (npxg_p90 * 32.0 + xa_p90 * 28.0 + speed_score * 0.12)
            * (league_coeff ** 2.2)
            * age_multiplier
            * rng.uniform(0.75, 1.30)
        )
        market_value_eur = int(np.clip(round(raw_value_m, 1), 2.5, 85.0) * 1_000_000)
        contract_end_year = int(rng.choice([2027, 2028, 2029, 2030, 2031], p=[0.18, 0.28, 0.28, 0.18, 0.08]))

        records.append(
            {
                "player_id": f"STR_{i + 1:03d}",
                "name": name,
                "age": age,
                "club": club,
                "league": league,
                "league_coefficient": league_coeff,
                "market_value_eur": market_value_eur,
                "contract_end_year": contract_end_year,
                "minutes_played": minutes_played,
                "npxg_p90": npxg_p90,
                "goals_minus_xg_p90": goals_minus_xg_p90,
                "shots_on_target_pct": shots_on_target_pct,
                "touches_in_box_p90": touches_in_box_p90,
                "xa_p90": xa_p90,
                "progressive_passes_p90": progressive_passes_p90,
                "key_passes_p90": key_passes_p90,
                "pass_completion_pct": pass_completion_pct,
                "pressures_p90": pressures_p90,
                "aerial_duels_won_pct": aerial_duels_won_pct,
                "speed_score": speed_score,
                "days_injured_last_2y": days_injured,
                "missed_matches_pct": missed_matches_pct,
            }
        )

    return pd.DataFrame(records)[REQUIRED_STRIKER_COLUMNS]


def generate_synthetic_key_players() -> pd.DataFrame:
    """
    Takımın elindeki mevcut kilit oyun kurucu / kanat oyuncularını temsil eden
    12 kişilik referans veri setini üretir.
    """
    key_players = [
        # 1) İçe Kat Eden Skorer Kanat
        {
            "key_player_id": "KP_001",
            "name": "Kerem Yılmaz",
            "position": "Sol Kanat (IW)",
            "profile": "İçe Kat Eden Skorer Kanat",
            "age": 25,
            "club": "Mevcut Kadro",
            "npxg_p90": 0.44,
            "xa_p90": 0.24,
            "crosses_p90": 1.8,
            "through_balls_p90": 0.9,
            "tactical_note": "Sol yarı alandan içe kat ederek şut tehdidi yaratır; önünde boşluk açacak bağlantı forveti ister.",
        },
        {
            "key_player_id": "KP_002",
            "name": "Rafael Silva-Mendes",
            "position": "Sağ Kanat (IF)",
            "profile": "İçe Kat Eden Skorer Kanat",
            "age": 26,
            "club": "Mevcut Kadro",
            "npxg_p90": 0.49,
            "xa_p90": 0.28,
            "crosses_p90": 1.5,
            "through_balls_p90": 1.1,
            "tactical_note": "Sağ çizgiden ters ayağıyla ceza sahasına dalar; duvar pası yapabilen Sahte 9 ile parlar.",
        },
        {
            "key_player_id": "KP_003",
            "name": "Nolan Dubois",
            "position": "Sol Kanat (IF)",
            "profile": "İçe Kat Eden Skorer Kanat",
            "age": 23,
            "club": "Mevcut Kadro",
            "npxg_p90": 0.41,
            "xa_p90": 0.21,
            "crosses_p90": 2.0,
            "through_balls_p90": 0.7,
            "tactical_note": "Merkeze deplase olarak ikinci forvet gibi konumlanır; stoperi üzerine çeken mobil santrfor arar.",
        },
        {
            "key_player_id": "KP_004",
            "name": "Matias Rojas-Vega",
            "position": "Sağ Kanat (IW)",
            "profile": "İçe Kat Eden Skorer Kanat",
            "age": 27,
            "club": "Mevcut Kadro",
            "npxg_p90": 0.46,
            "xa_p90": 0.26,
            "crosses_p90": 1.6,
            "through_balls_p90": 1.0,
            "tactical_note": "Ceza sahası yayından bitiricilik ve verkaç odaklı oynar.",
        },
        # 2) Çizgiye İnen & Orta Kesen Kanat
        {
            "key_player_id": "KP_005",
            "name": "Filip Kostic-Benzeri",
            "position": "Sol Kanat (W)",
            "profile": "Çizgiye İnen & Orta Kesen Kanat",
            "age": 28,
            "club": "Mevcut Kadro",
            "npxg_p90": 0.17,
            "xa_p90": 0.36,
            "crosses_p90": 6.4,
            "through_balls_p90": 0.4,
            "tactical_note": "Çizgiye inip yüksek hacimli kavisli ortalar keser; ceza sahasında dominant hava topu bitiricisi ister.",
        },
        {
            "key_player_id": "KP_006",
            "name": "Oğuzhan Aydın",
            "position": "Sağ Kanat (W)",
            "profile": "Çizgiye İnen & Orta Kesen Kanat",
            "age": 24,
            "club": "Mevcut Kadro",
            "npxg_p90": 0.21,
            "xa_p90": 0.32,
            "crosses_p90": 5.8,
            "through_balls_p90": 0.5,
            "tactical_note": "Hızıyla çizgiyi zorlar, arka direğe ve penaltı noktasına keskin ortalar gönderir.",
        },
        {
            "key_player_id": "KP_007",
            "name": "Liam Henderson",
            "position": "Sağ Kanat / Kanat Bek",
            "profile": "Çizgiye İnen & Orta Kesen Kanat",
            "age": 26,
            "club": "Mevcut Kadro",
            "npxg_p90": 0.15,
            "xa_p90": 0.34,
            "crosses_p90": 6.1,
            "through_balls_p90": 0.6,
            "tactical_note": "Erken ortalar ve çizgi sonu cut-back paslarıyla ceza sahası golcülerini besler.",
        },
        {
            "key_player_id": "KP_008",
            "name": "Daniele Santoro",
            "position": "Sol Kanat (W)",
            "profile": "Çizgiye İnen & Orta Kesen Kanat",
            "age": 25,
            "club": "Mevcut Kadro",
            "npxg_p90": 0.19,
            "xa_p90": 0.31,
            "crosses_p90": 5.5,
            "through_balls_p90": 0.5,
            "tactical_note": "Genişlik sağlar ve yoğun orta hacmiyle klasik 9 numaranın verimini katlar.",
        },
        # 3) Ara Pası Atan 10 Numara
        {
            "key_player_id": "KP_009",
            "name": "Arda Güler-Tarzı",
            "position": "10 Numara (AM)",
            "profile": "Ara Pası Atan 10 Numara",
            "age": 22,
            "club": "Mevcut Kadro",
            "npxg_p90": 0.25,
            "xa_p90": 0.41,
            "crosses_p90": 2.1,
            "through_balls_p90": 2.6,
            "tactical_note": "Hatlar arasında top alıp savunma arkasına öldürücü ara pasları bırakır; patlayıcı koşucu santrfor ister.",
        },
        {
            "key_player_id": "KP_010",
            "name": "Martin Odegaard-Tarzı",
            "position": "10 Numara / 8.5 (AP)",
            "profile": "Ara Pası Atan 10 Numara",
            "age": 26,
            "club": "Mevcut Kadro",
            "npxg_p90": 0.24,
            "xa_p90": 0.39,
            "crosses_p90": 2.3,
            "through_balls_p90": 2.4,
            "tactical_note": "Dar alanda vizyonuyla savunma arkası koşuları anında ödüllendirir.",
        },
        {
            "key_player_id": "KP_011",
            "name": "Luka Sucic-Tarzı",
            "position": "10 Numara (AM)",
            "profile": "Ara Pası Atan 10 Numara",
            "age": 23,
            "club": "Mevcut Kadro",
            "npxg_p90": 0.22,
            "xa_p90": 0.35,
            "crosses_p90": 1.9,
            "through_balls_p90": 2.2,
            "tactical_note": "Geçiş hücumlarında dikey paslarla hızlı forvetleri kaleciyle karşı karşıya bırakır.",
        },
        {
            "key_player_id": "KP_012",
            "name": "Bruno Fernandes-Tarzı",
            "position": "10 Numara (AM)",
            "profile": "Ara Pası Atan 10 Numara",
            "age": 29,
            "club": "Mevcut Kadro",
            "npxg_p90": 0.28,
            "xa_p90": 0.43,
            "crosses_p90": 3.0,
            "through_balls_p90": 2.8,
            "tactical_note": "Yüksek riskli dikine toplarla sürekli savunma arkasını test eder.",
        },
    ]
    return pd.DataFrame(key_players)


def load_data(
    strikers_csv: Optional[Path] = None,
    key_players_csv: Optional[Path] = None,
    save_processed: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Forvet ve kilit oyuncu veri setlerini yükler.

    Öncelikle `data/raw/strikers.csv` (veya verilen özel CSV yolu) kontrol edilir.
    Dosya bulunamazsa gerçekçi sentetik veri üretilir.

    Returns:
        (strikers_df, key_players_df, data_source_label)
    """
    strikers_path = Path(strikers_csv) if strikers_csv else DEFAULT_STRIKERS_CSV
    key_players_path = Path(key_players_csv) if key_players_csv else DEFAULT_KEY_PLAYERS_CSV

    if strikers_path.exists():
        raw_strikers = pd.read_csv(strikers_path)
        strikers_df = _clean_and_validate_strikers(raw_strikers)
        source_label = f"Gerçek CSV ({strikers_path.name})"
    else:
        strikers_df = generate_synthetic_strikers(n_players=60, seed=42)
        source_label = "Sentetik MVP Veri Seti (60 Forvet)"

    if key_players_path.exists():
        key_players_df = pd.read_csv(key_players_path)
    else:
        key_players_df = generate_synthetic_key_players()

    if save_processed:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        strikers_df.to_csv(PROCESSED_DATA_DIR / "strikers_clean.csv", index=False)
        key_players_df.to_csv(PROCESSED_DATA_DIR / "key_players_clean.csv", index=False)

    return strikers_df, key_players_df, source_label
