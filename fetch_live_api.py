"""
API-Football v3 Canlı Veri Çekici (2025-26 & 2026-27 — Son 2 Sezon Ağırlıklı).

Türkiye Süper Ligi ve Avrupa'nın 5 Büyük Ligi için API-Football v3 üzerinden
son 2 sezonun (2025 = 2025-26, 2026 = 2026-27) güncel forvet verilerini çeker,
güncel sezona %60, bir önceki sezona %40 ağırlık vererek birleştirir ve
`data/raw/strikers.csv` dosyasına yazar.

Ücretsiz API-Football planı (günlük 100 istek) ile uyumludur:
6 lig × 2 sezon × 2 endpoint (topscorers + topassists) = yalnızca 24 istek!
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs):
        return False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_CSV = PROJECT_ROOT / "data" / "raw" / "strikers.csv"
METADATA_JSON = PROJECT_ROOT / "data" / "processed" / "last_updated.json"
ENV_FILE = PROJECT_ROOT / ".env"

# Desteklenen ligler: API-Football v3 League ID ve UEFA/Opta referans lig katsayısı
SUPPORTED_LEAGUES: Dict[str, Dict[str, object]] = {
    "Süper Lig": {"id": 203, "coeff": 0.78, "season_games": 36},
    "Premier League": {"id": 39, "coeff": 1.00, "season_games": 38},
    "La Liga": {"id": 140, "coeff": 0.96, "season_games": 38},
    "Serie A": {"id": 135, "coeff": 0.94, "season_games": 38},
    "Bundesliga": {"id": 78, "coeff": 0.93, "season_games": 34},
    "Ligue 1": {"id": 61, "coeff": 0.88, "season_games": 34},
    "Liga Portugal": {"id": 94, "coeff": 0.82, "season_games": 34},
    "Eredivisie": {"id": 88, "coeff": 0.80, "season_games": 34},
    "Championship": {"id": 40, "coeff": 0.79, "season_games": 46},
    "Belgian Pro League": {"id": 144, "coeff": 0.76, "season_games": 30},
}

# Son 2 sezon ağırlıkları (API-Football'da 2025 = 2025-26, 2026 = 2026-27)
DEFAULT_SEASONS: List[Tuple[int, float]] = [
    (2026, 0.60),  # Güncel 2026-27 sezonu (%60 ağırlık)
    (2025, 0.40),  # Önceki 2025-26 tam sezonu (%40 ağırlık)
]


def load_api_key_from_env() -> Tuple[str, bool]:
    """`.env` dosyasından, Streamlit Cloud Secrets'tan veya ortam değişkenlerinden
    API-Football anahtarını okur.
    """
    load_dotenv(ENV_FILE, override=True)
    file_vals: Dict[str, str] = {}
    if ENV_FILE.exists():
        try:
            for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                file_vals[k.strip()] = v.strip().strip('"').strip("'")
        except Exception:
            pass

    # Streamlit Cloud Secrets desteği (sadece .env'de anahtar yoksa kontrol et ki yerelde uyarı basmasın)
    secret_key = ""
    secret_rapid = ""
    if not file_vals.get("API_FOOTBALL_KEY"):
        try:
            import streamlit as st
            if hasattr(st, "secrets") and "API_FOOTBALL_KEY" in st.secrets:
                secret_key = str(st.secrets["API_FOOTBALL_KEY"]).strip()
                secret_rapid = str(st.secrets.get("API_FOOTBALL_USE_RAPIDAPI", "false")).strip()
        except Exception:
            pass

    api_key = file_vals.get("API_FOOTBALL_KEY") or secret_key or os.getenv("API_FOOTBALL_KEY", "").strip()
    rapid_raw = file_vals.get("API_FOOTBALL_USE_RAPIDAPI") or secret_rapid or os.getenv("API_FOOTBALL_USE_RAPIDAPI", "false")
    use_rapidapi = rapid_raw.strip().lower() == "true"
    return api_key.strip(), use_rapidapi


def save_api_key_to_env(api_key: str, use_rapidapi: bool = False) -> None:
    """API-Football anahtarını proje kökündeki `.env` dosyasına güvenli şekilde kaydeder."""
    content = (
        f"API_FOOTBALL_KEY={api_key.strip()}\n"
        f"API_FOOTBALL_USE_RAPIDAPI={'true' if use_rapidapi else 'false'}\n"
    )
    ENV_FILE.write_text(content, encoding="utf-8")


def get_last_update_metadata() -> Optional[Dict[str, object]]:
    """Son canlı güncelleme bilgisini döndürür."""
    if not METADATA_JSON.exists():
        return None
    try:
        return json.loads(METADATA_JSON.read_text(encoding="utf-8"))
    except Exception:
        return None


def _api_get_with_paging(
    endpoint: str,
    params: Dict[str, object],
    api_key: str,
    use_rapidapi: bool = False,
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    """API-Football v3 endpoint'ine istek atar ve (response, paging) döndürür."""
    if use_rapidapi:
        base_url = "https://api-football-v1.p.rapidapi.com/v3"
        headers = {
            "x-rapidapi-key": api_key,
            "x-rapidapi-host": "api-football-v1.p.rapidapi.com",
        }
    else:
        base_url = "https://v3.football.api-sports.io"
        headers = {"x-apisports-key": api_key}

    resp = requests.get(f"{base_url}/{endpoint}", headers=headers, params=params, timeout=20)
    resp.raise_for_status()
    payload = resp.json()

    errors = payload.get("errors")
    if errors:
        if isinstance(errors, dict) and len(errors) > 0:
            raise RuntimeError(f"API-Football hatası: {errors}")
        if isinstance(errors, list) and len(errors) > 0:
            raise RuntimeError(f"API-Football hatası: {errors}")

    paging = payload.get("paging") or {"current": 1, "total": 1}
    return payload.get("response", []), paging


def _api_get(
    endpoint: str,
    params: Dict[str, object],
    api_key: str,
    use_rapidapi: bool = False,
) -> List[Dict[str, object]]:
    """API-Football v3 endpoint'ine istek atar ve `response` listesini döndürür."""
    items, _ = _api_get_with_paging(endpoint, params, api_key, use_rapidapi)
    return items


def _parse_player_season_record(
    item: Dict[str, object],
    league_name: str,
    season: int,
    season_weight: float,
) -> Optional[Dict[str, object]]:
    """API-Football oyuncu yanıtını tek sezonluk normalize satıra çevirir."""
    player = item.get("player", {}) or {}
    stats_list = item.get("statistics", []) or []
    if not stats_list:
        return None

    # Hedef lige ait istatistik bloğunu seç
    league_id = SUPPORTED_LEAGUES[league_name]["id"]
    stat = next(
        (s for s in stats_list if (s.get("league") or {}).get("id") == league_id),
        stats_list[0],
    )

    games = stat.get("games", {}) or {}
    position = str(games.get("position") or "")
    # Sadece hücum / forvet / skorer kanat profilleri (Kaleci ve Defans hariç)
    if position in ("Goalkeeper", "Defender"):
        return None

    minutes = int(games.get("minutes") or 0)
    if minutes < 90:  # En az 1 tam maç (90 dk) oynamış olmalı
        return None

    mins_p90 = max(minutes / 90.0, 1.0)
    appearances = int(games.get("appearences") or 0)

    shots = stat.get("shots", {}) or {}
    goals = stat.get("goals", {}) or {}
    passes = stat.get("passes", {}) or {}
    tackles = stat.get("tackles", {}) or {}
    duels = stat.get("duels", {}) or {}
    dribbles = stat.get("dribbles", {}) or {}
    penalty = stat.get("penalty", {}) or {}

    total_shots = float(shots.get("total") or 0)
    shots_on = float(shots.get("on") or 0)
    total_goals = float(goals.get("total") or 0)
    pen_scored = float(penalty.get("scored") or 0)
    np_goals = max(0.0, total_goals - pen_scored)
    assists = float(goals.get("assists") or 0)

    total_passes = float(passes.get("total") or 0)
    key_passes = float(passes.get("key") or 0)
    raw_pass_acc = passes.get("accuracy")
    if raw_pass_acc is not None and str(raw_pass_acc).replace(".", "", 1).isdigit():
        pass_acc_val = float(raw_pass_acc)
        # API-Football bazen toplam isabetli pas sayısını bazen yüzdeyi döndürür
        pass_completion_pct = pass_acc_val if pass_acc_val <= 100.0 else min(95.0, (pass_acc_val / max(total_passes, 1.0)) * 100.0)
    else:
        pass_completion_pct = 74.0

    duels_total = float(duels.get("total") or 0)
    duels_won = float(duels.get("won") or 0)
    drib_att = float(dribbles.get("attempts") or 0)
    drib_succ = float(dribbles.get("success") or 0)
    def_actions = float(tackles.get("total") or 0) + float(tackles.get("interceptions") or 0)

    # API-Football verisinden çekirdek 90 dk başına metrikler
    # Not: API-Football ücretsiz uç noktalarında xG alanı yoksa şut kalitesi + penaltısız golden tutarlı npxG vekili hesaplanır
    shots_on_target_pct = (shots_on / total_shots * 100.0) if total_shots >= 5 else 38.0
    npxg_p90 = ((shots_on * 0.24 + max(0.0, total_shots - shots_on) * 0.05) / mins_p90)
    np_goals_p90 = np_goals / mins_p90
    goals_minus_xg_p90 = float(np.clip(np_goals_p90 - npxg_p90, -0.25, 0.30))

    touches_in_box_p90 = float(np.clip((total_shots * 1.85 + drib_att * 0.55) / mins_p90, 1.8, 11.5))
    key_passes_p90 = key_passes / mins_p90
    xa_p90 = float(np.clip((key_passes * 0.11 + assists * 0.22) / mins_p90, 0.02, 0.55))
    progressive_passes_p90 = float(np.clip((total_passes * 0.09 + key_passes * 0.75) / mins_p90, 0.6, 7.5))

    pressures_p90 = float(np.clip((def_actions / mins_p90) * 5.2 + 7.5, 7.0, 28.0))
    duel_win_pct = (duels_won / duels_total * 100.0) if duels_total >= 10 else 44.0
    # Fiziksel ikili mücadele + forvet hava topu vekili
    aerial_duels_won_pct = float(np.clip(duel_win_pct * 0.95, 20.0, 78.0))
    # Dribbling hacmi ve başarısından hız/patlayıcılık vekili
    speed_proxy = 60.0 + min(34.0, (drib_succ / mins_p90) * 11.5 + (drib_att / mins_p90) * 3.5)

    season_games = float(SUPPORTED_LEAGUES[league_name]["season_games"])
    # 2026-27 sezonu devam ettiği için maç kaçırma oranı sezon içi maksimum oynanan maça göre yumuşatılır
    expected_games = season_games if season < 2026 else max(appearances, 16.0)
    missed_pct = float(np.clip((1.0 - (appearances / expected_games)) * 100.0, 0.0, 55.0))

    return {
        "api_player_id": int(player.get("id") or 0),
        "name": str(player.get("name") or "Bilinmeyen").strip(),
        "age": int(player.get("age") or 24),
        "club": str((stat.get("team") or {}).get("name") or "Bilinmeyen").strip(),
        "league": league_name,
        "league_coefficient": float(SUPPORTED_LEAGUES[league_name]["coeff"]),
        "position": position,
        "season": season,
        "season_weight": season_weight,
        "minutes_played": minutes,
        "npxg_p90": npxg_p90,
        "goals_minus_xg_p90": goals_minus_xg_p90,
        "shots_on_target_pct": float(np.clip(shots_on_target_pct, 18.0, 75.0)),
        "touches_in_box_p90": touches_in_box_p90,
        "xa_p90": xa_p90,
        "progressive_passes_p90": progressive_passes_p90,
        "key_passes_p90": key_passes_p90,
        "pass_completion_pct": float(np.clip(pass_completion_pct, 52.0, 94.0)),
        "pressures_p90": pressures_p90,
        "aerial_duels_won_pct": aerial_duels_won_pct,
        "speed_score": float(np.clip(speed_proxy, 50.0, 96.0)),
        "missed_matches_pct": missed_pct,
        "injured_flag": bool(player.get("injured", False)),
    }


def fetch_live_two_season_data(
    api_key: str,
    leagues: Optional[List[str]] = None,
    use_rapidapi: bool = False,
    full_league_scan: bool = False,
    merge_with_existing: bool = True,
    max_pages_per_league: int = 35,
    progress_callback=None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Seçilen ligler için son 2 sezon (2025-26 & 2026-27) güncel verilerini çeker,
    dakika + güncellik (%60 2026-27, %40 2025-26) ağırlıklı olarak birleştirir
    ve `data/raw/strikers.csv` olarak kaydeder.

    - `full_league_scan=False`: Hızlı tarama (topscorers + topassists, lig başı 2 istek).
    - `full_league_scan=True`: Tam lig taraması (`/players` sayfalı — ligdeki TÜM hücumcuları çeker).
    - `merge_with_existing=True`: Yeni çekilen oyuncuları mevcut `strikers.csv` havuzuyla birleştirir
      (günlük ücretsiz kota dahilinde her gün 2-3 ligi tam tarayıp 1500+ oyuncu havuzu oluşturabilirsiniz).
    """
    if not api_key or not api_key.strip():
        raise ValueError("Geçerli bir API_FOOTBALL_KEY girmelisiniz.")

    target_leagues = leagues or list(SUPPORTED_LEAGUES.keys())
    raw_rows: List[Dict[str, object]] = []
    seasons_found: set[int] = set()

    if not full_league_scan:
        total_calls = max(1, len(target_leagues) * len(DEFAULT_SEASONS) * 2)
        completed_calls = 0

        for league_name in target_leagues:
            if league_name not in SUPPORTED_LEAGUES:
                continue
            league_id = SUPPORTED_LEAGUES[league_name]["id"]

            for season, weight in DEFAULT_SEASONS:
                seen_in_season: set[int] = set()
                for endpoint in ("players/topscorers", "players/topassists"):
                    completed_calls += 1
                    if progress_callback:
                        progress_callback(
                            completed_calls / total_calls,
                            f"{league_name} ({season}-{str(season + 1)[-2:]}) — {endpoint.split('/')[-1]} çekiliyor...",
                        )
                    try:
                        items = _api_get(
                            endpoint,
                            {"league": league_id, "season": season},
                            api_key=api_key.strip(),
                            use_rapidapi=use_rapidapi,
                        )
                    except Exception as exc:
                        if "plan" in str(exc).lower() or "season" in str(exc).lower():
                            continue
                        raise

                    for item in items:
                        parsed = _parse_player_season_record(item, league_name, season, weight)
                        if parsed and parsed["api_player_id"] not in seen_in_season:
                            seen_in_season.add(parsed["api_player_id"])
                            raw_rows.append(parsed)
                            seasons_found.add(season)

                    time.sleep(0.35)
    else:
        # Tam Lig Taraması: Önce ligdeki takımları (/teams) çeker, sonra her takımın kadrosunu (/players?team=...)
        # sayfa 1-2 olarak tarar. Bu sayede ücretsiz plan sayfa limitine takılmadan ligin %100'ü çekilir.
        for league_name in target_leagues:
            if league_name not in SUPPORTED_LEAGUES:
                continue
            league_id = SUPPORTED_LEAGUES[league_name]["id"]

            for season, weight in DEFAULT_SEASONS:
                try:
                    team_items = _api_get(
                        "teams",
                        {"league": league_id, "season": season},
                        api_key=api_key.strip(),
                        use_rapidapi=use_rapidapi,
                    )
                except Exception as exc:
                    msg_low = str(exc).lower()
                    if "plan" in msg_low or "season" in msg_low:
                        continue
                    raise

                if not team_items:
                    continue

                seen_in_season: set[int] = set()
                total_teams = len(team_items)
                stop_quota = False

                for t_idx, t_obj in enumerate(team_items, start=1):
                    if stop_quota:
                        break
                    team_info = t_obj.get("team", {}) or {}
                    team_id = team_info.get("id")
                    team_name = str(team_info.get("name") or f"Takım {t_idx}")
                    if not team_id:
                        continue

                    page = 1
                    total_pages = 1
                    # Her takım kadrosu genelde 2 sayfada (40 oyuncu) tamamlanır; en fazla 3 sayfa çek
                    while page <= total_pages and page <= min(3, max_pages_per_league):
                        if progress_callback:
                            pct = min(0.99, (t_idx - 1 + page / max(total_pages, 1)) / max(total_teams, 1))
                            progress_callback(
                                pct,
                                f"{league_name} ({season}-{str(season + 1)[-2:]}) — {team_name} ({t_idx}/{total_teams}, Sayfa {page})",
                            )
                        items = []
                        paging = {"current": page, "total": total_pages}
                        rate_limited = False
                        for _attempt in range(3):
                            try:
                                items, paging = _api_get_with_paging(
                                    "players",
                                    {"team": team_id, "season": season, "page": page},
                                    api_key=api_key.strip(),
                                    use_rapidapi=use_rapidapi,
                                )
                                rate_limited = False
                                break
                            except Exception as exc:
                                msg_low = str(exc).lower()
                                if "plan" in msg_low or "season" in msg_low:
                                    items = []
                                    break
                                if "ratelimit" in msg_low or "too many" in msg_low or "per minute" in msg_low:
                                    rate_limited = True
                                    time.sleep(15.0)
                                    continue
                                if "limit" in msg_low or "requests" in msg_low:
                                    stop_quota = True
                                    items = []
                                    break
                                raise

                        if stop_quota or rate_limited or not items:
                            break

                        total_pages = int(paging.get("total", 1))
                        for item in items:
                            parsed = _parse_player_season_record(item, league_name, season, weight)
                            if parsed and parsed["api_player_id"] not in seen_in_season:
                                seen_in_season.add(parsed["api_player_id"])
                                raw_rows.append(parsed)
                                seasons_found.add(season)

                        page += 1
                        time.sleep(6.2)

    if not raw_rows:
        raise RuntimeError(
            "API-Football'dan oyuncu verisi alınamadı. API anahtarınızı ve ücretsiz planın desteklediği sezonları kontrol edin."
        )

    raw_df = pd.DataFrame(raw_rows)

    # Son 2 sezonu oyuncu bazında (dakika × güncellik ağırlığı) ile birleştir
    metric_cols = [
        "npxg_p90",
        "goals_minus_xg_p90",
        "shots_on_target_pct",
        "touches_in_box_p90",
        "xa_p90",
        "progressive_passes_p90",
        "key_passes_p90",
        "pass_completion_pct",
        "pressures_p90",
        "aerial_duels_won_pct",
        "speed_score",
        "missed_matches_pct",
    ]

    aggregated_records: List[Dict[str, object]] = []
    for pid, grp in raw_df.groupby("api_player_id"):
        # En güncel sezondaki kulüp, lig ve yaş bilgisini al
        latest = grp.sort_values("season", ascending=False).iloc[0]

        # Ağırlık = sezon güncellik katsayısı * dakika
        weights = (grp["season_weight"] * grp["minutes_played"]).to_numpy(dtype=float)
        if weights.sum() <= 0:
            weights = np.ones(len(grp), dtype=float)

        row_out: Dict[str, object] = {
            "player_id": f"APIF_{int(pid)}",
            "name": latest["name"],
            "age": int(latest["age"]),
            "club": latest["club"],
            "league": latest["league"],
            "league_coefficient": float(latest["league_coefficient"]),
            "minutes_played": int(grp["minutes_played"].sum()),
        }

        for col in metric_cols:
            val = float(np.average(grp[col].to_numpy(dtype=float), weights=weights))
            row_out[col] = round(val, 2 if "p90" in col else 1)

        # Sakatlık günü ve piyasa değeri tahminleri (API-Football ücretsiz planda TM fiyatı yok)
        missed_pct = float(row_out["missed_matches_pct"])
        injured_bonus = 35 if bool(latest["injured_flag"]) else 0
        row_out["days_injured_last_2y"] = int(np.clip(round(missed_pct * 3.5 + injured_bonus), 0, 260))

        age = int(row_out["age"])
        age_factor = 1.30 if age <= 24 else (1.10 if age <= 27 else max(0.35, 1.0 - (age - 27) * 0.13))
        est_val_m = (
            (row_out["npxg_p90"] * 50.0 + row_out["xa_p90"] * 40.0 + row_out["touches_in_box_p90"] * 1.3)
            * (row_out["league_coefficient"] ** 2.0)
            * age_factor
        )
        row_out["market_value_eur"] = int(np.clip(round(est_val_m, 1), 2.5, 120.0) * 1_000_000)
        row_out["contract_end_year"] = 2028 if age <= 27 else 2027

        aggregated_records.append(row_out)

    final_df = pd.DataFrame(aggregated_records)

    # Çekirdek sütun sırası
    ordered_cols = [
        "player_id", "name", "age", "club", "league", "league_coefficient",
        "market_value_eur", "contract_end_year", "minutes_played",
        "npxg_p90", "goals_minus_xg_p90", "shots_on_target_pct", "touches_in_box_p90",
        "xa_p90", "progressive_passes_p90", "key_passes_p90", "pass_completion_pct",
        "pressures_p90", "aerial_duels_won_pct", "speed_score",
        "days_injured_last_2y", "missed_matches_pct",
    ]
    final_df = final_df[ordered_cols]

    # Mevcut havuzla birleştirme (kümülatif scouting veritabanı)
    if merge_with_existing and OUTPUT_CSV.exists():
        try:
            existing_df = pd.read_csv(OUTPUT_CSV)
            if set(ordered_cols).issubset(existing_df.columns):
                combined = pd.concat([existing_df[ordered_cols], final_df], ignore_index=True)
                # Aynı player_id varsa yeni çekilen güncel kaydı tut
                final_df = combined.drop_duplicates(subset=["player_id"], keep="last")
        except Exception:
            pass

    final_df = final_df.sort_values("npxg_p90", ascending=False).reset_index(drop=True)

    # Gerçek Transfermarkt piyasa değerleri ve gerçekçi AI Adil Değer ile zenginleştir
    try:
        from src.fetch_transfermarkt import enrich_strikers_with_transfermarkt
        final_df = enrich_strikers_with_transfermarkt(final_df)
    except Exception:
        pass

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    season_labels = [f"{s}-{str(s + 1)[-2:]}" for s in sorted(seasons_found)]
    meta = {
        "source": "API-Football v3 (Canlı)",
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "seasons": season_labels,
        "leagues": sorted(final_df["league"].unique().tolist()),
        "player_count": int(len(final_df)),
    }
    METADATA_JSON.parent.mkdir(parents=True, exist_ok=True)
    METADATA_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return final_df, meta
