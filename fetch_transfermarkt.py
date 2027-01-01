"""
Gerçek Transfermarkt Piyasa Değeri Eşleştirici & Gerçekçi AI Değerleme Modeli.

Açık kaynak `dcaribou/transfermarkt-datasets` deposundan (`players.csv.gz`)
gerçek Transfermarkt piyasa değerlerini ve sözleşme bitiş yıllarını indirir,
aksan/kısaltma duyarlı eşleştirme ile (`N. Paz` -> `Nico Paz`, `H. Kane` -> `Harry Kane`)
forvet veri setine `tm_market_value_eur` sütununu ekler.

Ayrıca yaş + elit üretim üstel eğrisine dayalı gerçekçi bir `market_value_eur`
(AI Tahmini Adil Değer) hesaplar.
"""

from __future__ import annotations

import re
import unicodedata
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TM_2026_CACHE = PROJECT_ROOT / "data" / "raw" / "tm_market_values_2026_11.csv"
TM_PROFILES_CACHE = PROJECT_ROOT / "data" / "raw" / "tm_player_profiles.csv"
TM_MV_CACHE = PROJECT_ROOT / "data" / "raw" / "tm_latest_market_value.csv"

TM_2026_URL = "https://huggingface.co/datasets/minmaxxxer/transfermarkt-player-market-values-2026-11/resolve/main/transfermarkt_player_market_values_2026_11.csv"
TM_PROFILES_URL = "https://raw.githubusercontent.com/salimt/football-datasets/main/datalake/transfermarkt/player_profiles/player_profiles.csv"
TM_MV_URL = "https://raw.githubusercontent.com/salimt/football-datasets/main/datalake/transfermarkt/player_latest_market_value/player_latest_market_value.csv"


def _norm_text(text: object) -> str:
    """Aksanları ve noktalama işaretlerini temizleyip küçük harfe çevirir."""
    s = str(text or "").strip()
    # Türkçe özel harfleri standartlaştır
    s = s.replace("ı", "i").replace("İ", "i").replace("ş", "s").replace("Ş", "s")
    s = s.replace("ğ", "g").replace("Ğ", "g").replace("ü", "u").replace("Ü", "u")
    s = s.replace("ö", "o").replace("Ö", "o").replace("ç", "c").replace("Ç", "c")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def _download_if_needed(url: str, dest: Path, force_refresh: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if force_refresh or not dest.exists():
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)


def _map_position_tr(raw_pos: object) -> str:
    """Transfermarkt pozisyon etiketini temiz Türkçe kategoriye çevirir."""
    p = str(raw_pos or "").lower()
    if "centre-forward" in p or "second striker" in p or "center forward" in p or "striker" in p:
        return "Santrfor"
    if "winger" in p or "left midfield" in p or "right midfield" in p:
        return "Kanat"
    if "midfield" in p:
        return "10 Numara / Orta Saha"
    return "Diğer"


def _load_transfermarkt_players(force_refresh: bool = False) -> pd.DataFrame:
    """
    İki açık kaynak Transfermarkt deposunu birleştirir:
      1) Öncelikli (Kasım 2026 güncel): Hugging Face `transfermarkt-player-market-values-2026-11` (Big 5 — 2026 değerleri)
      2) Tamamlayıcı (Süper Lig ve diğer ligler): `salimt/football-datasets` (2025 sonu değerleri + profil görseli + pozisyon)
    """
    frames: List[pd.DataFrame] = []

    # 1) Kasım 2026 güncel Transfermarkt veri seti (en yüksek öncelik)
    try:
        _download_if_needed(TM_2026_URL, TM_2026_CACHE, force_refresh=force_refresh)
        df26 = pd.read_csv(TM_2026_CACHE, low_memory=False)
        df26["market_value_in_eur"] = pd.to_numeric(df26["market_value_eur"], errors="coerce")
        df26 = df26[df26["market_value_in_eur"].notna() & (df26["market_value_in_eur"] > 0)].copy()
        df26["norm_name"] = df26["name"].astype(str).map(_norm_text)
        df26["norm_first"] = df26["norm_name"].str.split().str[0].fillna("")
        df26["norm_last"] = df26["norm_name"].apply(
            lambda s: " ".join(s.split()[1:]) if len(s.split()) >= 2 else s
        )
        df26["norm_club"] = df26["club"].astype(str).map(_norm_text)
        df26["contract_expiration_date"] = None
        df26["position_tr"] = df26["position"].map(_map_position_tr) if "position" in df26.columns else "Diğer"
        df26["photo_url"] = ""
        df26["last_season"] = 2026.0
        frames.append(
            df26[["norm_name", "norm_first", "norm_last", "norm_club", "market_value_in_eur", "contract_expiration_date", "position_tr", "photo_url", "last_season"]]
        )
    except Exception:
        pass

    # 2) Süper Lig ve diğer ligler için geniş Transfermarkt arşivi
    try:
        _download_if_needed(TM_PROFILES_URL, TM_PROFILES_CACHE, force_refresh=force_refresh)
        _download_if_needed(TM_MV_URL, TM_MV_CACHE, force_refresh=force_refresh)

        prof = pd.read_csv(
            TM_PROFILES_CACHE,
            usecols=["player_id", "player_name", "player_image_url", "position", "current_club_name", "contract_expires"],
            low_memory=False,
        )
        mv = pd.read_csv(
            TM_MV_CACHE,
            usecols=["player_id", "date_unix", "value"],
            low_memory=False,
        )
        mv["market_value_in_eur"] = pd.to_numeric(mv["value"], errors="coerce")
        mv = mv[mv["market_value_in_eur"].notna() & (mv["market_value_in_eur"] > 0)].copy()

        tm_df = prof.merge(mv[["player_id", "date_unix", "market_value_in_eur"]], on="player_id", how="inner")
        clean_name = tm_df["player_name"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip()
        tm_df["norm_name"] = clean_name.map(_norm_text)
        tm_df["norm_first"] = tm_df["norm_name"].str.split().str[0].fillna("")
        tm_df["norm_last"] = tm_df["norm_name"].apply(
            lambda s: " ".join(s.split()[1:]) if len(s.split()) >= 2 else s
        )
        tm_df["norm_club"] = tm_df["current_club_name"].map(_norm_text)
        tm_df["contract_expiration_date"] = tm_df["contract_expires"]
        tm_df["position_tr"] = tm_df["position"].map(_map_position_tr)
        tm_df["photo_url"] = tm_df["player_image_url"].fillna("").astype(str)
        tm_df["last_season"] = pd.to_numeric(tm_df["date_unix"].astype(str).str[:4], errors="coerce").fillna(2024)
        frames.append(
            tm_df[["norm_name", "norm_first", "norm_last", "norm_club", "market_value_in_eur", "contract_expiration_date", "position_tr", "photo_url", "last_season"]]
        )
    except Exception:
        pass

    if not frames:
        raise RuntimeError("Transfermarkt veri kaynaklarına erişilemedi.")

    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values(["last_season", "market_value_in_eur"], ascending=[False, False]).reset_index(drop=True)


def _match_single_player(
    name: str,
    club: str,
    tm_by_name: Dict[str, List[dict]],
    tm_by_last: Dict[str, List[dict]],
) -> Tuple[Optional[float], Optional[int], str, str]:
    """
    `H. Kane`, `N. Paz`, `Kylian Mbappé`, `Talisca` gibi API-Football isimlerini
    Transfermarkt kayıtlarıyla eşleştirir ve
    `(tm_market_value_eur, contract_end_year, position_tr, photo_url)` döndürür.
    """
    n_name = _norm_text(name)
    n_club = _norm_text(club)
    club_tokens = {t for t in n_club.split() if len(t) >= 3 and t not in ("fc", "cf", "ac", "as", "sc", "sk", "fk", "vfb", "vfl", "fsv", "rb")}

    def _pick_best(candidates: List[dict]) -> Optional[dict]:
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        best_c = None
        best_score = -1
        for c in candidates:
            c_tokens = set(c["norm_club"].split())
            overlap = len(club_tokens & c_tokens)
            recency_bonus = 25 if c["last_season"] >= 2026 else (2 if c["last_season"] >= 2025 else 0)
            score = recency_bonus + overlap * 10
            if score > best_score:
                best_score = score
                best_c = c
        return best_c

    def _extract(hit: Optional[dict], pool: List[dict]) -> Tuple[Optional[float], Optional[int], str, str]:
        if not hit:
            return None, None, "Diğer", ""
        pos = hit.get("position_tr") or "Diğer"
        photo = hit.get("photo_url") or ""
        # 2026 kaydında fotoğraf yoksa aynı oyuncunun 2025 profil kaydından fotoğrafını al
        if not photo:
            for c in pool:
                if c.get("photo_url") and c["norm_name"] == hit["norm_name"]:
                    photo = c["photo_url"]
                    break
        return hit["mv"], hit["contract_year"], pos, photo

    if n_name in tm_by_name:
        pool = tm_by_name[n_name]
        hit = _pick_best(pool)
        if hit:
            return _extract(hit, pool)

    parts = n_name.split()
    if len(parts) >= 2:
        first_initial = parts[0][0]
        last_key = " ".join(parts[1:])
        candidates = tm_by_last.get(last_key, [])
        if not candidates and len(parts) >= 2:
            candidates = tm_by_last.get(parts[-1], [])

        initial_matches = [
            c for c in candidates
            if (c["norm_first"].startswith(first_initial) or c["norm_name"].startswith(first_initial))
        ]
        hit = _pick_best(initial_matches) or _pick_best(candidates)
        if hit:
            return _extract(hit, candidates)

    if len(parts) == 1:
        tok = parts[0]
        candidates = tm_by_last.get(tok, [])
        if not candidates:
            for k, rows in tm_by_name.items():
                if tok in k.split():
                    for r in rows:
                        if club_tokens & set(r["norm_club"].split()):
                            candidates.append(r)
        hit = _pick_best(candidates)
        if hit:
            return _extract(hit, candidates)

    return None, None, "Diğer", ""


def compute_realistic_ai_value_eur(df: pd.DataFrame) -> pd.Series:
    """
    Modern futbol transfer piyasasına uygun, üstel üretim + lig prestiji + yumuşak yaş
    eğrisine dayalı gerçekçi AI Tahmini Adil Değer (EUR) üretir.

    Örnek beklenen aralıklar:
      - Elit 20-26 yaş (Mbappé, Haaland, Yamal, Olise): €80M - €160M
      - Elit 27-32 yaş (Kane, Osimhen, Salah, Lautaro): €55M - €95M
      - Yükselen genç yıldız (Nico Paz, Šeško, Güler): €40M - €70M
      - Süper Lig / orta seviye lig üst düzey forvetler: €15M - €55M
    """
    npxg = pd.to_numeric(df["npxg_p90"], errors="coerce").fillna(0.25).clip(0.05, 0.95)
    g_minus_xg = pd.to_numeric(df["goals_minus_xg_p90"], errors="coerce").fillna(0.0).clip(-0.15, 0.35)
    xa = pd.to_numeric(df["xa_p90"], errors="coerce").fillna(0.12).clip(0.02, 0.60)
    prgp = pd.to_numeric(df["progressive_passes_p90"], errors="coerce").fillna(2.5).clip(0.5, 8.0)
    box = pd.to_numeric(df["touches_in_box_p90"], errors="coerce").fillna(4.0).clip(1.5, 11.5)
    speed = pd.to_numeric(df["speed_score"], errors="coerce").fillna(72.0).clip(50.0, 96.0)
    mins = pd.to_numeric(df["minutes_played"], errors="coerce").fillna(1500).clip(300, 3500)
    age = pd.to_numeric(df["age"], errors="coerce").fillna(25).clip(17, 39)
    league_coeff = pd.to_numeric(df["league_coefficient"], errors="coerce").fillna(0.82).clip(0.65, 1.00)

    # Hücum üretim endeksi (0.3 - 1.6 bandında; elit yıldızlar 1.1 - 1.55)
    prod_index = (
        npxg * 1.35
        + np.maximum(0.0, g_minus_xg) * 0.75
        + xa * 1.15
        + (prgp / 7.5) * 0.22
        + (box / 10.0) * 0.18
        + ((speed - 60.0) / 40.0).clip(0.0, 1.0) * 0.15
    )

    # Transfer piyasası üsteldir: elit üretim (prod_index > 1.0) katlanarak değerlenir
    base_value_m = 42.0 * (prod_index ** 1.85)

    # Gerçekçi yaş eğrisi (elit 31-32 yaş oyuncular 15M'ye çakılmaz; 34+ belirgin düşer)
    age_mult = np.where(
        age <= 21,
        1.38,
        np.where(
            age <= 25,
            1.28,
            np.where(
                age <= 28,
                1.10,
                np.where(
                    age <= 30,
                    0.92,
                    np.where(
                        age <= 32,
                        0.76,
                        np.where(age <= 34, 0.48, 0.28),
                    ),
                ),
            ),
        ),
    )

    # Dakika güvenilirlik çarpanı (düzenli oynayanlar tam değer alır)
    mins_mult = np.clip(0.75 + (mins / 2400.0) * 0.30, 0.75, 1.08)

    # Lig prestij çarpanı (PL 1.00 -> 1.00, Süper Lig 0.78 -> 0.65)
    league_mult = league_coeff ** 1.75

    est_m = (base_value_m * age_mult * mins_mult * league_mult).clip(3.0, 180.0)
    # 0.5M adımlarla yuvarla
    est_m_rounded = np.round(est_m * 2.0) / 2.0
    return (est_m_rounded * 1_000_000).astype(int)


def enrich_strikers_with_transfermarkt(
    df: pd.DataFrame,
    force_refresh_tm: bool = False,
) -> pd.DataFrame:
    """
    Forvet DataFrame'ine:
      - `tm_market_value_eur`: Gerçek Transfermarkt piyasa değeri (eşleşmezse NaN)
      - `market_value_eur`: Gerçekçi AI Tahmini Adil Değer (EUR)
    sütunlarını ekler/günceller.
    """
    result = df.copy()
    result["market_value_eur"] = compute_realistic_ai_value_eur(result)

    try:
        tm_df = _load_transfermarkt_players(force_refresh=force_refresh_tm)
    except Exception:
        if "tm_market_value_eur" not in result.columns:
            result["tm_market_value_eur"] = np.nan
        return result

    tm_by_name: Dict[str, List[dict]] = {}
    tm_by_last: Dict[str, List[dict]] = {}

    for row in tm_df.itertuples(index=False):
        contract_yr = None
        if pd.notna(row.contract_expiration_date):
            m = re.search(r"(20\d{2})", str(row.contract_expiration_date))
            if m:
                contract_yr = int(m.group(1))
        entry = {
            "norm_name": row.norm_name,
            "norm_first": row.norm_first,
            "norm_last": row.norm_last,
            "norm_club": row.norm_club,
            "last_season": float(row.last_season),
            "mv": float(row.market_value_in_eur),
            "contract_year": contract_yr,
            "position_tr": str(getattr(row, "position_tr", "Diğer") or "Diğer"),
            "photo_url": str(getattr(row, "photo_url", "") or ""),
        }
        tm_by_name.setdefault(row.norm_name, []).append(entry)
        if row.norm_last:
            tm_by_last.setdefault(row.norm_last, []).append(entry)

    tm_values: List[Optional[float]] = []
    updated_contracts: List[int] = []
    positions_tr: List[str] = []
    photo_urls: List[str] = []

    for _, r in result.iterrows():
        mv, c_yr, pos_tr, tm_photo = _match_single_player(str(r["name"]), str(r["club"]), tm_by_name, tm_by_last)
        tm_values.append(mv)
        existing_c = int(r.get("contract_end_year", 2028))
        updated_contracts.append(c_yr if (c_yr and c_yr >= 2026) else existing_c)
        positions_tr.append(pos_tr)

        # Resmi oyuncu fotoğrafı: öncelikle API-Football CDN (şeffaf PNG, 100% kapsam), yoksa Transfermarkt
        pid_str = str(r.get("player_id", ""))
        if pid_str.startswith("APIF_") and pid_str[5:].isdigit():
            photo_urls.append(f"https://media.api-sports.io/football/players/{pid_str[5:]}.png")
        else:
            photo_urls.append(tm_photo)

    result["tm_market_value_eur"] = tm_values
    result["contract_end_year"] = updated_contracts
    result["position_tr"] = positions_tr
    result["photo_url"] = photo_urls
    return result


if __name__ == "__main__":
    strikers_csv = PROJECT_ROOT / "data" / "raw" / "strikers.csv"
    df_in = pd.read_csv(strikers_csv)
    df_enriched = enrich_strikers_with_transfermarkt(df_in)
    df_enriched.to_csv(strikers_csv, index=False, encoding="utf-8-sig")
    matched_cnt = int(df_enriched["tm_market_value_eur"].notna().sum())
    print(f"Transfermarkt eşleşme: {matched_cnt}/{len(df_enriched)} oyuncu!")
    preview = df_enriched[["name", "age", "club", "tm_market_value_eur", "market_value_eur"]].head(12).copy()
    preview["TM (M€)"] = (preview["tm_market_value_eur"] / 1_000_000).round(1)
    preview["AI Tahmin (M€)"] = (preview["market_value_eur"] / 1_000_000).round(1)
    print(preview[["name", "age", "club", "TM (M€)", "AI Tahmin (M€)"]].to_string(index=False))
