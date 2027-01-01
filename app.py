"""
AI Striker Synergy & Scouting Engine — Profesyonel Karar Destek Arayüzü.

Çalıştırmak için:
    streamlit run app.py
"""

from __future__ import annotations

import html
import sys
import types
import unicodedata
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Dosyalar GitHub'a alt klasörsüz (düz) yüklendiyse `src.*` importlarının da çalışmasını sağla
_APP_DIR = Path(__file__).resolve().parent
if not (_APP_DIR / "src").is_dir() and (_APP_DIR / "data_loader.py").is_file():
    if str(_APP_DIR) not in sys.path:
        sys.path.insert(0, str(_APP_DIR))
    _src_pkg = types.ModuleType("src")
    _src_pkg.__path__ = [str(_APP_DIR)]
    sys.modules["src"] = _src_pkg

import src.data_loader as _dl
import src.fetch_live_api as _fla

# Düz klasör yüklemesinde `strikers.csv` ve `last_updated.json` kök dizindeyse otomatik bul
if not _dl.DEFAULT_STRIKERS_CSV.exists() and (_APP_DIR / "strikers.csv").exists():
    _dl.DEFAULT_STRIKERS_CSV = _APP_DIR / "strikers.csv"
    _fla.OUTPUT_CSV = _APP_DIR / "strikers.csv"
if not _fla.METADATA_JSON.exists() and (_APP_DIR / "last_updated.json").exists():
    _fla.METADATA_JSON = _APP_DIR / "last_updated.json"

from src.data_loader import DEFAULT_STRIKERS_CSV, load_data
from src.export_utils import build_executive_scout_brief_html, build_shortlist_csv_bytes
from src.fetch_live_api import (
    SUPPORTED_LEAGUES,
    fetch_live_two_season_data,
    get_last_update_metadata,
    load_api_key_from_env,
    save_api_key_to_env,
)
from src.report_generator import generate_scout_report
from src.risk_model import calculate_risk_scores
from src.scoring_engine import calculate_quality_scores
from src.synergy_engine import (
    KEY_PLAYER_PROFILES,
    calculate_synergy_and_final_scores,
    get_available_profiles,
)

# Sayfa yapılandırması
st.set_page_config(
    page_title="AI Striker Synergy & Scouting Engine",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Risk renk paleti (Futuristic Athletic Bento)
RISK_COLOR_MAP = {
    "Düşük": "#0A66FF",
    "Orta": "#7C65C2",
    "Yüksek": "#FF453A",
}

# Futuristic Athletic Dark Bento-Grid Theme
# Canvas: #0A0A0C | Cards: #141923 (24-28px radius) | Hairline: #2A2A2E | Cobalt: #0A66FF | Indigo/Violet: #5C4B99 / #7C65C2
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&family=Syne:wght@700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    font-variant-numeric: tabular-nums;
    color: #FFFFFF;
}

.stApp {
    background-color: #0A0A0C;
    color: #FFFFFF;
}

/* Sidebar — Obsidian Glass */
section[data-testid="stSidebar"] {
    background-color: #0F1116;
    border-right: 1px solid #2A2A2E;
}

section[data-testid="stSidebar"] * {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #FFFFFF;
}

.sb-brand {
    background: linear-gradient(145deg, #141923 0%, #101218 100%);
    border: 1px solid #2A2A2E;
    border-radius: 20px;
    padding: 16px 18px;
    margin-bottom: 14px;
}

.sb-eyebrow {
    font-size: 0.64rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #7C65C2 !important;
}

.sb-title {
    font-family: 'Syne', 'Space Grotesk', sans-serif !important;
    font-size: 1.32rem;
    font-weight: 800;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
    line-height: 1.15;
    margin-top: 4px;
}

.sb-meta {
    font-size: 0.70rem;
    color: #8E8E93 !important;
    margin-top: 6px;
}

/* Sidebar pill tabs */
section[data-testid="stSidebar"] .stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background-color: #141923;
    padding: 4px;
    border-radius: 999px;
    border: 1px solid #2A2A2E;
    margin-bottom: 14px;
}

section[data-testid="stSidebar"] .stTabs [data-baseweb="tab"] {
    flex: 1;
    justify-content: center;
    background-color: transparent;
    border-radius: 999px;
    padding: 7px 8px;
    font-size: 0.74rem;
    font-weight: 600;
    color: #8E8E93 !important;
    border: none !important;
}

section[data-testid="stSidebar"] .stTabs [aria-selected="true"] {
    background-color: #0A66FF !important;
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] .stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

section[data-testid="stSidebar"] label {
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #8E8E93 !important;
}

section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
.stApp input,
.stApp [data-baseweb="select"] > div {
    background-color: #141923 !important;
    border: 1px solid #2A2A2E !important;
    border-radius: 14px !important;
    color: #FFFFFF !important;
    font-size: 0.84rem !important;
}

/* Selectbox seçili değer metni ve açılır menü (popover) kontrast düzeltmesi */
[data-baseweb="select"] span,
[data-baseweb="select"] div,
[data-baseweb="select"] input,
[data-baseweb="select"] svg {
    color: #FFFFFF !important;
    fill: #8E8E93 !important;
}

[data-baseweb="popover"],
[data-baseweb="popover"] > div,
ul[role="listbox"],
div[role="listbox"] {
    background-color: #141923 !important;
    border: 1px solid #2A2A2E !important;
    border-radius: 14px !important;
    color: #FFFFFF !important;
}

li[role="option"],
div[role="option"] {
    background-color: #141923 !important;
    color: #FFFFFF !important;
}

li[role="option"]:hover,
div[role="option"]:hover,
li[role="option"][aria-selected="true"],
div[role="option"][aria-selected="true"] {
    background-color: #0A66FF !important;
    color: #FFFFFF !important;
}

/* Ana ekran etiketleri */
.stApp label {
    color: #8E8E93 !important;
    font-size: 0.74rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* Multiselect pills — Royal Indigo */
span[data-baseweb="tag"] {
    background-color: #5C4B99 !important;
    color: #FFFFFF !important;
    border-radius: 999px !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
}

span[data-baseweb="tag"] * {
    color: #FFFFFF !important;
}

/* Sidebar Selected Key Player Bento Card */
.kp-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(155deg, #171D2B 0%, #12151E 100%);
    border: 1px solid #2A2A2E;
    border-radius: 22px;
    padding: 16px 18px;
    margin: 12px 0 8px 0;
}

.kp-name {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 1.15rem;
    font-weight: 700;
    color: #FFFFFF !important;
    line-height: 1.2;
}

.kp-club {
    font-size: 0.74rem;
    color: #8E8E93 !important;
    margin-top: 3px;
}

.kp-role {
    display: inline-block;
    margin-top: 10px;
    padding: 4px 10px;
    background-color: rgba(124, 101, 194, 0.20);
    color: #C4B5FD !important;
    border: 1px solid rgba(124, 101, 194, 0.45);
    border-radius: 999px;
    font-size: 0.70rem;
    font-weight: 600;
}

.kp-metrics {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid #2A2A2E;
    text-align: center;
}

.kp-metrics span {
    display: block;
    font-size: 0.62rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8E8E93 !important;
}

.kp-metrics strong {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.88rem;
    color: #FFFFFF !important;
    font-weight: 700;
}

/* HERO BENTO CARD with Oversized Faint Watermark Typography */
.hero-banner {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, #141923 0%, #10131C 60%, #161526 100%);
    border: 1px solid #2A2A2E;
    border-radius: 28px;
    padding: 28px 32px;
    margin-bottom: 18px;
}

.hero-watermark {
    position: absolute;
    right: -10px;
    bottom: -24px;
    font-family: 'Syne', sans-serif;
    font-size: 6.5rem;
    font-weight: 800;
    letter-spacing: -0.04em;
    color: rgba(255, 255, 255, 0.035);
    pointer-events: none;
    user-select: none;
    white-space: nowrap;
}

.hero-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    position: relative;
    z-index: 1;
}

.hero-title {
    font-family: 'Syne', 'Space Grotesk', sans-serif;
    font-size: 1.90rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #FFFFFF;
    margin: 0;
    line-height: 1.1;
}

.hero-subtitle {
    position: relative;
    z-index: 1;
    color: #8E8E93;
    font-size: 0.92rem;
    margin-top: 8px;
    line-height: 1.55;
    max-width: 780px;
}

.pill-row {
    position: relative;
    z-index: 1;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 16px;
}

.pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    background-color: rgba(255, 255, 255, 0.06);
    color: #FFFFFF;
    border: 1px solid #2A2A2E;
}

.pill-green {
    background-color: #0A66FF;
    color: #FFFFFF;
    border-color: #0A66FF;
}

.pill-amber {
    background-color: rgba(124, 101, 194, 0.22);
    color: #D6CCFF;
    border-color: rgba(124, 101, 194, 0.45);
}

.pill-slate {
    background-color: rgba(20, 25, 35, 0.85);
    color: #8E8E93;
    border-color: #2A2A2E;
}

/* BENTO KPI GRID — Generously rounded 24px cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 20px;
}

.kpi-card {
    background: linear-gradient(160deg, #141923 0%, #101218 100%);
    border: 1px solid #2A2A2E;
    border-radius: 24px;
    padding: 20px 22px;
}

.kpi-card.green {
    background: linear-gradient(150deg, #151F33 0%, #141923 100%);
    border-color: rgba(10, 102, 255, 0.35);
}

.kpi-card.amber {
    background: linear-gradient(150deg, #1B182C 0%, #141923 100%);
    border-color: rgba(124, 101, 194, 0.38);
}

.kpi-label {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.10em;
    color: #8E8E93;
    margin-bottom: 8px;
}

.kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.62rem;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.1;
    letter-spacing: -0.02em;
}

.kpi-delta {
    font-size: 0.78rem;
    color: #7C65C2;
    margin-top: 8px;
    font-weight: 600;
}

.kpi-delta.muted {
    color: #8E8E93;
}

/* Section Headers — Wide Geometric Techno-Futuristic */
.section-header {
    font-family: 'Space Grotesk', 'Syne', sans-serif;
    font-size: 1.24rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    margin: 20px 0 12px 0;
    display: flex;
    align-items: center;
    gap: 10px;
}

/* Scout Rapor Bento Card */
.scout-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(160deg, #141923 0%, #101218 100%);
    border: 1px solid #2A2A2E;
    border-radius: 26px;
    padding: 24px 26px;
    line-height: 1.65;
    color: #E5E5EA;
    font-size: 0.92rem;
}

.scout-card h3 {
    font-family: 'Space Grotesk', sans-serif;
    margin-top: 0;
    color: #FFFFFF;
    font-size: 1.32rem;
    letter-spacing: -0.02em;
    border-bottom: 1px solid #2A2A2E;
    padding-bottom: 10px;
}

/* Horizontal Tick-Mark Progress Ruler */
.ruler-box {
    background-color: #0E1118;
    border: 1px solid #2A2A2E;
    border-radius: 18px;
    padding: 14px 16px;
    margin-top: 14px;
}

.ruler-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 8px;
}

.ruler-label {
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: #8E8E93;
}

.ruler-val {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: #FFFFFF;
}

.ruler-track {
    position: relative;
    height: 10px;
    background: repeating-linear-gradient(
        to right,
        #2A2A2E 0px,
        #2A2A2E 1px,
        transparent 1px,
        transparent 10px
    );
    background-color: #161B26;
    border-radius: 999px;
    overflow: hidden;
}

.ruler-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #0A66FF 0%, #7C65C2 100%);
}

/* Per-90 Bento Sub-Cards */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin-top: 12px;
}

.stat-tile {
    background-color: #141923;
    border: 1px solid #2A2A2E;
    border-radius: 18px;
    padding: 14px 10px;
    text-align: center;
}

.stat-tile-label {
    font-size: 0.64rem;
    font-weight: 700;
    color: #8E8E93;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.stat-tile-val {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.24rem;
    font-weight: 700;
    color: #FFFFFF;
    margin-top: 4px;
}

.stat-tile-val.green { color: #0A66FF; }
.stat-tile-val.amber { color: #7C65C2; }

/* Primary Pill-Shaped Action Buttons — Electric Cobalt Blue (#0A66FF) */
.stButton > button,
.stDownloadButton > button {
    background-color: #0A66FF !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    font-family: 'Space Grotesk', 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    padding: 0.55rem 1.25rem !important;
    transition: all 0.18s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #257BFF !important;
    box-shadow: 0 6px 20px rgba(10, 102, 255, 0.35);
}

/* Dark Glassmorphic Bento Table (beyaz st.dataframe yerine) */
.bento-table-wrap {
    background: rgba(20, 25, 35, 0.72);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid #2A2A2E;
    border-radius: 24px;
    padding: 8px 14px 12px 14px;
    overflow-x: auto;
    margin: 8px 0 18px 0;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.38);
}

.bento-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    color: #E5E5EA;
}

.bento-table thead th {
    text-align: left;
    font-size: 0.66rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #8E8E93;
    padding: 13px 10px 11px 10px;
    border-bottom: 1px solid #2A2A2E;
    white-space: nowrap;
}

.bento-table tbody td {
    padding: 12px 10px;
    border-bottom: 1px solid rgba(42, 42, 46, 0.65);
    vertical-align: middle;
    white-space: nowrap;
}

.bento-table tbody tr:last-child td {
    border-bottom: none;
}

.bento-table tbody tr {
    transition: background-color 0.15s ease;
}

.bento-table tbody tr:hover {
    background-color: rgba(10, 102, 255, 0.10);
}

.tbl-rank {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    color: #8E8E93;
}

.tbl-player-cell {
    display: flex;
    align-items: center;
    gap: 11px;
}

.avatar-sm {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    object-fit: cover;
    background-color: #1F2432;
    border: 1px solid #2A2A2E;
    flex-shrink: 0;
}

.avatar-md {
    width: 50px;
    height: 50px;
    border-radius: 50%;
    object-fit: cover;
    background-color: #1F2432;
    border: 2px solid #0A66FF;
    flex-shrink: 0;
}

.avatar-lg {
    width: 64px;
    height: 64px;
    border-radius: 50%;
    object-fit: cover;
    background-color: #1F2432;
    border: 2px solid #7C65C2;
    flex-shrink: 0;
}

.kp-head {
    display: flex;
    align-items: center;
    gap: 12px;
}

.scout-head {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 14px;
    padding-bottom: 12px;
    border-bottom: 1px solid #2A2A2E;
}

.tbl-player {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    color: #FFFFFF;
    font-size: 0.90rem;
}

.tbl-sub {
    display: block;
    font-family: 'Inter', sans-serif;
    font-weight: 400;
    font-size: 0.72rem;
    color: #8E8E93;
    margin-top: 1px;
}

.tbl-num {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    color: #FFFFFF;
}

.tbl-muted {
    color: #8E8E93;
}

.mini-bar-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 92px;
}

.mini-bar-track {
    flex: 1;
    height: 6px;
    background-color: #1F2432;
    border-radius: 999px;
    overflow: hidden;
}

.mini-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #5C4B99 0%, #7C65C2 100%);
}

.mini-bar-fill.cobalt {
    background: linear-gradient(90deg, #0A66FF 0%, #5C4B99 100%);
}

.final-badge {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(10, 102, 255, 0.18);
    border: 1px solid rgba(10, 102, 255, 0.45);
    color: #FFFFFF;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 0.82rem;
}

.risk-pill {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.70rem;
    font-weight: 600;
}

.risk-low { background: rgba(10, 102, 255, 0.18); color: #60A5FA; border: 1px solid rgba(10, 102, 255, 0.35); }
.risk-mid { background: rgba(124, 101, 194, 0.22); color: #C4B5FD; border: 1px solid rgba(124, 101, 194, 0.42); }
.risk-high { background: rgba(255, 69, 58, 0.18); color: #FCA5A5; border: 1px solid rgba(255, 69, 58, 0.40); }

@media (max-width: 900px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
    .stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 1.2rem !important;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
        padding-bottom: 2rem !important;
    }
    .hero-banner {
        border-radius: 20px;
        padding: 18px 16px;
        margin-bottom: 14px;
    }
    .hero-title {
        font-size: 1.32rem;
    }
    .hero-subtitle {
        font-size: 0.82rem;
    }
    .hero-watermark {
        font-size: 3.4rem;
        bottom: -10px;
        right: 4px;
    }
    .pill {
        font-size: 0.68rem;
        padding: 4px 10px;
    }
    .kpi-card {
        border-radius: 18px;
        padding: 14px 14px;
    }
    .kpi-label {
        font-size: 0.62rem;
    }
    .kpi-value {
        font-size: 1.22rem;
    }
    .kpi-delta {
        font-size: 0.70rem;
    }
    .section-header {
        font-size: 1.08rem;
        margin: 14px 0 8px 0;
    }
    .bento-table-wrap {
        border-radius: 18px;
        padding: 6px 10px 10px 10px;
        -webkit-overflow-scrolling: touch;
    }
    .bento-table {
        font-size: 0.76rem;
    }
    .bento-table thead th {
        padding: 10px 7px;
        font-size: 0.60rem;
    }
    .bento-table tbody td {
        padding: 9px 7px;
    }
    .avatar-sm {
        width: 30px;
        height: 30px;
    }
    .scout-card {
        border-radius: 20px;
        padding: 16px 16px;
        font-size: 0.85rem;
    }
    .avatar-lg {
        width: 52px;
        height: 52px;
    }
    .stat-tile {
        border-radius: 14px;
        padding: 10px 8px;
    }
    .stat-tile-val {
        font-size: 1.06rem;
    }
    .ruler-box {
        border-radius: 14px;
        padding: 12px 12px;
    }
}
</style>
"""

# Eski ve yeni Streamlit sürümleriyle tam uyumluluk yardımcıları
_CACHE_DECORATOR = st.cache_data if hasattr(st, "cache_data") else getattr(st, "cache")


def _clear_cache() -> None:
    if hasattr(st, "cache_data"):
        st.cache_data.clear()
    elif hasattr(st, "legacy_caching"):
        st.legacy_caching.clear_cache()


def _rerun() -> None:
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


def _render_html(markup: str, container=None) -> None:
    """Satır başı boşluklarını temizleyerek HTML'in Markdown kod bloğu olarak algılanmasını engeller."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    target = container if container is not None else st
    target.markdown(compact, unsafe_allow_html=True)


def _divider(container=None) -> None:
    target = container if container is not None else st
    target.markdown("---")


@_CACHE_DECORATOR(show_spinner=False)
def load_and_prepare_base_data(file_mtime: float) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Veriyi yükler, bireysel kalite ve risk skorlarını önbellekli olarak hesaplar.
    `file_mtime` parametresi sayesinde CSV güncellendiğinde önbellek otomatik yenilenir.
    """
    _ = file_mtime
    strikers_df, key_players_df, source_label = load_data(save_processed=True)
    strikers_df = calculate_quality_scores(strikers_df)
    strikers_df = calculate_risk_scores(strikers_df)
    return strikers_df, key_players_df, source_label


def build_quality_vs_synergy_chart(df: pd.DataFrame, top_n_names: list[str]) -> go.Figure:
    """Kalite Skoru vs. Çiftli Uyum Skoru koyu temalı etkileşimli dağılım haritası.
    Saf Python listeleri ile `go.Scatter` kullanır; böylece her Streamlit/Plotly sürümünde
    noktalar eksiksiz ve canlı olarak çizilir.
    """
    plot_df = df.copy()
    tm_col = "tm_market_value_eur" if "tm_market_value_eur" in plot_df.columns else "market_value_eur"
    price_m = (
        pd.to_numeric(plot_df[tm_col], errors="coerce")
        .fillna(pd.to_numeric(plot_df["market_value_eur"], errors="coerce"))
        .fillna(5_000_000)
        / 1_000_000.0
    ).round(1)
    plot_df["display_value_m"] = price_m.clip(lower=1.0)

    # Nokta boyutlarını dengeli 9px - 26px aralığına ölçekle
    max_p = max(float(plot_df["display_value_m"].max()), 1.0)
    plot_df["marker_px"] = 9.0 + (plot_df["display_value_m"] / max_p) ** 0.55 * 19.0

    fig = go.Figure()

    for risk_lvl in ["Düşük", "Orta", "Yüksek"]:
        sub = plot_df[plot_df["risk_level"] == risk_lvl]
        if sub.empty:
            continue

        x_vals = [float(v) for v in sub["quality_score"].tolist()]
        y_vals = [float(v) for v in sub["synergy_score"].tolist()]
        sizes = [float(v) for v in sub["marker_px"].tolist()]
        texts = [str(n) if n in top_n_names else "" for n in sub["name"].tolist()]
        hovers = [
            (
                f"<b>{r['name']}</b> ({int(r['age'])})<br>"
                f"{r['club']} · {r['league']}<br>"
                f"Rol: {r.get('striker_archetype', '-')}<br>"
                f"Transfermarkt: €{float(r['display_value_m']):.1f}M<br>"
                f"Kalite: {float(r['quality_score']):.1f} · Uyum: {float(r['synergy_score']):.1f}<br>"
                f"<b>Final Skor: {float(r['final_score']):.1f}</b> · Risk: {r['risk_level']}"
            )
            for _, r in sub.iterrows()
        ]

        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="markers+text",
                name=f"Risk: {risk_lvl}",
                text=texts,
                textposition="top center",
                textfont=dict(size=11, color="#FFFFFF"),
                hovertext=hovers,
                hoverinfo="text",
                marker=dict(
                    size=sizes,
                    color=RISK_COLOR_MAP.get(risk_lvl, "#0A66FF"),
                    opacity=0.88,
                    line=dict(width=1.2, color="#0A0A0C"),
                ),
            )
        )

    med_q = float(plot_df["quality_score"].median())
    med_s = float(plot_df["synergy_score"].median())
    fig.add_vline(x=med_q, line_dash="dot", line_color="#2A2A2E")
    fig.add_hline(y=med_s, line_dash="dot", line_color="#2A2A2E")

    fig.add_annotation(
        x=min(99.0, float(plot_df["quality_score"].max()) + 1.0),
        y=min(100.0, float(plot_df["synergy_score"].max()) + 1.5),
        text="▲ İdeal Hedef Bölgesi",
        showarrow=False,
        font=dict(size=12, color="#7C65C2"),
        xanchor="right",
    )

    fig.update_layout(
        paper_bgcolor="#141923",
        plot_bgcolor="#0E1118",
        font=dict(color="#FFFFFF", family="Inter, sans-serif"),
        height=460,
        margin=dict(l=24, r=24, t=36, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            title="Bireysel Kalite Skoru (0-100)",
            range=[max(15.0, float(plot_df["quality_score"].min()) - 5.0), 103.0],
            gridcolor="#222631",
            zeroline=False,
        ),
        yaxis=dict(
            title="Çiftli Uyum Skoru (0-100)",
            range=[max(15.0, float(plot_df["synergy_score"].min()) - 5.0), 104.0],
            gridcolor="#222631",
            zeroline=False,
        ),
    )
    return fig


def build_player_radar_chart(player: pd.Series) -> go.Figure:
    """Seçilen forvetin 5 temel boyutunu gösteren koyu temalı radar grafiği."""
    categories = [
        "Bitiricilik",
        "Bağlantı",
        "Fizik & Pres",
        "Bireysel Kalite",
        "Çiftli Uyum",
    ]
    values = [
        float(player["finishing_score"]),
        float(player["linkup_score"]),
        float(player["physical_score"]),
        float(player["quality_score"]),
        float(player["synergy_score"]),
    ]
    categories_closed = categories + [categories[0]]
    values_closed = values + [values[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(124, 101, 194, 0.28)",
            line=dict(color="#7C65C2", width=2.6),
            marker=dict(size=6, color="#0A66FF"),
            name=str(player["name"]),
        )
    )
    fig.update_layout(
        paper_bgcolor="#141923",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(color="#FFFFFF", family="Inter, sans-serif"),
        polar=dict(
            bgcolor="#0E1118",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=9, color="#8E8E93"),
                gridcolor="#2A2A2E",
                linecolor="#2A2A2E",
            ),
            angularaxis=dict(
                tickfont=dict(size=11, color="#FFFFFF"),
                gridcolor="#2A2A2E",
                linecolor="#2A2A2E",
            ),
        ),
        showlegend=False,
        height=310,
        margin=dict(l=42, r=42, t=26, b=26),
    )
    return fig


def build_comparison_radar_chart(compare_df: pd.DataFrame) -> go.Figure:
    """Seçilen 2-4 forvet adayını aynı 5 boyutlu radar grafiği üzerinde yan yana kıyaslar."""
    categories = [
        "Bitiricilik",
        "Bağlantı",
        "Fizik & Pres",
        "Bireysel Kalite",
        "Çiftli Uyum",
    ]
    categories_closed = categories + [categories[0]]

    # Futuristic Athletic Bento paleti (Cobalt + Royal Indigo/Violet + Ice White + Coral)
    palette = [
        ("#0A66FF", "rgba(10, 102, 255, 0.18)"),
        ("#7C65C2", "rgba(124, 101, 194, 0.20)"),
        ("#E5E5EA", "rgba(229, 229, 234, 0.10)"),
        ("#FF453A", "rgba(255, 69, 58, 0.14)"),
    ]

    fig = go.Figure()
    for idx, (_, row) in enumerate(compare_df.iterrows()):
        stroke, fill = palette[idx % len(palette)]
        vals = [
            float(row["finishing_score"]),
            float(row["linkup_score"]),
            float(row["physical_score"]),
            float(row["quality_score"]),
            float(row["synergy_score"]),
        ]
        vals_closed = vals + [vals[0]]
        fig.add_trace(
            go.Scatterpolar(
                r=vals_closed,
                theta=categories_closed,
                fill="toself",
                fillcolor=fill,
                line=dict(color=stroke, width=2.4),
                marker=dict(size=5, color=stroke),
                name=f"{row['name']} ({row['club']})",
            )
        )

    fig.update_layout(
        paper_bgcolor="#141923",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(color="#FFFFFF", family="Inter, sans-serif"),
        polar=dict(
            bgcolor="#0E1118",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=9, color="#8E8E93"),
                gridcolor="#2A2A2E",
                linecolor="#2A2A2E",
            ),
            angularaxis=dict(
                tickfont=dict(size=11, color="#FFFFFF"),
                gridcolor="#2A2A2E",
                linecolor="#2A2A2E",
            ),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="center", x=0.5),
        height=390,
        margin=dict(l=40, r=40, t=42, b=24),
    )
    return fig


def _infer_key_player_profile(player_row: pd.Series) -> str:
    """Gerçek veri setinden seçilen bir kilit oyuncunun istatistiklerine göre taktik profilini tahmin eder."""
    npxg = float(player_row.get("npxg_p90", 0.0))
    xa = float(player_row.get("xa_p90", 0.0))
    prgp = float(player_row.get("progressive_passes_p90", 0.0))
    kp = float(player_row.get("key_passes_p90", 0.0))
    box = float(player_row.get("touches_in_box_p90", 0.0))

    if prgp >= 4.5 and (kp >= 1.5 or xa >= 0.22):
        if npxg >= 0.43 and box >= 7.2:
            return "İçe Kat Eden Skorer Kanat"
        return "Ara Pası Atan 10 Numara"
    if npxg >= 0.32 or box >= 5.5:
        return "İçe Kat Eden Skorer Kanat"
    return "Çizgiye İnen & Orta Kesen Kanat"


def _fold_tr(text: object) -> str:
    """Türkçe harf ve aksanları normalize eder ('cengiz under' == 'C. Ünder', 'sesko' == 'Šeško')."""
    s = str(text or "").strip()
    s = (
        s.replace("İ", "i").replace("I", "i").replace("ı", "i")
        .replace("Ş", "s").replace("ş", "s")
        .replace("Ğ", "g").replace("ğ", "g")
        .replace("Ü", "u").replace("ü", "u")
        .replace("Ö", "o").replace("ö", "o")
        .replace("Ç", "c").replace("ç", "c")
    )
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()


def _matches_search(df: pd.DataFrame, query: str) -> pd.Series:
    """'Nico Paz' veya 'cengiz under' yazıldığında 'N. Paz' / 'C. Ünder' ile eşleşen akıllı arama."""
    q = _fold_tr(query)
    if not q:
        return pd.Series(True, index=df.index)
    name_low = df["name"].map(_fold_tr)
    club_low = df["club"].map(_fold_tr)
    direct = name_low.str.contains(q, regex=False, na=False) | club_low.str.contains(q, regex=False, na=False)
    if direct.any():
        return direct
    tokens = [t for t in q.split() if len(t) >= 2]
    if not tokens:
        return direct
    last_tok = tokens[-1]
    return name_low.str.contains(last_tok, regex=False, na=False) | club_low.str.contains(last_tok, regex=False, na=False)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    csv_mtime = DEFAULT_STRIKERS_CSV.stat().st_mtime if DEFAULT_STRIKERS_CSV.exists() else 0.0
    strikers_base, key_players_df, source_label = load_and_prepare_base_data(csv_mtime)

    # --- SOL PANEL (SEKMELİ PROFESYONEL KONTROL PANELİ) ---
    meta = get_last_update_metadata()
    if meta:
        seasons_str = " · ".join(meta.get("seasons", []))
        meta_line = f"{meta.get('source', source_label)} | {seasons_str} ({meta.get('updated_at', '-')})"
    else:
        meta_line = source_label

    st.sidebar.markdown(
        f"""
        <div class="sb-brand">
            <div class="sb-eyebrow">Scouting Kontrol Paneli</div>
            <div class="sb-title">Striker Synergy</div>
            <div class="sb-meta">{html.escape(meta_line)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_partner, tab_filters, tab_live = st.sidebar.tabs(["Kilit Oyuncu", "Filtreler", "Canlı Veri"])

    profiles = get_available_profiles()
    selected_kp_name = None
    selected_kp_club = None
    exclude_player_name = None

    # --- SEKME 1: KİLİT OYUNCU ---
    with tab_partner:
        partner_mode = st.radio(
            "Seçim Yöntemi",
            options=["Gerçek Oyuncu Seç", "Taktik Profil Seç"],
            index=0,
        )

        if partner_mode == "Gerçek Oyuncu Seç":
            kp_search = st.text_input(
                "Kilit Oyuncu Ara",
                value="",
                placeholder="Örn: Nico Paz, Arda Güler, Kerem...",
            ).strip()

            kp_candidates = strikers_base
            if kp_search:
                matched_kps = strikers_base[_matches_search(strikers_base, kp_search)]
                if not matched_kps.empty:
                    kp_candidates = matched_kps
                else:
                    st.warning(f"'{kp_search}' bulunamadı; tüm liste gösteriliyor.")

            real_options = sorted(
                [f"{r['name']} ({r['club']})" for _, r in kp_candidates.iterrows()]
            )
            default_idx = 0
            if not kp_search:
                default_idx = next(
                    (i for i, lbl in enumerate(real_options) if "N. Paz" in lbl or "A. Güler" in lbl),
                    0,
                )

            chosen_real_label = st.selectbox(
                "Seçilen Kilit Oyuncu",
                options=real_options,
                index=default_idx,
            )
            chosen_real_name = chosen_real_label.rsplit(" (", 1)[0]
            kp_real_row = strikers_base[strikers_base["name"] == chosen_real_name].iloc[0]

            selected_profile = _infer_key_player_profile(kp_real_row)
            selected_kp_name = chosen_real_name
            selected_kp_club = str(kp_real_row["club"])
            exclude_player_name = chosen_real_name

            if st.checkbox("Atanan profili manuel değiştir", value=False):
                selected_profile = st.selectbox(
                    "Manuel Taktik Profil",
                    options=profiles,
                    index=profiles.index(selected_profile),
                )

            kp_photo = str(kp_real_row.get("photo_url", "") or "")
            kp_img_html = (
                f'<img src="{html.escape(kp_photo)}" class="avatar-md" onerror="this.style.display=\'none\'">'
                if kp_photo
                else ""
            )
            _render_html(
                f"""
                <div class="kp-card">
                    <div class="kp-head">
                        {kp_img_html}
                        <div>
                            <div class="kp-name">{html.escape(chosen_real_name)}</div>
                            <div class="kp-club">{html.escape(selected_kp_club)} · {html.escape(str(kp_real_row['league']))}</div>
                        </div>
                    </div>
                    <div class="kp-role">{html.escape(selected_profile)}</div>
                    <div class="kp-metrics">
                        <div><span>npxG/90</span><strong>{kp_real_row['npxg_p90']:.2f}</strong></div>
                        <div><span>xA/90</span><strong>{kp_real_row['xa_p90']:.2f}</strong></div>
                        <div><span>PrgP/90</span><strong>{kp_real_row['progressive_passes_p90']:.1f}</strong></div>
                    </div>
                </div>
                """,
                container=st,
            )
        else:
            selected_profile = st.selectbox(
                "Kilit Oyuncu Profili",
                options=profiles,
                index=0,
            )
            matching_kps = key_players_df[key_players_df["profile"] == selected_profile]
            if not matching_kps.empty:
                kp_options = ["Genel Profil (Oyuncu Seçmeden)"] + matching_kps["name"].tolist()
                chosen_kp = st.selectbox(
                    "Referans Profil Örneği",
                    options=kp_options,
                    index=1 if len(kp_options) > 1 else 0,
                )
                if chosen_kp != "Genel Profil (Oyuncu Seçmeden)":
                    selected_kp_name = chosen_kp
                    kp_row = matching_kps[matching_kps["name"] == chosen_kp].iloc[0]
                    st.markdown(
                        f"""
                        <div class="kp-card">
                            <div class="kp-name">{html.escape(str(kp_row['name']))}</div>
                            <div class="kp-club">{html.escape(str(kp_row['position']))}</div>
                            <div style="font-size:0.78rem; color:#52514c; margin-top:8px; line-height:1.45;">
                                {html.escape(str(kp_row['tactical_note']))}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # --- SEKME 2: ADAY FİLTRELERİ ---
    with tab_filters:
        search_query = st.text_input(
            "Aday Havuzunda Ara",
            value="",
            placeholder="Oyuncu veya kulüp adı...",
        ).strip()

        available_positions = [
            p for p in ["Santrfor", "Kanat", "10 Numara / Orta Saha", "Diğer"]
            if "position_tr" in strikers_base.columns and p in strikers_base["position_tr"].values
        ]
        if available_positions:
            default_pos = ["Santrfor"] if "Santrfor" in available_positions else available_positions
            selected_positions = st.multiselect(
                "Aday Pozisyonu (Varsayılan: Sadece Santrfor)",
                options=available_positions,
                default=default_pos,
                help="Sadece gerçek 9 numaraları önermek için 'Santrfor' seçili gelir; isterseniz kanat veya 10 numaraları da ekleyebilirsiniz.",
            )
        else:
            selected_positions = []

        available_leagues = sorted(strikers_base["league"].dropna().unique().tolist())
        selected_leagues = st.multiselect(
            "Ligler",
            options=available_leagues,
            default=available_leagues,
        )

        max_age = st.slider("Maksimum Yaş", min_value=18, max_value=40, value=40, step=1)
        min_minutes = st.slider(
            "Minimum Oynanan Dakika",
            min_value=90,
            max_value=2500,
            value=600,
            step=90,
            help="Düşük dakikalı (ör. 170 dk) şans/örneklem sapmalarını önlemek için varsayılan 600 dk (~7 maç) ayarlıdır.",
        )

        allowed_risks = st.multiselect(
            "Risk Seviyesi",
            options=["Düşük", "Orta", "Yüksek"],
            default=["Düşük", "Orta", "Yüksek"],
        )

        only_with_tm = st.checkbox(
            "Sadece Transfermarkt Değeri Olanları Göster",
            value=True,
            help="Transfermarkt piyasa değeri bulunmayan (—) oyuncuları listeden eler.",
        )

        apply_budget_filter = st.checkbox(
            "Bütçe Filtresi Uygula",
            value=False,
            help="Kapalıyken fiyat yüzünden hiçbir oyuncu elenmez.",
        )
        max_budget_eur = float("inf")
        if apply_budget_filter:
            max_budget_m = st.number_input(
                "Maksimum Bütçe (Milyon EUR)",
                min_value=1.0,
                max_value=250.0,
                value=30.0,
                step=1.0,
            )
            max_budget_eur = max_budget_m * 1_000_000

    # --- SEKME 3: CANLI VERİ GÜNCELLEME ---
    with tab_live:
        saved_key, saved_rapid = load_api_key_from_env()
        if saved_key:
            masked = f"{'*' * max(4, len(saved_key) - 4)}{saved_key[-4:]}"
            st.success(f"API Anahtarı kayıtlı ({masked})")
            change_key = st.checkbox("API anahtarını değiştir", value=False)
        else:
            change_key = True

        if change_key:
            api_key_input = st.text_input(
                "API-Football Anahtarı",
                value=saved_key,
                type="password",
                help="Bir kez girmeniz yeterlidir; yerel .env dosyasına kaydedilir.",
            )
            use_rapidapi = st.checkbox(
                "RapidAPI üzerinden bağlan",
                value=saved_rapid,
            )
        else:
            api_key_input = saved_key
            use_rapidapi = saved_rapid

        scan_mode = st.radio(
            "Tarama Modu",
            options=["Hızlı (~30 oyuncu/lig)", "Tam Lig Taraması (Tüm hücumcular)"],
            index=1,
        )
        fetch_leagues = st.multiselect(
            "Güncellenecek Ligler",
            options=list(SUPPORTED_LEAGUES.keys()),
            default=["Süper Lig", "Premier League", "Serie A"],
        )
        merge_existing = st.checkbox(
            "Mevcut havuzun üzerine ekle",
            value=True,
        )
        if st.button("Canlı Verileri Güncelle"):
            if not api_key_input.strip():
                st.error("Lütfen önce geçerli bir API-Football anahtarı girin.")
            elif not fetch_leagues:
                st.error("Lütfen en az bir lig seçin.")
            else:
                save_api_key_to_env(api_key_input, use_rapidapi=use_rapidapi)
                status_text = st.empty()
                progress_bar = st.progress(0)
                try:
                    def _on_progress(pct: float, msg: str) -> None:
                        progress_bar.progress(int(min(max(pct, 0.0), 1.0) * 100))
                        status_text.caption(msg)

                    _, new_meta = fetch_live_two_season_data(
                        api_key=api_key_input,
                        leagues=fetch_leagues,
                        use_rapidapi=use_rapidapi,
                        full_league_scan=(scan_mode != "Hızlı (~30 oyuncu/lig)"),
                        merge_with_existing=merge_existing,
                        progress_callback=_on_progress,
                    )
                    progress_bar.empty()
                    status_text.empty()
                    _clear_cache()
                    st.success(
                        f"Güncellendi: {new_meta['player_count']} oyuncu ({', '.join(new_meta['seasons'])})."
                    )
                    _rerun()
                except Exception as exc:
                    progress_bar.empty()
                    status_text.empty()
                    st.error(f"Güncelleme başarısız: {exc}")

    # --- SKORLAMA & FİLTRELEME ---
    scored_all = calculate_synergy_and_final_scores(strikers_base, selected_profile)
    effective_price = (
        scored_all["tm_market_value_eur"].fillna(scored_all["market_value_eur"])
        if "tm_market_value_eur" in scored_all.columns
        else scored_all["market_value_eur"]
    )
    filtered_df = scored_all[
        (effective_price <= max_budget_eur)
        & (scored_all["age"] <= max_age)
        & (scored_all["minutes_played"] >= min_minutes)
        & (scored_all["league"].isin(selected_leagues))
        & (scored_all["risk_level"].isin(allowed_risks))
    ].reset_index(drop=True)

    if selected_positions and "position_tr" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["position_tr"].isin(selected_positions)].reset_index(drop=True)

    if only_with_tm and "tm_market_value_eur" in filtered_df.columns:
        tm_vals = pd.to_numeric(filtered_df["tm_market_value_eur"], errors="coerce")
        filtered_df = filtered_df[tm_vals.notna() & (tm_vals > 0)].reset_index(drop=True)

    if exclude_player_name:
        filtered_df = filtered_df[filtered_df["name"] != exclude_player_name].reset_index(drop=True)

    if search_query:
        filtered_df = filtered_df[_matches_search(filtered_df, search_query)].reset_index(drop=True)

    # --- HERO BANNER ---
    profile_info = KEY_PLAYER_PROFILES[selected_profile]
    partner_badge = (
        f"🤝 Kilit Oyuncu: {html.escape(selected_kp_name)}"
        + (f" ({html.escape(selected_kp_club)})" if selected_kp_club else "")
        if selected_kp_name
        else f"🎯 Profil: {html.escape(selected_profile)}"
    )

    watermark_text = (selected_kp_name or "SYNERGY").split()[-1].upper()
    _render_html(
        f"""
        <div class="hero-banner">
            <div class="hero-watermark">{html.escape(watermark_text)}</div>
            <div class="hero-top">
                <h1 class="hero-title">STRIKER SYNERGY ENGINE</h1>
                <span class="pill pill-green">● CANLI SCOUTING</span>
            </div>
            <div class="hero-subtitle">{html.escape(profile_info['short_desc'])}</div>
            <div class="pill-row">
                <span class="pill">{partner_badge}</span>
                <span class="pill pill-amber">ROL: {html.escape(selected_profile.upper())}</span>
                <span class="pill pill-slate">KALİTE × 0.45 + UYUM × 0.55</span>
                <span class="pill pill-slate">TRANSFERMARKT KASIM 2026</span>
            </div>
        </div>
        """
    )

    if filtered_df.empty:
        st.warning(
            "Seçtiğiniz filtrelere uyan forvet adayı bulunamadı. "
            "Lütfen sol paneldeki arama veya lig/yaş filtrelerini esnetin."
        )
        return

    # --- ÜST KPI KARTLARI (Özel HTML 4'lü ızgara) ---
    top_player = filtered_df.iloc[0]
    low_risk_count = int((filtered_df["risk_level"] == "Düşük").sum())
    avg_synergy = float(filtered_df["synergy_score"].mean())
    top_tm = top_player.get("tm_market_value_eur")
    top_price_lbl = (
        f"TM: €{float(top_tm) / 1_000_000:.1f}M"
        if pd.notna(top_tm) and float(top_tm) > 0
        else f"AI: €{float(top_player['market_value_eur']) / 1_000_000:.1f}M"
    )

    _render_html(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card neutral">
                <div class="kpi-label">Taranan Aday Havuzu</div>
                <div class="kpi-value">{len(filtered_df)} Oyuncu</div>
                <div class="kpi-delta muted">{len(selected_leagues)} aktif lig taranıyor</div>
            </div>
            <div class="kpi-card green">
                <div class="kpi-label">1. Sıra Uyumlu Hedef</div>
                <div class="kpi-value">{html.escape(str(top_player['name']))}</div>
                <div class="kpi-delta">Final: {top_player['final_score']:.1f} · {html.escape(str(top_player['club']))} ({top_price_lbl})</div>
            </div>
            <div class="kpi-card green">
                <div class="kpi-label">Ortalama Çiftli Uyum</div>
                <div class="kpi-value">{avg_synergy:.1f} / 100</div>
                <div class="kpi-delta muted">En yüksek uyum: {filtered_df['synergy_score'].max():.1f}</div>
            </div>
            <div class="kpi-card amber">
                <div class="kpi-label">Düşük Riskli Aday</div>
                <div class="kpi-value">{low_risk_count} / {len(filtered_df)}</div>
                <div class="kpi-delta muted">%{round(low_risk_count / len(filtered_df) * 100)} sağlıklı profil</div>
            </div>
        </div>
        """
    )

    # --- EN UYUMLU FORVET ADAYLARI TABLOSU ---
    st.markdown('<div class="section-header">🏆 En Uyumlu Forvet Adayları</div>', unsafe_allow_html=True)

    ctrl1, ctrl2 = st.columns([2.2, 1.0])
    with ctrl1:
        sort_choice = st.selectbox(
            "Sıralama Kriteri",
            options=[
                "Final Skor (Yüksek → Düşük)",
                "Çiftli Uyum (Yüksek → Düşük)",
                "Kalite Skoru (Yüksek → Düşük)",
                "Transfermarkt (Düşük → Yüksek)",
                "Transfermarkt (Yüksek → Düşük)",
                "AI Tahmin (Düşük → Yüksek)",
                "AI Tahmin (Yüksek → Düşük)",
                "Yaş (Genç → Yaşlı)",
            ],
            index=0,
        )
    with ctrl2:
        display_limit = st.selectbox(
            "Gösterilecek Aday Sayısı",
            options=["Top 5", "Top 10", "Top 25", "Top 50", "Tümü"],
            index=1,
        )

    tm_col = "tm_market_value_eur" if "tm_market_value_eur" in filtered_df.columns else "market_value_eur"
    # Sıralama öncesi sayısal tip garantisi
    for _num_c in ["final_score", "synergy_score", "quality_score", "market_value_eur", "age", tm_col]:
        if _num_c in filtered_df.columns:
            filtered_df[_num_c] = pd.to_numeric(filtered_df[_num_c], errors="coerce")

    sort_map = {
        "Final Skor (Yüksek → Düşük)": ("final_score", False),
        "Çiftli Uyum (Yüksek → Düşük)": ("synergy_score", False),
        "Kalite Skoru (Yüksek → Düşük)": ("quality_score", False),
        "Transfermarkt (Düşük → Yüksek)": (tm_col, True),
        "Transfermarkt (Yüksek → Düşük)": (tm_col, False),
        "AI Tahmin (Düşük → Yüksek)": ("market_value_eur", True),
        "AI Tahmin (Yüksek → Düşük)": ("market_value_eur", False),
        "Yaş (Genç → Yaşlı)": ("age", True),
    }
    sort_col, sort_asc = sort_map[sort_choice]
    sorted_filtered_df = filtered_df.sort_values(
        by=[sort_col, "final_score"], ascending=[sort_asc, False], na_position="last"
    ).reset_index(drop=True)

    limit_map = {"Top 5": 5, "Top 10": 10, "Top 25": 25, "Top 50": 50, "Tümü": len(sorted_filtered_df)}
    n_rows = min(limit_map[display_limit], len(sorted_filtered_df))
    top_df = sorted_filtered_df.head(n_rows).copy()
    top5_names = filtered_df.head(5)["name"].tolist()

    st.caption(
        "ℹ️ Sıralamak için yukarıdaki 'Sıralama Kriteri' menüsünü kullanın · Transfermarkt: Kasım 2026 güncel değer · AI Tahmin: Performans + yaş + lig adil değer tahmini."
    )

    # Koyu glassmorphic bento tablo (blur efektli)
    def _fmt_price(val: object) -> str:
        if pd.isna(val) or float(val) <= 0:
            return "—"
        v = float(val)
        if v >= 1_000_000:
            return f"€{v / 1_000_000:.1f}M"
        return f"€{int(round(v / 1_000))}K"

    rows_html = []
    for rank, (_, r) in enumerate(top_df.iterrows(), start=1):
        tm_str = _fmt_price(r.get("tm_market_value_eur"))
        ai_str = _fmt_price(r.get("market_value_eur"))
        q_sc = float(r["quality_score"])
        s_sc = float(r["synergy_score"])
        f_sc = float(r["final_score"])
        risk_lbl = str(r["risk_level"])
        risk_cls = "risk-low" if risk_lbl == "Düşük" else ("risk-mid" if risk_lbl == "Orta" else "risk-high")

        p_photo = str(r.get("photo_url", "") or "")
        p_img = (
            f'<img src="{html.escape(p_photo)}" class="avatar-sm" onerror="this.style.display=\'none\'">'
            if p_photo
            else ""
        )
        rows_html.append(
            f"""
            <tr>
                <td class="tbl-rank">{rank:02d}</td>
                <td>
                    <div class="tbl-player-cell">
                        {p_img}
                        <div>
                            <span class="tbl-player">{html.escape(str(r['name']))}</span>
                            <span class="tbl-sub">{html.escape(str(r['club']))} · {html.escape(str(r['league']))}</span>
                        </div>
                    </div>
                </td>
                <td class="tbl-num">{int(r['age'])}</td>
                <td class="tbl-muted">{html.escape(str(r['striker_archetype']))}</td>
                <td class="tbl-num">{tm_str}</td>
                <td class="tbl-muted">{ai_str}</td>
                <td>
                    <div class="mini-bar-wrap">
                        <span class="tbl-num">{q_sc:.1f}</span>
                        <div class="mini-bar-track"><div class="mini-bar-fill cobalt" style="width:{min(100, q_sc):.1f}%;"></div></div>
                    </div>
                </td>
                <td>
                    <div class="mini-bar-wrap">
                        <span class="tbl-num">{s_sc:.1f}</span>
                        <div class="mini-bar-track"><div class="mini-bar-fill" style="width:{min(100, s_sc):.1f}%;"></div></div>
                    </div>
                </td>
                <td><span class="final-badge">{f_sc:.1f}</span></td>
                <td><span class="risk-pill {risk_cls}">{html.escape(risk_lbl)}</span></td>
            </tr>
            """
        )

    _render_html(
        f"""
        <div class="bento-table-wrap">
            <table class="bento-table">
                <thead>
                    <tr>
                        <th>#</th>
                        <th>Oyuncu / Kulüp</th>
                        <th>Yaş</th>
                        <th>Rol</th>
                        <th>Transfermarkt</th>
                        <th>AI Tahmin</th>
                        <th>Kalite</th>
                        <th>Çiftli Uyum</th>
                        <th>Final</th>
                        <th>Risk</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(rows_html)}
                </tbody>
            </table>
        </div>
        """
    )

    # --- KALİTE VS. UYUM KARŞILAŞTIRMA GRAFİĞİ ---
    st.markdown('<div class="section-header">📊 Bireysel Kalite vs. Çiftli Uyum Haritası</div>', unsafe_allow_html=True)
    scatter_fig = build_quality_vs_synergy_chart(filtered_df, top5_names)
    st.plotly_chart(scatter_fig, use_container_width=True, config={"displayModeBar": False})

    # --- SEÇİLEN OYUNCU İÇİN OTOMATİK SCOUT ÖZETİ KARTI ---
    st.markdown('<div class="section-header">📝 Otomatik Scout Özeti &amp; Performans Profili</div>', unsafe_allow_html=True)

    candidate_names = sorted_filtered_df["name"].tolist()
    selected_player_name = st.selectbox(
        "Detaylı scout raporu için aday seçin:",
        options=candidate_names,
        index=0,
    )
    selected_player = sorted_filtered_df[sorted_filtered_df["name"] == selected_player_name].iloc[0]

    left_col, right_col = st.columns([1.3, 1.0])

    with left_col:
        report_md = generate_scout_report(
            player=selected_player,
            key_player_profile=selected_profile,
            key_player_name=selected_kp_name,
        )
        sel_photo = str(selected_player.get("photo_url", "") or "")
        sel_img_html = (
            f'<img src="{html.escape(sel_photo)}" class="avatar-lg" onerror="this.style.display=\'none\'">'
            if sel_photo
            else ""
        )
        sel_pos = str(selected_player.get("position_tr", "Santrfor") or "Santrfor")
        header_block = (
            f'<div class="scout-head">{sel_img_html}'
            f'<div><div class="tbl-player" style="font-size:1.25rem;">{html.escape(str(selected_player["name"]))}</div>'
            f'<div class="tbl-sub" style="font-size:0.82rem;">{html.escape(str(selected_player["club"]))} · {html.escape(str(selected_player["league"]))} · {html.escape(sel_pos)}</div>'
            f'</div></div>'
        )
        st.markdown(f'<div class="scout-card">{header_block}\n\n{report_md}\n\n</div>', unsafe_allow_html=True)

    with right_col:
        radar_fig = build_player_radar_chart(selected_player)
        st.plotly_chart(radar_fig, use_container_width=True, config={"displayModeBar": False})

        # Yatay tick-mark ilerleme cetveli (Final Skor + Çiftli Uyum)
        final_pct = min(100.0, max(0.0, float(selected_player["final_score"])))
        synergy_pct = min(100.0, max(0.0, float(selected_player["synergy_score"])))
        _render_html(
            f"""
            <div class="ruler-box">
                <div class="ruler-top">
                    <span class="ruler-label">FINAL SYNERGY INDEX</span>
                    <span class="ruler-val">{final_pct:.1f} / 100</span>
                </div>
                <div class="ruler-track">
                    <div class="ruler-fill" style="width: {final_pct:.1f}%;"></div>
                </div>
                <div class="ruler-top" style="margin-top: 10px;">
                    <span class="ruler-label">TACTICAL FIT RULER</span>
                    <span class="ruler-val">{synergy_pct:.1f} / 100</span>
                </div>
                <div class="ruler-track">
                    <div class="ruler-fill" style="width: {synergy_pct:.1f}%;"></div>
                </div>
            </div>
            <div class="stat-grid">
                <div class="stat-tile">
                    <div class="stat-tile-label">npxG / 90</div>
                    <div class="stat-tile-val green">{selected_player['npxg_p90']:.2f}</div>
                </div>
                <div class="stat-tile">
                    <div class="stat-tile-label">xA / 90</div>
                    <div class="stat-tile-val">{selected_player['xa_p90']:.2f}</div>
                </div>
                <div class="stat-tile">
                    <div class="stat-tile-label">Hız Skoru</div>
                    <div class="stat-tile-val">{selected_player['speed_score']:.0f}/100</div>
                </div>
                <div class="stat-tile">
                    <div class="stat-tile-label">Hava Topu %</div>
                    <div class="stat-tile-val">%{selected_player['aerial_duels_won_pct']:.0f}</div>
                </div>
                <div class="stat-tile">
                    <div class="stat-tile-label">İleri Pas / 90</div>
                    <div class="stat-tile-val">{selected_player['progressive_passes_p90']:.1f}</div>
                </div>
                <div class="stat-tile">
                    <div class="stat-tile-label">Sakatlık (2Y)</div>
                    <div class="stat-tile-val amber">{int(selected_player['days_injured_last_2y'])} gün</div>
                </div>
            </div>
            """
        )

    # --- YAN YANA KIYASLAMA & MENAJER / KULÜP SUNUM ÇIKTISI ---
    st.markdown(
        '<div class="section-header">⚖️ Yan Yana Aday Kıyaslama &amp; Sunum Dışa Aktarma</div>',
        unsafe_allow_html=True,
    )

    default_compare = candidate_names[: min(3, len(candidate_names))]
    compare_names = st.multiselect(
        "Yan yana kıyaslamak ve sunum raporuna almak istediğiniz adayları seçin (2–4 oyuncu önerilir):",
        options=candidate_names,
        default=default_compare,
    )

    if len(compare_names) >= 2:
        compare_df = sorted_filtered_df[sorted_filtered_df["name"].isin(compare_names)].copy()
        # Kullanıcının seçtiği sırayı koru
        compare_df["_ord"] = compare_df["name"].apply(lambda n: compare_names.index(n))
        compare_df = compare_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

        cmp_left, cmp_right = st.columns([1.05, 1.35])
        with cmp_left:
            cmp_radar = build_comparison_radar_chart(compare_df)
            st.plotly_chart(cmp_radar, use_container_width=True, config={"displayModeBar": False})

        with cmp_right:
            # Yan yana kıyaslama tablosunu da koyu glassmorphic bento tablo olarak render et
            metric_rows = [
                ("Kulüp", lambda r: html.escape(str(r["club"]))),
                ("Yaş", lambda r: str(int(r["age"]))),
                ("Transfermarkt", lambda r: f"€{float(r['tm_market_value_eur'])/1e6:.1f}M" if pd.notna(r.get("tm_market_value_eur")) and float(r.get("tm_market_value_eur") or 0) > 0 else "—"),
                ("AI Tahmin", lambda r: f"€{float(r['market_value_eur'])/1e6:.1f}M"),
                ("Kalite Skoru", lambda r: f"{float(r['quality_score']):.1f}"),
                ("Çiftli Uyum", lambda r: f"{float(r['synergy_score']):.1f}"),
                ("Final Skor", lambda r: f'<span class="final-badge">{float(r["final_score"]):.1f}</span>'),
                ("npxG / 90", lambda r: f"{float(r['npxg_p90']):.2f}"),
                ("xA / 90", lambda r: f"{float(r['xa_p90']):.2f}"),
                ("Hava Topu %", lambda r: f"%{float(r['aerial_duels_won_pct']):.0f}"),
                ("Hız Skoru", lambda r: f"{float(r['speed_score']):.0f}/100"),
                ("Risk", lambda r: html.escape(str(r["risk_level"]))),
            ]
            th_cells = "".join(
                f"<th>{html.escape(str(r['name']))}</th>" for _, r in compare_df.iterrows()
            )
            body_rows = []
            for label, fn in metric_rows:
                tds = "".join(f'<td class="tbl-num">{fn(r)}</td>' for _, r in compare_df.iterrows())
                body_rows.append(f'<tr><td class="tbl-muted" style="font-weight:600;">{label}</td>{tds}</tr>')

            _render_html(
                f"""
                <div class="bento-table-wrap" style="margin-top:0;">
                    <table class="bento-table">
                        <thead><tr><th>Metrik</th>{th_cells}</tr></thead>
                        <tbody>{''.join(body_rows)}</tbody>
                    </table>
                </div>
                """
            )
    else:
        compare_df = sorted_filtered_df.head(min(5, len(sorted_filtered_df))).copy()
        st.info("Yan yana radar ve tablo kıyaslaması için yukarıdan en az 2 aday seçin.")

    # Dışa aktarma butonları (Excel/CSV + Yazdırılabilir PDF/HTML Scout Sunumu)
    exp_col1, exp_col2 = st.columns(2)
    safe_partner_slug = (selected_kp_name or selected_profile).lower().replace(" ", "_")[:24]

    with exp_col1:
        csv_bytes = build_shortlist_csv_bytes(sorted_filtered_df)
        st.download_button(
            label=f"📥 Tüm Filtrelenen Havuzu Excel / CSV İndir ({len(sorted_filtered_df)} Oyuncu)",
            data=csv_bytes,
            file_name=f"scouting_kisa_liste_{safe_partner_slug}.csv",
            mime="text/csv",
        )

    with exp_col2:
        brief_html = build_executive_scout_brief_html(
            selected_df=compare_df,
            key_player_profile=selected_profile,
            key_player_name=selected_kp_name,
        )
        st.download_button(
            label=f"📄 Yönetici / Menajer Sunum Raporu İndir ({len(compare_df)} Aday · HTML→PDF)",
            data=brief_html,
            file_name=f"scout_sunum_raporu_{safe_partner_slug}.html",
            mime="text/html",
        )


if __name__ == "__main__":
    main()
