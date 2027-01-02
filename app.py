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

# UI/UX Pro Max — Semantik & Erişilebilir Renk Tokenları (WCAG AA >= 4.5:1)
RISK_COLOR_MAP = {
    "Düşük": "#34D399",
    "Orta": "#FBBF24",
    "Yüksek": "#F87171",
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-canvas: #111317;
    --bg-sidebar: #15181F;
    --bg-surface: #181C23;
    --bg-elevated: #20252F;
    --border-subtle: #282E3A;
    --border-focus: #3B82F6;
    --text-primary: #F5F7FA;
    --text-secondary: #A6AEBC;
    --accent: #3B82F6;
    --accent-hover: #2563EB;
    --accent-soft: rgba(59, 130, 246, 0.14);
    --success: #34D399;
    --warning: #FBBF24;
    --danger: #F87171;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    font-size: 16px;
    line-height: 1.5;
    font-variant-numeric: tabular-nums;
    color: var(--text-primary);
}

.stApp {
    background-color: var(--bg-canvas);
    color: var(--text-primary);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar);
    border-right: 1px solid var(--border-subtle);
}

section[data-testid="stSidebar"] * {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
}

.sb-brand {
    padding: 4px 2px 14px 2px;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 16px;
}

.sb-eyebrow {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #93C5FD !important;
}

.sb-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    letter-spacing: -0.02em;
    margin-top: 2px;
}

.sb-meta {
    font-size: 0.78rem;
    color: var(--text-secondary) !important;
    margin-top: 6px;
    line-height: 1.4;
}

/* Erişilebilir Sekmeler (Min 44px dokunma hedefi + 150ms yumuşak geçiş) */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background-color: var(--bg-surface);
    padding: 5px;
    border-radius: 12px;
    border: 1px solid var(--border-subtle);
    margin-bottom: 18px;
}

.stTabs [data-baseweb="tab"] {
    flex: 1;
    min-height: 40px;
    justify-content: center;
    background-color: transparent;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 0.85rem;
    font-weight: 500;
    color: var(--text-secondary) !important;
    border: none !important;
    transition: background-color 150ms ease, color 150ms ease;
}

.stTabs [aria-selected="true"] {
    background-color: var(--bg-elevated) !important;
    color: var(--text-primary) !important;
    font-weight: 600;
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Üst çubuk ve Sidebar gizle/aç (X / >) butonları — her Streamlit sürümünde net görünür */
header[data-testid="stHeader"] {
    background-color: var(--bg-canvas) !important;
}

[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
div[data-testid="collapsedControl"] button,
header[data-testid="stHeader"] button {
    background-color: var(--bg-elevated) !important;
    border: 1px solid var(--accent) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
    opacity: 1 !important;
    visibility: visible !important;
}

[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapsedControl"] svg,
header[data-testid="stHeader"] button svg,
section[data-testid="stSidebar"] button[kind="header"] svg,
section[data-testid="stSidebar"] button[kind="icon"] svg {
    fill: #FFFFFF !important;
    stroke: #FFFFFF !important;
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] button[kind="header"],
section[data-testid="stSidebar"] button[kind="icon"] {
    background-color: var(--bg-elevated) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 8px !important;
    color: #FFFFFF !important;
}

/* Form etiketleri (>= 12px, >= 4.5:1 kontrast) */
section[data-testid="stSidebar"] label,
.stApp label {
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    margin-bottom: 4px;
}

/* Text / Number inputlar (selectbox içindeki gizli input'u etkilemeden!) */
.stTextInput input,
.stNumberInput input {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
    font-size: 0.88rem !important;
    padding: 8px 12px !important;
    min-height: 40px;
}

/* Placeholder (gömülü ipucu metni) okunabilirliği */
input::placeholder,
textarea::placeholder {
    color: #8E98A8 !important;
    opacity: 1 !important;
}

/* Selectbox dış çerçeve — Streamlit 1.12 ve 1.50+ (Cloud) için yüksek öncelikli koyu zemin */
div[data-testid="stAppViewContainer"] div[data-baseweb="select"] > div,
section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
div[data-baseweb="select"] > div,
div[data-baseweb="base-input"],
div[data-baseweb="base-input"] > input {
    background-color: #181C23 !important;
    border-color: #282E3A !important;
    border-radius: 10px !important;
    color: #F5F7FA !important;
    caret-color: #3B82F6 !important;
    font-size: 0.88rem !important;
    min-height: 40px !important;
    align-items: center !important;
}

/* Selectbox içindeki dahili arama input'unda çerçeve/yükseklik taşmasını sıfırla */
div[data-testid="stAppViewContainer"] div[data-baseweb="select"] input,
section[data-testid="stSidebar"] div[data-baseweb="select"] input,
div[data-baseweb="select"] input {
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    min-height: 0 !important;
    height: auto !important;
    padding: 0 !important;
    margin: 0 !important;
    color: #F5F7FA !important;
    caret-color: #3B82F6 !important;
}

div[data-baseweb="select"] span,
div[data-baseweb="select"] div,
div[data-baseweb="select"] svg {
    color: #F5F7FA !important;
    fill: #A6AEBC !important;
}

[data-baseweb="popover"],
[data-baseweb="popover"] > div,
ul[role="listbox"],
div[role="listbox"] {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
}

li[role="option"],
div[role="option"] {
    background-color: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    min-height: 38px;
}

li[role="option"]:hover,
div[role="option"]:hover,
li[role="option"][aria-selected="true"],
div[role="option"][aria-selected="true"] {
    background-color: var(--accent-hover) !important;
    color: #FFFFFF !important;
}

span[data-baseweb="tag"] {
    background-color: var(--bg-elevated) !important;
    border: 1px solid #384152 !important;
    color: var(--text-primary) !important;
    border-radius: 6px !important;
    font-size: 0.78rem !important;
}

span[data-baseweb="tag"] * {
    color: var(--text-primary) !important;
}

/* Sidebar seçili kilit oyuncu kartı */
.kp-card {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 16px;
    margin: 12px 0 10px 0;
}

.kp-head {
    display: flex;
    align-items: center;
    gap: 12px;
}

.kp-name {
    font-size: 1rem;
    font-weight: 600;
    color: var(--text-primary) !important;
}

.kp-club {
    font-size: 0.78rem;
    color: var(--text-secondary) !important;
    margin-top: 2px;
}

.kp-role {
    display: inline-block;
    margin-top: 10px;
    padding: 4px 10px;
    background-color: var(--accent-soft);
    color: #93C5FD !important;
    border-radius: 6px;
    font-size: 0.76rem;
    font-weight: 500;
}

.kp-metrics {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid var(--border-subtle);
    text-align: center;
}

.kp-metrics span {
    display: block;
    font-size: 0.72rem;
    color: var(--text-secondary) !important;
}

.kp-metrics strong {
    font-size: 0.90rem;
    color: var(--text-primary) !important;
    font-weight: 600;
}

/* Minimalist Üst Başlık */
.hero-banner {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 16px;
}

.hero-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
}

.hero-title {
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    margin: 0;
}

.hero-subtitle {
    color: var(--text-secondary);
    font-size: 0.92rem;
    margin-top: 6px;
    line-height: 1.55;
    max-width: 780px;
}

.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
}

.pill {
    display: inline-flex;
    align-items: center;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.76rem;
    font-weight: 500;
    background-color: var(--bg-elevated);
    color: var(--text-primary);
    border: 1px solid var(--border-subtle);
}

.pill-green {
    background-color: var(--accent-soft);
    color: #93C5FD;
    border-color: rgba(59, 130, 246, 0.30);
}

.pill-slate {
    background-color: transparent;
    color: var(--text-secondary);
    border-color: var(--border-subtle);
}

/* KPI Grid — Sakin 4'lü şerit */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 18px;
}

.kpi-card {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 16px 18px;
}

.kpi-label {
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--text-secondary);
    margin-bottom: 6px;
}

.kpi-value {
    font-size: 1.32rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.2;
}

.kpi-delta {
    font-size: 0.78rem;
    color: #93C5FD;
    margin-top: 6px;
    font-weight: 500;
}

.kpi-delta.muted {
    color: var(--text-secondary);
}

.section-header {
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 14px 0 10px 0;
}

/* Scout Rapor Kartı */
.scout-card {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 22px 24px;
    line-height: 1.65;
    color: #DCE1EA;
    font-size: 0.94rem;
}

.scout-card h3 {
    margin-top: 0;
    color: var(--text-primary);
    font-size: 1.15rem;
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 10px;
}

.scout-head {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 14px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--border-subtle);
}

/* İlerleme çubuğu */
.ruler-box {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 14px 16px;
    margin-top: 10px;
}

.ruler-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
}

.ruler-label {
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--text-secondary);
}

.ruler-val {
    font-size: 0.94rem;
    font-weight: 600;
    color: var(--text-primary);
}

.ruler-track {
    height: 6px;
    background-color: var(--bg-elevated);
    border-radius: 999px;
    overflow: hidden;
}

.ruler-fill {
    height: 100%;
    border-radius: 999px;
    background-color: var(--accent);
}

/* Per-90 ızgara */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin-top: 12px;
}

.stat-tile {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 12px 10px;
    text-align: center;
}

.stat-tile-label {
    font-size: 0.74rem;
    font-weight: 500;
    color: var(--text-secondary);
}

.stat-tile-val {
    font-size: 1.12rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-top: 4px;
}

.stat-tile-val.green { color: var(--success); }
.stat-tile-val.amber { color: var(--warning); }

/* Erişilebilir Butonlar (min 44px yükseklik) */
.stButton > button,
.stDownloadButton > button {
    min-height: 44px;
    background-color: var(--accent-hover) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 0.55rem 1.15rem !important;
    transition: background-color 150ms ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #1D4ED8 !important;
}

/* Sade Yüksek Kontrastlı Tablo */
.bento-table-wrap {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 6px 14px 10px 14px;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
    margin: 8px 0 18px 0;
}

.bento-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.875rem;
    color: #DCE1EA;
}

.bento-table thead th {
    text-align: left;
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-secondary);
    padding: 13px 10px 11px 10px;
    border-bottom: 1px solid var(--border-subtle);
    white-space: nowrap;
}

.bento-table tbody td {
    padding: 12px 10px;
    border-bottom: 1px solid #20252F;
    vertical-align: middle;
    white-space: nowrap;
}

.bento-table tbody tr:last-child td {
    border-bottom: none;
}

.bento-table tbody tr {
    transition: background-color 120ms ease;
}

.bento-table tbody tr:hover {
    background-color: var(--bg-elevated);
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
    background-color: var(--bg-elevated);
    border: 1px solid var(--border-subtle);
    flex-shrink: 0;
}

.avatar-md {
    width: 46px;
    height: 46px;
    border-radius: 50%;
    object-fit: cover;
    background-color: var(--bg-elevated);
    border: 1.5px solid var(--accent);
    flex-shrink: 0;
}

.avatar-lg {
    width: 58px;
    height: 58px;
    border-radius: 50%;
    object-fit: cover;
    background-color: var(--bg-elevated);
    border: 1.5px solid var(--accent);
    flex-shrink: 0;
}

.tbl-rank { font-weight: 600; color: var(--text-secondary); }
.tbl-player { font-weight: 600; color: var(--text-primary); font-size: 0.90rem; }
.tbl-sub { display: block; font-size: 0.76rem; color: var(--text-secondary); margin-top: 2px; }
.tbl-num { font-weight: 500; color: var(--text-primary); }
.tbl-muted { color: var(--text-secondary); }

.final-badge {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 6px;
    background-color: var(--accent-soft);
    color: #93C5FD;
    font-weight: 600;
    font-size: 0.85rem;
}

.risk-pill {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 6px;
    font-size: 0.76rem;
    font-weight: 500;
}

.risk-low { background: rgba(52, 211, 153, 0.14); color: #6EE7B7; }
.risk-mid { background: rgba(251, 191, 36, 0.14); color: #FCD34D; }
.risk-high { background: rgba(248, 113, 113, 0.14); color: #FCA5A5; }

@media (max-width: 900px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
    .stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
}

@media (max-width: 768px) {
    .block-container {
        padding: 1rem 0.75rem 2rem 0.75rem !important;
    }
    .hero-banner { padding: 16px; }
    .hero-title { font-size: 1.22rem; }
    .kpi-card { padding: 14px; }
    .kpi-value { font-size: 1.15rem; }
    .bento-table { font-size: 0.80rem; }
    .bento-table thead th, .bento-table tbody td { padding: 10px 8px; }
    .avatar-sm { width: 30px; height: 30px; }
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
        text="İdeal Hedef Bölgesi",
        showarrow=False,
        font=dict(size=12, color="#93C5FD"),
        xanchor="right",
    )

    fig.update_layout(
        paper_bgcolor="#181C23",
        plot_bgcolor="#111317",
        font=dict(color="#F5F7FA", family="Inter, sans-serif"),
        height=440,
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
            gridcolor="#232833",
            zeroline=False,
        ),
        yaxis=dict(
            title="Çiftli Uyum Skoru (0-100)",
            range=[max(15.0, float(plot_df["synergy_score"].min()) - 5.0), 104.0],
            gridcolor="#232833",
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
            fillcolor="rgba(59, 130, 246, 0.22)",
            line=dict(color="#3B82F6", width=2.4),
            marker=dict(size=5, color="#93C5FD"),
            name=str(player["name"]),
        )
    )
    fig.update_layout(
        paper_bgcolor="#181C23",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(color="#F5F7FA", family="Inter, sans-serif"),
        polar=dict(
            bgcolor="#111317",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=10, color="#A6AEBC"),
                gridcolor="#282E3A",
                linecolor="#282E3A",
            ),
            angularaxis=dict(
                tickfont=dict(size=11, color="#F5F7FA"),
                gridcolor="#282E3A",
                linecolor="#282E3A",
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

    # Erişilebilir, renk körlüğü dostu kıyaslama paleti
    palette = [
        ("#3B82F6", "rgba(59, 130, 246, 0.16)"),
        ("#34D399", "rgba(52, 211, 153, 0.14)"),
        ("#FBBF24", "rgba(251, 191, 36, 0.12)"),
        ("#F87171", "rgba(248, 113, 113, 0.12)"),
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
                line=dict(color=stroke, width=2.2),
                marker=dict(size=5, color=stroke),
                name=f"{row['name']} ({row['club']})",
            )
        )

    fig.update_layout(
        paper_bgcolor="#181C23",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(color="#F5F7FA", family="Inter, sans-serif"),
        polar=dict(
            bgcolor="#111317",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=10, color="#A6AEBC"),
                gridcolor="#282E3A",
                linecolor="#282E3A",
            ),
            angularaxis=dict(
                tickfont=dict(size=11, color="#F5F7FA"),
                gridcolor="#282E3A",
                linecolor="#282E3A",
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
            # Tek birleşik kutu: içine tıklayıp yazarken altta canlı öneri listesi açılır
            real_options = sorted(
                [f"{r['name']} — {r['club']} ({r['league']})" for _, r in strikers_base.iterrows()]
            )
            default_idx = next(
                (i for i, lbl in enumerate(real_options) if "N. Paz" in lbl or "A. Güler" in lbl),
                0,
            )

            chosen_real_label = st.selectbox(
                "Kilit Oyuncu (Kutuya tıklayıp yazarak arayın)",
                options=real_options,
                index=default_idx,
                help="Kutunun içine tıklayıp oyuncu veya kulüp adı yazabilirsiniz (örn. Paz, Güler, Ünder, Galatasaray); altta canlı öneriler çıkacaktır.",
            )
            chosen_real_name = chosen_real_label.split(" — ", 1)[0]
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

    # --- HERO BANNER (Emoji olmadan temiz tipografik hiyerarşi) ---
    profile_info = KEY_PLAYER_PROFILES[selected_profile]
    partner_badge = (
        f"Kilit Oyuncu: {html.escape(selected_kp_name)}"
        + (f" ({html.escape(selected_kp_club)})" if selected_kp_club else "")
        if selected_kp_name
        else f"Profil: {html.escape(selected_profile)}"
    )

    _render_html(
        f"""
        <div class="hero-banner">
            <div class="hero-top">
                <h1 class="hero-title">Striker Synergy Engine</h1>
                <span class="pill pill-green">{partner_badge}</span>
            </div>
            <div class="hero-subtitle">{html.escape(profile_info['short_desc'])}</div>
            <div class="pill-row">
                <span class="pill">Rol: {html.escape(selected_profile)}</span>
                <span class="pill pill-slate">Kalite × 0.45 + Uyum × 0.55</span>
                <span class="pill pill-slate">Transfermarkt Kasım 2026</span>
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

    # --- ANA EKRAN 3 SADE SEKME (Göz yormayan düzenli yapı) ---
    main_tab_list, main_tab_scout, main_tab_compare = st.tabs(
        ["Aday Listesi", "Scout Raporu & Harita", "Kıyaslama & İndir"]
    )

    with main_tab_list:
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
                "Gösterilecek Aday",
                options=["Top 5", "Top 10", "Top 25", "Top 50", "Tümü"],
                index=1,
            )

        tm_col = "tm_market_value_eur" if "tm_market_value_eur" in filtered_df.columns else "market_value_eur"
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
                    <td class="tbl-num">{q_sc:.1f}</td>
                    <td class="tbl-num">{s_sc:.1f}</td>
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
                            <th>Uyum</th>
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

    candidate_names = sorted_filtered_df["name"].tolist()

    with main_tab_scout:
        selected_player_name = st.selectbox(
            "Detaylı scout raporu için aday seçin",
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
                f'<div><div class="tbl-player" style="font-size:1.15rem;">{html.escape(str(selected_player["name"]))}</div>'
                f'<div class="tbl-sub" style="font-size:0.80rem;">{html.escape(str(selected_player["club"]))} · {html.escape(str(selected_player["league"]))} · {html.escape(sel_pos)}</div>'
                f'</div></div>'
            )
            st.markdown(f'<div class="scout-card">{header_block}\n\n{report_md}\n\n</div>', unsafe_allow_html=True)

        with right_col:
            radar_fig = build_player_radar_chart(selected_player)
            st.plotly_chart(radar_fig, use_container_width=True, config={"displayModeBar": False})

            final_pct = min(100.0, max(0.0, float(selected_player["final_score"])))
            synergy_pct = min(100.0, max(0.0, float(selected_player["synergy_score"])))
            _render_html(
                f"""
                <div class="ruler-box">
                    <div class="ruler-top">
                        <span class="ruler-label">Final Skor</span>
                        <span class="ruler-val">{final_pct:.1f} / 100</span>
                    </div>
                    <div class="ruler-track">
                        <div class="ruler-fill" style="width: {final_pct:.1f}%;"></div>
                    </div>
                    <div class="ruler-top" style="margin-top: 8px;">
                        <span class="ruler-label">Çiftli Uyum</span>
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
                        <div class="stat-tile-val">{selected_player['speed_score']:.0f}</div>
                    </div>
                    <div class="stat-tile">
                        <div class="stat-tile-label">Hava Topu</div>
                        <div class="stat-tile-val">%{selected_player['aerial_duels_won_pct']:.0f}</div>
                    </div>
                    <div class="stat-tile">
                        <div class="stat-tile-label">İleri Pas</div>
                        <div class="stat-tile-val">{selected_player['progressive_passes_p90']:.1f}</div>
                    </div>
                    <div class="stat-tile">
                        <div class="stat-tile-label">Sakatlık (2Y)</div>
                        <div class="stat-tile-val amber">{int(selected_player['days_injured_last_2y'])}g</div>
                    </div>
                </div>
                """
            )

        st.markdown('<div class="section-header" style="margin-top:18px;">Kalite vs. Uyum Dağılım Haritası</div>', unsafe_allow_html=True)
        scatter_fig = build_quality_vs_synergy_chart(filtered_df, top5_names)
        st.plotly_chart(scatter_fig, use_container_width=True, config={"displayModeBar": False})

    with main_tab_compare:
        default_compare = candidate_names[: min(3, len(candidate_names))]
        compare_names = st.multiselect(
            "Yan yana kıyaslamak istediğiniz adayları seçin (2–4 oyuncu)",
            options=candidate_names,
            default=default_compare,
        )

        if len(compare_names) >= 2:
            compare_df = sorted_filtered_df[sorted_filtered_df["name"].isin(compare_names)].copy()
            compare_df["_ord"] = compare_df["name"].apply(lambda n: compare_names.index(n))
            compare_df = compare_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

            cmp_left, cmp_right = st.columns([1.0, 1.35])
            with cmp_left:
                cmp_radar = build_comparison_radar_chart(compare_df)
                st.plotly_chart(cmp_radar, use_container_width=True, config={"displayModeBar": False})

            with cmp_right:
                metric_rows = [
                    ("Kulüp", lambda r: html.escape(str(r["club"]))),
                    ("Yaş", lambda r: str(int(r["age"]))),
                    ("Transfermarkt", lambda r: _fmt_price(r.get("tm_market_value_eur"))),
                    ("AI Tahmin", lambda r: _fmt_price(r.get("market_value_eur"))),
                    ("Kalite", lambda r: f"{float(r['quality_score']):.1f}"),
                    ("Uyum", lambda r: f"{float(r['synergy_score']):.1f}"),
                    ("Final", lambda r: f'<span class="final-badge">{float(r["final_score"]):.1f}</span>'),
                    ("npxG / 90", lambda r: f"{float(r['npxg_p90']):.2f}"),
                    ("xA / 90", lambda r: f"{float(r['xa_p90']):.2f}"),
                    ("Hava %", lambda r: f"%{float(r['aerial_duels_won_pct']):.0f}"),
                    ("Hız", lambda r: f"{float(r['speed_score']):.0f}"),
                    ("Risk", lambda r: html.escape(str(r["risk_level"]))),
                ]
                th_cells = "".join(
                    f"<th>{html.escape(str(r['name']))}</th>" for _, r in compare_df.iterrows()
                )
                body_rows = []
                for label, fn in metric_rows:
                    tds = "".join(f'<td class="tbl-num">{fn(r)}</td>' for _, r in compare_df.iterrows())
                    body_rows.append(f'<tr><td class="tbl-muted" style="font-weight:500;">{label}</td>{tds}</tr>')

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
            st.info("Kıyaslama için en az 2 aday seçin.")

        exp_col1, exp_col2 = st.columns(2)
        safe_partner_slug = (selected_kp_name or selected_profile).lower().replace(" ", "_")[:24]

        with exp_col1:
            csv_bytes = build_shortlist_csv_bytes(sorted_filtered_df)
            st.download_button(
                label=f"Excel / CSV Kısa Liste İndir ({len(sorted_filtered_df)} Oyuncu)",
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
                label=f"Yönetici Sunum Raporu İndir ({len(compare_df)} Aday · HTML→PDF)",
                data=brief_html,
                file_name=f"scout_sunum_raporu_{safe_partner_slug}.html",
                mime="text/html",
            )


if __name__ == "__main__":
    main()
