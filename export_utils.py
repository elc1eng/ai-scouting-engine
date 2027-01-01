"""
Scout Raporu & Kısa Liste Dışa Aktarma Yardımcıları (Export Utilities).

Menajer / sportif direktör / teknik ekip sunumları için:
  1) Türkçe Excel uyumlu (UTF-8 BOM) CSV kısa liste çıktısı
  2) Tarayıcıdan tek tıkla PDF'e kaydedilebilen (Ctrl+P -> PDF) editoryal HTML Scout Sunum Raporu
üretir.
"""

from __future__ import annotations

import html
from datetime import datetime
from typing import Optional

import pandas as pd

from src.report_generator import generate_scout_report


def build_shortlist_csv_bytes(df: pd.DataFrame) -> bytes:
    """Filtrelenmiş aday listesini Türkçe Excel ile tam uyumlu UTF-8-SIG CSV byte'larına çevirir."""
    tm_series = (
        (df["tm_market_value_eur"] / 1_000_000).round(1)
        if "tm_market_value_eur" in df.columns
        else pd.Series([None] * len(df))
    )
    export_df = pd.DataFrame(
        {
            "Sıra": range(1, len(df) + 1),
            "Oyuncu": df["name"],
            "Yaş": df["age"].astype(int),
            "Kulüp": df["club"],
            "Lig": df["league"],
            "Rol": df.get("striker_archetype", "Santrfor"),
            "Transfermarkt (M€)": tm_series,
            "AI Tahmin (M€)": (df["market_value_eur"] / 1_000_000).round(1),
            "Sözleşme Sonu": df["contract_end_year"].astype(int),
            "Dakika": df["minutes_played"].astype(int),
            "Kalite Skoru": df["quality_score"].round(1),
            "Çiftli Uyum": df["synergy_score"].round(1),
            "Final Skor": df["final_score"].round(1),
            "Risk Seviyesi": df["risk_level"],
            "Risk Puanı": df["risk_score"].round(1),
            "npxG/90": df["npxg_p90"].round(2),
            "G-xG/90": df["goals_minus_xg_p90"].round(2),
            "İsabetli Şut %": df["shots_on_target_pct"].round(1),
            "Ceza Sahası Temas/90": df["touches_in_box_p90"].round(2),
            "xA/90": df["xa_p90"].round(2),
            "İleri Pas/90": df["progressive_passes_p90"].round(2),
            "Kilit Pas/90": df["key_passes_p90"].round(2),
            "Pas İsabet %": df["pass_completion_pct"].round(1),
            "Hava Topu %": df["aerial_duels_won_pct"].round(1),
            "Hız Skoru": df["speed_score"].round(1),
            "Sakatlık (2Y Gün)": df["days_injured_last_2y"].astype(int),
        }
    )
    return export_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")


def build_executive_scout_brief_html(
    selected_df: pd.DataFrame,
    key_player_profile: str,
    key_player_name: Optional[str] = None,
) -> bytes:
    """
    Seçilen kıyaslama adayları için menajer / yönetim kurulu sunumuna hazır,
    editoryal tasarımlı (yazdırılabilir / PDF'e dönüştürülebilir) HTML rapor üretir.
    """
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M")
    partner_title = (
        f"{key_player_name} ({key_player_profile})"
        if key_player_name
        else key_player_profile
    )

    # Karşılaştırma tablosu satırları
    table_rows_html = []
    for rank, (_, r) in enumerate(selected_df.iterrows(), start=1):
        tm_v = r.get("tm_market_value_eur")
        tm_str = f"€{float(tm_v) / 1_000_000:.1f}M" if pd.notna(tm_v) and float(tm_v) > 0 else "—"
        ai_str = f"€{float(r['market_value_eur']) / 1_000_000:.1f}M"
        risk_cls = "risk-low" if r["risk_level"] == "Düşük" else ("risk-mid" if r["risk_level"] == "Orta" else "risk-high")

        table_rows_html.append(
            f"""
            <tr>
                <td class="mono">{rank}</td>
                <td><strong>{html.escape(str(r['name']))}</strong><br><span class="sub">{html.escape(str(r['club']))} · {html.escape(str(r['league']))}</span></td>
                <td class="mono">{int(r['age'])}</td>
                <td>{html.escape(str(r.get('striker_archetype', '-')))}</td>
                <td class="mono">{tm_str}</td>
                <td class="mono">{ai_str}</td>
                <td class="mono">{r['quality_score']:.1f}</td>
                <td class="mono">{r['synergy_score']:.1f}</td>
                <td class="mono score-final">{r['final_score']:.1f}</td>
                <td><span class="badge {risk_cls}">{html.escape(str(r['risk_level']))}</span></td>
            </tr>
            """
        )

    # Bireysel scout kartları
    cards_html = []
    for _, r in selected_df.iterrows():
        raw_md = generate_scout_report(r, key_player_profile, key_player_name)
        # Basit, güvenli Markdown -> HTML dönüşümü
        lines_out = []
        for line in raw_md.splitlines():
            s = line.strip()
            if not s:
                continue
            esc = html.escape(s)
            # **kalın** dönüşümü
            while "**" in esc:
                esc = esc.replace("**", "<strong>", 1).replace("**", "</strong>", 1)
            if esc.startswith("### "):
                lines_out.append(f"<h3>{esc[4:]}</h3>")
            elif esc.startswith("- "):
                lines_out.append(f"<li>{esc[2:]}</li>")
            else:
                lines_out.append(f"<p>{esc}</p>")
        body_html = "\n".join(lines_out)
        cards_html.append(
            f"""
            <div class="card">
                {body_html}
                <div class="mini-stats">
                    <div><span>npxG/90</span><strong>{r['npxg_p90']:.2f}</strong></div>
                    <div><span>xA/90</span><strong>{r['xa_p90']:.2f}</strong></div>
                    <div><span>İleri Pas/90</span><strong>{r['progressive_passes_p90']:.1f}</strong></div>
                    <div><span>Hava Topu</span><strong>%{r['aerial_duels_won_pct']:.0f}</strong></div>
                    <div><span>Hız Skoru</span><strong>{r['speed_score']:.0f}/100</strong></div>
                    <div><span>Sakatlık (2Y)</span><strong>{int(r['days_injured_last_2y'])} gün</strong></div>
                </div>
            </div>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>Scout Sunum Raporu — {html.escape(partner_title)}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&family=Newsreader:opsz,wght@6..72,600;6..72,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
  body {{
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    background: #f6f5f0;
    color: #141413;
    margin: 0;
    padding: 32px;
  }}
  .page {{
    max-width: 980px;
    margin: 0 auto;
    background: #ffffff;
    border: 1px solid #e2dfd7;
    border-top: 5px solid #065f46;
    padding: 34px 38px;
  }}
  .eyebrow {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #065f46;
    font-weight: 600;
  }}
  h1 {{
    font-family: 'Newsreader', Georgia, serif;
    font-size: 30px;
    margin: 4px 0 6px 0;
    color: #111110;
  }}
  .meta {{
    font-size: 13px;
    color: #5c5b56;
    border-bottom: 2px solid #141413;
    padding-bottom: 14px;
    margin-bottom: 22px;
  }}
  h2 {{
    font-family: 'Newsreader', Georgia, serif;
    font-size: 20px;
    margin: 24px 0 12px 0;
    border-bottom: 1px solid #dcd9cf;
    padding-bottom: 6px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    margin-bottom: 20px;
  }}
  th {{
    text-align: left;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #5c5b56;
    border-bottom: 2px solid #141413;
    padding: 8px 6px;
  }}
  td {{
    border-bottom: 1px solid #eceae2;
    padding: 9px 6px;
    vertical-align: top;
  }}
  .sub {{ font-size: 11px; color: #6b6a64; }}
  .mono {{ font-family: 'IBM Plex Mono', monospace; }}
  .score-final {{ font-weight: 700; color: #065f46; }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 600;
  }}
  .risk-low {{ background: #ecfdf5; color: #065f46; }}
  .risk-mid {{ background: #fffbeb; color: #92400e; }}
  .risk-high {{ background: #fef2f2; color: #991b1b; }}
  .card {{
    border: 1px solid #e2dfd7;
    border-left: 4px solid #065f46;
    padding: 16px 20px;
    margin-bottom: 16px;
    page-break-inside: avoid;
  }}
  .card h3 {{
    font-family: 'Newsreader', Georgia, serif;
    margin: 0 0 8px 0;
    font-size: 18px;
  }}
  .card p {{ margin: 6px 0; font-size: 13px; line-height: 1.55; }}
  .card li {{ font-size: 13px; line-height: 1.5; margin-left: 18px; }}
  .mini-stats {{
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 8px;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid #eceae2;
    text-align: center;
  }}
  .mini-stats span {{
    display: block;
    font-size: 10px;
    text-transform: uppercase;
    color: #6b6a64;
  }}
  .mini-stats strong {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
    color: #111110;
  }}
  .print-tip {{
    margin-top: 18px;
    font-size: 11px;
    color: #787770;
    text-align: right;
  }}
  @media print {{
    body {{ background: #ffffff; padding: 0; }}
    .page {{ border: none; padding: 12px; }}
    .print-tip {{ display: none; }}
  }}
</style>
</head>
<body>
  <div class="page">
    <div class="eyebrow">AI Striker Synergy &amp; Scouting Engine — Yönetici Özeti</div>
    <h1>Forvet Adayları Kıyaslama &amp; Sinerji Raporu</h1>
    <div class="meta">
      <strong>Hedef Kilit Oyuncu / Profil:</strong> {html.escape(partner_title)} &nbsp;|&nbsp;
      <strong>Rapor Tarihi:</strong> {now_str} &nbsp;|&nbsp;
      <strong>Formül:</strong> Kalite × 0.45 + Çiftli Uyum × 0.55
    </div>

    <h2>1. Aday Kıyaslama Tablosu</h2>
    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>Oyuncu</th>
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
        {''.join(table_rows_html)}
      </tbody>
    </table>

    <h2>2. Detaylı Scout Değerlendirmeleri</h2>
    {''.join(cards_html)}

    <div class="print-tip">PDF olarak kaydetmek için tarayıcınızda Ctrl+P → PDF Olarak Kaydet seçeneğini kullanabilirsiniz.</div>
  </div>
</body>
</html>
"""
    return doc.encode("utf-8")
