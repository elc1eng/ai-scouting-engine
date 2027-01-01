"""
Otomatik Türkçe Scout Raporu Üretici (Report Generator).

Seçilen forvet adayı ve hedeflenen kilit oyuncu profili için kısa, net,
karar vericilere (sportif direktör / teknik ekip) yönelik Türkçe scout özeti üretir.
"""

from __future__ import annotations

from typing import List

import pandas as pd


def _format_eur(amount: float) -> str:
    """EUR tutarını okunabilir M€ / K€ formatına çevirir."""
    if amount >= 1_000_000:
        return f"€{amount / 1_000_000:.1f}M"
    return f"€{int(round(amount / 1_000))}K"


def _build_synergy_explanation(player: pd.Series, key_player_profile: str) -> str:
    """Kilit oyuncu profiline özel taktiksel tamamlayıcılık yorumunu üretir."""
    if key_player_profile == "İçe Kat Eden Skorer Kanat":
        return (
            f"Maç başı {player['xa_p90']:.2f} xA, {player['progressive_passes_p90']:.1f} ileri pas "
            f"ve %{player['pass_completion_pct']:.0f} pas isabetiyle içe kat eden skorer kanadınıza "
            f"duvar olup merkezde şut koridoru açabilecek bir bağlantı profili sunuyor."
        )
    if key_player_profile == "Çizgiye İnen & Orta Kesen Kanat":
        return (
            f"%{player['aerial_duels_won_pct']:.0f} hava topu kazanma oranı, maç başı "
            f"{player['touches_in_box_p90']:.1f} ceza sahası dokunuşu ve {player['npxg_p90']:.2f} npxG/90 "
            f"üretimiyle çizgiden gelen ortaları doğrudan gole çevirebilecek güçlü bir ceza sahası hedefi."
        )
    return (
        f"{player['speed_score']:.0f}/100 hız skoru, %{player['shots_on_target_pct']:.0f} isabetli şut oranı "
        f"ve {player['npxg_p90']:.2f} npxG/90 değeriyle ara pası atan 10 numaranızın dikine toplarını "
        f"savunma arkasında yüksek verimle cezalandırabilir."
    )


def _extract_strengths_and_watchouts(player: pd.Series) -> tuple[List[str], List[str]]:
    """Oyuncunun öne çıkan güçlü yönlerini ve dikkat edilmesi gereken noktalarını belirler."""
    strengths: List[str] = []
    watchouts: List[str] = []

    if player["npxg_p90"] >= 0.52:
        strengths.append(f"Yüksek gol beklentisi ({player['npxg_p90']:.2f} npxG/90)")
    if player["goals_minus_xg_p90"] >= 0.05:
        strengths.append(f"Beklentinin üzerinde bitiricilik (+{player['goals_minus_xg_p90']:.2f} G-xG/90)")
    if player["xa_p90"] >= 0.22 or player["progressive_passes_p90"] >= 3.5:
        strengths.append(f"Güçlü bağlantı oyunu ({player['xa_p90']:.2f} xA/90, {player['progressive_passes_p90']:.1f} PrgP/90)")
    if player["speed_score"] >= 84:
        strengths.append(f"Patlayıcı hız ve savunma arkası tehdidi ({player['speed_score']:.0f}/100)")
    if player["aerial_duels_won_pct"] >= 56:
        strengths.append(f"Üstün hava topu hakimiyeti (%{player['aerial_duels_won_pct']:.0f})")
    if player["pressures_p90"] >= 18.0:
        strengths.append(f"Yüksek ön alan pres enerjisi ({player['pressures_p90']:.1f} pres/90)")

    if not strengths:
        strengths.append("Dengeli hücum katkısı ve istikrarlı profil")

    if player["goals_minus_xg_p90"] <= -0.05:
        watchouts.append(f"Bitiricilik verimliliği geliştirilebilir ({player['goals_minus_xg_p90']:.2f} G-xG/90)")
    if player["pass_completion_pct"] < 70.0:
        watchouts.append(f"Dar alanda pas güvenliği sınırlı (%{player['pass_completion_pct']:.0f})")
    if player["aerial_duels_won_pct"] < 38.0:
        watchouts.append(f"Hava topu mücadelelerinde kırılgan (%{player['aerial_duels_won_pct']:.0f})")
    if player["risk_level"] in ("Orta", "Yüksek"):
        watchouts.append(str(player.get("risk_summary", "Fiziksel/sakatlık takibi önerilir.")))

    if not watchouts:
        watchouts.append("Belirgin bir yapısal zayıflık veya fiziksel alarm tespit edilmedi.")

    return strengths[:3], watchouts[:2]


def generate_scout_report(
    player: pd.Series,
    key_player_profile: str,
    key_player_name: str | None = None,
) -> str:
    """
    Seçilen forvet için Markdown formatında kısa, net Türkçe scout özet metni üretir.
    """
    strengths, watchouts = _extract_strengths_and_watchouts(player)
    synergy_text = _build_synergy_explanation(player, key_player_profile)

    partner_label = (
        f"{key_player_name} — {key_player_profile}"
        if key_player_name
        else key_player_profile
    )

    final_score = float(player["final_score"])
    risk_level = str(player["risk_level"])

    if final_score >= 78 and risk_level == "Düşük":
        verdict = "Öncelikli Hedef (A+) — Hem taktiksel uyum hem de düşük risk profiliyle transfer listesinin en üstünde yer almalı."
    elif final_score >= 72:
        verdict = "Güçlü Aday (A) — Mevcut kilit oyuncuyla yüksek sinerji potansiyeli taşıyor; canlı maç ve sağlık taraması önerilir."
    elif final_score >= 62:
        verdict = "Alternatif Liste (B+) — Bütçe/rol esnekliğine göre rotasyon veya ikincil hedef olarak değerlendirilebilir."
    else:
        verdict = "İzleme Listesi (B) — Mevcut taktik yapı için kısmi uyum sunuyor; farklı profil alternatifleri önceliklendirilebilir."

    strengths_md = "\n".join(f"- {item}" for item in strengths)
    watchouts_md = "\n".join(f"- {item}" for item in watchouts)

    tm_val = player.get("tm_market_value_eur")
    if pd.notna(tm_val) and float(tm_val) > 0:
        price_str = f"**Transfermarkt:** {_format_eur(float(tm_val))} | **AI Tahmini Değer:** {_format_eur(player['market_value_eur'])}"
    else:
        price_str = f"**AI Tahmini Değer:** {_format_eur(player['market_value_eur'])}"

    report = (
        f"### {player['name']} ({int(player['age'])}) — {player['club']} ({player['league']})\n"
        f"**Rol Profili:** {player.get('striker_archetype', 'Santrfor')} | "
        f"{price_str} | "
        f"**Sözleşme Sonu:** {int(player['contract_end_year'])} | "
        f"**Risk:** {risk_level} ({player['risk_score']:.0f}/100)\n\n"
        f"**Taktiksel Uyum ({partner_label}):**\n"
        f"{synergy_text}\n\n"
        f"**Skor Özeti:** Final Skor **{final_score:.1f}** "
        f"(Bireysel Kalite: **{player['quality_score']:.1f}** | Çiftli Uyum: **{player['synergy_score']:.1f}** — *{player.get('synergy_tag', '')}*)\n\n"
        f"**Öne Çıkan Güçlü Yönler:**\n{strengths_md}\n\n"
        f"**Dikkat Edilmesi Gerekenler:**\n{watchouts_md}\n\n"
        f"**Scout Kararı:** {verdict}"
    )
    return report
