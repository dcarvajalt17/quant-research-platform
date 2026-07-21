from __future__ import annotations

from datetime import datetime, timezone

from core.ports.sentiment_provider import NewsCollectorPort, NewsHeadline


class RSSNewsCollector(NewsCollectorPort):
    """Recolecta titulares desde feeds RSS públicos, sin necesidad de API
    key. Por defecto usa el feed de Yahoo Finance por símbolo, pero acepta
    cualquier URL de RSS financiero público que el usuario configure.

    Limitación honesta: los feeds RSS solo exponen las noticias MÁS
    RECIENTES (típicamente últimas 24-72h, según la fuente) — no hay forma
    de pedir un rango histórico arbitrario vía RSS. Para sentimiento
    histórico se necesitaría un proveedor con archivo (ej. una API de
    noticias con licencia), no cubierto por este adapter.
    """

    def __init__(self, feed_url_template: str = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}") -> None:
        self._feed_url_template = feed_url_template

    async def fetch_headlines(
        self, ticker_symbol: str, start: datetime, end: datetime
    ) -> list[NewsHeadline]:
        try:
            import feedparser
        except ImportError as exc:
            raise ImportError("feedparser no está instalado. Ejecuta: pip install feedparser") from exc

        url = self._feed_url_template.format(symbol=ticker_symbol)
        parsed = feedparser.parse(url)

        if parsed.bozo and not parsed.entries:
            raise ValueError(
                f"No se pudo leer el feed RSS para '{ticker_symbol}' en {url}. "
                f"Verifica el símbolo o la disponibilidad del feed."
            )

        headlines: list[NewsHeadline] = []
        for entry in parsed.entries:
            published_at = self._parse_published_date(entry)
            if published_at is None:
                continue
            if not (start <= published_at <= end):
                continue

            headlines.append(
                NewsHeadline(
                    headline=entry.get("title", ""),
                    source="yahoo_finance_rss",
                    published_at=published_at,
                    url=entry.get("link"),
                    ticker_symbol=ticker_symbol,
                )
            )
        return headlines

    @staticmethod
    def _parse_published_date(entry) -> datetime | None:
        if not hasattr(entry, "published_parsed") or entry.published_parsed is None:
            return None
        import time

        return datetime.fromtimestamp(time.mktime(entry.published_parsed), tz=timezone.utc)
