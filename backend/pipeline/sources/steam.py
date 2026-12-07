"""Steam user reviews source using the IUserReviewsService Web API."""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any

import httpx

from backend.core import config
from backend.pipeline.sources.base import RawRecord

logger = logging.getLogger(__name__)

_STEAM_REVIEWS_URL = (
    "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
)
_MIN_TEXT_LENGTH = 10
_PAGE_SIZE = 100
_PAGE_DELAY_SECONDS = 0.5
_MAX_RETRIES = 4
_BACKOFF_BASE_SECONDS = 1.0
_WHITESPACE_RE = re.compile(r"\s+")


class SteamReviewsSource:
    """Fetches English Steam reviews via IUserReviewsService/GetAppReviews/v1."""

    def __init__(
        self,
        apps: list[tuple[int, str]] | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.apps: list[tuple[int, str]] = (
            apps if apps is not None else config.parse_steam_apps()
        )
        self.timeout = timeout

    def fetch(self, since: datetime, limit: int) -> list[RawRecord]:
        """Fetch up to `limit` reviews across configured Steam apps since `since`."""
        if limit <= 0:
            return []

        if since.tzinfo is None:
            since_utc = since.replace(tzinfo=timezone.utc)
        else:
            since_utc = since.astimezone(timezone.utc)

        if not self.apps:
            logger.warning(
                "No Steam apps configured in STEAM_APPS; returning empty list."
            )
            return []

        per_app_limits = self._split_limit(limit, len(self.apps))
        records: list[RawRecord] = []

        with httpx.Client(timeout=self.timeout) as client:
            for (appid, app_name), app_limit in zip(self.apps, per_app_limits):
                if app_limit <= 0:
                    continue
                try:
                    app_records = self._fetch_app(
                        client=client,
                        appid=appid,
                        app_name=app_name,
                        since_utc=since_utc,
                        limit=app_limit,
                    )
                    records.extend(app_records)
                except Exception:
                    logger.exception(
                        "Unexpected error fetching Steam reviews for %s (%d)",
                        app_name,
                        appid,
                    )

        return records

    @staticmethod
    def _split_limit(total: int, count: int) -> list[int]:
        base, remainder = divmod(total, count)
        return [base + (1 if idx < remainder else 0) for idx in range(count)]

    def _fetch_app(
        self,
        client: httpx.Client,
        appid: int,
        app_name: str,
        since_utc: datetime,
        limit: int,
    ) -> list[RawRecord]:
        collected: list[RawRecord] = []
        cursor = "*"
        seen_cursors: set[str] = set()
        page = 0

        while len(collected) < limit:
            if page > 0:
                time.sleep(_PAGE_DELAY_SECONDS)
            page += 1

            payload = self._request_page(client, appid=appid, cursor=cursor)
            if payload is None:
                break

            data = payload.get("response", payload)
            if not isinstance(data, dict):
                logger.warning(
                    "Unexpected Steam payload type for %s (%d): %s",
                    app_name,
                    appid,
                    type(data).__name__,
                )
                break

            reviews = data.get("reviews") or []
            if not reviews:
                logger.info(
                    "No more reviews returned for %s (%d) on page %d.",
                    app_name,
                    appid,
                    page,
                )
                break

            reached_since = False
            for item in reviews:
                if len(collected) >= limit:
                    break
                if not isinstance(item, dict):
                    continue

                ts = item.get("timestamp_created")
                if ts is None:
                    continue
                created_at = datetime.fromtimestamp(int(ts), tz=timezone.utc)
                if created_at < since_utc:
                    reached_since = True
                    break

                raw_text = _WHITESPACE_RE.sub(" ", str(item.get("review", ""))).strip()
                if len(raw_text) < _MIN_TEXT_LENGTH:
                    continue

                rec_id = item.get("recommendationid")
                if not rec_id:
                    continue

                voted_up = bool(item.get("voted_up"))
                reference_label = "Positive" if voted_up else "Negative"
                meta = {
                    "appid": appid,
                    "playtime_at_review": item.get("playtime_at_review"),
                    "weighted_vote_score": (
                        float(item["weighted_vote_score"])
                        if item.get("weighted_vote_score") is not None
                        else None
                    ),
                    "text_length": len(raw_text),
                }

                collected.append(
                    RawRecord(
                        source_id=f"steam_{rec_id}",
                        source="steam",
                        source_channel=app_name,
                        raw_text=raw_text,
                        source_created_at=created_at,
                        reference_label=reference_label,
                        meta=meta,
                    )
                )

            if reached_since or len(collected) >= limit:
                break

            next_cursor = data.get("cursor")
            if not next_cursor or next_cursor == cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(cursor)
            cursor = str(next_cursor)

        logger.info(
            "Fetched %d Steam reviews for %s (%d).",
            len(collected),
            app_name,
            appid,
        )
        return collected

    def _request_page(
        self,
        client: httpx.Client,
        appid: int,
        cursor: str,
    ) -> dict[str, Any] | None:
        input_payload = {
            "appid": appid,
            "filter": 1,
            "languages": ["english"],
            "num_per_page": _PAGE_SIZE,
            "cursor": cursor,
            "purchase_type": 1,
        }
        params = {"input_json": json.dumps(input_payload)}

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = client.get(_STEAM_REVIEWS_URL, params=params)
            except httpx.RequestError as exc:
                if attempt == _MAX_RETRIES:
                    logger.warning(
                        "Steam request failed for appid=%d after %d tries: %s",
                        appid,
                        _MAX_RETRIES,
                        exc,
                    )
                    return None
                delay = _BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
                logger.warning(
                    "Steam request error for appid=%d (attempt %d/%d): %s. Retrying in %.1fs.",
                    appid,
                    attempt,
                    _MAX_RETRIES,
                    exc,
                    delay,
                )
                time.sleep(delay)
                continue

            if response.status_code == 429 or response.status_code >= 500:
                if attempt == _MAX_RETRIES:
                    logger.warning(
                        "Steam API returned HTTP %d for appid=%d after %d tries; giving up on app.",
                        response.status_code,
                        appid,
                        _MAX_RETRIES,
                    )
                    return None
                delay = _BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
                logger.warning(
                    "Steam API returned HTTP %d for appid=%d (attempt %d/%d). Retrying in %.1fs.",
                    response.status_code,
                    appid,
                    attempt,
                    _MAX_RETRIES,
                    delay,
                )
                time.sleep(delay)
                continue

            if response.status_code >= 400:
                logger.warning(
                    "Steam API returned HTTP %d for appid=%d; skipping app.",
                    response.status_code,
                    appid,
                )
                return None

            try:
                return response.json()
            except ValueError as exc:
                logger.warning(
                    "Invalid JSON from Steam API for appid=%d: %s",
                    appid,
                    exc,
                )
                return None

        return None

