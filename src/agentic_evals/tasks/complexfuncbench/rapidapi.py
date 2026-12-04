"""Optional response-based match against the live booking-com15 RapidAPI.

Reimplements ``utils/rapidapi.py`` and ``CompareFCBase.response_based``
(Section 3.1, "response-based match"). Off unless the task enables it and
``RAPID_API_KEY`` is set. Upstream reads the same variable; without it every
request fails, so the match never succeeds. The parameters are sent as
``requests`` sends them (``str`` of each value, ``None`` dropped), not as
httpx would encode booleans.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
from typing import Any

import httpx

ENV_KEY = "RAPID_API_KEY"
ATTEMPTS = 3
DELAY_SECONDS = 2.0


def api_key() -> str | None:
    return os.environ.get(ENV_KEY) or None


def _query_params(arguments: dict[str, Any]) -> list[tuple[str, str]]:
    params: list[tuple[str, str]] = []
    for key, value in arguments.items():
        if value is None:
            continue
        if isinstance(value, list):
            params.extend((key, str(item)) for item in value)
        else:
            params.append((key, str(value)))
    return params


class RapidAPI:
    def __init__(self, info: dict[str, Any], key: str, client: httpx.AsyncClient | None = None) -> None:
        self.name_to_url: dict[str, str] = info["name_to_url"]
        self.path_params: list[str] = info["path_params"]
        self.headers = {"X-RapidAPI-Key": key, "X-RapidAPI-Host": info["host"]}
        self.client = client

    async def _once(self, call: dict[str, Any]) -> Any:
        url = self.name_to_url[call["name"]]
        arguments = copy.deepcopy(call["arguments"])
        path = {name: arguments.pop(name) for name in self.path_params if f"{{{name}}}" in url and name in arguments}
        url = url.format(**path)
        for key, value in arguments.items():
            if key == "legs":
                arguments[key] = json.dumps(value, ensure_ascii=False)
        try:
            if self.client is not None:
                response = await self.client.get(url, headers=self.headers, params=_query_params(arguments))
            else:
                async with httpx.AsyncClient(timeout=60) as client:
                    response = await client.get(url, headers=self.headers, params=_query_params(arguments))
        except httpx.HTTPError:
            return None
        if response.status_code != 200:
            return None
        body = response.json()
        if body["status"] == True:
            body.pop("timestamp", None)
            if "data" in body:
                body = body["data"]
        return body

    async def call(self, call: dict[str, Any]) -> Any:
        """Reply data, or ``None`` after three failed attempts (upstream ``@retry(max_attempts=3)``)."""
        result = None
        for attempt in range(ATTEMPTS):
            result = await self._once(call)
            if result is not None:
                return result
            if attempt + 1 < ATTEMPTS:
                await asyncio.sleep(DELAY_SECONDS)
        return result

    async def responses_match(self, predict: dict[str, Any], golden: dict[str, Any]) -> bool:
        try:
            first = await self.call(predict)
            if first == {}:
                return False
            second = await self.call(golden)
        except Exception:  # noqa: BLE001 - upstream returns False on any error
            return False
        if first is None or second is None:
            return False
        return first == second
