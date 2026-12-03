"""Host notifications. The dashboard's Approvals panel always receives them (via the event hub);
if NOTIFY_WEBHOOK_URL is set, a Slack- or Discord-compatible webhook gets a message too."""

from __future__ import annotations

import json
import logging
import threading
import urllib.request

from ..core import AppContext

log = logging.getLogger("app.notify")


def _post(url: str, text: str) -> None:
    body = json.dumps({"text": text, "content": text}).encode()  # Slack reads "text", Discord "content"
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=10).close()
    except Exception as e:  # notification failure must never break the kiosk
        log.warning("webhook notification failed: %s", e)


def notify(ctx: AppContext, kind: str, text: str, payload: dict | None = None) -> None:
    ctx.hub.publish(kind, {"message": text, **(payload or {})})
    url = ctx.settings.notify_webhook_url
    if url:
        threading.Thread(target=_post, args=(url, f"{text}\n{ctx.settings.public_base_url}/#/approvals"), daemon=True).start()
