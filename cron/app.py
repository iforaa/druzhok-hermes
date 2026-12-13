"""Opt-in app reminder delivery through the tenant's host hook."""

from datetime import UTC, datetime

from gateway.platforms._shared import get_scoped_secret


def enabled() -> bool:
    return get_scoped_secret("DRUZHOK_APP_DELIVERY") == "1"


def origin(chat_id: str) -> dict[str, str]:
    from persistence_assembly import open_persistence, profile_scope

    with open_persistence(profile_scope()) as store:
        # A display resume returns at most 100 segments. Continue from each
        # verified ancestor without crossing a fork, reset or delegate edge.
        root = chat_id
        seen = set()
        while root not in seen:
            seen.add(root)
            root = store.lineage.resume_lineage_ids(root)[0]
    return {"platform": "app", "chat_id": str(root)}


def deliver(job_id: str, job_name: str, chat_id: str | None, text: str) -> str | None:
    import httpx

    url = get_scoped_secret("DRUZHOK_APP_DELIVERY_URL", "").strip()
    key = get_scoped_secret("OPENAI_API_KEY", "").strip()
    if not url or not key:
        return "app delivery requires DRUZHOK_APP_DELIVERY_URL and OPENAI_API_KEY"
    if not text:
        return "app delivery requires non-empty text"
    payload = {
        "job_id": job_id,
        "job_name": job_name,
        "text": text,
        "session_id": chat_id or None,
        "at": datetime.now(UTC).isoformat(),
    }
    try:
        response = httpx.post(url, headers={"Authorization": f"Bearer {key}"}, json=payload,
                              timeout=75, follow_redirects=False)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        return f"app delivery failed: {type(exc).__name__}"
    return None if response.is_success else f"app delivery failed: HTTP {response.status_code}"
