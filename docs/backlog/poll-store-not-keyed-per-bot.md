---
worth: later
where: plugins/platforms/telegram/telegram_polls.py:195
added: 2026-12-14
---
# poll store is per profile home, not per bot

`poll_store` keeps one `telegram_polls.json` per profile home, not per bot id. If an operator swaps a
profile's bot token, the new bot's `telegram_poll list/results` shows polls the old bot sent (it cannot stop
them: Telegram refuses another bot's poll). Surfaced in the polls PR #36 review. Worth it only if token
swaps on a live profile become a thing; today a bot keeps its token for life.
