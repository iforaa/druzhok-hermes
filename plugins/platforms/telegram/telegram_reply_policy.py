"""Reply quote policy for Telegram end-user chats."""

from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from plugins.platforms.telegram.adapter import TelegramAdapter


def suppress_private_reply_quote(
    adapter: "TelegramAdapter", chat_id: Optional[str], metadata: Optional[dict[str, Any]],
) -> bool:
    """Ordinary private chats omit quotes; topic lanes retain configured anchors."""
    if not chat_id or not str(chat_id).isdecimal() or int(chat_id) <= 0:
        return False
    if (adapter._metadata_thread_id(metadata) is not None
            or adapter._metadata_direct_messages_topic_id(metadata) is not None
            or adapter._dm_topic_fallback(metadata)):
        return False
    from hermes_cli.config import cfg_get, load_config_readonly  # published plugin API

    value = cfg_get(load_config_readonly(), "display", "end_user_mode", default=False)
    return value is True or str(value).strip().lower() in {"1", "true", "yes", "on"}
