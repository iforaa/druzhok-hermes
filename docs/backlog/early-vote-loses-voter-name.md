---
worth: later
where: plugins/platforms/telegram/telegram_polls.py
added: 2026-12-14
---
# a vote processed before the poll is recorded loses the voter's name

A `poll_answer` handled before the `sendPoll` response is written to the store hits an unknown poll id and
is ignored, so that voter's name is lost (the later `poll` update still brings the right counts). The host
delivers votes on the bot's next wake, so in practice the poll is always recorded first. From PR #36's third
revmux round. Worth it only if votes start arriving live while the send is still in flight.
