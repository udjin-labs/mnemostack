# Attribution: post-compaction replay in universal_hook.py

Adapted pattern, no verbatim code. Licence of all sources: Apache-2.0 (checked from each repository's LICENSE at the
pinned revision; neither revision has a NOTICE or NOTICE.md file). Mnemostack is Apache-2.0. No new dependency.

| Upstream | Revision | Path | Used |
|---|---|---|---|
| ReflexioAI/claude-smart | e7d5213d12cc0b9260ded4953a9aab82b6361a16 | plugin/src/claude_smart/events/session_start.py (`handle`) | Treat `SessionStart` with `source == "compact"` as the point where delivered rules left the model context; session ID guard; `hookSpecificOutput` envelope with `hookEventName: SessionStart` and `additionalContext`. |
| ReflexioAI/claude-smart | e7d5213d12cc0b9260ded4953a9aab82b6361a16 | plugin/src/claude_smart/context_inject.py (`emit_context`) | Keep the recovery for a later attempt when it could not complete: here the replay stays for later compactions of the same turn. |
| ReflexioAI/reflexio | edeba1e87b15c7b16f914d69749156bf714b4cb1 | reflexio/server/services/retrieval/session_dedup.py | Not used. |

## Modifications

- Upstream resets a server-side per-session dedup on compaction and re-serves at the next search, including its
  PreToolUse search. This bridge has no dedup (every prompt calls `before_action` against the current store) and
  no PreToolUse hook, so a reset would be dead code. Instead the compaction hook itself re-sends the open turn's
  delivered guidance.
- Mnemostack stays authoritative: the replay is sent only while a content-free fingerprint of the engine's practice
  lifecycle (`list_practices`: id, scope, status, latest version, suppression, override) equals the one taken
  right after delivery, and only if every delivered `(practice_id, version)` was current then. Otherwise nothing is
  sent and the replay is dropped for that turn. Identity, scope, versions and withdrawal are never decided here.
- Per-session bridge state keeps parallel sessions independent. No model call and no decision record at compaction.

## Left out

- `session_dedup.py` (in-process served-item cache): no dedup exists in this bridge, so nothing to reset; adding
  one would make compaction recovery necessary rather than fix it.
- Stall banner, publish outbox, search adapter, request IDs and citation registry from claude-smart: tied to its
  Reflexio server and telemetry, outside this scope.
