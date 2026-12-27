# Reconfigure a socket client (learning options)

`reconfigure_socket_client.py` is a single stdlib file. To use it on a host,
copy only this file there. No package is needed. It works only on an existing
single-project socket client of Claude Code or Antigravity. That client needs
a private `client.json` with `engine_socket`, `human_attribution: true` and
`interactive_executable`, an existing `state_directory`, and exactly two
native hooks of this form:

    /usr/bin/python3 -IB /ABS/private/bin/client_hook.py --config /ABS/client.json --event EVENT

It changes only the options you name: `--learn-opening`, `--outcomes`
(`outcomes_enabled`) and `--trials` (`trial_enabled`), each `on` or `off`.
An omitted option keeps its current value, and every other key stays as it
is. `--learn-opening` in the two hook commands follows `learn_opening`; the
other options do not change the commands. `patch_excerpts` and
`verify_edit_files` are never changed. Turning outcomes off while
`patch_excerpts` is on is refused. The bundle's own `client_hook.py` is
parsed, not run, to check that it handles this client's two events and, if
outcomes are wanted, supports outcomes for this client. Server-side
permission for outcomes and trials is managed separately. Both commands are also pinned to a new read-only (0500/0400)
sibling of the old bin directory, `<bin>-<16 hex>`, which holds
`client_hook.py`, `universal_hook.py`, `remote_engine.py` and
`interactive_launch.py` from the reviewed bundle. The old bin directory is
not changed, so a restore can switch back to it.

Hook files:
- Claude Code: `PROJECT/.claude/settings.local.json`, `hooks[event][group].hooks`.
- Antigravity: `HOME/.gemini/config/hooks.json`, `mnemostack-learning[event]`.
  Give `--home` explicitly.

## Use

    python3 -IB reconfigure_socket_client.py preview --client claude-code \
      --config /ABS/client.json --learn-opening on \
      --bundle /ABS/runtime --bundle-sha256 <sha256 of runtime/SHA256SUMS>
    # read the plan, then apply with the same options:
    python3 -IB reconfigure_socket_client.py apply ... --approve <digest>
    # undo:
    python3 -IB reconfigure_socket_client.py restore --backup /ABS/BACKUP
    python3 -IB reconfigure_socket_client.py restore --backup /ABS/BACKUP [--allow-reactivation] --approve <digest>

With no option named, preview reports `unchanged` when the hooks already
point at the stage of the same bundle; otherwise it plans a pure re-pin.
Before and after writing, the real loader of the target bin must load the
config with exactly the planned settings: `learn_opening`, outcomes,
trials, `patch_excerpts` and events. A restore preview lists `reactivates`,
the options it would switch back on, and `deactivates`. When `reactivates`
is not empty, the restore needs `--allow-reactivation` as well as the
digest, and the list is part of that digest. Backups made by earlier
versions can still be restored.

`--bundle` is the root of the reviewed runtime (`package_runtime.py` layout,
`integrations/learning-development/*.py`). `--bundle-sha256` is the digest
of the approved `SHA256SUMS`. There is no option to skip this check.

Output is one JSON object. Exit codes: 0 done or unchanged, 2 refused (no
change), 1 failed (rolled back).

## Guarantees

- Project root. For Claude Code the root must still be a trusted real
  directory, because its settings file lives under it. For Antigravity the
  root is only the authorized project identifier, so its mode is not checked.
  This allows a WSL DrvFs mount, which shows mode 0777. It must still be the
  exact canonical path of an existing directory. It must not overlap the
  config, the config directory, the old bin, the stage, the approved runtime
  or the state directory. The tool never reads, writes, runs or copies
  anything under an Antigravity root. Its `st_dev`/`st_ino` are part of the
  approval digest, and restore checks the root again (path, identity,
  overlaps) before it writes.

- `preview`, and `restore` without `--approve`, only read files.
- A change needs `--approve` with the digest of the current plan. That
  digest covers the config, the hook file, the bundle and the stage. If any
  of them changed after the preview, the apply is refused.
- The tool refuses to run in these cases:
  - it runs as root;
  - a file is a symlink, has more than one link, or is owned by someone
    else;
  - a file or its directory is writable by others;
  - the config file is not private;
  - the client uses a router or launcher option;
  - a hook names the config in any form other than the two exact commands;
  - the hooks and the config disagree;
  - the client state has queued or running jobs, or a worker holds
    `engine.lock`. The tool holds that lock while it writes.
- Inside the JSON hook file, only the two encoded command strings change.
  The rest of the file stays byte for byte.
- Before writing, the tool saves backups (0600) of the old config and hook
  file, plus a manifest, under `<config dir>/reconfigure-socket-backups/`.
  The new config is written to a temporary file first, and the loader of
  the target bin checks it there. File modes stay the same. If any step
  fails, the changes already made are undone. A restore puts the exact old
  bytes back only when both files still hold what apply wrote.
- Read-only private layout: if the bin parent or the config directory is
  your own directory without owner write (for example 0500), apply adds
  only the owner write bit to that directory while it changes files, and
  restore does the same for the config directory. Each such directory is
  set back to its exact original mode on every exit, including errors and
  SIGTERM, SIGHUP or SIGINT. Preview never changes modes. Other directories
  are not changed, and their checks stay the same.
- The tool runs nothing in the background, opens no network connection and
  reads no secrets.
