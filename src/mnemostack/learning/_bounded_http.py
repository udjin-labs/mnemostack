"""Bounded HTTP response reading for the Learning adapters."""

from __future__ import annotations

import http.client
import io
import socket
import time
from collections.abc import Callable
from typing import Any, cast

from ._analysis import _json

_MAX_BODY = 64 * 1024
_MAX_WIRE = 96 * 1024


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    return remaining


class _HTTPStatus(OSError):
    """A complete non-200 status line; carries only the numeric status, never body text."""

    def __init__(self, status: int) -> None:
        super().__init__()
        self.status = status


class _DeadlineReader(io.RawIOBase):
    def __init__(self, connection: socket.socket, deadline: float) -> None:
        self._connection = connection
        self._deadline = deadline
        self._budget = _MAX_WIRE

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        if not self._budget:
            raise OSError
        self._connection.settimeout(_remaining(self._deadline))
        read = self._connection.recv_into(buffer, min(len(buffer), self._budget))
        self._budget -= read
        return read

    def makefile(self, mode: str) -> io.BufferedReader:
        if mode != "rb":
            raise OSError
        return io.BufferedReader(self)


def _read_response(connection: socket.socket, deadline: float, *, max_body: int = _MAX_BODY,
                   on_reply: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    # HTTPResponse only uses its socket argument's makefile("rb").
    reader = cast(socket.socket, _DeadlineReader(connection, deadline))
    with http.client.HTTPResponse(reader, method="POST") as response:
        response.begin()
        if response.status != 200:
            raise _HTTPStatus(response.status)
        if response.getheader("Content-Encoding") not in (None, "identity"):
            raise OSError
        lengths = response.headers.get_all("Content-Length", [])
        encodings = response.headers.get_all("Transfer-Encoding", [])
        if (len(lengths) > 1 or (encodings and (lengths or len(encodings) != 1 or not response.chunked))
                or (lengths and (not lengths[0].isascii() or not lengths[0].isdigit()
                                 or len(lengths[0]) > 6 or int(lengths[0]) > max_body))):
            raise OSError
        raw = response.read(max_body + 1)
        if len(raw) > max_body or (lengths and len(raw) != int(lengths[0])):
            raise OSError
        _remaining(deadline)
        reply = _json(raw)
        if on_reply is not None:
            on_reply(reply)
        _remaining(deadline)
        return reply
