"""Stream the text of an answer while the model is still writing its JSON reply.

The answer prompt asks for ``{"found": true, "answer": "..."}``. Printing raw tokens
would show the JSON itself, so ``AnswerFieldStream`` watches the reply as it grows and
hands back only the characters of the ``answer`` string, decoded (``\\n``, ``\\"``,
``\\u00e9`` ...), as soon as they are complete. Escapes split across chunks are held
back until the rest arrives.

The full reply is still parsed at the end; this class only drives the live display.
"""

import json
import re

ODD_SPACES = re.compile(r"[\u00a0\u2007\u2009\u202f]")
_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


def normalize_spaces(text: str) -> str:
    """Models put no-break and narrow spaces inside numbers (e.g. between "94.83" and
    "billion"). They look like spaces but break text search and some Windows consoles."""
    return ODD_SPACES.sub(" ", text)


class AnswerFieldStream:
    def __init__(self, field: str = "answer"):
        self._start_re = re.compile(r'"' + re.escape(field) + r'"\s*:\s*"')
        self._buffer = ""
        self._pos = 0  # next unread character of the field's value
        self._state = "seek"  # seek -> value -> done

    @property
    def done(self) -> bool:
        return self._state == "done"

    def feed(self, chunk: str) -> str:
        """Add the next piece of the reply; return newly decoded answer text (may be "")."""
        self._buffer += chunk
        if self._state == "seek":
            match = self._start_re.search(self._buffer)
            if not match:
                return ""
            self._state, self._pos = "value", match.end()
        if self._state == "done":
            return ""
        return normalize_spaces(self._read_value())

    def _read_value(self) -> str:
        out: list[str] = []
        buf, i = self._buffer, self._pos
        while i < len(buf):
            ch = buf[i]
            if ch == '"':
                self._state = "done"
                i += 1
                break
            if ch != "\\":
                out.append(ch)
                i += 1
                continue
            decoded, used = self._escape(buf, i)
            if used == 0:  # incomplete escape: wait for the next chunk
                break
            out.append(decoded)
            i += used
        self._pos = i
        return "".join(out)

    @staticmethod
    def _escape(buf: str, i: int) -> tuple[str, int]:
        """Decode the escape starting at ``buf[i]`` (a backslash): (text, length) or ("", 0)."""
        if i + 1 >= len(buf):
            return "", 0
        kind = buf[i + 1]
        if kind != "u":
            return _ESCAPES.get(kind, kind), 2
        if i + 6 > len(buf):
            return "", 0
        try:
            code = int(buf[i + 2 : i + 6], 16)
        except ValueError:  # not a real escape: show it as written
            return buf[i : i + 6], 6
        if 0xD800 <= code <= 0xDBFF:  # high surrogate: needs its low half
            if i + 12 > len(buf):
                return "", 0
            try:
                return json.loads('"' + buf[i : i + 12] + '"'), 12
            except ValueError:
                return "\ufffd", 6
        return chr(code), 6
