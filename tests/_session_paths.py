"""Point network paths recorded in a copied lab session at the copy."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path


def network_path_rewriter(session: Path, source: Path) -> Callable[[str], str]:
    """Return a function replacing any UNC location of ``source`` with ``session``.

    A location is any host and share path that ends in the last two folders of
    ``source``, written plainly or with JSON-escaped backslashes. The server is
    matched by shape, so no real address is stored in the repository.
    """

    rules = []
    for separator in ("\\", "\\\\"):
        sep = re.escape(separator)
        segment = r"""[^\\/"'\r\n]+"""
        tail = sep.join(re.escape(part) for part in source.parts[-2:])
        pattern = re.compile(rf"(?<!\\){sep}{sep}{segment}(?:{sep}{segment})*?{sep}{tail}")
        rules.append((pattern, str(session).replace("\\", separator)))

    def rewrite(text: str) -> str:
        for pattern, target in rules:
            text = pattern.sub(lambda _match, target=target: target, text)
        return text

    return rewrite
