"""Keyed, format-preserving permutation of decimal digit strings.

A part number such as ``XYZ1234567`` must become another plausible part
number with the same length, the same fake value wherever it appears, and no
two originals may collide. A small balanced Feistel network over base-10
halves gives exactly that: it is a bijection on the set of digit strings of a
given length, it is deterministic for a given key, and without the key the
original cannot be recovered from the output.

Example:
    >>> permuter = DigitPermuter("secret")
    >>> fake = permuter.permute("123456", domain="part")
    >>> len(fake) == 6 and fake != "123456"
    True
    >>> permuter.permute("123456", domain="part") == fake  # deterministic
    True
"""

from __future__ import annotations

import hashlib
import hmac

# Eight rounds is plenty for a non-cryptographic-strength, but key-dependent,
# shuffle of short identifiers.
_ROUNDS = 8


class DigitPermuter:
    """Permute fixed-length digit strings with a secret key.

    Args:
        secret_key: Private key from the anonymization configuration. The
            same key always produces the same mapping, so re-runs and later
            files stay consistent.
    """

    def __init__(self, secret_key: str) -> None:
        if not secret_key:
            raise ValueError("secret_key must not be empty")
        self._key = secret_key.encode("utf-8")

    def _round_value(self, domain: str, length: int, round_index: int, half: int, modulus: int) -> int:
        """Return the keyed round function F(half) reduced to ``modulus``."""
        message = f"{domain}|{length}|{round_index}|{half}".encode("utf-8")
        digest = hmac.new(self._key, message, hashlib.sha256).digest()
        return int.from_bytes(digest[:8], "big") % modulus

    def permute(self, digits: str, domain: str = "default") -> str:
        """Return the fake digit string for ``digits``.

        Args:
            digits: A string of ASCII digits (length 1 or more).
            domain: Name that separates independent mappings (e.g. "part"
                and "supplier" never share a permutation).

        Returns:
            A digit string of the same length (a bijection per length and
            domain).
        """
        if not digits.isdigit() or not digits.isascii():
            raise ValueError(f"not a digit string: {digits!r}")
        length = len(digits)
        if length == 1:
            # One digit: a keyed rotation by a non-zero offset (bijective).
            offset = 1 + self._round_value(domain, 1, 0, 0, 9)
            return str((int(digits) + offset) % 10)
        left_len = length // 2
        right_len = length - left_len
        left, right = int(digits[:left_len]), int(digits[left_len:])
        left_mod, right_mod = 10 ** left_len, 10 ** right_len
        # Alternate halves; sizes alternate too so unbalanced lengths still
        # give a bijection (each round is invertible on its own).
        for round_index in range(_ROUNDS):
            if round_index % 2 == 0:
                left = (left + self._round_value(domain, length, round_index, right, left_mod)) % left_mod
            else:
                right = (right + self._round_value(domain, length, round_index, left, right_mod)) % right_mod
        # A permutation can have fixed points (probability about 1 / 10**n).
        # They are kept so the mapping stays a bijection; the leak scan
        # reports any value that came out unchanged.
        return f"{left:0{left_len}d}{right:0{right_len}d}"
