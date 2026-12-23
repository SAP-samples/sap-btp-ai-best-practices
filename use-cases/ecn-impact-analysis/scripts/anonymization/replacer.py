"""The ordered text-replacement engine shared by data, PDFs and repository files.

Every string that is published (a workbook cell, a JSON key or value, a PDF
text span, a line of code, a file name) goes through ``TextAnonymizer.apply``.
Because all surfaces use the same rules and the same keyed permutations, a
part number in a test assertion, in the BOM workbook and in the ECN JSON is
rewritten to the same fake value.

Passes, in order (each pass sees the output of the previous one):
    1. private e-mail addresses      -> ``first.last@example.com`` / ``userNNN@example.com``
    2. person names (all variants)   -> generated ``Last, First`` names
    3. supplier names                -> ``SUPPLIER NN <legal form>``
    4. literal terms                 -> configured replacements (company, plants, brands)
    5. model-family codes            -> configured / generated codes
    6. short codes                   -> configured replacements, only as whole tokens
    7. digit rules                   -> keyed digit permutation inside matched part numbers
    8. plain numeric materials       -> keyed digit permutation of harvested numbers

Example:
    >>> anonymizer = TextAnonymizer(config, store, harvest_result)   # doctest: +SKIP
    >>> anonymizer.apply("Replace XYZ1234567 at plant P1")           # doctest: +SKIP
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .config import AnonymizationConfig, DigitRule, LiteralRule
from .digits import DigitPermuter
from .harvest import HarvestResult
from .mapping import MappingStore

_ALNUM_BEFORE = r"(?<![A-Za-z0-9])"
_ALNUM_AFTER = r"(?![A-Za-z0-9])"
_LETTER_BEFORE = r"(?<![A-Za-zÀ-ÿ])"
_LETTER_AFTER = r"(?![A-Za-zÀ-ÿ])"


def _match_case(original: str, replacement: str) -> str:
    """Return ``replacement`` in the case style of ``original`` (lower, upper, or as written)."""
    if original.islower():
        return replacement.lower()
    if original.isupper():
        return replacement.upper()
    return replacement


def _alternation(values: Iterable[str]) -> str:
    """Regex alternation of literal values, longest first so prefixes never win."""
    ordered = sorted({v for v in values if v}, key=lambda v: (-len(v), v))
    return "|".join(re.escape(v) for v in ordered)


@dataclass(frozen=True)
class _CompiledLiteral:
    """A literal rule with its compiled pattern and a cheap pre-check."""

    pattern: re.Pattern[str]
    needle: str
    ignore_case: bool
    target: str


def _compile_literal(rule: LiteralRule) -> _CompiledLiteral:
    """Compile one ``LiteralRule`` honouring case and boundary settings."""
    body = re.escape(rule.source)
    if rule.boundary == "alnum":
        body = _ALNUM_BEFORE + body + _ALNUM_AFTER
    flags = re.IGNORECASE if rule.ignore_case else 0
    needle = rule.source.lower() if rule.ignore_case else rule.source
    return _CompiledLiteral(re.compile(body, flags), needle, rule.ignore_case, rule.target)


_DICTIONARY = Path("/usr/share/dict/words")


@lru_cache(maxsize=1)
def common_words() -> frozenset[str]:
    """Lower-case common words (system dictionary entries written in lower case).

    A surname that is also a common word ("Martin", "Engineering" from a
    malformed record) is never replaced on its own, or ordinary text would be
    rewritten. Returns an empty set when no dictionary is installed.
    """
    if not _DICTIONARY.exists():
        return frozenset()
    words = _DICTIONARY.read_text(encoding="utf-8", errors="ignore").split()
    return frozenset(word for word in words if word.islower())


def person_variants(original: str, fake: str) -> list[tuple[str, str]]:
    """Return (original form, fake form) pairs for one person.

    Args:
        original: ``"Last, First"`` or a free form name.
        fake: ``"Last, First"`` fake name.

    Returns:
        Pairs covering ``Last, First``, ``First Last``, upper-case forms,
        ``F.LAST`` initials, ``first.last`` (mail/file names) and the bare
        surname (5+ letters, not a common word). HTML-escaped apostrophes are
        unescaped too.
    """
    pairs: list[tuple[str, str]] = []
    fake_last, _, fake_first = fake.partition(", ")
    for form in {original, html.unescape(original)}:
        if ", " not in form:
            pairs.append((form, f"{fake_first} {fake_last}"))
            continue
        last, _, first = form.partition(", ")
        pairs += [
            (form, fake),
            (f"{first} {last}", f"{fake_first} {fake_last}"),
            (f"{last}, {first}".upper(), fake.upper()),
            (f"{first} {last}".upper(), f"{fake_first} {fake_last}".upper()),
            (f"{first[:1]}.{last}".upper(), f"{fake_first[:1]}.{fake_last}".upper()),
            (f"{first}.{last}".lower().replace(" ", ""), f"{fake_first}.{fake_last}".lower()),
        ]
        if len(last) >= 5 and last.lower() not in common_words():
            pairs += [(last, fake_last), (last.upper(), fake_last.upper())]
    return [(o, f) for o, f in pairs if o]


class TextAnonymizer:
    """Apply every configured rule to strings.

    Args:
        config: The private configuration.
        store: The persistent mapping (extended when new e-mails appear).
        harvest: Values collected from the source data.
    """

    def __init__(self, config: AnonymizationConfig, store: MappingStore, harvest: HarvestResult) -> None:
        self._config = config
        self._store = store
        self._permuter = DigitPermuter(config.secret_key)
        self._cache: dict[str, str] = {}

        # 1. e-mail addresses on private domains.
        domains = _alternation(config.harvest.private_email_domains)
        self._email = (
            re.compile(r"[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)*(?:" + domains + r")(?![A-Za-z0-9.-]*[A-Za-z0-9])", re.IGNORECASE)
            if domains else None
        )

        # 2. people: every variant of every harvested person, one alternation.
        # Fake surnames must never equal a real surname of the data, or the
        # output would show (and the leak scan would flag) a real name.
        real_surnames = {p.partition(", ")[0].lower() for p in harvest.people | set(store.people)}
        real_surnames |= {p.split()[-1].lower() for p in harvest.people if ", " not in p and p.split()}
        for person in sorted(harvest.people):
            store.person(person, avoid_surnames=real_surnames)
        self._person_pairs: dict[str, str] = {}
        self._mail_locals: dict[str, str] = {}
        for original, fake in store.people.items():
            for form, replacement in person_variants(original, fake):
                self._person_pairs.setdefault(form, replacement)
                if "." in form and form.islower():
                    self._mail_locals[form] = replacement
        # Source spellings ("Doe , Jane", "J.DOE", "Jane DoeAdministrator") map
        # to the fake of their canonical person.
        for alias, canonical in harvest.aliases.items():
            fake = store.people.get(canonical)
            if fake:
                last, _, first = fake.partition(", ")
                self._person_pairs.setdefault(alias, fake if "," in alias else f"{first} {last}")
        names = _alternation(self._person_pairs)
        # Right boundary: no LOWER-case letter, so a role glued to a name
        # ("DoeAdministrator") still matches while "Doering" does not.
        self._people = re.compile(_LETTER_BEFORE + "(?:" + names + ")" + r"(?![a-zà-ÿ])") if names else None

        # 3. suppliers: exact names, whole tokens.
        for supplier in sorted(harvest.suppliers):
            store.supplier(supplier)
        suppliers = _alternation(store.suppliers)
        self._suppliers = re.compile(_ALNUM_BEFORE + "(?:" + suppliers + ")" + _ALNUM_AFTER) if suppliers else None

        # 4. literal terms, in configuration order.
        self._literals = [_compile_literal(rule) for rule in config.literals]

        # 5. model families: configured fixed codes, then generated ones.
        families = config.model_families
        for code in sorted(harvest.families):
            if code not in store.families:
                if code in families.fixed:
                    store.families[code] = families.fixed[code]
                else:
                    used = set(store.families.values())
                    number = 1
                    while f"{families.generated_prefix}{number:02d}" in used:
                        number += 1
                    store.families[code] = f"{families.generated_prefix}{number:02d}"
        family_codes = _alternation(store.families)
        self._families = (
            re.compile(_ALNUM_BEFORE + "(" + family_codes + r")(?![0-9])", re.IGNORECASE) if family_codes else None
        )
        # Marketing spelling of the same code with a dash ("A1-23" for "A123");
        # only known families are replaced, so material grades stay untouched.
        dashed = _alternation(f"{code[:2]}-{code[2:]}" for code in store.families)
        self._dashed_families = (
            re.compile(_ALNUM_BEFORE + "(" + dashed + r")(?![0-9])", re.IGNORECASE) if dashed else None
        )

        # 6. short codes as whole tokens.
        self._codes = [_compile_literal(rule) for rule in config.codes]

        # 7. digit rules.
        self._digit_rules = [
            (rule, re.compile(rule.pattern, re.IGNORECASE if rule.ignore_case else 0)) for rule in config.digit_rules
        ]

        # 8. harvested plain numeric material numbers.
        self._numbers = frozenset(harvest.numbers)
        length = config.harvest.number_length
        self._number_pattern = re.compile(r"(?<![0-9A-Za-z])(\d{" + str(length) + r"})") if self._numbers else None

    # ----------------------------------------------------------------- passes
    def _replace_email(self, match: re.Match[str]) -> str:
        """Fake one private address, reusing a fake person's name when it is known."""
        address = match.group(0)
        local = address.split("@", 1)[0].lower()
        if local in self._mail_locals:
            return self._mail_locals[local] + "@example.com"
        return self._store.email(address)

    def _replace_family(self, match: re.Match[str]) -> str:
        """Replace a model-family code keeping its case style."""
        code = match.group(1)
        return _match_case(code, self._store.families[code.upper()])

    def _replace_dashed_family(self, match: re.Match[str]) -> str:
        """Replace ``A1-23`` with the dashed form of the family's replacement."""
        text = match.group(1)
        target = self._store.families[text.replace("-", "").upper()]
        return _match_case(text, f"{target[:2]}-{target[2:]}")

    def _digit_replacer(self, rule: DigitRule) -> Callable[[re.Match[str]], str]:
        """Return the ``re.sub`` callback for one digit rule."""

        def replace(match: re.Match[str]) -> str:
            digits = match.group("digits")
            if digits in rule.skip_digits:
                return match.group(0)
            parts: list[str] = []
            cursor = match.start()
            for name in ("prefix", "digits", "letter"):
                if name not in match.re.groupindex or match.group(name) is None:
                    continue
                start, end = match.span(name)
                parts.append(match.string[cursor:start])
                value = match.group(name)
                if name == "digits":
                    parts.append(self._permuter.permute(value, rule.name))
                else:
                    mapping = rule.prefix_map if name == "prefix" else rule.letter_map
                    parts.append(_match_case(value, mapping.get(value.upper(), value)))
                cursor = end
            parts.append(match.string[cursor:match.end()])
            return "".join(parts)

        return replace

    def _replace_number(self, match: re.Match[str]) -> str:
        """Permute a harvested numeric material number; leave other numbers alone."""
        value = match.group(1)
        if value not in self._numbers:
            return value
        # Keep the first digit: a fake with a leading zero would lose it in
        # numeric Excel cells and stop matching the same number stored as text.
        return value[0] + self._permuter.permute(value[1:], "material_number")

    # ------------------------------------------------------------------ public
    def apply(self, text: str) -> str:
        """Return ``text`` with every rule applied (results are cached per input)."""
        if not text or text.isspace():
            return text
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        result = text
        if self._email is not None and "@" in result:
            result = self._email.sub(self._replace_email, result)
        if self._people is not None:
            result = self._people.sub(lambda m: self._person_pairs[m.group(0)], result)
        if self._suppliers is not None:
            result = self._suppliers.sub(lambda m: self._store.suppliers[m.group(0)], result)
        lowered = result.lower()
        for literal in self._literals:
            if literal.needle in (lowered if literal.ignore_case else result):
                result = literal.pattern.sub(lambda _m, t=literal.target: t, result)
                lowered = result.lower()
        if self._families is not None:
            result = self._families.sub(self._replace_family, result)
        if self._dashed_families is not None and "-" in result:
            result = self._dashed_families.sub(self._replace_dashed_family, result)
        for code in self._codes:
            if code.needle in result:
                result = code.pattern.sub(lambda _m, t=code.target: t, result)
        for rule, pattern in self._digit_rules:
            result = pattern.sub(self._digit_replacer(rule), result)
        if self._number_pattern is not None:
            result = self._number_pattern.sub(self._replace_number, result)
        self._cache[text] = result
        return result

    def apply_filename(self, name: str) -> str:
        """Apply the file-name-only literals, then the common rules, to one path segment."""
        result = name
        for literal in (_compile_literal(rule) for rule in self._config.repository.filename_literals):
            result = literal.pattern.sub(lambda _m, t=literal.target: t, result)
        return self.apply(result)
