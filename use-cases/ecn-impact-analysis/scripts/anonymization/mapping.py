"""Persistent original-to-fake mapping (the private re-identification key).

Generated replacements (people, e-mail addresses, suppliers, model families)
are stored in ``mapping.json`` next to the private configuration so that a
later run produces exactly the same fakes. Digit permutations need no storage:
they are recomputed from the secret key.

The file re-identifies the data. It lives in the git-ignored work folder and
must never be published.

Example:
    >>> store = MappingStore.load(Path("data/anonymization/mapping.json"))  # doctest: +SKIP
    >>> store.person("Doe, Jane")                                            # doctest: +SKIP
    'Weber, Anna'
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

# Generic, culturally mixed name pools. Combinations are assigned in order, so
# up to len(FIRST_NAMES) * len(LAST_NAMES) distinct people are supported.
FIRST_NAMES = (
    "Anna", "Ben", "Clara", "David", "Elena", "Felix", "Grace", "Hugo", "Ines", "Jonas",
    "Karin", "Lucas", "Maria", "Nils", "Olga", "Paul", "Rita", "Samuel", "Tara", "Victor",
    "Alba", "Bruno", "Celia", "Dario", "Edith", "Fabio", "Greta", "Henrik", "Iris", "Jakob",
    "Lena", "Marco", "Nora", "Oscar", "Petra", "Quentin", "Rosa", "Sven", "Ulla", "Wanda",
)
LAST_NAMES = (
    "Weber", "Laurent", "Novak", "Arden", "Berg", "Moreau", "Bellamy", "Rossi", "Lind", "Corvin",
    "Fenwick", "Dubois", "Horvat", "Jensen", "Kowal", "Meyer", "Petit", "Sanz", "Varga", "Wolf",
    "Abend", "Brandt", "Castell", "Dorn", "Eklund", "Falk", "Gerber", "Holm", "Imhof", "Jarvi",
    "Kranz", "Lorenz", "Marlow", "Nyberg", "Ostrow", "Pellow", "Quist", "Raban", "Steen", "Tolle",
)

# Legal-form suffixes kept on generated supplier names (keeps the data realistic
# without keeping the company).
_LEGAL_FORMS = (
    "SP. Z O.O.", "SP. Z.O.O", "SP. ZO.O.", "GMBH & CO. KG", "GMBH", "S.P.A.", "S.R.L.", "S.A.S.", "SAS", "SARL",
    "S.A.", "B.V.", "BV", "OYJ", "OY", "AB", "A/S", "PRIVATE LIMITED", "LIMITED", "LTD", "INC", "LLC", "AG", "SPA",
    "SRL", "KFT", "S.L.",
)


def legal_form(name: str) -> str:
    """Return the legal-form suffix of a company name, or ``""``.

    Args:
        name: Original supplier name (any case).

    Returns:
        The suffix as written in ``_LEGAL_FORMS`` (upper case) or an empty string.
    """
    upper = name.upper()
    for form in _LEGAL_FORMS:
        if re.search(r"(?<![A-Z])" + re.escape(form) + r"(?![A-Z])", upper):
            return form
    return ""


@dataclass
class MappingStore:
    """Generated replacements, persisted as JSON.

    Attributes:
        path: Where the mapping is saved.
        people: ``"Last, First"`` original to ``"Last, First"`` fake.
        emails: Lower-case original address to fake address.
        suppliers: Original supplier name to fake name.
        families: Upper-case model-family code to replacement.
    """

    path: Path
    people: dict[str, str] = field(default_factory=dict)
    emails: dict[str, str] = field(default_factory=dict)
    suppliers: dict[str, str] = field(default_factory=dict)
    families: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "MappingStore":
        """Load ``path`` when it exists, otherwise start an empty store."""
        if not path.exists():
            return cls(path=path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            path=path,
            people=dict(raw.get("people", {})),
            emails=dict(raw.get("emails", {})),
            suppliers=dict(raw.get("suppliers", {})),
            families=dict(raw.get("families", {})),
        )

    def save(self) -> None:
        """Write the store as indented, sorted JSON."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "people": dict(sorted(self.people.items())),
            "emails": dict(sorted(self.emails.items())),
            "suppliers": dict(sorted(self.suppliers.items())),
            "families": dict(sorted(self.families.items())),
        }
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def person(self, original: str, avoid_surnames: set[str] | frozenset[str] = frozenset()) -> str:
        """Return (and remember) the fake ``"Last, First"`` for an original person.

        Args:
            original: The person as written in the source.
            avoid_surnames: Lower-case real surnames that a fake must not use.

        Returns:
            A unique generated ``"Last, First"`` name.
        """
        if original not in self.people:
            used = set(self.people.values())
            pool = [(last, first) for last in LAST_NAMES if last.lower() not in avoid_surnames for first in FIRST_NAMES]
            # Interleave surnames so consecutive people get different ones.
            pool.sort(key=lambda pair: (FIRST_NAMES.index(pair[1]), LAST_NAMES.index(pair[0])))
            for last, first in pool:
                candidate = f"{last}, {first}"
                if candidate not in used:
                    self.people[original] = candidate
                    break
            else:
                self.people[original] = f"Person{len(self.people) + 1:04d}, Anon"
        return self.people[original]

    def email(self, original: str) -> str:
        """Return (and remember) a fake address on ``example.com`` for ``original``."""
        key = original.lower()
        if key not in self.emails:
            self.emails[key] = f"user{len(self.emails) + 1:03d}@example.com"
        return self.emails[key]

    def supplier(self, original: str) -> str:
        """Return (and remember) ``"Supplier NN <legal form>"`` for an original supplier."""
        if original not in self.suppliers:
            form = legal_form(original)
            number = len(self.suppliers) + 1
            self.suppliers[original] = f"SUPPLIER {number:02d}" + (f" {form}" if form else "")
        return self.suppliers[original]
