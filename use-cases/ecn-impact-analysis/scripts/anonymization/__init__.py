"""Generic, configuration-driven anonymization for publishing this project.

The package rewrites source data (Excel workbooks, the ECN JSON export, PDF
drawings) and the repository text (code, tests, docs) with ONE shared set of
rules, so that identifiers that join the data (part numbers, plant codes,
model ranges) stay consistent between the anonymized data and the code that
references them.

Nothing customer-specific lives in this package. Every original term, code
pattern and the secret key are read from a private YAML configuration
(``data/anonymization/terms.yaml`` by default, git-ignored). See
``scripts/anonymization/terms.example.yaml`` for the expected shape and
``docs/anonymization.md`` for the full process.

Modules:
    config      Load and validate the private YAML configuration.
    digits      Keyed, format-preserving permutation of digit strings.
    replacer    The ordered text-replacement engine shared by all surfaces.
    harvest     Collect people, suppliers and numbers from the source data.
    datasets    Write anonymized workbooks, JSON subsets and PDFs.
    repository  Rewrite repository text files and rename files.
    leaks       Scan any folder for original terms that survived.
"""
