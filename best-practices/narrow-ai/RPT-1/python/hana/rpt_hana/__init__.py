"""Helpers to use an SAP AI Core tabular RPT deployment from SAP HANA Cloud SQL.

Setup (used by setup_rpt_remote_source.py):
    config       Load and validate the X.509 service key, HANA settings and setup options.
    sql_builder  Build every SQL statement: PSE, remote source, grants and the
                 AI_TABULAR_PREDICTION call (table variables or temporary tables).
    hana_client  Open the HANA connection, run statements, batch insert, check existing objects.
    steps        Run the setup steps in order with a progress bar and report the outcome.

Holdout test (used by 01_RPT-1.6_AI_TABULAR_PREDICTION.ipynb):
    test_tables  Mark context and query rows with a SPLIT column, infer column types,
                 upload a DataFrame to one table.
    evaluation   Call AI_TABULAR_PREDICTION on that table, pivot the results to one row
                 per ID, and score them against simple baselines.
"""
