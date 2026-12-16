-- =============================================================================
-- Reference Recurring Monthly ERP Extracts for SAP BDC / Datasphere / Databricks
-- Parameters to substitute: :SCHEMA, :CLIENT, :COMPANY_CODE, :PERIOD_START, :SNAPSHOT_DATE
-- =============================================================================

-- 1. Open Sales Orders Snapshot (run on each forecast cut-off / month-end date)
WITH company_sales_orgs AS (
    SELECT DISTINCT VKORG
    FROM :SCHEMA.TVKO
    WHERE MANDT = :CLIENT AND BUKRS = :COMPANY_CODE
),
open_orders AS (
    SELECT DISTINCT v.MANDT, v.VBELN
    FROM :SCHEMA.VBAK v
    INNER JOIN :SCHEMA.VBUK u
        ON v.MANDT = u.MANDT AND v.VBELN = u.VBELN
    WHERE v.MANDT = :CLIENT
      AND (
          v.BUKRS_VF = :COMPANY_CODE
          OR (COALESCE(TRIM(v.BUKRS_VF), '') = '' AND v.VKORG IN (SELECT VKORG FROM company_sales_orgs))
      )
      AND (u.GBSTK IN ('A', 'B') OR u.FKSTK IN ('A', 'B') OR u.LFSTK IN ('A', 'B'))
)
SELECT :SNAPSHOT_DATE AS SNAPSHOT_DATE, p.*
FROM :SCHEMA.VBAP p
INNER JOIN open_orders o ON p.MANDT = o.MANDT AND p.VBELN = o.VBELN;

-- 2. Open Customer AR Items (full snapshot, no BUDAT cut-off)
SELECT *
FROM :SCHEMA.BSID
WHERE MANDT = :CLIENT AND BUKRS = :COMPANY_CODE;

-- 3. Incremental Cleared Customer AR Items (by clearing date AUGDT)
SELECT *
FROM :SCHEMA.BSAD
WHERE MANDT = :CLIENT
  AND BUKRS = :COMPANY_CODE
  AND AUGDT >= :PERIOD_START;

-- 4. Incremental Accounting Headers (by entry date CPUDT so clearing headers are complete)
SELECT *
FROM :SCHEMA.BKPF
WHERE MANDT = :CLIENT
  AND BUKRS = :COMPANY_CODE
  AND CPUDT >= :PERIOD_START;

-- 5. Monthly Electronic Bank Statement Headers & Items (filtered by company statements)
WITH company_statements AS (
    SELECT DISTINCT MANDT, KUKEY
    FROM :SCHEMA.FEBKO
    WHERE MANDT = :CLIENT
      AND BUKRS = :COMPANY_CODE
      AND AZDAT >= :PERIOD_START
)
SELECT p.*
FROM :SCHEMA.FEBEP p
INNER JOIN company_statements s
    ON p.MANDT = s.MANDT AND p.KUKEY = s.KUKEY;
