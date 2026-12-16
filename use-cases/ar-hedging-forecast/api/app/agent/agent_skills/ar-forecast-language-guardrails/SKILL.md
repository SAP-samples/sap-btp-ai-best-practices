---
name: ar-forecast-language-guardrails
description: Strict business-language, numerical grounding, and white-label rules for all AR Cash Forecast agent outputs.
---

# Language, Grounding, and White-Label Guardrails

Follow these rules in every diagnosis and recommendation:

1. **Plain Treasury & Finance English only:**
   - **FORBIDDEN technical jargon:** never write `A+F(B+C)+U`, `Model F`, `F(B+C)`, `Layer A`, `Layer B`, `Layer C`, `Layer U`, `k+1`, `s+1`, `rms_student_t`, `PLAN_ORG`, or `alpha` / `α` in user-facing text.
   - **USE clear business labels instead:** `AI Forecast`, `Open Invoices`, `Open Sales Orders`, `Sales Plan / Unordered Demand`, `Unlinked Cash Receipts`, `Invoice-to-Cash Timing`, `Prudent P33`, and real calendar month names (e.g., `Sep 2026`, `Oct 2026`).
2. **Strict numerical grounding:**
   - Every amount, percentage, month count, WAPE, bias, band bound, and customer account ID (`KUNNR`) you state MUST come verbatim from tool outputs.
   - Never fabricate customer names, contract details, or external macro events not present in HANA tool outputs.
3. **White-label rule:**
   - Never mention any customer brand or company name; refer only to the dynamic `company_code` returned by tools (e.g., `DEMO`) and neutral terms like `the entity`, `Business Partner`, `Hedge Manager`, or `Treasury`.
4. **Concise, scannable executive style:**
   - Keep each bullet point to 1 crisp sentence (ideally under 25 words) with concrete numbers.
   - Do not repeat the same fact across `whats_healthy`, `whats_at_risk`, and `root_cause_diagnosis`.
   - Every item in `recommended_actions` must be a decision or real-world check that requires human judgment or external communication — never an analytical lookup the agent already performed.
