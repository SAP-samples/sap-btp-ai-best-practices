/** Unit tests for rendering agent evidence, warnings, and step traces. */

import assert from "node:assert/strict";
import test from "node:test";

import { buildEvidencePanelHtml } from "../src/modules/agent-evidence.js";

test("returns empty string when result has no evidence, warnings, or steps", () => {
  assert.equal(buildEvidencePanelHtml({}), "");
  assert.equal(
    buildEvidencePanelHtml({ sparql: null, sources: [], warnings: [], steps: [] }),
    ""
  );
});

test("renders SPARQL, sources, warnings, and failed step errors safely escaped", () => {
  const html = buildEvidencePanelHtml({
    sparql: "SELECT ?m WHERE { ?m a <urn:dpp:kg:ProductModel> }",
    sources: [{ source_kind: "LFA1", locator: "row<1>" }],
    warnings: ["One or more knowledge-graph tool calls failed."],
    steps: [
      {
        tool: "resolve_product_identifier",
        status: "success",
        purpose: "Resolve variant",
      },
      {
        tool: "query_knowledge_graph",
        status: "error",
        purpose: "Find supplier products",
        error: "Query rejected: <script>alert(1)</script>",
      },
    ],
  });

  assert.match(html, /<ui5-panel header-text="Evidence" collapsed>/);
  assert.match(html, /<strong>SPARQL<\/strong>/);
  assert.match(html, /&lt;urn:dpp:kg:ProductModel&gt;/);
  assert.match(html, /<strong>Sources<\/strong>/);
  assert.match(html, /row&lt;1&gt;/);
  assert.match(html, /<strong>Warnings<\/strong>/);
  assert.match(html, /<strong>Steps<\/strong>/);
  assert.match(html, /<code>resolve_product_identifier<\/code> \(success\) — Resolve variant/);
  assert.match(
    html,
    /<code>query_knowledge_graph<\/code> \(error\) — Find supplier products: Query rejected: &lt;script&gt;alert\(1\)&lt;\/script&gt;/
  );
  assert.doesNotMatch(html, /<script>/);
});
