"""Quality-report ingestion: PDF extraction and KG attachment.

Modules:

* ``terms`` — dependency-free class/property/kind vocabulary shared with the
  DPP SPARQL guard (import-cycle breaker).
* ``schema`` / ``instructions`` — the promoted ``QualityReport`` Pydantic
  contract and extraction prompt (canonical home; ``scripts/quality_extraction``
  imports these).
* ``extraction`` — ``QualityExtractionService`` (one structured Responses call).
* ``rdf`` — quality RDF builder and ontology.
* ``identity`` — resolve a report's material id to a DPP product IRI.
* ``projection`` — ``QualityReport`` -> RDF-builder payload.
* ``service`` — ``QualityBackend`` async orchestration.

Imports are intentionally left lazy (no re-exports here) so importing the
package does not eagerly pull the LLM client, RDFLib, or HANA layers.
"""

from __future__ import annotations
