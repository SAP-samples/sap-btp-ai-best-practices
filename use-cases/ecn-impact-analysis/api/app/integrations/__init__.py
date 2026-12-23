"""Integrations with SAP BTP services.

* :mod:`app.integrations.service_bindings` reads credentials of bound Cloud
  Foundry services (``VCAP_SERVICES``, or ``vcap-local.json`` on a laptop).
* :mod:`app.integrations.ai_core` builds the shared SAP Gen AI Hub proxy client
  from the AI Core binding.
"""
