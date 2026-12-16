"""Direct REST client for SAP-RPT-1.6 tabular foundation model on SAP AI Core.

Credentials come from the AI Core service binding (``VCAP_SERVICES`` on Cloud
Foundry, ``vcap-local.json`` locally) via
``app.integrations.service_bindings.get_aicore_credentials``.

Features:
* Exact model deployment discovery on AI Core (with credential redaction in errors).
* Gzip request compression and automatic retry with backoff on transient errors.
* Query chunking (``batch_rows <= 512``) and extraction of ``PRED``, ``LOW``, and ``HIGH``
  regression confidence intervals.
* Optional HANA/SQLite response cache (``ARCF_RPT_CACHE``) keyed by SHA-256 of the
  normalized request payload, plus ``RPT_OFFLINE=1`` enforcement for deterministic runs.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import math
import time
from collections.abc import Mapping
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import requests

from ..integrations.service_bindings import (
    AICoreCredentials,
    get_aicore_credentials,
    is_aicore_bound,
)
from .hana_sources import get_cached_rpt_response, put_cached_rpt_response

logger = logging.getLogger(__name__)

PLACEHOLDER = "[PREDICT]"
_APPLICATION_ERROR_CODES = {2, 3}


class RPTClientError(RuntimeError):
    """Raised on AI Core auth, discovery, transport, or inference failures."""


class RPTOfflineMissError(RPTClientError):
    """Raised when offline cache-only mode is active and a request hash is not cached."""


def _clean_scalar(value: Any) -> Any:
    """Convert pandas/numpy scalars into JSON-safe Python primitives."""
    if value is None:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) or math.isinf(float(value)) else float(value)
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.strftime("%Y-%m-%d")
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, str)):
        return value
    return str(value)


def _frame_to_records(
    frame: pd.DataFrame,
    features: Sequence[str],
    prefix: str,
    target: str,
    target_values: Sequence[Any],
) -> List[Dict[str, Any]]:
    """Serialize context or query DataFrame rows with stable text ``row_id`` keys."""
    out: List[Dict[str, Any]] = []
    for idx, row in enumerate(frame[list(features)].itertuples(index=False, name=None)):
        rec = {feat: _clean_scalar(val) for feat, val in zip(features, row)}
        rec["row_id"] = f"{prefix}-{idx}"
        rec[target] = _clean_scalar(target_values[idx])
        out.append(rec)
    return out


def flatten_regression_predictions(
    response: Mapping[str, Any],
    *,
    index_column: str = "row_id",
) -> List[Dict[str, Any]]:
    """Extract rank-1 regression predictions and ``confidence_interval`` per query row."""
    predictions = response.get("predictions")
    if not isinstance(predictions, list):
        raise RPTClientError("RPT response predictions must be a list.")

    flattened: List[Dict[str, Any]] = []
    for query_pos, record in enumerate(predictions):
        if not isinstance(record, Mapping):
            continue
        row_index = record.get(index_column)
        for target, candidates in record.items():
            if target == index_column:
                continue
            if not isinstance(candidates, list) or not candidates:
                continue
            first = candidates[0]
            if not isinstance(first, Mapping):
                continue
            flattened.append(
                {
                    "query_position": query_pos,
                    "index": row_index,
                    "target": target,
                    "prediction": first.get("prediction"),
                    "confidence_interval": first.get("confidence_interval"),
                }
            )
    return flattened


def payload_sha256(model_name: str, payload: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest for one SAP-RPT-1 request."""
    serialized = json.dumps({"model": model_name, **payload}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _is_model(bindings: Any, name: str, version: str) -> bool:
    """Whether the parameter bindings of an AI Core configuration are the ones of a model name and version."""
    items = bindings if isinstance(bindings, list) else []
    values = {str(b.get("key")): str(b.get("value")) for b in items if isinstance(b, Mapping)}
    return values.get("modelName") == name and values.get("modelVersion") == version


class SAPRPTClient:
    """Stateless-friendly REST client for SAP-RPT-1.6 on SAP AI Core with optional HANA cache."""

    def __init__(
        self,
        model_name: str = "sap-rpt-1.6",
        model_version: str = "1",
        timeout_s: int = 300,
        *,
        use_cache: bool = True,
        offline: bool = False,
        cache_get: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        cache_put: Optional[Callable[[str, str, Dict[str, Any]], None]] = None,
    ) -> None:
        self.model_name = model_name
        self.model_version = str(model_version)
        self.timeout_s = timeout_s
        self.use_cache = bool(use_cache)
        self.offline = bool(offline)
        self._cache_get = cache_get or get_cached_rpt_response
        self._cache_put = cache_put or put_cached_rpt_response
        self._token: Optional[str] = None
        self._token_expiry: float = 0.0
        self._deployment_url: Optional[str] = None
        self._credentials: Optional[AICoreCredentials] = None
        self.stats: Dict[str, int] = {"calls": 0, "cached": 0}

    @staticmethod
    def is_configured() -> bool:
        """Return True when an AI Core service binding is available."""
        return is_aicore_bound()

    def _creds(self) -> AICoreCredentials:
        if self._credentials is None:
            self._credentials = get_aicore_credentials()
        return self._credentials

    def _base_v2_url(self) -> str:
        return self._creds().base_url

    def _redact(self, text_value: object, limit: int = 600) -> str:
        out = str(text_value)
        creds = self._credentials
        for secret in (
            creds.client_id if creds else None,
            creds.client_secret if creds else None,
            self._token,
        ):
            if secret:
                out = out.replace(secret, "[REDACTED]")
        return out if len(out) <= limit else out[:limit] + "... (truncated)"

    def _get_token(self) -> str:
        now = time.monotonic()
        if self._token and now < self._token_expiry - 30:
            return self._token
        creds = self._creds()
        try:
            resp = requests.post(
                creds.auth_url,
                data={"grant_type": "client_credentials"},
                auth=(creds.client_id, creds.client_secret),
                timeout=30,
            )
        except requests.RequestException as exc:
            raise RPTClientError("AI Core OAuth token request failed.") from exc
        if resp.status_code != 200:
            raise RPTClientError(f"AI Core OAuth failed with HTTP {resp.status_code}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise RPTClientError("AI Core OAuth returned malformed JSON.") from exc
        token = data.get("access_token") if isinstance(data, Mapping) else None
        if not isinstance(token, str) or not token:
            raise RPTClientError("AI Core OAuth response did not contain access_token.")
        expires_in = int(data.get("expires_in", 300))
        self._token = token
        self._token_expiry = now + max(0, expires_in - 60)
        return token

    def _headers(self, *, content_type: Optional[str] = "application/json") -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._get_token()}",
            "AI-Resource-Group": self._creds().resource_group,
        }
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def _management_resources(self, path: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Read one AI Core management list.

        Args:
            path: path below ``/v2``, such as ``/lm/deployments``.
            params: query parameters.

        Returns:
            The resources of the list.

        Raises:
            RPTClientError: the call failed or the answer has another form.
        """
        try:
            resp = requests.get(f"{self._base_v2_url()}{path}", headers=self._headers(content_type=None), params=params, timeout=30)
        except requests.RequestException as exc:
            raise RPTClientError("AI Core deployment discovery failed.") from exc
        if resp.status_code != 200:
            raise RPTClientError(f"AI Core deployment discovery failed for {path} (HTTP {resp.status_code})")
        try:
            resources = resp.json().get("resources")
        except (ValueError, AttributeError) as exc:
            raise RPTClientError("AI Core deployment discovery returned malformed JSON.") from exc
        if not isinstance(resources, list):
            raise RPTClientError(f"AI Core answer for {path} has no list of resources.")
        return [r for r in resources if isinstance(r, dict)]

    def discover_deployment_url(self) -> str:
        """Find the running deployment of exactly this model name and version.

        Returns:
            URL of the deployment.

        Raises:
            RPTClientError: no running deployment of the model and version, or more than one.
        """
        if self._deployment_url:
            return self._deployment_url
        configurations = self._management_resources(
            "/lm/configurations", {"scenarioId": "foundation-models", "executableIds": "aicore-sap", "$top": 1000}
        )
        wanted = {
            str(c["id"])
            for c in configurations
            if c.get("id") is not None and _is_model(c.get("parameterBindings"), self.model_name, self.model_version)
        }
        matches = [
            d
            for d in self._management_resources("/lm/deployments", {"status": "RUNNING", "$top": 1000})
            if str(d.get("configurationId")) in wanted and d.get("deploymentUrl")
        ]
        label = f"'{self.model_name}' version '{self.model_version}'"
        if not matches:
            raise RPTClientError(f"No RUNNING AI Core deployment of {label}.")
        if len(matches) > 1:
            raise RPTClientError(f"More than one RUNNING AI Core deployment of {label}: {', '.join(str(d.get('id')) for d in matches)}.")
        self._deployment_url = str(matches[0]["deploymentUrl"]).rstrip("/")
        return self._deployment_url

    def _post_predict_json(
        self,
        payload: Dict[str, Any],
        *,
        compress: bool = True,
        retries: int = 3,
    ) -> Dict[str, Any]:
        """POST one JSON payload to ``/predict`` with retries and application-code checks."""
        url = f"{self.discover_deployment_url()}/predict"
        last_exc: Optional[Exception] = None
        for attempt in range(retries):
            try:
                if compress:
                    body = gzip.compress(json.dumps(payload).encode("utf-8"), compresslevel=1)
                    headers = {**self._headers(), "Content-Encoding": "gzip"}
                    resp = requests.post(url, headers=headers, data=body, timeout=self.timeout_s)
                else:
                    resp = requests.post(
                        url, headers=self._headers(), json=payload, timeout=self.timeout_s
                    )
                if resp.status_code != 200:
                    raise RPTClientError(
                        f"SAP-RPT-1 inference failed (HTTP {resp.status_code}): {self._redact(resp.text)}"
                    )
                parsed = resp.json()
                if not isinstance(parsed, dict):
                    raise RPTClientError("SAP-RPT-1 returned a non-object JSON response.")
                status = parsed.get("status") or {}
                code = int(status.get("code", -1))
                if code in _APPLICATION_ERROR_CODES or code not in (0, 1):
                    msg = self._redact(status.get("message", "RPT application error"))
                    raise RPTClientError(f"SAP-RPT-1 returned error status {code}: {msg}")
                return parsed
            except (requests.RequestException, ValueError, RPTClientError) as exc:
                last_exc = exc
                if attempt == retries - 1:
                    break
                time.sleep(min(20, 2 ** (attempt + 1)))
        raise RPTClientError(str(last_exc)) from last_exc

    def predict_json(
        self,
        payload: Dict[str, Any],
        *,
        use_cache: Optional[bool] = None,
        compress: bool = True,
    ) -> Dict[str, Any]:
        """Submit one RPT request with optional HANA cache lookup/write."""
        cache_enabled = self.use_cache if use_cache is None else bool(use_cache)
        req_hash = payload_sha256(self.model_name, payload) if cache_enabled else ""
        if cache_enabled:
            cached = self._cache_get(req_hash)
            if cached is not None:
                self.stats["cached"] += 1
                return cached
        if self.offline:
            raise RPTOfflineMissError(
                f"RPT offline mode active and no cached response found for {req_hash[:12]}."
            )
        response = self._post_predict_json(payload, compress=compress)
        self.stats["calls"] += 1
        if cache_enabled:
            try:
                self._cache_put(req_hash, self.model_name, response)
            except Exception as exc:  # pragma: no cover - non-fatal cache write
                logger.warning("Could not write RPT cache entry %s: %s", req_hash[:12], exc)
        return response

    def predict_regression(
        self,
        *,
        rows: List[Dict[str, Any]],
        target_column: str,
        prediction_placeholder: str = PLACEHOLDER,
        data_schema: Optional[Dict[str, Any]] = None,
        use_cache: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Call SAP-RPT-1 ``/predict`` and return raw ``predictions`` list."""
        payload: Dict[str, Any] = {
            "prediction_config": {
                "target_columns": [
                    {
                        "name": target_column,
                        "prediction_placeholder": prediction_placeholder,
                        "task_type": "regression",
                    }
                ]
            },
            "rows": rows,
        }
        if data_schema:
            payload["data_schema"] = data_schema
        body = self.predict_json(payload, use_cache=use_cache)
        return list(body.get("predictions") or [])

    def regress_frame(
        self,
        context: pd.DataFrame,
        query: pd.DataFrame,
        features: Sequence[str],
        target: str,
        *,
        batch_rows: int = 512,
        use_cache: Optional[bool] = None,
    ) -> pd.DataFrame:
        """Predict numeric ``target`` and ``[LOW, HIGH]`` CI for ``query`` given ``context``.

        Splits ``query`` into batches of at most ``batch_rows`` rows and preserves exact
        query ordering.

        Returns:
            DataFrame with columns ``PRED``, ``LOW``, ``HIGH`` (length ``len(query)``).
        """
        if query.empty:
            return pd.DataFrame({"PRED": np.array([], dtype=float), "LOW": np.array([], dtype=float), "HIGH": np.array([], dtype=float)})
        if context.empty:
            nan_arr = np.full(len(query), np.nan, dtype=float)
            return pd.DataFrame({"PRED": nan_arr, "LOW": nan_arr.copy(), "HIGH": nan_arr.copy()})

        ctx_records = _frame_to_records(context, features, "c", target, context[target].tolist())
        pred_cfg = {
            "target_columns": [
                {
                    "name": target,
                    "prediction_placeholder": PLACEHOLDER,
                    "task_type": "regression",
                }
            ]
        }

        all_recs: List[pd.DataFrame] = []
        for start in range(0, len(query), max(1, int(batch_rows))):
            part = query.iloc[start : start + batch_rows]
            q_records = _frame_to_records(part, features, f"q{start}", target, [PLACEHOLDER] * len(part))
            payload = {
                "index_column": "row_id",
                "prediction_config": pred_cfg,
                "rows": ctx_records + q_records,
            }
            resp = self.predict_json(payload, use_cache=use_cache)
            flat = pd.DataFrame(flatten_regression_predictions(resp, index_column="row_id"))
            if not flat.empty:
                flat["pos"] = start + flat["index"].astype(str).str.split("-").str[1].astype(int)
                all_recs.append(flat)

        if not all_recs:
            nan_arr = np.full(len(query), np.nan, dtype=float)
            return pd.DataFrame({"PRED": nan_arr, "LOW": nan_arr.copy(), "HIGH": nan_arr.copy()})

        recs = (
            pd.concat(all_recs, ignore_index=True)
            .sort_values("pos")
            .drop_duplicates("pos")
            .set_index("pos")
            .reindex(range(len(query)))
        )
        ci = recs["confidence_interval"].apply(
            lambda x: x if isinstance(x, (list, tuple)) and len(x) == 2 else [np.nan, np.nan]
        )
        return pd.DataFrame(
            {
                "PRED": pd.to_numeric(recs["prediction"], errors="coerce").to_numpy(dtype=float),
                "LOW": np.array(
                    [float(c[0]) if c[0] is not None else np.nan for c in ci], dtype=float
                ),
                "HIGH": np.array(
                    [float(c[1]) if c[1] is not None else np.nan for c in ci], dtype=float
                ),
            }
        )
