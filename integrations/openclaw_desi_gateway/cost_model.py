"""Optional, configurable cost model.

No provider secrets, no hard-coded price authority: prices come from a JSON
config file the operator maintains (see ``cost_model.example.json``). If no
config exists, the gateway/replay report token savings only — it never invents
dollar numbers.

Config format::

    {
      "default_input_per_1m_usd": 1.0,
      "models": {
        "google/gemini-2.5-flash-lite": {"input_per_1m_usd": 0.10, "output_per_1m_usd": 0.40},
        "anthropic/claude-sonnet-4.6":  {"input_per_1m_usd": 3.00, "output_per_1m_usd": 15.00}
      }
    }

Matching is exact model-id first, then case-insensitive substring, then the
optional ``default_input_per_1m_usd``. Only *input* pricing is used for the
savings estimate — the gateway acts before prefill, so output tokens are out
of scope.
"""
from __future__ import annotations

import json
from pathlib import Path


class CostModel:
    def __init__(self, config: dict | None = None):
        self._config = config or {}
        self._models: dict[str, dict] = {
            k.lower(): v for k, v in (self._config.get("models") or {}).items()
        }
        self._default = self._config.get("default_input_per_1m_usd")

    @classmethod
    def load(cls, path: str | Path | None) -> CostModel:
        """Load from a JSON file; a missing/None path yields an empty model."""
        if path is None:
            return cls()
        p = Path(path)
        if not p.exists():
            return cls()
        return cls(json.loads(p.read_text(encoding="utf-8")))

    @property
    def enabled(self) -> bool:
        return bool(self._models) or self._default is not None

    def input_price_per_1m(self, model: str | None) -> float | None:
        if not self.enabled:
            return None
        if model:
            m = model.lower()
            if m in self._models:
                return self._models[m].get("input_per_1m_usd")
            for known, spec in self._models.items():
                if known in m or m in known:
                    return spec.get("input_per_1m_usd")
        return self._default

    def input_cost_usd(self, model: str | None, tokens: int) -> float | None:
        price = self.input_price_per_1m(model)
        if price is None:
            return None
        return tokens / 1_000_000 * price
