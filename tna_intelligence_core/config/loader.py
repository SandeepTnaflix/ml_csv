from __future__ import annotations

"""Runtime configuration loading utilities."""

from importlib import import_module
from pathlib import Path
from typing import Any, Dict

import yaml


class ConfigManager:
    """Load YAML configuration files and build components on demand."""

    def __init__(self, config_path: str | Path):
        self._path = Path(config_path)
        self._data: Dict[str, Any] | None = None

    def load(self) -> Dict[str, Any]:
        """Return the parsed configuration dictionary, caching the result."""
        if self._data is None:
            if not self._path.exists():
                msg = f'Configuration file not found: {self._path}'
                raise FileNotFoundError(msg)
            with self._path.open('r', encoding='utf-8') as handle:
                self._data = yaml.safe_load(handle) or {}
        return self._data

    def get(self, dotted_path: str, default: Any | None = None) -> Any:
        """Retrieve a configuration value using dotted-path notation."""
        data: Any = self.load()
        for segment in dotted_path.split('.'):
            if not isinstance(data, dict) or segment not in data:
                return default
            data = data[segment]
        return data

    def build_class(self, target: str, **kwargs: Any) -> Any:
        """Instantiate a class reference in the form module:ClassName."""
        module_path, class_name = self._split_target(target)
        module = import_module(module_path)
        klass = getattr(module, class_name)
        return klass(**kwargs)

    def build_from_config(self, config_node: Dict[str, Any]) -> Any:
        """Instantiate a component declared under a config node."""
        target = config_node['class']
        params = config_node.get('params', {})
        return self.build_class(target, **params)

    @staticmethod
    def _split_target(target: str) -> tuple[str, str]:
        """Return the module path and class name for a config target string."""
        if ':' in target:
            module_path, class_name = target.split(':', maxsplit=1)
        else:
            module_path, class_name = target.rsplit('.', maxsplit=1)
        return module_path, class_name
