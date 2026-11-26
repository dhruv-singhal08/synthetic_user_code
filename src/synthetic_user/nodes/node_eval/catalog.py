"""Read the run's node information (node_catalog.yaml, D266): YAML or JSON, validated."""

from __future__ import annotations

import yaml
from pydantic import ValidationError

from synthetic_user.core.exceptions import InputAssetError, format_validation_error
from synthetic_user.models.node_eval import NodeCatalog


def parse_node_catalog(text: str) -> NodeCatalog:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise InputAssetError(f"Node information is not valid YAML: {exc}") from exc
    try:
        return NodeCatalog.model_validate(data)
    except ValidationError as exc:
        raise InputAssetError(
            f"Node information is invalid: {format_validation_error(exc)}"
        ) from exc
