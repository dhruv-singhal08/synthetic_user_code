"""Read the run's node information (node_catalog.yaml, D266) and the node API contract
(node_api_contract.yaml, D267): YAML or JSON, validated."""

from __future__ import annotations

import yaml
from pydantic import ValidationError

from synthetic_user.core.exceptions import InputAssetError, format_validation_error
from synthetic_user.models.node_eval import NodeApiContract, NodeCatalog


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


def parse_node_api_contract(text: str) -> NodeApiContract:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise InputAssetError(f"Node API contract is not valid YAML: {exc}") from exc
    try:
        return NodeApiContract.model_validate(data)
    except ValidationError as exc:
        raise InputAssetError(
            f"Node API contract is invalid: {format_validation_error(exc)}"
        ) from exc
