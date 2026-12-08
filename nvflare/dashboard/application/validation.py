# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Validate Dashboard input before saving it or handing it to provisioning."""

import json

from nvflare.apis.utils.format_check import name_check
from nvflare.lighter.constants import ConnSecurity, PropKey


class DashboardError(ValueError):
    """An actionable API rejection, distinct from an authentication failure."""

    def __init__(self, message, status_code=403, errors=None):
        self.status_code = status_code
        self.errors = errors or {}
        super().__init__(message)


class NameValidationError(DashboardError):
    def __init__(self, errors):
        super().__init__(" ".join(errors.values()), status_code=400, errors=errors)


CLIENT_NAMES = {"name": "client", "organization": "org"}
USER_NAMES = {"email": "admin", "organization": "org", "role": "simple_name"}
SERVER_NAMES = {"server1": "server"}

_NAME_MESSAGES = {
    "client": "Client name must contain only letters, digits, hyphens, and underscores.",
    "org": "Organization must contain only letters, digits, and underscores.",
    "admin": "Email must be a valid email address for the admin startup kit.",
    "simple_name": "Role must contain only letters, digits, and underscores.",
    "server": "Server name must be a valid hostname or IPv4 address, without a scheme or port.",
    "project_short_name": "Project short name must be 1 to 16 ASCII letters, digits, hyphens, or underscores.",
}


def _is_connection_security(value):
    return isinstance(value, str) and value.lower() in (ConnSecurity.MTLS, ConnSecurity.TLS, ConnSecurity.CLEAR)


def _is_port(value):
    return type(value) is int and 1 <= value <= 65535


def _is_host(value):
    return (
        isinstance(value, str)
        and len(value) <= 253
        and all(len(label) <= 63 for label in value.split("."))
        and not name_check(value, "host_name")[0]
    )


def _are_hosts(value):
    return _is_host(value) or (isinstance(value, list) and all(_is_host(host) for host in value))


# Only settings with a safe, explicitly validated value can come from the web
# or from old Dashboard records. Operator-managed properties use a separate path.
_WEB_PROVISIONING_PROPERTIES = {
    "project_props": {
        PropKey.CONN_SECURITY: _is_connection_security,
        PropKey.ALLOW_LOG_STREAMING: lambda value: isinstance(value, bool),
    },
    "server_props": {
        PropKey.CONN_SECURITY: _is_connection_security,
        PropKey.FED_LEARN_PORT: _is_port,
        PropKey.ADMIN_PORT: _is_port,
        PropKey.USE_AIO: lambda value: isinstance(value, bool),
        PropKey.DEFAULT_HOST: _is_host,
        PropKey.HOST_NAMES: _are_hosts,
    },
}


def _filter_provisioning_properties(field, props):
    validators = _WEB_PROVISIONING_PROPERTIES[field]
    filtered = {key: value for key, value in props.items() if key in validators and validators[key](value)}
    if PropKey.CONN_SECURITY in filtered:
        filtered[PropKey.CONN_SECURITY] = filtered[PropKey.CONN_SECURITY].lower()
    return filtered


def validate_provisioning_properties(request):
    """Reject unsupported settings in a project update before assigning any fields."""
    errors = {}
    validated = {}
    for field in _WEB_PROVISIONING_PROPERTIES:
        if field not in request:
            continue
        props = request[field]
        if not isinstance(props, dict):
            errors[field] = f"{field} must be a JSON object."
            continue
        filtered = _filter_provisioning_properties(field, props)
        if len(filtered) != len(props):
            errors[field] = (
                f"{field} contains unsupported properties or invalid values. "
                "Use properties.yml or properties.json for operator-managed settings."
            )
        else:
            validated[field] = filtered
    if errors:
        raise DashboardError(" ".join(errors.values()), status_code=400, errors=errors)
    return validated


def load_provisioning_properties(field, stored):
    """Keep supported settings from legacy Dashboard records, even when others are invalid."""
    if not stored:
        return {}
    try:
        props = json.loads(stored)
    except (TypeError, ValueError, RecursionError):
        return {}
    if not isinstance(props, dict):
        return {}
    if field == "server_props":
        for key in (PropKey.FED_LEARN_PORT, PropKey.ADMIN_PORT):
            port = props.get(key)
            if isinstance(port, str) and port.isdecimal():
                try:
                    props[key] = int(port)
                except ValueError:
                    pass
    return _filter_provisioning_properties(field, props)


def validate_names(values, fields, required=(), allow_empty=()):
    """Reject supplied invalid names before any database changes.

    Missing PATCH fields are left alone. Empty organization/role values are
    allowed only for the Dashboard's staged user registration flow; empty
    server names are allowed while configuring an unfrozen project.
    """
    errors = {}
    for field, entity_type in fields.items():
        if field not in values and field not in required:
            continue
        value = values.get(field)
        if field in allow_empty and value == "":
            continue
        if not isinstance(value, str) or name_check(value, entity_type)[0]:
            errors[field] = _NAME_MESSAGES[entity_type]
    if errors:
        raise NameValidationError(errors)
