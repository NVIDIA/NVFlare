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

"""Download examples selected by the installed NVFlare catalog."""

import json
import os
import re
import shlex
import sys
import unicodedata
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as get_package_version
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import requests
from packaging.markers import UndefinedComparison, UndefinedEnvironmentName
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from nvflare.tool.cli_output import (
    get_connect_timeout,
    get_validated_connect_timeout,
    is_json_mode,
    output_error_message,
    output_ok,
    print_human,
)
from nvflare.tool.cli_schema import handle_schema_flag
from nvflare.tool.examples.catalog import PROVENANCE_FILE, load_catalog

REPOSITORY = "NVIDIA/NVFlare"
_REVISION = re.compile(r"[0-9a-f]{40}")
_parsers = {}
_EXAMPLE_COMMANDS = [
    "nvflare examples list",
    "nvflare examples get hello-pt",
    "nvflare examples get hello-numpy --dest ./numpy-demo",
    "nvflare examples revision",
]


class ExampleError(Exception):
    def __init__(self, code, message, hint):
        super().__init__(message)
        self.code = code
        self.hint = hint


def def_examples_parser(sub_cmd):
    parser = sub_cmd.add_parser("examples", help="download an NVFlare example from GitHub")
    children = parser.add_subparsers(dest="examples_sub_cmd")
    list_parser = children.add_parser("list", help="list available example short names")
    get = children.add_parser("get", help="download one example into a new directory")
    get.add_argument("name", metavar="NAME", help="example short name from 'nvflare examples list'")
    get.add_argument("--dest", help="new destination directory; default: example name in the current directory")
    revision = children.add_parser("revision", help="print the source revision recorded by a downloaded example")
    revision.add_argument("--dir", default=".", help="downloaded example directory; default: current directory")
    _parsers.clear()
    _parsers.update({None: parser, "list": list_parser, "get": get, "revision": revision})
    for value in _parsers.values():
        value.add_argument("--schema", action="store_true", help="print command schema as JSON and exit")
    return {"examples": parser}


def _destination_exists(destination):
    raise ExampleError(
        "EXAMPLE_DESTINATION_EXISTS",
        f"Destination already exists: {destination}",
        "Use --dest <new-directory>, or move the existing directory before retrying.",
    )


def _source_revision(version_info):
    if version_info.get("dirty"):
        raise ExampleError(
            "EXAMPLE_VERSION_DIRTY",
            "This editable NVFlare checkout contains uncommitted changes, so its exact source revision is unknown.",
            "Commit or stash the changes, or install an official NVFlare wheel, then retry.",
        )
    revision = version_info.get("full-revisionid")
    if isinstance(revision, str) and _REVISION.fullmatch(revision):
        return revision
    raise ExampleError(
        "EXAMPLE_VERSION_UNKNOWN",
        "This NVFlare installation does not identify its source revision.",
        "Install an official NVFlare wheel or an editable checkout with Git metadata.",
    )


def _example_revision(directory):
    provenance_file = Path(directory).expanduser().absolute() / PROVENANCE_FILE
    try:
        provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
        revision = provenance.get("revision")
    except (OSError, ValueError, AttributeError):
        revision = None
    if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
        raise ExampleError(
            "EXAMPLE_PROVENANCE_INVALID",
            f"Cannot read an NVFlare example revision from {provenance_file}.",
            "Run this command inside a directory created by 'nvflare examples get', or pass --dir <directory>.",
        )
    return {"revision": revision, "provenance_file": str(provenance_file)}


def _load_example_catalog():
    try:
        catalog = load_catalog()
    except (OSError, ValueError) as error:
        raise ExampleError(
            "EXAMPLE_CATALOG_INVALID",
            f"Cannot load the installed example catalog: {error}",
            "Reinstall NVFlare, or use examples directly from the NVIDIA/NVFlare GitHub repository.",
        ) from None
    return catalog


def _content_error(
    message="GitHub returned invalid source metadata.", hint="Retry or use the example directly from GitHub."
):
    return ExampleError("EXAMPLE_CONTENT_INVALID", message, hint)


class _GitHubApiAuth(requests.auth.AuthBase):
    def __init__(self, token):
        self._token = token

    def __call__(self, request):
        request.headers["Authorization"] = f"Bearer {self._token}"
        return request


def _github_api_auth():
    for variable in ("GITHUB_TOKEN", "GH_TOKEN"):
        token = os.environ.get(variable)
        if not token:
            continue
        token = token.strip()
        if re.fullmatch(r"[\x21-\x7e]+", token):
            return _GitHubApiAuth(token)
    return None


def _validate_tree_entries(entries, source_path):
    files = []
    entry_keys = set()
    directory_paths = {}
    file_keys = set()

    def path_key(parts):
        return tuple(unicodedata.normalize("NFC", part.casefold()) for part in parts)

    def collision(path):
        raise _content_error(
            f"The example contains colliding paths: {path}.",
            "Use the example directly from a Git checkout.",
        )

    def add_directory(parts, path):
        key = path_key(parts)
        original = tuple(parts)
        if key in file_keys or (key in directory_paths and directory_paths[key] != original):
            collision(path)
        directory_paths[key] = original

    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("type"), str)
            or not isinstance(entry.get("path"), str)
        ):
            raise _content_error()
        entry_type = entry["type"]
        entry_mode = str(entry.get("mode"))
        if entry_type == "commit" or entry_mode in {"120000", "160000"}:
            raise _content_error(
                f"The example contains an unsupported symlink or submodule: {entry['path']}.",
                "Use the example directly from a Git checkout.",
            )
        if entry_type not in {"blob", "tree"}:
            raise _content_error()
        relative_parts = entry["path"].split("/")
        if any(part in {"", ".", ".."} or "\\" in part or re.fullmatch(r"[A-Za-z]:", part) for part in relative_parts):
            raise _content_error(f"GitHub returned an invalid path for {source_path}.")
        if path_key(relative_parts[:1]) == path_key([PROVENANCE_FILE]):
            raise _content_error(
                f"The example contains the reserved path {entry['path']}.",
                "Use the example directly from a Git checkout.",
            )
        key = path_key(relative_parts)
        if key in entry_keys:
            collision(entry["path"])
        entry_keys.add(key)
        for length in range(1, len(relative_parts)):
            add_directory(relative_parts[:length], entry["path"])
        if entry_type == "tree":
            add_directory(relative_parts, entry["path"])
            continue
        if key in directory_paths:
            collision(entry["path"])
        file_keys.add(key)
        files.append((entry, relative_parts))
    if not files:
        raise _content_error("GitHub returned no files for the example.")
    return files


def _download_example(revision, source_path, destination, destination_path=None):
    encoded_source_path = quote(source_path, safe="/")
    tree_url = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{revision}:{encoded_source_path}?recursive=1"
    timeout = (get_connect_timeout(), 30)
    # Leave a created destination in place on failure; recovery messages identify it for explicit user cleanup.
    destination_created = False
    try:
        with requests.Session() as session:
            with session.get(
                tree_url,
                headers={"X-GitHub-Api-Version": "2022-11-28"},
                auth=_github_api_auth(),
                allow_redirects=False,
                timeout=timeout,
            ) as response:
                if response.status_code == 404:
                    raise ExampleError(
                        "EXAMPLE_SOURCE_NOT_FOUND",
                        f"GitHub does not contain this installation's source revision or catalog path: "
                        f"{revision}:{source_path}",
                        "For an editable install, push the commit or check out a revision available on GitHub; "
                        "otherwise reinstall NVFlare.",
                    )
                if 300 <= response.status_code < 400:
                    raise ExampleError(
                        "EXAMPLE_NETWORK_ERROR",
                        f"GitHub redirected the example metadata request (HTTP {response.status_code}).",
                        "Retry or use the example directly from GitHub.",
                    )
                response.raise_for_status()
                try:
                    metadata = response.json()
                    entries = metadata["tree"]
                except (ValueError, KeyError, TypeError):
                    metadata = {}
                    entries = None
                if metadata.get("truncated") or not isinstance(entries, list) or not entries:
                    raise _content_error() from None
            files = _validate_tree_entries(entries, source_path)
            try:
                destination.mkdir()
            except FileExistsError:
                _destination_exists(destination)
            destination_created = True
            content_directory = destination / destination_path if destination_path else destination
            for entry, relative_parts in files:
                relative = entry["path"]
                target = content_directory.joinpath(*relative_parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                repository_path = f"{source_path}/{relative}"
                raw_url = (
                    f"https://raw.githubusercontent.com/{REPOSITORY}/{revision}/{quote(repository_path, safe='/')}"
                )
                with session.get(raw_url, stream=True, timeout=timeout) as response:
                    response.raise_for_status()
                    with target.open("wb") as target_file:
                        for chunk in response.iter_content(1024 * 1024):
                            target_file.write(chunk)
                if str(entry.get("mode")) == "100755":
                    target.chmod(0o755)
    except requests.exceptions.InvalidHeader:
        raise ExampleError(
            "EXAMPLE_NETWORK_ERROR",
            "Could not send the GitHub request because an HTTP header is invalid.",
            "Check the GitHub token environment variables and retry.",
        ) from None
    except requests.RequestException as error:
        hint = "Check GitHub access and your network settings, then retry."
        if destination_created:
            hint = f"Remove the incomplete destination at {destination}, then retry."
        raise ExampleError(
            "EXAMPLE_NETWORK_ERROR",
            f"Could not download the NVFlare example: {error}",
            hint,
        ) from None


def _provenance(version_info, revision, name, entry, destination_path=None):
    result = {
        "schema_version": 1,
        "repository": REPOSITORY,
        "revision": revision,
        "example": name,
        "source_path": entry["source_path"],
        "source_url": f"https://github.com/{REPOSITORY}/tree/{revision}/{entry['source_path']}",
        "nvflare_version": version_info.get("version"),
    }
    if destination_path:
        result["destination_path"] = destination_path
    if entry.get("dependencies"):
        result["dependencies"] = list(entry["dependencies"])
    return result


def _write_provenance(directory, provenance):
    (directory / PROVENANCE_FILE).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def _component_reuse_status(directory, expected):
    provenance_file = directory / PROVENANCE_FILE
    try:
        existing = json.loads(provenance_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "incomplete"
    except (OSError, ValueError):
        return "conflict"
    if not isinstance(existing, dict):
        return "conflict"
    identity_matches = all(
        existing.get(key) == expected.get(key)
        for key in ("repository", "revision", "example", "source_path", "destination_path")
    )
    if not identity_matches:
        return "conflict"
    if not any(path != provenance_file and not path.is_symlink() and path.is_file() for path in directory.rglob("*")):
        return "incomplete"
    return "matching"


def _dependency_order(catalog, name):
    ordered = []
    visited = set()

    def visit(current):
        if current in visited:
            return
        for dependency in catalog[current].get("dependencies", []):
            visit(dependency)
        visited.add(current)
        ordered.append(current)

    visit(name)
    return ordered


def _dependency_destination(root, entry):
    source_path = PurePosixPath(entry["source_path"])
    return root.joinpath(*source_path.parts[1:])


def _dependency_conflict(name, directory):
    raise ExampleError(
        "EXAMPLE_DEPENDENCY_CONFLICT",
        f"Example destination does not contain the matching {name} example: {directory}",
        "Move the existing path or choose another --dest, then retry.",
    )


def _dependency_incomplete(name, directory):
    raise ExampleError(
        "EXAMPLE_DEPENDENCY_CONFLICT",
        f"Example component is incomplete for {name}: {directory}",
        f"Remove the incomplete component at {directory}, then retry. If it contains unrelated files, move it "
        "or choose another --dest instead.",
    )


def _prepare_dependency_parent(root, directory):
    relative = directory.relative_to(root)
    current = root
    for part in relative.parts[:-1]:
        current /= part
        if current.is_symlink() or (current.exists() and not current.is_dir()):
            _dependency_conflict(relative.as_posix(), current)
        current.mkdir(exist_ok=True)


def _incomplete_download_hint(destination, destination_existed, action):
    if destination_existed:
        return (
            f"Preserve the pre-existing destination at {destination}. Remove only any incomplete example component "
            f"created inside it, then {action}."
        )
    return f"Remove any incomplete destination at {destination}, then {action}."


def _get_example_with_dependencies(version_info, revision, catalog, name, destination):
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        _destination_exists(destination)
    destination.mkdir(exist_ok=True)

    components = []
    requested_directory = None
    requested_provenance = None
    for component_name in _dependency_order(catalog, name):
        entry = catalog[component_name]
        component_directory = _dependency_destination(destination, entry)
        provenance = _provenance(version_info, revision, component_name, entry)
        reused = False
        _prepare_dependency_parent(destination, component_directory)
        if component_directory.exists() or component_directory.is_symlink():
            if component_directory.is_symlink() or not component_directory.is_dir():
                _dependency_conflict(component_name, component_directory)
            reuse_status = _component_reuse_status(component_directory, provenance)
            if reuse_status == "matching":
                reused = True
            elif reuse_status == "incomplete":
                _dependency_incomplete(component_name, component_directory)
            else:
                _dependency_conflict(component_name, component_directory)
        else:
            _download_example(revision, entry["source_path"], component_directory)
            _write_provenance(component_directory, provenance)
        components.append({"name": component_name, "directory": str(component_directory), "reused": reused})
        if component_name == name:
            requested_directory = component_directory
            requested_provenance = provenance

    return requested_directory, requested_provenance, components


def _may_replace_nvflare(line, installed):
    if not line.lstrip().lower().startswith("nvflare"):
        return False
    try:
        requirement = Requirement(re.split(r"\s+#", line, maxsplit=1)[0].strip())
        name = canonicalize_name(requirement.name)
        if name not in {"nvflare", "nvflare-nightly"}:
            return False
        if requirement.marker and not requirement.marker.evaluate():
            return False
    except (InvalidRequirement, InvalidVersion, UndefinedComparison, UndefinedEnvironmentName):
        return False

    # pip accepts an already installed prerelease if it satisfies the version bounds.
    return (
        name == "nvflare-nightly"
        or bool(requirement.url)
        or not requirement.specifier.contains(installed, prereleases=True)
    )


def _dependency_warnings(version, destination, directories):
    """Check direct NVFlare requirements without executing pip or following file references."""
    try:
        installed = Version(version)
    except (TypeError, InvalidVersion):
        return []

    warnings = []
    for directory in directories:
        for path in sorted(directory.rglob("requirements.txt")):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                with path.open(encoding="utf-8-sig") as stream:
                    if not any(_may_replace_nvflare(line, installed) for line in stream):
                        continue
            except (OSError, UnicodeError):
                continue
            warnings.append(
                {
                    "code": "EXAMPLE_DEPENDENCY_GUIDANCE",
                    "message": f"{path.relative_to(destination)} may replace the installed NVFlare {version}.",
                    "hint": "Check the NVFlare requirement before installing. Use a separate virtual environment "
                    "if the example needs a different version.",
                }
            )
    return warnings


def get_example(version_info, catalog, *, name, destination=None):
    if name not in catalog:
        raise ExampleError(
            "EXAMPLE_UNKNOWN",
            f"Unknown example: {name}.",
            "Run 'nvflare examples list' to choose an available short name.",
        )
    destination = Path(destination or name).expanduser().absolute()
    entry = catalog[name]
    dependencies = entry.get("dependencies", [])
    if not dependencies and (destination.exists() or destination.is_symlink()):
        _destination_exists(destination)
    if not destination.parent.is_dir():
        raise ExampleError(
            "EXAMPLE_DESTINATION_INVALID",
            f"Destination parent does not exist: {destination.parent}",
            "Create the parent directory or choose --dest under an existing directory.",
        )

    revision = _source_revision(version_info)
    destination_path = entry.get("destination_path")
    components = None
    if dependencies:
        content_directory, provenance, components = _get_example_with_dependencies(
            version_info, revision, catalog, name, destination
        )
    else:
        _download_example(revision, entry["source_path"], destination, destination_path)
        content_directory = destination / destination_path if destination_path else destination
        provenance = _provenance(version_info, revision, name, entry, destination_path)
        _write_provenance(destination, provenance)
    directories = [Path(component["directory"]) for component in components] if components else [content_directory]
    # In editable installs, pip can see a different version from the checkout used for the download.
    try:
        installed_version = get_package_version("nvflare")
    except PackageNotFoundError:
        installed_version = version_info.get("version")
    warnings = _dependency_warnings(installed_version, destination, directories)

    readme = next(
        (
            candidate
            for candidate in (content_directory / "README.md", content_directory / "README.rst")
            if candidate.is_file()
        ),
        None,
    )
    if readme is None:
        warnings.append(
            {
                "code": "EXAMPLE_README_MISSING",
                "message": "The downloaded example does not contain a root README.",
                "hint": "Inspect the downloaded files for dependency, preparation, and run instructions.",
            }
        )
    result = {
        **provenance,
        "directory": str(content_directory if components is not None else destination),
        "readme": str(readme) if readme else None,
        "warnings": warnings,
    }
    if components is not None:
        result["download_root"] = str(destination)
        result["components"] = components
    return result


def handle_examples_cmd(args):
    key = getattr(args, "examples_sub_cmd", None)
    if key not in _parsers:
        output_error_message(
            "INVALID_ARGS", f"Unknown examples subcommand: {key}.", "Run nvflare examples --help.", exit_code=4
        )
    handle_schema_flag(
        _parsers[key],
        "nvflare examples" + (f" {key}" if key else ""),
        _EXAMPLE_COMMANDS,
        sys.argv[1:],
        streaming=False,
        output_modes=["json"],
        mutating=key == "get",
        idempotent=key in {"list", "revision"},
        retry_token={"supported": False},
    )
    if key not in {"list", "get", "revision"}:
        output_error_message(
            "INVALID_ARGS", "An examples subcommand is required.", "Run nvflare examples --help.", exit_code=4
        )

    if key == "get":
        get_validated_connect_timeout()

    destination = None
    destination_existed = False
    try:
        if key == "revision":
            result = _example_revision(args.dir)
            if is_json_mode():
                output_ok(result)
            else:
                print_human(result["revision"])
            return

        catalog = _load_example_catalog()
        if key == "list":
            examples = [
                {
                    "name": name,
                    "category": entry["category"],
                    "source_path": entry["source_path"],
                    **({"dependencies": list(entry["dependencies"])} if entry.get("dependencies") else {}),
                }
                for name, entry in sorted(catalog.items(), key=lambda item: (item[1]["category"], item[0]))
            ]
            if is_json_mode():
                output_ok({"examples": examples})
            else:
                name_width = max(len("SHORT NAME"), *(len(example["name"]) for example in examples))
                category = None
                for example in examples:
                    if example["category"] != category:
                        if category is not None:
                            print_human("")
                        category = example["category"]
                        print_human(category.replace("-", " ").upper())
                        print_human(f"  {'SHORT NAME':<{name_width}}  SOURCE PATH")
                    print_human(f"  {example['name']:<{name_width}}  {example['source_path']}")
            return

        from nvflare import _version

        destination = Path(args.dest or args.name).expanduser().absolute()
        destination_existed = destination.exists() or destination.is_symlink()
        result = get_example(_version.get_versions(), catalog, name=args.name, destination=args.dest)
        if is_json_mode():
            output_ok(result)
        else:
            print_human(f"Downloaded example: {result['directory']}")
            print_human(f"Source: {result['source_url']}\n")
            for warning in result["warnings"]:
                print_human(f"Warning: {warning['message']}")
                print_human(f"{warning['hint']}\n")
            print_human("Next:")
            print_human(f"  cd {shlex.quote(result['directory'])}")
            if result["readme"]:
                readme_path = Path(result["readme"]).relative_to(result["directory"])
                print_human(f"\nFollow {readme_path} for dependency, preparation, and run instructions.")
    except ExampleError as error:
        output_error_message(error.code, str(error), error.hint, exit_code=1)
    except KeyboardInterrupt:
        hint = "Retry the command."
        if destination is not None:
            hint = _incomplete_download_hint(destination, destination_existed, "retry the command")
        output_error_message(
            "EXAMPLE_INTERRUPTED",
            "Example download interrupted.",
            hint,
            exit_code=130,
        )
    except (OSError, RuntimeError) as error:
        hint = "Check the path, permissions, free space, and installation, then retry."
        if destination is not None:
            hint = _incomplete_download_hint(
                destination,
                destination_existed,
                "check the path, permissions, free space, and installation, then retry",
            )
        output_error_message(
            "EXAMPLE_IO_ERROR",
            f"Cannot download the example: {error}",
            hint,
            exit_code=1,
        )
