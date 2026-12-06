#!/usr/bin/env python3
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

"""Preflight model and dataset snapshots before running a converted Trainer job.

The generated NVFLARE job uses the local path this utility returns. Local paths
and Hub cache lookups stay offline. With the user's approval for the public
repository and revision, the caller can opt into anonymous Hub requests using
--allow-download. The utility logs the commit lookup and pinned snapshot
retrieval before making them. Hub JSON records the repository type, revision,
network opt-in, and token usage.

Usage
    python resolve_model_snapshot.py --source local --source-root /project models/checkpoint
    python resolve_model_snapshot.py --source hub org/model

Arguments
    ``identifier`` is a local path or a Hub repository ID. ``--source`` is
    required and selects ``local`` or ``hub``. Supply an absolute
    ``--source-root`` only for a relative local path. For Hub lookups, use
    ``--repo-type dataset`` for datasets (default ``model``), ``--cache-dir``
    for an alternate cache, and ``--revision`` for a requested cache ref.
    Use ``--allow-download`` after user approval. A supplied revision for a
    download must be a full commit SHA. An omitted revision uses the current
    commit found by a Hub metadata lookup. This flag permits outbound requests
    and writes to the selected Hub cache. Set ``HF_HUB_OFFLINE=1`` or
    ``TRANSFORMERS_OFFLINE=1`` to disable those requests.

Output
    Standard output contains one JSON object with ``status`` and
    ``resolved_path``. An expected miss has ``status="missing"``, a null
    path, and a ``reason``. Hub results include ``repo_type``, ``revision``,
    ``download_authorized``, and ``hub_token_used``. Successful Hub lookups
    report the snapshot commit SHA as ``revision``. Notices go to stderr.

Exit codes
    0 for a reported resolution result, including an expected miss.
    1 for an exception during resolution, with the error on stderr.
    2 for command-line syntax errors reported by argparse.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence
from urllib.parse import urlsplit

_COMMIT_SHA_RE = re.compile(r"[0-9a-fA-F]{40}")


def _load_huggingface_hub(identifier: str):
    from huggingface_hub import constants, snapshot_download
    from huggingface_hub.utils import LocalEntryNotFoundError, validate_repo_id

    validate_repo_id(identifier)
    return snapshot_download, LocalEntryNotFoundError, constants.ENDPOINT


def _resolve_hub_revision(identifier: str, repo_type: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    if repo_type == "model":
        revision = api.model_info(repo_id=identifier, token=False).sha
    elif repo_type == "dataset":
        revision = api.dataset_info(repo_id=identifier, token=False).sha
    else:
        raise ValueError("repo_type must be 'model' or 'dataset'")
    if not _COMMIT_SHA_RE.fullmatch(revision or ""):
        raise ValueError("Hub revision lookup did not return a 40-character commit SHA")
    return revision


def _report_hub_request(endpoint: str, identifier: str, repo_type: str, *, operation: str, revision: str) -> None:
    endpoint_url = urlsplit(endpoint)
    # Strip credentials and other sensitive URL components from the notice.
    origin = f"{endpoint_url.scheme}://{endpoint_url.netloc.rsplit('@', 1)[-1]}"
    print(
        f"Anonymous Hugging Face Hub {operation}. Destination={origin!r}, "
        f"repo_type={repo_type}, repo_id={identifier!r}, revision={revision!r}, token=False.",
        file=sys.stderr,
        flush=True,
    )


def resolve_model_snapshot(
    identifier: str,
    *,
    source: str,
    source_root: Optional[str] = None,
    allow_download: bool = False,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    repo_type: str = "model",
) -> Dict[str, Any]:
    """Return structured resolution evidence; an expected cache miss is not an error."""
    if source not in {"hub", "local"}:
        raise ValueError("source must be 'local' or 'hub'")
    if repo_type not in {"model", "dataset"}:
        raise ValueError("repo_type must be 'model' or 'dataset'")

    if source == "local":
        if repo_type != "model":
            raise ValueError("repo_type only applies to source='hub'")
        if allow_download or revision is not None or cache_dir is not None:
            raise ValueError("Hub download, revision, and cache options cannot be used with source='local'")
        candidate = Path(identifier).expanduser()
        if candidate.is_absolute():
            if source_root is not None:
                raise ValueError("source_root can only be used with a relative local identifier")
        else:
            if source_root is None:
                raise ValueError("relative local identifiers require an absolute source_root")
            root = Path(source_root).expanduser()
            if not root.is_absolute():
                raise ValueError("source_root must be an absolute path")
            candidate = root / candidate
        if candidate.exists():
            return {
                "download_authorized": False,
                "identifier": identifier,
                "resolved_path": str(candidate.resolve()),
                "source": "local",
                "status": "available",
            }
        return {
            "download_authorized": False,
            "identifier": identifier,
            "reason": "local_path_not_found",
            "resolved_path": None,
            "source": "local",
            "status": "missing",
        }

    if source_root is not None:
        raise ValueError("source_root can only be used with source='local'")
    offline = any(
        os.environ.get(name, "").strip().upper() in {"1", "ON", "YES", "TRUE"}
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )
    if allow_download and offline:
        raise ValueError(
            "--allow-download is blocked by Hugging Face offline mode (HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE)"
        )
    if allow_download and revision is not None and not _COMMIT_SHA_RE.fullmatch(revision):
        raise ValueError("authorized Hub downloads require a 40-character commit SHA revision")

    snapshot_download, local_entry_not_found, endpoint = _load_huggingface_hub(identifier)
    if allow_download:
        if revision is None:
            _report_hub_request(
                endpoint, identifier, repo_type, operation="commit lookup", revision="look up the current commit"
            )
            revision = _resolve_hub_revision(identifier, repo_type)
        _report_hub_request(
            endpoint,
            identifier,
            repo_type,
            operation="snapshot retrieval (may write to the Hub cache)",
            revision=revision,
        )

    try:
        download_args: Dict[str, Any] = {
            "repo_id": identifier,
            "cache_dir": cache_dir,
            "local_files_only": not allow_download,
            "token": False,
        }
        if repo_type != "model":
            download_args["repo_type"] = repo_type
        resolved_path = snapshot_download(
            revision=revision,
            **download_args,
        )
    except local_entry_not_found:
        if allow_download:
            raise
        return {
            "download_authorized": False,
            "hub_token_used": False,
            "identifier": identifier,
            "reason": "not_cached",
            "repo_type": repo_type,
            "resolved_path": None,
            "revision": revision,
            "source": "hub_cache",
            "status": "missing",
        }

    snapshot_path = Path(resolved_path)
    snapshot_revision = snapshot_path.name
    if snapshot_path.parent.name != "snapshots" or not _COMMIT_SHA_RE.fullmatch(snapshot_revision):
        raise ValueError("Hub did not return a cache snapshot path with a full commit SHA")
    if revision and _COMMIT_SHA_RE.fullmatch(revision) and revision.lower() != snapshot_revision.lower():
        raise ValueError("Hub snapshot commit SHA does not match the requested commit SHA")

    return {
        "download_authorized": allow_download,
        "hub_token_used": False,
        "identifier": identifier,
        "resolved_path": str(snapshot_path.resolve()),
        "repo_type": repo_type,
        "revision": snapshot_revision,
        "source": "hub_download_or_cache" if allow_download else "hub_cache",
        "status": "available",
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("identifier", help="Local artifact path or Hugging Face Hub repository ID")
    parser.add_argument("--source", choices=("local", "hub"), required=True, help="Identifier source type")
    parser.add_argument(
        "--source-root",
        help="Absolute original source-project root used to resolve a relative local identifier",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow anonymous outbound Hub requests and cache writes for an authorized public repository",
    )
    parser.add_argument("--revision", help="Hub revision for cache lookup or a full commit SHA for downloads")
    parser.add_argument("--cache-dir", help="Hugging Face Hub cache directory (defaults to the Hub's configured cache)")
    parser.add_argument(
        "--repo-type",
        choices=("model", "dataset"),
        default="model",
        help="Hugging Face Hub repository type; applies only to --source hub",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.source == "hub" and args.allow_download:
        cache = "the directory selected by --cache-dir" if args.cache_dir else "the configured Hugging Face Hub cache"
        print(
            "WARNING: --allow-download can make outbound requests to the Hugging Face Hub for commit lookup or "
            f"snapshot download and may write files to {cache}.",
            file=sys.stderr,
            flush=True,
        )
    result = resolve_model_snapshot(
        args.identifier,
        source=args.source,
        source_root=args.source_root,
        allow_download=args.allow_download,
        revision=args.revision,
        cache_dir=args.cache_dir,
        repo_type=args.repo_type,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
