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

"""Offline catalog views, following the federated statistics visualization pattern.

Open the job's ``catalog/`` output directory, a saved snapshot JSON file, or the dict returned by ``get_catalog(...)``.
The tabular views return DataFrames and pandas Stylers. ``show_contract`` displays a published ODCS document in Jupyter.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from html import escape
from pathlib import Path

import pandas as pd

from nvflare.app_common.fdn.catalog.common.artifacts import read_index
from nvflare.app_common.fdn.catalog.common.odcs import check_contract
from nvflare.app_common.fdn.catalog.common.payload import PayloadError, check_catalog_results
from nvflare.app_opt.fdn.catalog._legacy_snapshot import CatalogInfo, Relationship, ValidationError

UNKNOWN = "unknown"  # a published field without this property
PUBLISHED, UNAVAILABLE, SKIPPED = "published", "unavailable", "skipped"


@dataclass(frozen=True)
class _Entry:
    site: str
    dataset: str
    status: str  # published, unavailable or skipped
    tables: list | None = None
    format: str | None = None  # ODCS, or the source type a version 1 snapshot recorded
    observed_at: str | None = None


def _load(data) -> Mapping:
    if isinstance(data, (str, Path)):
        path = Path(data)
        if path.is_dir():
            data = read_index(path / "index.json")
        else:
            with path.open(encoding="utf-8") as stream:
                data = json.load(stream)
    if not isinstance(data, Mapping):
        raise ValueError("Expected a catalog output directory, snapshot JSON file path or its loaded dict.")
    try:
        if type(data.get("format_version")) is int and data["format_version"] == 1:
            if not isinstance(data.get("datasets"), list) or not isinstance(data.get("sites"), dict):
                raise PayloadError("invalid legacy result")
            results = data
        else:
            results = check_catalog_results(data)
    except PayloadError as error:
        raise ValueError(f"Not a catalog read result: {error}") from error
    if not isinstance(results.get("study"), str) or not results["study"]:
        raise ValueError("Not a catalog read result: it names no Study")
    return results


def _read_entries(results) -> list[_Entry]:
    entries = []
    for item in results["datasets"]:
        if not isinstance(item, Mapping) or not isinstance(item.get("site"), str) or not item["site"]:
            raise ValueError("Each published dataset needs a nonempty site.")
        if results["format_version"] == 1:
            try:
                catalog = CatalogInfo.from_wire({k: v for k, v in item.items() if k != "site"})
            except ValidationError as error:
                raise ValueError(
                    f"Invalid catalog metadata for {item['site']}/{item.get('dataset')}: {error}"
                ) from error
            tables = []
            for t in catalog.tables:
                positions = {name: pos for pos, name in enumerate(t.primary_key, start=1)}
                props = [
                    {
                        "name": c.name,
                        "physicalType": c.type,
                        "required": None if c.nullable is None else not c.nullable,
                        "primaryKey": c.name in positions,
                        "primaryKeyPosition": positions.get(c.name, -1),
                    }
                    for c in t.columns
                ]
                tables.append({"name": t.name, "properties": props, "relationships": t.relationships})
            entries.append(
                _Entry(item["site"], catalog.dataset, PUBLISHED, tables, catalog.provenance.source, catalog.observed_at)
            )
        else:
            contract = item["contract"]
            check_contract(contract)
            entries.append(_Entry(item["site"], item["dataset"], PUBLISHED, contract.get("schema", []), "ODCS"))
    for site, info in results["sites"].items():
        if not isinstance(info, Mapping):
            raise ValueError(f"Invalid status for site {site}.")
        for status, key in ((UNAVAILABLE, "unavailable"), (SKIPPED, "skipped")):
            entries.extend(_Entry(site, name, status) for name in info.get(key) or [])
    return entries


def _property_paths(element, path="", ref=""):
    """Yield each ODCS property with its display path and optional contract-local ID path."""
    for prop in element.get("properties", []):
        # Escape literal path separators so a column named "a.b" stays distinct from b inside a.
        segment = prop["name"].replace("\\", "\\\\").replace(".", r"\.").replace("[", r"\[")
        name = f"{path}.{segment}" if path else segment
        prop_ref = f"{ref}/properties/{prop['id']}" if ref and prop.get("id") else ""
        yield prop, name, prop_ref
        yield from _property_paths(prop, name, prop_ref)
    if "items" in element:
        items = element["items"]
        yield items, path + "[]", ""
        yield from _property_paths(items, path + "[]", f"{ref}/items" if ref else "")
    for key, prop in element.get("map", {}).items():
        name = f"{path}.{key}"
        yield prop, name, ""
        yield from _property_paths(prop, name, f"{ref}/map/{key}" if ref else "")


def _relationships(table):
    for rel in table.get("relationships", []):
        yield None, rel
    for prop, name, _ in _property_paths(table):
        for rel in prop.get("relationships", []):
            yield name, rel


class CatalogVisualization:
    """Reusable views over one catalog read's results.

    Sources and type names are shown as published; no type equivalence or scientific compatibility is inferred.
    Datasets a site reported as unavailable, or skipped for its read budget, appear by name without metadata.
    """

    def __init__(self, data):
        self._results = _load(data)
        entries = _read_entries(self._results)
        keys = [(entry.site, entry.dataset) for entry in entries]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate site/dataset entries in the catalog results.")
        self._entries = sorted(entries, key=lambda entry: (entry.site, entry.dataset))

    @property
    def study(self) -> str:
        """The Study this catalog read covered."""
        return self._results["study"]

    def _titled(self, frame, title, description):
        """A styled view whose title names the Study, so every rendered table says which Study it describes."""
        return self._style(frame, f"{title} · Study {self.study}", description)

    def get_sites(self):
        """One row per site the read targeted: its status, reason code and dataset counts."""
        published = {}
        for entry in self._entries:
            if entry.status == PUBLISHED:
                published[entry.site] = published.get(entry.site, 0) + 1
        return pd.DataFrame(
            [
                {
                    "site": site,
                    "status": info.get("status"),
                    "reason_code": info.get("reason_code"),
                    "published": published.get(site, 0),
                    "unavailable": len(info.get("unavailable") or []),
                    "skipped": len(info.get("skipped") or []),
                }
                for site, info in sorted(self._results["sites"].items())
            ],
            columns=["site", "status", "reason_code", "published", "unavailable", "skipped"],
        )

    def show_sites(self):
        """Display each site's status in this read."""
        return self._titled(
            self.get_sites(),
            "Site status",
            "OK: the site completed its read. FAILED: its configuration could not be used. "
            "NO_RESULT: no result arrived, for example after a timeout or disconnect.",
        )

    def _select(self, site=None, dataset=None):
        return [
            entry
            for entry in self._entries
            if (site is None or entry.site == site) and (dataset is None or entry.dataset == dataset)
        ]

    @staticmethod
    def _style(frame, title=None, description=None):
        # Catalog text is site supplied: escape both values and labels in notebook HTML.
        styled = (
            frame.style.format(escape="html", na_rep="not published", precision=0)
            .format_index(escape="html", axis=0)
            .format_index(escape="html", axis=1)
        )
        if title:
            # Captions travel with the rendered table, including under %run, which
            # omits the notebook's Markdown cells. Table names are site supplied.
            styled.set_caption(f"<strong>{escape(title)}</strong><br>{escape(description or '')}")
            styled.set_table_styles(
                [
                    {
                        "selector": "caption",
                        "props": [
                            ("caption-side", "top"),
                            ("text-align", "left"),
                            ("font-size", "1rem"),
                            ("line-height", "1.5"),
                            ("padding", "1rem 0 0.5rem"),
                        ],
                    }
                ],
                overwrite=False,
            )
        return styled

    def get_datasets(self, site=None, dataset=None):
        """One row per site/dataset: its metadata format (the source type in version 1), status and schema size."""
        rows = []
        for entry in self._select(site, dataset):
            rows.append(
                {
                    "site": entry.site,
                    "dataset": entry.dataset,
                    "format": entry.format,
                    "status": entry.status,
                    "tables": len(entry.tables) if entry.tables is not None else None,
                    "columns": (
                        sum(len(t.get("properties", [])) for t in entry.tables) if entry.tables is not None else None
                    ),
                    "observed_at": entry.observed_at,
                }
            )
        return pd.DataFrame(rows, columns=["site", "dataset", "format", "status", "tables", "columns", "observed_at"])

    def show_datasets(self, site=None, dataset=None):
        """Display the site/dataset overview."""
        return self._titled(
            self.get_datasets(site, dataset),
            "Site datasets",
            "One row per site and dataset, with its metadata format, status and published table/column counts. "
            "Contracts do not name the kind of database or file behind a dataset.",
        ).format(escape="html", na_rep="unknown", subset=["observed_at"])

    def show_contract(self, site: str, dataset: str):
        """Display a published ODCS contract from this snapshot as an offline notebook page."""
        from IPython.display import HTML

        title = escape(f"Study {self.study} · {site} / {dataset}")
        if self._results["format_version"] == 1:
            return HTML(f"<p><strong>{title}</strong><br>Version 1 snapshots contain table metadata only.</p>")
        for item in self._results["datasets"]:
            if item["site"] == site and item["dataset"] == dataset:
                break
        else:
            return HTML(f"<p><strong>{title}</strong><br>This snapshot has no published contract for this dataset.</p>")

        from datacontract.data_contract import DataContract

        contract = DataContract(data_contract_str=json.dumps(item["contract"]), inline_references=False)
        page = contract.export("html")
        # The upstream page references CDN scripts. Show its static schema inside an isolated, offline frame.
        policy = (
            """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">"""
        )
        page = page.replace("<head>", f"<head>{policy}", 1)
        return HTML(
            f"<strong>{title}</strong>"
            f'<iframe title="{title}" sandbox="" srcdoc="{escape(page)}" width="100%" height="640"></iframe>'
        )

    def get_tables(self, site=None, dataset=None):
        """Published tables, column counts and declared primary keys."""
        return pd.DataFrame(
            [
                {
                    "site": entry.site,
                    "dataset": entry.dataset,
                    "table": table["name"],
                    "columns": len(table.get("properties", [])),
                    "primary_key": ", ".join(
                        p["name"]
                        for p in sorted(table.get("properties", []), key=lambda prop: prop.get("primaryKeyPosition", 0))
                        if p.get("primaryKey")
                    ),
                    "relationships": sum(1 for _ in _relationships(table)),
                }
                for entry in self._select(site, dataset)
                if entry.tables is not None
                for table in entry.tables
            ],
            columns=["site", "dataset", "table", "columns", "primary_key", "relationships"],
        )

    def show_tables(self, site=None, dataset=None):
        return self._titled(
            self.get_tables(site, dataset),
            "Published tables",
            "Tables, column counts, primary keys and relationship counts for each site and dataset.",
        )

    def get_schema(self, table, site=None, dataset=None):
        """One row per reported field. Nested fields retain their top-level column position."""
        rows = []
        for entry in self._select(site, dataset):
            if entry.tables is None:
                continue
            for info in entry.tables:
                if info["name"] != table:
                    continue
                for position, column in enumerate(info.get("properties", []), start=1):
                    for field, path, _ in _property_paths({"properties": [column]}):
                        rows.append(
                            {
                                "site": entry.site,
                                "dataset": entry.dataset,
                                "position": position,
                                "column": path,
                                "type": field.get("physicalType") or field.get("logicalType") or UNKNOWN,
                                "nullable": None if field.get("required") is None else not field["required"],
                                "primary_key": field.get("primaryKey"),
                            }
                        )
        return pd.DataFrame(rows, columns=["site", "dataset", "position", "column", "type", "nullable", "primary_key"])

    def show_schema(self, table, site=None, dataset=None):
        return self._titled(
            self.get_schema(table, site, dataset),
            f"Table schema: {table}",
            "Columns in source order, with reported types, nullability and primary-key membership.",
        ).format(escape="html", na_rep="unknown", subset=["nullable", "primary_key"])

    def _comparison(self, values, index, site, dataset):
        entries = self._select(site, dataset)
        columns = pd.MultiIndex.from_tuples([(e.site, e.dataset) for e in entries], names=["site", "dataset"])
        frame = pd.DataFrame(index=pd.Index(index, name="table"), columns=columns)
        for entry in entries:
            key = (entry.site, entry.dataset)
            for name, value in values.get(key, {}).items():
                frame.at[name, key] = value
        frame.attrs["unavailable"] = [(e.site, e.dataset) for e in entries if e.tables is None]
        return frame

    def get_table_comparison(self, site=None, dataset=None):
        """Compare published table presence and column counts across site/dataset pairs."""
        values = {
            (entry.site, entry.dataset): {table["name"]: len(table.get("properties", [])) for table in entry.tables}
            for entry in self._select(site, dataset)
            if entry.tables is not None
        }
        tables = sorted({table for counts in values.values() for table in counts})
        return self._comparison(values, tables, site, dataset)

    def get_column_comparison(self, table, site=None, dataset=None, field="type"):
        """Compare type, nullable or primary_key, including across differently named datasets."""
        if field not in ("type", "nullable", "primary_key"):
            raise ValueError("field must be 'type', 'nullable', or 'primary_key'")
        schema = self.get_schema(table, site, dataset)
        values = {}
        for row in schema.to_dict("records"):
            value = row[field]
            if field in ("nullable", "primary_key"):
                value = UNKNOWN if value is None else ("yes" if value else "no")
            values.setdefault((row["site"], row["dataset"]), {})[row["column"]] = value
        # Preserve first observed order, appending columns found only at later sources.
        columns = list(dict.fromkeys(schema["column"]))
        frame = self._comparison(values, columns, site, dataset)
        frame.index.name = "column"
        return frame

    @staticmethod
    def _comparison_styles(frame, differences):
        styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
        styles[frame.isna()] = "background-color: #fce4e4"
        if differences:
            for index, row in frame.iterrows():
                # A source that did not report a value does not disagree with one that did.
                reported = row.notna() & (row != UNKNOWN)
                if row[reported].nunique() > 1:
                    styles.loc[index, reported] = "background-color: #fff0c2"
        for column in frame.attrs.get("unavailable", []):
            styles[column] = "background-color: #e5e7eb"
        return styles

    def _show_comparison(self, frame, title, description, differences=False):
        styles = self._comparison_styles(frame, differences)
        styled = self._titled(frame, title, description).apply(lambda _: styles, axis=None)
        for column in frame.attrs.get("unavailable", []):
            styled = styled.format(escape="html", na_rep="unavailable", subset=[column])
        return styled

    def show_table_comparison(self, site=None, dataset=None):
        return self._show_comparison(
            self.get_table_comparison(site, dataset),
            "Table comparison across sites and datasets",
            "Numbers are published column counts. Red: table not published; gray: dataset not read (unavailable or skipped). "
            "Source permissions and configuration determine visibility.",
        )

    def show_column_comparison(self, table, site=None, dataset=None, field="type"):
        frame = self.get_column_comparison(table, site, dataset, field)
        title, description = {
            "type": ("Column type comparison", "Types are shown as reported by each source."),
            "nullable": (
                "Column nullability comparison",
                "Yes means nullable; no means not nullable; unknown means nullability was not reported.",
            ),
            "primary_key": (
                "Primary key comparison",
                "Yes marks a primary-key column; no marks a non-key column; unknown means it was not reported.",
            ),
        }[field]
        return self._show_comparison(
            frame,
            f"{title}: {table}",
            description
            + " Yellow: different reported values; red: column not published; gray: dataset not read (unavailable or skipped).",
            differences=True,
        )

    def get_relationships(self, site=None, dataset=None):
        rows = []
        for entry in self._select(site, dataset):
            tables = entry.tables or []
            names = {
                ref: (table["name"], path)
                for table in tables
                if table.get("id")
                for _, path, ref in _property_paths(table, ref=f"schema/{table['id']}")
                if ref
            }

            def references(value):
                refs = value if isinstance(value, list) else [value]
                resolved = []
                for ref in refs:
                    if ref.lstrip("/") in names:
                        resolved.append(names[ref.lstrip("/")])
                    elif "/" in ref or "#" in ref:
                        # An external or unresolved ID reference remains meaningful verbatim.
                        resolved.append(("", ref))
                    else:
                        table_name, sep, column = ref.partition(".")
                        resolved.append((table_name, column) if sep else ("", ref))
                return resolved

            for table in tables:
                for path, rel in _relationships(table):
                    if isinstance(rel, Relationship):
                        # Version 1 stores literal names separately. Dots can be part of either column name.
                        columns = ", ".join(rel.columns)
                        targets = [(rel.target_table, col) for col in rel.target_columns]
                    else:
                        columns = path if path is not None else ", ".join(col for _, col in references(rel["from"]))
                        targets = references(rel["to"])
                    target_tables = {name for name, _ in targets}
                    target = (
                        f"{targets[0][0]}({', '.join(col for _, col in targets)})"
                        if len(target_tables) == 1 and targets[0][0]
                        else ", ".join(f"{name}.{col}" if name else col for name, col in targets)
                    )
                    rows.append(
                        {
                            "site": entry.site,
                            "dataset": entry.dataset,
                            "table": table["name"],
                            "columns": columns,
                            "references": target,
                        }
                    )
        return pd.DataFrame(rows, columns=["site", "dataset", "table", "columns", "references"])

    def show_relationships(self, site=None, dataset=None):
        return self._titled(
            self.get_relationships(site, dataset),
            "Declared table relationships",
            "Foreign-key columns and the tables/columns they reference, as published by each site.",
        )
