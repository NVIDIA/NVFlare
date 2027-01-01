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


import json

import pytest

from nvflare.app_common.fdn.catalog.common.limits import DEFAULT_LIMITS, ReadLimits
from nvflare.app_opt.fdn.catalog._metadata import ReadBudget
from nvflare.app_opt.fdn.catalog.odcs_contract_builder import build_odcs_contract
from tests.unit_test.app_opt.fdn.catalog.datasets import dataset_config

LIMITS = ReadLimits(**DEFAULT_LIMITS)


def test_dataset_snapshot_rejects_every_upstream_secret_field():
    pytest.importorskip("datacontract")
    from typing import get_args

    from datacontract.config import Config
    from datacontract.config.settings import env_name
    from pydantic import SecretStr

    from nvflare.apis.dataset_config_spec import DatasetConfigError

    for name, field in Config.model_fields.items():
        key = env_name(name, field)
        options = {"metadata_source": "host", "config": {key: "test-value"}}
        if field.annotation is SecretStr or SecretStr in get_args(field.annotation):
            with pytest.raises(DatasetConfigError, match="put it in secrets"):
                dataset_config(type_="snowflake", uri="snowflake://account", options=options)
        else:
            dataset, _ = dataset_config(type_="snowflake", uri="snowflake://account", options=options)
            assert dataset.options["config"][key] == "test-value"


def test_importer_rejects_inline_credentials_in_a_programmatic_dataset():
    pytest.importorskip("datacontract")
    from nvflare.apis.dataset_config_spec import DatasetConfig
    from nvflare.app_common.fdn.catalog.site.source_error import CatalogSourceError

    dataset = DatasetConfig(
        "study",
        "ds",
        "snowflake",
        "snowflake://account",
        None,
        {"metadata_source": "host", "config": {"DATACONTRACT_SNOWFLAKE_PRIVATE_KEY_FILE_PWD": "test-value"}},
    )
    with pytest.raises(CatalogSourceError, match="put it in secrets") as err:
        build_odcs_contract(dataset, None, ReadBudget(LIMITS), site="one")
    assert "test-value" not in str(err.value)


def test_configured_snowflake_import_uses_the_upstream_registry(monkeypatch):
    pytest.importorskip("datacontract")
    from datacontract.imports import snowflake_importer
    from datacontract.imports.odcs_helper import create_odcs
    from open_data_contract_standard.model import SchemaObject, SchemaProperty

    monkeypatch.setenv("SITE_READER_PASSWORD", "secret-value")
    dataset, secret = dataset_config(
        type_="snowflake",
        uri="snowflake://acme-west",
        options={
            "metadata_source": "host",
            "database": "clinical",
            "schema": "ehr",
            "config": {"DATACONTRACT_SNOWFLAKE_WAREHOUSE": "discovery"},
        },
        secrets={"DATACONTRACT_SNOWFLAKE_PASSWORD": "SITE_READER_PASSWORD"},
    )

    def read_metadata(account, database, schema, config):
        assert (account, database, schema) == ("acme-west", "clinical", "ehr")
        assert config.get_snowflake_warehouse() == "discovery"
        assert config.get_snowflake_password() == "secret-value"
        doc = create_odcs()
        doc.schema_ = [SchemaObject(name="visits", description="site-only", properties=[SchemaProperty(name="id")])]
        return doc

    monkeypatch.setattr(snowflake_importer, "import_snowflake_from_connector", read_metadata)
    doc = build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")
    assert doc["schema"] == [{"name": "visits", "properties": [{"name": "id"}]}]


@pytest.mark.parametrize("override", ["source", "format"])
def test_configured_import_rejects_reserved_arguments(override):
    from nvflare.app_common.fdn.catalog.site.source_error import CatalogSourceError

    dataset, secret = dataset_config(
        type_="snowflake", uri="snowflake://account", options={"metadata_source": "host", override: "other"}
    )
    with pytest.raises(CatalogSourceError, match="reserved"):
        build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")


def test_csv_projects_only_original_header_names(tmp_path):
    pytest.importorskip("datacontract")
    path = tmp_path / "site's private-file.csv"
    dataset, secret = dataset_config(path=path, type_="csv")
    prefix = '\ufeff"First, Name","a""b",Case,case\n'
    docs = []
    for suffix in ("", "private-marker,99,x,y\n", "0,1,2,3\n"):
        path.write_text(prefix + suffix, encoding="utf-8")
        docs.append(build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="site-1"))
    assert docs[0] == docs[1] == docs[2]
    assert docs[0]["schema"] == [
        {"name": "ds", "properties": [{"name": name} for name in ("First, Name", 'a"b', "Case", "case")]}
    ]
    assert "private" not in json.dumps(docs[0])
    assert docs[0]["id"] != build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="site-2")["id"]


@pytest.mark.parametrize("newline", ["\r", "\r\n", "\n"])
def test_csv_header_preserves_quoted_line_endings_and_ignores_row_encoding(tmp_path, newline):
    pytest.importorskip("datacontract")
    path = tmp_path / "visits.csv"
    path.write_bytes(f'id,"visit{newline}date"{newline}'.encode() + b"1,\xff")
    dataset, secret = dataset_config(path=path, type_="csv")
    contract = build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")
    assert contract["schema"][0]["properties"] == [{"name": "id"}, {"name": f"visit{newline}date"}]


@pytest.mark.parametrize("content", ["", "id,id\n", 'a,""\n', '"unterminated\n'])
def test_invalid_csv_header_is_refused(tmp_path, content):
    import csv

    from nvflare.app_common.fdn.catalog.site.source_error import CatalogSourceError

    pytest.importorskip("datacontract")
    path = tmp_path / "header.csv"
    path.write_text(content)
    dataset, secret = dataset_config(path=path, type_="csv")
    with pytest.raises((CatalogSourceError, csv.Error)):
        build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="site")


def test_sqlite_selection_imports_ddl_without_disclosing_external_foreign_keys(tmp_path):
    import sqlite3

    pytest.importorskip("datacontract")
    path = tmp_path / "source.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE private_target (id INTEGER PRIMARY KEY)")
        db.execute("CREATE TABLE visits (id INTEGER PRIMARY KEY, subject INTEGER REFERENCES private_target(id))")
    dataset, secret = dataset_config(type_="sql", path=path, options={"tables": ["visits"]})
    contract = build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")
    assert [table["name"] for table in contract["schema"]] == ["visits"]
    assert [col["name"] for col in contract["schema"][0]["properties"]] == ["id", "subject"]
    assert "private_target" not in json.dumps(contract)


def test_postgres_import_connects_with_the_dataset_credential(monkeypatch):
    pytest.importorskip("datacontract")
    psycopg = pytest.importorskip("psycopg")
    from unittest.mock import Mock

    # Stop at the database boundary, after the real upstream importer has selected its driver.
    connect = Mock(side_effect=RuntimeError("test connection reached"))
    monkeypatch.setattr(psycopg, "connect", connect)
    monkeypatch.setenv("SITE_DB_USER", "study_reader")
    monkeypatch.setenv("SITE_DB_PASSWORD", "test-password")
    dataset, secret = dataset_config(
        type_="sql",
        uri="postgresql://study.example:5544/clinical",
        options={"schema": "study"},
        secrets={"username": "SITE_DB_USER", "password": "SITE_DB_PASSWORD"},
    )
    with pytest.raises(RuntimeError, match="test connection reached"):
        build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")
    connect.assert_called_once_with(
        host="study.example", port=5544, dbname="clinical", user="study_reader", password="test-password"
    )


@pytest.mark.parametrize("relative", ["nominal.parquet", "visits/year=2026/part.parquet"])
def test_parquet_discovery_rejects_file_links_without_publishing_a_partial_schema(tmp_path, relative):
    pytest.importorskip("datacontract")
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    from nvflare.app_common.fdn.catalog.site.source_error import CatalogSourceError

    root = tmp_path / "approved"
    link = root / relative
    link.parent.mkdir(parents=True)
    outside = tmp_path / "outside.parquet"
    parquet.write_table(arrow.table({"internal_only": [1]}), outside)
    parquet.write_table(arrow.table({"id": [1]}), root / "safe.parquet")
    link.symlink_to(outside)
    dataset, secret = dataset_config(path=root)

    with pytest.raises(CatalogSourceError, match="symbolic link") as error:
        build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")
    assert str(tmp_path) not in str(error.value)
    assert outside.name not in str(error.value)


def test_partition_parts_must_have_matching_imported_schemas(tmp_path):
    pytest.importorskip("datacontract")
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    from nvflare.app_common.fdn.catalog.site.source_error import CatalogSourceError

    parts = tmp_path / "visits"
    parts.mkdir()
    parquet.write_table(arrow.table({"id": [1]}), parts / "a.parquet")
    parquet.write_table(arrow.table({"id": ["private"]}), parts / "b.parquet")
    dataset, secret = dataset_config(path=tmp_path)
    with pytest.raises(CatalogSourceError, match="inconsistent"):
        build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")


def test_partition_decimal_precision_and_scale_survive_publication(tmp_path):
    pytest.importorskip("datacontract")
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    from nvflare.app_common.fdn.catalog.site.source_error import CatalogSourceError

    parts = tmp_path / "prices"
    parts.mkdir()
    dataset, secret = dataset_config(path=tmp_path)
    for name in ("a", "b"):
        parquet.write_table(
            arrow.table({"price": arrow.array([], type=arrow.decimal128(10, 2))}), parts / f"{name}.parquet"
        )
    doc = build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")
    assert doc["schema"][0]["properties"][0]["physicalType"] == "DECIMAL(10,2)"
    parquet.write_table(arrow.table({"price": arrow.array([], type=arrow.decimal128(18, 6))}), parts / "b.parquet")
    with pytest.raises(CatalogSourceError, match="inconsistent"):
        build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")


@pytest.mark.parametrize("ddl", ["CREATE TABLE a(x INT, y, z TEXT)", "CREATE TABLE a AS SELECT 1 AS x, 'a' AS y"])
def test_sqlite_rejects_partial_imports(tmp_path, ddl):
    import sqlite3

    pytest.importorskip("datacontract")
    from nvflare.app_common.fdn.catalog.site.source_error import CatalogSourceError

    path = tmp_path / "source.db"
    with sqlite3.connect(path) as db:
        db.execute(ddl)
    dataset, secret = dataset_config(path=path, type_="sql")
    with pytest.raises(CatalogSourceError):
        build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")


def test_sqlite_unselected_virtual_table_needs_no_extension(tmp_path):
    import sqlite3

    pytest.importorskip("datacontract")
    path = tmp_path / "study.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE visits(id INTEGER)")
        # Model a database created at a site that had a virtual-table extension installed.
        db.execute("PRAGMA writable_schema=ON")
        db.execute(
            "INSERT INTO sqlite_schema(type,name,tbl_name,rootpage,sql) "
            "VALUES ('table','spatial','spatial',0,'CREATE VIRTUAL TABLE spatial USING site_extension(x)')"
        )
    with sqlite3.connect(path) as db, pytest.raises(sqlite3.OperationalError, match="no such module"):
        db.execute("SELECT * FROM pragma_table_xinfo('spatial')").fetchall()
    ds, secret = dataset_config(path=path, type_="sql", options={"tables": ["visits"]})
    tables = build_odcs_contract(ds, secret, ReadBudget(LIMITS), site="one")["schema"]
    assert [(t["name"], [p["name"] for p in t["properties"]]) for t in tables] == [("visits", ["id"])]


def test_duckdb_distinguishes_empty_and_missing_schema(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    from nvflare.app_common.fdn.catalog.site.source_error import CatalogSourceError

    path = tmp_path / "study.db"
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE SCHEMA empty_schema")
    for schema in ("empty_schema", "missing"):
        dataset, secret = dataset_config(path=path, type_="duckdb", options={"schema": schema})
        if schema == "empty_schema":
            pytest.importorskip("jsonschema")
            assert build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")["schema"] == []
        else:
            with pytest.raises(CatalogSourceError, match="schema unavailable"):
                build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")


def test_read_deadline_reaps_postgres_worker(monkeypatch):
    import os
    import subprocess
    from unittest.mock import MagicMock

    from nvflare.app_common.fdn.catalog.site.source_error import CatalogSourceError
    from nvflare.app_opt.fdn.catalog import catalog_discovery_worker

    monkeypatch.setenv("PGSSLMODE", "require")
    proc = MagicMock()
    proc.__enter__.return_value = proc
    proc.communicate.side_effect = subprocess.TimeoutExpired(["python"], 3)
    proc.poll.return_value = None
    start = MagicMock(return_value=proc)
    monkeypatch.setattr(catalog_discovery_worker.subprocess, "Popen", start)
    ds, _ = dataset_config(type_="sql", uri="postgresql://host/study?sslmode=verify-full")
    with pytest.raises(CatalogSourceError) as err:
        catalog_discovery_worker.run_catalog_discovery(ds, lambda key: "local-value", ReadBudget(LIMITS), site="one")
    assert err.value.budget
    assert start.call_args.kwargs["env"]["PGSSLMODE"] == "verify-full"
    assert os.environ["PGSSLMODE"] == "require"
    assert "local-value" not in str(start.call_args.args)
    request = json.loads(proc.communicate.call_args.args[0])
    assert request["dataset"]["uri"] == "postgresql://host/study"
    assert 0 < proc.communicate.call_args.kwargs["timeout"] <= LIMITS.max_duration_s
    proc.kill.assert_called_once()
    proc.wait.assert_called_once()


def _published_types(contract):
    return {p["name"]: (p.get("physicalType"), p.get("logicalType")) for p in contract["schema"][0]["properties"]}


def test_duckdb_enum_labels_stay_at_the_site(tmp_path):
    pytest.importorskip("datacontract")
    duckdb = pytest.importorskip("duckdb")
    path = tmp_path / "study.duckdb"
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TYPE dx_t AS ENUM ('HIV+', 'O''Neil, (Jane)')")
        db.execute("CREATE TABLE visits (id INTEGER, dx dx_t, history STRUCT(dx dx_t, year INTEGER), all_dx dx_t[])")
    dataset, secret = dataset_config(path=path, type_="duckdb")
    contract = build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")
    text = json.dumps(contract)
    assert "HIV" not in text and "Neil" not in text and "Jane" not in text
    types = _published_types(contract)
    assert types["dx"][0] == "ENUM"
    assert "ENUM" in types["history"][0] and "year" in types["history"][0]


def test_sqlite_type_labels_and_comments_stay_at_the_site(tmp_path):
    import sqlite3
    from contextlib import closing

    pytest.importorskip("datacontract")
    path = tmp_path / "study.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            """CREATE TABLE records (
                category "ENUM('private label', 'O''Brien')",
                flags "SET('private flag')",
                notes "TEXT DEFAULT 'private value'",
                opaque "private information here",
                score DOUBLE PRECISION,
                code VARCHAR /* private annotation */ (20),
                amount DECIMAL -- private note
                    (10,2)
            )"""
        )
    dataset, secret = dataset_config(path=path, type_="sql")
    contract = build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")
    text = json.dumps(contract)
    assert "private" not in text and "Brien" not in text
    types = _published_types(contract)
    assert types["category"][0] == "ENUM"
    assert types["flags"][0] == "SET"
    assert types["notes"] == types["opaque"] == (None, None)
    assert types["score"] == ("DOUBLE PRECISION", "number")
    assert types["code"] == ("VARCHAR(20)", "string")
    assert types["amount"] == ("DECIMAL(10,2)", "number")


def test_sqlite_publishes_declared_types(tmp_path):
    import sqlite3

    pytest.importorskip("datacontract")
    path = tmp_path / "study.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE p (a BOOLEAN, b DECIMAL(10,2), c VARCHAR(20), d DOUBLE, e BIGINT)")
    dataset, secret = dataset_config(path=path, type_="sql")
    contract = build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")
    assert _published_types(contract) == {
        "a": ("BOOLEAN", "boolean"),
        "b": ("DECIMAL(10,2)", "number"),
        "c": ("VARCHAR(20)", "string"),
        "d": ("DOUBLE", "number"),
        "e": ("BIGINT", "integer"),
    }


def test_foreign_key_that_odcs_cannot_express_does_not_lose_the_dataset(tmp_path):
    import sqlite3

    pytest.importorskip("datacontract")
    path = tmp_path / "study.db"
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE p ("patient id" INTEGER PRIMARY KEY)')
        db.execute("CREATE TABLE sites (id INTEGER PRIMARY KEY)")
        db.execute('CREATE TABLE v (x INTEGER REFERENCES p("patient id"), site INTEGER REFERENCES sites(id))')
    dataset, secret = dataset_config(path=path, type_="sql")
    tables = {t["name"]: t for t in build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")["schema"]}
    assert set(tables) == {"p", "sites", "v"}
    x, site = tables["v"]["properties"]
    assert not x.get("relationships")
    assert [rel["to"] for rel in site["relationships"]] == ["sites.id"]


def test_parquet_dictionary_encoding_is_published_as_the_value_type(tmp_path):
    pytest.importorskip("datacontract")
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")

    columns = {
        "sex": arrow.array(["F", "M"]).dictionary_encode(),
        "tags": arrow.array([[("a", 1)], []], type=arrow.map_(arrow.string(), arrow.int64())),
    }
    parquet.write_table(arrow.table(columns), tmp_path / "patients.parquet")
    dataset, secret = dataset_config(path=tmp_path)
    contract = build_odcs_contract(dataset, secret, ReadBudget(LIMITS), site="one")
    assert _published_types(contract) == {"sex": ("STRING", "string"), "tags": ("MAP", "map")}


def _worker_process(monkeypatch, returncode, output=b""):
    from unittest.mock import MagicMock

    from nvflare.app_opt.fdn.catalog import catalog_discovery_worker

    proc = MagicMock(returncode=returncode)
    proc.__enter__.return_value = proc
    proc.communicate.return_value = (output, None)
    start = MagicMock(return_value=proc)
    monkeypatch.setattr(catalog_discovery_worker.subprocess, "Popen", start)
    return catalog_discovery_worker.run_catalog_discovery, start


@pytest.mark.parametrize(
    "returncode,output,reason",
    [
        pytest.param(-9, b"", "exit code -9", id="killed"),
        pytest.param(0, b" " * 1100, "size limit", id="oversized"),
        pytest.param(0, b'{"calls_left": 1}', "incomplete", id="incomplete"),
        pytest.param(0, b'{"calls_left": 5, "contract": {}}', "call count", id="over-grant"),
        pytest.param(0, b'{"calls_left": -1, "contract": {}}', "call count", id="negative"),
        pytest.param(0, b'{"calls_left": true, "contract": {}}', "call count", id="boolean"),
    ],
)
def test_worker_without_reliable_accounting_spends_the_grant(monkeypatch, returncode, output, reason):
    from nvflare.app_common.fdn.catalog.site.source_error import CatalogSourceError
    from nvflare.app_opt.fdn.catalog import catalog_discovery_worker

    monkeypatch.setattr(catalog_discovery_worker, "MAX_CONTRACT_BYTES", 64)
    run, _ = _worker_process(monkeypatch, returncode, output)
    ds, _ = dataset_config(type_="duckdb", path="study.duckdb")
    budget = ReadBudget(ReadLimits(60, 4, 200))
    with pytest.raises(CatalogSourceError, match=reason) as err:
        run(ds, None, budget, site="one")
    assert not err.value.budget
    assert budget.calls_left == 0
    with pytest.raises(CatalogSourceError, match="call budget exceeded"):
        budget.request()


def test_worker_reporting_a_source_error_returns_only_unused_calls(monkeypatch):
    from nvflare.app_common.fdn.catalog.site.source_error import CatalogSourceError

    reply = {"reason": "unavailable", "budget_exceeded": False, "calls_left": 1}
    run, _ = _worker_process(monkeypatch, 0, json.dumps(reply).encode())
    ds, _ = dataset_config(type_="duckdb", path="study.duckdb")
    budget = ReadBudget(ReadLimits(60, 4, 200))
    with pytest.raises(CatalogSourceError, match="unavailable"):
        run(ds, None, budget, site="one")
    assert budget.calls_left == 1


def test_unity_catalog_worker_ignores_ambient_oauth_selection(monkeypatch):
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "ambient")
    run, start = _worker_process(monkeypatch, 0, json.dumps({"contract": {}, "calls_left": 1}).encode())
    ds, _ = dataset_config(type_="unity-catalog", uri="https://uc.example", options={"catalog": "c", "schema": "s"})
    run(ds, None, ReadBudget(LIMITS), site="one")
    assert start.call_args.kwargs["env"]["DATABRICKS_AUTH_TYPE"] == "pat"


def test_failure_reason_has_no_source_text():
    from nvflare.app_common.fdn.catalog.site.source_error import CatalogSourceError
    from nvflare.app_opt.fdn.catalog.catalog_discovery_worker import _safe_reason

    assert _safe_reason(CatalogSourceError("requested table unavailable")) == "requested table unavailable"
    assert _safe_reason(RuntimeError("password=x at /data/private")) == "RuntimeError"
    missing = ModuleNotFoundError("No module named 'datacontract'", name="datacontract")
    assert _safe_reason(missing) == "ModuleNotFoundError: datacontract"
