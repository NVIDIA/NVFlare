# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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

from types import SimpleNamespace

import pytest

from nvflare.dashboard.application import blob
from nvflare.dashboard.application.constants import FLARE_DASHBOARD_NAMESPACE
from nvflare.dashboard.application.models import Project, db
from nvflare.dashboard.application.store import Store
from tests.dashboard_test_utils import KIT_PIN

SERVER_KIT_URL = FLARE_DASHBOARD_NAMESPACE + "/api/v1/servers/1/blob"


class TestProject:
    def test_application_config_route_redirects_to_project_configuration(self, client):
        response = client.get(FLARE_DASHBOARD_NAMESPACE + "/application-config")

        assert response.status_code == 302
        assert response.headers["Location"] == FLARE_DASHBOARD_NAMESPACE + "/project-configuration"

    def test_dashboard_page_routes_resolve(self, app, client):
        page_routes = [
            rule.rule
            for rule in app.url_map.iter_rules()
            if "GET" in rule.methods
            and "<" not in rule.rule
            and "/api/" not in rule.rule
            and (rule.rule == "/" or rule.rule.startswith(FLARE_DASHBOARD_NAMESPACE))
        ]

        for route in page_routes:
            response = client.get(route, follow_redirects=True)
            assert response.status_code == 200, f"Dashboard page route did not resolve: {route}"

    def test_application_config_route_preserves_custom_static_page(self, app, client, monkeypatch, tmp_path):
        custom_static_folder = tmp_path / "static"
        custom_page = custom_static_folder / "nvflare-dashboard" / "application-config.html"
        custom_page.parent.mkdir(parents=True)
        custom_page.write_text("custom application configuration", encoding="utf-8")
        monkeypatch.setattr(app, "static_folder", str(custom_static_folder))

        response = client.get(FLARE_DASHBOARD_NAMESPACE + "/application-config")

        assert response.status_code == 200
        assert response.text == "custom application configuration"

    def test_login(self, access_token):
        # login is already tested if access_token is not empty
        assert access_token

    def test_get_project(self, client, auth_header):
        response = client.get(FLARE_DASHBOARD_NAMESPACE + "/api/v1/project", headers=auth_header)

        assert response.status_code == 200
        assert response.json["project"]
        assert "cc_mode" not in response.json["project"]

    @pytest.mark.parametrize(
        "body", [{}, [], {"pin": 1234}, {"pin": "a" * 31}, {"pin": "a" * 129}, {"pin": KIT_PIN + "\n"}]
    )
    def test_server_kit_rejects_invalid_pin(self, client, auth_header, body):
        response = client.post(SERVER_KIT_URL, headers=auth_header, json=body)
        assert response.status_code == 400
        assert "pin" in response.json["errors"]
        assert "Content-Disposition" not in response.headers

    @pytest.mark.parametrize("has_result_dir", [False, True])
    def test_server_download_fails_when_provisioning_produces_no_kit(
        self, app, client, auth_header, monkeypatch, tmp_path, has_result_dir
    ):
        result_dir = str(tmp_path) if has_result_dir else None
        context = SimpleNamespace(get_result_location=lambda: result_dir)
        provisioner = SimpleNamespace(provision=lambda *_args, **_kwargs: context)
        monkeypatch.setattr(blob, "_get_provisioner", lambda *_args: provisioner)

        with app.app_context():
            project = Project.query.first()
            original = {column.name: getattr(project, column.name) for column in Project.__table__.columns}
        try:
            with app.app_context():
                Store.set_project({"short_name": "missing_kit", "server1": "localhost", "frozen": True})
            with pytest.raises(RuntimeError, match="Provisioning did not create the startup kit directory"):
                client.post(SERVER_KIT_URL, headers=auth_header, json={"pin": KIT_PIN})
        finally:
            with app.app_context():
                project = Project.query.first()
                for name, value in original.items():
                    setattr(project, name, value)
                db.session.commit()

    @pytest.mark.parametrize("legacy_cc_mode", [False, True])
    def test_patch_project_ignores_legacy_cc_mode(self, app, client, auth_header, legacy_cc_mode):
        with app.app_context():
            project = Project.query.first()
            original_cc_mode = project.cc_mode
            try:
                project.cc_mode = legacy_cc_mode
                db.session.commit()

                response = client.patch(
                    FLARE_DASHBOARD_NAMESPACE + "/api/v1/project",
                    headers=auth_header,
                    json={"cc_mode": not legacy_cc_mode},
                )

                assert response.status_code == 200
                assert response.json["status"] == "ok"
                assert "cc_mode" not in response.json["project"]
                db.session.expire_all()
                assert Project.query.first().cc_mode is legacy_cc_mode
            finally:
                project.cc_mode = original_cc_mode
                db.session.commit()

    def test_get_orgs(self, client, auth_header):
        response = client.get(FLARE_DASHBOARD_NAMESPACE + "/api/v1/organizations", headers=auth_header)

        assert response.status_code == 200
        assert response.json["client_list"]
