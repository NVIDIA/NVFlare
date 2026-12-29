# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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

from pathlib import Path
from unittest.mock import patch

import pytest

from nvflare.apis.shareable import Shareable
from nvflare.apis.utils.decomposers import flare_decomposers
from nvflare.fuel.utils import fobs
from nvflare.fuel.utils.class_loader import get_class_name
from nvflare.fuel.utils.fobs import fobs as fobs_impl
from nvflare.fuel.utils.fobs import lobs
from nvflare.fuel.utils.fobs.datum import Datum, DatumManager, DatumType

BLOB_SIZE = 1024 * 1024  # 1M


class TestDatum:

    test_data = Shareable()
    test_data["data"] = {
        "key1": "Test",
        "blob1": bytes(BLOB_SIZE),
        "member": {"key2": 123, "blob2": bytearray(BLOB_SIZE)},
    }

    def test_datum(self):
        flare_decomposers.register()
        manager = DatumManager(BLOB_SIZE)
        buf = fobs.serialize(TestDatum.test_data, manager)
        assert len(buf) < BLOB_SIZE
        datums = manager.get_datums()
        assert len(datums) == 2

        data = fobs.deserialize(buf, manager)
        assert isinstance(data["data"]["blob1"], bytes)

    @pytest.mark.parametrize("registered", [False, True])
    def test_inline_file_datum_requires_file_section(self, isolated_fobs, monkeypatch, registered):
        fobs.register_data_classes(Datum)
        body = fobs.serialize(Datum(DatumType.FILE, None), DatumManager())
        if not registered:
            monkeypatch.delitem(fobs_impl._decomposers, get_class_name(Datum))

        with pytest.raises(ValueError, match="File datum must come from a LOBS file section"):
            fobs.deserialize(body, DatumManager())

    def test_lobs_rejects_unknown_datum_type(self):
        with pytest.raises(ValueError, match="Invalid datum type"):
            fobs.dumps(Datum(None, None))

    def test_received_file_datum_can_be_forwarded(self, tmp_path, monkeypatch):
        source = tmp_path / "source.dat"
        contents = b"file datum content"
        source.write_bytes(contents)
        first_receiver = tmp_path / "first"
        first_receiver.mkdir()
        second_receiver = tmp_path / "second"
        second_receiver.mkdir()

        monkeypatch.setattr(lobs, "get_datum_dir", lambda: first_receiver)
        received = fobs.loads(fobs.dumps({"file": Datum.file_datum(str(source))}))
        assert received["file"].datum_type is DatumType.FILE
        assert Path(received["file"].value).parent == first_receiver
        assert Path(received["file"].value).read_bytes() == contents

        monkeypatch.setattr(lobs, "get_datum_dir", lambda: second_receiver)
        forwarded = fobs.loads(fobs.dumps(received))
        assert forwarded["file"].datum_type is DatumType.FILE
        assert Path(forwarded["file"].value).parent == second_receiver
        assert Path(forwarded["file"].value).read_bytes() == contents

    def test_forwarding_retains_distinct_file_versions(self, isolated_fobs, tmp_path, monkeypatch):
        flare_decomposers.register()
        source = tmp_path / "source.dat"
        receiver = tmp_path / "receiver"
        receiver.mkdir()
        monkeypatch.setattr(lobs, "get_datum_dir", lambda: receiver)
        original = Datum.file_datum(str(source))

        source.write_bytes(b"first version")
        first = fobs.loads(fobs.dumps(original))
        source.write_bytes(b"second version")
        second = fobs.loads(fobs.dumps(original))
        assert first.datum_id == second.datum_id == original.datum_id

        combined = Shareable({"first": first, "second": second, "second_again": second})
        forwarded = fobs.loads(fobs.dumps(combined))

        assert first.datum_id == second.datum_id == original.datum_id
        assert Path(forwarded["first"].value).read_bytes() == b"first version"
        assert Path(forwarded["second"].value).read_bytes() == b"second version"
        assert forwarded["second"] is forwarded["second_again"]

    def test_lobs_cleans_up_unreferenced_files_after_success(self, isolated_fobs, tmp_path, monkeypatch):
        # Simulate a successful main body that does not refer to the staged datum.
        source = tmp_path / "source.dat"
        source.write_bytes(b"file content")
        receiver = tmp_path / "receiver"
        receiver.mkdir()
        monkeypatch.setattr(lobs, "get_datum_dir", lambda: receiver)
        payload = fobs.dumps({"file": Datum.file_datum(str(source))})
        retained = Path(fobs.loads(payload)["file"].value)
        monkeypatch.setattr(lobs, "deserialize", lambda *_args: {"value": "plain data"})

        for _ in range(3):
            assert fobs.loads(payload) == {"value": "plain data"}
            assert list(receiver.iterdir()) == [retained]

    def test_lobs_removes_only_files_staged_by_the_failed_decode(self, isolated_fobs, tmp_path, monkeypatch):
        source = tmp_path / "source.dat"
        source.write_bytes(b"file datum content")
        receiver = tmp_path / "receiver"
        receiver.mkdir()
        monkeypatch.setattr(lobs, "get_datum_dir", lambda: receiver)

        payload = fobs.dumps({"file": Datum.file_datum(str(source))})
        first_path = Path(fobs.loads(payload)["file"].value)

        def fail_deserialize(*_args):
            assert len(list(receiver.iterdir())) == 2
            raise ValueError("simulated decode failure")

        monkeypatch.setattr(lobs, "deserialize", fail_deserialize)
        with pytest.raises(ValueError, match="simulated decode failure"):
            fobs.loads(payload)

        assert list(receiver.iterdir()) == [first_path]
        assert first_path.read_bytes() == source.read_bytes()


def test_tensor_handler_loads_when_first_needed():
    pytest.importorskip("torch")
    from nvflare.app_opt.pt.decomposers import TensorDecomposer
    from nvflare.fuel.utils.fobs import dots

    with patch.dict(fobs_impl._dot_handlers, clear=True), patch.dict(fobs_impl._decomposers):
        fobs_impl._decomposers.pop("torch.Tensor", None)
        assert isinstance(fobs_impl.get_dot_handler(dots.TENSOR_DOWNLOAD), TensorDecomposer)
        assert fobs_impl.get_dot_handler(-1) is None
