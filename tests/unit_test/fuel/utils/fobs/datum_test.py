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
    def test_inline_file_datum_requires_file_section(self, monkeypatch, registered):
        fobs.register_data_classes(Datum)
        body = fobs.serialize(Datum(DatumType.FILE, None), DatumManager())
        if not registered:
            monkeypatch.setattr(fobs_impl, "_decomposers", fobs_impl._decomposers.copy())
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
