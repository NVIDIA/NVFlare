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
import io
import logging
import os.path
import struct
import tempfile
import uuid
from typing import Any, BinaryIO, Optional, Union

from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.fobs.buf_list_stream import BufListStream
from nvflare.fuel.utils.fobs.datum import Datum, DatumManager, DatumType
from nvflare.fuel.utils.fobs.decomposer import Externalizer, Internalizer
from nvflare.fuel.utils.fobs.fobs import deserialize, get_dot_handler, serialize

logger = logging.getLogger(__name__)

# DAT: Datum App Type
HEADER_STRUCT = struct.Struct(">BBQ")  # marker(1), dot(1), size(8)
HEADER_LEN = HEADER_STRUCT.size

MARKER_MAIN = 100
MARKER_DATUM_TEXT = 101
MARKER_DATUM_BLOB = 102
MARKER_DATUM_FILE = 103

DATUM_ID_LEN = 16
MAX_BYTES_PER_READ = 1024 * 1024  # 1MB

DATUM_DIR_CONFIG_VAR = "datum_dir"

# this default should work for all systems. Can be overridden by NVFLARE_DATUM_DIR system environment variable.
DEFAULT_DATUM_DIR = os.path.join(os.path.abspath(os.sep), "tmp", "nvflare", "datums")


class _Header:
    def __init__(self, marker: int, dot: int, size: int):
        self.marker = marker
        self.dot = dot
        self.size = size

    @classmethod
    def from_bytes(cls, buffer: bytes):
        if len(buffer) < HEADER_LEN:
            raise ValueError("Header too short")

        marker, dot, size = HEADER_STRUCT.unpack_from(buffer, 0)
        return _Header(marker, dot, size)

    def to_bytes(self):
        return HEADER_STRUCT.pack(self.marker, self.dot, self.size)


def _write_datum_header(stream: BinaryIO, marker, dot, datum_id: str, value_size: int):
    datum_uuid = uuid.UUID(datum_id)
    datum_id_bytes = datum_uuid.bytes
    if len(datum_id_bytes) != DATUM_ID_LEN:
        raise RuntimeError(f"program error: datum ID length should be {DATUM_ID_LEN} but got {len(datum_id_bytes)}")
    header = _Header(marker, dot, DATUM_ID_LEN + value_size)
    stream.write(header.to_bytes())
    stream.write(datum_id_bytes)


def dump_to_stream(obj: Any, stream: BinaryIO, max_value_size=None, fobs_ctx: Optional[dict] = None):
    """
    Serialize the specified object to a stream of bytes. If the object contains any datums, they will be included
    into the result.

    The result may contain multiple sections:
    - the 1st section is the main body (serialized with fobs/msgpack) of the object
    - if the object contains large binary data, they will be converted to datums, and each datum has one section

    During serialization, large values are represented by datum references in the serialized main body. The input
    object is not modified.

    Args:
        obj: the object to be serialized.
        stream: the stream that serialized data will be written to.
        max_value_size: max size of bytes/str value allowed. If a value exceeds this, it will be converted to datum.
        If not specified, default is 10MB.
        fobs_ctx: context info

    Returns: None

    """
    mgr = DatumManager(max_value_size, fobs_ctx=fobs_ctx)
    externalizer = Externalizer(mgr)
    main_body = serialize(externalizer.externalize(obj), mgr)
    header = _Header(MARKER_MAIN, 0, len(main_body))
    stream.write(header.to_bytes())
    stream.write(main_body)

    datums = mgr.get_datums()
    for datum_id, datum in datums.items():
        if datum.datum_type is DatumType.TEXT:
            # text representation is platform specific.
            # we convert it to utf-8 based bytes, which is platform independent.
            data_bytes = datum.value.encode("utf-8")
            _write_datum_header(stream, MARKER_DATUM_TEXT, datum.dot, datum_id, len(data_bytes))
            stream.write(data_bytes)
        elif datum.datum_type is DatumType.BLOB:
            _write_datum_header(stream, MARKER_DATUM_BLOB, datum.dot, datum_id, len(datum.value))
            stream.write(datum.value)
        elif datum.datum_type is DatumType.FILE:
            # file type:
            file_path = datum.value
            if not os.path.exists(file_path):
                raise RuntimeError(f"{file_path} does not exist")

            if not os.path.isfile(file_path):
                raise RuntimeError(f"{file_path} is not a valid file")

            file_size = os.path.getsize(file_path)
            _write_datum_header(stream, MARKER_DATUM_FILE, datum.dot, datum_id, file_size)
            with open(file_path, "rb") as f:
                while True:
                    bytes_read = f.read(MAX_BYTES_PER_READ)
                    if not bytes_read:
                        break
                    stream.write(bytes_read)
        else:
            raise ValueError("Invalid datum type")


def _get_datum_id(stream: BinaryIO, header: _Header):
    """Get datum ID from the stream:
    - Read 16 bytes from the stream
    - Convert the bytes to hex string - this gives a UUID string without hyphens
    - Make a UUID object from the hex string
    - Convert it to string - this gives a UUID string with hyphens. This version is what we need!

    Args:
        stream: the stream that contains bytes to be deserialized
        header: the header of the section

    Returns: datum ID string

    """
    # get datum_id:
    if header.size < DATUM_ID_LEN:
        raise RuntimeError(f"not enough data for datum ID: expect {DATUM_ID_LEN} bytes but got {header.size}")

    uuid_bytes = stream.read(DATUM_ID_LEN)
    if not uuid_bytes:
        raise RuntimeError(f"cannot get {DATUM_ID_LEN} for datum ID")

    if len(uuid_bytes) != DATUM_ID_LEN:
        raise RuntimeError(f"expect {DATUM_ID_LEN} bytes for datum ID but got {len(uuid_bytes)}")

    header.size -= DATUM_ID_LEN  # adjust the size in header to be length of remaining data
    uuid_str = uuid_bytes.hex()  # this str version does not have "-" between parts
    return str(uuid.UUID(uuid_str))  # this str version has "-" between parts


def _get_one_section(stream: BinaryIO, expect_datum: bool):
    """
    Get one data section from the stream. A section represents a complete item: the main body of the serialized object
    or a Datum.

    Args:
        stream: the stream that contains the data
        expect_datum: whether the section is expected to be a Datum.

    Returns: a tuple of (header, datum_id, data_bytes)

    """
    buf = stream.read(HEADER_LEN)
    if not buf:
        return None, None, None

    if len(buf) != HEADER_LEN:
        raise RuntimeError(f"cannot get {HEADER_LEN} header bytes")

    header = _Header.from_bytes(buf)
    if header.size <= 0:
        raise RuntimeError(f"invalid size {header.size}")

    if expect_datum:
        if header.marker not in (MARKER_DATUM_BLOB, MARKER_DATUM_FILE, MARKER_DATUM_TEXT):
            raise RuntimeError(f"expect datum but got {header.marker}")
    else:
        if header.marker != MARKER_MAIN:
            raise RuntimeError(f"expect main but got {header.marker}")

    datum_id = None
    if expect_datum:
        datum_id = _get_datum_id(stream, header)

    data = stream.read(header.size)
    if not data:
        raise RuntimeError(f"cannot get {header.size} data bytes")

    if len(data) != header.size:
        raise RuntimeError(f"expect {header.size} bytes but got {len(data)}")
    if not isinstance(data, bytes):
        # BufListStream may assemble a section from network chunks into a
        # bytearray (or return a memoryview into one chunk). FOBS has always
        # exposed serialized sections as bytes, and consumers such as
        # safetensors require that exact type.
        data = bytes(data)

    return header, datum_id, data


def get_datum_dir():
    """When a file datum is received, the data will be stored in a temporary file under a predefined Datum Directory.
    This function returns this predefined Datum Directory. The function also tries to create the directory if
    it does not exist.

    The directory can be defined with a system environment variable: NVFLARE_DATUM_DIR.

    Returns: name of the datum directory

    Notes: temporary dir from tempfile must not be used! This is because the file must continue to exist after it is
    closed.

    """
    dir_name = ConfigService.get_str_var(name=DATUM_DIR_CONFIG_VAR, default=DEFAULT_DATUM_DIR)
    if not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)
    return dir_name


def _cleanup_staged_files(paths):
    for path in paths:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Could not remove a staged LOBS file")


def load_from_stream(stream: BinaryIO, fobs_ctx: Optional[dict] = None):
    """Load/deserialize data from the specified stream into an object.

    The data in the stream must be a well-formed serialized data. It has one or more sections:
    - The 1st section contains the main body of the object (serialized with fobs/msgpack)
    - Optionally, more datum sections follow, each representing a datum that is referenced in the main body.

    Args:
        stream: the stream that contains data to be deserialized.
        fobs_ctx: contextual info for decomposers

    Returns: an object

    """
    mgr = DatumManager(fobs_ctx=fobs_ctx)

    # get main body
    header, _, main_body = _get_one_section(stream, expect_datum=False)
    if not header:
        raise RuntimeError("invalid lobs content: missing main body")

    staged_paths = {}
    try:
        # try to get datums
        while True:
            header, datum_id, body = _get_one_section(stream, expect_datum=True)
            if not header:
                # all done
                break

            assert isinstance(header, _Header)
            if datum_id in mgr.get_datums():
                raise RuntimeError(f"duplicate datum ID: {datum_id}")
            if header.marker == MARKER_DATUM_TEXT:
                # the body is utf-8 encoded bytes
                text = body.decode("utf-8")
                datum = Datum.text_datum(text, header.dot)
            elif header.marker == MARKER_DATUM_BLOB:
                datum = Datum.blob_datum(body, header.dot)
            else:
                # put the value in a file
                with tempfile.NamedTemporaryFile(dir=get_datum_dir(), suffix=".dat", delete=False) as f:
                    staged_paths[datum_id] = f.name
                    f.write(body)
                datum = Datum.file_datum(f.name, header.dot)

            datum.datum_id = datum_id
            mgr.add_datum(datum)

        # process datums if needed
        datums = mgr.get_datums()
        for datum in datums.values():
            if not isinstance(datum, Datum):
                raise RuntimeError(f"datum {datum} should be Datum but got {type(datum)}")

            if datum.dot > 0:
                # this datum needs processing
                handler = get_dot_handler(datum.dot)
                if not handler:
                    raise RuntimeError(f"cannot find handler for Datum Object Type {datum.dot}")
                handler.process_datum(datum, mgr)
        internalizer = Internalizer(mgr)
        obj = deserialize(main_body, mgr)
        result = internalizer.internalize(obj)
        _cleanup_staged_files(path for datum_id, path in staged_paths.items() if not mgr.is_datum_referenced(datum_id))
        return result
    except BaseException:
        _cleanup_staged_files(staged_paths.values())
        raise


def dump_to_bytes(obj: Any, buffer_list=False, max_value_size=None, fobs_ctx: Optional[dict] = None):
    """Serialize an object to bytes

    Args:
        obj: object to be serialized
        max_value_size: the max size allowed for bytes/str value in the object. If a value exceeds this, it will be
        converted to datum. If not specified, default is 10MB.
        buffer_list: If true, returns buffer list to save memory
        fobs_ctx: context info for decomposers

    Returns: a bytes object

    """
    if buffer_list:
        bio = BufListStream()
    else:
        bio = io.BytesIO()
    dump_to_stream(obj, bio, max_value_size, fobs_ctx=fobs_ctx)
    return bio.getvalue()


def load_from_bytes(data: Union[bytes, list], fobs_ctx: Optional[dict] = None) -> Any:
    """Deserialize the bytes into an object

    Args:
        data: the bytes to be deserialized
        fobs_ctx: context info for decomposers

    Returns: an object

    """
    if isinstance(data, list):
        stream = BufListStream(data)
    else:
        stream = io.BytesIO(data)

    return load_from_stream(stream, fobs_ctx=fobs_ctx)


def dump_to_file(obj: Any, file_path: str, max_value_size=None, fobs_ctx: Optional[dict] = None):
    """Serialize the object and save result to the specified file.

    Args:
        obj: object to be serialized
        file_path: path of the file to store serialized data
        max_value_size: the max size allowed for bytes/str value in the object. If a value exceeds this, it will be
        converted to datum. If not specified, default is 10MB.
        fobs_ctx: context info for decomposers

    Returns: None

    """
    with open(file_path, "wb") as f:
        dump_to_stream(obj, f, max_value_size, fobs_ctx=fobs_ctx)


def load_from_file(file_path: str, fobs_ctx: Optional[dict] = None) -> Any:
    """Deserialized data in the specified file into an object

    Args:
        file_path: the file that contains data to be deserialized.
        fobs_ctx: context info for decomposers

    Returns: an object

    """
    with open(file_path, "rb") as f:
        return load_from_stream(f, fobs_ctx=fobs_ctx)
