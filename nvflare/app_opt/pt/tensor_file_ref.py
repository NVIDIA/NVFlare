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

"""Locally owned, verified task tensor files, independent of worker lifetime."""

import io
import json
import os
import struct

from safetensors.torch import load

from .lazy_tensor_dict import TensorMetadata, read_safetensors_header


class _TensorFileRef:
    """Pin a verified single-tensor artifact without mapping its tensor data.

    The artifact reader validates the safetensors format and checksum before
    constructing this ref. A private link keeps the original inode alive even
    after receipt/closure cleanup unlinks its attempt name. A shared directory
    owner removes upload links after all refs/copies/transactions release them.
    Files are opened only while serving an item, independent of tensor count.
    """

    def __init__(self, stream, key, file_path, owner):
        stream.seek(0)
        size_field = stream.read(8)
        header_size = struct.unpack("<Q", size_field)[0] if len(size_field) == 8 else 0
        if not 0 < header_size <= min(1024 * 1024, os.fstat(stream.fileno()).st_size - 8):
            raise ValueError("invalid task tensor header size")
        header = read_safetensors_header(size_field + stream.read(header_size))
        if set(header) - {"__metadata__"} != {key}:
            raise ValueError("task tensor artifact must contain exactly its declared tensor")
        entry = header[key]
        self._offset = 8 + header_size
        self._size = os.fstat(stream.fileno()).st_size - self._offset
        if entry["data_offsets"] != [0, self._size]:
            raise ValueError("invalid task tensor data offsets")
        self._entry = entry
        self.key = key
        self._path = file_path
        self._owner = owner
        self._identity = os.fstat(stream.fileno())

    def get_metadata(self):
        return TensorMetadata(tuple(self._entry["shape"]), self._entry["dtype"], self._size)

    @property
    def nbytes(self):
        return self._size

    def serialize(self, key):
        """Read one artifact and rename its tensor to the FOBS wire item ID.

        The existing tensor-download protocol transfers complete safetensors
        items. Memory is therefore bounded by an item, not by the whole model.
        No tensor is reconstructed and no mapped tensor pages become resident.
        """
        header = json.dumps({key: self._entry}, separators=(",", ":")).encode("utf-8")
        header += b" " * (-len(header) % 8)
        data_offset = 8 + len(header)
        with open(self._path, "rb") as stream:
            if not os.path.samestat(os.fstat(stream.fileno()), self._identity):
                raise ValueError("task tensor upload file was replaced")
            stream.seek(self._offset)
            # Preallocate one bytes buffer. BytesIO.getvalue() shares its backing
            # bytes once all buffer views are released, avoiding a tensor-sized
            # read followed by a second tensor-sized concatenation allocation.
            with io.BytesIO() as output:
                output.seek(data_offset + self._size - 1)
                output.write(b"\0")
                output.seek(0)
                output.write(struct.pack("<Q", len(header)))
                output.write(header)
                with output.getbuffer() as buffer:
                    position = data_offset
                    while position < len(buffer):
                        with buffer[position:] as remaining:
                            count = stream.readinto(remaining)
                        if not count:
                            raise ValueError("task tensor artifact was truncated before upload")
                        position += count
                return output.getvalue()

    def materialize(self):
        return load(self.serialize(self.key))[self.key]

    def __deepcopy__(self, memo):
        # Immutable inode ownership is shared across payload copies and retries.
        return self
