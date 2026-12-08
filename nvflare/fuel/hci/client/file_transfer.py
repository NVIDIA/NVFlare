# Copyright (c) 2021-2026, NVIDIA CORPORATION.  All rights reserved.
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

import ntpath
import os
import shlex
import shutil
import stat
import tempfile
import time
import uuid
from pathlib import Path, PureWindowsPath

import nvflare.fuel.hci.file_transfer_defs as ftd
from nvflare.fuel.hci.client.event import EventType
from nvflare.fuel.hci.cmd_arg_utils import join_args
from nvflare.fuel.hci.proto import MetaKey, ProtoKey
from nvflare.fuel.hci.reg import CommandEntry, CommandModule, CommandModuleSpec, CommandSpec
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.fuel.utils.zip_utils import split_path, unzip_all_from_file, zip_directory_to_file
from nvflare.lighter.utils import load_private_key_file, sign_folders

from .api import _print_hci_message
from .api_spec import CommandContext, HCIRequester
from .api_status import APIStatus


def _is_download_component(name):
    if (
        not isinstance(name, str)
        or not name
        or name.endswith((".", " "))
        or any(ch in '\\/:*?"<>|' or ord(ch) < 32 for ch in name)
    ):
        return False
    is_reserved = getattr(ntpath, "isreserved", None)
    return not (is_reserved(name) if is_reserved else PureWindowsPath(name).is_reserved())


def _checked_download_path(root: Path, *parts: str) -> Path:
    """Join portable path components beneath the resolved download root."""
    path = root
    for part in parts:
        if not _is_download_component(part):
            raise ValueError("invalid download path component")
        path = path / part
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("download path contains a filesystem link")
    return path


class _FileSender(HCIRequester):
    def __init__(self, file_name: str):
        self.file_name = file_name

    def send_request(self, api, conn, cmd_ctx):
        result = api.upload_file(self.file_name, conn)
        os.remove(self.file_name)
        return result


class _FileReceiver(HCIRequester):
    def __init__(self, source_fqcn: str, ref_id, file_name: str):
        self.source_fqcn = source_fqcn
        self.ref_id = ref_id
        self.file_name = file_name
        self.num_bytes_received = 0

    def send_request(self, api, conn, cmd_ctx):
        self.num_bytes_received = api.download_file(self.source_fqcn, self.ref_id, self.file_name)
        if self.num_bytes_received is not None:
            cmd_ctx.set_command_result({ProtoKey.STATUS: APIStatus.SUCCESS, ProtoKey.DETAILS: "OK"})
        else:
            cmd_ctx.set_command_result(
                {ProtoKey.STATUS: APIStatus.ERROR_RUNTIME, ProtoKey.DETAILS: "error receiving file"}
            )
        return None


class FileTransferModule(CommandModule):
    """Command module with commands relevant to file transfer."""

    PULL_BINARY_FILE_CMD = "pull_binary_file"

    def __init__(self, upload_dir: str, download_dir: str):
        if not os.path.isdir(upload_dir):
            raise ValueError("upload_dir {} is not a valid dir".format(upload_dir))

        if not os.path.isdir(download_dir):
            raise ValueError("download_dir {} is not a valid dir".format(download_dir))

        self.upload_dir = upload_dir
        self.download_dir = download_dir
        self.logger = get_obj_logger(self)

        self.cmd_handlers = {
            ftd.PUSH_FOLDER_FQN: self.push_folder,
            ftd.PULL_FOLDER_FQN: self.pull_folder,
        }

    def get_spec(self):
        return CommandModuleSpec(
            name="file_transfer",
            cmd_specs=[
                CommandSpec(
                    name=self.PULL_BINARY_FILE_CMD,
                    description="download one binary files in the download_dir",
                    usage="pull_binary source_fqcn tx_id ref_id folder_name file_name",
                    handler_func=self.pull_binary_file,
                    visible=False,
                ),
                CommandSpec(
                    name="push_folder",
                    description="Submit application to the server",
                    usage="submit_job job_folder [submit_args...]",
                    handler_func=self.push_folder,
                    visible=False,
                ),
                CommandSpec(
                    name="info",
                    description="show folder setup info",
                    usage="info",
                    handler_func=self.info,
                ),
            ],
        )

    def generate_module_spec(self, server_cmd_spec: CommandSpec):
        """
        Generate a new module spec based on a server command

        Args:
            server_cmd_spec:

        Returns:

        """
        # print('generating cmd module for {}'.format(server_cmd_spec.client_cmd))
        if not server_cmd_spec.client_cmd:
            return None

        handler = self.cmd_handlers.get(server_cmd_spec.client_cmd)
        if handler is None:
            _print_hci_message("no cmd handler found for {}".format(server_cmd_spec.client_cmd))
            return None

        return CommandModuleSpec(
            name=server_cmd_spec.scope_name,
            cmd_specs=[
                CommandSpec(
                    name=server_cmd_spec.name,
                    description=server_cmd_spec.description,
                    usage=server_cmd_spec.usage,
                    handler_func=handler,
                    visible=server_cmd_spec.visible,
                )
            ],
        )

    def _tx_path(self, tx_id: str, folder_name: str):
        if not _is_download_component(folder_name) or not _is_download_component(tx_id):
            raise ValueError("invalid download folder name or transaction ID")
        return _checked_download_path(Path(self.download_dir).resolve(strict=True), f"{folder_name}__{tx_id}")

    def _folder_destination(self, root: Path, name: str) -> Path:
        if not isinstance(name, str) or not name:
            raise ValueError("invalid download destination")
        destination = Path(name)
        if destination.is_absolute():
            # Both the configured path and its resolved path can refer to the download root.
            configured_root = Path(os.path.abspath(self.download_dir))
            base = configured_root if destination.is_relative_to(configured_root) else root
            destination = destination.relative_to(base)
        if not destination.parts:
            raise ValueError("download destination must be beneath the download root")
        return _checked_download_path(root, *destination.parts)

    @staticmethod
    def _file_path(tx_path: Path, name: str) -> Path:
        if not isinstance(name, str):
            raise ValueError("invalid download file name")
        path = _checked_download_path(tx_path, *name.replace("\\", "/").split("/"))
        try:
            info = path.lstat()
        except FileNotFoundError:
            return path
        if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
            raise ValueError("download destination must be a regular file without hard links")
        return path

    def pull_binary_file(self, args, ctx: CommandContext):
        """
        Args: cmd_name, source_fqcn, tx_id, ref_id, folder_name, file_name, [end]
        """
        cmd_entry = ctx.get_command_entry()
        if len(args) < 6 or len(args) > 7:
            return {ProtoKey.STATUS: APIStatus.ERROR_SYNTAX, ProtoKey.DETAILS: "usage: {}".format(cmd_entry.usage)}
        source_fqcn = args[1]
        tx_id = args[2]
        ref_id = args[3]
        folder_name = args[4]
        file_name = args[5]
        try:
            tx_path = self._tx_path(tx_id, folder_name)
            file_path = str(self._file_path(tx_path, file_name))
        except (OSError, RuntimeError, ValueError):
            return {ProtoKey.STATUS: APIStatus.ERROR_RUNTIME, ProtoKey.DETAILS: "invalid local download path"}
        api = ctx.get_api()
        receiver = _FileReceiver(source_fqcn, ref_id, file_path)
        api.fire_session_event(EventType.BEFORE_DOWNLOAD_FILE, f"downloading {file_name} ...")
        ctx.set_requester(receiver)
        download_start = time.time()
        result = api.server_execute(ctx.get_command(), cmd_ctx=ctx)
        if result.get(ProtoKey.STATUS) != APIStatus.SUCCESS:
            return result
        download_end = time.time()
        api.fire_session_event(
            EventType.AFTER_DOWNLOAD_FILE,
            f"downloaded {file_name} ({receiver.num_bytes_received} bytes) in {download_end - download_start} seconds",
        )

        _, ext = os.path.splitext(file_path)
        if ext == ".zip":
            # Do not unzip the file here since it could take a long time for large file, which could delay the
            # downloading of other files in the same transaction.
            # We'll keep info here and unzip the file after all files are downloaded.
            result[ProtoKey.APP_DATA] = file_path
        return result

    @staticmethod
    def _unzip_file(api, file_path, into: str = None):
        # unzip the file into the folder named after it, or into the folder "into" beside it
        start = time.time()
        archive = Path(file_path)
        base_name = archive.name
        dir_name = _checked_download_path(archive.parent, into or archive.stem)
        api.debug(f"unzipping file {file_path} to {dir_name}")
        os.makedirs(dir_name, exist_ok=True)
        unzip_all_from_file(file_path, dir_name)

        # remove the zip file
        os.remove(file_path)
        api.fire_session_event(
            EventType.AFTER_DOWNLOAD_FILE,
            f"unzipped {base_name} in {time.time() - start} seconds",
        )

    @staticmethod
    def _unzip_targets(value) -> dict:
        """The server's mapping of downloaded zip file name -> folder to unzip it into, keeping only plain names."""
        if not isinstance(value, dict):
            return {}

        return {k: v for k, v in value.items() if _is_download_component(k) and _is_download_component(v)}

    def pull_folder(self, args, ctx: CommandContext):
        cmd_entry = ctx.get_command_entry()
        if len(args) < 2:
            return {ProtoKey.STATUS: APIStatus.ERROR_SYNTAX, ProtoKey.DETAILS: "usage: {}".format(cmd_entry.usage)}
        folder_name = args[1]
        if not _is_download_component(folder_name):
            return {ProtoKey.STATUS: APIStatus.ERROR_SYNTAX, ProtoKey.DETAILS: "invalid download folder name"}
        destination_name = folder_name
        if len(args) > 2:
            destination_name = args[2]
        try:
            download_root = Path(self.download_dir).resolve(strict=True)
            destination = self._folder_destination(download_root, destination_name)
            if not destination.parent.is_dir():
                raise ValueError("download destination parent does not exist")
        except (OSError, RuntimeError, ValueError):
            return {
                ProtoKey.STATUS: APIStatus.ERROR_SYNTAX,
                ProtoKey.DETAILS: "download destination must have an existing parent in the configured download directory",
            }

        parts = [cmd_entry.full_command_name(), folder_name]
        command = join_args(parts)
        api = ctx.get_api()
        # forward the command's properties (e.g. download_job's outputs_only) to the server
        result = api.server_execute(command, props=ctx.get_command_props())
        if result.get(ProtoKey.STATUS) != APIStatus.SUCCESS:
            return result

        meta = result.get(ProtoKey.META)
        if not meta:
            return result

        files = meta.get(MetaKey.FILES)
        source_fqcn = meta.get(MetaKey.SOURCE_FQCN)
        api.debug(f"received tx_id {meta.get(MetaKey.TX_ID)}, file names: {files}")
        if not files:
            return result
        if not isinstance(files, (list, tuple)) or not isinstance(source_fqcn, str) or not source_fqcn:
            return {ProtoKey.STATUS: APIStatus.ERROR_RUNTIME, ProtoKey.DETAILS: "invalid download metadata"}

        # Each download owns its staging directory. The server transaction ID is only informational here.
        prefix = f"{folder_name}__"
        try:
            tx_path = Path(tempfile.mkdtemp(prefix=prefix, dir=download_root))
        except (OSError, RuntimeError, ValueError):
            return {ProtoKey.STATUS: APIStatus.ERROR_RUNTIME, ProtoKey.DETAILS: "could not stage the local download"}

        download_complete = False
        try:
            local_tx_id = tx_path.name.removeprefix(prefix)
            files_to_unzip = []
            for i, item in enumerate(files):
                if (
                    not isinstance(item, (list, tuple))
                    or len(item) != 2
                    or not all(isinstance(value, str) and value for value in item)
                ):
                    return {
                        ProtoKey.STATUS: APIStatus.ERROR_RUNTIME,
                        ProtoKey.DETAILS: "invalid download file metadata",
                    }
                file_name, ref_id = item
                parts = [self.PULL_BINARY_FILE_CMD, source_fqcn, local_tx_id, ref_id, folder_name, file_name]
                if i == len(files) - 1:
                    parts.append("end")

                reply = api.do_command(shlex.join(parts))
                if reply.get(ProtoKey.STATUS) != APIStatus.SUCCESS:
                    return reply
                file_to_unzip = reply.get(ProtoKey.APP_DATA)
                if file_to_unzip:
                    files_to_unzip.append(file_to_unzip)

            # unzip downloaded zip files; a file the server maps into another file's folder (the outputs archive) is
            # unzipped first, then the archive named after that folder
            unzip_into = self._unzip_targets(meta.get(MetaKey.UNZIP_INTO))
            files_to_unzip.sort(key=lambda f: os.path.basename(f) not in unzip_into)
            for f in files_to_unzip:
                try:
                    self._unzip_file(api, f, unzip_into.get(os.path.basename(f)))
                except Exception as ex:
                    return {
                        ProtoKey.STATUS: APIStatus.ERROR_RUNTIME,
                        ProtoKey.DETAILS: f"failed to unzip file '{f}': {ex}",
                    }

            download_complete = True
            location = self._rename_folder(tx_path, download_root, destination)
            if location is None:
                return {
                    ProtoKey.STATUS: APIStatus.ERROR_RUNTIME,
                    ProtoKey.DETAILS: f"could not move the completed download from {tx_path}",
                }
            result_meta = {MetaKey.LOCATION: location}
            # what the server reported about the content, e.g. whether an outputs-only download was filtered
            for key in (MetaKey.OUTPUTS_ONLY, MetaKey.OUTPUTS_NOTE):
                if key in meta:
                    result_meta[key] = meta[key]
            return {
                ProtoKey.STATUS: APIStatus.SUCCESS,
                ProtoKey.DETAILS: f"content downloaded to {location}",
                ProtoKey.META: result_meta,
            }
        finally:
            if not download_complete:
                shutil.rmtree(tx_path, ignore_errors=True)

    @staticmethod
    def _rename_folder(src: Path, root: Path, destination: Path):
        relative = destination.relative_to(root)
        max_tries = 1000
        for i in range(max_tries):
            name = relative.name if i == 0 else f"{relative.name}__{i}"
            try:
                target = _checked_download_path(root, *relative.parts[:-1], name)
                os.rename(src, target)
                return str(target)
            except (OSError, ValueError):
                pass
        return None

    def info(self, args, ctx: CommandContext):
        msg = f"Local Upload Source: {self.upload_dir}\n"
        msg += f"Local Download Destination: {self.download_dir}\n"
        return {"status": "ok", "details": msg}

    def push_folder(self, args, ctx: CommandContext):
        # upload with binary protocol
        cmd_entry = ctx.get_command_entry()
        assert isinstance(cmd_entry, CommandEntry)
        if len(args) < 2:
            return {"status": APIStatus.ERROR_SYNTAX, "details": "usage: {}".format(cmd_entry.usage)}

        folder_name = args[1]
        submit_args = args[2:]
        if folder_name.endswith("/"):
            folder_name = folder_name.rstrip("/")

        full_path = os.path.join(self.upload_dir, folder_name)
        if not os.path.isdir(full_path):
            return {"status": APIStatus.ERROR_RUNTIME, "details": f"'{full_path}' is not a valid folder."}

        api = ctx.get_api()
        try:
            api.ensure_client_cert_valid()
        except Exception as e:
            return {"status": APIStatus.ERROR_RUNTIME, "details": f"Failed to refresh admin certificate: {e}"}
        if not api.is_ready():
            try:
                api.connect()
                login_result = api.login()
            except Exception as e:
                return {
                    "status": APIStatus.ERROR_RUNTIME,
                    "details": f"Failed to reconnect with refreshed admin certificate: {e}",
                }
            if login_result.get("status") != APIStatus.SUCCESS:
                return login_result
        client_key_file_path = api.client_key
        if client_key_file_path and os.path.exists(client_key_file_path) and api.client_cert:
            try:
                private_key = load_private_key_file(client_key_file_path)
                sign_folders(full_path, private_key, api.client_cert)
            except Exception as e:
                return {"status": APIStatus.ERROR_RUNTIME, "details": f"Failed to sign job folder: {e}"}
        else:
            self.logger.warning("job folder '%s' submitted without signing — no client key available", folder_name)

        # zip the data
        out_file = os.path.join(tempfile.gettempdir(), str(uuid.uuid4()))
        zip_directory_to_file(self.upload_dir, folder_name, out_file)

        folder_name = split_path(full_path)[1]
        parts = [cmd_entry.full_command_name(), folder_name]
        parts.extend(submit_args)
        command = join_args(parts)
        sender = _FileSender(out_file)
        ctx.set_requester(sender)
        return api.server_execute(command, cmd_ctx=ctx)
