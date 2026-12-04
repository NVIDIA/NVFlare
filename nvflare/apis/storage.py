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
from abc import ABC, abstractmethod
from enum import Enum

DATA = "data"
JOB_ZIP = "job.zip"
META = "meta"
META_JSON = "meta.json"
WORKSPACE = "workspace"
WORKSPACE_ZIP = "workspace.zip"
OUTPUTS = "outputs"  # the job's outputs, stored apart from the rest of the workspace when the job ends
OUTPUTS_ZIP = "outputs.zip"  # the outputs archive in a full download, unzipped into the workspace folder
RESOURCE_STATS = "RESOURCE_STATS"


class DataTypes(Enum):
    """Valid data types for storage components.

    In addition to data, meta, and workspace, this enum defines the valid components by
    allowing for components with a name of an items in this enum and then an underscore
    (for example ERRORLOG_site-1 or LOG_log.txt_site-1).

    """

    ERRORLOG = "ERRORLOG"
    LOG = "LOG"


VALID_COMPONENT_PREFIXES = [prefix.value for prefix in DataTypes]


def is_resource_component(name: str) -> bool:
    return name == RESOURCE_STATS or name.startswith(f"{RESOURCE_STATS}_")


class StorageException(Exception):
    """Base class for Storage exceptions."""

    pass


class StorageSpec(ABC):
    """Functional spec of object storage.

    An object is identified by a URI (unique resource identifier).
    Each object contains:

        - content (data)
        - meta info that describes the control info of the object.

    """

    def object_exists(self, uri: str) -> bool:
        """Return authoritative object presence for deletion recovery.

        Implementations must return a bool only when presence or absence is
        confirmed and propagate permission, I/O, and availability errors.
        This optional method preserves existing custom storage providers;
        without it, interrupted client-log deletion retains its staging data
        until an operator resolves the state or the provider is upgraded.
        """
        raise NotImplementedError("authoritative object presence is not supported by this storage provider")

    @abstractmethod
    def create_object(self, uri: str, data, meta: dict, overwrite_existing: bool):
        """Creates an object.

        Examples of URI:

            /state/engine/...
            /runs/approved/covid_exam.3
            /runs/pending/spleen_seg.1

        Args:
            uri: URI of the object
            data: content of the object. bytes or file name.
            meta: meta info of the object
            overwrite_existing: whether to overwrite the object if already exists

        Raises StorageException when:
            - invalid args
            - object already exists and overwrite_existing is False
            - error creating the object

        """
        pass

    @abstractmethod
    def clone_object(self, from_uri: str, to_uri: str, meta: dict, overwrite_existing: bool = False):
        """Create a new object by cloning an existing one

        Args:
            from_uri: the existing object's uri
            to_uri: the uri for the new object
            meta: meta info for the new object
            overwrite_existing: whether to overwrite the new uri if already exists

        Returns:

        """
        pass

    @abstractmethod
    def update_object(self, uri: str, data: bytes | str | list[str], component_name: str) -> str:
        """Update the object

        Args:
            uri: URI of the object
            data: content data of the component, or the content file location, or list of file/dir names
            component_name: component name

        Returns: location of the updated object

        Raises StorageException when the object does not exit.

        """
        pass

    @abstractmethod
    def update_meta(self, uri: str, meta: dict, replace: bool):
        """Updates the meta info of the specified object.

        Args:
            uri: URI of the object
            meta: value of new meta info
            replace: whether to replace the current meta completely or partial update

        Raises StorageException when:
            - invalid args
            - no such object
            - error updating the object

        """
        pass

    @abstractmethod
    def list_objects(self, path: str, without_tag=None) -> list[str]:
        """Lists all objects in the specified path.

        Args:
            path: the path to the objects
            without_tag: skip the objects with this specified tag

        Returns:
            list of URIs of objects

        """
        pass

    @abstractmethod
    def get_meta(self, uri: str) -> dict:
        """Gets user defined meta info of the specified object.

        Args:
            uri: URI of the object

        Returns:
            meta info of the object.
            if object does not exist, return empty dict {}

        Raises StorageException when:
          - invalid args

        """
        pass

    @abstractmethod
    def list_components_of_object(self, uri: str) -> list[str]:
        """Gets all components of the specified object.

        Args:
            uri: URI of the object

        Returns:
            list of component names

        Raises StorageException when:
            - invalid args

        """
        pass

    @abstractmethod
    def get_data(self, uri: str, component_name: str = DATA) -> bytes:
        """Gets data of the specified object.

        Args:
            uri: URI of the object
            component_name: storage component name

        Returns:
            data of the object.
            if object does not exist, return None

        Raises StorageException when:
            - invalid args

        """
        pass

    @abstractmethod
    def get_data_for_download(self, uri: str, component_name: str = DATA, download_file: str | None = None):
        """Gets data of the specified object.

        Args:
            uri: URI of the object
            component_name: storage component name
            download_file: component file_name for download

        Raises StorageException when:
            - invalid args

        """
        pass

    @abstractmethod
    def get_detail(self, uri: str) -> tuple[dict, bytes]:
        """Gets both data and meta of the specified object.

        Args:
            uri: URI of the object

        Returns:
            meta info and data of the object.

        Raises StorageException when:
            - invalid args
            - no such object

        """
        pass

    @abstractmethod
    def delete_object(self, uri: str):
        """Deletes specified object.

        Args:
            uri: URI of the object

        """
        pass

    @abstractmethod
    def tag_object(self, uri: str, tag: str, data=None):
        """Tag an object with specified tag and data.

        Args:
            uri: URI of the object
            tag: tag to be placed on the object
            data: data associated with the tag.

        Returns: None

        """
        pass

    @staticmethod
    def is_valid_component(component_name):
        """Check if the component name is valid.

        The valid components are: data, meta, workspace, and anything starting with a valid
        ComponentPrefixes and then an underscore (for example ERRORLOG_site-1).

        Args:
            component_name: component name
        """
        valid_components = {DATA, META, WORKSPACE, OUTPUTS, RESOURCE_STATS, *VALID_COMPONENT_PREFIXES}
        if component_name in valid_components:
            return True
        if is_resource_component(component_name):
            digest = component_name[len(RESOURCE_STATS) + 1 :]
            return len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
        if any(component_name.startswith(prefix + "_") for prefix in VALID_COMPONENT_PREFIXES):
            return True
        return False
