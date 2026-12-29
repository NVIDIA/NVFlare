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
import importlib
import inspect
import logging
import os
import sys
import threading
from enum import Enum
from os.path import dirname, join
from typing import Any, BinaryIO, Dict, Type, TypeVar, Union

import msgpack

from nvflare.fuel.utils.class_loader import get_class_name, load_class
from nvflare.fuel.utils.fobs import dots
from nvflare.fuel.utils.fobs.builtin_decomposers import BUILTIN_DECOMPOSERS, BUILTIN_TYPES
from nvflare.fuel.utils.fobs.datum import Datum, DatumManager, DatumType
from nvflare.fuel.utils.fobs.decomposer import (
    DataClassDecomposer,
    Decomposer,
    EnumTypeDecomposer,
    Externalizer,
    Internalizer,
)

__all__ = [
    "register",
    "register_data_classes",
    "register_enum_types",
    "auto_register_enum_types",
    "register_folder",
    "num_decomposers",
    "serialize",
    "serialize_stream",
    "deserialize",
    "deserialize_stream",
    "reset",
    "get_dot_handler",
    "add_type_name_whitelist",
]

from nvflare.fuel.utils.import_utils import optional_import
from nvflare.security.logging import secure_format_exception

FOBS_TYPE = "__fobs_type__"
FOBS_DATA = "__fobs_data__"
FOBS_DECOMPOSER = "__fobs_dc__"

MAX_CONTENT_LEN = 128
MSGPACK_TYPES = (type(None), bool, int, float, str, bytes, bytearray, memoryview, list, dict)
T = TypeVar("T")

log = logging.getLogger(__name__)
_decomposers: Dict[str, Decomposer] = {}
_dot_handlers: Dict[int, Decomposer] = {}  # decomposers that handle Datum Object Types (DOT)
_TENSOR_DOTS = (dots.TENSOR_BYTES, dots.TENSOR_FILE, dots.TENSOR_DOWNLOAD)
_registry_lock = threading.RLock()
_decomposers_registered = False
# If this is enabled, FOBS will try to register generic decomposers automatically
_enum_auto_registration = True
_data_auto_registration = True
# Whitelist of type names allowed for deserialization when not already in _decomposers.
# Pre-populated from BUILTIN_TYPES.
_type_name_whitelist: set[str] = set(BUILTIN_TYPES)


def register(decomposer: Union[Decomposer, Type[Decomposer]]) -> None:
    """Register a decomposer. It does nothing if decomposer is already registered for the type

    Args:
        decomposer: The decomposer type or instance
    """

    global _decomposers
    global _dot_handlers

    with _registry_lock:
        if inspect.isclass(decomposer):
            instance = decomposer()
        else:
            instance = decomposer

        name = get_class_name(instance.supported_type())
        if name in _decomposers:
            return

        if not isinstance(instance, Decomposer):
            log.error(f"Class {instance.__class__} is not a decomposer")
            return

        _decomposers[name] = instance
        for alias_type in instance.supported_aliases() or []:
            alias_name = get_class_name(alias_type)
            existing = _decomposers.get(alias_name)
            if existing is not None and existing is not instance:
                log.error(f"Duplicate registration for type {alias_name}: {type(existing)} and {type(instance)}")
                continue
            _decomposers[alias_name] = instance

        supported_dots = instance.supported_dots()
        if supported_dots:
            for d in supported_dots:
                if not isinstance(d, int):
                    log.error(f"Bad DOT {d} - it must be a positive int but got {type(d)}")
                    continue

                if d <= 0:
                    log.error(f"Bad DOT {d} - it must be a positive int")
                    continue

                h = _dot_handlers.get(d)
                if h:
                    log.error(f"Duplicate registration for DOT {d}: {type(h)} and {type(instance)}")
                    continue

                _dot_handlers[d] = instance


class Packer:
    def __init__(self, manager: DatumManager):
        self.manager = manager
        self.enum_decomposer_name = get_class_name(EnumTypeDecomposer)
        self.data_decomposer_name = get_class_name(DataClassDecomposer)

    def pack(self, obj: Any) -> dict:

        if type(obj) in MSGPACK_TYPES:
            return obj

        type_name = get_class_name(obj.__class__)
        if type_name not in _decomposers:
            registered = False
            if isinstance(obj, Enum):
                if _enum_auto_registration:
                    # Use register() directly to avoid adding to _type_name_whitelist;
                    # auto-registered types are session-only and should not survive reset().
                    register(EnumTypeDecomposer(type(obj)))
                    registered = True
            else:
                if callable(obj) or (not hasattr(obj, "__dict__")):
                    raise TypeError(f"{type(obj)} can't be serialized by FOBS without a decomposer")
                if _data_auto_registration:
                    # Use register() directly to avoid adding to _type_name_whitelist;
                    # auto-registered types are session-only and should not survive reset().
                    register(DataClassDecomposer(type(obj)))
                    registered = True

            if not registered:
                return obj

        decomposer = _decomposers[type_name]

        decomposed = decomposer.decompose(obj, self.manager)
        if self.manager:
            externalizer = Externalizer(self.manager)
            decomposed = externalizer.externalize(decomposed)

        return {
            FOBS_TYPE: get_class_name(decomposer.supported_type()),
            FOBS_DATA: decomposed,
            FOBS_DECOMPOSER: get_class_name(type(decomposer)),
        }

    def unpack(self, obj: Any) -> Any:

        if type(obj) is not dict or FOBS_TYPE not in obj:
            return obj

        type_name = obj[FOBS_TYPE]
        # Registered types are trusted. Unregistered types remain subject to the built-in
        # decomposer and type-name checks below, including the optional tensor decoder.
        if type_name not in _decomposers:
            registered = False
            decomposer_name = obj.get(FOBS_DECOMPOSER)

            # For security reason, only builtin decomposers are allowed without registration
            if decomposer_name and decomposer_name not in BUILTIN_DECOMPOSERS:
                raise ValueError(f"Decomposer {decomposer_name} must be registered")

            # Validate type_name against whitelist to prevent arbitrary class loading (RCE)
            if type_name not in _type_name_whitelist:
                raise ValueError(
                    f"Type '{type_name}' is not allowed. "
                    f"Use fobs.register_data_classes(), fobs.register_enum_types(), "
                    f"or fobs.add_type_name_whitelist() to allow this type."
                )

            cls = load_class(type_name)
            if not decomposer_name:
                # Maintaining backward compatibility with auto enum registration
                if _enum_auto_registration:
                    if issubclass(cls, Enum):
                        register(EnumTypeDecomposer(cls))
                        registered = True
            else:
                decomposer_class = load_class(decomposer_name)
                if decomposer_name == self.enum_decomposer_name or decomposer_name == self.data_decomposer_name:
                    # Generic decomposer's __init__ takes the target class as argument
                    decomposer = decomposer_class(cls)
                else:
                    decomposer = decomposer_class()

                register(decomposer)
                registered = True

            if not registered:
                raise TypeError(f"Type {type_name} has no decomposer registered")

        data = obj[FOBS_DATA]
        if self.manager:
            internalizer = Internalizer(self.manager)
            data = internalizer.internalize(data)

        decomposer = _decomposers[type_name]
        result = decomposer.recompose(data, self.manager)
        if isinstance(result, Datum):
            datum_type = getattr(result, "datum_type", None)
            if datum_type is DatumType.FILE:
                # Only a file section can supply a receiver-local path. A custom
                # decomposer can return a file datum already resolved by the manager.
                datum_id = getattr(result, "datum_id", None)
                if not (self.manager and isinstance(datum_id, str) and self.manager.get_datum(datum_id) is result):
                    raise ValueError("File datum must come from a LOBS file section")
            elif datum_type is not DatumType.TEXT and datum_type is not DatumType.BLOB:
                raise ValueError("Invalid datum type")
        return result


def add_type_name_whitelist(*type_names: str) -> None:
    """Add type names to the whitelist for deserialization.

    Type names added here are allowed to be auto-loaded during deserialization
    when they have not been explicitly pre-registered. This prevents arbitrary
    class loading (RCE) while still supporting lazy registration use cases.

    Args:
        type_names: Fully qualified class names (e.g. "mypackage.MyClass")
    """
    _type_name_whitelist.update(type_names)


def register_data_classes(*data_classes: Type[T]) -> None:
    """Register generic decomposers for data classes.

    Also adds each class to the type-name whitelist so that it can be lazily
    re-loaded during deserialization. The whitelist entry is cleared when
    fobs.reset() is called.

    Args:
        data_classes: The classes to be registered
    """

    for data_class in data_classes:
        decomposer = DataClassDecomposer(data_class)
        register(decomposer)
        _type_name_whitelist.add(get_class_name(data_class))


def register_enum_types(*enum_types: Type[Enum]) -> None:
    """Register generic decomposers for enum classes.

    Also adds each class to the type-name whitelist so that it can be lazily
    re-loaded during deserialization. The whitelist entry is cleared when
    fobs.reset() is called.

    Args:
        enum_types: The enum classes to be registered
    """

    for enum_type in enum_types:
        if not issubclass(enum_type, Enum):
            raise TypeError(f"Can't register class {enum_type}, which is not a subclass of Enum")
        decomposer = EnumTypeDecomposer(enum_type)
        register(decomposer)
        _type_name_whitelist.add(get_class_name(enum_type))


def auto_register_enum_types(enabled=True) -> None:
    """Enable or disable the auto-registration of enum types.

    Args:
        enabled: Auto-registration of enum classes is enabled if True.
    """
    global _enum_auto_registration

    _enum_auto_registration = enabled


def auto_register_data_classes(enabled=True) -> None:
    """Enable or disable the auto-registration of data classes.

    Args:
        enabled: Auto-registration of data classes is enabled if True.
    """
    global _data_auto_registration

    _data_auto_registration = enabled


def register_folder(folder: str, package: str):
    """Scan the folder and register all decomposers found.

    Args:
        folder: The folder to scan
        package: The package to import the decomposers from
    """
    for module in os.listdir(folder):
        if module != "__init__.py" and module[-3:] == ".py":
            decomposers = package + "." + module[:-3]
            try:
                imported = importlib.import_module(decomposers, __package__)
                for _, cls_obj in inspect.getmembers(imported, inspect.isclass):
                    spec = inspect.getfullargspec(cls_obj.__init__)
                    # classes who are abstract or take extra args in __init__ can't be auto-registered
                    if issubclass(cls_obj, Decomposer) and not inspect.isabstract(cls_obj) and len(spec.args) == 1:
                        register(cls_obj)
            except (ModuleNotFoundError, RuntimeError, ValueError) as e:
                log.debug(
                    f"Try to import module {decomposers}, but failed: {secure_format_exception(e)}. "
                    f"Can't use name in config to refer to classes in module: {decomposers}."
                )
                pass


def register_custom_folder(folder: str):
    if os.path.isdir(folder) and folder not in sys.path:
        sys.path.append(folder)

    for root, dirs, files in os.walk(folder):
        for filename in files:
            if filename.endswith(".py"):
                module = filename[:-3]
                sub_folder = os.path.relpath(root, folder).strip(".").replace(os.sep, ".")
                if sub_folder:
                    module = sub_folder + "." + module

                try:
                    imported = importlib.import_module(module)
                    for _, cls_obj in inspect.getmembers(imported, inspect.isclass):
                        if issubclass(cls_obj, Decomposer) and not inspect.isabstract(cls_obj):
                            spec = inspect.getfullargspec(cls_obj.__init__)
                            if len(spec.args) == 1:
                                register(cls_obj)
                            else:
                                # Can't handle argument in constructor
                                log.warning(
                                    f"Invalid Decomposer from {module}: can't have argument in Decomposer's constructor"
                                )
                except (ModuleNotFoundError, RuntimeError, ValueError):
                    pass


def _register_decomposers():
    global _decomposers_registered

    if _decomposers_registered:
        return

    register_folder(join(dirname(__file__), "decomposers"), ".decomposers")
    _decomposers_registered = True


def num_decomposers() -> int:
    """Returns the number of decomposers registered.

    Returns:
        The number of decomposers
    """
    return len(_decomposers)


def serialize(obj: Any, manager: DatumManager = None, **kwargs) -> bytes:
    """Serialize object into bytes.

    Args:
        obj: Object to be serialized
        manager: Datum manager used to externalize datum
        kwargs: Arguments passed to msgpack.packb
    Returns:
        Serialized data
    """
    _register_decomposers()
    packer = Packer(manager)
    try:
        result = msgpack.packb(obj, default=packer.pack, strict_types=True, **kwargs)
    except ValueError as ex:
        content = str(obj)
        if len(content) > MAX_CONTENT_LEN:
            content = content[:MAX_CONTENT_LEN] + " ..."
        error = f"Object {type(obj)} is not serializable: {secure_format_exception(ex)}: {content}"
        manager.set_error(error)
        result = None
    except Exception as ex:
        error = f"Exception serializing {type(obj)}: {secure_format_exception(ex)}"
        manager.set_error(error)
        result = None

    # must ensure that manager.post_process is always called since some decomposers may need to clean up properly
    manager.post_process()

    error = manager.get_error()
    if error:
        raise RuntimeError(manager.error)

    return result


def serialize_stream(obj: Any, stream: BinaryIO, manager: DatumManager = None, **kwargs):
    """Serialize object and write the data to a stream.

    Args:
        obj: Object to be serialized
        stream: Stream to write the result to
        manager: Datum manager to externalize datum
        kwargs: Arguments passed to msgpack.packb
    """
    data = serialize(obj, manager, **kwargs)
    stream.write(data)


def deserialize(data: bytes, manager: DatumManager = None, **kwargs) -> Any:
    """Deserialize bytes into an object.

    Args:
        data: Serialized data
        manager: Datum manager to internalize datum
        kwargs: Arguments passed to msgpack.unpackb
    Returns:
        Deserialized object
    """
    _register_decomposers()
    packer = Packer(manager)
    result = msgpack.unpackb(data, strict_map_key=False, object_hook=packer.unpack, **kwargs)
    manager.post_process()
    return result


def deserialize_stream(stream: BinaryIO, manager: DatumManager = None, **kwargs) -> Any:
    """Deserialize bytes from stream into an object.

    Args:
        stream: Stream to write serialized data to
        manager: Datum manager to internalize datum
        kwargs: Arguments passed to msgpack.unpackb
    Returns:
        Deserialized object
    """
    data = stream.read()
    return deserialize(data, manager, **kwargs)


def get_dot_handler(dot: int):
    global _dot_handlers
    with _registry_lock:
        handler = _dot_handlers.get(dot)
        if handler is None and dot in _TENSOR_DOTS:
            # A receiver can get tensors without declaring a tensor format. Load PyTorch only when that happens.
            decomposer, ok = optional_import(module="nvflare.app_opt.pt.decomposers", name="TensorDecomposer")
            if ok:
                register(decomposer)
                handler = _dot_handlers.get(dot)
        return handler


def reset():
    """Reset FOBS to initial state. Used for unit test"""
    global _decomposers, _decomposers_registered, _dot_handlers
    _decomposers.clear()
    _dot_handlers.clear()
    _type_name_whitelist.clear()
    _type_name_whitelist.update(BUILTIN_TYPES)
    _decomposers_registered = False
