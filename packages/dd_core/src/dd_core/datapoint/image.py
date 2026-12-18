# -*- coding: utf-8 -*-
# File: image.py

# Copyright 2021 Dr. Janis Meyer. All rights reserved.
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

"""
Dataclass `Image`
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from os import environ, fspath
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Sequence, TypedDict, Union

import numpy as np
from lazy_imports import try_import
from numpy import uint8
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    SerializationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from ..utils.error import AnnotationError, BoundingBoxError, ImageError
from ..utils.identifier import get_uuid, is_uuid_like
from ..utils.logger import LoggingRecord, logger
from ..utils.object_types import ObjectTypes, SummaryKey, get_type
from ..utils.types import BoxCoordinate, ImageDict, PathLikeOrStr, PixelValues
from .annotation import Annotation, AnnotationMap, BoundingBox, CategoryAnnotation, ImageAnnotation
from .box import crop_box_from_image, global_to_local_coords, intersection_box
from .convert import (
    convert_b64_to_np_array,
    convert_np_array_to_b64,
    convert_np_array_to_torch,
    convert_pdf_bytes_to_np_array_v2,
)

with try_import() as import_guard:
    import torch


class MetaAnnotationDict(TypedDict):
    """MetaAnnotationDict"""

    image_annotations: list[str]
    sub_categories: dict[str, dict[str, list[str]]]
    relationships: dict[str, list[str]]
    summaries: list[str]


@dataclass(frozen=True)
class MetaAnnotation:
    """
    An immutable dataclass that stores information about what `Image` are being
    modified through a pipeline component.

    Attributes:
        image_annotations: Tuple of `ObjectTypes` representing image annotations.
        sub_categories: Dictionary mapping `ObjectTypes` to dicts of `ObjectTypes` to sets of `ObjectTypes`
        for sub-categories.
        relationships: Dictionary mapping `ObjectTypes` to sets of `ObjectTypes` for relationships.
        summaries: Tuple of `ObjectTypes` representing summaries.
    """

    image_annotations: tuple[ObjectTypes, ...] = field(default=())
    sub_categories: dict[ObjectTypes, dict[ObjectTypes, set[ObjectTypes]]] = field(default_factory=dict)
    relationships: dict[ObjectTypes, set[ObjectTypes]] = field(default_factory=dict)
    summaries: tuple[ObjectTypes, ...] = field(default=())

    def as_dict(self) -> MetaAnnotationDict:
        """
        Returns the MetaAnnotation as a dictionary, with all `ObjectTypes` converted to strings.

        Returns:
            A dictionary representation of the MetaAnnotation where all `ObjectTypes` are converted to strings.
        """
        return {
            "image_annotations": [obj.value for obj in self.image_annotations],
            "sub_categories": {
                outer_key.value: {
                    inner_key.value: [val.value for val in inner_values]
                    for inner_key, inner_values in outer_value.items()
                }
                for outer_key, outer_value in self.sub_categories.items()
            },
            "relationships": {key.value: [val.value for val in values] for key, values in self.relationships.items()},
            "summaries": [obj.value for obj in self.summaries],
        }


@dataclass
class ImageFormats:
    """
    Lazy cache for multiple image representations for a single Image instance.

    Cached representations are created only when requested and then retained
    as long as the owning Image instance is alive.
    """

    _owner: Image

    _np: Optional[PixelValues] = None
    _b64: Optional[str] = None
    _torch_by_device: dict[str, torch.Tensor] = field(default_factory=dict)

    def _current_np(self) -> Optional[PixelValues]:
        # Prefer cached np, otherwise use owner's live storage.
        if self._np is not None:
            return self._np
        return self._owner.image

    def to_np_array(self) -> Optional[PixelValues]:
        """
        Return image as numpy array, caching it if it can be derived.
        """
        if self._np is not None:
            return self._np

        np_img = self._owner.image
        if np_img is not None:
            self._np = np_img
            return self._np

        # If there is no numpy image stored, attempt to derive from a cached b64 (if any).
        if self._b64 is not None:
            self._np = convert_b64_to_np_array(self._b64)
            return self._np

        return None

    def to_b64(self) -> Optional[str]:
        """
        Return image as base64 string, caching it if needed.
        """
        if self._b64 is not None:
            return self._b64

        np_img = self.to_np_array()
        if np_img is None:
            return None

        self._b64 = convert_np_array_to_b64(np_img)
        return self._b64

    def to_torch(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """
        Return image as torch tensor on the requested device, caching per device.
        """

        if device is None:
            device = torch.device("cpu")

        device_key = str(device)
        cached = self._torch_by_device.get(device_key)
        if cached is not None:
            return cached

        np_img = self.to_np_array()
        if np_img is None:
            raise ImageError("Cannot convert to torch: no image pixels available")

        tensor = convert_np_array_to_torch(np_img, device=device)
        self._torch_by_device[device_key] = tensor
        return tensor

    def clear(self) -> None:
        """
        Clear cached derived representations (does not modify Image.image).
        """
        self._np = None
        self._b64 = None
        self._torch_by_device.clear()


class Extras:
    """Typed key-value store for ``Image`` and ``Document``. Transient by default; keys registered with
    ``persist=True`` on :meth:`set_type` survive ``as_dict()``/``as_json()``/``save()`` round trips.

    Registered values are also readable as plain attributes, e.g. ``extras.foo`` for a key ``"foo"``.
    """

    def __init__(self) -> None:
        self._schema: dict[str, Literal["str", "list[str]"]] = {}
        self._persist: dict[str, bool] = {}
        self._data: dict[str, Union[str, list[str]]] = {}

    def set_type(self, key: str, value_type: Literal["str", "list[str]"], persist: bool = False) -> None:
        """Register *key* as ``"str"`` (replace on dump) or ``"list[str]"`` (append on dump).

        Args:
            key: The extras key to register. Must not start with ``"_"`` or collide with an existing
                 ``Extras`` attribute/method name (both would be shadowed by attribute-style read access).
            value_type: ``"str"`` or ``"list[str]"``.
            persist: If ``True``, this key's value survives ``as_dict()``/``as_json()``/``save()`` round
                      trips. If ``False`` (default), it remains transient, matching prior behavior.
        """
        if value_type not in ("str", "list[str]"):
            raise ValueError(f"value_type must be 'str' or 'list[str]', got {value_type!r}")
        if key in self._schema:
            if self._schema[key] != value_type:
                raise ValueError(f"Key {key!r} already registered as {self._schema[key]!r}")
            if self._persist[key] != persist:
                raise ValueError(f"Key {key!r} already registered with persist={self._persist[key]!r}")
            return
        if key.startswith("_") or hasattr(type(self), key):
            raise ValueError(f"Key {key!r} is reserved and cannot be used as an extras key")
        self._schema[key] = value_type
        self._persist[key] = persist
        if value_type == "list[str]":
            self._data[key] = []

    def dump(self, key: str, value: str) -> None:
        """Assign (``"str"``) or append (``"list[str]"``) *value* for *key*."""
        if key not in self._schema:
            raise KeyError(f"Key {key!r} not configured. Call configure_extras first.")
        if not isinstance(value, str):
            raise TypeError(f"value must be str, got {type(value).__name__!r}")
        if self._schema[key] == "str":
            self._data[key] = value
        else:
            lst = self._data.setdefault(key, [])
            lst.append(value)  # type: ignore[union-attr]

    def as_dict(self, add_extras: bool = False) -> dict[str, Any]:
        """Return a JSON-serializable dict representing this ``Extras`` instance.

        Args:
            add_extras: If ``True``, return every registered key regardless of its ``persist`` flag
                        (full/debug dump). If ``False`` (default), return only keys registered with
                        ``persist=True`` — this is what standard ``Image``/``Document`` serialization uses.
        """
        if add_extras:
            keys = list(self._schema)
        else:
            keys = [key for key, persist in self._persist.items() if persist]
        return {
            "_schema": {key: self._schema[key] for key in keys},
            "_persist": {key: self._persist[key] for key in keys},
            "_data": {key: self._data[key] for key in keys if key in self._data},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Extras:
        """Reconstruct an ``Extras`` instance from a dict produced by :meth:`as_dict`."""
        obj = cls()
        obj._schema = data["_schema"]
        obj._persist = dict(data.get("_persist", {}))
        obj._data = data["_data"]
        return obj

    def __getattr__(self, name: str) -> Any:
        schema = self.__dict__.get("_schema", {})
        if name in schema:
            return self.__dict__.get("_data", {}).get(name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Extras):
            return NotImplemented
        return self._schema == other._schema and self._persist == other._persist and self._data == other._data


class Image(BaseModel):
    """
    The image object is the enclosing data class that is used in the core data model to manage, retrieve or store
    all information during processing. It contains metadata belonging to the image, but also the image itself
    and annotations, either given as ground truth or determined via a processing path. In addition, there are
    storage options in order not to recalculate coordinates in relation to other images.

    Data points from datasets must be mapped in this format so that the processing tools (pipeline components) can
    be called up without further adjustment.

    An image can be provided with an `image_id` by providing the `external_id`, which can be clearly identified
    as a `md5` hash. If such an id is not given, an `image_id` will be derived from `file_name` and, if necessary,
    from `location`.

    All other attributes represent containers (lists or dicts) that can be populated and managed using their own method.

    In `image`, the image may be saved as `np.array`. Allocation as `base64` encoding string or as pdf bytes are
    possible and are converted via a `image.setter`. Other formats are rejected.
    If an image of a given size is added, the width and height of the image are determined.

    Using `embeddings`, various bounding boxes can be saved that describe the position of the image as a
    sub-image. The bounding box is accessed in relation to the embedding image via the `annotation_id`.
    Embeddings are often used in connection with annotations in which the `image` is populated.

    All `ImageAnnotations` of the image are saved in the list annotations. Other types of annotation are
    not permitted.

    Attributes:
        file_name: Should be equal to the name of a physical file representing the image. If the image is part
                   of a larger document (e.g. pdf-document) the file_name should be populated as a concatenation of
                   the document file and its page number.
        location: Full path to the document or to the physical file. Loading functions from disk use this attribute.
        document_id: A unique identifier for the document. If not set, it will be set to the `image_id`.
        page_number: The 1-based page number of the image in the document (first page = 1). If not set, defaults to 1.
        external_id: A string or integer value for generating an `image_id`.
        _image_id: A unique identifier for the image. If not set, it will be set to a generated `uuid`.
        _image: The image as a numpy array. If not set, it will be set to None. Do not set this attribute directly.
        _bbox: The bounding box of the image. If not set, it will be set to None. Do not set this attribute directly.
        embeddings: A dictionary of `image_id` to `BoundingBox`es. If not set, it will be set to an empty dict.
        annotations: A list of `ImageAnnotation` objects. Use `get_annotation` to retrieve annotations.
        _annotation_ids: A list of `annotation_id`s. Used internally to ensure uniqueness of annotations.
        _summary: A `CategoryAnnotation` for image-level informations. If not set, it will be set to None.
        _extras: An `Extras` store for additional messages or metadata. Transient by default; keys
                 registered with `persist=True` via `configure_extras` survive serialization.

    """

    model_config = {
        "arbitrary_types_allowed": True,
        "validate_assignment": True,
        "protected_namespaces": (),  # allow names like _image_id in properties if needed
    }

    file_name: str
    location: str = ""
    external_id: Optional[Union[str, int]] = None
    document_id: str = ""
    page_number: int = 1

    embeddings: dict[str, BoundingBox] = Field(default_factory=dict)
    annotations: list[ImageAnnotation] = Field(default_factory=list)

    _image: Optional[PixelValues] = PrivateAttr(default=None)
    _bbox: Optional[BoundingBox] = PrivateAttr(default=None)
    _annotation_ids: list[str] = PrivateAttr(default_factory=list)
    _summary: Optional[CategoryAnnotation] = PrivateAttr(default=None)
    _image_id: Optional[str] = PrivateAttr(default=None)
    _pdf_bytes: Optional[bytes] = PrivateAttr(default=None)
    _extras: Extras = PrivateAttr(default_factory=Extras)

    def __init__(self, **data: Any) -> None:
        """
        Accept private attrs in kwargs (e.g. `_image_id`, `_summary`, `_bbox`, `_annotation_ids`, `_image`,
         `_pdf_bytes`, `_extras`)
        Remove them before BaseModel initialization and set the PrivateAttr values afterwards so that
        `Image(**inputs)` works when legacy code passes private keys. `_extras` is restored whenever a
        dict is present under that key (whether produced by ``as_dict()``'s persisted-only default or by
        ``as_dict(add_extras=True)``'s full dump); otherwise a fresh ``Extras`` instance is used.

        The output of ``as_dict(compact=True)`` is accepted as well.
        """
        private_keys = ["_image", "_bbox", "_annotation_ids", "_summary", "_image_id", "_pdf_bytes"]
        extras_raw = data.pop("_extras", None)
        priv: dict[str, Any] = {}
        for key in private_keys:
            if key in data:
                priv[key] = data.pop(key)
        super().__init__(**data)

        raw_image = priv.pop("_image", None)
        if raw_image is not None:
            self.image = raw_image

        for key, val in priv.items():
            # coerce dict representations back to their classes
            if key == "_bbox" and isinstance(val, dict):
                object.__setattr__(self, key, BoundingBox(**val))
            elif key == "_summary" and isinstance(val, dict):
                if val:
                    object.__setattr__(self, key, CategoryAnnotation(**val))
            else:
                # assign even if value is None to preserve explicit input
                object.__setattr__(self, key, val)

        if isinstance(extras_raw, dict):
            object.__setattr__(self, "_extras", Extras.from_dict(extras_raw))

        if "_annotation_ids" not in priv:
            # annotations passed to the constructor do not go through `dump`
            self._annotation_ids = [
                ann._annotation_id for ann in self.annotations if ann._annotation_id  # pylint: disable=W0212,E1133
            ]
        if priv.get("_summary") == {}:
            _ = self.summary  # compact representation of a summary without content
        for ann in self.annotations:
            if isinstance(ann.image, dict):
                ann.image = self._sub_image_from_dict(ann, ann.image)

    def _sub_image_from_dict(self, annotation: ImageAnnotation, sub_image: dict[str, Any]) -> Image:
        """
        Builds the image of an annotation of this image from a `dict` that depends on this image, see
        `_sub_image_as_dict`.

        Args:
            annotation: An annotation of this image
            sub_image: The serialized image of the annotation

        Returns:
            The image of the annotation

        Raises:
            ImageError: If the image refers to an annotation that is not an annotation of this image
        """
        annotations: list[Any] = []
        for entry in sub_image.get("annotations", []):
            if isinstance(entry, str):
                shared = self.get_annotation(annotation_ids=entry, ignore_inactive=False)
                if not shared:
                    raise ImageError(
                        f"Image of annotation {annotation.annotation_id} refers to annotation {entry} which is "
                        f"not an annotation of image {self.image_id}"
                    )
                entry = shared[0]
            annotations.append(entry)

        if "width" not in sub_image:
            return Image(**{**sub_image, "annotations": annotations})

        image = Image(
            file_name=sub_image.get("file_name", self.file_name),
            location=self.location,
            external_id=annotation.annotation_id,
            annotations=annotations,
            **{key: sub_image[key] for key in ("page_number", "_summary") if key in sub_image},
        )
        image.set_width_height(sub_image["width"], sub_image["height"])
        for image_id, bounding_box in sub_image.get("embeddings", {}).items():
            image.set_embedding(image_id, BoundingBox(**bounding_box))
        return image

    @field_validator("embeddings", mode="before")
    @classmethod
    def _coerce_embeddings(cls, v: Any) -> dict[str, BoundingBox]:
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise TypeError("embeddings must be a dict[str, BoundingBox|dict]")
        new: dict[str, BoundingBox] = {}
        for k, val in v.items():
            key = str(k)
            if isinstance(val, BoundingBox):
                new[key] = val
            elif isinstance(val, dict):
                new[key] = BoundingBox(**val)
            else:
                raise TypeError("embeddings values must be BoundingBox or dict")
        return new

    @field_validator("annotations", mode="before")
    @classmethod
    def _coerce_annotations(cls, v: Any) -> list[ImageAnnotation]:
        if v is None:
            return []
        if not isinstance(v, list):
            raise TypeError("annotations must be a list")
        out: list[ImageAnnotation] = []
        for item in v:
            if isinstance(item, ImageAnnotation):
                out.append(item)
            elif isinstance(item, dict):
                out.append(ImageAnnotation(**item))
            else:
                raise TypeError("annotations list items must be ImageAnnotation or dict")
        return out

    @model_validator(mode="after")
    def _setup_ids(self) -> Image:
        if self._image_id is None:
            if self.external_id is not None:
                ext = str(self.external_id)
                if is_uuid_like(ext):
                    object.__setattr__(self, "_image_id", ext)
                else:
                    object.__setattr__(self, "_image_id", get_uuid(ext))
            else:
                object.__setattr__(self, "_image_id", get_uuid(str(self.location), self.file_name))

        if not self.document_id:
            # bind document_id if not provided
            self.document_id = self._image_id if self._image_id is not None else ""
        return self

    @property
    def image_id(self) -> str:
        """
        `image_id` setter
        """
        if self._image_id is not None:
            return self._image_id
        raise ImageError("image_id not set")

    @image_id.setter
    def image_id(self, value: str) -> None:
        """
        Prevent reassignment of image_id once set. Allow initial assignment if unset.
        """
        if self._image_id is not None:
            raise ImageError("image_id cannot be reassigned")
        if not isinstance(value, str):
            raise ImageError("image_id must be a string")
        if not is_uuid_like(value):
            raise ImageError("image_id must be uuid-like")
        object.__setattr__(self, "_image_id", value)

    @property
    def image(self) -> Optional[PixelValues]:
        """
        image
        """
        return self._image

    @image.setter
    def image(self, image: Optional[Union[str, PixelValues, bytes]]) -> None:
        """
        Sets the image for internal storage. Will convert to numpy array before storing internally.

        Note:
            If the input is an np.array, ensure that the image is in BGR-format as this is the standard
            format for the whole package.

        Args:
            image: Accepts `np.array`s, `base64` encodings or `bytes` generated from pdf documents.
                   Everything else will be rejected.
        """

        object.__setattr__(self, "_image_formats", None)

        if isinstance(image, str):
            self._image = convert_b64_to_np_array(image)
            self.set_width_height(self._image.shape[1], self._image.shape[0])
            self._self_embedding()
            return

        if isinstance(image, bytes):
            self._image = convert_pdf_bytes_to_np_array_v2(image, dpi=int(environ["DPI"]))
            self.set_width_height(self._image.shape[1], self._image.shape[0])
            self._self_embedding()
            return

        if image is None:
            self._image = None
            return

        if not isinstance(image, np.ndarray):
            raise ImageError(f"Cannot load image. Unsupported type: {type(image)}")

        self._image = image.astype(uint8)
        self.set_width_height(self._image.shape[1], self._image.shape[0])
        self._self_embedding()

    @property
    def summary(self) -> CategoryAnnotation:
        """summary"""
        if self._summary is None:
            object.__setattr__(self, "_summary", CategoryAnnotation(category_name=SummaryKey.SUMMARY))
            assert self._summary is not None  # help mypy understand the assignment worked
            if self._summary._annotation_id is None:
                self._summary.annotation_id = self.define_annotation_id(self._summary)
        return self._summary

    @summary.setter
    def summary(self, summary_annotation: CategoryAnnotation) -> None:
        """summary setter"""
        if self._summary is not None:
            raise ImageError("Image.summary already defined and cannot be reset")
        if summary_annotation._annotation_id is None:
            summary_annotation.annotation_id = self.define_annotation_id(summary_annotation)
        object.__setattr__(self, "_summary", summary_annotation)

    @property
    def pdf_bytes(self) -> Optional[bytes]:
        """
        `pdf_bytes`. This attribute will be set dynamically and is not part of the core Image data model
        """
        return self._pdf_bytes

    @pdf_bytes.setter
    def pdf_bytes(self, pdf_bytes: bytes) -> None:
        """
        `pdf_bytes` setter
        """
        if self._pdf_bytes is None:
            assert isinstance(pdf_bytes, bytes)
            self._pdf_bytes = pdf_bytes

    @property
    def extras(self) -> Extras:
        """
        Typed key-value store for additional messages or metadata attached to this image.

        Keys must be registered with :meth:`configure_extras` before values can be stored via
        :meth:`dump_extra`.  By default the store is transient; keys registered with ``persist=True``
        survive ``as_json()``/``save()`` round trips.  Values are readable as attributes,
        e.g. ``image.extras.foo``.

        Returns:
            The :class:`Extras` instance for this image.
        """
        return self._extras

    def configure_extras(self, key: str, value_type: str, persist: bool = False) -> None:
        """
        Register *key* in the extras store with the given *value_type*.

        Must be called before :meth:`dump_extra`.  Calling again with the same type
        is idempotent; calling with a different type raises ``ValueError``.

        Args:
            key: The extras key to register.
            value_type: ``"str"`` for single-value assignment, or
                ``"list[str]"`` for append-mode storage.
            persist: If ``True``, the value stored under *key* survives ``as_json()``/``save()``
                     round trips. Defaults to ``False`` (transient, matching prior behavior).
        """
        self._extras.set_type(key, value_type, persist)  # type: ignore[arg-type]

    def dump_extra(self, key: str, value: str) -> None:
        """
        Store *value* for *key* in the extras store.

        * ``"str"`` keys: *value* **replaces** the current entry.
        * ``"list[str]"`` keys: *value* is **appended** to the list.

        Args:
            key: A previously configured extras key.
            value: The string value to store.

        Raises:
            KeyError: If *key* has not been configured yet via :meth:`configure_extras`.
        """
        self._extras.dump(key, value)

    @property
    def width(self) -> BoxCoordinate:
        """
        `width`
        """
        if self._bbox is None:
            raise ImageError("Width not available. Call set_width_height first")
        return self._bbox.width

    @property
    def height(self) -> BoxCoordinate:
        """
        `height`
        """
        if self._bbox is None:
            raise ImageError("Height not available. Call set_width_height first")
        return self._bbox.height

    def set_width_height(self, width: BoxCoordinate, height: BoxCoordinate) -> None:
        """
        Defines bounding box of the image if not already set. Use this, if you do not want to keep the image separated
        for memory reasons.

        Args:
            width: width of image
            height: height of image
        """
        if self._bbox is None:
            self._bbox = BoundingBox(ulx=0, uly=0, height=height, width=width, absolute_coords=True)
            self._self_embedding()

    def set_embedding(self, image_id: str, bounding_box: BoundingBox) -> None:
        """
        Set embedding pair. Pass an image_id and a bounding box defining the spacial position of this image with
        respect to the embedding image.

        Args:
            image_id: A uuid of the embedding image.
            bounding_box: bounding box of this image in terms of the embedding image.
        """
        if not isinstance(bounding_box, BoundingBox):
            raise BoundingBoxError(f"Bounding box must be BoundingBox, got {type(bounding_box)}")
        self.embeddings[image_id] = bounding_box

    def get_embedding(self, image_id: str) -> BoundingBox:
        """
        Returns the bounding box according to the `image_id`.

        Args:
            image_id: uuid string of the embedding image

        Returns: bounding box of this instance in terms of the embedding image
        """
        return self.embeddings[image_id]

    def remove_embedding(self, image_id: str) -> None:
        """
        Remove an embedding from the image.

        Args:
            image_id: `uuid` string of the embedding image
        """
        embeddings = getattr(self, "embeddings", None)
        if isinstance(embeddings, dict):
            if image_id in embeddings:  # pylint: disable=E1135
                embeddings.pop(image_id, None)

    def _self_embedding(self) -> None:
        if self._bbox is not None:
            self.set_embedding(self.image_id, self._bbox.transform(image_width=self.width, image_height=self.height))

    def dump(self, annotation: ImageAnnotation) -> None:
        """
        Dump an annotation to the Image dataclass. This is the central method for associating an annotation with
        an image. It gives the annotation an `annotation_id` in relation to the `image_id` in order to ensure uniqueness
        across all images.

        Args:
            annotation: image annotation to store
        """
        if not isinstance(annotation, ImageAnnotation):
            raise AnnotationError("Annotation must be ImageAnnotation1")

        if annotation._annotation_id is None:
            annotation.annotation_id = self.define_annotation_id(annotation)

        ann_ids = getattr(self, "_annotation_ids", None)
        if ann_ids is None or not isinstance(ann_ids, list):
            ann_ids = []
            setattr(self, "_annotation_ids", ann_ids)

        if annotation.annotation_id in ann_ids:
            raise ImageError(f"Cannot dump annotation with existing id {annotation.annotation_id}")

        anns = getattr(self, "annotations", None)
        if anns is None or not isinstance(anns, list):
            anns = []
            setattr(self, "annotations", anns)

        ann_ids.append(annotation.annotation_id)
        anns.append(annotation)

    def get_annotation(
        self,
        category_names: Optional[Union[str, ObjectTypes, Sequence[Union[str, ObjectTypes]]]] = None,
        annotation_ids: Optional[Union[str, Sequence[str]]] = None,
        service_ids: Optional[Union[str, Sequence[str]]] = None,
        model_id: Optional[Union[str, Sequence[str]]] = None,
        ignore_inactive: bool = True,
    ) -> list[ImageAnnotation]:
        """
        Selection of annotations from the annotation container. Filter conditions can be defined by specifying
        the `annotation_id` or `category_name`.
        Only annotations that have  active = 'True' are returned. If more than one condition is provided, only
        annotations will be returned that satisfy all conditions.
        If no condition is provided, it will return all active annotations.

        Args:
            category_names: A single name or list of names
            annotation_ids: A single id or list of ids
            service_ids: A single service name or list of service names
            model_id: A single model name or list of model names
            ignore_inactive: If set to `True` only active annotations are returned.

        Returns:
            A (possibly empty) list of `ImageAnnotation`s
        """

        if category_names is not None:
            category_names = (
                (get_type(category_names),)
                if isinstance(category_names, str)
                else tuple(get_type(cat_name) for cat_name in category_names)
            )

        ann_ids = [annotation_ids] if isinstance(annotation_ids, str) else annotation_ids
        service_ids = [service_ids] if isinstance(service_ids, str) else service_ids
        model_id = [model_id] if isinstance(model_id, str) else model_id

        anns = filter(lambda x: x.active, self.annotations) if ignore_inactive else self.annotations
        if category_names is not None:
            anns = filter(lambda x: x.category_name in category_names, anns)
        if ann_ids is not None:
            anns = filter(lambda x: x.annotation_id in ann_ids, anns)
        if service_ids is not None:
            anns = filter(lambda x: x.service_id in service_ids, anns)
        if model_id is not None:
            anns = filter(lambda x: x.model_id in model_id, anns)
        return list(anns)

    def define_annotation_id(self, annotation: Annotation) -> str:
        """
        Generate a uuid for a given annotation. To guarantee uniqueness the generation depends on the datapoint
        `image_id` as well as on the annotation.

        Args:
            annotation:  An annotation to generate the `uuid` for

        Returns:
            uuid string
        """

        attributes = annotation.get_defining_attributes()
        attributes_values = [
            (
                str(getattr(annotation, attribute))
                if attribute != "bounding_box"
                else getattr(annotation, "bounding_box").get_legacy_string()
            )
            for attribute in attributes
        ]
        return get_uuid(*attributes_values, str(self.image_id))

    @staticmethod
    def get_state_attributes() -> list[str]:
        """
        Returns the list of attributes that define the `state_id` of an image.

        Returns:
            list of attributes
        """
        return ["annotations", "embeddings", "_image", "_summary"]

    @property
    def state_id(self) -> str:
        """
        Different to `image_id` this id does depend on every state attributes and might therefore change
        over time.

        Returns:
            Annotation state instance
        """
        container_ids: list[str] = []
        attributes = self.get_state_attributes()

        for attribute in attributes:
            attr = getattr(self, attribute)
            if isinstance(attr, dict):
                for key, value in attr.items():
                    if isinstance(value, Annotation):
                        container_ids.extend([str(key), value.state_id])
                    elif isinstance(value, list):
                        container_ids.extend([str(element) for element in value])
                    else:
                        container_ids.append(str(value))
            elif isinstance(attr, list):
                for element in attr:  # pylint: disable=E1133
                    if isinstance(element, Annotation):
                        container_ids.append(element.state_id)
                    elif isinstance(element, str):
                        container_ids.append(element)
                    else:
                        container_ids.append(str(element))
            elif isinstance(attr, np.ndarray):
                container_ids.append(convert_np_array_to_b64(attr))
            else:
                container_ids.append(str(attr))
        return get_uuid(self.image_id, *container_ids)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Callable[[Any], Any], info: SerializationInfo) -> Any:  # type: ignore[type-arg]
        """
        Use Pydantic core serializer as base, then inject legacy/private-derived keys.
        Ensures fast JSON via model_dump_json while keeping original export shape.

        If defaults are excluded (`as_dict(compact=True)`), the injected keys are left out as well when they are
        empty, and the images of the annotations are reduced to what cannot be derived from this image.
        """
        data = handler(self)
        compact = info.exclude_defaults

        data["embeddings"] = {k: v.as_dict() for k, v in self.embeddings.items()}  # pylint: disable=E1101
        data["_bbox"] = self._bbox.as_dict() if self._bbox else None
        data["_image"] = convert_np_array_to_b64(self._image) if self._image is not None else None
        data["_summary"] = self._summary.as_dict(compact) if self._summary is not None else None
        data["_image_id"] = self._image_id

        if compact:
            if self._summary is not None and data["_summary"] == {
                "category_name": SummaryKey.SUMMARY,
                "_annotation_id": self.define_annotation_id(self._summary),
            }:
                data["_summary"] = {}  # a summary without content is created again by reading `summary`
            if not data["embeddings"]:
                data.pop("embeddings")
            for key in ("_bbox", "_image", "_summary"):
                if data[key] is None:
                    data.pop(key)
            for ann, ann_dict in zip(self.annotations, data.get("annotations", [])):
                if isinstance(ann.image, Image):
                    ann_dict["image"] = self._sub_image_as_dict(ann.image, ann_dict["image"])

        if "location" in data:
            data["location"] = fspath(data["location"])

        data.pop("_annotation_ids", None)

        persisted_extras = self._extras.as_dict()
        if persisted_extras["_schema"]:
            data["_extras"] = persisted_extras

        return data

    def _sub_image_as_dict(self, sub_image: Image, sub_image_dict: dict[str, Any]) -> dict[str, Any]:
        """
        Reduces the serialized image of an annotation of this image to what cannot be derived from this image.

        - Annotations that are annotations of this image as well are replaced by their `annotation_id`.
        - The image is compared with a new sub image of the same size. If it only differs in what
          `_sub_image_from_dict` can set, only `width`, `height` and the differences are kept.

        Args:
            sub_image: The image of an annotation of this image
            sub_image_dict: The serialized image, as returned by `as_dict(compact=True)`

        Returns:
            The reduced `dict`. `_sub_image_from_dict` builds the image from it.
        """
        if sub_image.annotations:
            sub_image_dict["annotations"] = [
                ann.annotation_id if any(ann is shared for shared in self.annotations) else ann_dict
                for ann, ann_dict in zip(sub_image.annotations, sub_image_dict["annotations"])
            ]
        if "_bbox" not in sub_image_dict:
            return sub_image_dict

        new_sub_image = Image(file_name=self.file_name, location=self.location, external_id=sub_image.image_id)
        new_sub_image.set_width_height(sub_image.width, sub_image.height)
        new_sub_image_dict = new_sub_image.as_dict(compact=True)
        differences = {key: value for key, value in sub_image_dict.items() if new_sub_image_dict.get(key) != value}
        embeddings = list(sub_image_dict["embeddings"].items())
        if embeddings[:1] != list(new_sub_image_dict["embeddings"].items()) or not set(differences) <= {
            "file_name",
            "page_number",
            "embeddings",
            "annotations",
            "_summary",
        }:
            return sub_image_dict

        differences.pop("embeddings", None)
        if embeddings[1:]:
            differences["embeddings"] = dict(embeddings[1:])
        return {"width": sub_image.width, "height": sub_image.height, **differences}

    def as_dict(self, add_extras: bool = False, compact: bool = False) -> dict[str, Any]:
        """
        Returns the full image dataclass as dict.

        Args:
            add_extras: When ``True``, the full ``_extras`` store (regardless of each key's ``persist``
                        flag) is included under the ``"_extras"`` key. Defaults to ``False``, in which case
                        only keys registered with ``persist=True`` are included (and only if there are any).

            compact: If `True`, everything that the constructor restores is left out: attributes that hold their
                     default value and, for the image of an `ImageAnnotation`, what can be derived from this image.
                     Passing the result to the constructor gives back the same image.

        Returns:
            A custom `dict`.
        """
        result = self.model_dump(by_alias=True, exclude_none=False, exclude_defaults=compact)
        if add_extras:
            result["_extras"] = self._extras.as_dict(add_extras=True)
        return result

    def as_json(self, compact: bool = False) -> str:
        """
        Returns the full image dataclass as json string.

        Args:
            compact: If `True`, returns the compact representation (see `as_dict`) without indentation.

        Returns:
            A `JSON` object.
        """

        # Uses fast Rust-based Pydantic core JSON
        return self.model_dump_json(
            by_alias=True, exclude_none=False, exclude_defaults=compact, indent=None if compact else 4
        )

    @classmethod
    def from_file(cls, file_path: str) -> Image:
        """
        Create `Image` instance from `.json` file.

        Args:
            file_path: file_path

        Returns:
            Initialized image
        """
        with open(file_path, "r", encoding="UTF-8") as f:
            return cls(**json.load(f))

    def image_ann_to_image(self, annotation_id: str, crop_image: bool = False) -> None:
        """
        This method is an operation that changes the state of an underlying dumped image annotation and that
        manages `ImageAnnotation.image`. An image object is generated, which is interpreted as part of the image
        by the bounding box. The image is cut out and the determinable fields such as height, width and the embeddings
        are determined. The partial image is not saved if `crop_image = 'False'` is set.

        Args:
            annotation_id: An annotation id of the image annotations.
            crop_image: Whether to store the cropped image as `np.array`.
        """
        ann = self.get_annotation(annotation_ids=annotation_id)[0]
        new_image = Image(file_name=self.file_name, location=self.location, external_id=annotation_id)

        if self._bbox is None or ann.bounding_box is None:
            raise ImageError(f"Bounding box for image and ImageAnnotation ({annotation_id}) must be set")

        new_bounding_box = intersection_box(self._bbox, ann.bounding_box, self.width, self.height)
        if new_bounding_box.absolute_coords:
            width = new_bounding_box.width
            height = new_bounding_box.height
        else:
            new_bounding_box = new_bounding_box.transform(self.width, self.height, absolute_coords=True)
            width = new_bounding_box.width
            height = new_bounding_box.height
        new_image.set_width_height(width, height)
        if new_bounding_box.absolute_coords:
            new_bounding_box = new_bounding_box.transform(self.width, self.height, absolute_coords=False)
        new_image.set_embedding(self.image_id, bounding_box=new_bounding_box)

        if crop_image and self.image is not None:
            new_image.image = crop_box_from_image(self.image, ann.bounding_box, self.width, self.height)
        elif crop_image and self.image is None:
            raise ImageError("crop_image = True requires self.image to be not None")

        ann.image = new_image

    def maybe_ann_to_sub_image(self, annotation_id: str, category_names: Union[str, list[str]]) -> None:
        """
        Provides a supplement to `image_ann_to_image` and mainly operates on the `ImageAnnotation.image` of
        the image annotation. The aim is to assign image annotations from this image one hierarchy level lower to the
        image of the image annotation. All annotations of this image are also dumped onto the image of the image
        annotation, provided that their bounding boxes are completely in the box of the annotation under consideration.

        Args:
            annotation_id: image annotation you want to assign image annotation from this image. Note, that the
                           annotation must have a not None `image`.
            category_names: Filter the proposals of all image categories of this image by some given category names.
        """
        ann = self.get_annotation(annotation_ids=annotation_id)[0]
        if ann.image is None:
            raise ImageError("When adding sub images to ImageAnnotation then ImageAnnotation.image must not be None")
        box = ann.get_bounding_box(self.image_id).to_list("xyxy")
        proposals = self.get_annotation(category_names)
        points = np.array([prop.get_bounding_box(self.image_id).center for prop in proposals])
        if not points.size:
            return
        ann_ids = np.array([prop.annotation_id for prop in proposals])
        indices = np.where(
            (box[0] < points[:, 0]) & (box[1] < points[:, 1]) & (box[2] > points[:, 0]) & (box[3] > points[:, 1])
        )[0]
        selected_ids = ann_ids[indices]
        sub_images = self.get_annotation(annotation_ids=selected_ids.tolist())
        ann_box = ann.get_bounding_box(self.image_id)
        if not ann_box.absolute_coords:
            ann_box = ann_box.transform(self.width, self.height, absolute_coords=True)
        for sub_image in sub_images:
            if sub_image.image is None:
                raise ImageError(
                    "When setting an embedding to ImageAnnotation then ImageAnnotation.image must not be None"
                )
            sub_image_box = sub_image.get_bounding_box(self.image_id)
            if not sub_image_box.absolute_coords:
                sub_image_box = sub_image_box.transform(self.width, self.height, absolute_coords=True)
            sub_image.image.set_embedding(
                annotation_id,
                global_to_local_coords(sub_image_box, ann_box).transform(
                    image_width=ann.image.width, image_height=ann.image.height
                ),
            )
            ann.image.dump(sub_image)

    def remove_image_from_lower_hierarchy(self, pixel_values_only: bool = False) -> None:
        """Will remove all images from image annotations."""
        for ann in self.annotations:
            if pixel_values_only:
                if ann.image is not None:
                    ann.image.clear_image()
            else:
                absolute_bounding_box = ann.get_bounding_box(self.image_id)
                ann.bounding_box = absolute_bounding_box
                ann.image = None

    def clear_image(self, clear_bbox: bool = False) -> None:
        """
        Removes the `Image.image`. Useful, if the image must be a lightweight object.

        Args:
            clear_bbox: If set to `True` it will remove the image width and height. This is necessary,
                        if the image is going to be replaced with a transform. It will also remove the self
                        embedding entry
        """
        self._image = None
        if clear_bbox:
            self._bbox = None
            self.embeddings.pop(self.image_id, None)  # pylint: disable=E1101

    def get_categories_from_current_state(self) -> set[str]:
        """
        Return the set of category names present in the current image state.

        Collects the `category_name` from each annotation returned by `get_annotation`
        and returns them as a unique set.

        Returns:
            set[str]: Unique category names for all annotations in the current state.
        """
        return {ann.category_name for ann in self.get_annotation()}

    def get_service_id_to_annotation_id(self) -> defaultdict[str, list[str]]:
        """
        Build a mapping from service IDs to annotation IDs for the current image state.

        Iterates all annotations returned by `get_annotation()` and collects annotation IDs
        for annotations, their sub-categories, and summary sub-categories that have a
        non-empty `service_id`.

        Returns:
            defaultdict[str, list[str]]: A dictionary-like mapping where each key is a
            `service_id` and each value is the list of corresponding annotation IDs.
        """
        service_id_dict: defaultdict[str, list[str]] = defaultdict(list)
        for ann in self.get_annotation():
            if ann.service_id:
                service_id_dict[ann.service_id].append(ann.annotation_id)
            for sub_cat_key in ann.sub_categories:
                sub_cat = ann.get_sub_category(sub_cat_key)
                if sub_cat.service_id:
                    service_id_dict[sub_cat.service_id].append(sub_cat.annotation_id)
            if ann.image is not None:
                for summary_cat_key in ann.image.summary.sub_categories:
                    summary_cat = ann.get_summary(summary_cat_key)
                    if summary_cat.service_id:
                        service_id_dict[summary_cat.service_id].append(summary_cat.annotation_id)
        return service_id_dict

    def get_annotation_id_to_annotation_maps(self) -> defaultdict[str, list[AnnotationMap]]:
        """
        Build a mapping from annotation IDs to lists of AnnotationMap entries.

        Iterates all annotations returned by `get_annotation()` and for each annotation
        retrieves its annotation map via `ann.get_annotation_map()`. All `AnnotationMap`
        objects are collected into a single `defaultdict` keyed by the annotation id.

        Also includes AnnotationMap entries for CategoryAnnotation objects in
        Image.summary.sub_categories with an empty image_annotation_id.

        Returns:
            defaultdict[str, list[AnnotationMap]]: A mapping where each key is an
            annotation id and each value is the list of corresponding `AnnotationMap`
            objects referencing that id.
        """
        all_ann_id_dict: defaultdict[str, list[AnnotationMap]] = defaultdict(list)
        for ann in self.get_annotation():
            ann_id_dict = ann.get_annotation_map()
            for key, val in ann_id_dict.items():
                all_ann_id_dict[key].extend(val)

        if self._summary is not None:
            for summary_cat_key in self.summary.sub_categories:
                summary_cat = self.summary.get_sub_category(summary_cat_key)
                all_ann_id_dict[summary_cat.annotation_id].append(
                    AnnotationMap(image_annotation_id="", summary_key=summary_cat_key)
                )

        return all_ann_id_dict

    def remove(
        self,
        annotation_ids: Optional[Union[str, Sequence[str]]] = None,
        service_ids: Optional[Union[str, Sequence[str]]] = None,
    ) -> None:
        """
        Instead of removing consider deactivating annotations.

        Calls `List.remove`.

        Args:
            annotation_ids: The annotation to remove
            service_ids: The service id to remove

        Raises:
            ValueError: If the annotation or service id is not found in the image.
        """
        ann_id_to_annotation_maps = self.get_annotation_id_to_annotation_maps()

        if annotation_ids is not None:
            annotation_ids = [annotation_ids] if isinstance(annotation_ids, str) else annotation_ids
            for ann_id in annotation_ids:
                if ann_id not in ann_id_to_annotation_maps:
                    raise ImageError(f"Annotation with id {ann_id} not found")
                annotation_maps = ann_id_to_annotation_maps[ann_id]
                for annotation_map in annotation_maps:
                    self._pop_by_annotation_id(ann_id, annotation_map)

        if service_ids is not None:
            service_ids = [service_ids] if isinstance(service_ids, str) else service_ids
            service_id_to_annotation_id = self.get_service_id_to_annotation_id()
            for service_id in service_ids:
                if service_id not in service_id_to_annotation_id:
                    logger.info(
                        LoggingRecord(
                            f"Service_id {service_id} for image_id: {self.image_id} not found. Skipping removal."
                        )
                    )
                ann_ids = service_id_to_annotation_id.get(service_id, [])
                for ann_id in ann_ids:
                    if ann_id not in ann_id_to_annotation_maps:
                        raise ImageError(f"Annotation with id {ann_id} not found")
                    annotation_maps = ann_id_to_annotation_maps[ann_id]
                    for annotation_map in annotation_maps:
                        self._pop_by_annotation_id(ann_id, annotation_map)

    def _pop_by_annotation_id(
        self, annotation_id: str, location_dict: AnnotationMap
    ) -> Union[ImageAnnotation, CategoryAnnotation, None]:
        image_annotation_id = location_dict.image_annotation_id
        summary_key = location_dict.summary_key
        if not image_annotation_id and summary_key is not None:
            return self.summary.pop_sub_category(summary_key)
        annotations = self.get_annotation(annotation_ids=image_annotation_id)
        if not annotations:
            return None
        annotation = annotations[0]
        ann: Union[ImageAnnotation, CategoryAnnotation, None] = None
        if (
            location_dict.sub_category_key is None
            and location_dict.relationship_key is None
            and location_dict.summary_key is None
        ):
            index = self.annotations.index(annotation)  # pylint: disable=E1101
            ann = self.annotations.pop(index)  # pylint: disable=E1101
            if annotation.annotation_id in self._annotation_ids:
                self._annotation_ids.remove(annotation.annotation_id)

        sub_category_key = location_dict.sub_category_key
        if sub_category_key is not None:
            ann = annotation.pop_sub_category(sub_category_key)

        relationship_key = location_dict.relationship_key
        if relationship_key is not None:
            annotation.remove_relationship(relationship_key, annotation_id)

        summary_key = location_dict.summary_key
        if summary_key is not None:
            if annotation.image is not None:
                ann = annotation.image.summary.pop_sub_category(summary_key)
        return ann

    def export_annotations(
        self, annotation_ids: str | list[str]
    ) -> dict[str, tuple[list[AnnotationMap], Union[ImageAnnotation, CategoryAnnotation]]]:
        """
        Pop and return annotations identified by `annotation_ids` from anywhere in the document.

        Uses `get_annotation_id_to_annotation_maps` to locate each annotation (image-level or
        document-level).

        Args:
            annotation_ids: One or more annotation UUIDs to export.

        Returns:
            dict[str, tuple[list[AnnotationMap], Union[ImageAnnotation, CategoryAnnotation]]]:
             Mapping from location descriptor to removed annotation.
        """
        annotation_maps_dict = self.get_annotation_id_to_annotation_maps()
        annotation_ids = [annotation_ids] if isinstance(annotation_ids, str) else annotation_ids
        export_dict: dict[str, tuple[list[AnnotationMap], Union[ImageAnnotation, CategoryAnnotation]]] = {}
        for ann_id in annotation_ids:
            ann_maps = annotation_maps_dict[ann_id]
            for ann_map in ann_maps:
                if (
                    ann_map.sub_category_key is not None
                    or ann_map.summary_key is not None
                    or ann_map.doc_summary_key is not None
                ):
                    annotation = self._pop_by_annotation_id(ann_id, ann_map)
                    export_dict[ann_id] = (ann_maps, annotation)  # type:ignore
        return export_dict

    def get_image(self) -> ImageFormats:
        """
        Get a lazy image format cache bound to this Image instance.

        The returned object caches derived representations (b64, torch tensors)
        on demand and keeps them until this Image instance is garbage-collected.
        """
        cached = getattr(self, "_image_formats", None)
        if cached is None:
            cached = ImageFormats(self)
            object.__setattr__(self, "_image_formats", cached)
        return cached

    def save(
        self,
        image_to_json: bool = True,
        highest_hierarchy_only: bool = False,
        path: Optional[PathLikeOrStr] = None,
        dry: bool = False,
        compact: bool = False,
    ) -> Optional[Union[ImageDict, str]]:
        """
        Export image as dictionary. As `np.array` cannot be serialized `image` values will be converted into
        `base64` encodings.

        Args:
            image_to_json: If `True` will save the image as b64 encoded string in output
            highest_hierarchy_only: If True it will remove all image attributes of ImageAnnotations
            path: Path to save the .json file to. If `None` results will be saved in the folder of the original
                  document.
            dry: Will run dry, i.e. without saving anything but returning the `dict`
            compact: If `True` the compact representation (see `as_dict`) is saved without indentation. The file is
                     considerably smaller and loading it gives back the same image.

        :return: optional dict
        """

        def set_image_keys_to_none(d: Any) -> None:
            if isinstance(d, dict):
                for key, value in d.items():
                    if key == "_image":
                        d[key] = None
                    else:
                        set_image_keys_to_none(value)
            elif isinstance(d, list):
                for item in d:
                    set_image_keys_to_none(item)

        if path is None:
            path = Path(self.location)
        path = Path(path)
        if path.is_dir():
            path = path / self.image_id
        suffix = path.suffix
        if suffix:
            path_json = fspath(path).replace(suffix, ".json")
        else:
            path_json = fspath(path) + ".json"
        if highest_hierarchy_only:
            self.remove_image_from_lower_hierarchy()
        else:
            self.remove_image_from_lower_hierarchy(pixel_values_only=True)
        export_dict = self.as_dict(compact=compact)
        export_dict["location"] = fspath(export_dict["location"])
        if not image_to_json:
            set_image_keys_to_none(export_dict)
        if dry:
            return export_dict
        with open(path_json, "w", encoding="UTF-8") as file:
            if compact:
                json.dump(export_dict, file, separators=(",", ":"))
            else:
                json.dump(export_dict, file, indent=2)
        return path_json
