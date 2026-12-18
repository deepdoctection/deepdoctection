# -*- coding: utf-8 -*-
# File: doc.py

# Copyright 2026 Dr. Janis Meyer. All rights reserved.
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
Document model and utilities for multi-page document handling.

This module provides lightweight references and a full-featured Document class
used for representing and processing multi-page documents (PDFs and image
collections). Core responsibilities include lazy page and pixel loading,
annotation resolution, structured-output traversal, JSON serialization/
deserialization, and visualization helpers.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Iterator, Mapping, Optional, Sequence, Union, cast

from .dataflow.base import DataFlow
from .dataflow.common import MapData
from .dataflow.custom_serialize import SerializerFiles, SerializerPdfDoc
from .dataflow.serialize import DataFromList
from .datapoint.annotation import (
    DEFAULT_CATEGORY_ID,
    AnnotationMap,
    AnnotationRef,
    CategoryAnnotation,
    ContainerAnnotation,
    ImageAnnotation,
    ReferencePayload,
    from_json_compatible,
)
from .datapoint.image import Extras, Image
from .datapoint.view import ImageAnnotationBaseView, Page, resolve_reference_payload, structured_output_from_summary
from .mapper.maputils import curry
from .utils import get_uuid_from_str
from .utils.error import AnnotationError
from .utils.file_utils import mkdir_p, pypdf_available
from .utils.object_types import DocumentFileLabel, ObjectTypes, SummaryKey, TypeOrStr, get_type
from .utils.types import PathLikeOrStr
from .utils.viz import viz_handler

_SUFFIX_TO_DOCUMENT_TYPE: Mapping[str, DocumentFileLabel] = {
    ".pdf": DocumentFileLabel.PDF,
    ".png": DocumentFileLabel.PNG,
    ".jpg": DocumentFileLabel.JPG,
    ".jpeg": DocumentFileLabel.JPEG,
    ".tif": DocumentFileLabel.TIFF,
    ".tiff": DocumentFileLabel.TIFF,
}


@dataclass(frozen=True)
class PageReference:
    """
    Lightweight reference to a page.
    """

    source_path: str
    page_number: int | None = None
    image_id: str | None = None


@dataclass(frozen=True)
class PipelineJobs:
    """
    Tracks pipeline processing jobs for documents.
    """

    pipeline_name: str
    job_id: str
    pipeline_info: dict[str, str]


def _walk(node: Any, path: list[str], ann_to_paths: defaultdict[str, set[str]]) -> None:
    if node is None:
        return

    if isinstance(node, AnnotationRef):
        ann_to_paths[node.annotation_id].add(".".join(path))
        return

    if isinstance(node, ReferencePayload):
        _walk(node.content, path, ann_to_paths)
        return

    if isinstance(node, Mapping):
        for key, value in node.items():
            _walk(value, path + [str(key)], ann_to_paths)
        return

    if isinstance(node, (list, tuple)):
        for item in node:
            _walk(item, path, ann_to_paths)
        return


def _collect_annotation_ids_by_image(node: Any, image_to_ann_ids: defaultdict[str, list[str]]) -> None:
    if isinstance(node, AnnotationRef):
        if node.image_id is not None:
            image_to_ann_ids[node.image_id].append(node.annotation_id)
    elif isinstance(node, ReferencePayload):
        _collect_annotation_ids_by_image(node.content, image_to_ann_ids)
    elif isinstance(node, Mapping):
        for value in node.values():
            _collect_annotation_ids_by_image(value, image_to_ann_ids)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _collect_annotation_ids_by_image(item, image_to_ann_ids)


def flatten_entity_dict_to_ann_index(
    data: Mapping[str, Any] | ReferencePayload,
) -> dict[str, set[str]]:
    """
    Flattens a nested structure (mapping / list / tuple) of entities into
    a mapping from annotation id to the set of key-paths where the annotation
    occurs.

    Args:
        data: Arbitrary nested mapping/list structure that may contain
            AnnotationRef objects, serialized AnnotationRef dictionaries,
            ReferencePayload, or serialized ReferencePayload dictionaries.
            Leaves that are none of these, e.g. scalars or plain nested
            dicts/lists, carry no annotation and are skipped.

    Returns:
        Mapping where keys are annotation UUID strings and values are sets
        of dot-separated key paths pointing to occurrences.
    """
    ann_to_paths: defaultdict[str, set[str]] = defaultdict(set)

    root = from_json_compatible(data)
    _walk(root, [], ann_to_paths)
    return dict(ann_to_paths)


def build_viz_labels_from_nested_entities(
    entities: Mapping[str, Any] | ReferencePayload,
) -> dict[str, str]:
    """
    Create human-readable labels for annotations found inside a nested entities
    structure. Each annotation id is mapped to a single label composed of
    sorted leaf key paths joined by "|".

    Args:
        entities: Nested mapping/list structure containing annotation references,
            or a ReferencePayload wrapping such a structure. Leaves that are not
            annotation references contribute no label.

    Returns:
        Mapping from annotation UUID to label string.
    """
    ann_index = flatten_entity_dict_to_ann_index(entities)
    return {ann_id: "|".join(sorted(paths)) for ann_id, paths in ann_index.items()}


@dataclass
class Document:
    """
    Document class for managing multi-page documents.

    Supports PDF documents and image collections with:
    - Lazy loading for memory efficiency
    - Page-level and document-level annotations
    - JSON serialization/deserialization
    - Pipeline metadata tracking

    Attributes:
        file_name: Name of the document file
        location: Path to the document or directory containing images
        file_type: Type of document (PDF or image collection)
        external_id: Optional external identifier
        document_id: UUID-like identifier used to identify the document instance.
        compute_metadata: Whether to compute page references during initialization.
        pipeline_jobs: Stored pipeline jobs metadata.

    Example:
        ```python
        # Create from PDF
        doc = Document(
            file_name="report.pdf",
            location="/path/to/report.pdf",
            file_type=DocumentFileLabel.PDF
        )

        # Iterate pages (lazy loaded, 1-based page numbers)
        for page in doc:
            print(page.text)

        # Save processed document
        doc.save("/output/dir")

        # Load from saved JSON
        doc = Document.from_json("/output/dir/document_id.json")
        ```
    """

    file_name: str = ""
    location: Path = field(default_factory=Path)
    file_type: Optional[DocumentFileLabel] = None
    external_id: Optional[str] = None
    document_id: str = ""
    compute_metadata: bool = True

    pipeline_jobs: dict[str, PipelineJobs] = field(default_factory=dict)

    _page_references: dict[int, PageReference] = field(default_factory=dict, init=False, repr=False)
    _images: dict[str, Image] = field(default_factory=dict, init=False, repr=False)
    _summary: Optional[CategoryAnnotation] = field(default=None, init=False, repr=False)
    _pdf_bytes: Optional[bytes] = field(default=None, init=False, repr=False)
    _extras: Extras = field(default_factory=Extras, init=False, repr=False)

    _attribute_names: ClassVar[set[str]] = {
        "number_of_pages",
        "structured_output",
        "document_summary",
        "document_mapping",
    }

    def __post_init__(self) -> None:
        if self.location is None or self.location == "":
            self.location = Path()
        elif not isinstance(self.location, Path):
            self.location = Path(self.location)

        self._resolve_file_type()

        if not self.document_id:
            self.document_id = get_uuid_from_str(str(self.location))

        if self.compute_metadata:
            self._initialize_page_references()

    def _resolve_file_type(self) -> None:
        """
        Infer `file_type` from `location`.

        Rules:
        - If `location` is a directory: `DocumentFileLabel.VAR`
        - If `location` is a file with suffix `.pdf`: `DocumentFileLabel.PDF`
        - If `location` is a file with suffix `.png`, `.jpg`, `.jpeg`, `.tif` or `.tiff`: the
          corresponding single image label, e.g. `DocumentFileLabel.PNG`

        Leaves `file_type` unchanged if it is already set or cannot be resolved.
        """
        if self.file_type is not None:
            self.file_type = cast(DocumentFileLabel, get_type(self.file_type))
            return
        if not self.location:
            return

        if self.location.exists() and self.location.is_dir():
            self.file_type = DocumentFileLabel.VAR
            return

        if self.location.exists() and self.location.is_file():
            file_type = _SUFFIX_TO_DOCUMENT_TYPE.get(self.location.suffix.lower())
            if file_type is not None:
                self.file_type = file_type
                self.file_name = self.location.name
            return

    def _initialize_page_references(self) -> None:
        """Initialize page references without loading page data."""
        if not self.location:
            return

        if self.file_type == DocumentFileLabel.PDF:
            if not self.location.exists():
                raise FileNotFoundError(f"Document location does not exist: {self.location}")
            self._load_pdf_metadata()
            return

        if self.file_type == DocumentFileLabel.VAR:
            if not self.location.exists():
                raise FileNotFoundError(f"Document location does not exist: {self.location}")
            self._load_image_metadata()
            return

        if self.file_type in (
            DocumentFileLabel.PNG,
            DocumentFileLabel.JPG,
            DocumentFileLabel.JPEG,
            DocumentFileLabel.TIFF,
        ):
            if not self.location.exists():
                raise FileNotFoundError(f"Document location does not exist: {self.location}")
            self._load_single_image_metadata()
            return

    @property
    def number_of_pages(self) -> int:
        """Number of pages in the document."""
        if self._page_references:
            return len(self._page_references)

        if self.file_type == DocumentFileLabel.PDF:
            self._load_pdf_metadata()

        return len(self._page_references)

    def _load_image_metadata(self) -> None:

        df = SerializerFiles.load(self.location, file_type=(".png", ".jpg", ".jpeg"))
        df.reset_state()

        refs: dict[int, PageReference] = {}
        loaded: dict[str, Image] = {}

        for page_number, dp in enumerate(df, start=1):
            location = Path(dp)
            image = Image(
                file_name=location.name,
                location=dp,
                page_number=page_number,
            )
            loaded[image.image_id] = image

            refs[page_number] = PageReference(source_path=dp, page_number=page_number, image_id=image.image_id)

        self._page_references = refs
        self._images = loaded

    def _load_single_image_metadata(self) -> None:

        image = Image(
            file_name=self.location.name,
            location=os.fspath(self.location),
            page_number=1,
        )

        self._page_references = {
            1: PageReference(source_path=os.fspath(self.location), page_number=1, image_id=image.image_id)
        }
        self._images = {image.image_id: image}

    def _load_pdf_metadata(self) -> None:
        location_path = Path(self.location)
        if not location_path.exists() or not pypdf_available():
            return

        df = SerializerPdfDoc.load(path=location_path)
        df.reset_state()

        refs: dict[int, PageReference] = {}
        loaded: dict[str, Image] = {}

        for dp in df:
            image = Image(
                file_name=dp["file_name"],
                location=os.fspath(location_path),
                external_id=f"{dp['document_id']}_{dp['page_number']}",
                document_id=dp["document_id"],
                page_number=dp["page_number"],
            )
            image.pdf_bytes = dp["pdf_bytes"]

            refs[dp["page_number"]] = PageReference(
                page_number=dp["page_number"],
                source_path=os.fspath(location_path),
                image_id=image.image_id,
            )
            loaded[image.image_id] = image

        self._page_references = refs
        self._images = loaded

    def get_page_reference(self, page_number: int) -> PageReference:
        """get page reference from page number."""
        return self._page_references[page_number]

    def resolve_reference_payload(self, payload: ReferencePayload) -> Any:
        """
        Resolve a ``ReferencePayload`` by replacing every ``AnnotationRef`` leaf
        with the text of the referenced annotation. Leaves that are not
        annotation references are returned unchanged.

        The same mechanism is available on page level, cf.
        ``datapoint.view.Page.resolve_reference_payload``. Each ``AnnotationRef``
        is looked up on the image it points to.

        Args:
            payload: The ``ReferencePayload`` whose content should be resolved.

        Returns:
            The payload content with every ``AnnotationRef`` replaced by the
            annotation's ``text`` attribute (empty string when absent).

        Raises:
            ValueError: If a reference does not carry an ``image_id``.
            AnnotationError: If a reference points to an annotation the image does not have.
        """
        return resolve_reference_payload(payload, self._get_annotation_by_ref)

    def _get_annotation_by_ref(self, ref: AnnotationRef) -> ImageAnnotationBaseView:
        if ref.image_id is None:
            raise ValueError("image_id cannot be None when resolving ReferencePayload with resolve_reference_payload")
        anns = self.get_annotation(image_id=ref.image_id, annotation_ids=ref.annotation_id)
        if not anns:
            raise AnnotationError(f"annotation_id {ref.annotation_id} does not exist on image {ref.image_id}")
        return anns[0]

    @property
    def structured_output(self) -> Any:
        """
        The structured output stored in the summary of this document. It keeps the shape of the stored content
        (dicts and lists) and has a ``StructuredValue`` at each leaf, which carries the quoted text and, if the
        field has been validated, the validation result (``rule``, ``validated``, ``status``). Each reference
        is looked up on the image it points to.

        See ``datapoint.view.build_structured_output`` for what counts as a leaf. Use
        ``resolve_reference_payload`` to get the plain text only.

        Returns:
            The structured output, usually a dict, or an empty dict if the document has none.
        """
        return structured_output_from_summary(self.summary, self._get_annotation_by_ref)

    @property
    def summary(self) -> CategoryAnnotation:
        """summary"""
        if self._summary is None:
            self._summary = CategoryAnnotation(
                category_name=SummaryKey.SUMMARY, external_id=self.document_id + "summary"
            )
        return self._summary

    @summary.setter
    def summary(self, summary_annotation: CategoryAnnotation) -> None:
        """summary setter"""
        if self._summary is not None:
            raise ValueError("Document.summary already defined and cannot be reset")
        self._summary = summary_annotation

    @property
    def extras(self) -> Extras:
        """
        Typed key-value store for additional messages or metadata attached to this document.

        Keys must be registered with :meth:`configure_extras` before values can be stored via
        :meth:`dump_extra`.  By default the store is transient; keys registered with ``persist=True``
        survive ``as_json()``/``save()`` round trips.  Values are readable as attributes,
        e.g. ``doc.extras.foo``.

        Returns:
            The :class:`Extras` instance for this document.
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

    def get_attribute_names(self) -> set[str]:
        """
        Returns:
            A set of registered attributes. Includes sub-categories of `summary`.
        """
        return self._attribute_names.union({cat.value for cat in self.summary.sub_categories})

    def __getattr__(self, item: str) -> Any:
        if item not in self.get_attribute_names():
            raise AttributeError(f"Attribute {item} is not supported for {type(self)}")
        if item in self.summary.sub_categories:
            sub_cat = self.summary.get_sub_category(get_type(item))
            if item != sub_cat.category_name:
                return sub_cat.category_name
            if isinstance(sub_cat, ContainerAnnotation):
                return sub_cat.value
            return sub_cat.category_id
        return None

    def get_image(
        self,
        page_number: Optional[int] = None,
        image_id: Optional[str] = None,
        load_pixels: bool = False,
    ) -> Image:
        """
        Get an `Image` instance for a page.

        Resolution order:
        1) fetch by `image_id` from `_images`
        2) ensure `_page_references` initialized, then fetch by `page_number`
        3) load/clear pixel payload based on `load_pixels` and `file_type`

        Args:
            page_number: 1-based page number to fetch (first page = 1).
            image_id: Image UUID to fetch directly.
            load_pixels: If True, ensure the image pixels/pdf bytes are loaded.

        Returns:
            Image: The resolved Image object with pixel payload present or cleared
            according to `load_pixels`.
        """
        if page_number is None and image_id is None:
            raise ValueError("Page number or image_id must be provided")

        def _load_pdf_page_bytes(target_page_number: Optional[int]) -> Optional[bytes]:
            df = SerializerPdfDoc.load(path=self.location)
            df.reset_state()
            for dp in enumerate(df):
                if dp[1]["page_number"] == target_page_number:
                    return dp[1]["pdf_bytes"]
            return None

        def _apply_pixel_policy(img: Image, target_page_number: Optional[int]) -> Image:
            if load_pixels and img._image is not None:
                return img

            if not load_pixels and img._image is not None:
                img.clear_image()
                return img

            if load_pixels and self.file_type in (
                DocumentFileLabel.VAR,
                DocumentFileLabel.PNG,
                DocumentFileLabel.JPG,
                DocumentFileLabel.JPEG,
                DocumentFileLabel.TIFF,
            ):
                img.image = viz_handler.read_image(img.location)
                return img

            if load_pixels and self.file_type == DocumentFileLabel.PDF:
                img.image = _load_pdf_page_bytes(target_page_number)
                return img

            return img

        if image_id is not None:
            img = self._images[image_id]
            return _apply_pixel_policy(img, page_number)

        if not self._page_references:
            self._initialize_page_references()

        if page_number is None:
            page_number = 1

        if page_number < 1 or page_number > self.number_of_pages:
            raise IndexError(f"Page number {page_number} out of range (1-{self.number_of_pages})")

        ref = self._page_references.get(page_number)
        if ref is not None and ref.image_id and ref.image_id in self._images:
            img = self._images[ref.image_id]
            return _apply_pixel_policy(img, page_number)

        raise ValueError(f"Image for page {page_number} could not be found.")

    def get_page(
        self, page_number: Optional[int] = None, image_id: Optional[str] = None, load_image: bool = False
    ) -> Page:
        """
        Return a Page wrapper for a document page.

        This is a thin wrapper around `get_image` and converts the returned Image to a Page.

        Args:
            page_number (Optional[int]): 1-based page number (first page = 1).
            image_id (Optional[str]): Image UUID to fetch directly.
            load_image (bool): Whether to load pixel data for this page.

        Returns:
            Page: Page view created from the underlying Image.
        """
        image = self.get_image(page_number=page_number, image_id=image_id, load_pixels=load_image)
        return Page.from_image(image)

    def get_image_dataflow(self, load_pixels: bool = False) -> DataFlow:
        """
        Return a DataFlow that yields Image objects for all pages.

        This constructs a DataFromList over page indices and maps each index to the
        corresponding Image via `get_image`.

        Args:
            load_pixels (bool): Whether returned Image objects should include pixel data.

        Returns:
            DataFlow: DataFlow producing Image instances for each page.

        """

        @curry
        def _fetch_image(page_number: int, load_pixels: bool) -> Image:
            return self.get_image(page_number=page_number, load_pixels=load_pixels)

        df = DataFromList(lst=list(range(1, self.number_of_pages + 1)), shuffle=False)
        return MapData(df, _fetch_image(load_pixels=load_pixels))

    def set_image(self, image: Image, page_number: int) -> None:
        """
        Store a processed `Image` for a page and update the corresponding `PageReference.image_id`.
        """
        maybe_reference = self._page_references.get(page_number)
        if maybe_reference:
            if (
                maybe_reference.image_id != image.image_id
                or maybe_reference.page_number != image.page_number
                or maybe_reference.source_path != image.location
            ):
                self._page_references[image.page_number] = PageReference(
                    source_path=image.location, page_number=image.page_number, image_id=image.image_id
                )
        else:
            self._page_references[page_number] = PageReference(
                image_id=image.image_id, page_number=page_number, source_path=image.location
            )
        self._images[image.image_id] = image

    def get_annotation(
        self,
        image_id: str,
        category_names: Optional[Union[str, ObjectTypes, Sequence[Union[str, ObjectTypes]]]] = None,
        annotation_ids: Optional[Union[str, Sequence[str]]] = None,
        service_ids: Optional[Union[str, Sequence[str]]] = None,
        model_id: Optional[Union[str, Sequence[str]]] = None,
        ignore_inactive: bool = True,
    ) -> list[ImageAnnotationBaseView]:
        """
        Retrieve annotations from a specific image by various filters.

        Delegates to Page.get_annotation after wrapping the stored Image into a Page.

        Args:
            image_id: UUID of the image to query.
            category_names: Filter by category names or types.
            annotation_ids: Filter by annotation UUID(s).
            service_ids: Filter by service id(s).
            model_id: Filter by model id(s).
            ignore_inactive: If True, exclude inactive annotations.

        Returns:
            list[ImageAnnotationBaseView]: List of matching annotation views.
        """
        img = self._images[image_id]
        page = Page.from_image(img)
        return page.get_annotation(
            category_names=category_names,
            annotation_ids=annotation_ids,
            service_ids=service_ids,
            model_id=model_id,
            ignore_inactive=ignore_inactive,
        )

    def __repr__(self) -> str:
        return (
            f"Document(file_name={self.file_name}, "
            f"file_type={self.file_type.value if self.file_type else ''}, "
            f"pages={self.number_of_pages},"
            f"location={self.location}, "
            f"document_id={self.document_id}) "
        )

    def remove_page(self, page_number: int) -> None:
        """
        Unload a page from memory.

        Useful for memory management when processing large documents.

        Args:
            page_number: 1-indexed page number
        """
        if page_number in self._page_references:
            image_id = self._page_references[page_number].image_id
            del self._images[image_id]  # type: ignore
            del self._page_references[page_number]

    def unload_all_pages(self) -> None:
        """Unload all pages from memory."""
        self._images.clear()
        self._page_references.clear()

    def as_dict(self, compact: bool = False) -> dict[str, Any]:
        """
        Return document metadata as dict.

        Args:
            compact: If `True`, images and annotations are returned in their compact representation, see
                     `Image.as_dict`. `from_dict` gives back the same document.

        Returns:
            A `dict` with the same shape as expected by `from_dict`.
        """
        result = {
            "file_name": self.file_name,
            "location": os.fspath(self.location) if self.location is not None else None,
            "file_type": self.file_type,
            "external_id": self.external_id,
            "document_id": self.document_id,
            "compute_metadata": self.compute_metadata,
            "pipeline_jobs": {k: asdict(v) for k, v in self.pipeline_jobs.items()},
            "_summary": self._summary.as_dict(compact=compact) if self._summary is not None else None,
            "_images": {key: val.as_dict(compact=compact) for key, val in self._images.items()},
            "_page_references": {key: asdict(value) for key, value in self._page_references.items()},
        }
        persisted_extras = self._extras.as_dict()
        if persisted_extras["_schema"]:
            result["_extras"] = persisted_extras
        return result

    def as_json(self, compact: bool = False) -> str:
        """
        Return document metadata as JSON string.

        Args:
            compact: If `True`, returns the compact representation (see `as_dict`) without indentation.

        Returns:
            A JSON string.
        """
        if compact:
            return json.dumps(self.as_dict(compact=True), separators=(",", ":"), default=str)
        return json.dumps(self.as_dict(), indent=4, default=str)

    def __str__(self) -> str:
        return repr(self)

    def __len__(self) -> int:
        return self.number_of_pages

    def __iter__(self) -> Iterator[Page]:
        """Iterate pages in order, yielding Page objects for page numbers 1..N."""
        for page_number in range(1, self.number_of_pages + 1):
            yield self.get_page(page_number)

    def __getitem__(self, index: int) -> Page:
        """Get page by 1-based page number (first page = 1)."""
        return self.get_page(index)

    def save(
        self,
        image_to_json: bool = True,
        image_to_dir: bool = False,
        highest_hierarchy_only: bool = False,
        path: Optional[PathLikeOrStr] = None,
        dry: bool = False,
        extra_file: bool = False,
        compact: bool = False,
    ) -> Optional[Union[dict[str, Any], str]]:
        """
        Save the document instance to a JSON file (or return a dict when `dry=True`).

        Args:
            image_to_json: If `True` keeps image payloads when present; if `False` strips `_image` keys recursively.
            image_to_dir: If True, export pixel payloads as image files in a directory.
            highest_hierarchy_only: If `True` removes heavier/low level image data more aggressively.
            path: Path to save the `.json` file to. If `None`, uses `self.location`.
                  If a directory is provided, saves as `<dir>/<document_id>.json`.
            dry: If `True`, do not write files; return the export dict.
            extra_file: If `True`, annotations flagged via ``image.extras.extra_file`` (a
                ``list[str]`` of annotation ids) are popped from each image and from the document
                summary, then written to a sidecar file named
                ``<path_without_.json>_extra.json``.  The main JSON will not contain those
                annotations.  When ``dry=True`` this step is skipped entirely.
            compact: If `True` the compact representation (see `as_dict`) is exported and the file is written
                without indentation. This reduces the size of the file considerably. `from_json` gives back
                the same document.

        Returns:
            A dict if `dry=True`, otherwise the JSON file path as string.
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

        if image_to_dir:
            image_to_json = False

        if image_to_dir:
            loc = Path(self.location) if self.location else Path()
            base_dir = loc if loc.is_dir() else loc.parent
            export_dir = base_dir / self.document_id
            mkdir_p(export_dir)

            for img in self._images.values():
                pixel_values = getattr(img, "image", None)
                if pixel_values is None:
                    continue
                png_path = export_dir / f"{img.image_id}.png"
                viz_handler.write_image(path=png_path, image=pixel_values)

        if path is None:
            path = Path(self.location)
        path = Path(path)

        if path.is_dir():
            path = path / self.document_id

        suffix = path.suffix
        if suffix:
            path_json = os.fspath(path).replace(suffix, ".json")
        else:
            path_json = os.fspath(path) + ".json"

        if extra_file and not dry:
            all_ann_ids: list[str] = list(getattr(self._extras, "extra_file", None) or [])
            for image in self._images.values():
                all_ann_ids.extend(getattr(image.extras, "extra_file", None) or [])

            if all_ann_ids:
                all_export = self.export_annotations(all_ann_ids)
                all_exports = [
                    {
                        "annotation_id": ann_id,
                        "annotation_maps": [ann_map.as_dict() for ann_map in ann_maps],
                        "annotation": ann.as_dict(),
                    }
                    for ann_id, (ann_maps, ann) in all_export.items()
                ]
                extra_path = path_json.replace(".json", "_extra.json")
                with open(extra_path, "w", encoding="UTF-8") as extra_file_handle:
                    json.dump(all_exports, extra_file_handle, indent=2)

        for img in self._images.values():
            if highest_hierarchy_only:
                img.remove_image_from_lower_hierarchy()
            else:
                img.remove_image_from_lower_hierarchy(pixel_values_only=True)

        export_dict = self.as_dict(compact=compact)
        if "location" in export_dict and export_dict["location"] is not None:
            export_dict["location"] = os.fspath(export_dict["location"])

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

    @classmethod
    def from_dict(cls, inputs: dict[str, Any]) -> Document:
        """
        Create a ``Document`` instance from a dict that has the same shape as
        ``as_dict()`` / ``from_json()``.

        The dict is **not** mutated.  Private fields (``_summary``,
        ``_images``, ``_page_references``) and composite fields
        (``pipeline_jobs``) that are not constructor parameters are extracted
        and restored after construction.

        Args:
            inputs: Dict with the same keys as produced by :meth:`as_dict`.

        Returns:
            Document: Fully restored ``Document`` instance.
        """
        raw: dict[str, Any] = dict(inputs)  # shallow copy – do not mutate caller's dict

        summary_raw = raw.pop("_summary", None)
        images_raw = raw.pop("_images", None)
        page_refs_raw = raw.pop("_page_references", None)
        pipeline_jobs = raw.pop("pipeline_jobs", {})

        raw.pop("_processing_state", None)
        extras_raw = raw.pop("_extras", None)

        if "document_type" in raw:
            raw["file_type"] = raw.pop("document_type")

        raw["compute_metadata"] = False

        doc = cls(**raw)

        if isinstance(extras_raw, dict):
            doc._extras = Extras.from_dict(extras_raw)

        if pipeline_jobs:
            doc.pipeline_jobs = {
                key: (
                    val
                    if isinstance(val, PipelineJobs)
                    else PipelineJobs(**{k: v for k, v in val.items() if k != "session_id"})
                )
                for key, val in pipeline_jobs.items()
            }

        if doc.location:
            doc.location = Path(doc.location)

        if summary_raw is not None:
            doc._summary = (
                summary_raw
                if isinstance(summary_raw, CategoryAnnotation)
                else CategoryAnnotation.from_dict(**summary_raw)
            )

        if images_raw is not None:
            restored_images: dict[str, Image] = {}
            for image_id, img in images_raw.items():
                if isinstance(img, Image):
                    restored_images[image_id] = img
                else:
                    restored_images[image_id] = Image(**img)
                    if img.get("_image"):
                        restored_images[image_id].image = img["_image"]
            doc._images = restored_images

        if page_refs_raw is not None:
            restored_refs: dict[int, PageReference] = {}
            for page_number, v in page_refs_raw.items():
                restored_refs[int(page_number)] = v if isinstance(v, PageReference) else PageReference(**v)
            doc._page_references = restored_refs

        return doc

    @classmethod
    def from_json(cls, file_path: PathLikeOrStr, extra_file: bool = False) -> Document:
        """
        Create `Document` instance from `.json` file.

        Restores private attrs (e.g. `_images`, `_page_references`, `_summary`, `_processing_state`)
        that are not populated automatically by the dataclass constructor from input data.

        Args:
            file_path: Path to the `.json` file produced by :meth:`save`.
            extra_file: If `True`, also loads the sidecar ``_extra.json`` file (expected in the same
                directory) and dumps each annotation back into its original location using the
                accompanying `AnnotationMap`.

        Returns:
            Document: Fully restored ``Document`` instance.
        """
        with open(file_path, "r", encoding="UTF-8") as f:
            raw: dict[str, Any] = json.load(f)

        doc = cls.from_dict(raw)

        if extra_file:
            extra_path = os.fspath(file_path).replace(".json", "_extra.json")
            with open(extra_path, "r", encoding="UTF-8") as ef:
                extra_data: list[dict[str, Any]] = json.load(ef)

            for ann_data in extra_data:
                ann_maps = [AnnotationMap.from_dict(**map_dict) for map_dict in ann_data["annotation_maps"]]
                ann = CategoryAnnotation.from_dict(**ann_data["annotation"])
                if ann.active:
                    for ann_map in ann_maps:
                        if (
                            ann_map.sub_category_key is not None
                            or ann_map.summary_key is not None
                            or ann_map.doc_summary_key is not None
                        ):
                            doc._dump_by_annotation_map(ann_map, ann)

        return doc

    def viz_entities(  # type
        self,
        scaled_width: int = 900,
        show_tables: bool = True,
        show_layouts: bool = True,
        show_figures: bool = False,
        show_residual_layouts: bool = False,
        show_cells: bool = True,
        show_table_structure: bool = True,
    ) -> None:
        """
        Visualize all annotations the structured output of this document refers to on their corresponding pages.

        Args:
            scaled_width: Width to scale visualization to.
            show_tables: Whether to show detected tables.
            show_layouts: Whether to show detected page layouts.
            show_figures: Whether to show figures.
            show_residual_layouts: Whether to show residual layout annotations.
            show_cells: Whether to show table cell boxes.
            show_table_structure: Whether to visualize inferred table structure.

        """
        if SummaryKey.STRUCTURED_OUTPUT not in self.summary.sub_categories:
            return
        # the labels and the pages are taken from the references, which only the stored payload has
        container = self.summary.get_sub_category(SummaryKey.STRUCTURED_OUTPUT)
        entities = from_json_compatible(container.value)  # type: ignore

        ann_id_to_label = build_viz_labels_from_nested_entities(entities)

        image_to_ann_ids: defaultdict[str, list[str]] = defaultdict(list)

        _collect_annotation_ids_by_image(entities, image_to_ann_ids)

        for image_id, ann_ids in image_to_ann_ids.items():
            seen: set[str] = set()
            ann_ids_unique = [a for a in ann_ids if not (a in seen or seen.add(a))]  # type:ignore

            page = self.get_page(image_id=image_id, load_image=True)

            page_labels = {ann_id: ann_id_to_label[ann_id] for ann_id in ann_ids_unique if ann_id in ann_id_to_label}

            page.viz(
                show_tables=show_tables,
                show_layouts=show_layouts,
                show_figures=show_figures,
                show_residual_layouts=show_residual_layouts,
                show_cells=show_cells,
                show_table_structure=show_table_structure,
                interactive=True,
                scaled_width=scaled_width,
                annotation_id_labels=page_labels,
                annotation_ids=ann_ids_unique,
            )

    def get_annotation_id_to_annotation_maps(self) -> defaultdict[str, list[AnnotationMap]]:
        """
        Build a mapping from annotation IDs to lists of AnnotationMap entries for the whole document.

        Iterates over every stored image and collects each image's own mapping (enriching every
        AnnotationMap with the owning image's ``image_id`` so callers can route pops/dumps back
        to the right image).  Document-level summary sub-categories are appended afterwards with
        ``image_id=None`` and an empty ``image_annotation_id``.

        Returns:
            defaultdict[str, list[AnnotationMap]]: Mapping from annotation UUID to the list of
            AnnotationMap descriptors that reference it.
        """
        all_ann_id_dict: defaultdict[str, list[AnnotationMap]] = defaultdict(list)

        for image in self._images.values():
            for ann_id, maps in image.get_annotation_id_to_annotation_maps().items():
                for ann_map in maps:
                    enriched = AnnotationMap(
                        image_annotation_id=ann_map.image_annotation_id,
                        sub_category_key=ann_map.sub_category_key,
                        relationship_key=ann_map.relationship_key,
                        summary_key=ann_map.summary_key,
                        image_id=image.image_id,
                    )
                    all_ann_id_dict[ann_id].append(enriched)

        if self._summary is not None:
            for summary_cat_key in self.summary.sub_categories:
                summary_cat = self.summary.get_sub_category(summary_cat_key)
                all_ann_id_dict[summary_cat.annotation_id].append(AnnotationMap(doc_summary_key=summary_cat_key))

        return all_ann_id_dict

    def _pop_by_annotation_id(
        self, annotation_id: str, location_dict: AnnotationMap
    ) -> Union[ImageAnnotation, CategoryAnnotation, None]:
        """
        Remove and return the annotation described by ``location_dict``.

        Routes to the owning ``Image._pop_by_annotation_id`` when ``location_dict.image_id``
        is set; otherwise operates on the document-level summary.

        Args:
            annotation_id: UUID of the annotation to remove.
            location_dict: AnnotationMap that carries the full location context, including
                ``image_id`` for image-level annotations.

        Returns:
            The removed ``Annotation``, or ``None`` if nothing matched.
        """
        if location_dict.image_id is not None:
            return self._images[location_dict.image_id]._pop_by_annotation_id(annotation_id, location_dict)

        summary_key = location_dict.doc_summary_key
        if summary_key is not None:
            return self.summary.pop_sub_category(summary_key)

        return None

    def _dump_by_annotation_map(self, ann_map: AnnotationMap, ann: CategoryAnnotation) -> None:
        """
        Dump ``ann`` back to the location described by ``ann_map``.

        Inverse of ``_pop_by_annotation_id``: routes to the owning image when
        ``ann_map.image_id`` is set, and falls back to the document-level summary.

        Args:
            ann_map: AnnotationMap produced by ``export_annotations`` / ``as_dict``.
            ann: The ``CategoryAnnotation`` to dump back.
        """
        if ann_map.image_id is not None:
            image = self._images[ann_map.image_id]
            if ann_map.sub_category_key is not None:
                parent = image.get_annotation(annotation_ids=ann_map.image_annotation_id)[0]
                parent.dump_sub_category(ann_map.sub_category_key, ann)
            elif ann_map.summary_key is not None:
                if ann_map.image_annotation_id:
                    parent = image.get_annotation(annotation_ids=ann_map.image_annotation_id)[0]
                    if parent.image is not None:
                        parent.image.summary.dump_sub_category(ann_map.summary_key, ann)
                else:
                    image.summary.dump_sub_category(ann_map.summary_key, ann)
        elif ann_map.doc_summary_key is not None:
            self.summary.dump_sub_category(ann_map.doc_summary_key, ann)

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


@curry
def re_assign_document_summary_cat_ids(
    document: Document,
    summary_key_to_categories: Mapping[TypeOrStr, Mapping[TypeOrStr, int]],
) -> Document:
    """
    Re-assign `category_id`s of the sub categories of `Document.summary`.

    `mapper.cats.re_assign_cat_ids` covers the summary of an `Image`, but it cannot be used on a
    `Document`: it calls `get_annotation` without an `image_id` and `remove`, neither of which a
    `Document` provides. This mapper closes that gap and does nothing else.

    Example:
        ```python
        document = re_assign_document_summary_cat_ids(
            {DocumentKey.DOCUMENT_TYPE: {DocumentType.INVOICE: 1, DocumentType.BANK_STATEMENT: 2}}
        )(document)
        ```

    Args:
        document: Document datapoint
        summary_key_to_categories: A dict mapping a summary sub category key to a dict of category
                                   names and their ids. Sub category keys that are not dumped to the
                                   summary are skipped, unknown category names will be assigned
                                   `DEFAULT_CATEGORY_ID`.

    Returns:
        The same document instance with updated summary `category_id`s.
    """
    for summary_key, name_to_id in summary_key_to_categories.items():
        key = get_type(summary_key)
        if key not in document.summary.sub_categories:
            continue
        sub_category = document.summary.get_sub_category(key)
        sub_category.category_id = name_to_id.get(get_type(sub_category.category_name), DEFAULT_CATEGORY_ID)
    return document
