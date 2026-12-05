# -*- coding: utf-8 -*-
# File: anngen.py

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
Datapoint manager
"""

from abc import ABC, abstractmethod
from dataclasses import asdict
from typing import Any, Optional, Sequence, Union

import numpy as np

from dd_core.datapoint.annotation import (
    DEFAULT_CATEGORY_ID,
    CategoryAnnotation,
    ContainerAnnotation,
    ImageAnnotation,
    ReferencePayload,
)
from dd_core.datapoint.box import BoundingBox, local_to_global_coords, rescale_coords
from dd_core.datapoint.image import Image
from dd_core.mapper.maputils import MappingContextManager
from dd_core.utils.logger import LoggingRecord, logger
from dd_core.utils.object_types import ObjectTypes, RelationshipKey

from ..extern.base import DetectionResult


class DataPointCacheStore(ABC):
    """
    Abstract interface for a datapoint cache store.

    Implementations are expected to provide a mechanism to persist and retrieve recently
    used image datapoints (pages) for a given document. This is used by the
    :class:`DatapointManager` to keep a bounded FIFO cache of previously seen
    datapoints.
    """

    def __init__(self, max_pages: int) -> None:
        self.max_pages = max_pages

    @abstractmethod
    def put_datapoint(self, document_id: str, page_number: int, image: Image, job_id: str | None = None) -> None:
        """
        Persist a datapoint (image) for a specific document and page number.

        Args:
            document_id (str): The identifier of the document the image belongs to.
            page_number (int): The 0-based page number inside the document.
            image (Image): The image object to store (may be serialized by the store).
            job_id (str | None): Optional job identifier to distinguish between different processing runs.
                If None, caching key remains unchanged (backward compatible).

        Returns:
            None
        """

    @abstractmethod
    def get_datapoints(self, document_id: str, last_d: int, job_id: str | None = None) -> tuple[Image, ...]:
        """
        Retrieve up to `last_d` most recently stored datapoints for the given document.

        Args:
            document_id (str): The identifier of the document to retrieve datapoints for.
            last_d (int): Maximum number of most recent datapoints to return. Must be >= 0.
            job_id (str | None): Optional job identifier to retrieve datapoints from a specific processing run.
                If None, retrieves datapoints for the document without job distinction (backward compatible).

        Returns:
            tuple[Image, ...]: A tuple of reconstructed :class:`Image` objects ordered from
                newest to oldest (or an empty tuple if none exist).
        """


def _set_image_keys_to_none(d: Any) -> None:
    if isinstance(d, dict):
        for key, value in d.items():
            if key == "_image":
                d[key] = None
            else:
                _set_image_keys_to_none(value)
    elif isinstance(d, list):
        for item in d:
            _set_image_keys_to_none(item)


def image_to_cache_dict(image: Image) -> dict[str, Any]:
    """
    Converting image to dict, by adding extras and removing higher hierarchies

    Args:
        image (Image): The image object to serialize and store.
    """
    image.remove_image_from_lower_hierarchy()
    export_dict = image.as_dict(add_extras=True)
    _set_image_keys_to_none(export_dict)
    return export_dict


class LocalDataPointCacheStore(DataPointCacheStore):
    """
    In-memory implementation of :class:`DataPointCacheStore`.

    This simple store keeps a small per-document mapping of page-number -> serialized image
    dictionaries and enforces a FIFO eviction policy based on ``max_pages``.

    Args:
        max_pages (int): Maximum number of pages to keep per document. If <= 0 caching
            is effectively disabled. Defaults to 3.
    """

    def __init__(self, max_pages: int = 3) -> None:
        """
        Initialize the in-memory cache store.

        Args:
            max_pages (int): Maximum number of pages to keep per document.
        """

        self._pages: dict[str, dict[int, dict[str, Any]]] = {}
        super().__init__(max_pages)

    def _get_cache_key(self, document_id: str, job_id: str | None) -> str:
        """
        Generate cache key, distinguishing by job_id if present.

        Args:
            document_id (str): The document identifier.
            job_id (str | None): Optional job identifier.

        Returns:
            str: Cache key. If job_id is None, returns document_id unchanged.
                 If job_id is provided, returns "document_id::job_id".
        """
        if job_id is None:
            return document_id
        return f"{document_id}::{job_id}"

    def put_datapoint(self, document_id: str, page_number: int, image: Image, job_id: str | None = None) -> None:
        """
        Store a serialized version of ``image`` for ``document_id`` at ``page_number``.

        If the number of stored pages for the document exceeds ``self._max_pages`` an eviction
        of the oldest pages (lowest page numbers) will be performed.

        Args:
            document_id (str): Document identifier the image belongs to.
            page_number (int): 0-based page number of the image.
            image (Image): The Image object to serialize and store.
            job_id (str | None): Optional job identifier to distinguish between different processing runs.
        """
        cache_key = self._get_cache_key(document_id, job_id)
        pages = self._pages.get(cache_key)
        if pages is None:
            pages = {}
            self._pages[cache_key] = pages
        pages[page_number] = image_to_cache_dict(image)
        if self.max_pages > 0 and len(pages) > self.max_pages:
            for k in sorted(pages.keys())[: -self.max_pages]:
                pages.pop(k, None)

    def get_datapoints(self, document_id: str, last_d: int, job_id: str | None = None) -> tuple[Image, ...]:
        """
        Retrieve up to ``last_d`` most recent datapoints for a document.

        Args:
            document_id (str): Document identifier to retrieve pages for.
            last_d (int): Maximum number of pages to return. If <= 0, an empty tuple is returned.
            job_id (str | None): Optional job identifier to retrieve datapoints from a specific processing run.

        Returns:
            tuple[Image, ...]: Tuple of :class:`Image` instances reconstructed from the stored
                serialized dicts ordered from newest -> oldest.
        """
        if last_d <= 0:
            return ()
        cache_key = self._get_cache_key(document_id, job_id)
        pages = self._pages.get(cache_key) or {}
        keys = sorted(pages.keys(), reverse=True)[:last_d]
        return tuple(Image(**pages[k]) for k in keys)


class DatapointManager:
    """
    This class provides an API for manipulating image datapoints. This includes the creation and storage of
    annotations in the cache of the image as well as in the annotations themselves.

    When the image is transferred, the annotations are stored in a cache dictionary so that access via the annotation ID
    can be performed efficiently.

    Datapoint caching (FIFO):
        The manager can keep a bounded FIFO cache of previously assigned datapoints. The cache is controlled by
        `num_cached_datapoints`:
        - If `num_cached_datapoints` is 0, caching is disabled.
        - If `num_cached_datapoints` is > 0, whenever a new datapoint is assigned via the `datapoint` setter, the
          previously set datapoint (if any) is appended to an internal FIFO cache.
        - If the cache grows beyond `num_cached_datapoints`, the oldest cached datapoints are evicted first (FIFO).

        When `remove_pixel_values_from_cache` is True, an `Image` being added to the cache is light-weighted to reduce
        memory usage by calling:
        - `image.clear_image()`
        - `image.remove_image_from_lower_hierarchy(pixel_values_only=True)`

    Async concurrency:
        When `enable_async_handle=True`, the manager maintains a registry of active datapoints
        (`_datapoint_handle`, `_cache_anns_handle`) keyed by `(job_id, page_number)`. This makes it safe to use a
        single component instance across concurrent async calls: across different jobs as well as across the pages
        of one job.

        Use `set_datapoint(dp, job_id)` / `get_datapoint(job_id, page_number)` /
        `release_datapoint(job_id, page_number)` for the async path. `set_datapoint` takes the page from
        `dp.page_number`. Pass `job_id` and `page_number` to all annotation methods that accept them to route to the
        correct slot: an annotation method that gets `job_id` without `page_number` raises a `ValueError`. Pages
        processed concurrently need distinct `page_number`s.

        When `enable_async_handle=False` (default), all behavior is identical to the original implementation.

    The manager is part of each `PipelineComponent`.
    """

    def __init__(
        self,
        service_id: str,
        model_id: Optional[str] = None,
        num_cached_datapoints: int = 0,
        remove_pixel_values_from_cache: bool = True,
        cache_store: DataPointCacheStore | None = None,
        enable_async_handle: bool = False,
    ) -> None:
        self._datapoint: Optional[Image] = None
        self._cache_anns: dict[str, ImageAnnotation] = {}
        self.datapoint_is_passed: bool = False
        self.service_id = service_id
        self.model_id = model_id
        self.enable_async_handle = enable_async_handle

        if num_cached_datapoints < 0:
            raise ValueError("num_cached_datapoints must be >= 0")
        self.remove_pixel_values_from_cache = remove_pixel_values_from_cache

        self._cache_store: DataPointCacheStore = cache_store or LocalDataPointCacheStore(
            max_pages=num_cached_datapoints
        )
        self.num_cached_datapoints = self._cache_store.max_pages

        self._datapoint_handle: dict[tuple[str, int], Image] = {}
        self._cache_anns_handle: dict[tuple[str, int], dict[str, ImageAnnotation]] = {}

    def _async_slot_key(self, job_id: str | None, page_number: int | None) -> tuple[str, int] | None:
        """
        Returns the slot key of the async path, or `None` for the single datapoint path.

        The async path is taken when `enable_async_handle=True` and `job_id` is passed. There, `job_id` and
        `page_number` identify the slot together.

        Raises:
            ValueError: If the async path is taken and `page_number` is None.
        """
        if not self.enable_async_handle or job_id is None:
            return None
        if page_number is None:
            raise ValueError(f"page_number must be passed together with job_id (job_id={job_id})")
        return job_id, page_number

    def set_datapoint(self, dp: Image, job_id: str) -> None:
        """
        Register a datapoint for the given job_id and its page number in the async-safe slot.

        Only used when `enable_async_handle=True`. Must be called before any annotation
        methods are invoked with this job_id and page number. The slot is keyed by `(job_id, dp.page_number)`.
        If the slot already holds a different datapoint, a warning is logged and the slot is overwritten.

        Args:
            dp: The image datapoint to register.
            job_id: Unique identifier for the current processing job.
        """
        key = (job_id, dp.page_number)
        current_dp = self._datapoint_handle.get(key)
        if current_dp is not None and current_dp.image_id != dp.image_id:
            logger.warning(
                LoggingRecord(
                    f"Slot for job_id={job_id}, page_number={dp.page_number} already holds a different datapoint "
                    "and will be overwritten. Pages processed concurrently need distinct page numbers.",
                    {
                        "job_id": job_id,
                        "page_number": dp.page_number,
                        "current_image_id": current_dp.image_id,
                        "new_image_id": dp.image_id,
                    },
                )
            )
        self._datapoint_handle[key] = dp
        self._cache_anns_handle[key] = {ann.annotation_id: ann for ann in dp.get_annotation()}

    def get_datapoint(self, job_id: str, page_number: int) -> Image:
        """
        Retrieve the datapoint registered for the given job_id and page number.

        Args:
            job_id: Unique identifier for the current processing job.
            page_number: Page number of the datapoint.

        Returns:
            The registered image datapoint.

        Raises:
            ValueError: If no datapoint has been registered for this job_id and page number.
        """
        try:
            return self._datapoint_handle[(job_id, page_number)]
        except KeyError as exc:
            raise ValueError(f"No datapoint passed for job_id={job_id}, page_number={page_number}") from exc

    def release_datapoint(self, job_id: str, page_number: int) -> None:
        """
        Remove the datapoint slot for the given job_id and page number.

        Should be called once the datapoint leaves the component (after `maybe_cache_datapoint`)
        to free memory and avoid stale state.

        Args:
            job_id: Unique identifier for the current processing job.
            page_number: Page number of the datapoint.
        """
        key = (job_id, page_number)
        self._datapoint_handle.pop(key, None)
        self._cache_anns_handle.pop(key, None)

    def _resolve_datapoint(self, job_id: str | None, page_number: int | None = None) -> Image:
        key = self._async_slot_key(job_id, page_number)
        if key is None:
            return self.datapoint
        return self.get_datapoint(*key)

    def _resolve_cache_anns(self, job_id: str | None, page_number: int | None = None) -> dict[str, ImageAnnotation]:
        key = self._async_slot_key(job_id, page_number)
        if key is None:
            return self._cache_anns
        return self._cache_anns_handle[key]

    def maybe_cache_datapoint(self, image: Optional[Image], job_id: str | None = None) -> None:
        """
        Cache the given datapoint if caching is enabled.

        This should be called when a datapoint leaves the component to ensure it is cached.

        Args:
            image: The image datapoint to cache, or None to skip caching.
            job_id: Optional job identifier to distinguish caches between different processing runs.
                If None, caching key remains unchanged (backward compatible).
        """
        if image is None:
            return
        if self.num_cached_datapoints <= 0:
            return
        if self.remove_pixel_values_from_cache:
            image.clear_image()
        self._cache_store.put_datapoint(
            document_id=image.document_id,
            page_number=image.page_number,
            image=image,
            job_id=job_id,
        )

    @property
    def datapoint(self) -> Image:
        """
        Gets the datapoint.

        Returns:
            The datapoint.

        Raises:
            ValueError: If no datapoint is passed.
        """
        if self._datapoint is not None:
            return self._datapoint
        raise ValueError("No datapoint passed")

    @datapoint.setter
    def datapoint(self, dp: Image) -> None:
        """
        Sets the datapoint.

        Args:
            dp: The datapoint to set.
        """
        self._datapoint = dp
        self._cache_anns = {ann.annotation_id: ann for ann in dp.get_annotation()}
        self.datapoint_is_passed = True

    def set_model_id(self, model_id: str | None) -> None:
        """Re-sets the model_id."""
        self.model_id = model_id

    def assert_datapoint_passed(self, job_id: str | None = None, page_number: int | None = None) -> None:
        """
        Asserts that a datapoint is passed.

        When `enable_async_handle=True` and `job_id` is provided, checks the slot of the job and page number.
        Otherwise falls back to the legacy flag check.

        Args:
            job_id: Optional job identifier used for async routing.
            page_number: Page number of the datapoint. Required for async routing when `job_id` is provided.

        Raises:
            AssertionError: If a datapoint has not been passed to `DatapointManager` before creating annotations.
            ValueError: If `enable_async_handle=True`, `job_id` is provided and `page_number` is None.
        """
        key = self._async_slot_key(job_id, page_number)
        if key is None:
            assert self.datapoint_is_passed, "Pass datapoint to  DatapointManager before creating anns"
        else:
            assert key in self._datapoint_handle, "Pass datapoint to DatapointManager before creating anns"

    def set_image_annotation(
        self,
        detect_result: DetectionResult,
        to_annotation_id: Optional[str] = None,
        to_image: bool = False,
        crop_image: bool = False,
        detect_result_max_width: Optional[float] = None,
        detect_result_max_height: Optional[float] = None,
        job_id: str | None = None,
        page_number: int | None = None,
    ) -> Optional[str]:
        """
        Creates an image annotation from a raw `DetectionResult` dataclass.

        In addition to dumping the annotation to the `ImageAnnotation` cache, you can also dump the annotation to the
        `image` of an annotation with a given `annotation_id`. This is useful if you want to send the sub image to a
        subsequent pipeline component.

        It is also possible to generate an `Image` of the given raw annotation and store it in its `image`. The
        resulting image is given as a sub image of `self` defined by its bounding box coordinates. Use `crop_image` to
        explicitly store the sub image as a numpy array.

        Args:
            detect_result: A `DetectionResult`, generally coming from `ObjectDetector`.
            to_annotation_id: Dumps the created image annotation to `image` of the given `annotation_id`. Requires the
                              target annotation to have a non-None image.
            to_image: If True, will populate `image`.
            crop_image: Only makes sense if `to_image` is True and if a numpy array is stored in the original image.
                        Will generate `Image.image`.
            detect_result_max_width: If the detect result has a different scaling scheme from the image it refers to,
                                     pass the max width possible so coordinates can be rescaled.
            detect_result_max_height: If the detect result has a different scaling scheme from the image it refers to,
                                      pass the max height possible so coordinates can be rescaled.
            job_id: Optional job identifier for async routing.
            page_number: Page number of the datapoint. Required for async routing when `job_id` is provided.

        Returns:
            The `annotation_id` of the generated image annotation, or `None` if there was a context error.

        Raises:
            TypeError: If `detect_result.box` is not of type list or `np.ndarray`.
            ValueError: If the parent annotation's image is None or if the annotation's image is None.
        """
        self.assert_datapoint_passed(job_id, page_number)
        if not isinstance(detect_result.box, (list, np.ndarray)):
            raise TypeError(
                f"detect_result.box must be of type list or np.ndarray, but is of type {(type(detect_result.box))}"
            )
        dp = self._resolve_datapoint(job_id, page_number)
        cache_anns = self._resolve_cache_anns(job_id, page_number)
        with MappingContextManager(
            dp_name=dp.file_name, filter_level="annotation", detect_result=asdict(detect_result)
        ) as annotation_context:
            box = BoundingBox(
                ulx=detect_result.box[0],
                uly=detect_result.box[1],
                lrx=detect_result.box[2],
                lry=detect_result.box[3],
                absolute_coords=detect_result.absolute_coords,
            )
            if detect_result_max_width and detect_result_max_height:
                box = rescale_coords(
                    box,
                    detect_result_max_width,
                    detect_result_max_height,
                    dp.width,
                    dp.height,
                )
            ann = ImageAnnotation(
                category_name=detect_result.class_name,
                bounding_box=box,
                category_id=detect_result.class_id if detect_result.class_id is not None else DEFAULT_CATEGORY_ID,
                score=detect_result.score,
                service_id=self.service_id,
                model_id=self.model_id,
            )
            if to_annotation_id is not None:
                parent_ann = cache_anns[to_annotation_id]
                if parent_ann.image is None:
                    raise ValueError("image cannot be None")
                parent_ann.image.dump(ann)
                parent_ann.image.image_ann_to_image(ann.annotation_id)
                ann_global_box = local_to_global_coords(
                    ann.bounding_box.transform(  # type:ignore # pylint: disable=E1101
                        image_width=parent_ann.image.width, image_height=parent_ann.image.height, absolute_coords=True
                    ),
                    parent_ann.get_bounding_box(dp.image_id).transform(
                        image_width=dp.width, image_height=dp.height, absolute_coords=True
                    ),
                )
                if ann.image is None:
                    raise ValueError("image cannot be None")
                ann.image.set_embedding(  # pylint: disable=E1101
                    parent_ann.annotation_id,
                    ann.bounding_box.transform(  # type:ignore # pylint: disable=E1101
                        image_width=parent_ann.image.width, image_height=parent_ann.image.height
                    ),
                )
                ann.image.set_embedding(  # pylint: disable=E1101
                    dp.image_id,
                    ann_global_box.transform(image_width=dp.width, image_height=dp.height),
                )
                parent_ann.dump_relationship(RelationshipKey.CHILD, ann.annotation_id)

            dp.dump(ann)
            cache_anns[ann.annotation_id] = ann

            if to_image and to_annotation_id is None:
                dp.image_ann_to_image(annotation_id=ann.annotation_id, crop_image=crop_image)

        if annotation_context.context_error:
            return None
        return ann.annotation_id

    def set_category_annotation(
        self,
        category_name: ObjectTypes,
        category_id: Optional[int],
        sub_cat_key: ObjectTypes,
        annotation_id: str,
        score: Optional[float] = None,
        job_id: str | None = None,
        page_number: int | None = None,
    ) -> Optional[str]:
        """
        Creates a category annotation and dumps it as a subcategory to an already created annotation.

        Args:
            category_name: The category name.
            category_id: The category id.
            sub_cat_key: The key to dump the created annotation to.
            annotation_id: The id of the parent annotation. Currently, this can only be an image annotation.
            score: The score to add.
            job_id: Optional job identifier for async routing.
            page_number: Page number of the datapoint. Required for async routing when `job_id` is provided.

        Returns:
            The `annotation_id` of the generated category annotation, or `None` if there was a context error.
        """
        self.assert_datapoint_passed(job_id, page_number)
        dp = self._resolve_datapoint(job_id, page_number)
        cache_anns = self._resolve_cache_anns(job_id, page_number)
        with MappingContextManager(
            dp_name=dp.file_name,
            filter_level="annotation",
            category_annotation={
                "category_name": category_name.value,
                "sub_cat_key": sub_cat_key.value,
                "annotation_id": annotation_id,
            },
        ) as annotation_context:
            cat_ann = CategoryAnnotation(
                category_name=category_name,
                category_id=category_id if category_id is not None else DEFAULT_CATEGORY_ID,
                score=score,
                service_id=self.service_id,
                model_id=self.model_id,
            )
            cache_anns[annotation_id].dump_sub_category(sub_cat_key, cat_ann)
        if annotation_context.context_error:
            return None
        return cat_ann.annotation_id

    def set_container_annotation(
        self,
        category_name: ObjectTypes,
        category_id: Optional[int],
        sub_cat_key: ObjectTypes,
        annotation_id: str,
        value: Union[str, list[str], ReferencePayload],
        score: Optional[float] = None,
        job_id: str | None = None,
        page_number: int | None = None,
    ) -> Optional[str]:
        """
        Creates a container annotation and dumps it as a subcategory to an already created annotation.

        Args:
            category_name: The category name.
            category_id: The category id.
            sub_cat_key: The key to dump the created annotation to.
            annotation_id: The id of the parent annotation. Currently, this can only be an image annotation.
            value: The value to store.
            score: The score to add.
            job_id: Optional job identifier for async routing.
            page_number: Page number of the datapoint. Required for async routing when `job_id` is provided.

        Returns:
            The `annotation_id` of the generated container annotation, or None if there was a context error.
        """
        self.assert_datapoint_passed(job_id, page_number)
        dp = self._resolve_datapoint(job_id, page_number)
        cache_anns = self._resolve_cache_anns(job_id, page_number)
        with MappingContextManager(
            dp_name=dp.file_name,
            filter_level="annotation",
            container_annotation={
                "category_name": category_name.value,
                "sub_cat_key": sub_cat_key.value,
                "annotation_id": annotation_id,
                "value": str(value),
            },
        ) as annotation_context:
            cont_ann = ContainerAnnotation(
                category_name=category_name,
                category_id=category_id if category_id is not None else DEFAULT_CATEGORY_ID,
                value=value,
                score=score,
                service_id=self.service_id,
                model_id=self.model_id,
            )
            cache_anns[annotation_id].dump_sub_category(sub_cat_key, cont_ann)
        if annotation_context.context_error:
            return None
        return cont_ann.annotation_id

    def set_relationship_annotation(
        self,
        relationship_name: ObjectTypes,
        target_annotation_id: str,
        annotation_id: str,
        job_id: str | None = None,
        page_number: int | None = None,
    ) -> Optional[str]:
        """
        Creates a relationship annotation and dumps it to the target annotation.

        Args:
            relationship_name: The relationship key.
            target_annotation_id: The `annotation_id` of the parent `ImageAnnotation`.
            annotation_id: The `annotation_id` to dump the relationship to.
            job_id: Optional job identifier for async routing.
            page_number: Page number of the datapoint. Required for async routing when `job_id` is provided.

        Returns:
            The `annotation_id` of the parent `ImageAnnotation` for reference if the dump has been successful, or `None`
            if there was a context error.
        """
        self.assert_datapoint_passed(job_id, page_number)
        dp = self._resolve_datapoint(job_id, page_number)
        cache_anns = self._resolve_cache_anns(job_id, page_number)
        with MappingContextManager(
            dp_name=dp.file_name,
            filter_level="annotation",
            relationship_annotation={
                "relationship_name": relationship_name.value,
                "target_annotation_id": target_annotation_id,
                "annotation_id": annotation_id,
            },
        ) as annotation_context:
            cache_anns[target_annotation_id].dump_relationship(relationship_name, annotation_id)
        if annotation_context.context_error:
            return None
        return target_annotation_id

    def set_summary_annotation(
        self,
        summary_key: ObjectTypes,
        summary_name: ObjectTypes,
        summary_number: Optional[int] = None,
        summary_value: Optional[Union[str, int, float, bool, list[str], dict[str, Any], ReferencePayload]] = None,
        summary_score: Optional[float] = None,
        annotation_id: Optional[str] = None,
        job_id: str | None = None,
        page_number: int | None = None,
    ) -> Optional[str]:
        """
        Creates a subcategory of a summary annotation.

        If a summary of the given `annotation_id` does not exist, it will create a new one.

        Args:
            summary_key: Stores the category annotation as a subcategory.
            summary_name: Creates the summary name as the category name.
            summary_number: Stores the value in `category_id`.
            summary_value: Creates a `ContainerAnnotation` and stores the corresponding value. A
                           `ReferencePayload`, e.g. the structured output of an LLM task, is stored as
                           is and can be resolved later with `Page.resolve_reference_payload`.
            summary_score: Stores the score.
            annotation_id: The id of the parent annotation. Note that the parent annotation must have `image` not None.
            job_id: Optional job identifier for async routing.
            page_number: Page number of the datapoint. Required for async routing when `job_id` is provided.

        Returns:
            The `annotation_id` of the generated category annotation, or None if there was a context error.
        """
        self.assert_datapoint_passed(job_id, page_number)
        cache_anns = self._resolve_cache_anns(job_id, page_number)
        dp = self._resolve_datapoint(job_id, page_number)
        if annotation_id is not None:
            image = cache_anns[annotation_id].image
        else:
            image = dp
        assert image is not None, image

        ann: Union[CategoryAnnotation, ContainerAnnotation]
        with MappingContextManager(
            dp_name=annotation_id,
            filter_level="annotation",
            summary_annotation={
                "summary_key": summary_key.value,
                "summary_name": summary_name.value,
                "summary_value": str(summary_value),
                "annotation_id": annotation_id,
            },
        ) as annotation_context:
            if summary_value is not None:
                ann = ContainerAnnotation(
                    category_name=summary_name,
                    category_id=summary_number if summary_number else DEFAULT_CATEGORY_ID,
                    value=summary_value,
                    score=summary_score,
                    service_id=self.service_id,
                    model_id=self.model_id,
                )
            else:
                ann = CategoryAnnotation(
                    category_name=summary_name,
                    category_id=summary_number if summary_number is not None else DEFAULT_CATEGORY_ID,
                    score=summary_score,
                    service_id=self.service_id,
                    model_id=self.model_id,
                )
            image.summary.dump_sub_category(summary_key, ann, image.image_id)

        if annotation_context.context_error:
            return None
        return ann.annotation_id

    def remove_annotations(
        self, annotation_ids: Sequence[str], job_id: str | None = None, page_number: int | None = None
    ) -> None:
        """
        Removes the annotation by the given `annotation_id`.

        Args:
            annotation_ids: The `annotation_id` to remove.
            job_id: Optional job identifier for async routing.
            page_number: Page number of the datapoint. Required for async routing when `job_id` is provided.
        """
        self.assert_datapoint_passed(job_id, page_number)
        dp = self._resolve_datapoint(job_id, page_number)
        cache_anns = self._resolve_cache_anns(job_id, page_number)
        dp.remove(annotation_ids)
        for ann_id in annotation_ids:
            if ann_id in cache_anns:
                cache_anns.pop(ann_id)

    def deactivate_annotation(
        self, annotation_id: str, job_id: str | None = None, page_number: int | None = None
    ) -> None:
        """
        Deactivates the annotation by the given `annotation_id`.

        Args:
            annotation_id: The `annotation_id` to deactivate.
            job_id: Optional job identifier for async routing.
            page_number: Page number of the datapoint. Required for async routing when `job_id` is provided.
        """
        ann = self._resolve_cache_anns(job_id, page_number)[annotation_id]
        ann.deactivate()

    def get_annotation(
        self, annotation_id: str, job_id: str | None = None, page_number: int | None = None
    ) -> ImageAnnotation:
        """
        Gets a single `ImageAnnotation`.

        Args:
            annotation_id: The `annotation_id` of the annotation to retrieve.
            job_id: Optional job identifier for async routing.
            page_number: Page number of the datapoint. Required for async routing when `job_id` is provided.

        Returns:
            The `ImageAnnotation` corresponding to the given `annotation_id`.
        """
        return self._resolve_cache_anns(job_id, page_number)[annotation_id]

    def get_cached_datapoints(
        self, last_k: int, job_id: str | None = None, page_number: int | None = None
    ) -> tuple[Image, ...]:
        """
        Returns a snapshot of the last `last_k` cached datapoints without removing them.

        Args:
            last_k: Number of most recently cached datapoints to return. Must be >= 0.
            job_id: Optional job identifier to retrieve from the correct cache slot.
            page_number: Page number of the datapoint. Required for async routing when `job_id` is provided.

        Returns:
            A tuple containing up to the last `last_k` cached `Image` objects, ordered from older -> newer.
            If `last_k` exceeds the number of cached datapoints, all cached datapoints are returned.
        """
        if last_k < 0:
            raise ValueError("last_k must be >= 0")
        if last_k == 0:
            return tuple()
        doc_id = self._resolve_datapoint(job_id, page_number).document_id
        return self._cache_store.get_datapoints(document_id=doc_id, last_d=last_k, job_id=job_id)
