# -*- coding: utf-8 -*-
# File: snapshot.py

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
Snapshots of `Image` and `Document` for comparing two instances in every detail.

Different to `as_dict`, a snapshot also contains what is not serialized: the private attributes, the `state_id` of
every image and annotation, and whether an annotation of the image of an `ImageAnnotation` is the very same object
as the annotation of the image it belongs to.
"""

from typing import Any, Mapping, Optional

from dd_core.datapoint.annotation import Annotation
from dd_core.datapoint.convert import convert_np_array_to_b64
from dd_core.datapoint.image import Image
from dd_core.doc import Document

__all__ = ["annotation_snapshot", "image_snapshot", "document_snapshot"]


def annotation_snapshot(annotation: Annotation, owner_annotations: Mapping[str, Annotation]) -> dict[str, Any]:
    """
    Snapshot of an annotation.

    Args:
        annotation: The annotation
        owner_annotations: The annotations of the image the annotation belongs to, by their `annotation_id`

    Returns:
        A dict with all attributes of the annotation, its type and its `state_id`
    """
    snapshot: dict[str, Any] = dict(annotation.as_dict())
    snapshot.pop("image", None)
    snapshot["__type"] = type(annotation).__name__
    snapshot["__state_id"] = annotation.state_id
    image = getattr(annotation, "image", None)
    snapshot["__image"] = None if image is None else image_snapshot(image, owner_annotations)
    return snapshot


def image_snapshot(image: Image, owner_annotations: Optional[Mapping[str, Annotation]] = None) -> dict[str, Any]:
    """
    Snapshot of an image.

    Args:
        image: The image
        owner_annotations: Must only be passed for the image of an `ImageAnnotation`: the annotations of the image
                           the `ImageAnnotation` belongs to, by their `annotation_id`

    Returns:
        A dict with all public and private attributes of the image and its `state_id`
    """
    is_sub_image = owner_annotations is not None
    if owner_annotations is None:
        owner_annotations = {ann.annotation_id: ann for ann in image.annotations}

    annotations: list[dict[str, Any]] = []
    for ann in image.annotations:
        if is_sub_image and owner_annotations.get(ann.annotation_id) is ann:
            annotations.append({"__same_object_as_annotation_of_owner": ann.annotation_id})
        else:
            annotations.append(annotation_snapshot(ann, owner_annotations))

    summary = image._summary
    return {
        "file_name": image.file_name,
        "location": str(image.location),
        "external_id": image.external_id,
        "document_id": image.document_id,
        "page_number": image.page_number,
        "embeddings": [(key, value.as_dict()) for key, value in image.embeddings.items()],
        "annotations": annotations,
        "_bbox": image._bbox.as_dict() if image._bbox is not None else None,
        "_image": convert_np_array_to_b64(image.image) if image.image is not None else None,
        "_image_id": image._image_id,
        "_annotation_ids": list(image._annotation_ids),
        "_summary": None if summary is None else annotation_snapshot(summary, owner_annotations),
        "_extras": image._extras.as_dict(add_extras=True),
        "__state_id": image.state_id,
    }


def document_snapshot(document: Document) -> dict[str, Any]:
    """
    Snapshot of a document.

    Args:
        document: The document

    Returns:
        A dict with the attributes of the document, its summary and a snapshot of every image
    """
    snapshot: dict[str, Any] = {
        key: value for key, value in document.as_dict().items() if key not in ("_images", "_summary")
    }
    summary = document._summary
    snapshot["_summary"] = None if summary is None else annotation_snapshot(summary, {})
    snapshot["_images"] = [(image_id, image_snapshot(image)) for image_id, image in document._images.items()]
    return snapshot
