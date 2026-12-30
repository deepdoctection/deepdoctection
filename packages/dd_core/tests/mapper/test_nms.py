# -*- coding: utf-8 -*-
# File: test_nms.py

# Copyright 2025 Dr. Janis Meyer. All rights reserved.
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
Unit tests for verifying the functionality of non-maximum suppression (NMS) operations in the context of
PyTorch-enabled environments.

This module contains test cases to validate the correct behavior of batched NMS and image annotation filtering
provided by the `dd_core.mapper` library. Tests are dynamically skipped if PyTorch is not installed in the
environment.

"""

import pytest

from dd_core.datapoint.annotation import ImageAnnotation
from dd_core.datapoint.box import BoundingBox
from dd_core.mapper import nms, pt_nms_image_annotations
from dd_core.utils.file_utils import pytorch_available

if pytorch_available():
    import torch


@pytest.mark.skipif(not pytorch_available(), reason="torch is not installed")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_batched_nms_uses_box_ops(dtype: str) -> None:
    """Test that batched NMS uses the box ops implementation."""

    boxes = torch.tensor(  # pylint: disable=E0606
        [
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 1.0, 11.0, 11.0],
            [20.0, 20.0, 30.0, 30.0],
        ],
        dtype=getattr(torch, dtype),
    )
    scores = torch.tensor([0.9, 0.8, 0.75], dtype=boxes.dtype)
    idxs = torch.tensor([0, 0, 1], dtype=torch.int64)
    threshold = 0.5
    expected = nms.box_ops.batched_nms(boxes.float(), scores.float(), idxs, threshold)
    kept = nms.batched_nms(boxes, scores, idxs, threshold)
    assert torch.equal(kept, expected)


@pytest.mark.skipif(not pytorch_available(), reason="torch is not installed")
def test_pt_nms_image_annotations_returns_expected_subset(annotations) -> None:  # type: ignore
    """Test that pt_nms_image_annotations returns the expected subset of annotations."""
    dp_image = annotations(True, True)
    anns = dp_image.get_annotation()
    output = pt_nms_image_annotations(anns, threshold=0.01)
    assert "51fca38d-b181-3ea2-9c97-7e265febcc86" not in output


@pytest.mark.skipif(not pytorch_available(), reason="torch is not installed")
def test_pt_nms_image_annotations_returns_expected_subset_with_prio(annotations) -> None:  # type: ignore
    """Test that pt_nms_image_annotations returns the expected subset of annotations with prio."""
    dp_image = annotations(True, True)
    anns = dp_image.get_annotation()
    output = pt_nms_image_annotations(anns, threshold=0.01, prio="title")
    assert "773eb5ea-1757-3f18-88f3-fdffebe771cc" not in output


def _annotation(external_id: str, box: tuple[float, float, float, float] = None, score: float = None):  # type: ignore
    """An `ImageAnnotation` with a fixed id, optionally without a bounding box."""
    return ImageAnnotation(
        external_id=external_id,
        category_name="word",
        category_id=1,
        score=score,
        bounding_box=(
            BoundingBox(absolute_coords=True, ulx=box[0], uly=box[1], lrx=box[2], lry=box[3])
            if box is not None
            else None
        ),
    )


@pytest.mark.skipif(not pytorch_available(), reason="torch is not installed")
def test_pt_nms_image_annotations_keeps_an_annotation_without_a_bounding_box() -> None:
    """An annotation with no bounding box has no geometry to suppress or be suppressed by."""
    no_box = _annotation("no-box", score=0.95)
    keep = _annotation("keep", (0.0, 0.0, 10.0, 10.0), 0.9)
    suppressed = _annotation("suppressed", (1.0, 1.0, 11.0, 11.0), 0.8)
    disjoint = _annotation("disjoint", (50.0, 50.0, 60.0, 60.0), 0.7)

    output = pt_nms_image_annotations([no_box, keep, suppressed, disjoint], threshold=0.5)

    assert set(output) == {no_box.annotation_id, keep.annotation_id, disjoint.annotation_id}
    assert suppressed.annotation_id not in output


@pytest.mark.skipif(not pytorch_available(), reason="torch is not installed")
def test_pt_nms_image_annotations_with_every_box_missing() -> None:
    """With nothing to compare, every annotation survives."""
    anns = [_annotation("first", score=0.9), _annotation("second", score=0.8)]

    output = pt_nms_image_annotations(anns, threshold=0.5)

    assert set(output) == {ann.annotation_id for ann in anns}


@pytest.mark.skipif(not pytorch_available(), reason="torch is not installed")
def test_pt_nms_image_annotations_keeps_a_box_less_annotation_that_has_no_score() -> None:
    """A score is only needed for an annotation that takes part in the suppression."""
    no_box = _annotation("no-box")
    keep = _annotation("keep", (0.0, 0.0, 10.0, 10.0), 0.9)

    output = pt_nms_image_annotations([no_box, keep], threshold=0.5)

    assert set(output) == {no_box.annotation_id, keep.annotation_id}
