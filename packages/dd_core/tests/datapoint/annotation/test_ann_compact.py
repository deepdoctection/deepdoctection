# -*- coding: utf-8 -*-
# File: test_ann_compact.py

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
Testing the compact dict of annotations (as_dict(compact=True)) and loading it again
"""

import json
from typing import Any

from dd_core.datapoint import BoundingBox, Image, ImageAnnotation
from dd_core.datapoint.annotation import AnnotationRef, CategoryAnnotation, ContainerAnnotation, ReferencePayload
from dd_core.utils.identifier import get_uuid

from ...conftest import ObjectTestType  # pylint: disable=E0611


class TestAnnotationCompact:
    """Test the compact dict of annotations"""

    @staticmethod
    def test_compact_omits_attributes_with_default_values() -> None:
        """Only attributes that differ from their default and the annotation id are written"""
        ann = CategoryAnnotation(category_name=ObjectTestType.TEST_CAT_1, external_id="ext")
        ann.external_id = None

        assert ann.as_dict(compact=True) == {
            "category_name": ObjectTestType.TEST_CAT_1,
            "_annotation_id": ann.annotation_id,
        }

    @staticmethod
    def test_compact_keeps_attributes_that_are_set() -> None:
        """Attributes that are set are written, on every level"""
        ann = CategoryAnnotation(
            category_name=ObjectTestType.TEST_CAT_1, category_id=3, score=0.5, service_id="service", external_id="ext"
        )
        ann.dump_sub_category(
            ObjectTestType.SUB_CAT_1, CategoryAnnotation(category_name=ObjectTestType.SUB_CAT_1), ann.annotation_id
        )
        ann.deactivate()

        result = ann.as_dict(compact=True)

        assert result["active"] is False
        assert result["category_id"] == 3
        assert result["score"] == 0.5
        assert result["service_id"] == "service"
        assert result["external_id"] == "ext"
        assert "model_id" not in result
        assert "relationships" not in result
        assert set(result["sub_categories"][ObjectTestType.SUB_CAT_1]) == {"category_name", "_annotation_id"}

    @staticmethod
    def test_default_dict_is_not_changed_by_the_compact_option() -> None:
        """as_dict() still returns all attributes"""
        ann = CategoryAnnotation(category_name=ObjectTestType.TEST_CAT_1, external_id="ext")

        result = ann.as_dict()

        assert result == ann.as_dict(compact=False)
        assert set(result) == {
            "active",
            "external_id",
            "service_id",
            "model_id",
            "category_name",
            "category_id",
            "score",
            "sub_categories",
            "relationships",
            "_annotation_id",
        }

    @staticmethod
    def test_annotation_is_restored_from_the_compact_dict() -> None:
        """from_dict restores what has been left out"""
        ann = CategoryAnnotation(category_name=ObjectTestType.TEST_CAT_1, category_id=2, external_id="ext")
        ann.dump_sub_category(
            ObjectTestType.SUB_CAT_1,
            ContainerAnnotation(category_name=ObjectTestType.SUB_CAT_1, value="text"),
            ann.annotation_id,
        )
        ann.dump_relationship(ObjectTestType.RELATIONSHIP_1, get_uuid("a"))

        restored = CategoryAnnotation.from_dict(**json.loads(json.dumps(ann.as_dict(compact=True))))

        assert restored.as_dict() == ann.as_dict()
        assert restored.state_id == ann.state_id
        assert isinstance(restored.get_sub_category(ObjectTestType.SUB_CAT_1), ContainerAnnotation)

    @staticmethod
    def test_content_of_container_value_is_not_touched() -> None:
        """None and empty containers inside a value are data and must not be removed"""
        value: dict[str, Any] = {"found": "text", "not_found": None, "empty_list": [], "empty_dict": {}}
        ann = ContainerAnnotation(category_name=ObjectTestType.JSON_RAW, value=value, external_id="ext")

        result = ann.as_dict(compact=True)
        restored = ContainerAnnotation.from_dict(**json.loads(json.dumps(result)))

        assert result["value"] == value
        assert restored.value == value
        assert restored.as_dict() == ann.as_dict()

    @staticmethod
    def test_reference_payload_with_document_level_reference_is_restored() -> None:
        """An AnnotationRef without image_id keeps its image_id entry"""
        payload = ReferencePayload(
            content={"field": [AnnotationRef(image_id=None, annotation_id=get_uuid("a"))], "other": None}
        )
        ann = ContainerAnnotation(category_name=ObjectTestType.JSON_RAW, value=payload, external_id="ext")

        result = json.loads(json.dumps(ann.as_dict(compact=True)))
        restored = ContainerAnnotation.from_dict(**result)

        assert result["value"]["content"]["field"][0]["image_id"] is None
        assert restored.value == payload
        assert restored.as_dict() == ann.as_dict()

    @staticmethod
    def test_relationships_keep_their_order_when_loaded() -> None:
        """Duplicates are removed, the order of the ids is kept"""
        ids = [get_uuid(str(number)) for number in range(20)]

        ann = CategoryAnnotation(
            category_name=ObjectTestType.TEST_CAT_1, relationships={ObjectTestType.RELATIONSHIP_1: ids + ids[:3]}
        )

        assert ann.get_relationship(ObjectTestType.RELATIONSHIP_1) == ids

    @staticmethod
    def test_image_of_an_annotation_without_owner_is_written_in_full() -> None:
        """An ImageAnnotation that is serialized on its own cannot derive anything from an owning image"""
        page = Image(file_name="page.png", location="/path/to/page.png")
        page.set_width_height(400, 600)
        ann = ImageAnnotation(
            category_name=ObjectTestType.TEST_CAT_1,
            bounding_box=BoundingBox(ulx=10, uly=10, lrx=110, lry=60, absolute_coords=True),
        )
        page.dump(ann)
        page.image_ann_to_image(ann.annotation_id)

        result = json.loads(json.dumps(ann.as_dict(compact=True)))
        restored = ImageAnnotation.from_dict(**result)

        assert result["image"]["_image_id"] == ann.annotation_id
        assert "width" not in result["image"]
        assert restored.as_dict() == ann.as_dict()
        assert restored.state_id == ann.state_id
