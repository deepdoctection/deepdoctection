# -*- coding: utf-8 -*-
# File: test_image_compact.py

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
Testing the compact dict of an Image (as_dict(compact=True), save(compact=True)) and loading it again.

The image loaded from the compact representation must be the image that has been saved, in every detail.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dd_core.datapoint import BoundingBox, CategoryAnnotation, ContainerAnnotation, Image, ImageAnnotation
from dd_core.datapoint.view import Page
from dd_core.utils.error import ImageError
from dd_core.utils.identifier import get_uuid
from dd_core.utils.object_types import LayoutLabel, RelationshipKey, WordKey

from ...conftest import ObjectTestType  # pylint: disable=E0611
from ...snapshot import image_snapshot

TABLE = ObjectTestType.TEST_CAT_1
CELL = ObjectTestType.TEST_CAT_2
WORD = ObjectTestType.TEST_CAT_3


def _build_image(with_pixel_values: bool = False) -> Image:
    """
    An image as a pipeline leaves it: a table with cells and words, every annotation with an image of its own, the
    cells being annotations of the image of the table as well.
    """
    image = Image(file_name="page_1.png", location="/path/to/doc.pdf", page_number=3)
    if with_pixel_values:
        image.image = np.ones([1400, 1000, 3], dtype=np.uint8)
    else:
        image.set_width_height(1000, 1400)

    table = ImageAnnotation(
        category_name=TABLE,
        bounding_box=BoundingBox(ulx=100, uly=100, lrx=700, lry=500, absolute_coords=True),
        score=0.9,
        service_id="service_1",
        model_id="model_1",
    )
    image.dump(table)

    for row in range(2):
        for column in range(2):
            cell = ImageAnnotation(
                category_name=CELL,
                bounding_box=BoundingBox(
                    ulx=110 + column * 290,
                    uly=110 + row * 190,
                    lrx=390 + column * 290,
                    lry=290 + row * 190,
                    absolute_coords=True,
                ),
                service_id="service_2",
            )
            image.dump(cell)
            cell.dump_sub_category(
                ObjectTestType.SUB_CAT_1,
                CategoryAnnotation(category_name=ObjectTestType.SUB_CAT_1, category_id=row + 1),
                cell.annotation_id,
            )

    for number in range(3):
        word = ImageAnnotation(
            category_name=WORD,
            bounding_box=BoundingBox(
                ulx=50 + number * 100, uly=700, lrx=140 + number * 100, lry=730, absolute_coords=True
            ),
            score=0.8,
        )
        image.dump(word)
        word.dump_sub_category(
            ObjectTestType.SUB_CAT_2,
            ContainerAnnotation(category_name=ObjectTestType.SUB_CAT_2, value=f"word_{number}"),
            word.annotation_id,
        )

    for ann in image.get_annotation():
        image.image_ann_to_image(ann.annotation_id, crop_image=with_pixel_values)
    image.maybe_ann_to_sub_image(table.annotation_id, [CELL])

    # relationships in an order that is not the order of a set
    for ann in reversed(image.get_annotation(category_names=[CELL, WORD])):
        table.dump_relationship(ObjectTestType.RELATIONSHIP_1, ann.annotation_id)
    table_image = _sub_image(table)
    table_image.summary.dump_sub_category(
        ObjectTestType.SUMMARY_1,
        CategoryAnnotation(category_name=ObjectTestType.SUMMARY_1, category_id=4),
        table_image.image_id,
    )
    image.get_annotation(category_names=WORD)[-1].deactivate()
    return image


def _reload(image: Image, **kwargs: Any) -> Image:
    """Compact dict -> JSON -> Image"""
    return Image(**json.loads(json.dumps(image.as_dict(compact=True, **kwargs))))


def _annotation(image: Image, category_name: ObjectTestType, position: int = 0) -> ImageAnnotation:
    return image.get_annotation(category_names=category_name, ignore_inactive=False)[position]


def _sub_image(annotation: ImageAnnotation) -> Image:
    """The image of an annotation"""
    sub_image = annotation.image
    assert isinstance(sub_image, Image)
    return sub_image


class TestImageCompactRoundTrip:
    """The image built from the compact dict is the image that has been serialized"""

    @staticmethod
    def test_image_is_restored_in_every_detail() -> None:
        """Public and private attributes, state ids and shared annotations are restored"""
        image = _build_image()

        restored = _reload(image)

        assert image_snapshot(restored) == image_snapshot(image)

    @staticmethod
    def test_default_dict_of_restored_image_is_unchanged() -> None:
        """as_dict() of the restored image equals as_dict() of the original"""
        image = _build_image()

        restored = _reload(image)

        assert restored.as_dict() == image.as_dict()

    @staticmethod
    def test_annotations_of_a_sub_image_are_the_annotations_of_the_image() -> None:
        """Referenced annotations are resolved to the very same objects and not to copies"""
        image = _build_image()

        restored = _reload(image)

        table = _annotation(restored, TABLE)
        cells = restored.get_annotation(category_names=CELL)
        assert len(_sub_image(table).annotations) == 4
        for cell_of_table, cell in zip(_sub_image(table).annotations, cells):
            assert cell_of_table is cell
        assert _sub_image(table)._annotation_ids == [cell.annotation_id for cell in cells]

    @staticmethod
    def test_relationships_keep_their_order() -> None:
        """The order of relationship ids is the one that has been saved"""
        image = _build_image()
        expected = _annotation(image, TABLE).get_relationship(ObjectTestType.RELATIONSHIP_1)

        restored = _reload(image)

        assert len(expected) == 7
        assert _annotation(restored, TABLE).get_relationship(ObjectTestType.RELATIONSHIP_1) == expected

    @staticmethod
    def test_restored_image_can_be_serialized_again() -> None:
        """Compact dict of the restored image equals the compact dict of the original"""
        image = _build_image()

        restored = _reload(image)

        assert restored.as_dict(compact=True) == image.as_dict(compact=True)

    @staticmethod
    def test_caller_dict_is_not_mutated() -> None:
        """Loading does not change the dict that has been passed"""
        image = _build_image()
        compact = json.loads(json.dumps(image.as_dict(compact=True)))
        expected = json.loads(json.dumps(compact))

        Image(**compact)

        assert compact == expected

    @staticmethod
    def test_image_without_annotations() -> None:
        """An image with nothing but its required attributes"""
        image = Image(file_name="page.png")

        compact = image.as_dict(compact=True)
        restored = Image(**compact)

        assert set(compact) == {"file_name", "document_id", "_image_id"}
        assert image_snapshot(restored) == image_snapshot(image)

    @staticmethod
    def test_image_with_pixel_values() -> None:
        """Pixel values of the image are part of the compact dict"""
        image = Image(file_name="page.png", location="/path/to/page.png")
        image.image = np.ones([40, 60, 3], dtype=np.uint8)

        restored = _reload(image)

        assert isinstance(image.as_dict(compact=True)["_image"], str)
        assert image_snapshot(restored) == image_snapshot(image)


class TestImageCompactContent:
    """What the compact dict contains"""

    @staticmethod
    def test_attributes_with_default_values_are_omitted() -> None:
        """Annotations only carry what is set"""
        image = _build_image()

        compact = image.as_dict(compact=True)

        assert "_image" not in compact
        assert "_summary" not in compact
        assert "external_id" not in compact
        word = next(ann for ann in compact["annotations"] if ann["category_name"] == WORD)
        assert set(word) == {"category_name", "score", "sub_categories", "bounding_box", "image", "_annotation_id"}
        assert set(word["sub_categories"][ObjectTestType.SUB_CAT_2]) == {"category_name", "value", "_annotation_id"}

    @staticmethod
    def test_sub_image_only_contains_what_cannot_be_derived() -> None:
        """Width, height and the embedding into the image"""
        image = _build_image()

        compact = image.as_dict(compact=True)

        word = next(ann for ann in compact["annotations"] if ann["category_name"] == WORD)
        assert set(word["image"]) == {"width", "height", "embeddings"}
        assert word["image"]["width"] == 90
        assert word["image"]["height"] == 30
        assert list(word["image"]["embeddings"]) == [image.image_id]

    @staticmethod
    def test_annotations_of_a_sub_image_are_written_as_ids() -> None:
        """The image of the table refers to the cells, it does not contain them"""
        image = _build_image()

        compact = image.as_dict(compact=True)

        table = next(ann for ann in compact["annotations"] if ann["category_name"] == TABLE)
        assert table["image"]["annotations"] == [
            cell.annotation_id for cell in image.get_annotation(category_names=CELL)
        ]
        assert table["image"]["_summary"]["sub_categories"][ObjectTestType.SUMMARY_1]["category_id"] == 4

    @staticmethod
    def test_compact_dict_is_much_smaller() -> None:
        """Less than half of the default representation, both without indentation"""
        image = _build_image()

        default_size = len(json.dumps(image.as_dict(), separators=(",", ":")))
        compact_size = len(json.dumps(image.as_dict(compact=True), separators=(",", ":")))

        assert compact_size * 2 < default_size

    @staticmethod
    def test_default_dict_is_not_changed_by_the_compact_option() -> None:
        """as_dict() still writes every key and the full image of an annotation"""
        image = _build_image()

        result = image.as_dict()

        assert result == image.as_dict(compact=False)
        assert {"embeddings", "annotations", "_bbox", "_image", "_summary", "_image_id"} <= set(result)
        word = next(ann for ann in result["annotations"] if ann["category_name"] == WORD)
        assert word["external_id"] is None
        assert word["active"] is True
        assert word["image"]["_image_id"] == word["_annotation_id"]

    @staticmethod
    def test_add_extras_together_with_compact() -> None:
        """Extras that are not persisted are added on request"""
        image = _build_image()
        image.configure_extras("key", "str")
        image.dump_extra("key", "value")

        assert "_extras" not in image.as_dict(compact=True)
        assert image.as_dict(compact=True, add_extras=True)["_extras"]["_data"] == {"key": "value"}
        assert image_snapshot(_reload(image, add_extras=True)) == image_snapshot(image)

    @staticmethod
    def test_as_json_compact() -> None:
        """as_json(compact=True) is the compact dict without indentation"""
        image = _build_image()

        result = image.as_json(compact=True)

        assert "\n" not in result
        assert image_snapshot(Image(**json.loads(result))) == image_snapshot(image)


class TestImageCompactSummary:
    """A summary without content is written as an empty dict"""

    @staticmethod
    def test_image_without_summary_has_no_summary_after_loading() -> None:
        """No summary is created by loading"""
        image = _build_image()

        restored = _reload(image)

        assert "_summary" not in image.as_dict(compact=True)
        assert restored._summary is None
        assert restored.state_id == image.state_id

    @staticmethod
    def test_empty_summary_is_created_again() -> None:
        """An empty summary changes the state id and must therefore survive"""
        image = _build_image()
        state_id_without_summary = image.state_id
        summary_id = image.summary.annotation_id

        restored = _reload(image)

        assert image.as_dict(compact=True)["_summary"] == {}
        assert restored._summary is not None
        assert restored.summary.annotation_id == summary_id
        assert restored.state_id == image.state_id != state_id_without_summary

    @staticmethod
    def test_empty_summary_of_a_sub_image_is_created_again() -> None:
        """The same holds for the image of an annotation"""
        image = _build_image()
        word = _annotation(image, WORD)
        summary_id = _sub_image(word).summary.annotation_id

        compact = image.as_dict(compact=True)
        restored = _reload(image)

        word_dict = next(ann for ann in compact["annotations"] if ann["_annotation_id"] == word.annotation_id)
        assert word_dict["image"]["_summary"] == {}
        assert _sub_image(_annotation(restored, WORD)).summary.annotation_id == summary_id
        assert image_snapshot(restored) == image_snapshot(image)

    @staticmethod
    def test_summary_with_an_id_that_cannot_be_derived_is_written_out() -> None:
        """A summary that reading `summary` would not create is not replaced by the empty dict"""
        image = _build_image()
        image.summary = CategoryAnnotation(category_name=ObjectTestType.SUMMARY_1, external_id="summary")

        restored = _reload(image)

        assert image.as_dict(compact=True)["_summary"] == {
            "external_id": "summary",
            "category_name": ObjectTestType.SUMMARY_1,
            "_annotation_id": get_uuid("summary"),
        }
        assert image_snapshot(restored) == image_snapshot(image)


class TestImageCompactFallback:
    """A sub image that cannot be derived completely keeps what is needed to restore it"""

    @staticmethod
    def test_sub_image_with_pixel_values_is_written_in_full() -> None:
        """Pixel values are not part of the compact representation of a sub image"""
        image = _build_image(with_pixel_values=True)

        compact = image.as_dict(compact=True)
        restored = _reload(image)

        word = next(ann for ann in compact["annotations"] if ann["category_name"] == WORD)
        assert word["image"]["_image_id"] == word["_annotation_id"]
        assert isinstance(word["image"]["_image"], str)
        table = next(ann for ann in compact["annotations"] if ann["category_name"] == TABLE)
        assert table["image"]["_image_id"] == table["_annotation_id"]
        assert all(isinstance(entry, str) for entry in table["image"]["annotations"])
        assert _sub_image(_annotation(restored, TABLE)).annotations[0] is _annotation(restored, CELL)
        assert image_snapshot(restored) == image_snapshot(image)

    @staticmethod
    def test_sub_image_with_persisted_extras_is_written_in_full() -> None:
        """Extras are not part of the compact representation of a sub image"""
        image = _build_image()
        word = _annotation(image, WORD)
        _sub_image(word).configure_extras("key", "str", persist=True)
        _sub_image(word).dump_extra("key", "value")

        compact = image.as_dict(compact=True)
        restored = _reload(image)

        word_dict = next(ann for ann in compact["annotations"] if ann["_annotation_id"] == word.annotation_id)
        assert word_dict["image"]["_extras"]["_data"] == {"key": "value"}
        assert image_snapshot(restored) == image_snapshot(image)

    @staticmethod
    def test_sub_image_with_another_location_is_written_in_full() -> None:
        """The location of a sub image is derived from the image"""
        image = _build_image()
        word = _annotation(image, WORD)
        _sub_image(word).location = "/another/location.pdf"

        compact = image.as_dict(compact=True)
        restored = _reload(image)

        word_dict = next(ann for ann in compact["annotations"] if ann["_annotation_id"] == word.annotation_id)
        assert word_dict["image"]["location"] == "/another/location.pdf"
        assert image_snapshot(restored) == image_snapshot(image)

    @staticmethod
    def test_sub_image_with_another_file_name_and_page_number() -> None:
        """File name and page number are written if they cannot be derived"""
        image = _build_image()
        word = _annotation(image, WORD)
        _sub_image(word).file_name = "another_file.png"
        _sub_image(word).page_number = 7

        compact = image.as_dict(compact=True)
        restored = _reload(image)

        word_dict = next(ann for ann in compact["annotations"] if ann["_annotation_id"] == word.annotation_id)
        assert set(word_dict["image"]) == {"width", "height", "embeddings", "file_name", "page_number"}
        assert image_snapshot(restored) == image_snapshot(image)

    @staticmethod
    def test_sub_image_with_a_copy_of_an_annotation() -> None:
        """Only annotations that are shared with the image are referenced by their id, a copy is written out"""
        image = _build_image()
        table = _annotation(image, TABLE)
        cell = _sub_image(table).annotations[0]
        copy_of_cell = ImageAnnotation(**cell.as_dict())
        copy_of_cell.deactivate()
        _sub_image(table).annotations[0] = copy_of_cell

        compact = image.as_dict(compact=True)
        restored = _reload(image)

        table_dict = next(ann for ann in compact["annotations"] if ann["category_name"] == TABLE)
        restored_table = _annotation(restored, TABLE)
        assert _sub_image(restored_table).annotations[0].active is False
        assert isinstance(table_dict["image"]["annotations"][0], dict)
        assert table_dict["image"]["annotations"][1:] == [
            cell.annotation_id for cell in image.get_annotation(category_names=CELL)[1:]
        ]
        assert _sub_image(restored_table).annotations[1] is restored.get_annotation(category_names=CELL)[1]
        assert _annotation(restored, CELL).active is True
        assert image_snapshot(restored) == image_snapshot(image)

    @staticmethod
    def test_reference_to_an_unknown_annotation_raises() -> None:
        """A referenced annotation must be an annotation of the image"""
        image = _build_image()
        compact = json.loads(json.dumps(image.as_dict(compact=True)))
        table = next(ann for ann in compact["annotations"] if ann["category_name"] == TABLE)
        unknown_id = get_uuid("unknown")
        table["image"]["annotations"][1] = unknown_id

        with pytest.raises(ImageError, match=unknown_id):
            Image(**compact)


class TestImageLoadDefaultFormat:
    """Loading the default representation"""

    @staticmethod
    def test_annotation_ids_are_available_after_loading() -> None:
        """Annotations passed to the constructor are registered like dumped annotations"""
        image = _build_image()

        restored = Image(**json.loads(json.dumps(image.as_dict())))

        assert restored._annotation_ids == image._annotation_ids
        assert len(restored._annotation_ids) == 8

    @staticmethod
    def test_dumping_an_annotation_twice_raises_after_loading() -> None:
        """The check for duplicates works on a loaded image, for both representations"""
        image = _build_image()

        for restored in (Image(**json.loads(json.dumps(image.as_dict()))), _reload(image)):
            with pytest.raises(ImageError):
                restored.dump(_annotation(restored, WORD))

    @staticmethod
    def test_default_format_is_restored_apart_from_shared_annotations() -> None:
        """The default representation holds copies of shared annotations. Everything else is restored."""
        image = _build_image()

        restored = Image(**json.loads(json.dumps(image.as_dict())))

        assert restored.as_dict() == image.as_dict()
        assert restored.state_id == image.state_id
        table = _annotation(restored, TABLE)
        assert _sub_image(table).annotations[0] is not _annotation(restored, CELL)


class TestImageSaveCompact:
    """Image.save and Page.save with compact=True"""

    @staticmethod
    def test_save_and_load(tmp_path: Path) -> None:
        """The file is written without indentation and gives back the image"""
        image = _build_image()
        expected = image_snapshot(image)

        path = image.save(path=tmp_path / "compact.json", compact=True)
        default_path = image.save(path=tmp_path / "default.json")

        assert isinstance(path, str) and isinstance(default_path, str)
        content = Path(path).read_text(encoding="UTF-8")
        assert "\n" not in content
        assert len(content) * 4 < len(Path(default_path).read_text(encoding="UTF-8"))
        assert image_snapshot(Image.from_file(path)) == expected

    @staticmethod
    def test_save_dry_returns_the_compact_dict() -> None:
        """dry=True returns the dict that would be written"""
        image = _build_image()

        result = image.save(dry=True, compact=True)

        assert result == image.as_dict(compact=True)

    @staticmethod
    def test_save_without_pixel_values(tmp_path: Path) -> None:
        """image_to_json=False removes the pixel values from the file"""
        image = _build_image(with_pixel_values=True)

        path = image.save(path=tmp_path / "compact.json", compact=True, image_to_json=False)

        assert isinstance(path, str)
        assert '"_image":"' not in Path(path).read_text(encoding="UTF-8")
        restored = Image.from_file(path)
        assert restored.image is None
        assert restored.width == 1000
        assert len(restored.annotations) == 8

    @staticmethod
    def test_save_highest_hierarchy_only(tmp_path: Path) -> None:
        """highest_hierarchy_only=True removes the images of the annotations before saving"""
        image = _build_image()

        path = image.save(path=tmp_path / "compact.json", compact=True, highest_hierarchy_only=True)

        assert isinstance(path, str)
        restored = Image.from_file(path)
        assert all(ann.image is None for ann in restored.annotations)
        assert image_snapshot(restored) == image_snapshot(image)

    @staticmethod
    def test_page_save_and_load(tmp_path: Path) -> None:
        """Page.save passes the option on and Page.from_file reads the compact file"""
        image = Image(file_name="page_1.png", location="/path/to/doc.pdf")
        image.set_width_height(1000, 1400)
        for number in range(3):
            word = ImageAnnotation(
                category_name=LayoutLabel.WORD,
                bounding_box=BoundingBox(
                    ulx=50 + number * 100, uly=700, lrx=140 + number * 100, lry=730, absolute_coords=True
                ),
            )
            image.dump(word)
            word.dump_sub_category(
                WordKey.CHARACTERS,
                ContainerAnnotation(category_name=WordKey.CHARACTERS, value=f"word_{number}"),
                word.annotation_id,
            )
            word.dump_sub_category(
                RelationshipKey.READING_ORDER,
                CategoryAnnotation(category_name=RelationshipKey.READING_ORDER, category_id=number + 1),
                word.annotation_id,
            )
            image.image_ann_to_image(word.annotation_id)
        page = Page.from_image(image, text_container=LayoutLabel.WORD)
        words = [word.characters for word in page.words]
        expected = image_snapshot(page.base_image)

        path = page.save(path=tmp_path / "compact.json", compact=True)

        assert isinstance(path, str)
        assert "\n" not in Path(path).read_text(encoding="UTF-8")
        restored = Page.from_file(path, text_container=LayoutLabel.WORD)
        assert image_snapshot(restored.base_image) == expected
        assert [word.characters for word in restored.words] == words == ["word_0", "word_1", "word_2"]
