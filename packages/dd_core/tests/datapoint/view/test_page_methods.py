# -*- coding: utf-8 -*-
# File: test_page_methods.py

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
Testing Page class methods
"""

from typing import Any, Optional

import pytest

from dd_core.datapoint.annotation import AnnotationRef, ContainerAnnotation, ReferencePayload
from dd_core.datapoint.image import Image
from dd_core.datapoint.view import Page, StructuredValue, flatten_structured_output
from dd_core.utils.error import AnnotationError
from dd_core.utils.object_types import SummaryKey, ValidationKey


class TestPageMethods:
    """Test Page class methods"""

    def test_get_layout_context_returns_list(self, page: Page) -> None:
        """get_layout_context() returns a list"""
        layouts = page.layouts
        if layouts and len(layouts) > 0:
            layout = layouts[0]
            if layout.reading_order is not None:
                context = page.get_layout_context(layout.annotation_id, context_size=1)
                assert {context.reading_order for context in context} == {1, 2}

    def test_get_layout_context_includes_target(self, page: Page) -> None:
        """get_layout_context() includes the target annotation"""
        layouts = page.layouts
        ordered = [l for l in layouts if l.reading_order is not None]
        if ordered:
            layout = ordered[0]
            context = page.get_layout_context(layout.annotation_id, context_size=1)
            ann_ids = [c.annotation_id for c in context]
            assert layout.annotation_id in ann_ids

    def test_get_layout_context_respects_context_size(self, page: Page) -> None:
        """get_layout_context() respects context_size parameter"""
        layouts = page.layouts
        ordered = [l for l in layouts if l.reading_order is not None]
        if len(ordered) >= 3:
            # Get middle element
            middle_idx = len(ordered) // 2
            layout = ordered[middle_idx]
            context = page.get_layout_context(layout.annotation_id, context_size=1)
            # Should return at most 3 items (1 before, target, 1 after)
            assert len(context) <= 3

    def test_save_returns_dict_when_dry(self, page: Page) -> None:
        """save() returns dict when dry=True"""
        result = page.save(dry=True)
        assert isinstance(result, dict)


class TestPageResolveReferencePayload:
    """Test resolving a `ReferencePayload` on page level"""

    def test_resolve_reference_payload_returns_text(self, page: Page) -> None:
        """resolve_reference_payload resolves AnnotationRef leaves to the text of the page annotation"""
        word = page.words[0]

        payload = ReferencePayload(
            content={"some_word": AnnotationRef(annotation_id=word.annotation_id, image_id=page.image_id)}
        )

        assert page.resolve_reference_payload(payload) == {"some_word": word.characters}

    def test_resolve_reference_payload_without_image_id(self, page: Page) -> None:
        """An AnnotationRef without image_id is resolved on the page itself"""
        word = page.words[0]

        payload = ReferencePayload(
            content={"some_word": AnnotationRef(annotation_id=word.annotation_id, image_id=None)}
        )

        assert page.resolve_reference_payload(payload) == {"some_word": word.characters}

    def test_resolve_reference_payload_of_foreign_image_raises(self, page: Page) -> None:
        """An AnnotationRef pointing to another image cannot be resolved on this page"""
        word = page.words[0]

        payload = ReferencePayload(
            content={"some_word": AnnotationRef(annotation_id=word.annotation_id, image_id="some_other_image")}
        )

        with pytest.raises(AnnotationError):
            page.resolve_reference_payload(payload)

    def test_structured_output_is_empty_without_summary_sub_category(self, page: Page) -> None:
        """structured_output returns an empty dict, if the page summary has no structured_output"""
        assert "structured_output" not in page.summary.sub_categories
        assert page.structured_output == {}

    def test_structured_output_resolves_summary_payload(self, page: Page) -> None:
        """structured_output resolves the ReferencePayload dumped into the page summary"""
        word = page.words[0]
        page.summary.dump_sub_category(
            SummaryKey.STRUCTURED_OUTPUT,
            ContainerAnnotation(
                category_name=SummaryKey.STRUCTURED_OUTPUT,
                value=ReferencePayload(
                    content={"some_word": AnnotationRef(annotation_id=word.annotation_id, image_id=page.image_id)}
                ),
            ),
        )

        assert page.structured_output == {"some_word": StructuredValue(text=_characters(word))}

    def test_structured_output_reads_plain_dict_value_like_a_payload(self, page: Page) -> None:
        """
        A structured_output value that is a plain dict (not a ReferencePayload) is read the same way as a
        payload, so that the leaves are always of the same kind
        """
        plain_value = {"some_field": "some_value"}
        page.summary.dump_sub_category(
            SummaryKey.STRUCTURED_OUTPUT,
            ContainerAnnotation(category_name=SummaryKey.STRUCTURED_OUTPUT, value=plain_value),
        )

        assert page.structured_output == {"some_field": StructuredValue(text="some_value")}
        # resolve_reference_payload called directly on the same non-ReferencePayload value still raises
        with pytest.raises(AttributeError):
            page.resolve_reference_payload(plain_value)  # type: ignore[arg-type]

    def test_resolve_mixed_payload_passes_non_reference_leaves_through(self, page: Page) -> None:
        """Only AnnotationRef leaves are resolved, every other leaf is returned unchanged"""
        word = page.words[0]

        payload = ReferencePayload(
            content={
                "quoted": [AnnotationRef(annotation_id=word.annotation_id, image_id=page.image_id)],
                "quoted_unmatched": [],
                "quoted_null": None,
                "inferred_str": "not written on the page",
                "inferred_int": 42,
                "inferred_bool": True,
                "inferred_obj": {"flag": False, "arr": [1, "two", None]},
            }
        )

        assert page.resolve_reference_payload(payload) == {
            "quoted": [word.characters],
            "quoted_unmatched": [],
            "quoted_null": None,
            "inferred_str": "not written on the page",
            "inferred_int": 42,
            "inferred_bool": True,
            "inferred_obj": {"flag": False, "arr": [1, "two", None]},
        }

    def test_structured_output_resolves_mixed_summary_payload(self, page: Page) -> None:
        """The same holds for a mixed payload dumped into the page summary"""
        word = page.words[0]
        page.summary.dump_sub_category(
            SummaryKey.STRUCTURED_OUTPUT,
            ContainerAnnotation(
                category_name=SummaryKey.STRUCTURED_OUTPUT,
                value=ReferencePayload(
                    content={
                        "quoted": [AnnotationRef(annotation_id=word.annotation_id, image_id=page.image_id)],
                        "inferred": {"is_signed": True, "pages": 3},
                    }
                ),
            ),
        )

        assert page.structured_output == {
            "quoted": StructuredValue(text=_characters(word)),
            "inferred": {"is_signed": StructuredValue(text="True"), "pages": StructuredValue(text="3")},
        }


def _characters(word: Any) -> str:
    characters = word.characters
    assert isinstance(characters, str)
    return characters


def _dump_structured_output(page: Page, content: Any, validation: Optional[dict[str, Any]] = None) -> None:
    container = ContainerAnnotation(category_name=SummaryKey.STRUCTURED_OUTPUT, value=ReferencePayload(content=content))
    page.summary.dump_sub_category(SummaryKey.STRUCTURED_OUTPUT, container)
    if validation is not None:
        container.dump_sub_category(
            ValidationKey.VALIDATION, ContainerAnnotation(category_name=ValidationKey.VALIDATION, value=validation)
        )


class TestPageStructuredOutput:
    """Test `Page.structured_output` together with validation results"""

    def test_value_of_one_word(self, page: Page) -> None:
        """A single reference and a list with one reference both give the text of the word"""
        word = page.words[0]
        ref = AnnotationRef(annotation_id=word.annotation_id, image_id=page.image_id)
        _dump_structured_output(page, {"single": ref, "listed": [ref]})

        assert page.structured_output == {
            "single": StructuredValue(text=_characters(word)),
            "listed": StructuredValue(text=_characters(word)),
        }

    def test_value_of_several_words_is_joined_in_payload_order(self, page: Page) -> None:
        """The texts of several references are joined with a space in the order of the payload"""
        first, second = page.words[0], page.words[1]
        refs = [AnnotationRef(annotation_id=word.annotation_id, image_id=page.image_id) for word in (second, first)]
        _dump_structured_output(page, {"total": refs})

        assert page.structured_output["total"].text == f"{second.characters} {first.characters}"

    def test_validation_entry_is_returned_with_the_leaf(self, page: Page) -> None:
        """rule, validated and status of a leaf are those stored for its path"""
        word = page.words[0]
        _dump_structured_output(
            page,
            {"total": [AnnotationRef(annotation_id=word.annotation_id, image_id=page.image_id)]},
            {"total": {"rule": "float", "validated": "13.39", "status": "valid"}},
        )

        total = page.structured_output["total"]

        assert total == StructuredValue(text=_characters(word), rule="float", validated="13.39", status="valid")

    def test_without_validation_sub_category(self, page: Page) -> None:
        """Without a validation sub category the validation attributes are None"""
        word = page.words[0]
        _dump_structured_output(page, {"total": [AnnotationRef(annotation_id=word.annotation_id, image_id=None)]})

        total = page.structured_output["total"]

        assert total.text == word.characters
        assert total.rule is None and total.validated is None and total.status is None

    def test_field_without_entry_and_invalid_field(self, page: Page) -> None:
        """A field that was not checked has no entry, an invalid field has no validated value"""
        word = page.words[0]
        ref = AnnotationRef(annotation_id=word.annotation_id, image_id=page.image_id)
        _dump_structured_output(
            page,
            {"checked": [ref], "unchecked": [ref]},
            {"checked": {"rule": "iban", "validated": None, "status": "invalid"}},
        )

        output = page.structured_output

        assert output["checked"] == StructuredValue(text=_characters(word), rule="iban", status="invalid")
        assert output["unchecked"] == StructuredValue(text=_characters(word))

    def test_plain_value_empty_list_and_none(self, page: Page) -> None:
        """A plain value gives its string form, an empty list an empty text and None stays None"""
        _dump_structured_output(
            page,
            {"pages": 3, "ratio": 0.5, "signed": True, "note": "inferred", "missing": [], "unknown": None},
            {
                "pages": {"rule": "int", "validated": "3", "status": "valid"},
                "missing": {"rule": "float", "validated": None, "status": "invalid"},
                "unknown": {"rule": "float", "validated": None, "status": "invalid"},
            },
        )

        output = page.structured_output

        assert output["pages"] == StructuredValue(text="3", rule="int", validated="3", status="valid")
        assert output["ratio"] == StructuredValue(text="0.5")
        assert output["signed"] == StructuredValue(text="True")
        assert output["note"] == StructuredValue(text="inferred")
        assert output["missing"] == StructuredValue(text="", rule="float", status="invalid")
        assert output["unknown"] is None

    def test_list_of_references_and_none_is_one_leaf(self, page: Page) -> None:
        """A list that holds only references and None is one leaf at the path of the field"""
        word = page.words[0]
        ref = AnnotationRef(annotation_id=word.annotation_id, image_id=page.image_id)
        _dump_structured_output(
            page,
            {"city": [None, ref], "name": [None, None]},
            {
                "city": {"rule": "str", "validated": "Kassel", "status": "valid"},
                "name": {"rule": "str", "validated": None, "status": "invalid"},
            },
        )

        output = page.structured_output

        assert output["city"] == StructuredValue(text=_characters(word), rule="str", validated="Kassel", status="valid")
        assert output["name"] == StructuredValue(text="", rule="str", status="invalid")

    def test_nested_dict_and_list_of_dicts_addressed_by_index(self, page: Page) -> None:
        """Dict keys are joined with a dot and a list item is addressed by its index in brackets"""
        word = page.words[0]
        ref = AnnotationRef(annotation_id=word.annotation_id, image_id=page.image_id)
        _dump_structured_output(
            page,
            {
                "supplier": {"iban": [ref]},
                "line_items": [{"amount": [ref]}, {"amount": [ref]}, {"amount": [ref]}],
                "tags": ["a", "b"],
            },
            {
                "supplier.iban": {"rule": "iban", "validated": "DE89370400440532013000", "status": "valid"},
                "line_items[2].amount": {"rule": "float", "validated": None, "status": "invalid"},
                "tags[1]": {"rule": "str", "validated": "b", "status": "valid"},
            },
        )

        output = page.structured_output

        assert output["supplier"]["iban"].validated == "DE89370400440532013000"
        assert output["line_items"][0]["amount"] == StructuredValue(text=_characters(word))
        assert output["line_items"][2]["amount"].status == "invalid"
        assert output["line_items"][2]["amount"].rule == "float"
        assert output["tags"] == [
            StructuredValue(text="a"),
            StructuredValue(text="b", rule="str", validated="b", status="valid"),
        ]

    def test_two_fields_referencing_the_same_word_have_their_own_entry(self, page: Page) -> None:
        """Two fields that quote the same word are checked by different rules"""
        word = page.words[0]
        ref = AnnotationRef(annotation_id=word.annotation_id, image_id=page.image_id)
        _dump_structured_output(
            page,
            {"net": [ref], "gross": [ref]},
            {
                "net": {"rule": "float", "validated": "1.0", "status": "valid"},
                "gross": {"rule": "int", "validated": None, "status": "invalid"},
            },
        )

        output = page.structured_output

        assert output["net"] == StructuredValue(text=_characters(word), rule="float", validated="1.0", status="valid")
        assert output["gross"] == StructuredValue(text=_characters(word), rule="int", status="invalid")

    def test_malformed_validation_entry_is_read_as_not_checked(self, page: Page) -> None:
        """An entry that is not a dict or lacks keys does not raise"""
        _dump_structured_output(page, {"a": 1, "b": 2}, {"a": "valid", "b": {"rule": "int"}})

        output = page.structured_output

        assert output["a"] == StructuredValue(text="1")
        assert output["b"] == StructuredValue(text="2", rule="int")

    def test_validation_sub_category_survives_dump_and_load(self, page: Page) -> None:
        """The validation survives as_dict / load and does not change the annotation id of the structured output"""
        word = page.words[0]
        content = {"total": [AnnotationRef(annotation_id=word.annotation_id, image_id=page.image_id)]}
        validation = {"total": {"rule": "float", "validated": None, "status": "invalid"}}
        _dump_structured_output(page, content)
        container = page.summary.get_sub_category(SummaryKey.STRUCTURED_OUTPUT)
        annotation_id = container.annotation_id

        container.dump_sub_category(
            ValidationKey.VALIDATION, ContainerAnnotation(category_name=ValidationKey.VALIDATION, value=validation)
        )

        assert container.annotation_id == annotation_id

        image = Image(**page.base_image.as_dict())
        reloaded = image.summary.get_sub_category(SummaryKey.STRUCTURED_OUTPUT)

        assert reloaded.annotation_id == container.annotation_id
        assert reloaded.get_sub_category(ValidationKey.VALIDATION).value == validation  # type: ignore

    def test_flatten_structured_output_returns_leaves_by_path(self, page: Page) -> None:
        """flatten_structured_output returns the paths under which validation results are stored"""
        word = page.words[0]
        ref = AnnotationRef(annotation_id=word.annotation_id, image_id=page.image_id)
        _dump_structured_output(
            page, {"supplier": {"iban": [ref]}, "line_items": [{"amount": [ref]}, {"amount": None}], "pages": 3}
        )

        leaves = flatten_structured_output(page.structured_output)

        assert leaves == {
            "supplier.iban": StructuredValue(text=_characters(word)),
            "line_items[0].amount": StructuredValue(text=_characters(word)),
            "pages": StructuredValue(text="3"),
        }
