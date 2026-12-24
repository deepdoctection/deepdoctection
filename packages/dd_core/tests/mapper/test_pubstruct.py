# -*- coding: utf-8 -*-
# File: test_pubstruct.py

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
Unit tests for the `pub_to_image` function in the `pubstruct` mapper module.

This module contains test cases for various features and configurations of the
`pub_to_image` function. These tests validate the functionality of converting
publication data into `Image` objects with annotations, while ensuring data
integrity across different scenarios.

Uses the `pytest` library for defining and running tests.
"""

import numpy as np
import pytest

from dd_core.datapoint.image import Image
from dd_core.datapoint.view import Page
from dd_core.mapper.pubstruct import pub_to_image
from dd_core.utils.object_types import LayoutLabel, ObjectTypes, TableKey


@pytest.fixture
def categories_name_as_key() -> dict[ObjectTypes, int]:
    """Category names as keys for mapping PubTabNet annotations to Image annotations."""
    return {
        LayoutLabel.CELL: 1,
        TableKey.ITEM: 2,
        LayoutLabel.TABLE: 3,
        LayoutLabel.WORD: 4,
    }


def _count_cells_with_bbox(dp):  # type: ignore
    return sum(1 for c in dp["html"]["cells"] if "bbox" in c)


def test_pub_to_image_basic(
    monkeypatch: pytest.MonkeyPatch,
    pubtabnet_datapoint: Image,
    categories_name_as_key: dict[ObjectTypes, int],  # pylint:disable=W0621
) -> None:
    """Test basic mapping from pubtabnet datapoint to Image."""
    monkeypatch.setattr(
        "dd_core.mapper.pubstruct.load_image_from_file",
        lambda fn: np.zeros((1200, 800, 3), dtype=np.uint8),
    )
    img = pub_to_image(categories_name_as_key, True, False, False, False, False, False)(pubtabnet_datapoint)
    assert img is not None
    cells = img.get_annotation(category_names=LayoutLabel.CELL)
    assert len(cells) == _count_cells_with_bbox(pubtabnet_datapoint)
    summary = img.summary
    assert summary.get_sub_category(TableKey.NUMBER_OF_ROWS).category_id == 14
    assert summary.get_sub_category(TableKey.NUMBER_OF_COLUMNS).category_id == 9


def test_pub_to_image_rows_cols_items(
    monkeypatch: pytest.MonkeyPatch,
    pubtabnet_datapoint: Image,
    categories_name_as_key: dict[ObjectTypes, int],  # pylint:disable=W0621
) -> None:
    """Test mapping of rows, cols and items."""
    monkeypatch.setattr(
        "dd_core.mapper.pubstruct.load_image_from_file",
        lambda fn: np.zeros((1000, 600, 3), dtype=np.uint8),
    )
    mapper = pub_to_image(categories_name_as_key, True, False, True, False, False, False)
    img = mapper(pubtabnet_datapoint)
    assert img is not None
    summary = img.summary
    n_rows = summary.get_sub_category(TableKey.NUMBER_OF_ROWS).category_id
    n_cols = summary.get_sub_category(TableKey.NUMBER_OF_COLUMNS).category_id
    items = img.get_annotation(category_names=TableKey.ITEM)
    assert len(items) == n_rows + n_cols


def test_pub_to_image_dd_pipe_like(
    monkeypatch: pytest.MonkeyPatch,
    pubtabnet_datapoint: Image,
    categories_name_as_key: dict[ObjectTypes, int],  # pylint:disable=W0621
) -> None:
    """Test mapping of dd_pipe_like."""
    monkeypatch.setattr(
        "dd_core.mapper.pubstruct.load_image_from_file",
        lambda fn: np.zeros((640, 480, 3), dtype=np.uint8),
    )
    mapper = pub_to_image(categories_name_as_key, True, False, True, True, False, False)
    img = mapper(pubtabnet_datapoint)
    assert img is not None
    tables = img.get_annotation(category_names=LayoutLabel.TABLE)
    assert len(tables) == 1
    table = tables[0]
    assert table.image is not None
    cells = img.get_annotation(category_names=LayoutLabel.CELL)
    words = img.get_annotation(category_names=LayoutLabel.WORD)
    # One word per cell in dd_pipe_like mapping
    assert len(words) == len(cells)


def test_pub_to_image_dd_pipe_like_table_view(
    monkeypatch: pytest.MonkeyPatch,
    categories_name_as_key: dict[ObjectTypes, int],  # pylint:disable=W0621
) -> None:
    """The table view of a dd_pipe_like image shows each cell text in its own cell, with and without spans."""
    monkeypatch.setattr(
        "dd_core.mapper.pubstruct.load_image_from_file",
        lambda fn: np.zeros((100, 300, 3), dtype=np.uint8),
    )
    boxes = [[5, 5, 190, 45], [205, 5, 290, 45], [5, 55, 90, 95], [105, 55, 190, 95], [205, 55, 290, 95]]
    tokens = ["<thead>", "<tr>", "<td", ' colspan="2"', ">", "</td>", "<td>", "</td>", "</tr>", "</thead>"]
    tokens += ["<tbody>", "<tr>", "<td>", "</td>", "<td>", "</td>", "<td>", "</td>", "</tr>", "</tbody>"]
    dp = {
        "filename": "table.png",
        "imgid": 1,
        "html": {
            "structure": {"tokens": tokens},
            "cells": [{"tokens": list(text), "bbox": box} for text, box in zip("abcde", boxes)],
        },
    }
    img = pub_to_image(categories_name_as_key, True, False, True, True, False, False)(dp)
    assert img is not None
    img.remove(annotation_ids=[ann.annotation_id for ann in img.get_annotation(category_names=TableKey.ITEM)])

    table = Page.from_image(img, LayoutLabel.WORD, [LayoutLabel.TABLE]).tables[0]

    assert (table.number_of_rows, table.number_of_columns) == (2, 3)
    assert table.csv == [["a ", "", "b "], ["c ", "d ", "e "]]
    assert table.html == (
        '<table><tr><td colspan="2">a</td><td>b</td></tr><tr><td>c</td><td>d</td><td>e</td></tr></table>'
    )
