# -*- coding: utf-8 -*-
# File: pubstruct.py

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
Mapping annotations from Pubtabnet structure to Image structure.
"""
import itertools
import os
from typing import Optional, Sequence

import numpy as np

from ..datapoint import (
    AnnotationRef,
    BoundingBox,
    CategoryAnnotation,
    ContainerAnnotation,
    ImageAnnotation,
    ReferencePayload,
)
from ..datapoint.convert import convert_pdf_bytes_to_np_array_v2
from ..datapoint.image import Image
from ..utils.fs import load_image_from_file
from ..utils.object_types import (
    CellKey,
    CellLabel,
    LayoutLabel,
    ObjectTypes,
    RelationshipKey,
    SummaryKey,
    TableKey,
    WordKey,
)
from ..utils.pdf_utils import load_bytes_from_pdf_file
from ..utils.types import JsonDict, PubtabnetDict
from ..utils.utils import is_file_extension
from .maputils import MappingContextManager, curry, maybe_get_fake_score

__all__ = ["pub_to_image", "tile_table", "pub_to_image_uncur"]


def _convert_boxes(dp: JsonDict, height: int) -> JsonDict:
    if "bbox" in dp:
        table_box_3 = height - dp["bbox"][1]
        dp["bbox"][1] = height - dp["bbox"][3]
        dp["bbox"][3] = table_box_3

    for cell in dp["html"]["cells"]:
        if "bbox" in cell:
            cell_box_3 = height - cell["bbox"][1]
            cell["bbox"][1] = height - cell["bbox"][3]
            cell["bbox"][3] = cell_box_3

    return dp


def _get_table_annotation(dp: JsonDict, category_id: int) -> ImageAnnotation:
    ulx, uly, lrx, lry = list(map(float, dp["bbox"]))
    bbox = BoundingBox(absolute_coords=True, ulx=ulx, uly=uly, lrx=lrx, lry=lry)
    annotation = ImageAnnotation(category_name=LayoutLabel.TABLE, bounding_box=bbox, category_id=category_id)
    return annotation


def _cell_token(html: Sequence[str]) -> list[list[int]]:
    index_rows = [i for i, tag in enumerate(html) if tag == "<tr>"]
    index_cells = [i for i, tag in enumerate(html) if tag in ("<td>", ">")]
    index_rows_tmp = [(index_rows[i], index_rows[i + 1]) for i in range(len(index_rows) - 1)]
    index_rows_tmp.append((index_rows[-1], index_cells[-1]))
    index_cells_tmp = [
        [index_cell for index_cell in index_cells if index_rows_tmp[i][0] < index_cell < index_rows_tmp[i][1]]
        for i in range(len(index_rows_tmp))
    ]
    index_cells_tmp[-1].append(index_cells[-1])
    return index_cells_tmp


def _item_spans(html: Sequence[str], index_cells: Sequence[Sequence[int]], item: str) -> list[list[int]]:
    item_spans = [
        [
            (
                int(html[index_cell - 1].replace(item + "=", "").replace('"', ""))
                if (item in html[index_cell - 1] and html[index_cell] == ">")
                else (
                    int(html[index_cell - 2].replace(item + "=", "").replace('"', ""))
                    if (item in html[index_cell - 2] and html[index_cell] == ">")
                    else 1
                )
            )
            for index_cell in index_cell_per_row
        ]
        for index_cell_per_row in index_cells
    ]
    return item_spans


def _end_of_header(html: Sequence[str]) -> int:
    index_cells = [i for i, tag in enumerate(html) if tag in ("<td>", ">")]
    header_in_html = [i for i, tag in enumerate(html) if tag == "</thead>"]
    index_header_end = max(header_in_html)
    index_header = [i for i in index_cells if i < index_header_end]
    if len(index_header):
        last_index_header_cell = max(index_header)
        return index_cells.index(last_index_header_cell) + 1
    return 0


def tile_table(row_spans: Sequence[Sequence[int]], col_spans: Sequence[Sequence[int]]) -> list[list[int]]:
    """
    Tiles a table according to the row and column span scheme. A table can be represented as a list of lists, where
    each inner list has the same length. Each cell with a cell id can be located according to their row and column
    spans in that scheme.

    Args:
        row_spans: A list of lists of row spans.
        col_spans: A list of lists of column spans.

    Returns:
        A list of lists of the tiling of the table, indicating the precise place of each cell.
    """
    number_of_cols = sum(col_spans[0])
    number_of_rows = len(col_spans)
    cell_ids = []
    i = 1
    for row in col_spans:
        cell_id_per_row = []
        for idx, k in enumerate(itertools.count(i)):
            if idx < len(row):
                i += 1
                cell_id_per_row.append(k)
            else:
                break
        cell_ids.append(cell_id_per_row)

    tiling = [[-1] * number_of_cols for _ in range(number_of_rows)]  # initialize placeholders
    table = zip(cell_ids, row_spans, col_spans)

    for row_id, row in enumerate(table):  # type: ignore
        for cell in zip(row[0], row[1], row[2]):  # type: ignore
            cell_id = cell[0]
            row_span = cell[1]
            col_span = cell[2]
            if 0 in tiling[row_id]:  # calculate actual position of the cell
                col = tiling[row_id].index(0)
            else:
                col = len(tiling[row_id]) - tiling[row_id].count(-1)
            # tile the cell
            for rs in range(row_span):
                for cs in range(col_span):
                    if rs >= 1 and cs == 0:  # if rowSpan>=2 every row below needs to be filled with trailing 0
                        fill = 0
                        while fill < col:
                            if tiling[row_id + rs][fill] == -1:
                                tiling[row_id + rs][fill] = 0
                            fill += 1
                    tiling[row_id + rs][col + cs] = cell_id

    np.array(tiling, dtype=np.int32)
    return tiling


def _add_items(
    image: Image, item_type: str, categories_name_as_key: dict[ObjectTypes, int], pubtables_like: bool
) -> Image:
    item_number = CellKey.ROW_NUMBER if item_type == LayoutLabel.ROW else CellKey.COLUMN_NUMBER
    item_span = CellKey.ROW_SPAN if item_type == LayoutLabel.ROW else CellKey.COLUMN_SPAN

    summary_key = TableKey.NUMBER_OF_ROWS if item_type == LayoutLabel.ROW else TableKey.NUMBER_OF_COLUMNS

    category_item = image.summary.get_sub_category(summary_key)
    number_of_items = category_item.category_id

    cells = image.get_annotation(category_names=LayoutLabel.CELL)
    table: ImageAnnotation

    for item_num in range(1, number_of_items + 1):
        cell_item = list(
            filter(lambda x: x.get_sub_category(item_number).category_id == item_num, cells)  # pylint: disable=W0640
        )
        cell_item = list(filter(lambda x: x.get_sub_category(item_span).category_id == 1, cell_item))
        if cell_item:
            ulx = min(cell.bounding_box.ulx for cell in cell_item if isinstance(cell.bounding_box, BoundingBox))

            uly = min(cell.bounding_box.uly for cell in cell_item if isinstance(cell.bounding_box, BoundingBox))

            lrx = max(cell.bounding_box.lrx for cell in cell_item if isinstance(cell.bounding_box, BoundingBox))

            lry = max(cell.bounding_box.lry for cell in cell_item if isinstance(cell.bounding_box, BoundingBox))

            if pubtables_like:
                tables = image.get_annotation(category_names=LayoutLabel.TABLE)
                if not tables:
                    raise ValueError("pubtables_like = True requires table")
                table = tables[0]

                if item_type == LayoutLabel.ROW:
                    if table.bounding_box:
                        ulx = table.bounding_box.ulx + 1.0
                        lrx = table.bounding_box.lrx - 1.0
                else:
                    if table.bounding_box:
                        uly = table.bounding_box.uly + 1.0
                        lry = table.bounding_box.lry - 1.0

            item_ann = ImageAnnotation(
                category_id=categories_name_as_key[TableKey.ITEM],
                category_name=TableKey.ITEM,
                bounding_box=BoundingBox(absolute_coords=True, ulx=ulx, uly=uly, lrx=lrx, lry=lry),
            )
            item_sub_ann = CategoryAnnotation(category_name=item_type)
            item_ann.dump_sub_category(TableKey.ITEM, item_sub_ann, image.image_id)
            image.dump(item_ann)

    if pubtables_like:  # pubtables_like:
        items = image.get_annotation(category_names=TableKey.ITEM)
        item_type_anns = [ann for ann in items if ann.get_sub_category(TableKey.ITEM).category_name == item_type]
        item_type_anns.sort(
            key=lambda x: (x.bounding_box.cx if item_type == LayoutLabel.COLUMN else x.bounding_box.cy)  # type: ignore
        )
        if table.bounding_box:
            tmp_item_xy = table.bounding_box.uly + 1.0 if item_type == LayoutLabel.ROW else table.bounding_box.ulx + 1.0
        for idx, item in enumerate(item_type_anns):
            with MappingContextManager(
                dp_name=image.file_name,
                filter_level="bounding box",
                image_annotation={"category_name": item.category_name, "annotation_id": item.annotation_id},
            ):
                box = item.bounding_box
                if box:
                    tmp_next_item_xy = 0.0
                    if idx != len(item_type_anns) - 1:
                        next_box = item_type_anns[idx + 1].bounding_box
                        if next_box:
                            tmp_next_item_xy = (
                                (box.lry + next_box.uly) / 2
                                if item_type == LayoutLabel.ROW
                                else (box.lrx + next_box.ulx) / 2
                            )
                    else:
                        if table.bounding_box:
                            tmp_next_item_xy = (
                                table.bounding_box.lry - 1.0
                                if item_type == LayoutLabel.ROW
                                else table.bounding_box.lrx - 1.0
                            )

                    new_embedding_box = BoundingBox(
                        ulx=box.ulx if item_type == LayoutLabel.ROW else tmp_item_xy,
                        uly=tmp_item_xy if item_type == LayoutLabel.ROW else box.uly,
                        lrx=box.lrx if item_type == LayoutLabel.ROW else tmp_next_item_xy,
                        lry=tmp_next_item_xy if item_type == LayoutLabel.ROW else box.lry,
                        absolute_coords=True,
                    )
                    item.bounding_box = new_embedding_box

                    tmp_item_xy = tmp_next_item_xy

    return image


def row_col_cell_ids(tiling: list[list[int]]) -> list[tuple[int, int, int]]:
    """
    Infers absolute rows and columns for every cell from the tiling of a table.

    Args:
        tiling: A list of lists of tiling of a table as returned from the `_tile_table`.

    Returns:
        A list of `3-tuples` with row number, column number, and cell id.
    """
    indices = sorted(
        [(i + 1, j + 1, cell_id) for i, row in enumerate(tiling) for j, cell_id in enumerate(row)], key=lambda x: x[2]
    )
    seen = set()
    rows_col_cell_ids = [(a, b, c) for a, b, c in indices if not (c in seen or seen.add(c))]  # type: ignore

    return rows_col_cell_ids


def embedding_in_image(dp: Image, html: list[str], categories_name_as_key: dict[ObjectTypes, int]) -> Image:
    """
    Generating an image that resembles the output of an analyzer. The layout of the image is a table spanning the full
    page, i.e. there is one table image annotation. Moreover, the table annotation has an image, with cells as image
    annotations.

    Args:
        dp: Image html: List with html tags. categories_name_as_key: Category dictionary with all possible annotations.

    Returns:
        Image
    """
    image = Image(file_name=dp.file_name, location=dp.location, external_id=dp.image_id + "image")
    image.image = dp.image
    image.set_width_height(dp.width, dp.height)
    table_ann = ImageAnnotation(
        category_name=LayoutLabel.TABLE,
        category_id=categories_name_as_key[LayoutLabel.TABLE],
        bounding_box=BoundingBox(absolute_coords=True, ulx=0.0, uly=0.0, lrx=dp.width, lry=dp.height),
    )
    image.dump(table_ann)
    image.image_ann_to_image(table_ann.annotation_id, True)

    # will check if header is in category. Will then manipulate html in order to remove header and if necessary body
    # node.
    html.insert(0, "<table>")
    html.append("</table>")
    if CellLabel.COLUMN_HEADER not in categories_name_as_key:
        html.remove("<thead>")
        html.remove("</thead>")
        if "<tbody>" in html and "</tbody>" in html:
            html.remove("<tbody>")
            html.remove("</tbody>")

    html_ann = ContainerAnnotation(category_name=TableKey.HTML, value=ReferencePayload(content=html))
    table_ann.dump_sub_category(TableKey.HTML, html_ann)
    # the table view reads the number of rows and columns from the table image
    assert table_ann.image
    table_ann.image.summary = dp.summary
    for ann in dp.get_annotation():
        image.dump(ann)
        assert table_ann.image
        table_ann.image.dump(ann)  # pylint:disable=E1101
        table_ann.dump_relationship(RelationshipKey.CHILD, ann.annotation_id)

    return image


def pub_to_image_uncur(  # pylint: disable=R0914
    dp: PubtabnetDict,
    categories_name_as_key: dict[ObjectTypes, int],
    load_image: bool,
    fake_score: bool,
    rows_and_cols: bool,
    dd_pipe_like: bool,
    is_fintabnet: bool,
    pubtables_like: bool,
) -> Optional[Image]:
    """
    Map a datapoint of annotation structure as given in the Pubtabnet dataset to an Image structure.
    <https://github.com/ibm-aur-nlp/PubTabNet>

    Args:
        dp: A datapoint in serialized Pubtabnet format.
        categories_name_as_key: A dict of categories, e.g. `DatasetCategories.get_categories(name_as_key=True)`
        load_image: If `True` it will load image to `Image.image`
        fake_score: If dp does not contain a score, a fake score with uniform random variables in (0,1)
                       will be added.
        rows_and_cols: If set to `True`, synthetic `ITEM` ImageAnnotations will be added.  Each item has a
                          sub-category "row_col" that is equal to `ROW` or `COL`.
        dd_pipe_like: This will generate an image identical to the output of the dd analyzer (e.g. table and words
                         annotations as well as sub annotations and relationships will be generated)
        is_fintabnet: Set `True`, if this mapping is used for generating Fintabnet datapoints.
        pubtables_like: Set `True`, the area covering the table will be tiled with non overlapping rows and columns
                           without leaving empty space
    Returns:
        Image
    """

    if dd_pipe_like:
        assert load_image, load_image

    idx = dp.get("imgid")
    if not idx:
        idx = dp.get("table_id", "")

    with MappingContextManager(str(idx) + " is malformed") as transforming_context:
        html = dp["html"]["structure"]["tokens"]
        index_cells = _cell_token(html)
        col_spans = _item_spans(html, index_cells, "colspan")
        row_spans = _item_spans(html, index_cells, "rowspan")
        number_of_rows = len(col_spans)
        number_of_cols = sum(col_spans[0])
        _has_header = html[0] == "<thead>"

        if _has_header:
            end_of_header = _end_of_header(html)

        tiling = tile_table(row_spans, col_spans)

        rows_cols_cell_ids = row_col_cell_ids(tiling)
        number_of_cells = len(rows_cols_cell_ids)
        col_spans = list(itertools.chain(*col_spans))  # type: ignore
        row_spans = list(itertools.chain(*row_spans))  # type: ignore

    if transforming_context.context_error:
        return None

    with MappingContextManager(str(idx)) as mapping_context:
        max_rs, max_cs = 0, 0
        # every cell opens with "<td>" or, if it has a row or column span, with ">"
        cell_starts = [i for i, tag in enumerate(html) if tag in ("<td>", ">")]
        if idx is None:
            raise TypeError("imgid is None but must be a string")

        image = Image(file_name=os.path.split(dp["filename"])[1], location=dp["filename"], external_id=idx)

        if is_file_extension(dp["filename"], ".png"):
            np_image = load_image_from_file(dp["filename"])
        if is_file_extension(dp["filename"], ".pdf"):
            pdf_bytes = load_bytes_from_pdf_file(dp["filename"])
            np_image = convert_pdf_bytes_to_np_array_v2(pdf_bytes, dpi=200)
            dp = _convert_boxes(dp, np_image.shape[0])

        if load_image and np_image is not None:
            image.image = np_image
        elif np_image is not None:
            image.set_width_height(np_image.shape[1], np_image.shape[0])

        table_ann: Optional[ImageAnnotation] = None
        if is_fintabnet:  # cannot use for synthetic table ann creation
            table_ann = _get_table_annotation(dp, categories_name_as_key[LayoutLabel.TABLE])
            image.dump(table_ann)

        for idx, (row_col_cell_id, cell, row_span, col_span) in enumerate(
            zip(rows_cols_cell_ids[::-1], dp["html"]["cells"][::-1], row_spans[::-1], col_spans[::-1])
        ):
            row_number, col_number, cell_id = row_col_cell_id[0], row_col_cell_id[1], row_col_cell_id[2]

            if "bbox" in cell:  # empty cells have no box
                ulx, uly, lrx, lry = list(map(float, cell["bbox"]))
                cell_bounding_box = BoundingBox(absolute_coords=True, ulx=ulx, uly=uly, lrx=lrx, lry=lry)
                cell_ann = ImageAnnotation(
                    category_name=LayoutLabel.CELL,
                    bounding_box=cell_bounding_box,
                    category_id=categories_name_as_key[LayoutLabel.CELL],
                    score=maybe_get_fake_score(fake_score),
                )
                cell_ann.dump_sub_category(
                    CellKey.ROW_NUMBER,
                    CategoryAnnotation(category_name=CellKey.ROW_NUMBER, category_id=row_number),
                    image.image_id,
                )
                cell_ann.dump_sub_category(
                    CellKey.COLUMN_NUMBER,
                    CategoryAnnotation(category_name=CellKey.COLUMN_NUMBER, category_id=col_number),
                    image.image_id,
                )
                cell_ann.dump_sub_category(
                    CellKey.ROW_SPAN,
                    CategoryAnnotation(category_name=CellKey.ROW_SPAN, category_id=row_span),
                    image.image_id,
                )
                cell_ann.dump_sub_category(
                    CellKey.COLUMN_SPAN,
                    CategoryAnnotation(category_name=CellKey.COLUMN_SPAN, category_id=col_span),
                    image.image_id,
                )
                if (
                    cell_ann.get_sub_category(CellKey.ROW_SPAN).category_id > 1
                    or cell_ann.get_sub_category(CellKey.COLUMN_SPAN).category_id > 1
                ):
                    cell_ann.dump_sub_category(
                        CellLabel.SPANNING,
                        CategoryAnnotation(category_name=CellLabel.SPANNING),
                        image.image_id,
                    )
                else:
                    cell_ann.dump_sub_category(
                        CellLabel.SPANNING,
                        CategoryAnnotation(category_name=LayoutLabel.CELL),
                        image.image_id,
                    )

                max_rs = max(max_rs, row_span)  # type: ignore
                max_cs = max(max_cs, col_span)  # type: ignore

                if _has_header:
                    category_name = CellLabel.COLUMN_HEADER if cell_id <= end_of_header else CellLabel.BODY
                    cell_ann.dump_sub_category(
                        CellLabel.COLUMN_HEADER, CategoryAnnotation(category_name=category_name), image.image_id
                    )
                image.dump(cell_ann)
                if table_ann is not None:
                    table_ann.dump_relationship(RelationshipKey.CHILD, cell_ann.annotation_id)

                if dd_pipe_like:
                    tokens = cell["tokens"]
                    if "<b>" in tokens and "</b>" in tokens:
                        tokens.remove("<b>")
                        tokens.remove("</b>")
                    text = "".join(tokens)
                    # we are not separating each word but view the full table content as one word
                    word = ImageAnnotation(
                        category_name=LayoutLabel.WORD,
                        category_id=categories_name_as_key[LayoutLabel.WORD],
                        bounding_box=cell_bounding_box,
                    )
                    text_container = ContainerAnnotation(category_name=WordKey.CHARACTERS, value=text)
                    word.dump_sub_category(WordKey.CHARACTERS, text_container)
                    reading_order = CategoryAnnotation(category_name=RelationshipKey.READING_ORDER, category_id=1)
                    word.dump_sub_category(RelationshipKey.READING_ORDER, reading_order)
                    image.dump(word)
                    cell_ann.dump_relationship(RelationshipKey.CHILD, word.annotation_id)

                    # cells are visited from last to first, so earlier positions do not move
                    ref = AnnotationRef(image_id=None, annotation_id=cell_ann.annotation_id)
                    html.insert(cell_starts[number_of_cells - idx - 1] + 1, ref)

        summary_ann = CategoryAnnotation(category_name=SummaryKey.SUMMARY)
        summary_ann.dump_sub_category(
            TableKey.NUMBER_OF_ROWS,
            CategoryAnnotation(category_name=TableKey.NUMBER_OF_ROWS, category_id=number_of_rows),
            image.image_id,
        )
        summary_ann.dump_sub_category(
            TableKey.NUMBER_OF_COLUMNS,
            CategoryAnnotation(category_name=TableKey.NUMBER_OF_COLUMNS, category_id=number_of_cols),
            image.image_id,
        )
        summary_ann.dump_sub_category(
            TableKey.MAX_ROW_SPAN,
            CategoryAnnotation(category_name=TableKey.MAX_ROW_SPAN, category_id=max_rs),
            image.image_id,
        )
        summary_ann.dump_sub_category(
            TableKey.MAX_COL_SPAN,
            CategoryAnnotation(category_name=TableKey.MAX_COL_SPAN, category_id=max_cs),
            image.image_id,
        )
        image.summary = summary_ann

        if rows_and_cols or dd_pipe_like:
            image = _add_items(image, LayoutLabel.ROW, categories_name_as_key, pubtables_like)
            image = _add_items(image, LayoutLabel.COLUMN, categories_name_as_key, pubtables_like)

        if dd_pipe_like:
            image = embedding_in_image(image, html, categories_name_as_key)

    if mapping_context.context_error:
        return None
    return image


pub_to_image = curry(pub_to_image_uncur)  # using curry as decorator is not possible as picking will
# fail in multiprocessing
