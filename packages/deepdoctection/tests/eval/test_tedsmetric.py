# -*- coding: utf-8 -*-
# File: test_tedsmetric.py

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
Testing module eval.tedsmetric
"""

from types import SimpleNamespace

import pytest

from dd_core.dataflow import DataFromList
from dd_core.utils.file_utils import apted_available

if apted_available():
    from deepdoctection.eval.tedsmetric import TedsMetric, teds_metric


REQUIRES_APTED = pytest.mark.skipif(
    not apted_available(),
    reason="Requires Apted to be installed",
)


@REQUIRES_APTED
def test_teds_metric_returns_correct_distance() -> None:
    """
    teds returns score of 1.0 when comparing identical html strings
    """

    html_str = "<table><tr><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td></tr></table>"
    results, number_results = teds_metric([html_str], [html_str], False)  # pylint:disable=E0606

    assert number_results == 1
    assert results == 1.0


@REQUIRES_APTED
@pytest.mark.parametrize(
    "gt_row, pred_row, expected",
    [
        ('<td colspan="2">a</td><td>b</td>', "<td colspan=2>a</td><td>b</td>", 1.0),
        ('<td colspan="2">a</td><td>b</td>', "<td colspan=3>a</td><td>b</td>", 2 / 3),
        ("<td>p&lt;0.05</td><td>R&amp;D</td>", "<td>p<0.05</td><td>R&D</td>", 1.0),
        ("<td>p<0.05</td><td>R&D</td>", "<td>p<0.01</td><td>R&D</td>", 1 - 1 / 6 / 3),
    ],
)
def test_teds_metric_scores_html_that_is_not_valid_xml(gt_row: str, pred_row: str, expected: float) -> None:
    """
    Tables are scored if they have spans without quotes or a plain < or & in the text, as `Table.html` returns them
    """

    gt_html, pred_html = (f"<table><tr>{row}</tr></table>" for row in (gt_row, pred_row))
    results, number_results = teds_metric([gt_html], [pred_html], False)

    assert number_results == 1
    assert results == pytest.approx(expected)


@REQUIRES_APTED
def test_teds_metric_dump_pairs_tables_page_by_page() -> None:
    """
    A table the prediction misses is paired with an empty prediction instead of shifting every later
    ground truth table onto the prediction of another page
    """

    def page(image_id: str, *cells: str) -> SimpleNamespace:
        tables = [SimpleNamespace(html=f"<table><tr><td>{cell}</td></tr></table>") for cell in cells]
        return SimpleNamespace(image_id=image_id, tables=tables)

    class PageTedsMetric(TedsMetric):  # pylint:disable=E0606
        """TedsMetric on pages that need no mapping"""

        mapper = staticmethod(lambda dp, *args: dp)

    dataflow_gt = DataFromList([page("a", "a1", "a2"), page("b", "b1")], shuffle=False)
    dataflow_pred = DataFromList([page("a", "a1"), page("b", "b1")], shuffle=False)

    gt_list, pred_list = PageTedsMetric.dump(dataflow_gt, dataflow_pred, None)  # type: ignore

    assert list(zip(gt_list, pred_list)) == [
        ("<table><tr><td>a1</td></tr></table>", "<table><tr><td>a1</td></tr></table>"),
        ("<table><tr><td>a2</td></tr></table>", ""),
        ("<table><tr><td>b1</td></tr></table>", "<table><tr><td>b1</td></tr></table>"),
    ]
