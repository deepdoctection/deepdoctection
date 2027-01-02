# -*- coding: utf-8 -*-
# File: test_record_align.py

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
Unit tests for `deepdoctection.eval.record_align`.

`bag_similarity`, `align` and `field_counts` are tested first as pure functions on small synthetic
records, mirroring the examples in their own docstrings. The `eval_doc` fixture document then supplies a
real, resolved `structured_output` (an `accountHolder`/`balances`/`bookings` bank statement extraction)
to exercise the same functions on realistic, nested data. Finally the `RecordAlignMetric` family is
tested end to end against a `CustomDataset` built from the same document, mirroring the `accmetric`
tests: a datapoint evaluated against itself returns a perfect score.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from dd_core.dataflow import MapData
from dd_core.datapoint.annotation import ContainerAnnotation
from dd_core.datapoint.image import Image
from dd_core.utils.object_types import get_type
from deepdoctection.eval.record_align import (
    Counts,
    RecordAlignF1Metric,
    RecordAlignF1MetricMicro,
    RecordAlignMetric,
    RecordAlignPrecisionMetric,
    RecordAlignPrecisionMetricMicro,
    RecordAlignRecallMetric,
    RecordAlignRecallMetricMicro,
    align,
    bag_similarity,
    field_counts,
)

try:
    from dd_datasets.base import CustomDataset
except ImportError:
    CustomDataset = None  # type: ignore

try:
    from dd_datasets.doc_factory import DocumentDatasetFactory
except ImportError:
    DocumentDatasetFactory = None  # type: ignore


class TestCounts:
    """
    Test `Counts.precision`, `.recall` and `.f1`
    """

    @staticmethod
    def test_counts_properties_for_mismatch() -> None:
        """
        One false positive and one false negative yields zero precision, recall and f1
        """

        # Act & Assert
        counts = Counts(tp=0, fp=1, fn=1)
        assert counts.precision == 0.0
        assert counts.recall == 0.0
        assert counts.f1 == 0.0

    @staticmethod
    def test_counts_add() -> None:
        """
        `Counts` are summed component wise
        """

        # Act & Assert
        assert Counts(1, 2, 3) + Counts(1, 1, 1) == Counts(tp=2, fp=3, fn=4)


class TestBagSimilarity:
    """
    Test `bag_similarity`
    """

    @staticmethod
    def test_bag_similarity_partial_overlap() -> None:
        """
        Two records sharing one of two values score 0.5
        """

        # Arrange
        gt = {"amount": ["450,00-"], "postings": [{"postingType": ["net"]}]}
        pred = {"amount": ["450,00-"], "postings": []}

        # Act & Assert
        assert bag_similarity(gt, pred) == 0.5

    @staticmethod
    def test_bag_similarity_identical_records() -> None:
        """
        A record compared against itself scores 1.0
        """

        # Arrange
        record = {"amount": ["1,00-"], "iban": ["DE95"]}

        # Act & Assert
        assert bag_similarity(record, record) == 1.0

    @staticmethod
    def test_bag_similarity_no_common_value() -> None:
        """
        Two records without a single common value score 0.0
        """

        # Arrange
        gt = {"amount": ["1,00-"]}
        pred = {"amount": ["2,00-"]}

        # Act & Assert
        assert bag_similarity(gt, pred) == 0.0


class TestAlign:
    """
    Test `align`
    """

    @staticmethod
    def test_align_pairs_by_content_not_position() -> None:
        """
        Records are paired by content: the best matching pair need not sit at the same index
        """

        # Arrange
        gt = [{"amount": ["1,00-"]}, {"amount": ["2,00-"]}]
        pred = [{"amount": ["2,00-"]}, {"amount": ["9,00-"]}]

        # Act
        pairs, unmatched_gt, unmatched_pred = align(gt, pred)

        # Assert
        assert pairs == [(1, 0)]
        assert unmatched_gt == [0]
        assert unmatched_pred == [1]

    @staticmethod
    def test_align_repeated_values_and_empty_records() -> None:
        """Count repeated values per field and keep the empty-record match."""
        repeated = {"items": [{"id": "A"}, {"id": "A"}, {"id": "B"}]}
        gt = [repeated, {}, {"amount": "A"}]
        pred = [{}, {"items": [{"id": "A"}, {"id": "B"}]}, repeated, {"other": "A"}]

        assert align(gt, pred) == ([(0, 2), (1, 0)], [2], [1, 3])
        assert align(gt, pred[:2], min_similarity=0.7) == ([(1, 0)], [0, 2], [1])
        assert align(gt, pred[:2], min_similarity=0.6) == ([(0, 1), (1, 0)], [2], [])

    @staticmethod
    def test_align_one_side_empty() -> None:
        """
        Every record on the non-empty side is reported unmatched
        """

        # Arrange
        gt = [{"amount": ["1,00-"]}, {"amount": ["2,00-"]}]

        # Act
        pairs, unmatched_gt, unmatched_pred = align(gt, [])

        # Assert
        assert pairs == []
        assert unmatched_gt == [0, 1]
        assert unmatched_pred == []

    @staticmethod
    def test_align_below_min_similarity_stays_unmatched() -> None:
        """
        A pair without any common value is reported as one missing and one spurious record instead of
        as a badly matched pair
        """

        # Arrange
        gt = [{"amount": ["1,00-"]}]
        pred = [{"amount": ["9,00-"]}]

        # Act
        pairs, unmatched_gt, unmatched_pred = align(gt, pred)

        # Assert
        assert pairs == []
        assert unmatched_gt == [0]
        assert unmatched_pred == [0]


class TestFieldCounts:
    """
    Test `field_counts`
    """

    @staticmethod
    def test_field_counts_flat_dict() -> None:
        """
        One matching and one mismatching leaf yield one `Counts` per field path
        """

        # Arrange
        gt = {"amount": "1,00-", "iban": "DE95"}
        pred = {"amount": "1,00-", "iban": "DE96"}

        # Act & Assert
        assert field_counts(gt, pred) == {
            "amount": Counts(tp=1, fp=0, fn=0),
            "iban": Counts(tp=0, fp=1, fn=1),
        }

    @staticmethod
    def test_field_counts_missing_record_only_costs_its_own_values() -> None:
        """
        A missing record in a list of records costs only its own field values, the following record is
        not shifted against the wrong partner
        """

        # Arrange
        gt = {"bookings": [{"amount": ["1,00-"]}, {"amount": ["2,00-"]}]}
        pred = {"bookings": [{"amount": ["2,00-"]}]}

        # Act
        counts = field_counts(gt, pred)

        # Assert
        assert counts == {"bookings.amount": Counts(tp=1, fp=0, fn=1)}


class TestFieldCountsOnRealStructuredOutput:
    """
    Test `field_counts`, `bag_similarity` and `align` on the resolved `structured_output` of the
    `eval_doc` fixture document
    """

    @staticmethod
    def test_field_counts_perfect_match_against_itself(eval_doc_structured_output: dict[str, Any]) -> None:
        """
        The real structured output evaluated against itself has no false positives or false negatives
        """

        # Act
        counts = field_counts(eval_doc_structured_output, eval_doc_structured_output)

        # Assert
        assert counts
        assert all(entry.fp == 0 and entry.fn == 0 for entry in counts.values())

    @staticmethod
    def test_field_counts_detects_dropped_booking_and_changed_value(
        eval_doc_structured_output: dict[str, Any],
    ) -> None:
        """
        Dropping one booking from the prediction only charges that booking's own fields, and a changed
        value is counted as exactly one false positive/false negative pair
        """

        # Arrange
        gt = eval_doc_structured_output
        pred = copy.deepcopy(gt)
        pred["bookings"].pop(2)
        pred["balances"]["closingBalance"] = [None, "999,99-EUR"]

        # Act
        counts = field_counts(gt, pred)

        # Assert
        assert counts["balances.closingBalance"] == Counts(tp=0, fp=1, fn=1)
        assert counts["bookings.amount"] == Counts(tp=4, fp=0, fn=1)
        assert counts["bookings.bookingDate"] == Counts(tp=4, fp=0, fn=1)
        assert counts["bookings.description"] == Counts(tp=5, fp=0, fn=1)
        assert counts["bookings.valueDate"] == Counts(tp=2, fp=0, fn=1)

        unaffected_paths = {
            path
            for path in counts
            if path
            not in {
                "balances.closingBalance",
                "bookings.amount",
                "bookings.bookingDate",
                "bookings.description",
                "bookings.valueDate",
            }
        }
        assert all(counts[path].fp == 0 and counts[path].fn == 0 for path in unaffected_paths)

    @staticmethod
    def test_align_pairs_bookings_by_content_after_one_is_dropped(
        eval_doc_structured_output: dict[str, Any],
    ) -> None:
        """
        Removing a booking in the middle of the list does not shift every following booking against the
        wrong partner: `align` still pairs each remaining booking with its true counterpart
        """

        # Arrange
        gt_bookings = eval_doc_structured_output["bookings"]
        pred_bookings = copy.deepcopy(gt_bookings)
        removed_index = 2
        pred_bookings.pop(removed_index)

        # Act
        pairs, unmatched_gt, unmatched_pred = align(gt_bookings, pred_bookings)

        # Assert
        assert unmatched_gt == [removed_index]
        assert unmatched_pred == []

        for gt_index, pred_index in pairs:
            assert bag_similarity(gt_bookings[gt_index], pred_bookings[pred_index]) == 1.0


def _drop_balances(dp: Image) -> Image:
    """Removes the `balances` field from a page's `structured_output`, simulating a missed field."""
    sub_cat = dp.summary.get_sub_category(get_type("structured_output"))
    mutated_value = copy.deepcopy(sub_cat.value)  # type: ignore
    mutated_value.pop("balances", None)
    dp.summary.pop_sub_category(get_type("structured_output"))
    dp.summary.dump_sub_category(
        get_type("structured_output"),
        ContainerAnnotation(category_name=get_type("structured_output"), value=mutated_value),
    )
    return dp


@pytest.mark.skipif(
    CustomDataset is None or DocumentDatasetFactory is None,
    reason="dd_datasets is not installed; CustomDataset or DocumentDatasetFactory unavailable",
)
class TestRecordAlignMetric:
    """
    Test the `RecordAlignMetric` family end to end against a `CustomDataset` built from the `eval_doc`
    fixture document, comparing `structured_output` - the only thing `RecordAlignMetric` evaluates.
    """

    @staticmethod
    def _reset(metric_cls: type[RecordAlignMetric]) -> None:
        metric_cls._summary_sub_cats = None  # pylint: disable=W0212

    @staticmethod
    def test_f1_metric_returns_perfect_score_against_itself(eval_doc_dataset: CustomDataset) -> None:
        """
        When testing a dataflow against itself, every structured_output field reaches an F1 of 1.0
        """

        # Arrange
        RecordAlignF1Metric.set_categories(summary_sub_category_names="structured_output")
        dataflow_gt = eval_doc_dataset.dataflow_builder.build(mode="image")
        dataflow_pred = eval_doc_dataset.dataflow_builder.build(mode="image")

        # Act
        output = RecordAlignF1Metric.get_distance(dataflow_gt, dataflow_pred, eval_doc_dataset.dataflow.categories)

        # Assert
        assert output
        assert all(row["val"] == 1.0 for row in output)
        assert len(output) == 13

        # Clean-up
        TestRecordAlignMetric._reset(RecordAlignF1Metric)

    @staticmethod
    def test_precision_recall_f1_isolate_the_missed_field(eval_doc_dataset: CustomDataset) -> None:
        """
        A prediction that drops the whole `balances` field scores 0.0 on `balances.openingBalance` and
        `balances.closingBalance` only, every other field is unaffected
        """

        # Arrange
        categories = eval_doc_dataset.dataflow.categories
        changed = {"structured_output.balances.closingBalance", "structured_output.balances.openingBalance"}

        # Act
        RecordAlignPrecisionMetric.set_categories(summary_sub_category_names="structured_output")
        dataflow_gt = eval_doc_dataset.dataflow_builder.build(mode="image")
        dataflow_pred = MapData(eval_doc_dataset.dataflow_builder.build(mode="image"), _drop_balances)
        precision = RecordAlignPrecisionMetric.get_distance(dataflow_gt, dataflow_pred, categories)
        TestRecordAlignMetric._reset(RecordAlignPrecisionMetric)

        RecordAlignRecallMetric.set_categories(summary_sub_category_names="structured_output")
        dataflow_gt = eval_doc_dataset.dataflow_builder.build(mode="image")
        dataflow_pred = MapData(eval_doc_dataset.dataflow_builder.build(mode="image"), _drop_balances)
        recall = RecordAlignRecallMetric.get_distance(dataflow_gt, dataflow_pred, categories)
        TestRecordAlignMetric._reset(RecordAlignRecallMetric)

        RecordAlignF1Metric.set_categories(summary_sub_category_names="structured_output")
        dataflow_gt = eval_doc_dataset.dataflow_builder.build(mode="image")
        dataflow_pred = MapData(eval_doc_dataset.dataflow_builder.build(mode="image"), _drop_balances)
        f1 = RecordAlignF1Metric.get_distance(dataflow_gt, dataflow_pred, categories)

        # Assert
        for output in (precision, recall, f1):
            by_key = {str(row["key"]): row["val"] for row in output}
            assert by_key["structured_output.balances.closingBalance"] == 0.0
            assert by_key["structured_output.balances.openingBalance"] == 0.0
            unaffected = {key: val for key, val in by_key.items() if key not in changed}
            assert unaffected
            assert all(val == 1.0 for val in unaffected.values())

        # Clean-up
        TestRecordAlignMetric._reset(RecordAlignF1Metric)

    @staticmethod
    def test_micro_variants_average_over_all_fields(eval_doc_dataset: CustomDataset) -> None:
        """
        The micro variants report a single row that averages counts over all fields instead of one row
        per field
        """

        # Arrange
        categories = eval_doc_dataset.dataflow.categories

        def build_pred() -> Any:
            return MapData(eval_doc_dataset.dataflow_builder.build(mode="image"), _drop_balances)

        # Act
        RecordAlignPrecisionMetricMicro.set_categories(summary_sub_category_names="structured_output")
        precision = RecordAlignPrecisionMetricMicro.get_distance(
            eval_doc_dataset.dataflow_builder.build(mode="image"), build_pred(), categories
        )
        TestRecordAlignMetric._reset(RecordAlignPrecisionMetricMicro)

        RecordAlignRecallMetricMicro.set_categories(summary_sub_category_names="structured_output")
        recall = RecordAlignRecallMetricMicro.get_distance(
            eval_doc_dataset.dataflow_builder.build(mode="image"), build_pred(), categories
        )
        TestRecordAlignMetric._reset(RecordAlignRecallMetricMicro)

        RecordAlignF1MetricMicro.set_categories(summary_sub_category_names="structured_output")
        f1 = RecordAlignF1MetricMicro.get_distance(
            eval_doc_dataset.dataflow_builder.build(mode="image"), build_pred(), categories
        )

        # Assert
        assert precision == [{"key": "total", "val": 1.0, "num_samples": 31}]
        assert recall == [{"key": "total", "val": pytest.approx(29 / 31), "num_samples": 31}]
        assert f1 == [{"key": "total", "val": pytest.approx(58 / 60), "num_samples": 31}]

        # Clean-up
        TestRecordAlignMetric._reset(RecordAlignF1MetricMicro)
