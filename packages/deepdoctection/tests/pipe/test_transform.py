# -*- coding: utf-8 -*-
# File: test_transform.py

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
Test suite for SimpleTransformService.

This module contains unit tests for the SimpleTransformService class, which
is designed to interact with an image transformer to manipulate data points
based on transformation predictions.

"""


from typing import Literal, Sequence
from unittest.mock import MagicMock

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from dd_core.datapoint.annotation import ImageAnnotation
from dd_core.datapoint.box import BoundingBox
from dd_core.datapoint.image import Image
from dd_core.utils.identifier import get_uuid_from_str
from dd_core.utils.object_types import LayoutLabel, ObjectTypes, PageKey
from dd_core.utils.transform import RotationTransform
from dd_core.utils.types import PixelValues, Requirement
from dd_core.utils.viz import viz_handler
from deepdoctection.extern.base import DetectionResult, DeterministicImageTransformer, ImageTransformer
from deepdoctection.pipe.transform import SimpleTransformService


class TestSimpleTransformService:
    """
    Test SimpleTransformService
    """

    def setup_method(self) -> None:
        """
        setup necessary components
        """

        self._transform_predictor = MagicMock(spec=ImageTransformer)
        self._transform_predictor.get_category_names = MagicMock(return_value=(PageKey.ANGLE,))
        self._transform_predictor.name = "mock_transform"
        self._transform_predictor.model_id = get_uuid_from_str(self._transform_predictor.name)[:8]
        detect_result = DetectionResult()
        detect_result.new_h = 794  # type: ignore
        detect_result.new_w = 596  # type: ignore
        self._transform_predictor.predict = MagicMock(return_value=detect_result)
        self.simple_transform = SimpleTransformService(self._transform_predictor)

    def test_pass_datapoint(self, dp_image: Image) -> None:
        """
        test pass_datapoint
        """

        # Arrange
        np_output_img = np.ones((794, 596, 3), dtype=np.uint8) * 255
        self._transform_predictor.transform_image = MagicMock(return_value=np_output_img)

        # Act
        dp = self.simple_transform.pass_datapoint(dp_image)

        # Assert
        assert_array_equal(dp.image, np_output_img)
        assert dp.width == 596
        assert dp.height == 794

    @staticmethod
    @pytest.mark.parametrize(
        "angle,expected_box",
        [
            (90, [10, 60, 30, 90]),
            (270, [70, 110, 90, 140]),
        ],
    )
    def test_pass_datapoint_rotates_annotations_with_original_dims(
        angle: Literal[90, 270], expected_box: list[int]
    ) -> None:
        """Test SimpleTransformService preserves original dimensions and transforms absolute and relative boxes"""

        class _StubRotator(ImageTransformer):
            @classmethod
            def get_requirements(cls) -> list[Requirement]:
                return []

            def __init__(self, rot_angle: Literal[90, 270]) -> None:
                self.name = "stub_rotator"
                self.model_id = get_uuid_from_str(self.name)[:8]
                self.rot_angle = rot_angle
                self.rotator = RotationTransform(360)

            def predict(self, np_img: PixelValues) -> DetectionResult:
                return DetectionResult(angle=self.rot_angle)

            def transform_image(self, np_img: PixelValues, specification: DetectionResult) -> PixelValues:
                return viz_handler.rotate_image(np_img, specification.angle)  # type: ignore

            def transform_coords(self, detect_results: Sequence[DetectionResult]) -> Sequence[DetectionResult]:
                if detect_results and detect_results[0].angle:
                    self.rotator.set_angle(detect_results[0].angle)  # type: ignore
                    self.rotator.set_image_width(detect_results[0].image_width)  # type: ignore
                    self.rotator.set_image_height(detect_results[0].image_height)  # type: ignore
                    transformed = self.rotator.apply_coords(
                        np.asarray([dr.box for dr in detect_results], dtype=np.float32)
                    )
                    for idx, dr in enumerate(detect_results):
                        dr.box = transformed[idx, :].tolist()
                return detect_results

            def get_category_names(self) -> tuple[ObjectTypes, ...]:
                return (PageKey.ANGLE,)

        dp = Image(file_name="rot.png")
        dp.image = np.zeros((100, 200, 3), dtype=np.uint8)
        dp.dump(
            ImageAnnotation(
                category_name=LayoutLabel.TEXT,
                bounding_box=BoundingBox(absolute_coords=True, ulx=110, uly=10, lrx=140, lry=30),
            )
        )
        dp.dump(
            ImageAnnotation(
                category_name=LayoutLabel.TITLE,
                bounding_box=BoundingBox(absolute_coords=False, ulx=0.55, uly=0.1, lrx=0.70, lry=0.3),
            )
        )

        service = SimpleTransformService(_StubRotator(angle))
        out = service.pass_datapoint(dp)
        anns = out.get_annotation()
        assert len(anns) == 2
        for ann in anns:
            assert ann.bounding_box is not None
            assert ann.bounding_box.to_list(mode="xyxy") == expected_box

    @staticmethod
    def test_pass_datapoint_with_deterministic_rotation_transformer() -> None:
        """Test SimpleTransformService with DeterministicImageTransformer(RotationTransform(90))"""

        class _DeterministicRotator(DeterministicImageTransformer):
            @classmethod
            def get_requirements(cls) -> list[Requirement]:
                return []

            def predict(self, np_img: PixelValues) -> DetectionResult:
                return DetectionResult(angle=90)

            def get_category_names(self) -> tuple[ObjectTypes, ...]:
                return (PageKey.ANGLE,)

        dp = Image(file_name="det_rot.png")
        dp.image = np.zeros((100, 200, 3), dtype=np.uint8)
        dp.dump(
            ImageAnnotation(
                category_name=LayoutLabel.TEXT,
                bounding_box=BoundingBox(absolute_coords=True, ulx=110, uly=10, lrx=140, lry=30),
            )
        )

        service = SimpleTransformService(_DeterministicRotator(RotationTransform(90)))
        out = service.pass_datapoint(dp)
        anns = out.get_annotation()
        assert len(anns) == 1
        assert anns[0].bounding_box is not None
        assert anns[0].bounding_box.to_list(mode="xyxy") == [10, 60, 30, 90]
