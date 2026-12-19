# -*- coding: utf-8 -*-
# File: test_transform.py

# Copyright 2022 Dr. Janis Meyer. All rights reserved.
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
Testing the module utils.transform
"""

from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray

from dd_core.utils.transform import (
    InferenceResize,
    PadTransform,
    ResizeTransform,
    RotationTransform,
    box_to_point4,
    normalize_image,
    pad_image,
    point4_to_box,
)
from dd_core.utils.viz import VizPackageHandler, viz_handler


class TestBoxToPoint4:
    """Test box_to_point4"""

    @staticmethod
    @pytest.mark.parametrize(
        "boxes,expected_shape",
        [
            (np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32), (4, 2)),
            (np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]], dtype=np.float32), (8, 2)),
        ],
    )
    def test_box_to_point4_shape(boxes: NDArray[np.float32], expected_shape: tuple[int, int]) -> None:
        """Test box_to_point4 returns correct shape"""
        result = box_to_point4(boxes)
        assert result.shape == expected_shape


class TestPoint4ToBox:
    """Test point4_to_box"""

    @staticmethod
    @pytest.mark.parametrize(
        "points,expected_shape",
        [
            (np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=np.float32), (1, 4)),
            (
                np.array(
                    [
                        [0.0, 0.0],
                        [10.0, 0.0],
                        [10.0, 10.0],
                        [0.0, 10.0],
                        [5.0, 5.0],
                        [15.0, 5.0],
                        [15.0, 15.0],
                        [5.0, 15.0],
                    ],
                    dtype=np.float32,
                ),
                (2, 4),
            ),
        ],
    )
    def test_point4_to_box_shape(points: NDArray[np.float32], expected_shape: tuple[int, int]) -> None:
        """Test point4_to_box returns correct shape"""
        result = point4_to_box(points)
        assert result.shape == expected_shape


class TestResizeTransform:
    """Test ResizeTransform"""

    @staticmethod
    @pytest.mark.parametrize("h,w,new_h,new_w", [(100, 150, 50, 75), (100, 150, 200, 300)])
    def test_resize_transform_apply_image(np_image: NDArray[np.uint8], h: int, w: int, new_h: int, new_w: int) -> None:
        """Test ResizeTransform.apply_image"""
        transform = ResizeTransform(h, w, new_h, new_w, "VIZ")
        result = transform.apply_image(np_image)
        assert result.shape[:2] == (new_h, new_w)

    @staticmethod
    def test_resize_transform_area_maps_to_torch_area() -> None:
        """Test ResizeTransform maps the backend-neutral AREA to torch area"""
        assert ResizeTransform(100, 150, 50, 75, "AREA").torch_interp == "area"

    @staticmethod
    @pytest.mark.parametrize("h,w,new_h,new_w", [(100, 150, 50, 75)])
    def test_resize_transform_apply_coords(coords: NDArray[np.float32], h: int, w: int, new_h: int, new_w: int) -> None:
        """Test ResizeTransform.apply_coords"""
        transform = ResizeTransform(h, w, new_h, new_w, "VIZ")
        result = transform.apply_coords(coords.copy())
        assert result.shape == coords.shape
        # Check scaling is applied
        assert not np.array_equal(result, coords)

    @staticmethod
    @pytest.mark.parametrize("columns", [2, 4])
    def test_resize_points_and_box_corners(columns: int) -> None:
        """Apply different x and y scales to points and to both corners of each box."""
        transform = ResizeTransform(100, 150, 200, 75, "VIZ")
        coords = np.array([[10, 20, 60, 40], [0, 0, 150, 100]], dtype=np.float32)[:, :columns]
        resized = np.array([[5, 40, 30, 80], [0, 0, 75, 200]], dtype=np.float32)[:, :columns]

        np.testing.assert_allclose(transform.apply_coords(coords.copy()), resized)
        np.testing.assert_allclose(transform.inverse_apply_coords(resized.copy()), coords)

    @staticmethod
    @pytest.mark.parametrize(
        "h,w,new_h,new_w",
        [(100, 150, 50, 75), (100, 150, 200, 75), (100, 150, 37, 211), (64, 64, 64, 64)],
    )
    def test_resize_boxes_match_point4_path(h: int, w: int, new_h: int, new_w: int) -> None:
        """Resizing boxes directly gives the same result as resizing their four corner points."""
        transform = ResizeTransform(h, w, new_h, new_w, "VIZ")
        boxes = np.array([[10, 20, 60, 40], [0, 0, 150, 100], [75.5, 12.25, 149, 99]], dtype=np.float32)

        via_points = point4_to_box(transform.apply_coords(box_to_point4(boxes.copy())))
        inverse_via_points = point4_to_box(transform.inverse_apply_coords(box_to_point4(boxes.copy())))

        np.testing.assert_allclose(transform.apply_coords(boxes.copy()), via_points, rtol=1e-6)
        np.testing.assert_allclose(transform.inverse_apply_coords(boxes.copy()), inverse_via_points, rtol=1e-6)

    @staticmethod
    @pytest.mark.parametrize("h,w,new_h,new_w", [(100, 150, 200, 75), (100, 150, 37, 211)])
    def test_resize_boxes_round_trip(h: int, w: int, new_h: int, new_w: int) -> None:
        """Applying and inverting the resize returns the original boxes."""
        transform = ResizeTransform(h, w, new_h, new_w, "VIZ")
        boxes = np.array([[10, 20, 60, 40], [0, 0, 150, 100], [75.5, 12.25, 149, 99]], dtype=np.float32)

        round_trip = transform.inverse_apply_coords(transform.apply_coords(boxes.copy()))

        np.testing.assert_allclose(round_trip, boxes, rtol=1e-5)

    @staticmethod
    @pytest.mark.parametrize("h,w,new_h,new_w", [(100, 150, 50, 75), (100, 150, 200, 300)])
    def test_resize_full_image_box_matches_resized_image(
        np_image: NDArray[np.uint8], h: int, w: int, new_h: int, new_w: int
    ) -> None:
        """A box covering the whole image covers the whole resized image."""
        transform = ResizeTransform(h, w, new_h, new_w, "VIZ")
        resized_h, resized_w = transform.apply_image(np_image).shape[:2]

        result = transform.apply_coords(np.array([[0, 0, w, h]], dtype=np.float32))

        np.testing.assert_allclose(result, [[0, 0, resized_w, resized_h]])

    @staticmethod
    @pytest.mark.parametrize("columns", [2, 4])
    def test_resize_empty_coords(columns: int) -> None:
        """Empty coordinate arrays pass through with their shape unchanged."""
        transform = ResizeTransform(100, 150, 200, 75, "VIZ")
        coords = np.zeros((0, columns), dtype=np.float32)

        assert transform.apply_coords(coords.copy()).shape == (0, columns)
        assert transform.inverse_apply_coords(coords.copy()).shape == (0, columns)


class TestInferenceResize:
    """Test InferenceResize"""

    @staticmethod
    @pytest.mark.parametrize("short_edge,max_size", [(600, 1000), (800, 1333)])
    def test_inference_resize_get_transform(np_image: NDArray[np.uint8], short_edge: int, max_size: int) -> None:
        """Test InferenceResize.get_transform"""
        resize = InferenceResize(short_edge, max_size, "VIZ")
        transform = resize.get_transform(np_image)
        assert isinstance(transform, ResizeTransform)


class TestNormalizeImage:
    """Test normalize_image"""

    @staticmethod
    @pytest.mark.parametrize(
        "pixel_mean,pixel_std",
        [
            (np.array([0.485, 0.456, 0.406], dtype=np.float32), np.array([0.229, 0.224, 0.225], dtype=np.float32)),
        ],
    )
    def test_normalize_image(
        np_image: NDArray[np.uint8], pixel_mean: NDArray[np.float32], pixel_std: NDArray[np.float32]
    ) -> None:
        """Test normalize_image"""
        result = normalize_image(np_image, pixel_mean, pixel_std)
        assert result.shape == np_image.shape
        assert not np.array_equal(result, np_image)


class TestPadImage:
    """Test pad_image"""

    @staticmethod
    @pytest.mark.parametrize("top,right,bottom,left", [(10, 20, 10, 20), (5, 5, 5, 5)])
    def test_pad_image(np_image: NDArray[np.uint8], top: int, right: int, bottom: int, left: int) -> None:
        """Test pad_image"""
        result = pad_image(np_image, top, right, bottom, left)
        expected_h = np_image.shape[0] + top + bottom
        expected_w = np_image.shape[1] + left + right
        assert result.shape == (expected_h, expected_w, np_image.shape[2])


class TestPadTransform:
    """Test PadTransform"""

    @staticmethod
    @pytest.mark.parametrize("top,right,bottom,left", [(10, 20, 10, 20)])
    def test_pad_transform_apply_image(
        np_image: NDArray[np.uint8], top: int, right: int, bottom: int, left: int
    ) -> None:
        """Test PadTransform.apply_image"""
        transform = PadTransform(top, right, bottom, left)
        result = transform.apply_image(np_image)
        expected_h = np_image.shape[0] + top + bottom
        expected_w = np_image.shape[1] + left + right
        assert result.shape == (expected_h, expected_w, np_image.shape[2])

    @staticmethod
    @pytest.mark.parametrize("top,right,bottom,left", [(10, 20, 10, 20)])
    def test_pad_transform_apply_coords(
        coords: NDArray[np.float32], top: int, right: int, bottom: int, left: int
    ) -> None:
        """Test PadTransform.apply_coords"""
        transform = PadTransform(top, right, bottom, left)
        result = transform.apply_coords(coords.copy())
        assert result.shape == coords.shape

        assert result[0, 0] == coords[0, 0] + left
        assert result[0, 1] == coords[0, 1] + top


class TestRotationTransform:
    """Test RotationTransform"""

    @staticmethod
    @pytest.mark.parametrize("angle", [90, 180, 270])
    def test_rotation_transform_apply_image(np_image: NDArray[np.uint8], angle: Literal[90, 180, 270]) -> None:
        """Test RotationTransform.apply_image"""
        transform = RotationTransform(angle)
        result = transform.apply_image(np_image)
        assert result is not None
        if angle in [90, 270]:
            # Dimensions should swap
            assert result.shape[0] == np_image.shape[1]
            assert result.shape[1] == np_image.shape[0]
        else:
            # Dimensions should remain the same
            assert result.shape[:2] == np_image.shape[:2]

    @staticmethod
    @pytest.mark.parametrize("angle", [90, 180])
    def test_rotation_transform_apply_coords(coords: NDArray[np.float32], angle: Literal[90, 180]) -> None:
        """Test RotationTransform.apply_coords"""
        transform = RotationTransform(angle)
        transform.set_image_width(150)
        transform.set_image_height(100)
        result = transform.apply_coords(coords.copy())
        assert result.shape == coords.shape
        assert not np.array_equal(result, coords)

    @staticmethod
    @pytest.mark.parametrize(
        "angle,expected",
        [
            (90, np.array([[10.0, 60.0, 30.0, 90.0]], dtype=np.float32)),
            (180, np.array([[60.0, 70.0, 90.0, 90.0]], dtype=np.float32)),
            (270, np.array([[70.0, 110.0, 90.0, 140.0]], dtype=np.float32)),
            (360, np.array([[110.0, 10.0, 140.0, 30.0]], dtype=np.float32)),
        ],
    )
    def test_rotation_transform_coords_match_rotated_image_and_roundtrip(
        angle: Literal[90, 180, 270, 360], expected: NDArray[np.float32], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test RotationTransform.apply_coords and inverse_apply_coords on a non-square image"""
        # The cv2 rotation is off by one pixel for multiples of 90 degrees, so the pixel check runs with Pillow.
        monkeypatch.setattr(viz_handler, "pkg_func_dict", VizPackageHandler.PACKAGE_FUNCS["pillow"])
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        img[10:30, 110:140, :] = 255
        orig_box = np.array([[110.0, 10.0, 140.0, 30.0]], dtype=np.float32)

        transform = RotationTransform(angle)
        rot_img = transform.apply_image(img)
        ys, xs = np.where(rot_img[:, :, 0] > 128)
        pixel_box = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=np.float32)

        rotated_box = transform.apply_coords(orig_box.copy())
        assert np.array_equal(rotated_box, expected)
        assert np.array_equal(rotated_box, pixel_box)
        assert transform.image_width == 200
        assert transform.image_height == 100

        restored_box = transform.inverse_apply_coords(rotated_box.copy())
        assert np.array_equal(restored_box, orig_box)
        assert transform.image_width == 200
        assert transform.image_height == 100
