# -*- coding: utf-8 -*-
# File: test_viz.py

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
Testing the module utils.viz
"""

import base64
import struct
import zlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

from dd_core.utils.file_utils import opencv_available
from dd_core.utils.viz import VizPackageHandler, viz_handler

BACKENDS = [
    pytest.param("cv2", marks=pytest.mark.skipif(not opencv_available(), reason="OpenCV is not installed")),
    "pillow",
]


class TestVizHandlerReadWrite:
    """Test VizPackageHandler read/write operations"""

    @staticmethod
    def test_read_write_image(np_image: NDArray[np.uint8]) -> None:
        """Test reading and writing images"""

        with TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "test_image.png"
            viz_handler.write_image(tmp_path, np_image)
            assert tmp_path.exists()
            loaded_image = viz_handler.read_image(tmp_path)
            assert loaded_image.shape == np_image.shape


class TestVizHandlerEncode:
    """Test VizPackageHandler encode operations"""

    @staticmethod
    def test_encode(np_image: NDArray[np.uint8]) -> None:
        """Test encoding image to bytes"""

        result = viz_handler.encode(np_image)
        assert isinstance(result, bytes)
        assert len(result) > 0

    @staticmethod
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_encode_png_and_jpeg(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
        """Default encoding is PNG, image_format="jpeg" gives smaller JPEG bytes that decode to the same shape"""
        handler = _handler(monkeypatch, backend)
        noisy_image = np.random.default_rng(0).integers(0, 256, size=(120, 160, 3), dtype=np.uint8)

        png_bytes = handler.encode(noisy_image)
        jpeg_bytes = handler.encode(noisy_image, image_format="jpeg")
        jpeg_bytes_low = handler.encode(noisy_image, image_format="jpeg", quality=20)

        assert png_bytes.startswith(b"\x89PNG")
        assert jpeg_bytes.startswith(b"\xff\xd8")
        assert len(jpeg_bytes) < len(png_bytes)
        assert len(jpeg_bytes_low) < len(jpeg_bytes)
        assert handler.convert_bytes_to_np(jpeg_bytes).shape == noisy_image.shape

    @staticmethod
    @pytest.mark.parametrize(
        "kwargs,match",
        [({"image_format": "gif"}, "image_format"), ({"quality": 0}, "quality"), ({"quality": 101}, "quality")],
    )
    def test_encode_invalid_arguments(np_image: NDArray[np.uint8], kwargs: dict[str, Any], match: str) -> None:
        """Invalid image_format or quality raises ValueError"""
        with pytest.raises(ValueError, match=match):
            viz_handler.encode(np_image, **kwargs)


def _handler(monkeypatch: pytest.MonkeyPatch, backend: str) -> VizPackageHandler:
    monkeypatch.setenv("USE_DD_OPENCV", str(backend == "cv2"))
    monkeypatch.setenv("USE_DD_PILLOW", str(backend == "pillow"))
    return VizPackageHandler()


def _png_header(width: int, height: int) -> bytes:
    """PNG signature, IHDR and the start of an IDAT chunk, without any pixel data"""

    def chunk(chunk_type: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", zlib.crc32(chunk_type + data))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", b"\x00" * 8)


class TestVizHandlerGetImageSize:
    """Test VizPackageHandler get_image_size"""

    @staticmethod
    @pytest.mark.parametrize("image_format", ["png", "jpeg"])
    def test_get_image_size(image_format: str) -> None:
        """Returns (width, height) of encoded images"""
        image = np.zeros((40, 70, 3), dtype=np.uint8)
        image_bytes = viz_handler.encode(image, image_format=image_format)  # type: ignore[arg-type]
        assert viz_handler.get_image_size(image_bytes) == (70, 40)

    @staticmethod
    def test_get_image_size_reads_header_only() -> None:
        """Returns the size from the header of an image whose pixel data is missing"""
        assert viz_handler.get_image_size(_png_header(3000, 2000)) == (3000, 2000)

    @staticmethod
    def test_get_image_size_raises_for_non_image() -> None:
        """Raises for bytes that are not an image"""
        with pytest.raises(UnidentifiedImageError):
            viz_handler.get_image_size(b"not an image")


class TestVizHandlerConvertNpToB64:
    """Test VizPackageHandler convert_np_to_b64"""

    @staticmethod
    def test_convert_np_to_b64(np_image: NDArray[np.uint8]) -> None:
        """Test converting numpy array to base64 string"""

        result = viz_handler.convert_np_to_b64(np_image)
        assert isinstance(result, str)
        assert len(result) > 0


class TestVizHandlerConvertB64ToNp:
    """Test VizPackageHandler convert_b64_to_np"""

    @staticmethod
    def test_convert_b64_to_np(np_image: NDArray[np.uint8]) -> None:
        """Test converting base64 string to numpy array"""

        b64_str = viz_handler.convert_np_to_b64(np_image)
        result = viz_handler.convert_b64_to_np(b64_str)
        assert isinstance(result, np.ndarray)
        assert result.shape == np_image.shape
        assert np.array_equal(result, np_image)


class TestVizHandlerConvertBytesToNp:
    """Test VizPackageHandler convert_bytes_to_np"""

    @staticmethod
    def test_convert_bytes_to_np(np_image: NDArray[np.uint8]) -> None:
        """Test converting bytes to numpy array"""

        image_bytes = viz_handler.encode(np_image)
        result = viz_handler.convert_bytes_to_np(image_bytes)
        assert isinstance(result, np.ndarray)
        assert result.shape == np_image.shape
        assert np.array_equal(result, np_image)

    @staticmethod
    @pytest.mark.parametrize(
        "mode,pixel,expected",
        [
            ("RGB", (255, 64, 0), (0, 64, 255)),
            ("RGBA", (255, 64, 0, 127), (0, 64, 255)),
            ("L", 37, (37, 37, 37)),
        ],
    )
    def test_pillow_decodes_bgr(
        monkeypatch: pytest.MonkeyPatch,
        mode: str,
        pixel: int | tuple[int, int, int] | tuple[int, int, int, int],
        expected: tuple[int, int, int],
    ) -> None:
        """Pillow decodes bytes and base64 input into 3 channel BGR arrays"""
        monkeypatch.setenv("USE_DD_OPENCV", "False")
        monkeypatch.setenv("USE_DD_PILLOW", "True")
        handler = VizPackageHandler()
        buffer = BytesIO()
        Image.new(mode, (1, 1), pixel).save(buffer, format="PNG")
        data = buffer.getvalue()
        expected_image = np.array([[expected]], dtype=np.uint8)

        np.testing.assert_array_equal(handler.convert_bytes_to_np(data), expected_image)
        np.testing.assert_array_equal(handler.convert_b64_to_np(base64.b64encode(data).decode("ascii")), expected_image)


class TestVizHandlerResize:
    """Test VizPackageHandler resize"""

    @staticmethod
    @pytest.mark.parametrize("width,height,interpolation", [(75, 50, "VIZ"), (200, 300, "VIZ")])
    def test_resize(np_image: NDArray[np.uint8], width: int, height: int, interpolation: str) -> None:
        """Test resizing image"""

        result = viz_handler.resize(np_image, width, height, interpolation)
        assert result.shape[:2] == (height, width)

    @staticmethod
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_resize_area(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
        """AREA works with both backends and keeps the color of a constant image when downscaling"""
        handler = _handler(monkeypatch, backend)
        image = np.full((400, 600, 3), (10, 120, 230), dtype=np.uint8)

        result = handler.resize(image, 60, 40, "AREA")

        assert result.shape == (40, 60, 3)
        np.testing.assert_array_equal(result, np.full((40, 60, 3), (10, 120, 230), dtype=np.uint8))


class TestVizHandlerGetTextSize:
    """Test VizPackageHandler get_text_size"""

    @staticmethod
    @pytest.mark.parametrize("text,font_scale", [("test", 1.0), ("longer text", 2.0)])
    def test_get_text_size(text: str, font_scale: float) -> None:
        """Test getting text size"""

        width, height = viz_handler.get_text_size(text, font_scale)
        assert isinstance(width, int)
        assert isinstance(height, int)
        assert width > 0
        assert height > 0


class TestVizHandlerRotateImage:
    """Test VizPackageHandler rotate_image"""

    @staticmethod
    @pytest.mark.parametrize("angle", [90, 180])
    def test_rotate_image(np_image: NDArray[np.uint8], angle: float) -> None:
        """Test rotating image"""
        result = viz_handler.rotate_image(np_image, angle)
        assert isinstance(result, np.ndarray)
