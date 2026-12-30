# -*- coding: utf-8 -*-
# File: test_pdf_utils.py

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
Testing the module utils.pdf_utils
"""

from io import BytesIO
from pathlib import Path

import pytest
from numpy import uint8

from dd_core.utils import file_utils as fu
from dd_core.utils.pdf_utils import (
    PDFStreamer,
    get_pdf_file_reader,
    get_pdf_page_size,
    load_bytes_from_pdf_file,
    pdf_to_np_array_pdfmium,
    pdf_to_np_array_poppler,
    split_pdf,
)

POPPLER_AVAILABLE = bool(fu.pdf_to_ppm_available() or fu.pdf_to_cairo_available() or fu.get_poppler_version())


class TestGetPdfFileReader:
    """Test get_pdf_file_reader"""

    @staticmethod
    @pytest.mark.skipif(not fu.pypdf_available(), reason="Pypdf is not installed")
    def test_get_pdf_file_reader_from_path(pdf_file_path_two_pages: Path) -> None:
        """Test reading PDF from path"""
        reader = get_pdf_file_reader(pdf_file_path_two_pages)
        assert reader is not None
        assert len(reader.pages) == 2

    @staticmethod
    @pytest.mark.skipif(not fu.pypdf_available(), reason="Pypdf is not installed")
    def test_get_pdf_file_reader_from_bytes(pdf_bytes: bytes) -> None:
        """Test reading PDF from bytes"""
        if pdf_bytes:
            reader = get_pdf_file_reader(pdf_bytes)
            assert reader is not None


class TestPDFStreamer:
    """Test PDFStreamer class"""

    @staticmethod
    @pytest.mark.skipif(not fu.pypdf_available(), reason="Pypdf is not installed")
    def test_pdf_streamer_length(pdf_file_path_two_pages: Path) -> None:
        """Test PDFStreamer returns correct number of pages"""

        streamer = PDFStreamer(pdf_file_path_two_pages)
        assert len(streamer) > 0
        streamer.close()

    @staticmethod
    @pytest.mark.skipif(not fu.pypdf_available(), reason="Pypdf is not installed")
    def test_pdf_streamer_getitem(pdf_file_path_two_pages: Path) -> None:
        """Test PDFStreamer __getitem__ returns bytes"""

        streamer = PDFStreamer(pdf_file_path_two_pages)
        page_bytes = streamer[0]
        assert isinstance(page_bytes, bytes)
        assert len(page_bytes) > 0
        streamer.close()


class TestPdfToNpArrayPoppler:
    """Test pdf_to_np_array_poppler"""

    @staticmethod
    @pytest.mark.skipif(not POPPLER_AVAILABLE, reason="Poppler is not installed")
    @pytest.mark.parametrize("dpi", [72, 150])
    def test_pdf_to_np_array_poppler_with_dpi(pdf_bytes: bytes, dpi: int) -> None:
        """Test converting PDF to numpy array using Poppler with different DPI"""

        np_array = pdf_to_np_array_poppler(pdf_bytes, dpi=dpi)
        assert np_array.dtype == uint8
        assert len(np_array.shape) == 3


class TestPdfToNpArrayPdfmium:
    """Test pdf_to_np_array_pdfmium"""

    @staticmethod
    @pytest.mark.skipif(not fu.pypdfium2_available(), reason="pypdfium2 is not installed")
    @pytest.mark.parametrize("dpi", [72, 150])
    def test_pdf_to_np_array_pdfmium_with_dpi(pdf_bytes: bytes, dpi: int) -> None:
        """Test converting PDF to numpy array using pdfium with different DPI"""

        np_array = pdf_to_np_array_pdfmium(pdf_bytes, dpi=dpi)
        assert np_array.dtype == uint8
        assert len(np_array.shape) == 3


class TestLoadBytesFromPdfFile:
    """Test load_bytes_from_pdf_file"""

    @staticmethod
    @pytest.mark.parametrize("page_number", [1, 2])
    @pytest.mark.skipif(not fu.pypdf_available(), reason="Pypdf is not installed")
    def test_load_bytes_from_pdf_file(pdf_file_path_two_pages: Path, page_number: int) -> None:
        """Test loading bytes from PDF file (1-based page numbers)"""

        pdf_bytes = load_bytes_from_pdf_file(pdf_file_path_two_pages, page_number=page_number)
        assert isinstance(pdf_bytes, bytes)
        assert len(pdf_bytes) > 0


class TestSplitPdf:
    """Test split_pdf"""

    @staticmethod
    @pytest.mark.skipif(not fu.pypdf_available(), reason="Pypdf is not installed")
    def test_split_pdf_writes_pdf_pages(pdf_file_path_two_pages: Path, tmp_path: Path) -> None:
        """Test file_type="pdf" writes one PDF per page, as the signature declares"""

        split_pdf(pdf_file_path_two_pages, tmp_path, "pdf")

        file_dir = tmp_path / pdf_file_path_two_pages.stem
        assert sorted(p.suffix for p in file_dir.iterdir()) == [".pdf", ".pdf"]
        for page in file_dir.iterdir():
            assert len(get_pdf_file_reader(page).pages) == 1


def _pdf(
    width: float, height: float, crop_box: tuple[float, float, float, float] | None = None, rotate: int = 0
) -> bytes:
    from pypdf import PdfWriter  # pylint: disable=C0415
    from pypdf.generic import RectangleObject  # pylint: disable=C0415

    writer = PdfWriter()
    page = writer.add_blank_page(width=width, height=height)
    if crop_box is not None:
        page.cropbox = RectangleObject(crop_box)
    if rotate:
        page.rotate(rotate)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class TestGetPdfPageSize:
    """Test get_pdf_page_size"""

    @staticmethod
    @pytest.mark.skipif(
        not (fu.pypdf_available() and fu.pypdfium2_available()), reason="pypdf or pypdfium2 is not installed"
    )
    @pytest.mark.parametrize(
        "width,height,crop_box,rotate",
        [
            (595.3, 841.9, None, 0),
            (600, 800, (50, 60, 450, 700), 0),
            (595.3, 841.9, None, 90),
            (600, 800, (10, 20, 410, 520), 270),
            (600, 800, None, 180),
            (600, 800, (-50, -50, 700, 900), 0),
        ],
    )
    @pytest.mark.parametrize("dpi", [72, 150, 300])
    def test_get_pdf_page_size_matches_pdfium_render(
        width: float,
        height: float,
        crop_box: tuple[float, float, float, float] | None,
        rotate: int,
        dpi: int,
    ) -> None:
        """Size equals the shape pdfium renders, for crop boxes, rotations and fractional page sizes"""
        pdf_bytes = _pdf(width, height, crop_box, rotate)
        np_array = pdf_to_np_array_pdfmium(pdf_bytes, dpi=dpi)
        assert get_pdf_page_size(pdf_bytes, dpi=dpi) == (np_array.shape[1], np_array.shape[0])

    @staticmethod
    @pytest.mark.skipif(not fu.pypdf_available(), reason="Pypdf is not installed")
    def test_get_pdf_page_size_default_dpi_and_page_number(pdf_bytes: bytes) -> None:
        """dpi=None returns the size in points, and page_number selects the page"""
        assert get_pdf_page_size(_pdf(600, 800)) == (600, 800)
        assert get_pdf_page_size(pdf_bytes, page_number=2) == get_pdf_page_size(pdf_bytes, dpi=72, page_number=2)
        with pytest.raises(ValueError, match="page_number"):
            get_pdf_page_size(pdf_bytes, page_number=3)

    @staticmethod
    @pytest.mark.skipif(not fu.pypdf_available(), reason="Pypdf is not installed")
    def test_get_pdf_page_size_encrypted() -> None:
        """Encrypted documents that open without a password work"""
        from pypdf import PdfReader, PdfWriter  # pylint: disable=C0415

        writer = PdfWriter(clone_from=PdfReader(BytesIO(_pdf(600, 800))))
        writer.encrypt(user_password="", owner_password="owner", algorithm="RC4-128")
        buffer = BytesIO()
        writer.write(buffer)
        assert get_pdf_page_size(buffer.getvalue(), dpi=144) == (1200, 1600)
