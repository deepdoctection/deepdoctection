# -*- coding: utf-8 -*-
# File: test_error.py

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
Testing the module utils.error
"""

import pytest

from dd_core.utils.error import (
    AnnotationError,
    BoundingBoxError,
    DataFlowResetStateNotCalledError,
    DataFlowTerminatedError,
    DependencyError,
    DuplicateObjectTypeError,
    FileExtensionError,
    ImageError,
    MalformedData,
    PopplerError,
    TesseractError,
    UUIDError,
)

ERROR_CLASSES = (
    AnnotationError,
    BoundingBoxError,
    DataFlowResetStateNotCalledError,
    DataFlowTerminatedError,
    DependencyError,
    DuplicateObjectTypeError,
    FileExtensionError,
    ImageError,
    MalformedData,
    PopplerError,
    TesseractError,
    UUIDError,
)


@pytest.mark.parametrize("error_class", ERROR_CLASSES, ids=lambda cls: cls.__name__)
def test_error_classes_derive_from_exception(error_class: type[BaseException]) -> None:
    """
    Test that `except Exception` catches every error class of the library
    """
    assert issubclass(error_class, Exception)
