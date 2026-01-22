# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Type stubs for NIXL Python utility bindings (pybind11).

These functions are primarily for testing purposes.
"""

def malloc_passthru(size: int) -> int:
    """Allocate aligned memory for direct I/O.

    Allocates memory aligned to 4096 bytes (IO_SIZE) for use with O_DIRECT.

    Args:
        size: Number of bytes to allocate.

    Returns:
        Pointer to allocated memory as an integer.
    """
    ...

def free_passthru(buf: int) -> None:
    """Free memory allocated by malloc_passthru.

    Args:
        buf: Pointer to memory to free (as returned by malloc_passthru).
    """
    ...

def ba_buf(addr: int, size: int) -> None:
    """Fill a buffer with 0xBA bytes.

    Useful for initializing test buffers.

    Args:
        addr: Pointer to buffer.
        size: Number of bytes to fill.
    """
    ...

def verify_transfer(addr1: int, addr2: int, size: int) -> None:
    """Verify that two buffers contain identical data.

    Raises an assertion error if the buffers differ.

    Args:
        addr1: Pointer to first buffer.
        addr2: Pointer to second buffer.
        size: Number of bytes to compare.
    """
    ...
