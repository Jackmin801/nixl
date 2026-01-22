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

"""Type stubs for NIXL Python bindings (pybind11)."""

from enum import IntEnum
from typing import overload

import numpy as np
import numpy.typing as npt

# =============================================================================
# Constants
# =============================================================================

NIXL_INIT_AGENT: str
"""Sentinel value indicating local agent for prep_xfer_dlist."""

DEFAULT_COMM_PORT: int
"""Default communication port for metadata exchange."""

# =============================================================================
# Enums
# =============================================================================

class nixl_thread_sync_t(IntEnum):
    """Thread synchronization mode for NIXL agent."""

    NIXL_THREAD_SYNC_NONE: int
    """No thread synchronization."""
    NIXL_THREAD_SYNC_STRICT: int
    """Strict thread synchronization."""
    NIXL_THREAD_SYNC_DEFAULT: int
    """Default thread synchronization mode."""

# Enum values exported at module level
NIXL_THREAD_SYNC_NONE: nixl_thread_sync_t
NIXL_THREAD_SYNC_STRICT: nixl_thread_sync_t
NIXL_THREAD_SYNC_DEFAULT: nixl_thread_sync_t

class nixl_mem_t(IntEnum):
    """Memory segment type for descriptors."""

    DRAM_SEG: int
    """System DRAM memory."""
    VRAM_SEG: int
    """GPU VRAM memory."""
    BLK_SEG: int
    """Block storage."""
    OBJ_SEG: int
    """Object storage."""
    FILE_SEG: int
    """File storage."""

# Enum values exported at module level
DRAM_SEG: nixl_mem_t
VRAM_SEG: nixl_mem_t
BLK_SEG: nixl_mem_t
OBJ_SEG: nixl_mem_t
FILE_SEG: nixl_mem_t

class nixl_xfer_op_t(IntEnum):
    """Transfer operation type."""

    NIXL_READ: int
    """Read operation (pull data from remote)."""
    NIXL_WRITE: int
    """Write operation (push data to remote)."""

# Enum values exported at module level
NIXL_READ: nixl_xfer_op_t
NIXL_WRITE: nixl_xfer_op_t

class nixl_cost_t(IntEnum):
    """Transfer cost estimation method."""

    NIXL_COST_ANALYTICAL_BACKEND: int
    """Analytical cost estimation from backend."""

# Enum values exported at module level
NIXL_COST_ANALYTICAL_BACKEND: nixl_cost_t

class nixl_status_t(IntEnum):
    """Status codes for NIXL operations."""

    NIXL_IN_PROG: int
    """Operation in progress."""
    NIXL_SUCCESS: int
    """Operation completed successfully."""
    NIXL_ERR_NOT_POSTED: int
    """Transfer was not posted."""
    NIXL_ERR_INVALID_PARAM: int
    """Invalid parameter provided."""
    NIXL_ERR_BACKEND: int
    """Backend error occurred."""
    NIXL_ERR_NOT_FOUND: int
    """Resource not found."""
    NIXL_ERR_MISMATCH: int
    """Mismatch error."""
    NIXL_ERR_NOT_ALLOWED: int
    """Operation not allowed."""
    NIXL_ERR_REPOST_ACTIVE: int
    """Repost while transfer is active."""
    NIXL_ERR_UNKNOWN: int
    """Unknown error."""
    NIXL_ERR_NOT_SUPPORTED: int
    """Operation not supported."""

# Enum values exported at module level
NIXL_IN_PROG: nixl_status_t
NIXL_SUCCESS: nixl_status_t
NIXL_ERR_NOT_POSTED: nixl_status_t
NIXL_ERR_INVALID_PARAM: nixl_status_t
NIXL_ERR_BACKEND: nixl_status_t
NIXL_ERR_NOT_FOUND: nixl_status_t
NIXL_ERR_MISMATCH: nixl_status_t
NIXL_ERR_NOT_ALLOWED: nixl_status_t
NIXL_ERR_REPOST_ACTIVE: nixl_status_t
NIXL_ERR_UNKNOWN: nixl_status_t
NIXL_ERR_NOT_SUPPORTED: nixl_status_t

# =============================================================================
# Exceptions
# =============================================================================

class nixlNotPostedError(RuntimeError):
    """Raised when a transfer was not posted."""

    ...

class nixlInvalidParamError(RuntimeError):
    """Raised when an invalid parameter is provided."""

    ...

class nixlBackendError(RuntimeError):
    """Raised when a backend error occurs."""

    ...

class nixlNotFoundError(RuntimeError):
    """Raised when a resource is not found."""

    ...

class nixlMismatchError(RuntimeError):
    """Raised when there is a mismatch error."""

    ...

class nixlNotAllowedError(RuntimeError):
    """Raised when an operation is not allowed."""

    ...

class nixlRepostActiveError(RuntimeError):
    """Raised when reposting while a transfer is active."""

    ...

class nixlUnknownError(RuntimeError):
    """Raised for unknown errors."""

    ...

class nixlNotSupportedError(RuntimeError):
    """Raised when an operation is not supported."""

    ...

class nixlRemoteDisconnectError(RuntimeError):
    """Raised when a remote agent disconnects."""

    ...

class nixlCancelledError(RuntimeError):
    """Raised when an operation is cancelled."""

    ...

class nixlNoTelemetryError(RuntimeError):
    """Raised when telemetry is not available."""

    ...

# =============================================================================
# Telemetry
# =============================================================================

class nixlXferTelemetry:
    """Transfer telemetry information.

    Provides timing and size information about completed transfers.
    All time values are in microseconds.
    """

    def __init__(self) -> None: ...

    @property
    def startTime(self) -> int:
        """Start time of the transfer in microseconds since epoch."""
        ...

    @property
    def postDuration(self) -> int:
        """Duration of posting the transfer in microseconds."""
        ...

    @property
    def xferDuration(self) -> int:
        """Duration of the actual data transfer in microseconds."""
        ...

    @property
    def totalBytes(self) -> int:
        """Total bytes transferred."""
        ...

    @property
    def descCount(self) -> int:
        """Number of descriptors involved in the transfer."""
        ...

# =============================================================================
# Descriptor Lists
# =============================================================================

class nixlXferDList:
    """Transfer descriptor list for specifying memory regions in transfers.

    Each descriptor is a 3-tuple of (address, length, device_id).
    """

    @overload
    def __init__(self, type: nixl_mem_t, init_size: int = 0) -> None:
        """Create an empty transfer descriptor list.

        Args:
            type: Memory type for this descriptor list.
            init_size: Initial capacity (optional).
        """
        ...

    @overload
    def __init__(
        self, type: nixl_mem_t, descs: npt.NDArray[np.int64 | np.uint64]
    ) -> None:
        """Create a transfer descriptor list from a numpy array.

        Args:
            type: Memory type for this descriptor list.
            descs: Nx3 numpy array of uint64 or int64, each row is (addr, len, devId).
        """
        ...

    @overload
    def __init__(
        self, type: nixl_mem_t, descs: list[tuple[int, int, int]]
    ) -> None:
        """Create a transfer descriptor list from a list of tuples.

        Args:
            type: Memory type for this descriptor list.
            descs: List of 3-tuples (addr, len, devId).
        """
        ...

    def getType(self) -> nixl_mem_t:
        """Get the memory type of this descriptor list."""
        ...

    def descCount(self) -> int:
        """Get the number of descriptors in the list."""
        ...

    def isEmpty(self) -> bool:
        """Check if the descriptor list is empty."""
        ...

    def __eq__(self, other: object) -> bool: ...

    def __getitem__(self, i: int) -> tuple[int, int, int]:
        """Get descriptor at index i as (addr, len, devId)."""
        ...

    def __setitem__(self, i: int, desc: tuple[int, int, int]) -> None:
        """Set descriptor at index i with (addr, len, devId)."""
        ...

    def addDesc(self, desc: tuple[int, int, int]) -> None:
        """Add a descriptor to the list.

        Args:
            desc: 3-tuple (addr, len, devId).
        """
        ...

    def append(self, desc: tuple[int, int, int]) -> None:
        """Append a descriptor to the list (alias for addDesc).

        Args:
            desc: 3-tuple (addr, len, devId).
        """
        ...

    def index(self, desc: tuple[int, int, int]) -> int:
        """Get the index of a descriptor.

        Args:
            desc: 3-tuple (addr, len, devId) to find.

        Returns:
            Index of the descriptor.

        Raises:
            nixlNotFoundError: If descriptor is not found.
        """
        ...

    def remDesc(self, i: int) -> None:
        """Remove descriptor at index i."""
        ...

    def clear(self) -> None:
        """Clear all descriptors from the list."""
        ...

    def print(self) -> None:
        """Print the descriptor list (for debugging)."""
        ...

    def __reduce__(
        self,
    ) -> tuple[type[nixlXferDList], tuple[bytes]]: ...

class nixlRegDList:
    """Registration descriptor list for memory registration.

    Each descriptor is a 4-tuple of (address, length, device_id, meta_info).
    """

    @overload
    def __init__(self, type: nixl_mem_t, init_size: int = 0) -> None:
        """Create an empty registration descriptor list.

        Args:
            type: Memory type for this descriptor list.
            init_size: Initial capacity (optional).
        """
        ...

    @overload
    def __init__(
        self, type: nixl_mem_t, descs: npt.NDArray[np.int64 | np.uint64]
    ) -> None:
        """Create a registration descriptor list from a numpy array.

        Args:
            type: Memory type for this descriptor list.
            descs: Nx3 numpy array of uint64 or int64. Meta info defaults to empty string.
        """
        ...

    @overload
    def __init__(
        self, type: nixl_mem_t, descs: list[tuple[int, int, int, str | bytes]]
    ) -> None:
        """Create a registration descriptor list from a list of tuples.

        Args:
            type: Memory type for this descriptor list.
            descs: List of 4-tuples (addr, len, devId, metaInfo).
        """
        ...

    def getType(self) -> nixl_mem_t:
        """Get the memory type of this descriptor list."""
        ...

    def descCount(self) -> int:
        """Get the number of descriptors in the list."""
        ...

    def isEmpty(self) -> bool:
        """Check if the descriptor list is empty."""
        ...

    def __eq__(self, other: object) -> bool: ...

    def __getitem__(self, i: int) -> tuple[int, int, int, bytes]:
        """Get descriptor at index i as (addr, len, devId, metaInfo)."""
        ...

    def __setitem__(self, i: int, desc: tuple[int, int, int, str]) -> None:
        """Set descriptor at index i with (addr, len, devId, metaInfo)."""
        ...

    def addDesc(self, desc: tuple[int, int, int, str]) -> None:
        """Add a descriptor to the list.

        Args:
            desc: 4-tuple (addr, len, devId, metaInfo).
        """
        ...

    def append(self, desc: tuple[int, int, int, str]) -> None:
        """Append a descriptor to the list (alias for addDesc).

        Args:
            desc: 4-tuple (addr, len, devId, metaInfo).
        """
        ...

    def index(self, desc: tuple[int, int, int, str]) -> int:
        """Get the index of a descriptor.

        Args:
            desc: 4-tuple (addr, len, devId, metaInfo) to find.

        Returns:
            Index of the descriptor.

        Raises:
            nixlNotFoundError: If descriptor is not found.
        """
        ...

    def trim(self) -> None:
        """Trim the descriptor list to actual size."""
        ...

    def remDesc(self, i: int) -> None:
        """Remove descriptor at index i."""
        ...

    def clear(self) -> None:
        """Clear all descriptors from the list."""
        ...

    def print(self) -> None:
        """Print the descriptor list (for debugging)."""
        ...

    def __reduce__(
        self,
    ) -> tuple[type[nixlRegDList], tuple[bytes]]: ...

# =============================================================================
# Agent Configuration
# =============================================================================

class nixlAgentConfig:
    """Configuration for NIXL agent initialization."""

    @overload
    def __init__(self, enable_prog_thread: bool) -> None: ...

    @overload
    def __init__(self, enable_prog_thread: bool, enable_listen_thread: bool) -> None: ...

    @overload
    def __init__(
        self, enable_prog_thread: bool, enable_listen_thread: bool, listen_port: int
    ) -> None: ...

    @overload
    def __init__(
        self,
        enable_prog_thread: bool,
        enable_listen_thread: bool,
        listen_port: int,
        thread_sync: nixl_thread_sync_t,
    ) -> None: ...

    @overload
    def __init__(
        self,
        enable_prog_thread: bool,
        enable_listen_thread: bool,
        listen_port: int,
        thread_sync: nixl_thread_sync_t,
        num_threads: int,
    ) -> None: ...

    @overload
    def __init__(
        self,
        enable_prog_thread: bool,
        enable_listen_thread: bool,
        listen_port: int,
        thread_sync: nixl_thread_sync_t,
        num_threads: int,
        max_queue_size: int,
    ) -> None: ...

    @overload
    def __init__(
        self,
        enable_prog_thread: bool,
        enable_listen_thread: bool,
        listen_port: int,
        thread_sync: nixl_thread_sync_t,
        num_threads: int,
        max_queue_size: int,
        timeout_us: int,
    ) -> None: ...

    @overload
    def __init__(
        self,
        enable_prog_thread: bool,
        enable_listen_thread: bool,
        listen_port: int,
        thread_sync: nixl_thread_sync_t,
        num_threads: int,
        max_queue_size: int,
        timeout_us: int,
        capture_telemetry: bool,
    ) -> None: ...

# =============================================================================
# Agent
# =============================================================================

# Type aliases for clarity
nixl_backend_t = str
"""Backend type identifier (e.g., "UCX", "GDS")."""

nixl_b_params_t = dict[str, str]
"""Backend initialization parameters."""

nixl_notifs_t = dict[str, list[bytes]]
"""Notification map: agent name -> list of notification messages."""

nixl_query_resp_t = dict[str, str] | None
"""Query response: dictionary with info, or None if not found."""

class nixlAgent:
    """Main NIXL agent for performing data transfers.

    The agent manages backends, memory registration, and transfer operations.
    """

    def __init__(self, name: str, config: nixlAgentConfig) -> None:
        """Create a new NIXL agent.

        Args:
            name: Unique name for this agent.
            config: Agent configuration.
        """
        ...

    def getAvailPlugins(self) -> list[nixl_backend_t]:
        """Get list of available backend plugins.

        Returns:
            List of backend plugin names.
        """
        ...

    def getPluginParams(
        self, type: nixl_backend_t
    ) -> tuple[nixl_b_params_t, list[str]]:
        """Get parameters and supported memory types for a plugin.

        Args:
            type: Backend plugin name.

        Returns:
            Tuple of (parameters dict, list of memory type names).
        """
        ...

    def getBackendParams(
        self, backend: int
    ) -> tuple[nixl_b_params_t, list[str]]:
        """Get parameters and supported memory types for an initialized backend.

        Args:
            backend: Backend handle from createBackend.

        Returns:
            Tuple of (parameters dict, list of memory type names).
        """
        ...

    def createBackend(
        self, type: nixl_backend_t, initParams: nixl_b_params_t
    ) -> int:
        """Create and initialize a backend.

        Args:
            type: Backend plugin name.
            initParams: Initialization parameters.

        Returns:
            Opaque backend handle (as int).
        """
        ...

    def registerMem(
        self,
        descs: nixlRegDList,
        backends: list[int] = ...,
    ) -> nixl_status_t:
        """Register memory regions with backends.

        Args:
            descs: Registration descriptor list.
            backends: Optional list of backend handles to register with.

        Returns:
            Status code.
        """
        ...

    def deregisterMem(
        self,
        descs: nixlRegDList,
        backends: list[int] = ...,
    ) -> nixl_status_t:
        """Deregister memory regions from backends.

        Args:
            descs: Registration descriptor list.
            backends: Optional list of backend handles to deregister from.

        Returns:
            Status code.
        """
        ...

    def queryMem(
        self,
        descs: nixlRegDList,
        backend: int,
    ) -> list[nixl_query_resp_t]:
        """Query information about registered memory.

        Args:
            descs: Registration descriptor list to query.
            backend: Backend handle to query.

        Returns:
            List of query results (dict or None for each descriptor).
        """
        ...

    def makeConnection(
        self, remote_agent: str, backends: list[int] = ...
    ) -> nixl_status_t:
        """Proactively establish connection with a remote agent.

        Args:
            remote_agent: Name of the remote agent.
            backends: Optional list of backend handles to connect with.

        Returns:
            Status code.
        """
        ...

    def prepXferDlist(
        self,
        agent_name: str,
        descs: nixlXferDList,
        backends: list[int] = ...,
    ) -> int:
        """Prepare a transfer descriptor list.

        Args:
            agent_name: Agent name (NIXL_INIT_AGENT for local, remote name for remote).
            descs: Transfer descriptor list.
            backends: Optional list of backend handles.

        Returns:
            Opaque handle for the prepared descriptor list.
        """
        ...

    def makeXferReq(
        self,
        operation: nixl_xfer_op_t,
        local_side: int,
        local_indices: list[int] | npt.NDArray[np.int32 | np.uint32],
        remote_side: int,
        remote_indices: list[int] | npt.NDArray[np.int32 | np.uint32],
        notif_msg: str | bytes = ...,
        backend: list[int] = ...,
        skip_desc_merge: bool = ...,
    ) -> int:
        """Create a transfer request from prepared descriptor lists.

        Args:
            operation: Transfer operation (READ or WRITE).
            local_side: Local prepared descriptor list handle.
            local_indices: Indices into the local descriptor list.
            remote_side: Remote prepared descriptor list handle.
            remote_indices: Indices into the remote descriptor list.
            notif_msg: Optional notification message.
            backend: Optional list of backend handles.
            skip_desc_merge: Whether to skip descriptor merging optimization.

        Returns:
            Opaque transfer request handle.
        """
        ...

    def createXferReq(
        self,
        operation: nixl_xfer_op_t,
        local_descs: nixlXferDList,
        remote_descs: nixlXferDList,
        remote_agent: str,
        notif_msg: str | bytes = ...,
        backend: list[int] = ...,
    ) -> int:
        """Create a transfer request directly from descriptor lists.

        Args:
            operation: Transfer operation (READ or WRITE).
            local_descs: Local transfer descriptors.
            remote_descs: Remote transfer descriptors.
            remote_agent: Name of the remote agent.
            notif_msg: Optional notification message.
            backend: Optional list of backend handles.

        Returns:
            Opaque transfer request handle.
        """
        ...

    def estimateXferCost(self, req_handle: int) -> tuple[int, int, int]:
        """Estimate the cost of a transfer operation.

        Args:
            req_handle: Transfer request handle.

        Returns:
            Tuple of (duration_us, error_margin_us, method).
        """
        ...

    def postXferReq(
        self, reqh: int, notif_msg: str | bytes = ...
    ) -> nixl_status_t:
        """Post a transfer request for execution.

        Args:
            reqh: Transfer request handle.
            notif_msg: Optional notification message.

        Returns:
            Status code (NIXL_SUCCESS if done, NIXL_IN_PROG if pending).
        """
        ...

    def getXferStatus(self, reqh: int) -> nixl_status_t:
        """Check the status of a posted transfer.

        Args:
            reqh: Transfer request handle.

        Returns:
            Status code.
        """
        ...

    def getXferTelemetry(self, reqh: int) -> nixlXferTelemetry:
        """Get telemetry information for a transfer.

        Args:
            reqh: Transfer request handle.

        Returns:
            Telemetry object with timing and size information.
        """
        ...

    def queryXferBackend(self, reqh: int) -> int:
        """Query which backend was selected for a transfer.

        Args:
            reqh: Transfer request handle.

        Returns:
            Backend handle.
        """
        ...

    def releaseXferReq(self, reqh: int) -> nixl_status_t:
        """Release a transfer request handle.

        Args:
            reqh: Transfer request handle.

        Returns:
            Status code.
        """
        ...

    def releasedDlistH(self, handle: int) -> nixl_status_t:
        """Release a prepared descriptor list handle.

        Args:
            handle: Prepared descriptor list handle.

        Returns:
            Status code.
        """
        ...

    def getNotifs(
        self,
        notif_map: dict[str, list[bytes]],
        backends: list[int] = ...,
    ) -> dict[str, list[bytes]]:
        """Get notifications from remote agents.

        Args:
            notif_map: Existing notification map to update.
            backends: Optional list of backend handles to check.

        Returns:
            Updated notification map.
        """
        ...

    def genNotif(
        self,
        remote_agent: str,
        msg: str | bytes,
        backends: list[int] = ...,
    ) -> nixl_status_t:
        """Send a standalone notification to a remote agent.

        Args:
            remote_agent: Name of the remote agent.
            msg: Notification message.
            backends: Optional list of backend handles.

        Returns:
            Status code.
        """
        ...

    def getLocalMD(self) -> bytes:
        """Get the full metadata of the local agent.

        Returns:
            Serialized metadata.
        """
        ...

    def getLocalPartialMD(
        self,
        descs: nixlRegDList,
        inc_conn_info: bool = ...,
        backends: list[int] = ...,
    ) -> bytes:
        """Get partial metadata for specific descriptors.

        Args:
            descs: Descriptors to include in metadata.
            inc_conn_info: Whether to include connection info.
            backends: Optional list of backend handles.

        Returns:
            Serialized partial metadata.
        """
        ...

    def loadRemoteMD(self, remote_metadata: str | bytes) -> bytes:
        """Load a remote agent's metadata.

        Args:
            remote_metadata: Serialized metadata from remote agent.

        Returns:
            Remote agent name.
        """
        ...

    def invalidateRemoteMD(self, agent_name: str) -> None:
        """Invalidate a remote agent's metadata.

        Args:
            agent_name: Name of the remote agent to invalidate.
        """
        ...

    def sendLocalMD(
        self, ip_addr: str = ..., port: int = ...
    ) -> None:
        """Send local metadata to a peer or metadata server.

        Args:
            ip_addr: Optional IP address of peer.
            port: Optional port number.
        """
        ...

    def sendLocalPartialMD(
        self,
        descs: nixlRegDList,
        inc_conn_info: bool = ...,
        backends: list[int] = ...,
        ip_addr: str = ...,
        port: int = ...,
        label: str = ...,
    ) -> None:
        """Send partial local metadata to a peer or metadata server.

        Args:
            descs: Descriptors to include in metadata.
            inc_conn_info: Whether to include connection info.
            backends: Optional list of backend handles.
            ip_addr: Optional IP address of peer.
            port: Optional port number.
            label: Optional label for metadata server.
        """
        ...

    def fetchRemoteMD(
        self,
        remote_agent: str,
        ip_addr: str = ...,
        port: int = ...,
        label: str = ...,
    ) -> None:
        """Fetch remote agent metadata from peer or metadata server.

        Args:
            remote_agent: Name of the remote agent.
            ip_addr: Optional IP address of peer.
            port: Optional port number.
            label: Optional label for metadata server.
        """
        ...

    def invalidateLocalMD(
        self, ip_addr: str = ..., port: int = ...
    ) -> None:
        """Invalidate local metadata at peer or metadata server.

        Args:
            ip_addr: Optional IP address of peer.
            port: Optional port number.
        """
        ...

    def checkRemoteMD(
        self, agent_name: str, descs: nixlXferDList
    ) -> nixl_status_t:
        """Check if remote metadata is available.

        Args:
            agent_name: Name of the remote agent.
            descs: Descriptor list to check (can be empty).

        Returns:
            NIXL_SUCCESS if available, error status otherwise.
        """
        ...
