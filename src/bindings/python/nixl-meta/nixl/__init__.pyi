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

"""Type stubs for the NIXL Python package.

NIXL (NVIDIA Inference eXchange Library) provides high-performance
data transfer capabilities between memory regions across different
backends (UCX, GDS, etc.).
"""

from typing import Optional, Union

import numpy as np
import numpy.typing as npt

# Re-exported from _bindings
from ._bindings import (
    # Constants
    DEFAULT_COMM_PORT as DEFAULT_COMM_PORT,
    NIXL_INIT_AGENT as NIXL_INIT_AGENT,
    # Enums
    nixl_thread_sync_t as nixl_thread_sync_t,
    NIXL_THREAD_SYNC_NONE as NIXL_THREAD_SYNC_NONE,
    NIXL_THREAD_SYNC_STRICT as NIXL_THREAD_SYNC_STRICT,
    NIXL_THREAD_SYNC_DEFAULT as NIXL_THREAD_SYNC_DEFAULT,
    nixl_mem_t as nixl_mem_t,
    DRAM_SEG as DRAM_SEG,
    VRAM_SEG as VRAM_SEG,
    BLK_SEG as BLK_SEG,
    OBJ_SEG as OBJ_SEG,
    FILE_SEG as FILE_SEG,
    nixl_xfer_op_t as nixl_xfer_op_t,
    NIXL_READ as NIXL_READ,
    NIXL_WRITE as NIXL_WRITE,
    nixl_cost_t as nixl_cost_t,
    NIXL_COST_ANALYTICAL_BACKEND as NIXL_COST_ANALYTICAL_BACKEND,
    nixl_status_t as nixl_status_t,
    NIXL_IN_PROG as NIXL_IN_PROG,
    NIXL_SUCCESS as NIXL_SUCCESS,
    NIXL_ERR_NOT_POSTED as NIXL_ERR_NOT_POSTED,
    NIXL_ERR_INVALID_PARAM as NIXL_ERR_INVALID_PARAM,
    NIXL_ERR_BACKEND as NIXL_ERR_BACKEND,
    NIXL_ERR_NOT_FOUND as NIXL_ERR_NOT_FOUND,
    NIXL_ERR_MISMATCH as NIXL_ERR_MISMATCH,
    NIXL_ERR_NOT_ALLOWED as NIXL_ERR_NOT_ALLOWED,
    NIXL_ERR_REPOST_ACTIVE as NIXL_ERR_REPOST_ACTIVE,
    NIXL_ERR_UNKNOWN as NIXL_ERR_UNKNOWN,
    NIXL_ERR_NOT_SUPPORTED as NIXL_ERR_NOT_SUPPORTED,
    # Classes
    nixlXferTelemetry as nixlXferTelemetry,
    nixlXferDList as nixlXferDList,
    nixlRegDList as nixlRegDList,
    nixlAgentConfig as nixlAgentConfig,
    nixlAgent as nixlAgent,
    # Exceptions
    nixlNotPostedError as nixlNotPostedError,
    nixlInvalidParamError as nixlInvalidParamError,
    nixlBackendError as nixlBackendError,
    nixlNotFoundError as nixlNotFoundError,
    nixlMismatchError as nixlMismatchError,
    nixlNotAllowedError as nixlNotAllowedError,
    nixlRepostActiveError as nixlRepostActiveError,
    nixlUnknownError as nixlUnknownError,
    nixlNotSupportedError as nixlNotSupportedError,
    nixlRemoteDisconnectError as nixlRemoteDisconnectError,
    nixlCancelledError as nixlCancelledError,
    nixlNoTelemetryError as nixlNoTelemetryError,
)

# Re-exported from _utils
from ._utils import (
    malloc_passthru as malloc_passthru,
    free_passthru as free_passthru,
    ba_buf as ba_buf,
    verify_transfer as verify_transfer,
)

# Re-exported from logging
from .logging import (
    get_logger as get_logger,
    setup_logging as setup_logging,
)

# Type alias for backend handles
nixl_backend_handle = int
"""Opaque handle to an initialized backend."""

class nixl_prepped_dlist_handle:
    """Opaque handle wrapper for a prepared transfer descriptor list.

    Use release() to explicitly free resources; __del__ performs best-effort cleanup.
    """

    def __init__(self, agent: nixlAgent, value: int) -> None:
        """Create a new prepared dlist handle.

        Args:
            agent: Owning nixl_agent used to perform release operations.
            value: Internal handle value.
        """
        ...

    def __repr__(self) -> str: ...

    def release(self) -> None:
        """Explicitly release the handle and free associated resources."""
        ...

class nixl_xfer_handle:
    """Opaque handle wrapper for a transfer request.

    Use release() to explicitly free resources. If transfer was not complete,
    this will initiate the abort process (if available) and may raise an exception.
    __del__ calls release() and if it fails, logs the failure and defers release.
    """

    def __init__(self, agent: nixlAgent, value: int) -> None:
        """Create a new transfer handle.

        Args:
            agent: Owning nixl_agent used to perform release operations.
            value: Internal handle value.
        """
        ...

    def __repr__(self) -> str: ...

    def release(self) -> None:
        """Explicitly release the handle and free associated resources."""
        ...

class nixl_agent_config:
    """Configuration class for NIXL agent initialization.

    Attributes:
        enable_pthread: Whether to enable the progress thread.
        enable_listen: Whether to enable the listener thread for metadata.
        port: Port for the listener thread to listen on.
        capture_telemetry: Whether to enable telemetry capture.
        num_threads: Number of threads for multi-threaded backends.
        backends: List of backend names to initialize.
    """

    backends: list[str]
    enable_pthread: bool
    enable_listen: bool
    port: int
    capture_telemetry: bool
    num_threads: int

    def __init__(
        self,
        enable_prog_thread: bool = True,
        enable_listen_thread: bool = False,
        listen_port: int = 0,
        capture_telemetry: bool = False,
        num_threads: int = 0,
        backends: list[str] = ...,
    ) -> None:
        """Create a new agent configuration.

        Args:
            enable_prog_thread: Whether to enable the progress thread.
            enable_listen_thread: Whether to enable the listener thread.
            listen_port: Port for the listener thread.
            capture_telemetry: Whether to enable telemetry capture.
            num_threads: Number of threads for multi-threaded backends.
            backends: List of backend names to initialize (default: ["UCX"]).
        """
        ...

class nixl_agent:
    """Main class for creating a NIXL agent and performing transfers.

    This class provides methods for initializing backends, creating descriptor lists,
    registering memory, performing data transfers, and destroying NIXL objects.
    """

    name: str
    """Name of this agent."""

    notifs: dict[str, list[bytes]]
    """Map of notifications received from remote agents."""

    backends: dict[str, nixl_backend_handle]
    """Map of backend names to handles."""

    backend_mems: dict[str, list[str]]
    """Map of backend names to supported memory types."""

    backend_options: dict[str, dict[str, str]]
    """Map of backend names to their options."""

    plugin_list: list[str]
    """List of available plugin names."""

    plugin_b_options: dict[str, dict[str, str]]
    """Map of plugin names to their options."""

    plugin_mem_types: dict[str, list[str]]
    """Map of plugin names to supported memory types."""

    nixl_mems: dict[str, nixl_mem_t]
    """Map of memory type strings to enum values."""

    nixl_ops: dict[str, nixl_xfer_op_t]
    """Map of operation strings to enum values."""

    def __init__(
        self,
        agent_name: str,
        nixl_conf: Optional[nixl_agent_config] = None,
        instantiate_all: bool = False,
    ) -> None:
        """Create a new NIXL agent.

        Args:
            agent_name: Unique name for this agent.
            nixl_conf: Optional configuration for the agent.
            instantiate_all: Whether to instantiate all available backend plugins.
        """
        ...

    def get_plugin_list(self) -> list[str]:
        """Get the list of available plugins.

        Returns:
            List of plugin names.
        """
        ...

    def get_plugin_mem_types(self, backend: str) -> list[str]:
        """Get the memory types supported by a plugin.

        Args:
            backend: Name of the plugin.

        Returns:
            List of supported memory types.
        """
        ...

    def get_plugin_params(self, backend: str) -> dict[str, str]:
        """Get the initialization parameters of a plugin.

        Args:
            backend: Name of the plugin.

        Returns:
            Dictionary of plugin parameters.
        """
        ...

    def get_backend_mem_types(self, backend: str) -> list[str]:
        """Get the memory types supported by an initialized backend.

        Args:
            backend: Name of the backend.

        Returns:
            List of supported memory types.
        """
        ...

    def get_backend_params(self, backend: str) -> dict[str, str]:
        """Get the parameters of an initialized backend.

        Args:
            backend: Name of the backend.

        Returns:
            Dictionary of backend parameters.
        """
        ...

    def create_backend(
        self, backend: str, initParams: dict[str, str] = ...
    ) -> None:
        """Initialize a backend with the specified parameters.

        Args:
            backend: Name of the backend.
            initParams: Initialization parameters.
        """
        ...

    def register_memory(
        self,
        reg_list: Union[
            nixlRegDList,
            list[tuple[int, int, int, str]],
            npt.NDArray[np.uint64],
            "torch.Tensor",  # type: ignore[name-defined]
            list["torch.Tensor"],  # type: ignore[name-defined]
        ],
        mem_type: Optional[str] = None,
        backends: list[str] = ...,
    ) -> nixlRegDList:
        """Register memory regions with backends.

        Args:
            reg_list: Memory regions to register.
            mem_type: Optional memory type (required for tuple/array input).
            backends: Optional list of backend names.

        Returns:
            Registration descriptor list for deregistration.
        """
        ...

    def deregister_memory(
        self, dereg_list: nixlRegDList, backends: list[str] = ...
    ) -> None:
        """Deregister memory regions from backends.

        Args:
            dereg_list: Descriptor list from register_memory.
            backends: Optional list of backend names.
        """
        ...

    def query_memory(
        self,
        reg_list: Union[
            nixlRegDList,
            list[tuple[int, int, int, str]],
            npt.NDArray[np.uint64],
            "torch.Tensor",  # type: ignore[name-defined]
            list["torch.Tensor"],  # type: ignore[name-defined]
        ],
        backend: str,
        mem_type: Optional[str] = None,
    ) -> list[Optional[dict[str, str]]]:
        """Query information about memory/storage for a backend.

        Args:
            reg_list: Memory regions to query.
            backend: Backend name.
            mem_type: Optional memory type.

        Returns:
            List of query results (dict or None for each descriptor).
        """
        ...

    def make_connection(
        self, remote_agent: str, backends: list[str] = ...
    ) -> None:
        """Proactively establish connection with a remote agent.

        Args:
            remote_agent: Name of the remote agent.
            backends: Optional list of backend names.
        """
        ...

    def prep_xfer_dlist(
        self,
        agent_name: str,
        xfer_list: Union[
            nixlXferDList,
            list[tuple[int, int, int]],
            npt.NDArray[np.uint64],
            "torch.Tensor",  # type: ignore[name-defined]
            list["torch.Tensor"],  # type: ignore[name-defined]
        ],
        mem_type: Optional[str] = None,
        backends: list[str] = ...,
    ) -> nixl_prepped_dlist_handle:
        """Prepare a transfer descriptor list.

        Args:
            agent_name: Agent name ("NIXL_INIT_AGENT", local name, or remote name).
            xfer_list: Transfer descriptors.
            mem_type: Optional memory type.
            backends: Optional list of backend names.

        Returns:
            Handle to the prepared descriptor list.
        """
        ...

    def estimate_xfer_cost(
        self, req_handle: nixl_xfer_handle
    ) -> tuple[int, int, str]:
        """Estimate the cost of a transfer operation.

        Args:
            req_handle: Handle to the transfer operation.

        Returns:
            Tuple of (duration_us, error_margin_us, method).
        """
        ...

    def make_prepped_xfer(
        self,
        operation: str,
        local_xfer_side: nixl_prepped_dlist_handle,
        local_indices: Union[list[int], npt.NDArray[np.int32]],
        remote_xfer_side: nixl_prepped_dlist_handle,
        remote_indices: Union[list[int], npt.NDArray[np.int32]],
        notif_msg: bytes = b"",
        backends: list[str] = ...,
        skip_desc_merge: bool = False,
    ) -> nixl_xfer_handle:
        """Create a transfer using prepared descriptor lists.

        Args:
            operation: Operation type ("WRITE" or "READ").
            local_xfer_side: Local prepared descriptor list handle.
            local_indices: Indices into local descriptor list.
            remote_xfer_side: Remote prepared descriptor list handle.
            remote_indices: Indices into remote descriptor list.
            notif_msg: Optional notification message.
            backends: Optional list of backend names.
            skip_desc_merge: Whether to skip descriptor merging.

        Returns:
            Transfer handle.
        """
        ...

    def initialize_xfer(
        self,
        operation: str,
        local_descs: nixlXferDList,
        remote_descs: nixlXferDList,
        remote_agent: str,
        notif_msg: bytes = b"",
        backends: list[str] = ...,
    ) -> nixl_xfer_handle:
        """Initialize a transfer from descriptor lists directly.

        Args:
            operation: Operation type ("WRITE" or "READ").
            local_descs: Local transfer descriptors.
            remote_descs: Remote transfer descriptors.
            remote_agent: Name of the remote agent.
            notif_msg: Optional notification message.
            backends: Optional list of backend names.

        Returns:
            Transfer handle.
        """
        ...

    def transfer(
        self, handle: nixl_xfer_handle, notif_msg: bytes = b""
    ) -> str:
        """Post a transfer for execution.

        Args:
            handle: Transfer handle.
            notif_msg: Optional notification message.

        Returns:
            Status string ("DONE", "PROC", or "ERR").
        """
        ...

    def check_xfer_state(self, handle: nixl_xfer_handle) -> str:
        """Check the state of a transfer.

        Args:
            handle: Transfer handle.

        Returns:
            Status string ("DONE", "PROC", or "ERR").
        """
        ...

    def get_xfer_telemetry(
        self, handle: nixl_xfer_handle
    ) -> nixlXferTelemetry:
        """Get telemetry information for a transfer.

        Args:
            handle: Transfer handle.

        Returns:
            Telemetry object.
        """
        ...

    def query_xfer_backend(self, handle: nixl_xfer_handle) -> str:
        """Query which backend was selected for a transfer.

        Args:
            handle: Transfer handle.

        Returns:
            Backend name.
        """
        ...

    def release_xfer_handle(self, handle: nixl_xfer_handle) -> None:
        """Release a transfer handle.

        Args:
            handle: Transfer handle.
        """
        ...

    def release_dlist_handle(self, handle: nixl_prepped_dlist_handle) -> None:
        """Release a prepared descriptor list handle.

        Args:
            handle: Descriptor list handle.
        """
        ...

    def get_new_notifs(
        self, backends: list[str] = ...
    ) -> dict[str, list[bytes]]:
        """Get new notifications from remote agents.

        Args:
            backends: Optional list of backend names.

        Returns:
            Map of agent names to notification lists.
        """
        ...

    def update_notifs(
        self, backends: list[str] = ...
    ) -> dict[str, list[bytes]]:
        """Update and get all unhandled notifications.

        Args:
            backends: Optional list of backend names.

        Returns:
            Map of agent names to notification lists.
        """
        ...

    def check_remote_xfer_done(
        self,
        remote_agent_name: str,
        lookup_tag: bytes,
        backends: list[str] = ...,
        tag_is_prefix: bool = True,
    ) -> bool:
        """Check if a remote transfer is done via notification.

        Args:
            remote_agent_name: Name of the remote agent.
            lookup_tag: Tag to match against notifications.
            backends: Optional list of backend names.
            tag_is_prefix: Whether tag is a prefix or substring.

        Returns:
            True if notification found.
        """
        ...

    def send_notif(
        self,
        remote_agent_name: str,
        notif_msg: bytes,
        backend: Optional[str] = None,
    ) -> None:
        """Send a standalone notification to a remote agent.

        Args:
            remote_agent_name: Name of the remote agent.
            notif_msg: Notification message.
            backend: Optional backend name.
        """
        ...

    def get_agent_metadata(self) -> bytes:
        """Get the full metadata of this agent.

        Returns:
            Serialized metadata.
        """
        ...

    def get_partial_agent_metadata(
        self,
        descs: nixlRegDList,
        inc_conn_info: bool = False,
        backends: list[str] = ...,
    ) -> bytes:
        """Get partial metadata for specific descriptors.

        Args:
            descs: Descriptors to include.
            inc_conn_info: Whether to include connection info.
            backends: Optional list of backend names.

        Returns:
            Serialized partial metadata.
        """
        ...

    def add_remote_agent(self, metadata: bytes) -> str:
        """Add a remote agent using its metadata.

        Args:
            metadata: Serialized metadata from remote agent.

        Returns:
            Name of the added remote agent.
        """
        ...

    def remove_remote_agent(self, agent: str) -> None:
        """Remove a remote agent.

        Args:
            agent: Name of the remote agent.
        """
        ...

    def send_local_metadata(
        self, ip_addr: str = "", port: int = ...
    ) -> None:
        """Send local metadata to a peer or server.

        Args:
            ip_addr: Optional IP address of peer.
            port: Optional port number.
        """
        ...

    def send_partial_agent_metadata(
        self,
        descs: nixlRegDList,
        inc_conn_info: bool = False,
        backends: list[str] = ...,
        ip_addr: str = "",
        port: int = ...,
        label: str = "",
    ) -> None:
        """Send partial metadata to a peer or server.

        Args:
            descs: Descriptors to include.
            inc_conn_info: Whether to include connection info.
            backends: Optional list of backend names.
            ip_addr: Optional IP address of peer.
            port: Optional port number.
            label: Optional label for metadata server.
        """
        ...

    def fetch_remote_metadata(
        self,
        remote_agent: str,
        ip_addr: str = "",
        port: int = ...,
        label: str = "",
    ) -> None:
        """Fetch remote metadata from peer or server.

        Args:
            remote_agent: Name of the remote agent.
            ip_addr: Optional IP address of peer.
            port: Optional port number.
            label: Optional label for metadata server.
        """
        ...

    def invalidate_local_metadata(
        self, ip_addr: str = "", port: int = ...
    ) -> None:
        """Invalidate local metadata at peer or server.

        Args:
            ip_addr: Optional IP address of peer.
            port: Optional port number.
        """
        ...

    def check_remote_metadata(
        self, agent: str, descs: Optional[nixlXferDList] = None
    ) -> bool:
        """Check if remote metadata is available.

        Args:
            agent: Name of the remote agent.
            descs: Optional descriptor list to check.

        Returns:
            True if metadata is available.
        """
        ...

    def get_xfer_descs(
        self,
        descs: Union[
            nixlXferDList,
            list[tuple[int, int, int]],
            npt.NDArray[np.uint64],
            "torch.Tensor",  # type: ignore[name-defined]
            list["torch.Tensor"],  # type: ignore[name-defined]
        ],
        mem_type: Optional[str] = None,
    ) -> nixlXferDList:
        """Convert various input types to nixlXferDList.

        Args:
            descs: Input descriptors.
            mem_type: Optional memory type.

        Returns:
            Transfer descriptor list.
        """
        ...

    def get_reg_descs(
        self,
        descs: Union[
            nixlRegDList,
            list[tuple[int, int, int, str]],
            npt.NDArray[np.uint64],
            "torch.Tensor",  # type: ignore[name-defined]
            list["torch.Tensor"],  # type: ignore[name-defined]
        ],
        mem_type: Optional[str] = None,
    ) -> nixlRegDList:
        """Convert various input types to nixlRegDList.

        Args:
            descs: Input descriptors.
            mem_type: Optional memory type.

        Returns:
            Registration descriptor list.
        """
        ...

    def get_serialized_descs(
        self,
        descs: Union[nixlXferDList, nixlRegDList],
    ) -> bytes:
        """Serialize a descriptor list.

        Args:
            descs: Descriptor list to serialize.

        Returns:
            Serialized bytes.
        """
        ...

    def deserialize_descs(
        self, serialized_descs: bytes
    ) -> Union[nixlXferDList, nixlRegDList]:
        """Deserialize a descriptor list.

        Args:
            serialized_descs: Serialized bytes.

        Returns:
            Deserialized descriptor list.
        """
        ...

__all__: list[str]
