"""Policy-server transport without robot-hardware dependencies."""

from collections.abc import Callable, Mapping
from time import perf_counter
from typing import Any, Protocol


class PolicyTransport(Protocol):
    def get_server_metadata(self) -> dict[str, Any]: ...

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]: ...


class OpenPIWebsocketTransport:
    """Thin validated wrapper around H100's standard OpenPI websocket client."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        api_key: str | None = None,
        client_factory: Callable[..., Any] | None = None,
        clock: Callable[[], float] = perf_counter,
    ) -> None:
        if not host:
            raise ValueError("policy host must not be empty")
        if not 1 <= int(port) <= 65535:
            raise ValueError("policy port must be in [1, 65535]")
        if client_factory is None:
            from openpi_client.websocket_client_policy import WebsocketClientPolicy

            client_factory = WebsocketClientPolicy
        self._client = client_factory(host=host, port=int(port), api_key=api_key)
        self._clock = clock
        self._last_latency_s: float | None = None

    @property
    def last_latency_s(self) -> float | None:
        return self._last_latency_s

    def get_server_metadata(self) -> dict[str, Any]:
        metadata = self._client.get_server_metadata()
        if not isinstance(metadata, Mapping):
            raise TypeError("policy server metadata must be a mapping")
        return dict(metadata)

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        started_s = self._clock()
        response = self._client.infer(observation)
        ended_s = self._clock()
        latency_s = float(ended_s - started_s)
        if latency_s < 0.0:
            raise RuntimeError("monotonic inference clock moved backwards")
        self._last_latency_s = latency_s
        if not isinstance(response, Mapping):
            raise TypeError("policy response must be a mapping")
        if "actions" not in response:
            raise ValueError("policy response is missing actions")
        return dict(response)
