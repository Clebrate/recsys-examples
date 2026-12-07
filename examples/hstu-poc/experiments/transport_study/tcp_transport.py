"""Persistent TCP KV reads into caller-owned host memory; no tensor dependency.

Configuration and connections happen once. Each request uses a one-byte trigger
per stream; payloads are memoryview ranges, never pickled/serialized KV objects.
The client callback fires after every stream has received the specified layer.
Only one request may be in flight, and callbacks must not call wait()/configure().
"""
from __future__ import annotations

import json
import os
import socket
import struct
import threading
import time


_LENGTH = struct.Struct("!Q")
_HELLO = struct.Struct("!II")
_MAX_CONFIG_BYTES = 16 << 20


def _byte_view(buffer, *, writable=False):
    view = memoryview(buffer)
    if not view.c_contiguous:
        raise ValueError("A contiguous host buffer is required")
    if view.format != "B" or view.ndim != 1:
        view = view.cast("B")
    if writable and view.readonly:
        raise ValueError("The receive buffer must be writable")
    return view


def _receive_exact(sock, view, chunk_bytes=1 << 20):
    offset = 0
    while offset < len(view):
        n = sock.recv_into(view[offset:offset + min(chunk_bytes, len(view) - offset)])
        if n == 0:
            raise ConnectionError("TCP peer closed before the requested bytes arrived")
        offset += n


def _receive_bytes(sock, count):
    value = bytearray(count)
    _receive_exact(sock, memoryview(value))
    return bytes(value)


def _read_frame(sock):
    size, = _LENGTH.unpack(_receive_bytes(sock, _LENGTH.size))
    if size > _MAX_CONFIG_BYTES:
        raise ValueError("TCP configuration/error frame exceeds the configured limit")
    return _receive_bytes(sock, size)


def _write_frame(sock, data):
    sock.sendall(_LENGTH.pack(len(data)))
    sock.sendall(data)


def _socket_options(sock, timeout, buffer_bytes):
    sock.settimeout(timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if buffer_bytes:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, buffer_bytes)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, buffer_bytes)


def _socket_metadata(sock, index):
    return dict(stream=index, local=list(sock.getsockname()), peer=list(sock.getpeername()),
                send_buffer_bytes=sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF),
                receive_buffer_bytes=sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF),
                tcp_nodelay=bool(sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)))


def _current_socket_metadata(sock, index, fallback):
    """Read live buffer sizes (autotuning may have changed them since connect)."""
    try:
        return _socket_metadata(sock, index)
    except OSError:
        # Preserve endpoints and the last successful sizes after cleanup.
        return dict(fallback)


def _pin(cores, index):
    if cores is not None:
        if not hasattr(os, "sched_setaffinity"):
            raise RuntimeError("Thread CPU affinity is unavailable on this platform")
        os.sched_setaffinity(0, {cores[index]})


def _settings(streams, timeout, chunk_bytes, cores):
    if streams not in (1, 4):
        raise ValueError("streams must be 1 or 4")
    if timeout <= 0 or chunk_bytes <= 0:
        raise ValueError("timeout and chunk_bytes must be positive")
    if cores is not None and len(cores) != streams:
        raise ValueError("Supply exactly one CPU core per stream")


def _plan(layers, streams, *, local_bytes=None, remote_bytes=None):
    """Validate ranges; split each range across all streams without changing it."""
    if not isinstance(layers, (list, tuple)) or not layers:
        raise ValueError("A nonempty list of layers is required")
    plans = [[] for _ in range(streams)]
    for layer in layers:
        for plan in plans:
            plan.append([])
        for item in layer:
            if len(item) != 3:
                raise ValueError("Each range must be (remote_offset, local_offset, bytes)")
            if any(not isinstance(x, int) or isinstance(x, bool) for x in item):
                raise ValueError("Range fields must be integers")
            remote, local, size = item
            if min(remote, local) < 0 or size <= 0:
                raise ValueError("Offsets must be nonnegative and sizes positive")
            if local_bytes is not None and local + size > local_bytes:
                raise ValueError("Range exceeds the local receive buffer")
            if remote_bytes is not None and remote + size > remote_bytes:
                raise ValueError("Range exceeds the remote source buffer")
            for i in range(streams):
                lo, hi = size * i // streams, size * (i + 1) // streams
                if hi > lo:
                    plans[i][-1].append((remote + lo, local + lo, hi - lo))
    return plans


class TcpServer:
    """Serve one persistent client, reading ranges directly from ``buffer``.

    Construction binds/listens immediately, so ``address`` is available for port=0.
    ``serve_until_shutdown`` blocks and propagates worker errors to its caller.
    """

    def __init__(self, buffer, bind_host, port, *, streams=1, timeout=120,
                 chunk_bytes=1 << 20, buffer_bytes=4 << 20, worker_cores=None):
        _settings(streams, timeout, chunk_bytes, worker_cores)
        self.buffer = _byte_view(buffer)
        self.streams, self.timeout, self.chunk_bytes = streams, timeout, chunk_bytes
        self.buffer_bytes, self.worker_cores = buffer_bytes, worker_cores
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.settimeout(timeout)
        self.listener.bind((bind_host, port))
        self.listener.listen(streams)
        self.address = self.listener.getsockname()
        self._sockets, self._metadata, self._threads = {}, {}, []
        self._plans = None
        self._lock = threading.Lock()
        self._error = None
        self._closed = False

    def metadata(self):
        for index, sock in list(self._sockets.items()):
            self._metadata[index] = _current_socket_metadata(sock, index, self._metadata[index])
        return dict(transport="tcp", streams=self.streams, listen=list(self.address),
                    chunk_bytes=self.chunk_bytes, worker_cores=self.worker_cores,
                    buffer_bytes_requested=self.buffer_bytes,
                    connections=[self._metadata[k] for k in sorted(self._metadata)])

    def _fail(self, error):
        with self._lock:
            if self._error is None:
                self._error = error
        for sock in list(self._sockets.values()):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _worker(self, index, sock):
        try:
            _pin(self.worker_cores, index)
            while True:
                operation = _receive_bytes(sock, 1)
                if operation == b"X":
                    return
                if operation == b"C" and index == 0:
                    try:
                        config = json.loads(_read_frame(sock))
                        if config["streams"] != self.streams:
                            raise ValueError("Client/server stream count mismatch")
                        plans = _plan(config["layers"], self.streams,
                                      remote_bytes=len(self.buffer))
                        self._plans = plans
                    except Exception as error:
                        sock.sendall(b"E")
                        _write_frame(sock, str(error).encode())
                        raise
                    sock.sendall(b"A")
                    continue
                if operation != b"R" or self._plans is None:
                    raise ValueError("Unexpected TCP operation or missing configuration")
                for layer in self._plans[index]:
                    for remote, _local, size in layer:
                        sock.sendall(self.buffer[remote:remote + size])
        except Exception as error:
            self._fail(error)

    def serve_until_shutdown(self):
        try:
            while len(self._sockets) < self.streams:
                sock, _peer = self.listener.accept()
                try:
                    _socket_options(sock, self.timeout, self.buffer_bytes)
                    index, count = _HELLO.unpack(_receive_bytes(sock, _HELLO.size))
                    if count != self.streams or index >= count or index in self._sockets:
                        raise ValueError("Invalid or duplicate TCP stream handshake")
                    self._sockets[index] = sock
                    self._metadata[index] = _socket_metadata(sock, index)
                except Exception:
                    sock.close()
                    raise
            for index in range(self.streams):
                thread = threading.Thread(target=self._worker,
                                          args=(index, self._sockets[index]),
                                          name=f"kv-tcp-send-{index}", daemon=True)
                self._threads.append(thread)
                thread.start()
            for thread in self._threads:
                thread.join()
            if self._error is not None:
                raise RuntimeError("TCP server worker failed") from self._error
        finally:
            self.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.listener.close()
        for sock in list(self._sockets.values()):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()


class TcpClient:
    """Receive into caller-owned writable host memory; one request in flight.

    ``configure(layers)`` is synchronous and outside timing. ``start(seq, callback)``
    starts a request; callback(layer_index) runs once that layer is fully received.
    ``wait`` propagates receive/callback exceptions. ``seq`` identifies the local
    request; wire framing is an ordered one-byte trigger on each TCP connection.
    """

    def __init__(self, buffer, peer_host, port, *, streams=1, timeout=120,
                 chunk_bytes=1 << 20, buffer_bytes=4 << 20, worker_cores=None):
        _settings(streams, timeout, chunk_bytes, worker_cores)
        self.buffer = _byte_view(buffer, writable=True)
        self.streams, self.timeout, self.chunk_bytes = streams, timeout, chunk_bytes
        self.buffer_bytes = buffer_bytes
        self.worker_cores = worker_cores
        self._condition = threading.Condition()
        self._sockets, self._threads, self._metadata = [], [], []
        self._plans = None
        self._generation = 0
        self._closed = self._busy = False
        self._error = None
        self._callback = None
        self._layer_counts = []
        self._remaining = 0
        self.seq = None
        try:
            deadline = time.monotonic() + timeout
            for index in range(streams):
                while True:
                    try:
                        sock = socket.create_connection((peer_host, port),
                                                        timeout=max(.01, deadline-time.monotonic()))
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(.05)
                _socket_options(sock, timeout, buffer_bytes)
                sock.sendall(_HELLO.pack(index, streams))
                self._sockets.append(sock)
                self._metadata.append(_socket_metadata(sock, index))
        except Exception:
            self.close()
            raise

    def metadata(self):
        for index, sock in enumerate(self._sockets):
            self._metadata[index] = _current_socket_metadata(sock, index, self._metadata[index])
        return dict(transport="tcp", streams=self.streams,
                    chunk_bytes=self.chunk_bytes, worker_cores=self.worker_cores,
                    buffer_bytes_requested=self.buffer_bytes,
                    connections=list(self._metadata))

    def configure(self, layers):
        with self._condition:
            if self._busy or self._closed:
                raise RuntimeError("Cannot configure a busy or closed TCP client")
            if self._error is not None:
                raise RuntimeError("TCP client failed earlier") from self._error
        plans = _plan(layers, self.streams, local_bytes=len(self.buffer))
        data = json.dumps(dict(streams=self.streams, layers=layers),
                          separators=(",", ":")).encode()
        if len(data) > _MAX_CONFIG_BYTES:
            raise ValueError("TCP configuration exceeds the configured limit")
        try:
            self._sockets[0].sendall(b"C")
            _write_frame(self._sockets[0], data)
            response = _receive_bytes(self._sockets[0], 1)
            if response == b"E":
                raise ValueError("TCP server rejected plan: " + _read_frame(self._sockets[0]).decode())
            if response != b"A":
                raise ValueError("Unexpected TCP configuration acknowledgment")
        except Exception as error:
            self._fail(error)
            raise
        self._plans = plans
        if not self._threads:
            for index in range(self.streams):
                thread = threading.Thread(target=self._worker, args=(index,),
                                          name=f"kv-tcp-recv-{index}", daemon=True)
                self._threads.append(thread)
                thread.start()

    def _fail(self, error):
        with self._condition:
            if self._error is None:
                self._error = error
            self._condition.notify_all()
        for sock in self._sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _worker(self, index):
        generation = 0
        try:
            _pin(self.worker_cores, index)
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._closed or self._error is not None
                                             or self._generation > generation)
                    if self._closed or self._error is not None:
                        return
                    generation = self._generation
                    plan = self._plans[index]
                sock = self._sockets[index]
                sock.sendall(b"R")
                for layer_index, layer in enumerate(plan):
                    for _remote, local, size in layer:
                        _receive_exact(sock, self.buffer[local:local+size], self.chunk_bytes)
                    with self._condition:
                        self._layer_counts[layer_index] += 1
                        complete = self._layer_counts[layer_index] == self.streams
                    if complete and self._callback is not None:
                        self._callback(layer_index)
                with self._condition:
                    self._remaining -= 1
                    if self._remaining == 0:
                        self._busy = False
                        self._condition.notify_all()
        except Exception as error:
            self._fail(error)

    def start(self, seq, callback=None):
        with self._condition:
            if self._plans is None:
                raise RuntimeError("Configure the TCP client before starting requests")
            if self._closed or self._busy:
                raise RuntimeError("TCP client is closed or already has an in-flight request")
            if self._error is not None:
                raise RuntimeError("TCP client failed earlier") from self._error
            self.seq, self._callback = seq, callback
            self._layer_counts = [0] * len(self._plans[0])
            self._remaining = self.streams
            self._busy = True
            self._generation += 1
            self._condition.notify_all()

    def wait(self, timeout=None):
        with self._condition:
            ready = self._condition.wait_for(lambda: not self._busy or self._error is not None
                                             or self._closed,
                                             timeout=self.timeout + 5 if timeout is None else timeout)
            if not ready:
                error = TimeoutError("Timed out waiting for the TCP request")
            elif self._error is not None:
                raise RuntimeError("TCP receive worker failed") from self._error
            elif self._busy:
                raise RuntimeError("TCP client closed before its request completed")
            else:
                return
        self._fail(error)
        raise error

    def close(self):
        with self._condition:
            if self._closed:
                return
            graceful = not self._busy and self._error is None
            self._closed = True
            self._condition.notify_all()
        for sock in self._sockets:
            if graceful:
                try:
                    sock.sendall(b"X")
                except OSError:
                    pass
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=2)
