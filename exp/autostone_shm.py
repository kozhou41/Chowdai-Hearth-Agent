"""Windows transport for the AutoStone binary protocol.

Each request owns cell (sequence - 1) % slots until its response is consumed.
The writer publishes the four-byte magic last, then signals the shared
auto-reset event. Readers drain consecutive cells because signals can merge.
Only the TCP connection that negotiated this channel controls its lifetime.
"""

from collections import deque
from contextlib import ExitStack
import ctypes
from math import prod
import mmap
import os
import struct
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

import numpy as np

from autostone_native_validate import decode_slim


VERSION = 1
CAPACITY = 16 * 1024 * 1024
HEADER = struct.Struct("<4sQI")
CELL_SIZE = HEADER.size + CAPACITY
REQUEST = b"HPRQ"
RESPONSE = b"HPRS"
EMPTY = bytes(4)
TENSOR_MAGIC = b"HPT1"
TENSOR_HEADER = struct.Struct("<BBHBBQHHH4s")
TENSOR_CAPACITY = 18 * 1024 * 1024  # 1024 rows at C=T=A=64, including six components.
_POSITIONS = np.arange(64, dtype=np.uint8)
EMPTY_HISTORY = {
    "ev_src": np.frombuffer(b"", "<i4"), "ev_tgt": np.frombuffer(b"", "<i4"),
    "ev_meta": np.frombuffer(b"", "u1").reshape(0, 5),
    "ev_delta": np.frombuffer(b"", "<f4").reshape(0, 6),
}


def tensor_fields(cfg, rows, cards, tokens, actions):
    """HPT1 columns in wire order. No inter-column or inter-row alignment."""
    yield "lengths", "u1", (rows, 4)
    yield "dense_meta", "u1", (rows,)
    yield "dense", "<f4", (rows, cfg.dense_dim)
    for name in ("deck", "played"):
        yield name, "<i4", (rows, cards)
        yield name + "_counts", "<f4", (rows, cards)
    yield "tok_ids", "<i4", (rows, tokens)
    yield "tok_zone", "u1", (rows, tokens)
    yield "tok_slot", "u1", (rows, tokens)
    yield "tok_attrs", "<f4", (rows, tokens, cfg.tok_attr_dim)
    if cfg.max_comp:
        yield "tok_comp_ids", "<i4", (rows, tokens, cfg.max_comp)
        yield "tok_comp_roles", "u1", (rows, tokens, cfg.max_comp)
    yield "tok_mask", "u1", (rows, tokens)
    yield "act_info", "<i2", (rows, actions, 5)
    yield "act_ids", "<i4", (rows, actions, 2)
    yield "act_flags", "<f4", (rows, actions, 4)
    yield "act_mask", "u1", (rows, actions)


class TensorBatch:
    """Column views over one validated snapshot or an exclusive pinned tile."""

    __slots__ = ("columns", "lengths", "dense_meta")

    def __init__(self, columns, lengths, dense_meta=None):
        self.columns = columns
        self.lengths = lengths
        self.dense_meta = np.ones(len(lengths), np.uint8) if dense_meta is None else dense_meta

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            # Only eager fallback needs a slim row. Graph retries select columns below.
            deck, played, tokens, actions = self.lengths[index]
            row = dict(EMPTY_HISTORY, _premasked=True, _is_own_eot=bool(self.dense_meta[index] & 2))
            for name, array in self.columns.items():
                if name == "dense":
                    row[name] = array[index]
                elif not name.endswith("_mask"):
                    width = (tokens if name.startswith("tok_") else actions if name.startswith("act_")
                             else deck if name.startswith("deck") else played)
                    row[name] = array[index, :width]
            return row
        if isinstance(index, list):
            index = np.asarray(index, dtype=np.intp)
        lengths = self.lengths[index]
        deck, played, tokens, actions = lengths.max(axis=0, initial=0)
        cards = max(deck, played)
        columns = {}
        for name, array in self.columns.items():
            width = (tokens if name.startswith("tok_") else actions if name.startswith("act_")
                     else array.shape[1] if name == "dense" else cards)
            columns[name] = array[index, :width]
        return TensorBatch(columns, lengths, self.dense_meta[index])

    @classmethod
    def concat(cls, batches, *, buffers=None):
        if len(batches) == 1:
            return batches[0]
        lengths = np.concatenate([batch.lengths for batch in batches])
        columns = {}
        for name in batches[0].columns:
            arrays = [batch.columns[name] for batch in batches]
            width = max(array.shape[1] for array in arrays)
            if buffers is None and all(array.shape[1] == width for array in arrays):
                columns[name] = np.concatenate(arrays)
                continue
            shape = (len(lengths), width, *arrays[0].shape[2:])
            dtype = np.result_type(*arrays)
            if buffers is None:
                target = np.empty(shape, dtype)
            else:
                # Only the synchronous inference thread leases this storage.
                # The result tensors returned to listeners own their data.
                size = prod(shape)
                buf = buffers.get(name)
                if buf is None or buf.dtype != dtype or buf.size < size:
                    buf = buffers[name] = np.empty(size, dtype)
                target = buf[:size].reshape(shape)
            start = 0
            for array in arrays:
                target[start:start + len(array), :array.shape[1]] = array
                if array.shape[1] < width:
                    target[start:start + len(array), array.shape[1]:] = 0
                start += len(array)
            columns[name] = target
        return cls(columns, lengths, np.concatenate([batch.dense_meta for batch in batches]))

    def validate(self, vocab_size, comp_role_vocab=8):
        columns = self.columns
        for name, array in columns.items():
            if array.dtype.kind == "f":
                if not np.isfinite(array).all():
                    raise ValueError("Nonfinite tensor wire feature")
            elif name in ("deck", "played", "tok_ids", "tok_comp_ids", "act_ids"):
                # HPT1 IDs are signed int32. A negative value viewed as uint32
                # is larger than every legal ID, saving a second reduction.
                if array.view("<u4").max(initial=0) > min(vocab_size, 0x7fffffff):
                    raise ValueError("Card ID outside the checkpoint vocabulary")
        if columns["tok_zone"].max(initial=0) >= 9:
            raise ValueError("Invalid entity zone")
        if "tok_comp_roles" in columns and columns["tok_comp_roles"].max(initial=0) >= comp_role_vocab:
            raise ValueError("Invalid token component role")
        for i, name in enumerate(("deck", "played", "tok", "act")):
            if i < 2:
                counts = columns[name + "_counts"]
                padding = _POSITIONS[:counts.shape[1]] >= self.lengths[:, i:i + 1]
                if ((counts != 0) & padding).any():
                    raise ValueError("Invalid padded card count")
            elif name + "_mask" in columns:
                mask = columns[name + "_mask"].view(np.uint8)
                if not np.array_equal(mask, _POSITIONS[:mask.shape[1]] < self.lengths[:, i:i + 1]):
                    raise ValueError("Invalid tensor mask or length")
        if "act_info" in columns:
            info = columns["act_info"]
            if (info[..., 0].view("<u2").max(initial=0) >= 12 or
                    (np.maximum(info[..., 1], info[..., 2]) > self.lengths[:, 2, None]).any()):
                raise ValueError("Invalid action type or entity pointer")


def decode_tensor(payload, cfg, vocab_size, config_id, *, expected=None, staging=None, stage=None):
    """Validate the actual inference snapshot, never a mutable precursor of it.

    Validate even padding that will be dropped when placing rows into tighter
    graphs. A listener exclusively owns its compact snapshot through replay.
    """
    if len(payload) < TENSOR_HEADER.size or len(payload) > TENSOR_CAPACITY:
        raise ValueError("Invalid tensor frame length")
    if not isinstance(payload, bytes):
        payload = bytes(payload) if staging is None else staging.snapshot(payload)
    op, slot, count, version, mask, fingerprint, c, t, a, magic = TENSOR_HEADER.unpack_from(payload)
    if (magic != TENSOR_MAGIC or op not in (22, 23) or (op == 22 and a) or
            not 1 <= count <= 1024 or max(c, t, a) > 64 or
            (expected is not None and expected != (op, slot, count))):
        raise ValueError("Invalid tensor header or dimensions")
    if (cfg.history_mode != "none" or (version, mask, fingerprint) != (
            getattr(cfg, "eot_mask_version", 1), cfg.mask_eot_dead_features, config_id)):
        raise ValueError("Tensor wire configuration does not match the loaded slot")
    offset = TENSOR_HEADER.size
    columns = {}
    for name, dtype, shape in tensor_fields(cfg, count, c, t, a):
        if op == 22 and name.startswith("act_"):
            continue
        field = np.frombuffer(payload, dtype=dtype, count=prod(shape), offset=offset).reshape(shape)
        columns[name] = field
        offset += field.nbytes
    if offset != len(payload):
        raise ValueError("Trailing bytes in tensor frame")
    lengths = columns.pop("lengths")
    flags = columns.pop("dense_meta")
    deck, played, tokens, actions = lengths.max(axis=0)
    if (max(deck, played), tokens, actions) != (c, t, a) or ((flags != 1) & (flags != 3)).any():
        raise ValueError("Invalid tensor lengths or masking flags")
    batch = TensorBatch(columns, lengths, flags)
    role_vocab = getattr(cfg, "comp_role_vocab", 8)
    batch.validate(vocab_size, 9)
    if role_vocab == 8 and "tok_comp_roles" in columns:
        roles = columns["tok_comp_roles"]
        if roles.max(initial=0) == 8:
            columns["tok_comp_roles"] = np.where(roles == 8, 2, roles).astype(roles.dtype, copy=False)
    if stage is not None:
        # Older callers supply a packing callback. A frame can now have
        # several tiles, so retain the complete snapshot for fallback.
        stage(batch)
    return batch


if os.name == "nt":
    from ctypes import wintypes as wt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateEventW.argtypes = (wt.LPVOID, wt.BOOL, wt.BOOL, wt.LPCWSTR)
    kernel.CreateEventW.restype = wt.HANDLE
    kernel.OpenEventW.argtypes = (wt.DWORD, wt.BOOL, wt.LPCWSTR)
    kernel.OpenEventW.restype = wt.HANDLE
    kernel.SetEvent.argtypes = (wt.HANDLE,)
    kernel.SetEvent.restype = wt.BOOL
    kernel.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
    kernel.WaitForSingleObject.restype = wt.DWORD
    kernel.CloseHandle.argtypes = (wt.HANDLE,)
    kernel.CloseHandle.restype = wt.BOOL


class _WinEvent:
    def __init__(self, name, *, create):
        if create:
            ctypes.set_last_error(0)
            self.handle = kernel.CreateEventW(None, False, False, name)
            if self.handle and ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
                self.close()
                raise FileExistsError(name)
        else:
            # SYNCHRONIZE | EVENT_MODIFY_STATE
            self.handle = kernel.OpenEventW(0x100002, False, name)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())

    def wait(self, milliseconds):
        result = kernel.WaitForSingleObject(self.handle, milliseconds)
        if result == 0x102:  # WAIT_TIMEOUT
            return False
        if result != 0:
            raise ctypes.WinError(ctypes.get_last_error())
        return True

    def signal(self):
        if not kernel.SetEvent(self.handle):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle:
            kernel.CloseHandle(self.handle)
            self.handle = None


class DeferredResponse:
    """Leave the listener free to decode cell two while cell one runs on the GPU."""

    def __init__(self, future, encode):
        self.future = future
        self.encode = encode
        self.deadline = monotonic() + 120

    def result(self):
        return self.encode(self.future.result(timeout=max(0, self.deadline - monotonic())))


class ShmChannel:
    """One producer and one listener per negotiated ring."""

    def __init__(self, infer, slot, *, slots=2, tensor=False):
        if os.name != "nt":
            raise OSError("AutoStone named shared memory requires Windows")
        if type(slot) is not int or not 0 <= slot <= 255:
            raise ValueError("Invalid shared-memory model slot")
        if type(slots) is not int or not 2 <= slots <= 4:
            raise ValueError("Shared-memory ring must have 2..4 slots")
        self.slot = slot
        self.slots = slots
        self.tensor = tensor
        self.capacity = TENSOR_CAPACITY if tensor else CAPACITY
        self.cell_size = HEADER.size + self.capacity
        self.infer = infer
        self.closed = Event()
        self._lock = Lock()
        self._waiting = Lock()
        name = rf"Local\HearthPilot_{os.getpid()}_{uuid4().hex}"
        self.info = {"name": name, "version": VERSION, "capacity": self.capacity,
                     "slots": slots, "tensor": tensor}
        self._thread = Thread(target=self._listen, daemon=True, name="AutoStone SHM")
        with ExitStack() as resources:
            self._memory = resources.enter_context(mmap.mmap(-1, slots * self.cell_size, tagname=name))
            self._req = _WinEvent(name + "_req", create=True)
            resources.callback(self._req.close)
            self._resp = _WinEvent(name + "_resp", create=True)
            resources.callback(self._resp.close)
            self._resources = resources.pop_all()

    def start(self):
        with self._lock:
            if self.closed.is_set():
                raise RuntimeError("Channel already closed")
            self._thread.start()

    def _release(self):
        self.closed.set()
        with self._waiting, self._lock:
            self._resources.close()

    def close(self):
        self._release()
        if self._thread.is_alive():
            # Inference may still own the immutable request snapshot. No OS
            # resources remain attached to it after a client disconnect.
            self._thread.join(timeout=.25)

    def _wake(self, _):
        # A completion and a new request may wake the listener at the same time.
        with self._lock:
            if not self.closed.is_set():
                self._req.signal()

    @staticmethod
    def _error(error):
        return b"\x01" + str(error).encode("utf-8", "replace")[:CAPACITY - 1]

    def _submit(self, payload):
        try:
            if len(payload) < 4 or payload[1] != self.slot:
                raise ValueError("Invalid shared-memory slot or request size")
            op, _, count = struct.unpack_from("<BBH", payload)
            if op in (22, 23):
                if not self.tensor or not isinstance(payload, memoryview):
                    raise ValueError("Tensor layout not negotiated")
            elif (isinstance(payload, memoryview) or op not in (1, 2, 3, 4, 5, 11, 12, 13)
                  or (op in (1, 11)) != (count == 0)):
                raise ValueError("Invalid inference opcode or count")
            response = self.infer(payload)
            if isinstance(response, DeferredResponse):
                response.future.add_done_callback(self._wake)
            return response
        except Exception as error:
            return self._error(error)

    def _publish(self, sequence, response):
        if isinstance(response, DeferredResponse):
            try:
                response = response.result()
            except Exception as error:
                response = self._error(error)
        if not 0 < len(response) <= self.capacity:
            response = b"\x01Invalid shared-memory response length"
        offset = ((sequence - 1) % self.slots) * self.cell_size
        body = offset + HEADER.size
        with self._lock:
            if self.closed.is_set():
                return
            self._memory[body:body + len(response)] = response
            struct.pack_into("<QI", self._memory, offset + 4, sequence, len(response))
            self._memory[offset:offset + 4] = RESPONSE
            self._resp.signal()

    def _listen(self):
        sequence = 1
        pending = deque()
        corrupt = False
        try:
            while not self.closed.is_set():
                # Hold only the handle-lifetime lock during the wait. GPU
                # completion must be able to signal this same event immediately.
                with self._waiting:
                    if self.closed.is_set():
                        return
                    if not self._req.wait(100) and not pending:
                        continue
                while not self.closed.is_set():
                    # Different opcodes may finish out of order. The client
                    # consumes responses in sequence, even for rejected frames.
                    while pending:
                        seq, response = pending[0]
                        if isinstance(response, DeferredResponse) and not response.future.done():
                            if monotonic() < response.deadline:
                                break
                            self._publish(seq, b"\x01AutoStone SHM inference timeout")
                            return
                        self._publish(seq, response)
                        pending.popleft()
                    if corrupt and not pending:
                        return
                    if corrupt or len(pending) == self.slots:
                        break
                    offset = ((sequence - 1) % self.slots) * self.cell_size
                    body = offset + HEADER.size
                    # Keep the mapping alive only until the listener has
                    # detached every view. Future callbacks can still wake us.
                    with self._waiting:
                        if self.closed.is_set():
                            return
                        if self._memory[offset:offset + 4] in (EMPTY, RESPONSE):
                            if pending or not any(self._memory[pos:pos + 4] == REQUEST
                                                  for pos in range(0, self.slots * self.cell_size,
                                                                   self.cell_size) if pos != offset):
                                break
                            # The producer may have published both since the
                            # first read. A genuine gap invalidates the lease.
                            if self._memory[offset:offset + 4] != REQUEST:
                                return
                        magic, incoming, size = HEADER.unpack_from(self._memory, offset)
                        corrupt = magic != REQUEST or incoming != sequence or not 0 < size <= self.capacity
                        direct = not corrupt and self.tensor and self._memory[body] in (22, 23)
                        if direct:
                            with memoryview(self._memory)[body:body + size] as view:
                                reply = self._submit(view)
                        elif not corrupt:
                            payload = self._memory[body:body + size]
                    if not direct:
                        reply = (b"\x01Invalid shared-memory header or sequence" if corrupt
                                 else self._submit(payload))
                    pending.append((sequence, reply))
                    sequence += 1
        finally:
            self._release()
