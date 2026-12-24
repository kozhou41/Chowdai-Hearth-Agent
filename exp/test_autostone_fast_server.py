import struct
import sys
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import autostone_gpu_server as server


def config(history_mode="none"):
    return SimpleNamespace(history_mode=history_mode, max_events=16, max_comp=0, ev_type_vocab=16, dense_dim=1,
                           tok_attr_dim=0, mask_eot_dead_features=False, use_delta_head=True,
                           use_clock_head=True, arch_version=3)


def payload(opcode, count, data, *, slot=0):
    return server.REQUEST_HEADER.pack(opcode, slot, count) + data


def state(value, *, actions=False):
    data = struct.pack("<fiiii", value, 0, 0, 0, 0)
    return data + (struct.pack("<i", 0) if actions else b"")


def policy_state(value, *, event_type=None, flag=0.0):
    data = state(value)
    if event_type is not None:
        data = data[:-4] + struct.pack("<iii5B6f", 1, 0, 0, event_type, 0, 0, 0, 0, *([0] * 6))
    return data + struct.pack("<i5h2i4f", 1, *([0] * 7), flag, 0, 0, 0)


def two_action_row(value):
    reader = server.FrameReader(state(value) + struct.pack("<i", 2) + bytes(68))
    row = reader.state(1, 0, 0)
    reader.actions(row)
    return row


class GatedWorker(server.InferenceWorker):
    def __init__(self, **kwargs):
        self.gate = Event()
        super().__init__("cpu", False, False, fast_sampling=True, **kwargs)

    def run_fast(self):
        self.gate.wait()
        super().run_fast()

    def close(self):
        self.gate.set()
        super().close()


class FastServerTests(unittest.TestCase):
    def worker(self, **kwargs):
        worker = server.InferenceWorker("cpu", False, False, **kwargs)
        self.addCleanup(worker.close)
        return worker

    def gated_worker(self, **kwargs):
        worker = GatedWorker(**kwargs)
        self.addCleanup(worker.close)
        return worker

    def fast_backend(self, **kwargs):
        predict = Mock(**kwargs)
        module_patch = patch.dict(sys.modules, {
            "autostone_fast_inference": SimpleNamespace(predict_fast=predict),
        })
        module_patch.start()
        self.addCleanup(module_patch.stop)
        return predict

    def policy_handler(self):
        worker = self.worker(fast_sampling=True, policy_cache=True)
        worker.slots[0] = torch.nn.Module().eval(), {}, config(), 0
        rpc = server.AutoServer(("127.0.0.1", 0), worker)
        self.addCleanup(rpc.server_close)
        handler = object.__new__(server.Handler)
        handler.server = rpc
        return worker, handler

    @staticmethod
    def enqueue(worker, slot, opcode, rows, *, policy_keys=None):
        request = server.SamplingRequest(slot, opcode, rows, policy_keys=policy_keys)
        worker.queue.put(request)
        return request.future

    def test_backlog_batches_policy_by_model_and_preserves_request_order(self):
        worker = self.gated_worker()
        model, other = object(), object()
        cfg = config()
        slot = model, {}, cfg, 0
        other_slot = other, {}, cfg, 0
        history_slot = model, {}, config("full"), 0
        worker.predict = Mock(side_effect=lambda model, size, cfg, op, rows, **kw: rows)
        requests = [
            (slot, 1, [11]),
            (other_slot, 1, [21]),
            (slot, 3, [12, 13]),
            (slot, 2, [31]),
            (history_slot, 1, [41]),
            (history_slot, 3, [42]),
        ]
        futures = [self.enqueue(worker, *job) for job in requests]
        worker.gate.set()
        self.assertEqual([future.result(5) for future in futures], [job[2] for job in requests])
        self.assertEqual([(call.args[0], call.args[3], call.args[4])
                          for call in worker.predict.call_args_list],
                         [(model, 3, [11, 12, 13]), (other, 1, [21]), (model, 2, [31]),
                          (model, 1, [41]), (model, 3, [42])])
        stats = worker.sampling_stats(reset=True)
        self.assertEqual(stats[3], dict(batches=2, rows=4, mean_batch_rows=2,
                                        mixed_policy_batches=1, errors=0))
        self.assertEqual(worker.sampling_stats(), {})

    def test_async_merges_queued_requests_without_fragmenting_a_full_batch(self):
        worker = self.gated_worker(fast_batch=512, async_batch=True)
        slot = object(), {}, config(), 0
        worker.predict = Mock(side_effect=lambda model, size, cfg, op, rows, **kw: rows)
        batches = [list(range(n)) for n in (128, 128, 512, 290)]
        responses = [self.enqueue(worker, slot, 2, rows) for rows in batches]
        worker.gate.set()
        self.assertEqual([response.result(5) for response in responses], batches)
        self.assertEqual([len(call.args[4]) for call in worker.predict.call_args_list], [256, 512, 290])

    def test_cross_client_coalescing_uses_first_deadline_and_never_waits_for_full_batches(self):
        with self.assertRaisesRegex(ValueError, "requires fast_sampling"):
            self.worker(fast_coalesce_us=100)
        for delay in (-1, 1000001):
            with self.assertRaisesRegex(ValueError, "fast_coalesce_us"):
                self.gated_worker(fast_coalesce_us=delay)
        worker = self.gated_worker(fast_batch=1024, fast_coalesce_us=1000000, async_batch=True)
        slot = object(), {}, config(), 0
        worker.predict = Mock(side_effect=lambda model, size, cfg, op, rows, **kw: rows)
        worker.queue = Mock(wraps=server.SimpleQueue())
        requests = [server.SamplingRequest(slot, 2, [i] * n) for i, n in enumerate((64, 448, 1024, 1))]
        requests[-1].queued -= 2  # Already older than the entire waiting budget.
        for request in requests:
            worker.queue.put(request)
        worker.gate.set()
        for request in requests:
            self.assertEqual(request.future.result(5), request.rows)
        self.assertEqual([len(call.args[4]) for call in worker.predict.call_args_list], [512, 1024, 1])
        waits = [call.kwargs["timeout"] for call in worker.queue.get.call_args_list if "timeout" in call.kwargs]
        self.assertEqual(len(waits), 1)
        self.assertTrue(0 < waits[0] <= 1.)

    def test_batch_limit_and_atomic_group(self):
        self.assertEqual(self.gated_worker().fast_batch, 256)
        self.assertEqual(server.MAX_BATCH, 512)
        worker = self.gated_worker(fast_batch=512)
        worker.predict = Mock(side_effect=lambda model, size, cfg, op, rows, **kw: rows)
        slot = object(), {}, config(), 0
        values = list(range(server.MAX_BATCH * 2 - 1))
        group = [list(range(server.MAX_BATCH + 1))]
        values_future = self.enqueue(worker, slot, 2, values)
        group_future = self.enqueue(worker, slot, 5, group)
        following = self.enqueue(worker, slot, 1, [1234])
        worker.gate.set()
        self.assertEqual(values_future.result(5), values)
        self.assertEqual(group_future.result(5), group)
        self.assertEqual(following.result(5), [1234])
        self.assertEqual([(call.args[3], len(call.args[4])) for call in worker.predict.call_args_list],
                         [(2, server.MAX_BATCH), (2, server.MAX_BATCH - 1), (5, 1), (1, 1)])

    def test_custom_batch_limit_preserves_request_order_keys_and_groups(self):
        worker = self.gated_worker(fast_batch=64, policy_cache=True)
        worker.predict = Mock(side_effect=lambda model, size, cfg, op, rows, **kw: rows)
        slot = SimpleNamespace(training=False), {}, config(), 0
        rows = list(range(65))
        keys = [str(row) for row in rows]
        root_group = [list(range(65))]
        clock_group = [list(range(66))]
        requests = [
            (3, rows, keys),
            (1, [100], ["100"]),
            (4, root_group, None),
            (5, clock_group, None),
            (2, [101], None),
        ]
        futures = [self.enqueue(worker, slot, op, rows, policy_keys=keys)
                   for op, rows, keys in requests]
        worker.gate.set()
        self.assertEqual([future.result(5) for future in futures], [job[1] for job in requests])
        calls = worker.predict.call_args_list
        self.assertEqual([(call.args[3], call.args[4]) for call in calls],
                         [(3, rows[:64]), (3, [64, 100]), (4, root_group), (5, clock_group), (2, [101])])
        self.assertEqual([call.kwargs["policy_cache_input"][1] for call in calls[:2]],
                         [keys[:64], ["64", "100"]])

    def test_fast_batch_requires_fast_sampling_and_supported_limit(self):
        with self.assertRaisesRegex(ValueError, "requires fast_sampling"):
            self.worker(fast_batch=256)
        with self.assertRaisesRegex(ValueError, "fast_batch must be one of"):
            self.worker(fast_sampling=True, fast_batch=63)

    def test_failed_split_request_does_not_block_next_request(self):
        worker = self.gated_worker()
        worker.predict = Mock(side_effect=[[], [7]])
        slot = object(), {}, config(), 0
        bad = self.enqueue(worker, slot, 2, [0] * (server.MAX_BATCH + 1))
        good = self.enqueue(worker, slot, 2, [7])
        worker.gate.set()
        with self.assertRaisesRegex(ValueError, "result count"):
            bad.result(5)
        self.assertEqual(good.result(5), [7])
        self.assertEqual(worker.sampling_stats()[2]["errors"], 1)

    def test_wire_formats_and_fast_api(self):
        worker = self.worker(fast_sampling=True)
        model, cfg = object(), config()
        worker.slots[0] = (model, {"TAG_406": 1}, cfg, 1)

        def inference(model, size, cfg, opcode, rows, **kw):
            values = [row["dense"][0] + 0.5 for row in rows]
            return values if opcode == 2 else [(v, np.zeros(0, dtype="<f4")) for v in values]

        predict = self.fast_backend(side_effect=inference)
        with server.AutoServer(("127.0.0.1", 0), worker) as rpc:
            handler = object.__new__(server.Handler)
            handler.server = rpc
            self.assertEqual(handler.infer(payload(1, 0, state(1, actions=True))), struct.pack("<Bfi", 0, 1.5, 0))
            self.assertEqual(handler.infer(payload(2, 2, state(1) + state(2))), struct.pack("<Biff", 0, 2, 1.5, 2.5))
            self.assertEqual(handler.infer(payload(3, 2, state(2, actions=True) + state(1, actions=True))),
                             struct.pack("<Bififi", 0, 2, 2.5, 0, 1.5, 0))
            self.assertEqual(rpc.control({"op": "stats"}), {})
            self.assertEqual(set(rpc.control({"op": "fast_sampling_stats"})), {1, 2, 3})
            self.assertEqual([call.args[3] for call in predict.call_args_list], [1, 2, 3])
            for call in predict.call_args_list:
                self.assertEqual(call.args[:3], (model, 1, cfg))
                self.assertEqual(call.kwargs, dict(tag406_id=1, device=torch.device("cpu"), bf16=False))

    def test_validation_before_fast_inference_and_finite_outputs(self):
        worker = self.worker(fast_sampling=True)
        cfg = config()
        worker.slots[0] = (object(), {}, cfg, 0)
        predict = self.fast_backend(return_value=[np.nan])
        with server.AutoServer(("127.0.0.1", 0), worker) as rpc:
            handler = object.__new__(server.Handler)
            handler.server = rpc
            with self.assertRaisesRegex(ValueError, "Trailing bytes"):
                handler.infer(payload(2, 1, state(1) + b"x"))
            invalid_event = state(1)[:-4] + struct.pack("<iii5B6f", 1, 0, 0, 16, 0, 0, 0, 0, *([0] * 6))
            with self.assertRaisesRegex(ValueError, "Invalid event metadata"):
                handler.infer(payload(2, 1, invalid_event))
            predict.assert_not_called()
            with self.assertRaisesRegex(ValueError, "Nonfinite value logit"):
                handler.infer(payload(2, 1, state(1)))

    def test_policy_cache_exact_rows_order_and_validation(self):
        worker, handler = self.policy_handler()

        def inference(model, size, cfg, opcode, rows, **kw):
            return [(row["dense"][0], row["act_flags"][0, :1]) for row in rows]

        predict = self.fast_backend(side_effect=inference)
        a, b = policy_state(1), policy_state(1, flag=2)
        c = policy_state(2)
        a_with_event = policy_state(1, event_type=1)
        response = handler.infer(payload(3, 4, b + a + a_with_event + c))
        self.assertEqual(response, struct.pack("<Bi" + "fif" * 4, 0, 4, 1, 1, 2, 1, 1, 0, 1, 1, 0, 2, 1, 0))
        self.assertEqual(len(predict.call_args.args[4]), 3)
        self.assertEqual(handler.infer(payload(1, 0, a_with_event)), struct.pack("<Bfif", 0, 1, 1, 0))
        with self.assertRaisesRegex(ValueError, "Invalid event metadata"):
            handler.infer(payload(3, 2, a + policy_state(1, event_type=16)))
        self.assertEqual(predict.call_count, 1)
        stats = worker.sampling_stats(detailed=True)
        self.assertEqual([stats[3][name] for name in ("policy_cache_rows", "policy_cache_hits",
                                                     "policy_cache_within", "policy_cache_full_batches")],
                         [4, 0, 1, 0])
        self.assertEqual(stats[1]["policy_cache_hits"], 1)
        self.assertEqual(stats[1]["policy_cache_full_batches"], 1)

    def test_policy_cache_isolation_and_unkeyed_rows(self):
        worker, handler = self.policy_handler()
        model, vocab, cfg, tag = worker.slots[0]
        def inference(model, size, cfg, opcode, rows, **kw):
            return ([0.0] if opcode == 2 else [(0.0, np.zeros(1))]) * len(rows)

        predict = self.fast_backend(side_effect=inference)
        wire = policy_state(1)
        request = payload(1, 0, wire)
        handler.infer(request)
        worker.slots[0] = (model, vocab, cfg, tag, frozenset({1}), None)
        handler.infer(request)
        worker.slots[0] = (model, vocab, config(), tag, frozenset({1}), None)
        handler.infer(request)
        worker.slots[0] = torch.nn.Module().eval(), vocab, cfg, tag
        handler.infer(request)
        handler.infer(request)
        self.assertEqual(predict.call_count, 4)

        reader = server.FrameReader(wire)
        row = reader.state(1, 0, 0)
        reader.actions(row)
        worker.submit(worker.slots[0], 3, [row, row])
        self.assertEqual(len(predict.call_args.args[4]), 2)
        worker.slots[0] = (model, vocab, config("full"), tag)
        with patch.dict(sys.modules, {
            "autostone_fast_inference": SimpleNamespace(
                predict_fast_batch=lambda *args, **kw: (inference(*args, **kw), [])
            ),
        }):
            handler.infer(payload(3, 2, wire + wire))
            worker.slots[0] = (model, vocab, cfg, tag)
            handler.infer(payload(2, 2, state(1) * 2))
        stats = worker.sampling_stats(detailed=True)
        self.assertEqual(stats[3]["policy_cache_rows"], 0)
        self.assertEqual(stats[3]["graph_rows"], 4)
        self.assertEqual(stats[2]["policy_cache_rows"], 0)
        self.assertEqual(stats[2]["graph_rows"], 2)

    def test_policy_cache_commits_only_complete_predictions_after_tie_retry(self):
        worker, handler = self.policy_handler()
        wire = policy_state(1)
        batch = payload(3, 3, wire + wire + policy_state(2))
        logits = np.array([[4.0], [8.0]], dtype="<f4")
        graph = [(0.0, logits[0]), (0.0, logits[1])]
        backend = Mock(side_effect=[([], []), (graph.copy(), [0]), (graph.copy(), [0])])
        eager_logits = np.array([[5.0]], dtype="<f4")
        with patch.dict(sys.modules, {
            "autostone_fast_inference": SimpleNamespace(predict_fast_batch=backend),
        }), patch.object(server.InferenceWorker, "_predict_eager",
                         side_effect=[ValueError("retry failed"), [(1.0, eager_logits[0])]]) as eager:
            with self.assertRaisesRegex(ValueError, "result count"):
                handler.infer(batch)
            with self.assertRaisesRegex(ValueError, "retry failed"):
                handler.infer(batch)
            response = handler.infer(batch)
            logits[:] = eager_logits[:] = 0
            self.assertEqual(handler.infer(batch), response)
        self.assertEqual(response, struct.pack("<Bi" + "fif" * 3, 0, 3, 1, 1, 5, 1, 1, 5, 0, 1, 8))
        self.assertEqual([len(call.args[4]) for call in backend.call_args_list], [2, 2, 2])
        self.assertEqual([len(call.args[4]) for call in eager.call_args_list], [1, 1])

    def test_policy_cache_lru_row_and_byte_limits(self):
        wires = [(bytes([i]), b"actions") for i in range(4)]
        keys = [(None, wire) for wire in wires]
        one_key_bytes = sys.getsizeof(wires[0]) + sum(map(sys.getsizeof, wires[0]))
        for max_rows, max_bytes in ((2, one_key_bytes * 4), (4, one_key_bytes * 2)):
            with self.subTest(max_rows=max_rows), patch.multiple(
                server, POLICY_CACHE_ROWS=max_rows, POLICY_CACHE_KEY_BYTES=max_bytes
            ):
                cache = server.PolicyCache()
                for key in keys[:2]:
                    cache.remember(key, None, None)
                cache.entries.move_to_end(keys[0])
                cache.remember(keys[2], None, None)
                self.assertEqual(list(cache.entries), [keys[0], keys[2]])
                self.assertEqual(cache.key_bytes, 2 * one_key_bytes)

    def test_native_validation_counts_rows_in_control_stats(self):
        worker = self.worker(fast_sampling=True)
        cfg = config()
        worker.slots[0] = (object(), {"TAG_406": 1}, cfg, 1)
        self.fast_backend(return_value=[(1.5, np.zeros(0, dtype="<f4"))] * 2)
        native = Mock(return_value=True)
        with patch.dict(sys.modules, {"autostone_native_validate": SimpleNamespace(try_validate=native)}):
            with patch.object(server, "_validate") as validate:
                with server.AutoServer(("127.0.0.1", 0), worker) as rpc:
                    handler = object.__new__(server.Handler)
                    handler.server = rpc
                    handler.infer(payload(3, 2, state(1, actions=True) + state(2, actions=True)))
                    stats = rpc.control({"op": "fast_sampling_stats", "reset": True})
                    self.assertEqual(stats[3]["native_validated_rows"], 2)
                    self.assertEqual(rpc.control({"op": "fast_sampling_stats"}), {})
        validate.assert_not_called()
        native.assert_called_once()
        rows, *args = native.call_args.args
        self.assertEqual([row["dense"][0] for row in rows], [1, 2])
        self.assertEqual(args, [cfg, 1, True])

    def test_native_validation_falls_back_to_full_python_validation(self):
        enabled, disabled = self.worker(fast_sampling=True), self.worker()
        cfg = config()
        row = server.FrameReader(state(1)).state(1, 0, 0)
        row["ev_meta"] = np.array([[16, 0, 0, 0, 0]], dtype="u1")
        rows = [row]
        unused_native = Mock(return_value=True)
        fallback_cases = (
            ("missing module", enabled, None),
            ("missing validator", enabled, SimpleNamespace()),
            ("unsupported", enabled, SimpleNamespace(try_validate=Mock(return_value=NotImplemented))),
            ("truthy result", enabled, SimpleNamespace(try_validate=Mock(return_value=1))),
            ("fast sampling disabled", disabled, SimpleNamespace(try_validate=unused_native)),
        )
        for name, worker, module in fallback_cases:
            with self.subTest(name=name):
                with patch.dict(sys.modules, {"autostone_native_validate": module}):
                    with self.assertRaisesRegex(ValueError, "Invalid event metadata"):
                        worker.predict(object(), 0, cfg, 2, rows)
        unused_native.assert_not_called()

    def test_native_validation_error_propagates_without_fallback(self):
        worker = self.worker(fast_sampling=True)
        worker.slots[0] = (object(), {}, config(), 0)
        predict = self.fast_backend()
        native = Mock(side_effect=ValueError("native validation error"))
        with patch.dict(sys.modules, {"autostone_native_validate": SimpleNamespace(try_validate=native)}):
            with patch.object(server, "_validate") as validate:
                with server.AutoServer(("127.0.0.1", 0), worker) as rpc:
                    handler = object.__new__(server.Handler)
                    handler.server = rpc
                    with self.assertRaisesRegex(ValueError, "native validation error"):
                        handler.infer(payload(2, 1, state(1)))
                    stats = rpc.control({"op": "fast_sampling_stats"})[2]
                    self.assertEqual(stats["errors"], 1)
                    self.assertEqual(stats["native_validated_rows"], 0)
        validate.assert_not_called()
        predict.assert_not_called()

    def test_fallback_history_gate_and_default_off(self):
        disabled, enabled = self.worker(), self.worker(fast_sampling=True)
        graph_ties = self.worker(fast_sampling=True, bench_graph_ties=True)
        self.assertFalse(disabled.fast_sampling)
        predict = self.fast_backend(return_value=NotImplemented)
        model = Mock(return_value={"value_logit": torch.tensor([2.5])})
        row = server.FrameReader(state(1)).state(1, 0, 0)
        with patch.object(server, "pack_states", return_value={}), patch.object(server, "pack_history", return_value={}):
            for worker, mode in ((disabled, "full"), (enabled, "full"), (enabled, "none"), (graph_ties, "none")):
                self.assertEqual(list(worker.predict(model, 0, config(mode), 2, [row])), [2.5])
        self.assertEqual(model.call_count, 4)
        self.assertEqual(predict.call_count, 2)

    def test_full_history_near_tie_retries_original_batch(self):
        rows = [two_action_row(i) for i in (1, 2)]
        model = Mock()
        eager_output = [(1.0, [2.0, 0.0]), (3.0, [4.0, 0.0])]
        for sim_graph in (False, True):
            with self.subTest(sim_graph=sim_graph):
                worker = self.worker(fast_sampling=True, sim_graph=sim_graph)
                backend = Mock(return_value=([(0.0, [1.001, 1.0])] * 2, [1]))
                with patch.dict(sys.modules, {
                    "autostone_fast_inference": SimpleNamespace(predict_fast_batch=backend),
                }), patch.object(server.InferenceWorker, "_predict_eager", return_value=eager_output) as eager:
                    result = worker.submit((model, {}, config("full"), 0), 3, rows)
                self.assertEqual(result, eager_output)
                self.assertEqual(list(map(id, backend.call_args.args[4])), list(map(id, rows)))
                self.assertIs(eager.call_args.args[4], backend.call_args.args[4])
                stats = worker.sampling_stats(detailed=True)[3]
                self.assertEqual((stats["tie_rows"], stats["skipped_tie_rows"], stats["eager_rows"]), (1, 0, 2))

    def test_sim_graph_preserves_opcode_one_retries_in_mixed_batch(self):
        worker = self.gated_worker(sim_graph=True)
        slot = object(), {}, config(), 0
        rows = [two_action_row(i) for i in range(7)]
        graph = [(float(i), [1.001, 1.0] if i in (0, 2, 4, 6) else [2.0, 0.0]) for i in range(7)]
        replaced = [(20.0, [1.0, 1.001]), (60.0, [1.0, 1.001])]
        backend = Mock(return_value=(graph.copy(), [0, 2, 4, 6]))
        with patch.dict(sys.modules, {
            "autostone_fast_inference": SimpleNamespace(predict_fast_batch=backend),
        }), patch.object(server.InferenceWorker, "_predict_eager", return_value=replaced) as eager:
            jobs = [(3, rows[:2]), (1, rows[2:3]), (3, rows[3:5]), (1, rows[5:6]), (1, rows[6:])]
            futures = [self.enqueue(worker, slot, opcode, chunk) for opcode, chunk in jobs]
            worker.gate.set()
            self.assertEqual([future.result(5) for future in futures],
                             [graph[:2], replaced[:1], graph[3:5], graph[5:6], replaced[1:]])
        self.assertEqual(backend.call_args.args[3], 3)
        self.assertEqual(list(map(id, eager.call_args.args[4])), [id(rows[2]), id(rows[6])])
        stats = worker.sampling_stats(detailed=True)[3]
        self.assertEqual(stats["mixed_policy_batches"], 1)
        self.assertEqual((stats["tie_rows"], stats["skipped_tie_rows"]), (4, 2))
        self.assertEqual((stats["graph_rows"], stats["fallback_rows"], stats["eager_rows"]), (5, 2, 2))

    def test_sim_graph_only_skips_opcode_three_retries_after_graph_success(self):
        rows = [two_action_row(1), two_action_row(2)]
        graph = [(0.0, [1.001, 1.0]), (1.0, [2.0, 0.0])]
        recomputed = [(2.0, [1.0, 1.001]), (3.0, [2.0, 0.0])]
        for opcode, sim_graph, supported in ((1, True, True), (3, True, True),
                                             (3, False, True), (3, True, False)):
            with self.subTest(opcode=opcode, sim_graph=sim_graph, supported=supported):
                options = {"sim_graph": True} if sim_graph else {}
                worker = self.worker(fast_sampling=True, **options)
                backend = Mock(return_value=(graph.copy(), [0]) if supported else NotImplemented)
                with patch.dict(sys.modules, {
                    "autostone_fast_inference": SimpleNamespace(predict_fast_batch=backend),
                }), patch.object(server.InferenceWorker, "_predict_eager",
                                 return_value=recomputed[:1] if supported else recomputed) as eager:
                    result = worker.submit((object(), {}, config(), 0), opcode, rows)
                skip = supported and sim_graph and opcode == 3
                if skip:
                    eager.assert_not_called()
                    self.assertEqual(result, graph)
                else:
                    self.assertEqual(result, recomputed[:1] + graph[1:] if supported else recomputed)
                    self.assertEqual(list(map(id, eager.call_args.args[4])),
                                     list(map(id, rows[:1] if supported else rows)))
                stats = worker.sampling_stats(detailed=True)[opcode]
                self.assertEqual((stats["tie_rows"], stats["skipped_tie_rows"]), (int(supported), int(skip)))

    def test_sim_graph_requires_fast_sampling_and_excludes_other_modes(self):
        with self.assertRaisesRegex(ValueError, "requires fast_sampling"):
            self.worker(sim_graph=True)
        for option in ("bench_graph_ties", "bench_audit_ties", "policy_cache"):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "mutually exclusive"):
                self.worker(fast_sampling=True, sim_graph=True, **{option: True})

    def test_tie_diagnostics_never_skip_an_unserved_partition(self):
        rows = [two_action_row(i) for i in range(3)]
        graph = [(1., [1., 0.]), None, (3., [1., 1.])]
        eager = [(2., [0., 1.]), (4., [1., 0.])]
        for option in ("sim_graph", "bench_graph_ties", "bench_audit_ties"):
            with self.subTest(option=option):
                audit = option == "bench_audit_ties"
                worker = self.worker(fast_sampling=True, **{option: True})
                with patch("autostone_fast_inference.predict_fast_batch", return_value=(graph.copy(), [1, 2])), \
                        patch.object(server.InferenceWorker, "_predict_eager", return_value=eager if audit else eager[:1]):
                    result = worker.submit((object(), {}, config(), 0), 3, rows)
                self.assertEqual(result, [graph[0], eager[0], eager[1] if audit else graph[2]])
                stats = worker.sampling_stats(detailed=True)[3]
                self.assertEqual((stats["tie_rows"], stats["skipped_tie_rows"], stats["audit_policy_rows"]),
                                 (1, int(not audit), int(audit)))
                self.assertEqual(stats["eager_rows"], 2 if audit else 1)

    def test_tie_diagnostics_report_skips_and_audit_recomputed_policy_rows(self):
        rows = []
        for count in (2, 2, 0):
            reader = server.FrameReader(state(1) + struct.pack("<i", count) + bytes(34 * count))
            row = reader.state(1, 0, 0)
            reader.actions(row)
            rows.append(row)
        graph = [(0.0, [2.0, 0.0]), (0.0, [1.001, 1.0]), (0.0, [])]
        recomputed = [(1.0, [0.0, 2.0]), (1.0, [1.0, 1.001]), (1.0, [])]
        for option, mode, audited in (("bench_graph_ties", "full", 0),
                                      ("bench_audit_ties", "none", 1),
                                      ("bench_audit_ties", "full", 2)):
            with self.subTest(option=option, mode=mode):
                worker = self.worker(fast_sampling=True, **{option: True})
                backend = Mock(return_value=(graph.copy(), [1]))
                full = mode == "full"
                with patch.dict(sys.modules, {
                    "autostone_fast_inference": SimpleNamespace(predict_fast_batch=backend),
                }), patch.object(server.InferenceWorker, "_predict_eager",
                                 return_value=recomputed if full else [recomputed[1]]) as eager:
                    result = worker.submit((object(), {}, config(mode), 0), 3, rows)
                    if not audited:
                        eager.assert_not_called()
                        self.assertEqual(result, graph)
                    else:
                        self.assertEqual(len(eager.call_args.args[4]), 3 if full else 1)
                        self.assertEqual(result, recomputed if full else [graph[0], recomputed[1], graph[2]])
                stats = worker.sampling_stats(detailed=True)[3]
                self.assertEqual(stats["tie_rows"], 1)
                self.assertEqual(stats["skipped_tie_rows"], int(not audited))
                self.assertEqual(stats["audit_policy_rows"], audited)
                self.assertEqual(stats["audit_changed_top1"], audited)


if __name__ == "__main__":
    unittest.main()
