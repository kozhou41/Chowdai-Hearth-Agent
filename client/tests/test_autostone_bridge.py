import importlib.util
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from client.decision_client import DecisionClient
from client.profiles import resolve_profile_config


CLIENT = Path(__file__).resolve().parents[1]
EXP = CLIENT.parent / "exp"
WORKER = EXP / "bin" / "Release" / "net10.0" / "Experiment.dll"


class AutoStoneBridgeTests(unittest.TestCase):
    def test_main_advisor_flags(self):
        spec = importlib.util.spec_from_file_location("autostone_advisor_bridge", EXP / "autostone_advisor_bridge.py")
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        runtime = MagicMock()
        runtime.AutoServer.return_value.__enter__.return_value.server_address = ("127.0.0.1", 12345)

        with TemporaryDirectory() as tmp:
            exp_dir = Path(tmp).resolve()
            ckpt, dll, plans = (exp_dir / name for name in ("model.pt", "worker.dll", "plans.json"))
            for path in (ckpt, dll, plans):
                path.touch()
            argv = [spec.origin, "--ckpt", str(ckpt), "--worker", str(dll)]
            expected = [
                "dotnet", str(dll), "autostone-advisor-serve", "model=gpu:127.0.0.1:12345/0",
                f"decks={exp_dir / 'standard-decks-v3722.json'}", "label=HearthPilot", "rollout_k=16", "gumbel_m=8",
                "lethal_k=64", "q_agg=world2max", "eot_eval=delta", "q_norm=minmax", "delta_v_beta=0.0",
                "lethal_ms=15", "mull_draws=16",
            ]
            with (
                patch.object(bridge, "__file__", str(exp_dir / "autostone_advisor_bridge.py")),
                patch.dict(sys.modules, {"autostone_gpu_server": runtime}),
                patch.object(bridge, "resolve_dotnet", return_value="dotnet"),
                patch.object(bridge.signal, "signal"),
                patch.object(bridge, "enable_windows_child_cleanup"),
                patch.object(bridge, "Thread"),
                patch.object(bridge, "relay", return_value=0) as relay,
            ):
                for flags, extra in (
                    ([], []),
                    (["--ev-prior-lambda", "0.002"], ["ev_prior_lambda=0.002"]),
                    (["--ev-rerank-rollout", "0"], ["ev_rerank_rollout=0"]),
                    (["--ev-rerank-top", "6", "--ev-rerank-rollout", "1"], ["ev_rerank_top=6", "ev_rerank_rollout=1"]),
                    (["--two-layer", "1", "--deck-plans", plans.name], ["two_layer=1", f"deck_plans={plans}"]),
                ):
                    with self.subTest(flags=flags), patch.object(sys, "argv", argv + flags):
                        self.assertEqual(0, bridge.main())
                        self.assertEqual(expected + extra, relay.call_args.args[0])

    def test_v7_uses_mixed_server_and_only_relays_advice(self):
        spec = importlib.util.spec_from_file_location("autostone_advisor_bridge", EXP / "autostone_advisor_bridge.py")
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        runtime, mixed, manifest = MagicMock(), MagicMock(), MagicMock()
        mixed.MixedAutoServer.return_value.__enter__.return_value.server_address = ("127.0.0.1", 12345)
        manifest.V7_BASELINE = {"eot_only_value": True}
        with TemporaryDirectory() as tmp:
            ckpt, dll = (Path(tmp).resolve() / name for name in ("base.pt", "worker.dll"))
            ckpt.touch()
            dll.touch()
            manifest.frozen_v7_slot.return_value = ckpt, {
                "v62_policy_ensemble0": str(ckpt), "v62_value_ensemble0": str(ckpt),
                "v62_aux_autonet_turn00": True,
            }
            with (
                patch.dict(sys.modules, {"autostone_gpu_server": runtime, "v62.gpu_server": mixed,
                                         "v62.v7_manifest": manifest}),
                patch.object(bridge, "resolve_dotnet", return_value="dotnet"),
                patch.object(bridge.signal, "signal"),
                patch.object(bridge, "enable_windows_child_cleanup"),
                patch.object(bridge, "Thread"),
                patch.object(bridge, "relay", return_value=0) as relay,
            ):
                self.assertEqual(0, bridge.main(["--v7", "--worker", str(dll), "--device", "cpu"]))
            args = mixed.MixedWorker.call_args.args[0]
            self.assertTrue(args.v62_eot_only_value and args.v62_aux_autonet_turn00)
            mixed.MixedWorker.return_value.add_v62.assert_called_once_with(0, ckpt, args)
            command = relay.call_args.args[0]
            self.assertEqual("autostone-advisor-serve", command[2])
            self.assertIn("eot_eval=neural", command)
            runtime.InferenceWorker.assert_not_called()

    def test_v71_live_search_and_overrides(self):
        spec = importlib.util.spec_from_file_location("autostone_advisor_bridge", EXP / "autostone_advisor_bridge.py")
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        runtime, mixed = MagicMock(), MagicMock()
        mixed.MixedAutoServer.return_value.__enter__.return_value.server_address = ("127.0.0.1", 12345)
        from exp.v62 import v7_manifest as manifest
        with (
            patch.dict(sys.modules, {"autostone_gpu_server": runtime, "v62.gpu_server": mixed,
                                     "v62.v7_manifest": manifest}),
            patch.object(manifest, "frozen_v71_slot", return_value=(Path(__file__), {})),
            patch.object(bridge, "resolve_dotnet", return_value="dotnet"),
            patch.object(bridge.signal, "signal"),
            patch.object(bridge, "enable_windows_child_cleanup"),
            patch.object(bridge, "Thread"),
            patch.object(bridge, "relay", return_value=0) as relay,
        ):
            for mode in ("--v71", "--v7.1"):
                bridge.main([mode, "--worker", __file__, "--device", "cpu", "--trunc-worlds", "5",
                             "--ev-fresh-worlds", "0", "--reply-blend", "0.25", "--rollout-k", "64"])
                cmd = relay.call_args.args[0]
                options = dict(token.split("=", 1) for token in cmd[3:])
                self.assertEqual("autostone-advisor-serve", cmd[2])
                expected = dict(manifest.V71_BASELINE["live_advisor_defaults"], trunc_worlds=5,
                                ev_fresh_worlds=0, reply_blend=.25, rollout_k=64)
                for key, value in expected.items():
                    self.assertEqual(str(value), options[key])
                self.assertFalse(mixed.MixedWorker.call_args.args[0].v62_eot_only_value)

    def synthetic_checkpoint(self):
        import torch

        with patch.object(sys, "path", [str(EXP), *sys.path]):
            from train_autostone import AutoConfig, AutoStoneNet, save_checkpoint

        temp_dir = TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        checkpoint = Path(temp_dir.name) / "synthetic.pt"
        config = AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32, history_layers=1,
                            state_layers=1, policy_hidden=16, value_hidden=24, n_plan_tokens=1,
                            dropout=0.0, value_dropout=0.0, use_omniscient_critic=False, use_delta_head=True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(781)
            model = AutoStoneNet(1, config).eval()
        save_checkpoint(checkpoint, model, {})
        return checkpoint

    def new_client(self, *, from_repo_root=False):
        if not WORKER.is_file():
            self.skipTest(f"Publish {WORKER.relative_to(EXP.parent)} first")
        if importlib.util.find_spec("torch") is None:
            self.skipTest("PyTorch is required for the AutoStone bridge")
        checkpoint = None
        if os.environ.get("AUTOSTONE_TEST_SYNTHETIC") != "1":
            checkpoint = os.environ.get("AUTOSTONE_TEST_CKPT")
        if checkpoint is None:
            checkpoint = self.synthetic_checkpoint()
        config = json.loads((CLIENT / "config.example.json").read_text(encoding="utf-8"))
        _, profile = resolve_profile_config(config, "\u86cb\u6218-HearthPilot")
        profile["model"] = str(Path(checkpoint).resolve())
        command = profile["backend_command"]
        command[0] = sys.executable
        command[command.index("--device") + 1] = "cpu"
        if from_repo_root:
            profile["backend_cwd"] = ".."
            command[1] = "exp/autostone_advisor_bridge.py"
            command[command.index("--worker") + 1] = WORKER.relative_to(CLIENT.parent).as_posix()
            idx = command.index("--decks")
            del command[idx:idx + 2]
        command += ["--mull-draws", "2"]
        client = DecisionClient(profile, CLIENT)
        self.addCleanup(client.stop)
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}):
            client.start()
        return client, profile

    def bridge_resources(self, client):
        with open(client.stderr.fileno(), "rb", closefd=False) as stderr:
            stderr.seek(0)
            output = stderr.read().decode("utf-8", errors="replace")
        match = re.search(r"AutoStone bridge port=(\d+) worker_pid=(\d+)", output)
        self.assertIsNotNone(match, output)
        port, pid = map(int, match.groups())
        if sys.platform == "win32":
            import _winapi

            handle = _winapi.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
            self.addCleanup(_winapi.CloseHandle, handle)
            return port, lambda: self.assertEqual(0, _winapi.WaitForSingleObject(handle, 5000))

        def assert_exited():
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

        return port, assert_exited

    def assert_socket_closed(self, port):
        with self.assertRaises(OSError):
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                pass

    def assert_ok(self, response):
        self.assertTrue(response.get("ok"), response)
        return response

    def test_advisor_protocol_and_graceful_cleanup(self):
        client, profile = self.new_client(from_repo_root=True)
        proc = client.proc
        port, assert_worker_exited = self.bridge_resources(client)
        try:
            self.assertTrue(client.supports_winrate)
            self.assertEqual(profile["model"], client.model)
            self.assertEqual("HearthPilot", client.ready_info["model"])
            self.assertEqual("autostone", client.ready_info["backend"])
            self.assertEqual("delta", client.ready_info["eotEval"])
            self.assertEqual(16, client.ready_info["rolloutK"])
            self.assertEqual({"ok": True, "type": "pong"}, client.request({"type": "ping"}))
            offered = [
                {"entityId": 401, "cardId": "CORE_EX1_391", "cost": 2},
                {"entityId": 402, "cardId": "CATA_581", "cost": 3},
                {"entityId": 403, "cardId": "BE_559", "cost": 2},
            ]
            mull = self.assert_ok(client.mulligan({
                "deckName": profile["deck_name"], "opponentClass": "MAGE", "hasCoin": False, "offered": offered,
            }))
            self.assertCountEqual([401, 402, 403], [card["EntityId"] for card in mull["keep"] + mull["replace"]])

            state = {
                "deckName": profile["deck_name"], "turn": 5, "weWentFirst": True,
                "ownHero": {"entityId": 501, "class": "WARRIOR", "baseHealth": 30, "baseMana": 3},
                "enemyHero": {"entityId": 502, "class": "MAGE", "baseHealth": 30, "baseMana": 2},
                "ownHand": [{"entityId": 503, "cardId": "CS2_182", "cost": 4}],
                "ownBoard": [{"entityId": 504, "cardId": "CS2_182", "attack": 4, "health": 5, "numTurnsInPlay": 1}],
                "ownDeckRemaining": [], "oppPlayed": ["CS2_029"], "enemyHandCount": 3, "enemyDeckCount": 21,
            }
            for own_turn in (True, False):
                result = self.assert_ok(client.predict_winrate({**state, "isOwnTurn": own_turn}))
                self.assertEqual("autostone_value", result["source"])
                self.assertTrue(math.isfinite(result["logit"]))
                self.assertLess(0, result["winProb"])
                self.assertLess(result["winProb"], 1)

            searched = self.assert_ok(client.advise(state))
            self.assertEqual(16, searched["nodes"], searched)
            self.assertGreaterEqual(len(searched["candidates"]), 2)
            chosen_roots = [candidate["step"] for candidate in searched["candidates"] if candidate["delta"] == 0]
            self.assertIn(searched["line"][0], chosen_roots, searched)
            lethal = self.assert_ok(client.advise({**state, "enemyHero": {**state["enemyHero"], "damage": 27}}))
            self.assertTrue(lethal["lethal"], lethal)
            self.assertEqual(504, lethal["line"][0]["sourceEntityId"], lethal)
            self.assertEqual(502, lethal["line"][0]["targetEntityId"], lethal)

            chosen = self.assert_ok(client.choose({
                **state, "choiceSource": "EDR_102t",
                "choiceOptions": [
                    {"entityId": 601, "cardId": "CS2_182", "cost": 4, "darkGiftCardId": "EDR_100t2"},
                    {"entityId": 602, "cardId": "CS2_179", "cost": 4, "darkGiftCardId": "EDR_100t8"},
                ],
            }))
            self.assertCountEqual([601, 602], [option["entityId"] for option in chosen["options"]])
            self.assertEqual([True, False], [option["recommended"] for option in chosen["options"]])
            ranks = [(option["lethal"], option["score"]) for option in chosen["options"]]
            self.assertEqual(sorted(ranks, reverse=True), ranks)

            archaedas_options = [
                {"entityId": 611, "cardId": "CORE_EX1_391", "cost": 2},
                {"entityId": 612, "cardId": "CS2_029", "cost": 4},
            ]
            for count in (0, 1, 2):
                archaedas = self.assert_ok(client.choose({
                    **state, "choiceSource": "BE_055", "choiceOptions": archaedas_options[:count],
                }))
                self.assertCountEqual([option["entityId"] for option in archaedas_options[:count]],
                                      [option["entityId"] for option in archaedas["options"]])
                self.assertEqual([True, False][:count], [option["recommended"] for option in archaedas["options"]])
        finally:
            client.stop()
        self.assertEqual(0, proc.returncode)
        assert_worker_exited()
        self.assert_socket_closed(port)

    @unittest.skipUnless(sys.platform == "win32", "Tests Windows TerminateProcess")
    def test_forced_bridge_exit_closes_worker_and_socket(self):
        client, _ = self.new_client()
        port, assert_worker_exited = self.bridge_resources(client)
        client.proc.kill()
        client.proc.wait(timeout=5)
        assert_worker_exited()
        self.assert_socket_closed(port)
