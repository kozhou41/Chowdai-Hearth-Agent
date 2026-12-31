import json
import queue
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

from client import overlay
from client.decision_client import _resolve_executable
from client.hs_config import default_hs_config_dir, ensure_client_config, ensure_log_config
from client.menu_tracker import MenuLogTracker
from client.overlay import AdvisorOverlayApp
from client.power_log_parser import PowerLogTracker, logged_after
from client.profiles import list_profiles, resolve_profile_config


MODEL = "lgbm:fixture.json"


def make_tracker(tracker=None):
    tracker = tracker if tracker is not None else PowerLogTracker()
    power = [
        "CREATE_GAME",
        "GameEntity EntityID=1",
        "tag=STEP value=MAIN_ACTION",
        "tag=TURN value=5",
        "Player EntityID=2 PlayerID=1 GameAccountId=[hi=0 lo=0]",
        "tag=HERO_ENTITY value=20",
        "tag=CURRENT_PLAYER value=1",
        "tag=RESOURCES value=5",
        "Player EntityID=3 PlayerID=2 GameAccountId=[hi=0 lo=0]",
        "tag=HERO_ENTITY value=21",
        "FULL_ENTITY - Creating ID=20 CardID=HERO_01",
        "tag=ZONE value=PLAY",
        "FULL_ENTITY - Creating ID=21 CardID=HERO_08",
        "tag=ZONE value=PLAY",
        "FULL_ENTITY - Creating ID=22 CardID=HERO_01bp",
        "tag=CONTROLLER value=1",
        "tag=ZONE value=PLAY",
        "tag=CARDTYPE value=HERO_POWER",
        "tag=COST value=2",
        "FULL_ENTITY - Creating ID=31 CardID=CORE_EX1_606",
        "tag=CONTROLLER value=1",
        "tag=ZONE value=HAND",
        "tag=CARDTYPE value=SPELL",
        "tag=ZONE_POSITION value=1",
        "tag=COST value=3",
        "FULL_ENTITY - Creating ID=32 CardID=CORE_EX1_606",
        "tag=CONTROLLER value=1",
        "tag=ZONE value=HAND",
        "tag=CARDTYPE value=SPELL",
        "tag=ZONE_POSITION value=2",
        "tag=COST value=2",
    ]
    for body in power:
        tracker.feed_line(f"GameState.DebugPrintPower() - {body}")
    options = "GameState.DebugPrintOptions() - "
    for body in ("id=3", "option 0 type=END_TURN mainEntity= error=INVALID errorParam=",
                 "option 1 type=POWER mainEntity=[id=22] error=NONE errorParam=",
                 "option 2 type=POWER mainEntity=[id=31] error=REQ_ENOUGH_MANA errorParam=",
                 "option 3 type=POWER mainEntity=[id=32] error=NONE errorParam="):
        tracker.feed_line(options + body)
    return tracker



class AdvisorClientTests(unittest.TestCase):
    def setUp(self):
        self.tracker = make_tracker()
        self.tracker.player_names.update(Local=1, Enemy=2)
        self.play = {"type": "PLAY_CARD", "sourceEntityId": 32}

    def test_winrate_request_includes_player_fatigue_and_corpses(self):
        player_tags = (
            (2, "FATIGUE", 3), (2, "CORPSES", 8),
            (3, "FATIGUE", 1), (3, "CORPSES", 12),
        )
        for entity, tag, value in player_tags:
            self.tracker.feed_line(f"GameState.DebugPrintPower() - TAG_CHANGE Entity={entity} tag={tag} value={value}")
        advise = self.tracker.build_advise_request()
        request = self.tracker.build_winrate_request()
        self.assertEqual({**advise, "type": "winrate"}, request)
        self.assertEqual(3, request["ownHero"]["fatigue"])
        self.assertEqual(8, request["ownHero"]["corpses"])
        self.assertEqual(1, request["enemyHero"]["fatigue"])
        self.assertEqual(12, request["enemyHero"]["corpses"])

    def test_manual_winrate_during_opponent_turn_preserves_advice_and_resets(self):
        app = AdvisorOverlayApp.__new__(AdvisorOverlayApp)
        app.tracker = self.tracker
        app.tracker_lock = Lock()
        app.boot_gen = 0
        app.daemon = Mock()
        app.ui_queue = queue.Queue()
        app.running = False
        app.winrate_var, app.winrate_lbl = Mock(), Mock()
        app.post_var, app.footer_var, app.text = Mock(), Mock(), Mock()

        self.tracker.feed_line("GameState.DebugPrintPower() - TAG_CHANGE Entity=2 tag=CURRENT_PLAYER value=0")
        self.tracker.feed_line("GameState.DebugPrintPower() - TAG_CHANGE Entity=3 tag=CURRENT_PLAYER value=1")
        self.assertTrue(self.tracker.in_game)
        self.assertFalse(self.tracker.is_our_main_turn())
        app.daemon.predict_winrate.return_value = {
            "ok": True, "type": "winrate", "winProb": 0.55, "neuralWinProb": 0.55,
            "elapsedMs": 125, "source": "value_net", "posterior": [{"deck": "Deck", "prob": 0.63}],
        }
        with patch("client.overlay.threading.Thread") as thread:
            app._manual_winrate()
            self.assertTrue(thread.call_args.kwargs["daemon"])
            thread.call_args.kwargs["target"]()
        app.daemon.predict_winrate.assert_called_once_with(self.tracker.build_winrate_request())

        app._poll_ui_queue()
        app.winrate_var.set.assert_called_once_with("预估胜率：55.0%")
        app.winrate_lbl.configure.assert_called_once_with(fg="#06d6a0")
        app.post_var.set.assert_called_once_with("对手推断：Deck 63%")
        app.footer_var.set.assert_called_once_with("胜率评估完成 · 0.12 秒 · value_net")
        self.assertEqual([], app.text.mock_calls)
        self.assertEqual(0.55, app.last_winrate["winProb"])

        self.tracker.feed_line("GameState.DebugPrintPower() - TAG_CHANGE Entity=1 tag=STATE value=COMPLETE")
        app.ui_queue.put(("game_over", None))
        late = {**app.daemon.predict_winrate.return_value, "_winrate_context": (0, self.tracker.match_generation)}
        app.ui_queue.put(("winrate", late))
        app._poll_ui_queue()
        self.assertIsNone(app.last_winrate)
        app.winrate_var.set.assert_called_with("预估胜率：--")
        app.winrate_lbl.configure.assert_called_with(fg="#9fb3c8")

    def test_advice_and_choice_render_winrate_with_legacy_score_format(self):
        app = AdvisorOverlayApp.__new__(AdvisorOverlayApp)
        app.tracker = self.tracker
        app.names = {}
        app.dot, app.banner_lbl, app.post_var, app.footer_var = Mock(), Mock(), Mock(), Mock()
        app.winrate_var, app.winrate_lbl, app._apply_spans = Mock(), Mock(), Mock()
        best = {"delta": 0, "winProb": 0.393}
        alternative = {"delta": -14.2, "winProb": 0.36, "winrateDelta": -0.033}
        app._render_response({
            "ok": True, "type": "choose", "winProb": 0.393,
            "options": [{**best, "cardId": "A"}, {**alternative, "cardId": "B"}],
        })
        spans = str(app._apply_spans.call_args.args[0])
        self.assertIn("最优 · 胜率39.3%", spans)
        self.assertIn("-14.2分 / 胜率-3.3%", spans)
        app.winrate_var.set.assert_called_with("预估胜率：39.3%")
        app.winrate_lbl.configure.assert_called_with(fg="#ff6b6b")

        app._render_response({
            "ok": True, "type": "advise", "winProb": 0.5, "neuralWinProb": 0.5,
            "candidates": [
                {**best, "step": {"type": "END_TURN"}},
                {**alternative, "step": {"type": "HERO_POWER"}},
            ],
        })
        self.assertIn("-14.2分 / 胜率-3.3%", str(app._apply_spans.call_args.args[0]))
        app.winrate_var.set.assert_called_with("预估胜率：50.0% (局面直评 50.0%)")
        app.winrate_lbl.configure.assert_called_with(fg="#ffd166")

        app._render_response({
            "ok": True, "type": "choose",
            "options": [{"cardId": "A"}, {"cardId": "B", "delta": -14.2}],
        })
        self.assertEqual([("heading", "推荐选择：\n"), ("step", "  ★ 推荐选：A (0费)  (最优)\n"),
                          ("alt", "  2. B (0费)  (-14.2)\n")], app._apply_spans.call_args.args[0])
        app.winrate_var.set.assert_called_with("预估胜率：--")

    def test_incomplete_draw_positions_wait_for_log_to_settle(self):
        power = "GameState.DebugPrintPower() - "
        self.tracker.feed_line(power + "TAG_CHANGE Entity=32 tag=ZONE_POSITION value=0")
        self.assertIsNone(self.tracker.advisor_request())
        self.tracker.feed_line(power + "TAG_CHANGE Entity=32 tag=ZONE_POSITION value=2")
        self.assertEqual([31, 32], [card["entityId"] for card in self.tracker.advisor_request()["ownHand"]])

    def test_live_client_must_offer_the_recommended_source_and_target(self):
        self.assertTrue(self.tracker.allows_advice(self.play))
        self.assertFalse(self.tracker.allows_advice(dict(self.play, sourceEntityId=31)))
        self.assertFalse(self.tracker.allows_advice(dict(self.play, targetEntityId=21)))
        self.tracker.feed_line("GameState.DebugPrintOptions() - target 0 entity=[id=21] error=NONE errorParam=")
        self.assertTrue(self.tracker.allows_advice(dict(self.play, targetEntityId=21)))
        self.tracker.feed_line("GameState.DebugPrintPower() - BLOCK_START BlockType=PLAY")
        self.assertFalse(self.tracker.allows_advice(self.play))

    def test_duplicate_options_preserve_legal_attack_targets(self):
        options = "GameState.DebugPrintOptions() - "
        source = "type=POWER mainEntity=[id=91 cardId=BE_017]"
        valid = (
            f"option 9 {source} error=NONE errorParam=",
            "  target 0 entity=[id=11] error=NONE errorParam=",
        )
        invalid = (f"option 15 {source} error=REQ_SUBCARD_IS_PLAYABLE errorParam=",)
        second_valid = (
            f"option 15 {source} error=NONE errorParam=",
            "  target 0 entity=[id=12] error=NONE errorParam=",
        )
        attack = {"type": "ATTACK", "sourceEntityId": 91}
        for case, lines, legal_targets in (
            ("valid then invalid", valid + invalid, {11}),
            ("invalid then valid", invalid + valid, {11}),
            ("both valid", valid + second_valid, {11, 12}),
        ):
            with self.subTest(case=case):
                self.tracker.feed_line(options + "id=4")
                for line in lines:
                    self.tracker.feed_line(options + line)
                attack_targets = {
                    target for target in (11, 12)
                    if self.tracker.allows_advice(dict(attack, targetEntityId=target))
                }
                self.assertEqual(legal_targets, attack_targets)

        sub_option = "  subOption 0 entity=[id=92 cardId=BE_017t5] error=NONE errorParam="
        valid_with_children = valid + (sub_option, "    target 0 entity=[id=14] error=NONE errorParam=")
        invalid_with_children = invalid + (
            "  target 0 entity=[id=12] error=NONE errorParam=",
            sub_option,
            "    target 0 entity=[id=13] error=NONE errorParam=",
        )
        ability = {"type": "ACTIVATE_OLD_GOD", "sourceEntityId": 91, "ability": "BE_017t5"}
        with self.subTest(case="valid then invalid with children"):
            self.tracker.feed_line(options + "id=4")
            for line in valid_with_children + invalid_with_children:
                self.tracker.feed_line(options + line)
            attack_targets = {
                target for target in (11, 12, 13, 14)
                if self.tracker.allows_advice(dict(attack, targetEntityId=target))
            }
            self.assertEqual({11}, attack_targets)
            self.assertTrue(self.tracker.allows_advice(dict(ability, targetEntityId=14)))
            self.assertFalse(self.tracker.allows_advice(dict(ability, targetEntityId=12)))
            self.assertFalse(self.tracker.allows_advice(dict(ability, targetEntityId=13)))

    def test_advice_requires_targets_listed_by_client_options(self):
        options = "GameState.DebugPrintOptions() - "
        for step, card_id, sub_option in (
            ({"type": "ACTIVATE_LOCATION", "sourceEntityId": 99}, "TLC_100t2", ()),
            (dict(self.play, chooseOne=1), "CORE_EX1_154",
             ("subOption 0 entity=[id=130 cardId=] error=NONE",)),
            ({"type": "ACTIVATE_OLD_GOD", "sourceEntityId": 91, "ability": "BE_013t3"}, "BE_013",
             ("subOption 0 entity=[id=92 cardId=BE_013t3] error=NONE",)),
        ):
            source = f"mainEntity=[id={step['sourceEntityId']} cardId={card_id}]"
            for targeted in (True, False):
                with self.subTest(kind=step["type"], targeted=targeted):
                    for body in (
                        "id=98",
                        f"option 3 type=POWER {source} error=REQ_LITERALLY_UNPLAYABLE",
                        f"option 4 type=POWER {source} error=NONE",
                        *sub_option,
                    ):
                        self.tracker.feed_line(options + body)
                    if targeted:
                        self.tracker.feed_line(options + "target 0 entity=[id=113] error=NONE")
                    self.assertEqual(not targeted, self.tracker.allows_advice(dict(step, targetEntityId=0)))
                    self.assertEqual(targeted, self.tracker.allows_advice(dict(step, targetEntityId=113)))

    def test_turn_start_wait_bypassed_by_send_option_this_turn(self):
        tracker = self.tracker
        tracker.feed_line("PowerTaskList.DebugPrintPower() - TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_END")
        self.assertIsNone(tracker.turn_start_wait_remaining(100.0))
        tracker.feed_line("GameState.SendOption() - selectedOption=3 selectedTarget=0")
        self.assertEqual(1, tracker.input_serial)
        self.assertEqual(5, tracker.turn_acted_turn)
        self.assertEqual(0.0, tracker.turn_start_wait_remaining(100.0))
        tracker.feed_line("GameState.DebugPrintPower() - TAG_CHANGE Entity=GameEntity tag=TURN value=6")
        self.assertIsNone(tracker.turn_start_wait_remaining(101.0))

    def test_turn_start_wait_bypassed_by_local_option_count(self):
        tracker = self.tracker
        tracker.feed_line("PowerTaskList.DebugPrintPower() - TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_END")
        power = "GameState.DebugPrintPower() - "
        tracker.feed_line(power + "TAG_CHANGE Entity=3 tag=NUM_OPTIONS_PLAYED_THIS_TURN value=1")
        self.assertIsNone(tracker.turn_start_wait_remaining(100.0))
        tracker.feed_line(power + "TAG_CHANGE Entity=2 tag=NUM_OPTIONS_PLAYED_THIS_TURN value=1")
        self.assertEqual(0.0, tracker.turn_start_wait_remaining(100.0))
        self.assertEqual(0, tracker.input_serial)
        self.assertEqual(0, tracker.turn_acted_turn)

    def test_orphan_visual_main_action_uses_authoritative_turn_and_waits_for_end(self):
        tracker = self.tracker
        visual = "PowerTaskList.DebugPrintPower() - "
        tracker.feed_line(visual + "TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION")
        self.assertEqual(0, tracker.visual_turn)
        self.assertEqual(5, tracker.visual_main_action_seen_turn)
        tracker.feed_line(visual + "TAG_CHANGE Entity=GameEntity tag=TURN value=5")
        self.assertIsNone(tracker.turn_start_wait_remaining(100.0))
        with patch("client.power_log_parser.time.monotonic", return_value=101.0):
            tracker.feed_line("PowerProcessor.EndCurrentTaskList() - m_currentTaskList=11")
        self.assertEqual(5, tracker.visual_turn_ready_turn)
        self.assertEqual(101.0, tracker.visual_turn_ready_at)
        self.assertAlmostEqual(2.20, tracker.turn_start_wait_remaining(101.0))

    def test_create_game_and_reset_clear_turn_start_tracking(self):
        for operation in ("CREATE_GAME", "reset"):
            with self.subTest(operation=operation):
                tracker = make_tracker()
                visual = "PowerTaskList.DebugPrintPower() - "
                tracker.feed_line(visual + "TAG_CHANGE Entity=GameEntity tag=TURN value=5")
                tracker.feed_line(visual + "TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION")
                with patch("client.power_log_parser.time.monotonic", return_value=100.0):
                    tracker.feed_line("PowerProcessor.EndCurrentTaskList() - m_currentTaskList=11")
                tracker.feed_line("GameState.SendOption() - selectedOption=3 selectedTarget=0")
                if operation == "CREATE_GAME":
                    tracker.feed_line("GameState.DebugPrintPower() - CREATE_GAME")
                    self.assertTrue(tracker.in_game)
                else:
                    tracker.reset()
                    self.assertFalse(tracker.in_game)
                self.assertFalse(tracker.has_visual_step_stream)
                self.assertEqual(0, tracker.visual_turn)
                self.assertEqual("", tracker.visual_step)
                self.assertEqual(0, tracker.visual_main_action_seen_turn)
                self.assertEqual(0, tracker.visual_turn_ready_turn)
                self.assertIsNone(tracker.visual_turn_ready_at)
                self.assertEqual(0, tracker.turn_acted_turn)
                self.assertEqual(0, tracker.input_serial)

    def test_turn_start_wait_allows_legacy_stream_without_visual_step(self):
        tracker = self.tracker
        self.assertEqual(0.0, tracker.turn_start_wait_remaining(100.0))
        visual = "PowerTaskList.DebugPrintPower() - "
        tracker.feed_line(visual + "TAG_CHANGE Entity=GameEntity tag=TURN value=4")
        tracker.feed_line(visual + "TAG_CHANGE Entity=2 tag=STEP value=MAIN_END")
        self.assertTrue(tracker.has_task_list_stream)
        self.assertFalse(tracker.has_visual_step_stream)
        self.assertEqual(0.0, tracker.turn_start_wait_remaining(100.0))
        self.assertEqual(tracker.build_advise_request(), tracker.advisor_request())

    def test_action_animation_waits_through_siphoning_growth_and_egg_hatch(self):
        tracker = self.tracker
        spell = "[entityName=Siphoning Growth id=42 zone=HAND zonePos=3 cardId=EDR_531 player=1]"
        egg = "[entityName=The Egg of Khelos id=43 zone=PLAY zonePos=1 cardId=DINO_410t5 player=1]"
        player = "[entityName=Local id=2 zone=PLAY zonePos=0 cardId= player=1]"
        options_count = f"TAG_CHANGE Entity={player} tag=NUM_OPTIONS_PLAYED_THIS_TURN value="

        def feed(now, method, *bodies):
            with patch("client.power_log_parser.time.monotonic", return_value=now):
                for body in bodies:
                    tracker.feed_line(f"D 14:23:01.1234567 {method}() - {body}")

        feed(100.0, "PowerTaskList.DebugPrintPower", "TAG_CHANGE Entity=GameEntity tag=TURN value=5",
             options_count + "1")
        feed(100.1, "GameState.DebugPrintPower", f"BLOCK_START BlockType=PLAY Entity={spell} Target={egg}",
             f"TAG_CHANGE Entity={egg} tag=ZONE value=GRAVEYARD", "BLOCK_END", options_count + "2")
        feed(100.1, "GameState.DebugPrintOptions", "id=4",
             "option 0 type=END_TURN mainEntity= error=INVALID errorParam=")
        self.assertEqual("advise", tracker.advisor_request()["type"])
        self.assertIsNone(tracker.action_animation_wait_remaining(100.1))

        feed(100.2, "PowerProcessor.PrepareHistoryForCurrentTaskList", "m_currentTaskList=68")
        self.assertEqual(100.2, tracker.last_task_list_activity_at)
        feed(100.3, "PowerTaskList.DebugPrintPower", f"BLOCK_START BlockType=PLAY Entity={spell} Target={egg}",
             f"TAG_CHANGE Entity={egg} tag=ZONE value=GRAVEYARD", "BLOCK_END")
        self.assertEqual(100.3, tracker.last_task_list_activity_at)
        feed(100.4, "PowerProcessor.EndCurrentTaskList", "m_currentTaskList=68")
        self.assertEqual(100.4, tracker.last_task_list_activity_at)
        self.assertTrue(tracker.client_animations_idle())
        self.assertIsNone(tracker.action_animation_wait_remaining(101.0))

        feed(101.1, "PowerProcessor.PrepareHistoryForCurrentTaskList", "m_currentTaskList=69")
        feed(101.2, "PowerTaskList.DebugPrintPower", f"BLOCK_START BlockType=TRIGGER Entity={egg}",
             "FULL_ENTITY - Creating ID=44 CardID=DINO_410t",
             "    tag=ZONE value=PLAY", "    tag=CONTROLLER value=1", "BLOCK_END")
        feed(101.3, "PowerProcessor.EndCurrentTaskList", "m_currentTaskList=69")
        self.assertTrue(tracker.client_animations_idle())
        self.assertIsNone(tracker.action_animation_wait_remaining(102.0))

        feed(102.1, "PowerProcessor.PrepareHistoryForCurrentTaskList", "m_currentTaskList=70")
        feed(102.2, "PowerTaskList.DebugPrintPower", options_count + "2")
        self.assertEqual((5, 2), tracker.visual_num_options_by_eid[2])
        self.assertIsNone(tracker.action_animation_wait_remaining(102.2))
        self.assertIsNone(tracker.visual_action_ready_key)
        feed(102.5, "PowerProcessor.EndCurrentTaskList", "m_currentTaskList=70")
        self.assertEqual((5, 2), tracker.visual_action_ready_key)
        self.assertAlmostEqual(0.65, tracker.action_animation_wait_remaining(102.5))
        feed(102.6, "PowerTaskList.DebugPrintPower", options_count + "2")
        self.assertEqual(102.5, tracker.visual_action_ready_at)
        self.assertAlmostEqual(0.45, tracker.action_animation_wait_remaining(102.7))
        self.assertEqual(0.0, tracker.action_animation_wait_remaining(103.15))

    def test_action_animation_stale_failsafe_and_pending_discover_bypass(self):
        tracker = self.tracker
        tag = "TAG_CHANGE Entity=2 tag=NUM_OPTIONS_PLAYED_THIS_TURN value="
        tracker.feed_line("GameState.DebugPrintPower() - " + tag + "2")
        self.assertEqual(0.0, tracker.action_animation_wait_remaining(100.0))
        with patch("client.power_log_parser.time.monotonic", return_value=100.0):
            tracker.feed_line("PowerTaskList.DebugPrintPower() - " + tag + "1")
            tracker.feed_line("PowerTaskList.DebugPrintPower() - " + tag.replace("Entity=2", "Entity=3") + "3")
        self.assertEqual({2: (5, 1), 3: (5, 3)}, tracker.visual_num_options_by_eid)
        self.assertIsNone(tracker.action_animation_wait_remaining(105.999))
        self.assertEqual(0.0, tracker.action_animation_wait_remaining(106.0))

        with patch("client.power_log_parser.time.monotonic", return_value=107.0):
            tracker.feed_line("PowerProcessor.PrepareHistoryForCurrentTaskList() - m_currentTaskList=11")
        self.assertIsNone(tracker.action_animation_wait_remaining(120.0))
        tracker.feed_line("GameState.DebugPrintGame() - PlayerID=1, PlayerName=Local")
        choices = "GameState.DebugPrintEntityChoices() - "
        tracker.feed_line(choices + "id=43 Player=Local TaskList=11 ChoiceType=GENERAL CountMin=1 CountMax=1")
        tracker.feed_line(choices + "Entities[0]=[entityName=Choice id=61 zone=SETASIDE cardId=EDR_531 player=1]")
        self.assertEqual(0.0, tracker.action_animation_wait_remaining(120.0))
        self.assertIsNone(tracker.advisor_request())
        with patch("client.power_log_parser.time.monotonic", return_value=120.0):
            tracker.feed_line("PowerProcessor.EndCurrentTaskList() - m_currentTaskList=11")
        self.assertEqual("choose", tracker.advisor_request()["type"])
        self.assertAlmostEqual(1.25, tracker.choice_wait_remaining(120.0))

    def test_action_animation_orphan_power_stamps_ready_and_reset_clears_tracking(self):
        tracker = self.tracker
        tag = "TAG_CHANGE Entity=2 tag=NUM_OPTIONS_PLAYED_THIS_TURN value="
        tracker.feed_line("GameState.DebugPrintPower() - " + tag + "2")
        with patch("client.power_log_parser.time.monotonic", return_value=100.0):
            tracker.feed_line("PowerTaskList.DebugPrintPower() - TAG_CHANGE Entity=GameEntity tag=TURN value=6")
            tracker.feed_line("PowerTaskList.DebugPrintPower() - " + tag + "0")
        self.assertEqual((6, 0), tracker.visual_num_options_by_eid[2])
        self.assertEqual((5, 2), tracker.visual_action_ready_key)
        self.assertAlmostEqual(0.65, tracker.action_animation_wait_remaining(100.0))
        tracker.feed_line("GameState.DebugPrintPower() - " + tag + "3")
        self.assertEqual((5, 2), tracker.visual_action_ready_key)
        self.assertEqual(0.0, tracker.action_animation_wait_remaining(100.1))

        tracker.feed_line("GameState.DebugPrintPower() - CREATE_GAME")
        self.assertFalse(tracker.has_visual_options_stream)
        self.assertEqual({}, tracker.visual_num_options_by_eid)
        self.assertIsNone(tracker.visual_action_ready_key)
        self.assertIsNone(tracker.visual_action_ready_at)
        self.assertIsNone(tracker.last_task_list_activity_at)

    def test_log_time_rejects_historical_start_and_handles_midnight(self):
        started = datetime(2026, 11, 28, 23, 59, 58).timestamp()
        modified = datetime(2026, 11, 29, 0, 0, 1).timestamp()
        prefix = " GameState.DebugPrintPower() - CREATE_GAME"
        self.assertFalse(logged_after("D 23:59:57.7000000" + prefix, modified, started))
        self.assertTrue(logged_after("D 23:59:59.0000000" + prefix, modified, started))
        self.assertTrue(logged_after("D 00:00:00.5000000" + prefix, modified, started))

    def test_mulligan_waits_for_powertasklist_and_deal_animation(self):
        tracker = PowerLogTracker()
        for line in (
            "GameState.DebugPrintPower() - CREATE_GAME",
            "GameState.DebugPrintPower() - GameEntity EntityID=1",
            "GameState.DebugPrintPower() - Player EntityID=2 PlayerID=1 GameAccountId=[hi=0 lo=0]",
            "GameState.DebugPrintPower() - tag=HERO_ENTITY value=20",
            "GameState.DebugPrintPower() - Player EntityID=3 PlayerID=2 GameAccountId=[hi=0 lo=0]",
            "GameState.DebugPrintPower() - tag=HERO_ENTITY value=21",
            "GameState.DebugPrintPower() - SHOW_ENTITY - Updating Entity=31 CardID=TLC_602",
            "GameState.DebugPrintPower() - tag=CONTROLLER value=1",
            "GameState.DebugPrintPower() - tag=ZONE value=HAND",
            "GameState.DebugPrintPower() - tag=COST value=1",
            "GameState.DebugPrintPower() - SHOW_ENTITY - Updating Entity=32 CardID=DINO_401",
            "GameState.DebugPrintPower() - tag=CONTROLLER value=1",
            "GameState.DebugPrintPower() - tag=ZONE value=HAND",
            "GameState.DebugPrintPower() - tag=COST value=8",
            "GameState.DebugPrintPower() - SHOW_ENTITY - Updating Entity=33 CardID=CATA_581",
            "GameState.DebugPrintPower() - tag=CONTROLLER value=1",
            "GameState.DebugPrintPower() - tag=ZONE value=HAND",
            "GameState.DebugPrintPower() - tag=COST value=5",
            "GameState.DebugPrintGame() - PlayerID=1, PlayerName=Local",
            "GameState.DebugPrintGame() - PlayerID=2, PlayerName=Enemy",
            "GameState.DebugPrintPower() - TAG_CHANGE Entity=GameEntity tag=STEP value=BEGIN_MULLIGAN",
            "GameState.DebugPrintPower() - TAG_CHANGE Entity=Local tag=MULLIGAN_STATE value=INPUT",
            "PowerProcessor.PrepareHistoryForCurrentTaskList() - m_currentTaskList=1",
            "GameState.DebugPrintEntityChoices() - id=1 Player=Local TaskList=5 ChoiceType=MULLIGAN CountMin=0 CountMax=3",
            "GameState.DebugPrintEntityChoices() - Entities[0]=[id=31 cardId= player=1]",
            "GameState.DebugPrintEntityChoices() - Entities[1]=[id=32 cardId= player=1]",
            "GameState.DebugPrintEntityChoices() - Entities[2]=[id=33 cardId= player=1]",
        ):
            tracker.feed_line(line)
        self.assertIsNotNone(tracker.mulligan_offer)
        self.assertIsNone(tracker.mulligan_wait_remaining(time.monotonic()))

        tracker.feed_line("PowerProcessor.EndCurrentTaskList() - m_currentTaskList=1")
        tracker.feed_line("PowerTaskList.DebugPrintPower() - TAG_CHANGE Entity=Local tag=MULLIGAN_STATE value=INPUT")
        tracker.feed_line("PowerProcessor.PrepareHistoryForCurrentTaskList() - m_currentTaskList=5")
        self.assertIsNone(tracker.mulligan_wait_remaining(time.monotonic()))

        with patch("client.power_log_parser.time.monotonic", return_value=100.0):
            tracker.feed_line("PowerProcessor.EndCurrentTaskList() - m_currentTaskList=5")
        self.assertAlmostEqual(20.5, tracker.mulligan_wait_remaining(100.0))
        self.assertAlmostEqual(16.0, tracker.mulligan_wait_remaining(104.5))
        self.assertEqual(0.0, tracker.mulligan_wait_remaining(120.5))
        self.assertEqual(0.0, tracker.mulligan_wait_remaining(103.0, override_delay=3.0))

    def test_powertasklist_gates_turn_actions_and_discover_until_animation_ends(self):
        self.tracker.feed_line("PowerProcessor.PrepareHistoryForCurrentTaskList() - m_currentTaskList=42")
        self.assertIsNone(self.tracker.advisor_request())
        self.tracker.feed_line("PowerProcessor.EndCurrentTaskList() - m_currentTaskList=42")
        self.assertEqual("advise", self.tracker.advisor_request()["type"])

        self.tracker.player_names["Local"] = 1
        choices = "GameState.DebugPrintEntityChoices() - "
        self.tracker.feed_line(choices + "id=43 Player=Local TaskList=45 ChoiceType=GENERAL CountMin=1 CountMax=1")
        for index, entity in enumerate(range(71, 74)):
            self.tracker.feed_line(choices + f"Entities[{index}]=[entityName=Card id={entity} zone=SETASIDE cardId=TEST_001 player=1]")
        self.assertIsNone(self.tracker.advisor_request())
        self.tracker.feed_line("PowerProcessor.PrepareHistoryForCurrentTaskList() - m_currentTaskList=45")
        self.assertIsNone(self.tracker.advisor_request())
        self.tracker.feed_line("PowerProcessor.EndCurrentTaskList() - m_currentTaskList=45")
        self.assertEqual("choose", self.tracker.advisor_request()["type"])

    def test_mulligan_count_max_4_without_coin_entity_still_sets_offer(self):
        power = "GameState.DebugPrintPower() - "
        offer = "GameState.DebugPrintEntityChoices() - "
        self.tracker.feed_line(power + "TAG_CHANGE Entity=1 tag=STEP value=BEGIN_MULLIGAN")
        self.tracker.feed_line(power + "TAG_CHANGE Entity=2 tag=MULLIGAN_STATE value=INPUT")
        self.tracker.feed_line(offer + "id=1 Player=Local TaskList=5 ChoiceType=MULLIGAN CountMin=0 CountMax=4")
        for i, (eid, card) in enumerate(((31, "CORE_EX1_606"), (32, "CORE_EX1_606"),
                                         (33, "FIR_929"), (34, "TLC_602"))):
            self.tracker.feed_line(offer + f"Entities[{i}]=[id={eid} cardId={card} player=1]")
        req = self.tracker.advisor_request()
        self.assertIsNotNone(req)
        self.assertTrue(req["hasCoin"])
        self.assertEqual([31, 32, 33, 34], [c["entityId"] for c in req["offered"]])
        with patch("client.power_log_parser.time.monotonic", return_value=100.0):
            self.tracker.feed_line("PowerProcessor.EndCurrentTaskList() - m_currentTaskList=5")
        self.assertEqual(21.5, self.tracker.mulligan_wait_remaining(100.0))
        self.assertEqual(.5, self.tracker.mulligan_wait_remaining(121.0))
        self.assertEqual(0.0, self.tracker.mulligan_wait_remaining(121.5))

    def test_overload_is_not_charged_twice(self):
        power = "GameState.DebugPrintPower() - "
        # At turn start the client reports the overloaded crystals in both tags.
        for line in ("TAG_CHANGE Entity=2 tag=OVERLOAD_LOCKED value=1",
                     "TAG_CHANGE Entity=2 tag=RESOURCES_USED value=1"):
            self.tracker.feed_line(power + line)
        self.assertEqual(4, self.tracker._available_mana(1))
        self.tracker.feed_line(power + "TAG_CHANGE Entity=2 tag=RESOURCES_USED value=4")
        self.assertEqual(1, self.tracker._available_mana(1))

    def test_setesh_countdown_syncs_into_advise_request(self):
        power = "GameState.DebugPrintPower() - "
        self.assertEqual(0, self.tracker.build_advise_request()["ownSeteshTurns"])
        for line in (
            "FULL_ENTITY - Creating ID=90 CardID=BE_557e2",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=PLAY",
            "tag=CARDTYPE value=ENCHANTMENT",
            "tag=TAG_SCRIPT_DATA_NUM_1 value=2",
        ):
            self.tracker.feed_line(power + line)
        self.assertEqual(2, self.tracker.build_advise_request()["ownSeteshTurns"])
        self.tracker.feed_line(power + "TAG_CHANGE Entity=90 tag=TAG_SCRIPT_DATA_NUM_1 value=1")
        self.assertEqual(1, self.tracker.build_advise_request()["ownSeteshTurns"])
        self.tracker.feed_line(power + "TAG_CHANGE Entity=90 tag=ZONE value=GRAVEYARD")
        self.assertEqual(0, self.tracker.build_advise_request()["ownSeteshTurns"])

    def test_change_entity_updates_card_id_type_and_stats_in_hand(self):
        power = "GameState.DebugPrintPower() - "
        for line in (
            "FULL_ENTITY - Creating ID=111 CardID=CORE_CS2_108",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=HAND",
            "tag=ZONE_POSITION value=3",
            "tag=CARDTYPE value=SPELL",
            "tag=COST value=1",
            "FULL_ENTITY - Creating ID=114 CardID=CORE_CS2_108",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=SETASIDE",
            "tag=CARDTYPE value=SPELL",
            "CHANGE_ENTITY - Updating Entity=[entityName=斩杀 id=111 zone=SETASIDE zonePos=0 cardId=CORE_CS2_108 player=1] CardID=BE_055t",
            "tag=CARDTYPE value=WEAPON",
            "tag=COST value=1",
            "tag=ATK value=3",
            "tag=HEALTH value=3",
            "tag=TAG_SCRIPT_DATA_NUM_1 value=114",
        ):
            self.tracker.feed_line(power + line)
        req = self.tracker.build_advise_request()
        forged = next(c for c in req["ownHand"] if c["entityId"] == 111)
        self.assertEqual("BE_055t", forged["cardId"])
        self.assertEqual("WEAPON", forged["cardType"])
        self.assertEqual(3, forged["attack"])
        self.assertEqual(3, forged["health"])
        self.assertEqual(114, forged["scriptData1"])
        self.assertEqual("CORE_CS2_108", forged["storedSpellCardId"])
        # Ensure sibling entity 114 was not corrupted by CHANGE_ENTITY tags.
        self.assertEqual("SPELL", self.tracker.entities[114].tag("CARDTYPE"))

    def test_dark_gift_propagates_to_choice_options_and_hand_cards(self):
        power = "GameState.DebugPrintPower() - "
        choices = "GameState.DebugPrintEntityChoices() - "
        self.tracker.player_names["Local"] = 1
        for line in (
            "FULL_ENTITY - Creating ID=182 CardID=BE_009",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=SETASIDE",
            "tag=COST value=9",
            "tag=ATK value=7",
            "tag=HEALTH value=5",
            "FULL_ENTITY - Creating ID=189 CardID=EDR_100t3",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=SETASIDE",
            "TAG_CHANGE Entity=182 tag=DARK_GIFT_ENTITY value=189",
        ):
            self.tracker.feed_line(power + line)
        self.tracker.feed_line(choices + "id=9 Player=Local TaskList=1 ChoiceType=GENERAL CountMin=1 CountMax=1")
        self.tracker.feed_line(choices + "Source=[entityName=黑暗之赐 id=181 zone=SETASIDE cardId=EDR_102t player=1]")
        self.tracker.feed_line(choices + "Entities[0]=[entityName=尤格 id=182 zone=SETASIDE cardId=BE_009 player=1]")
        choice_req = self.tracker.build_choice_request()
        self.assertEqual("EDR_102t", choice_req["choiceSource"])
        self.assertEqual("EDR_100t3", choice_req["choiceOptions"][0]["darkGiftCardId"])

        # After selection, Dark Gift attaches as a PLAY enchantment on the drawn hand minion.
        for line in (
            "FULL_ENTITY - Creating ID=99 CardID=EDR_000",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=HAND",
            "tag=ZONE_POSITION value=3",
            "tag=CARDTYPE value=MINION",
            "tag=COST value=9",
            "tag=ATK value=7",
            "tag=HEALTH value=12",
            "tag=LIFESTEAL value=1",
            "FULL_ENTITY - Creating ID=218 CardID=EDR_100t",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=GRAVEYARD",
            "FULL_ENTITY - Creating ID=220 CardID=EDR_100te",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=PLAY",
            "tag=CARDTYPE value=ENCHANTMENT",
            "tag=ATTACHED value=99",
            "tag=CREATOR value=218",
            "tag=IS_NIGHTMARE_BONUS value=1",
        ):
            self.tracker.feed_line(power + line)
        adv = self.tracker.build_advise_request()
        ysera = next(c for c in adv["ownHand"] if c["entityId"] == 99)
        self.assertEqual("EDR_100t", ysera["darkGiftCardId"])
        self.assertTrue(ysera["lifesteal"])

    def test_ensure_log_config_appends_loading_screen_and_decks_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "log.config"
            cfg_path.write_text("[Power]\nLogLevel=1\nFilePrinting=true\n", encoding="utf-8")
            out, changed = ensure_log_config(tmp)
            self.assertEqual(cfg_path, out)
            self.assertTrue(changed)
            text = cfg_path.read_text(encoding="utf-8")
            self.assertIn("[Power]", text)
            self.assertIn("[LoadingScreen]", text)
            self.assertIn("[Decks]", text)
            _, changed_again = ensure_log_config(tmp)
            self.assertFalse(changed_again)

    def test_cthun_druid_profile_passes_deck_code_and_starting_deck_to_advisor(self):
        code = "AAECAVAB84kIAAA="
        cfg = {
            "active_profile": "C'Thun Druid",
            "profiles": {"C'Thun Druid": {
                "deck_name": "C'Thun Druid", "deck_code": f" {code} ", "own_deck_cards": ["BE_013"],
            }},
        }
        with (
            patch.object(overlay, "load_config", return_value=cfg),
            patch.object(overlay, "load_card_names", return_value={}),
            patch.object(overlay, "DecisionClient"),
            patch.object(AdvisorOverlayApp, "_build_ui"),
            patch.object(AdvisorOverlayApp, "_start_background_threads"),
        ):
            app = AdvisorOverlayApp()
        tracker = make_tracker(app.tracker)
        self.assertEqual(code, tracker.deck_code)
        self.assertEqual(code, tracker.build_advise_request()["deckCode"])
        self.assertIs(tracker.build_advise_request()["ownDeckStartedWithCthun"], True)
        tracker.pending_choice = {"entities": [(80, "BE_013t1")]}
        choice = tracker.build_choice_request()
        self.assertEqual(code, choice["deckCode"])
        self.assertIs(choice["ownDeckStartedWithCthun"], True)

    def test_cthun_starting_deck_is_inferred_from_own_log_observations(self):
        for zone in ("DECK", "HAND", "PLAY", "GRAVEYARD", "played", "enemy"):
            with self.subTest(zone=zone):
                tracker = make_tracker()
                if zone == "played":
                    tracker.played_cards_by_turn[(1, 3)] = [(80, "BE_013")]
                else:
                    power = "GameState.DebugPrintPower() - "
                    enemy = zone == "enemy"
                    for body in (
                        "FULL_ENTITY - Creating ID=80 CardID=BE_013",
                        f"tag=CONTROLLER value={2 if enemy else 1}",
                        f"tag=ZONE value={'PLAY' if enemy else zone}",
                        "tag=CARDTYPE value=MINION",
                    ):
                        tracker.feed_line(power + body)
                request = tracker.build_advise_request()
                self.assertEqual(zone != "enemy", request.get("ownDeckStartedWithCthun", False))

    def test_tracker_hot_switch_updates_deck_code_and_deck_count_fallback(self):
        self.tracker.set_deck("蛋战", [], deck_code="AAECAePJBgb1")
        for eid in (201, 202, 203):
            self.tracker.feed_line(f"GameState.DebugPrintPower() - FULL_ENTITY - Creating ID={eid} CardID=")
            self.tracker.feed_line("GameState.DebugPrintPower() - tag=CONTROLLER value=1")
            self.tracker.feed_line("GameState.DebugPrintPower() - tag=ZONE value=DECK")
        adv = self.tracker.build_advise_request()
        self.assertEqual("蛋战", adv["deckName"])
        self.assertEqual("AAECAePJBgb1", adv["deckCode"])
        self.assertEqual(3, len(adv["ownDeckRemaining"]))
        mull = self.tracker.build_mulligan_request([], False)
        self.assertEqual("蛋战", mull["deckName"])
        self.assertEqual("AAECAePJBgb1", mull["deckCode"])

    def test_generated_deck_copies_are_counted_until_drawn(self):
        self.tracker.set_deck("Test deck", ["JAIL_384"])
        power = "GameState.DebugPrintPower() - "
        for eid, creator in ((201, 0), (202, 201), (203, 201)):
            for line in (
                f"FULL_ENTITY - Creating ID={eid} CardID=JAIL_384",
                "tag=CONTROLLER value=1",
                "tag=CARDTYPE value=MINION",
                "tag=ZONE value=DECK",
                f"tag=CREATOR value={creator}",
            ):
                self.tracker.feed_line(power + line)

        advise = self.tracker.build_advise_request()
        self.assertEqual(["JAIL_384"] * 3, advise["ownDeckRemaining"])

        for eid, remaining in ((202, 2), (203, 1)):
            self.tracker.feed_line(power + f"TAG_CHANGE Entity={eid} tag=ZONE value=HAND")
            advise = self.tracker.build_advise_request()
            self.assertEqual(["JAIL_384"] * remaining, advise["ownDeckRemaining"])

    def test_unknown_generated_deck_card_pads_configured_deck(self):
        self.tracker.set_deck("Test deck", ["JAIL_384"])
        power = "GameState.DebugPrintPower() - "
        for line in (
            "FULL_ENTITY - Creating ID=201 CardID=JAIL_384",
            "tag=CONTROLLER value=1",
            "tag=CARDTYPE value=MINION",
            "tag=ZONE value=DECK",
            "FULL_ENTITY - Creating ID=202 CardID=",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=DECK",
            "tag=CREATOR value=201",
        ):
            self.tracker.feed_line(power + line)

        advise = self.tracker.build_advise_request()
        self.assertEqual(["JAIL_384", "CS2_182"], advise["ownDeckRemaining"])

    def test_mac_profile_popup_lists_all_profiles_and_dismisses(self):
        app = AdvisorOverlayApp.__new__(AdvisorOverlayApp)
        featured = ("Deck A", "Deck B")
        app.cfg = {"profiles": {
            name: {"model": MODEL} for name in ("No model", *featured, "Deck C", "Deck D")
        }}
        names = list_profiles(app.cfg)
        app.active_profile, app.profile_popup = featured[0], None
        app.cfg["profiles"][names[0]]["model"] = ""
        app.root, app.profile_menu = Mock(), Mock()
        app.root.winfo_children.return_value = []
        app.root.winfo_width.return_value, app.root.winfo_height.return_value = 260, 180
        app.root.winfo_rootx.return_value, app.root.winfo_rooty.return_value = 300, 500
        app.profile_btn = Mock(master=app.root)
        app.profile_btn.winfo_rootx.return_value, app.profile_btn.winfo_rooty.return_value = 440, 520
        app.profile_btn.winfo_width.return_value, app.profile_btn.winfo_height.return_value = 100, 20

        def make_widget(parent, **kwargs):
            widget = Mock(master=parent)
            widget.bindtags.return_value = ("widget", "class", ".", "all")
            widget.winfo_children.return_value = []
            widget.winfo_reqheight.return_value = 300
            widget.winfo_reqwidth.return_value = 12 if "orient" in kwargs else 220
            parent.winfo_children.return_value.append(widget)
            return widget

        app._rebuild_profile_menu()
        native_labels = [call.kwargs["label"] for call in app.profile_menu.add_command.call_args_list]
        with (
            patch("client.overlay.sys.platform", "darwin"),
            patch("client.overlay.tk.Frame", side_effect=make_widget),
            patch("client.overlay.tk.Canvas", side_effect=make_widget) as canvas_class,
            patch("client.overlay.tk.Scrollbar", side_effect=make_widget) as scrollbar_class,
            patch("client.overlay.tk.Label", side_effect=make_widget) as label_class,
        ):
            app._toggle_profile_popup()
            popup = app.profile_popup
            self.assertIs(popup.master, app.root)
            self.assertEqual(len(names), label_class.call_count)
            labels = [call.kwargs["text"] for call in label_class.call_args_list]
            self.assertEqual(native_labels, labels)
            self.assertIn(f"✓ {featured[0]}", labels)
            self.assertIn(f"   {featured[1]}", labels)
            self.assertTrue(labels[0].endswith(" (待配置模型)"))
            popup.place.assert_called_once_with(x=26, y=40, width=234, height=140)
            popup.lift.assert_called_once_with()
            self.assertIs(scrollbar_class.call_args.args[0], popup)
            canvas, _scrollbar = popup.winfo_children()
            self.assertIs(canvas_class.call_args.args[0], popup)
            canvas.configure.assert_any_call(scrollregion=(0, 0, 220, 300))
            rows, = canvas.winfo_children()
            last_row = rows.winfo_children()[-1]
            bindings = dict(call.args for call in last_row.bind.call_args_list)
            bindings["<MouseWheel>"](SimpleNamespace(delta=-1))
            canvas.yview_scroll.assert_called_once_with(1, "units")

            for inside in (app.profile_btn, last_row):
                app._dismiss_profile_popup_on_click(SimpleNamespace(widget=inside))
                self.assertIs(app.profile_popup, popup)
            app._toggle_profile_popup()
            self.assertIsNone(app.profile_popup)
            popup.destroy.assert_called_once_with()

            app._toggle_profile_popup()
            popup = app.profile_popup
            app._dismiss_profile_popup_on_click(SimpleNamespace(widget=app.root))
            self.assertIsNone(app.profile_popup)
            popup.destroy.assert_called_once_with()

            app._toggle_profile_popup()
            popup = app.profile_popup
            canvas, _scrollbar = popup.winfo_children()
            rows, = canvas.winfo_children()
            selected = rows.winfo_children()[names.index(featured[1])]
            select = dict(call.args for call in selected.bind.call_args_list)["<Button-1>"]

            def switch_profile(name):
                self.assertIsNone(app.profile_popup)
                popup.destroy.assert_called_once_with()

            app.switch_profile = Mock(side_effect=switch_profile)
            select(SimpleNamespace(widget=selected))
            app.switch_profile.assert_called_once_with(featured[1])
            app.profile_menu.tk_popup.assert_not_called()

    def test_cthun_glare_accepts_retail_suboption_alias(self):
        tracker = self.tracker
        step = {"type": "ACTIVATE_OLD_GOD", "sourceEntityId": 91, "ability": "BE_013t6", "targetEntityId": 96}
        power = "GameState.DebugPrintPower() - "
        tracker.feed_line(power + "FULL_ENTITY - Creating ID=91 CardID=BE_013")
        tracker.feed_line(power + "FULL_ENTITY - Creating ID=92 CardID=BE_013t3")
        tracker.feed_line(power + "tag=PARENT_CARD value=91")

        options = "GameState.DebugPrintOptions() - "
        for logged_ability, error, allowed in (
            ("BE_013t3", "NONE", True),
            ("BE_013t3", "REQ_LITERALLY_UNPLAYABLE", False),
            ("BE_013t4", "NONE", False),
        ):
            with self.subTest(logged_ability=logged_ability, error=error):
                tracker.feed_line(options + "id=98")
                tracker.feed_line(options + "option 1 type=POWER mainEntity=[id=91 cardId=BE_013] error=NONE")
                tracker.feed_line(options + f"subOption 0 entity=[id=92 cardId={logged_ability}] error={error}")
                tracker.feed_line(options + "target 0 entity=[id=96 cardId=TIME_035] error=NONE")
                self.assertEqual(allowed, tracker.allows_advice(step))
                self.assertFalse(tracker.allows_advice(dict(step, targetEntityId=97)))
                if allowed:
                    tracker.feed_line(power + "TAG_CHANGE Entity=92 tag=LITERALLY_UNPLAYABLE value=1")
                    self.assertEqual(["BE_013t3"], tracker._old_god_used_abilities(tracker.entities[91]))
                    self.assertFalse(tracker.allows_advice(step))
                    tracker.feed_line(power + "TAG_CHANGE Entity=92 tag=LITERALLY_UNPLAYABLE value=0")

    def test_old_god_without_suboptions_checks_outer_targets_or_enemy_minion(self):
        tracker = self.tracker
        power = "GameState.DebugPrintPower() - "
        for line in (
            "FULL_ENTITY - Creating ID=91 CardID=BE_013",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=PLAY",
            "tag=CARDTYPE value=MINION",
            "FULL_ENTITY - Creating ID=96 CardID=TIME_035",
            "tag=CONTROLLER value=2",
            "tag=ZONE value=PLAY",
            "tag=CARDTYPE value=MINION",
            "tag=HEALTH value=5",
        ):
            tracker.feed_line(power + line)
        options = "GameState.DebugPrintOptions() - "
        tracker.feed_line(options + "id=98")
        tracker.feed_line(options + "option 1 type=POWER mainEntity=[id=91 cardId=BE_013] error=NONE")
        self.assertEqual({}, tracker.sub_options)
        step = {"type": "ACTIVATE_OLD_GOD", "sourceEntityId": 91, "ability": "BE_013t6", "targetEntityId": 96}
        self.assertTrue(tracker.allows_advice(step))
        self.assertTrue(tracker.allows_advice(dict(step, targetEntityId=0)))
        for invalid_target in (91, 21, 999):
            self.assertFalse(tracker.allows_advice(dict(step, targetEntityId=invalid_target)))
        for tag, bad, restored in (("STEALTH", 1, 0), ("DORMANT", 1, 0), ("DAMAGE", 5, 0),
                                   ("ZONE", "GRAVEYARD", "PLAY")):
            with self.subTest(tag=tag):
                tracker.feed_line(power + f"TAG_CHANGE Entity=96 tag={tag} value={bad}")
                self.assertFalse(tracker.allows_advice(step))
                tracker.feed_line(power + f"TAG_CHANGE Entity=96 tag={tag} value={restored}")
        tracker.feed_line(options + "target 0 entity=[id=91 cardId=BE_013] error=NONE")
        self.assertFalse(tracker.allows_advice(step))
        self.assertTrue(tracker.allows_advice(dict(step, targetEntityId=91)))

    def test_own_dead_minions_and_torch_script_data_in_request_and_signature(self):
        power = "GameState.DebugPrintPower() - "
        for line in (
            # Minion that entered PLAY and died -> included in ownDeadMinions
            "FULL_ENTITY - Creating ID=140 CardID=DINO_410",
            "tag=CONTROLLER value=1",
            "tag=CARDTYPE value=MINION",
            "tag=ZONE value=PLAY",
            "TAG_CHANGE Entity=140 tag=ZONE value=GRAVEYARD",
            # Spell in graveyard -> excluded from ownDeadMinions
            "FULL_ENTITY - Creating ID=141 CardID=CATA_585",
            "tag=CONTROLLER value=1",
            "tag=CARDTYPE value=SPELL",
            "tag=ZONE value=GRAVEYARD",
            # Torch in hand with remaining damage=6 and reduced cost=0
            "FULL_ENTITY - Creating ID=142 CardID=CATA_585",
            "tag=CONTROLLER value=1",
            "tag=CARDTYPE value=SPELL",
            "tag=ZONE value=HAND",
            "tag=ZONE_POSITION value=3",
            "tag=COST value=0",
            "tag=TAG_SCRIPT_DATA_NUM_1 value=6",
        ):
            self.tracker.feed_line(power + line)
        req = self.tracker.build_advise_request()
        self.assertEqual(["DINO_410"], req["ownDeadMinions"])
        torch = next(c for c in req["ownHand"] if c["entityId"] == 142)
        self.assertEqual(0, torch["cost"])
        self.assertEqual(6, torch["scriptData1"])
        sig1 = self.tracker.state_signature()
        self.tracker.feed_line(power + "TAG_CHANGE Entity=142 tag=TAG_SCRIPT_DATA_NUM_1 value=2")
        self.assertNotEqual(sig1, self.tracker.state_signature())

    def test_live_board_enchantments_change_signature(self):
        power = "GameState.DebugPrintPower() - "

        def feed(*lines):
            for line in lines:
                self.tracker.feed_line(power + line)

        feed(
            "FULL_ENTITY - Creating ID=38 CardID=TLC_106",
            "tag=CONTROLLER value=1",
            "tag=CARDTYPE value=MINION",
            "tag=ZONE value=PLAY",
            "tag=ZONE_POSITION value=1",
            "tag=ATK value=6",
            "tag=HEALTH value=6",
            "FULL_ENTITY - Creating ID=46 CardID=RLK_720",
            "tag=CONTROLLER value=2",
            "tag=CARDTYPE value=MINION",
            "tag=ZONE value=PLAY",
            "tag=ZONE_POSITION value=1",
        )
        before = self.tracker.state_signature()
        self.assertIsNotNone(before)
        feed(
            "FULL_ENTITY - Creating ID=78 CardID=BE_017t6e",
            "tag=CARDTYPE value=ENCHANTMENT",
            "tag=ZONE value=PLAY",
            "tag=ATTACHED value=38",
        )
        self.assertEqual(["BE_017t6e"], self.tracker.build_advise_request()["ownBoard"][0]["enchantments"])
        attached = self.tracker.state_signature()
        self.assertNotEqual(before, attached)
        feed(
            "FULL_ENTITY - Creating ID=77 CardID=CS2_009e",
            "tag=CARDTYPE value=ENCHANTMENT",
            "tag=ZONE value=PLAY",
            "tag=ATTACHED value=38",
        )
        self.assertEqual(["CS2_009e", "BE_017t6e"],
                         self.tracker.build_advise_request()["ownBoard"][0]["enchantments"])
        feed("TAG_CHANGE Entity=77 tag=ZONE value=REMOVEDFROMGAME",
             "TAG_CHANGE Entity=78 tag=ZONE value=REMOVEDFROMGAME")
        self.assertEqual(before, self.tracker.state_signature())
        feed("TAG_CHANGE Entity=78 tag=ATTACHED value=46",
             "TAG_CHANGE Entity=78 tag=ZONE value=PLAY")
        self.assertEqual(["BE_017t6e"], self.tracker.build_advise_request()["enemyBoard"][0]["enchantments"])
        self.assertNotEqual(before, self.tracker.state_signature())
        feed("TAG_CHANGE Entity=78 tag=ATTACHED value=0")
        self.assertEqual(before, self.tracker.state_signature())

    def test_old_god_tracks_used_abilities_and_second_activation_readiness(self):
        power = "GameState.DebugPrintPower() - "
        for line in (
            "FULL_ENTITY - Creating ID=91 CardID=BE_017",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=PLAY",
            "tag=ZONE_POSITION value=1",
            "tag=CARDTYPE value=MINION",
            "tag=ATK value=5",
            "tag=HEALTH value=7",
            "tag=OLD_GOD value=1",
            "FULL_ENTITY - Creating ID=92 CardID=BE_017t3",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=SETASIDE",
            "tag=PARENT_CARD value=91",
            "FULL_ENTITY - Creating ID=93 CardID=BE_017t4",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=SETASIDE",
            "tag=PARENT_CARD value=91",
        ):
            self.tracker.feed_line(power + line)
        # After 1st activation: NUM_ATTACKS_THIS_TURN=1, EXHAUSTED=0, BE_017t3 LITERALLY_UNPLAYABLE=1
        self.tracker.feed_line(power + "TAG_CHANGE Entity=91 tag=NUM_ATTACKS_THIS_TURN value=1")
        self.tracker.feed_line(power + "TAG_CHANGE Entity=91 tag=EXHAUSTED value=0")
        self.tracker.feed_line(power + "TAG_CHANGE Entity=92 tag=LITERALLY_UNPLAYABLE value=1")
        req1 = self.tracker.build_advise_request()
        nz1 = next(m for m in req1["ownBoard"] if m["entityId"] == 91)
        self.assertEqual(0, nz1["attacksThisTurn"])
        self.assertEqual(1, nz1["oldGodActivationsThisTurn"])
        self.assertEqual(["BE_017t3"], nz1["usedAbilities"])
        self.assertFalse(nz1["exhausted"])

        # After 2nd activation: NUM_ATTACKS_THIS_TURN=2, EXHAUSTED=1, BE_017t4 LITERALLY_UNPLAYABLE=1
        self.tracker.feed_line(power + "TAG_CHANGE Entity=91 tag=NUM_ATTACKS_THIS_TURN value=2")
        self.tracker.feed_line(power + "TAG_CHANGE Entity=91 tag=EXHAUSTED value=1")
        self.tracker.feed_line(power + "TAG_CHANGE Entity=93 tag=LITERALLY_UNPLAYABLE value=1")
        req2 = self.tracker.build_advise_request()
        nz2 = next(m for m in req2["ownBoard"] if m["entityId"] == 91)
        self.assertEqual(2, nz2["attacksThisTurn"])
        self.assertEqual(2, nz2["oldGodActivationsThisTurn"])
        self.assertEqual(["BE_017t3", "BE_017t4"], nz2["usedAbilities"])
        self.assertTrue(nz2["exhausted"])

    def test_macos_config_paths_and_dotnet_executable_resolution(self):
        mac_dir = default_hs_config_dir("darwin")
        self.assertEqual(("Library", "Preferences", "Blizzard", "Hearthstone"), mac_dir.parts[-4:])
        with patch("client.decision_client.shutil.which", return_value="/usr/local/share/dotnet/dotnet"):
            self.assertEqual(
                "/usr/local/share/dotnet/dotnet",
                _resolve_executable(r"dotnet.exe", platform="darwin"),
            )
        with patch("client.decision_client.Path.exists", return_value=True), \
                patch("client.decision_client.shutil.which") as which:
            self.assertEqual(
                r"dotnet.exe",
                _resolve_executable(r"dotnet.exe", platform="win32"),
            )
            which.assert_not_called()

    def test_choice_settle_delay_defaults_and_explicit_override(self):
        tracker = self.tracker
        choices = "GameState.DebugPrintEntityChoices() - "
        tracker.player_names["Local"] = 1
        for choice_type, source, count, delay in (
            ("GENERAL", "EDR_102t", 3, 1.65),
            ("GENERAL", "BE_EVENT_106", 4, 1.65),
            ("GENERAL", "EDR_856", 3, 1.25),
            ("TARGET", "EDR_856", 1, 0.35),
        ):
            with self.subTest(choice_type=choice_type, source=source):
                with patch("client.power_log_parser.time.monotonic", return_value=100.0):
                    tracker.feed_line(choices + f"id=55 Player=Local ChoiceType={choice_type} CountMin=1 CountMax=1")
                tracker.feed_line(choices + f"Source=[entityName=Source id=80 zone=PLAY cardId={source} player=1]")
                for index in range(count):
                    tracker.feed_line(choices + f"Entities[{index}]=[id={101 + index} zone=SETASIDE cardId=BE_055 player=1]")
                self.assertEqual(count, len(tracker.pending_choice["entities"]))
                self.assertAlmostEqual(delay, tracker.choice_wait_remaining(100.0))
                with patch("client.power_log_parser.time.monotonic", return_value=105.0):
                    tracker.feed_line("ChoiceCardMgr.WaitThenShowChoices() - id=55 BEGIN")
                self.assertAlmostEqual(delay, tracker.choice_wait_remaining(105.0))
                self.assertEqual(0.0, tracker.choice_wait_remaining(105.0 + delay))
                self.assertAlmostEqual(0.2, tracker.choice_wait_remaining(105.0, settle_delay=0.2))
                capped = 0.35 if choice_type == "TARGET" else 0.9
                self.assertAlmostEqual(capped, tracker.choice_wait_remaining(105.0, settle_delay=0.9))

    def test_rewind_buttons_require_manual_choice(self):
        tracker = self.tracker
        choices = "GameState.DebugPrintEntityChoices() - "
        tracker.player_names["Local"] = 1
        for index, card_id in enumerate(("TIME_000ta", "TIME_000tb")):
            with self.subTest(card_id=card_id):
                tracker.feed_line(choices + f"id={55 + index} Player=Local ChoiceType=GENERAL CountMin=1 CountMax=1")
                tracker.feed_line(choices + "Source=[entityName=Rewind id=80 zone=PLAY cardId=TIME_004 player=1]")
                tracker.feed_line(choices + f"Entities[0]=[id={101 + index} zone=SETASIDE cardId={card_id} player=1]")
                self.assertEqual([(101 + index, card_id)], tracker.pending_choice["entities"])
                self.assertFalse(tracker.pending_choice["discover_layout"])
                self.assertIsNone(tracker.advisor_request())

    def test_rewind_reused_choice_entities_keep_updated_card_ids(self):
        tracker = self.tracker
        power = "GameState.DebugPrintPower() - "
        choices = "GameState.DebugPrintEntityChoices() - "
        for body in (
            "FULL_ENTITY - Creating ID=102 CardID=TLC_102",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=SETASIDE",
            "FULL_ENTITY - Creating ID=103 CardID=BE_044",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=SETASIDE",
            "FULL_ENTITY - Updating [entityName=Choice id=102 zone=SETASIDE cardId=TLC_102 player=1] CardID=BE_859",
            "FULL_ENTITY - Updating [entityName=Choice id=103 zone=SETASIDE cardId=BE_044 player=1] CardID=TLC_245",
        ):
            tracker.feed_line(power + body)
        tracker.feed_line(choices + "id=55 Player=Local ChoiceType=GENERAL CountMin=1 CountMax=1")
        tracker.feed_line(choices + "Entities[0]=[id=102 zone=SETASIDE cardId=TLC_102 player=1]")
        tracker.feed_line(choices + "Entities[1]=[id=103 zone=SETASIDE cardId=BE_044 player=1]")

        expected = [(102, "BE_859"), (103, "TLC_245")]
        self.assertEqual(expected, tracker.pending_choice["entities"])
        request = tracker.advisor_request()
        self.assertEqual("choose", request["type"])
        self.assertEqual(expected, [(c["entityId"], c["cardId"]) for c in request["choiceOptions"]])

        tracker.feed_line("GameState.SendChoices() - id=55")
        tracker.feed_line(power + "TAG_CHANGE Entity=102 tag=ZONE value=HAND")
        tracker.feed_line(power + "TAG_CHANGE Entity=102 tag=ZONE_POSITION value=3")
        hand = tracker.build_advise_request()["ownHand"]
        self.assertEqual("BE_859", next(c["cardId"] for c in hand if c["entityId"] == 102))

    def test_choice_fills_card_id_for_hidden_entity(self):
        tracker = self.tracker
        power = "GameState.DebugPrintPower() - "
        choices = "GameState.DebugPrintEntityChoices() - "
        tracker.feed_line(power + "FULL_ENTITY - Creating ID=102 CardID=")
        tracker.feed_line(power + "tag=CONTROLLER value=1")
        tracker.feed_line(power + "tag=ZONE value=SETASIDE")
        self.assertEqual("", tracker.entities[102].card_id)
        tracker.feed_line(choices + "id=55 Player=Local ChoiceType=GENERAL CountMin=1 CountMax=1")
        tracker.feed_line(choices + "Entities[0]=[id=102 zone=SETASIDE cardId=BE_859 player=1]")

        self.assertEqual("BE_859", tracker.entities[102].card_id)
        self.assertEqual([(102, "BE_859")], tracker.pending_choice["entities"])
        request = tracker.advisor_request()
        self.assertEqual("choose", request["type"])
        self.assertEqual(["BE_859"], [c["cardId"] for c in request["choiceOptions"]])

    def test_retail_assemble_inverse_mask_and_completed_body(self):
        tracker = self.tracker
        power = "GameState.DebugPrintPower() - "
        choices = "GameState.DebugPrintEntityChoices() - "

        def feed(*lines):
            for line in lines:
                tracker.feed_line(power + line)

        feed("FULL_ENTITY - Creating ID=80 CardID=BE_044", "tag=ZONE value=PLAY",
             "tag=CONTROLLER value=1", "FULL_ENTITY - Creating ID=81 CardID=BE_044t",
             "tag=ZONE value=SETASIDE", "tag=CONTROLLER value=1", "tag=CARDTYPE value=MINION",
             "tag=COST value=0", "tag=ATK value=3", "tag=HEALTH value=4",
             "TAG_CHANGE Entity=80 tag=ASSEMBLE_TARGET value=81")
        donors = ("CS2_182", "CS2_182", "EX1_096", "EX1_096")
        tags = ("CRAFTABLE_SECOND_HALF_DBID", "4572", "4573", "CRAFTABLE_FIRST_HALF_DBID")
        for eid, (card, tag) in enumerate(zip(donors, tags), start=101):
            feed(f"FULL_ENTITY - Creating ID={eid} CardID={card}", "tag=ZONE value=SETASIDE",
                 "tag=CONTROLLER value=1", f"TAG_CHANGE Entity={eid} tag={tag} value=1")
        tracker.feed_line(choices + "id=55 Player=Local ChoiceType=GENERAL CountMin=1 CountMax=1")
        tracker.feed_line(choices + "Source=[id=80 zone=PLAY cardId=BE_044 player=1]")
        for i, card in enumerate(donors):
            tracker.feed_line(choices + f"Entities[{i}]=[id={101 + i} zone=SETASIDE cardId={card} player=1]")
        req = tracker.advisor_request()
        self.assertEqual(("choose", "assemble", "BE_044t"),
                         (req["type"], req["choiceLayout"], req["assembleBodyCardId"]))
        self.assertEqual(dict(entityId=81, cardId="BE_044t", cost=0, attack=3, health=4), req["assembleTarget"])
        self.assertEqual([(101, "left", "first"), (102, "left", "second"),
                          (103, "right", "first"), (104, "right", "second")],
                         [(opt["entityId"], opt["assembleSide"], opt["assembleSlot"]) for opt in req["choiceOptions"]])
        feed("TAG_CHANGE Entity=81 tag=4572 value=129943",
             "TAG_CHANGE Entity=81 tag=CRAFTABLE_SECOND_HALF_DBID value=129944")
        for zone, collection in (("HAND", "ownHand"), ("PLAY", "ownBoard")):
            feed(f"TAG_CHANGE Entity=81 tag=ZONE value={zone}")
            body = next(c for c in tracker.build_advise_request()[collection] if c["entityId"] == 81)
            self.assertEqual((129943, 129944), (body["assembleFirstHalfDbfId"], body["assembleSecondHalfDbfId"]))

    def test_live_composite_location_exports_modular_parts_and_updates_signature(self):
        power = "GameState.DebugPrintPower() - "
        for zone, controller, key in (("HAND", 1, "ownHand"), ("PLAY", 1, "ownBoard"), ("PLAY", 2, "enemyBoard")):
            with self.subTest(zone=zone, controller=controller):
                tracker = make_tracker()
                for body in (
                    "FULL_ENTITY - Creating ID=99 CardID=TLC_100t2",
                    f"tag=CONTROLLER value={controller}",
                    f"tag=ZONE value={zone}",
                    "tag=CARDTYPE value=LOCATION",
                    "tag=ZONE_POSITION value=3",
                ):
                    tracker.feed_line(power + body)
                for part, value in ((1, 117843), (2, 117785)):
                    before = tracker.state_signature()
                    tracker.feed_line(power + f"TAG_CHANGE Entity=99 tag=MODULAR_ENTITY_PART_{part} value={value}")
                    self.assertNotEqual(before, tracker.state_signature())

                location = next(e for e in tracker.build_advise_request()[key] if e["entityId"] == 99)
                self.assertEqual((117843, 117785), (location["modularPart1"], location["modularPart2"]))

    def test_targeted_wrath_checks_the_logged_choose_one_branch(self):
        power = "GameState.DebugPrintPower() - "
        for body in (
            "CHANGE_ENTITY - Updating Entity=32 CardID=CORE_EX1_154",
            "FULL_ENTITY - Creating ID=140 CardID=CS2_182",
            "tag=CONTROLLER value=2",
            "tag=ZONE value=PLAY",
            "tag=CARDTYPE value=MINION",
            "tag=ZONE_POSITION value=1",
        ):
            self.tracker.feed_line(power + body)
        options = "GameState.DebugPrintOptions() - "
        for body in (
            "id=4",
            "option 0 type=POWER mainEntity=[id=32 cardId=CORE_EX1_154] error=NONE errorParam=",
            "  subOption 0 entity=[id=130 cardId=] error=NONE errorParam=",
            "    target 0 entity=[id=140] error=NONE errorParam=",
            "    target 1 entity=[id=142] error=REQ_MINION_TARGET errorParam=",
            "  subOption 1 entity=[id=131 cardId=UNKNOWN_BRANCH] error=NONE errorParam=",
            "    target 0 entity=[id=141] error=NONE errorParam=",
            "    target 1 entity=[id=140] error=NONE errorParam=",
        ):
            self.tracker.feed_line(options + body)
        step = dict(self.play, chooseOne=1, targetEntityId=140)
        for branch, targets in ((1, {140}), (2, {140, 141})):
            with self.subTest(branch=branch):
                self.assertEqual(targets, {
                    target for target in (140, 141, 142, 143)
                    if self.tracker.allows_advice(dict(step, chooseOne=branch, targetEntityId=target))
                })


        self.tracker.feed_line(options + "subOption 1 entity=[id=131 cardId=] error=REQ_ENOUGH_MANA")
        self.tracker.feed_line(options + "target 0 entity=[id=140] error=NONE")
        self.assertFalse(self.tracker.allows_advice(dict(step, chooseOne=2)))
        self.assertTrue(self.tracker.allows_advice(step))

        self.tracker.player_names["Local"] = 1
        choices = "GameState.DebugPrintEntityChoices() - "
        self.tracker.feed_line(choices + "id=43 Player=Local TaskList=1 ChoiceType=GENERAL CountMin=1 CountMax=1")
        for index, entity in enumerate(range(71, 74)):
            self.tracker.feed_line(choices + f"Entities[{index}]=[entityName=Card id={entity} zone=SETASIDE cardId=TEST_001 player=1]")
        req = self.tracker.advisor_request()
        self.assertEqual([71, 72, 73], [c["entityId"] for c in req["choiceOptions"]])
        self.tracker.feed_line("GameState.DebugPrintEntitiesChosen() - id=43 Player=Local")
        self.assertEqual("advise", self.tracker.advisor_request()["type"])

    def test_mulligan_survives_opponents_offer_and_checks_kept_cards(self):
        power = "GameState.DebugPrintPower() - "
        offer = "GameState.DebugPrintEntityChoices() - "
        chosen = "GameState.DebugPrintEntitiesChosen() - "
        self.tracker.feed_line(power + "TAG_CHANGE Entity=1 tag=STEP value=BEGIN_MULLIGAN")
        self.tracker.feed_line(power + "TAG_CHANGE Entity=2 tag=MULLIGAN_STATE value=INPUT")
        self.tracker.feed_line(offer + "id=1 Player=Local TaskList= ChoiceType=MULLIGAN CountMin=0 CountMax=5")
        for i, (eid, card) in enumerate(((31, "CORE_EX1_606"), (32, "CORE_EX1_606"),
                                         (33, "FIR_929"), (34, "TLC_602"), (35, "SW_COIN2"))):
            self.tracker.feed_line(offer + f"Entities[{i}]=[id={eid} cardId={card} player=1]")
        self.tracker.feed_line(offer + "id=2 Player=Enemy TaskList= ChoiceType=MULLIGAN CountMin=0 CountMax=3")
        self.tracker.feed_line(chosen + "id=2 Player=Enemy")
        req = self.tracker.advisor_request()
        self.assertEqual(1, self.tracker.advisor_choice_id(req))
        self.assertEqual([31, 32, 33, 34], [card["entityId"] for card in req["offered"]])

        self.tracker.feed_line(chosen + "id=1 Player=Local")
        self.tracker.feed_line(chosen + "Entities[0]=[id=32 cardId=CORE_EX1_606 player=1]")
        self.tracker.feed_line(chosen + "Entities[1]=[id=34 cardId=TLC_602 player=1]")
        self.tracker.feed_line(power + "TAG_CHANGE Entity=2 tag=MULLIGAN_STATE value=DEALING")
        self.assertEqual({32, 34}, self.tracker.mulligan_kept)

    def test_cthun_runtime_spell_does_not_add_an_ability_slot(self):
        power = "GameState.DebugPrintPower() - "
        abilities = ["BE_013t1", "BE_013t2", "BE_013t3", "BE_013t4"]
        for link in ("PARENT_CARD", "CREATOR"):
            with self.subTest(link=link):
                tracker = make_tracker()
                for body in (
                    "FULL_ENTITY - Creating ID=91 CardID=BE_013",
                    "tag=CONTROLLER value=1",
                    "tag=ZONE value=PLAY",
                    "tag=ZONE_POSITION value=1",
                    "tag=CARDTYPE value=MINION",
                ):
                    tracker.feed_line(power + body)
                if link == "PARENT_CARD":
                    tracker.feed_line(power + "FULL_ENTITY - Creating ID=90 CardID=BE_013t2")
                    tracker.feed_line(power + "tag=CREATOR value=91")
                for eid, card_id in enumerate(abilities, start=92):
                    tracker.feed_line(power + f"FULL_ENTITY - Creating ID={eid} CardID={card_id}")
                    tracker.feed_line(power + "tag=CARDTYPE value=SPELL")
                    tracker.feed_line(power + f"tag={link} value=91")
                for body in (
                    "FULL_ENTITY - Creating ID=96 CardID=BE_013t6",
                    "tag=CARDTYPE value=SPELL",
                    "tag=CREATOR value=91",
                ):
                    tracker.feed_line(power + body)

                self.assertEqual(abilities, tracker._old_god_abilities(tracker.entities[91]))
                step = {"type": "ACTIVATE_OLD_GOD", "sourceEntityId": 91, "ability": "BE_013t1"}

    def test_discover_reads_options_from_deck(self):
        self.tracker.player_names["Local"] = 1
        choices = "GameState.DebugPrintEntityChoices() - "
        self.tracker.feed_line(choices + "id=55 Player=Local TaskList=10 ChoiceType=GENERAL CountMin=1 CountMax=1")
        self.tracker.feed_line(choices + "Source=[entityName=梦魇之王萨维斯 id=80 zone=PLAY cardId=EDR_856 player=1]")
        for index, (eid, cid) in enumerate(((101, "DINO_410"), (102, "DINO_411"), (103, "BE_055"))):
            self.tracker.feed_line(choices + f"Entities[{index}]=[entityName=Card id={eid} zone=DECK cardId={cid} player=1]")
        with patch("client.power_log_parser.time.monotonic", return_value=200.0):
            self.tracker.feed_line("PowerProcessor.EndCurrentTaskList() - m_currentTaskList=10")
            self.tracker.feed_line("ChoiceCardMgr.WaitThenShowChoices() - id=55 BEGIN")
        self.assertAlmostEqual(1.25, self.tracker.choice_wait_remaining(200.0), places=2)
        self.assertEqual(0.0, self.tracker.choice_wait_remaining(201.25))

        req = self.tracker.advisor_request()
        self.assertIsNotNone(req)
        self.assertEqual("choose", req["type"])

    def test_menu_tracker_decodes_real_hearthstone_deckstring_format(self):
        mt = MenuLogTracker()
        for line in (
            "I 10:40:55.5749553 Deck Contents Received:",
            "I 10:40:58.1679971 Deck Contents Received:",
            "I 10:40:58.1679971 ### 灌注德",
            "I 10:40:58.1679971 AAEBAbSKAwaB1ASqsQaqgQeSgwfygwevhwcMh58Erp8EgNQEorMGw7oG1voG4IEH4oEH94EHiIMHsIcHpIkHAAA=",
            "I 10:40:58.1679971 ### 拉夏防骑",
            "I 10:40:58.1679971 AAECAeuKBwbw/ga0gQe4sgeDwgeX+geBiggMyaAEz/4Gy6kHxK4HvrIH3NUHmt0H8fAHr/YHlvoHsoAI3oEIAAA=",
            "I 10:40:58.1679971 ### 防战",
            "I 10:40:58.1679971 AAECAeP5AwzRngap9QbDgwe2lAfUlweEnQfQsgey2Afd8QeP9web9wfDiwgJhqAEjtQEx4cH/K8HsMEHnMIHxdcHlvcHh/wHAAA=",
            "I 10:40:58.1679971 ### 审判鱼人骑",
            "I 10:40:58.1679971 AAECAeuKBwbdlAe9mQfGrweY3Qed3QeLhggMtZ8EoqAEq6AE7tMEoIwHhpUHh5UHupYHip0HhK0HvrIHm8YHAAEB7awHnd0HAAA=",
            "I 10:40:58.1679971 ### 蛋战",
            "I 10:40:58.1679971 AAECAePJBgb1mAfXnQey2AeF6wfd8QeP9wcMhqAEjtQE4+YGzI8H4J0H/K8Hj7EH0LIHsMEHnMIHlNkHlvcHAAA=",
        ):
            mt.feed_decks_line(line)
        self.assertEqual(["灌注德"], mt.deck_names("WILD"))
        self.assertEqual(["拉夏防骑", "防战", "审判鱼人骑", "蛋战"], mt.deck_names("STANDARD"))

    def test_deck_ids_deduplicate_renames_and_process_deletions(self):
        tracker = MenuLogTracker()
        for line in ("Deck Contents Received:", "### A", "# Deck ID: 11", "# Format: Standard",
                     "### B", "# Deck ID: 22", "# Format: Wild",
                     "Finished editing deck ### Renamed A", "# Deck ID: 11", "# Format: Standard"):
            tracker.feed_decks_line(line)
        self.assertEqual(["B", "Renamed A"], tracker.deck_names())
        self.assertEqual(["Renamed A"], tracker.deck_names("STANDARD"))
        tracker.feed_decks_line("Deleted Deck ### B")
        tracker.feed_decks_line("# Deck ID: 22")
        self.assertEqual(["Renamed A"], tracker.deck_names())
        tracker.feed_decks_line("Deleted Deck ID: 11")
        self.assertEqual([], tracker.deck_names())

    def test_profile_resolution_and_legacy_config_compatibility(self):
        legacy = {"deck_name": "防战", "model": MODEL, "blend": 0.6}
        self.assertEqual(["防战"], list_profiles(legacy))
        name, resolved = resolve_profile_config(legacy)
        self.assertEqual("防战", name)
        self.assertEqual(MODEL, resolved["model"])

        multi = {
            "active_profile": "防战",
            "profiles": {
                "防战": {"deck_name": "防战", "model": MODEL},
                "蛋战": {"deck_name": "蛋战", "model": "lgbm:egg.json", "deck_code": "AAECAePJBgb1"},
            },
        }
        self.assertEqual(["防战", "蛋战"], list_profiles(multi))
        name, egg = resolve_profile_config(multi, "蛋战")
        self.assertEqual("蛋战", name)
        self.assertEqual("lgbm:egg.json", egg["model"])
        self.assertEqual("AAECAePJBgb1", egg["deck_code"])


    def test_general_choice_carries_source_entity_id_for_adapt_battlecries(self):
        tracker = make_tracker()
        tracker.player_names["Local"] = 1
        power = "GameState.DebugPrintPower() - "
        choices = "GameState.DebugPrintEntityChoices() - "
        for line in (
            "FULL_ENTITY - Creating ID=111 CardID=TLC_246",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=PLAY",
            "tag=CARDTYPE value=MINION",
            "FULL_ENTITY - Creating ID=183 CardID=UNG_999t10",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=SETASIDE",
            "tag=CARDTYPE value=SPELL",
            "FULL_ENTITY - Creating ID=184 CardID=UNG_999t5",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=SETASIDE",
            "tag=CARDTYPE value=SPELL",
            "FULL_ENTITY - Creating ID=185 CardID=UNG_999t7",
            "tag=CONTROLLER value=1",
            "tag=ZONE value=SETASIDE",
            "tag=CARDTYPE value=SPELL",
        ):
            tracker.feed_line(power + line)
        tracker.feed_line(choices + "id=11 Player=Local TaskList=776 ChoiceType=GENERAL CountMin=1 CountMax=1")
        tracker.feed_line(choices + "Source=[entityName=远古翼手龙 id=111 zone=PLAY zonePos=4 cardId=TLC_246 player=1]")
        tracker.feed_line(choices + "Entities[0]=[entityName=氤氲迷雾 id=183 zone=SETASIDE zonePos=0 cardId=UNG_999t10 player=1]")
        tracker.feed_line(choices + "Entities[1]=[entityName=液态外膜 id=184 zone=SETASIDE zonePos=0 cardId=UNG_999t5 player=1]")
        tracker.feed_line(choices + "Entities[2]=[entityName=闪电之速 id=185 zone=SETASIDE zonePos=0 cardId=UNG_999t7 player=1]")
        req = tracker.build_choice_request()
        self.assertEqual("TLC_246", req["choiceSource"])
        self.assertEqual(111, req["choiceSourceEntityId"])
        self.assertEqual(["UNG_999t10", "UNG_999t5", "UNG_999t7"],
                         [o["cardId"] for o in req["choiceOptions"]])


class OverlayTests(unittest.TestCase):
    def make_app(self):
        cfg = {"profiles": {
            "A": {"deck_name": "Deck A", "model": MODEL},
            "B": {"deck_name": "Deck B", "model": MODEL, "deck_code": "AAECAVAB84kIAAA="},
        }}
        with (
            patch.object(overlay, "load_config", return_value=cfg),
            patch.object(overlay, "load_card_names", return_value={}),
            patch.object(AdvisorOverlayApp, "_build_ui"),
            patch.object(AdvisorOverlayApp, "_start_background_threads"),
        ):
            app = AdvisorOverlayApp()
        app.tracker = make_tracker(app.tracker)
        app.model_ready = True
        app.root, app.title_lbl, app.profile_btn = Mock(), Mock(), Mock()
        app.footer_var, app.post_var = Mock(), Mock()
        app.dot, app.banner_lbl, app.banner_var, app.text = Mock(), Mock(), Mock(), Mock()
        app.winrate_var, app.winrate_lbl = Mock(), Mock()
        return app

    def test_assemble_advice_labels_duplicate_donors_by_entity(self):
        app = self.make_app()
        app._apply_spans = Mock()
        req = dict(type="choose", choiceLayout="assemble", assembleBodyCardId="BE_044t",
                   choiceOptions=[dict(entityId=101, assembleSide="left", assembleSlot="first"),
                                  dict(entityId=102, assembleSide="left", assembleSlot="second")])
        daemon = Mock()
        daemon.request.return_value = dict(ok=True, type="choose", options=[
            dict(entityId=102, cardId="CS2_182"), dict(entityId=101, cardId="CS2_182")])
        app._run_request(req, app.req_seq, daemon)
        _, status = app.ui_queue.get_nowait()
        kind, response = app.ui_queue.get_nowait()
        self.assertEqual("response", kind)
        self.assertEqual(app.req_seq, status[0])
        app._render_response(response)
        spans = "".join(label for _, label in app._apply_spans.call_args.args[0])
        self.assertLess(spans.index("[左下半]"), spans.index("[左上半]"))
        daemon.request.assert_called_once_with(req)

    def test_live_dispatch_deduplicates_and_limits_turn_advice_to_local_turn(self):
        app = self.make_app()
        tracker = app.tracker
        app._submit_advice = Mock()
        app._request_current_advice()
        app._request_current_advice()
        app._submit_advice.assert_called_once_with(tracker.build_advise_request())
        tracker.feed_line("GameState.DebugPrintPower() - TAG_CHANGE Entity=2 tag=CURRENT_PLAYER value=0")
        app._request_current_advice()
        self.assertEqual(1, app._submit_advice.call_count)
        self.assertIsNone(app.last_scheduled_sig)
        self.assertEqual(1, app.req_seq)

    def test_live_dispatch_waits_for_discover_task_list_but_not_block_end(self):
        app = self.make_app()
        tracker = app.tracker
        tracker.player_names["Local"] = 1
        app._submit_advice = Mock()
        tracker.feed_line("GameState.DebugPrintPower() - BLOCK_START BlockType=PLAY")
        app._request_current_advice()
        app._submit_advice.assert_not_called()

        tracker.feed_line("PowerProcessor.PrepareHistoryForCurrentTaskList() - m_currentTaskList=45")
        choices = "GameState.DebugPrintEntityChoices() - "
        tracker.feed_line(choices + "id=7 Player=Local TaskList=45 ChoiceType=GENERAL CountMin=1 CountMax=1")
        tracker.feed_line(choices + "Entities[0]=[id=70 zone=SETASIDE cardId=TEST_001 player=1]")
        app._request_current_advice()
        app._submit_advice.assert_not_called()

        tracker.feed_line("PowerProcessor.EndCurrentTaskList() - m_currentTaskList=45")
        self.assertGreater(tracker.block_depth, 0)
        app._request_current_advice()
        app._request_current_advice()
        app._submit_advice.assert_called_once_with(tracker.advisor_request())
        self.assertEqual("choose", app._submit_advice.call_args.args[0]["type"])

    def test_live_dispatch_routes_discover_and_mulligan_to_distinct_requests(self):
        app = self.make_app()
        tracker = app.tracker
        tracker.player_names["Local"] = 1
        app._submit_advice = Mock()
        choices = "GameState.DebugPrintEntityChoices() - "
        tracker.feed_line(choices + "id=7 Player=Local ChoiceType=GENERAL CountMin=1 CountMax=1")
        tracker.feed_line(choices + "Entities[0]=[id=70 zone=SETASIDE cardId=TEST_001 player=1]")
        app._request_current_advice()
        self.assertEqual("choose", app._submit_advice.call_args.args[0]["type"])

        tracker.feed_line("GameState.DebugPrintPower() - TAG_CHANGE Entity=1 tag=STEP value=BEGIN_MULLIGAN")
        tracker.feed_line("GameState.DebugPrintPower() - TAG_CHANGE Entity=2 tag=MULLIGAN_STATE value=INPUT")
        tracker.feed_line(choices + "id=8 Player=Local ChoiceType=MULLIGAN CountMin=0 CountMax=3")
        for index, entity in enumerate((31, 32, 33)):
            tracker.feed_line(choices + f"Entities[{index}]=[id={entity} cardId=TEST_001 player=1]")
        app._request_current_advice()
        self.assertEqual("mulligan", app._submit_advice.call_args.args[0]["type"])
        tracker.feed_line("GameState.DebugPrintPower() - TAG_CHANGE Entity=2 tag=MULLIGAN_STATE value=DEALING")
        app._request_current_advice()
        self.assertEqual(2, app._submit_advice.call_count)

    def test_profile_switch_updates_the_tracker_and_invalidates_old_results(self):
        app = self.make_app()
        app._start_model = Mock()
        with patch.object(overlay, "save_config") as save:
            self.assertTrue(app.switch_profile("B"))
        self.assertEqual("B", app.active_profile)
        self.assertEqual("Deck B", app.tracker.deck_name)
        self.assertEqual("AAECAVAB84kIAAA=", app.tracker.deck_code)
        self.assertEqual(1, app.req_seq)
        self.assertEqual("B", save.call_args.args[0]["active_profile"])
        app._start_model.assert_called_once()
        self.assertFalse(app.switch_profile("unlisted"))

    def test_offline_replay_uses_a_separate_tracker_and_the_last_local_turn(self):
        app = self.make_app()
        app._run_request = Mock()
        app.daemon = Mock()
        live_tracker = app.tracker
        recorded = Mock(wraps=PowerLogTracker())
        make_tracker(recorded)
        power = "GameState.DebugPrintPower() - "
        lines = [call.args[0] for call in recorded.feed_line.call_args_list] + [
            power + "TAG_CHANGE Entity=1 tag=TURN value=7",
            power + "TAG_CHANGE Entity=2 tag=CURRENT_PLAYER value=0",
            power + "TAG_CHANGE Entity=1 tag=TURN value=8",
        ]
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "Power.log"
            log.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with (
                patch.object(overlay.filedialog, "askopenfilename", return_value=str(log)),
                patch.object(overlay.threading, "Thread") as thread,
            ):
                app._replay_file()
                thread.call_args.kwargs["target"]()
        app._run_request.assert_called_once()
        request, seq, daemon = app._run_request.call_args.args
        self.assertEqual(("advise", 7), (request["type"], request["turn"]))
        self.assertEqual(app.req_seq, seq)
        self.assertIs(app.daemon, daemon)
        self.assertIs(live_tracker, app.tracker)
        self.assertEqual(5, live_tracker.build_advise_request()["turn"])

    def test_menu_log_tracks_scenes_and_clears_advice_after_gameplay(self):
        app = self.make_app()
        with tempfile.TemporaryDirectory() as folder:
            session = Path(folder)
            log = session / "LoadingScreen.log"
            log.write_text(
                "D 10:00:01.0000000 LoadingScreen.OnSceneLoaded() - prevMode=HUB currMode=GAMEPLAY\n",
                encoding="utf-8",
            )
            app._poll_menu(session)
            self.assertEqual("GAMEPLAY", app.menu_tracker.scene)
            self.assertTrue(app.tracker.in_game)
            with log.open("a", encoding="utf-8") as stream:
                stream.write(
                    "D 10:01:01.0000000 LoadingScreen.OnSceneLoaded() - prevMode=GAMEPLAY currMode=HUB\n"
                )
            app._poll_menu(session)
        self.assertEqual("HUB", app.menu_tracker.scene)
        self.assertFalse(app.tracker.in_game)
        app.running = False
        app._poll_ui_queue()
        app.post_var.set.assert_called_once_with("本局结束，等待下一局…")

    def test_shipped_profiles_have_resolvable_models_and_starting_decks(self):
        cfg = json.loads(overlay.EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(cfg["active_profile"], resolve_profile_config(cfg)[0])
        for profile in list_profiles(cfg):
            with self.subTest(profile=profile):
                name, effective = resolve_profile_config(cfg, profile)
                self.assertEqual(profile, name)
                self.assertEqual(30, len(effective["own_deck_cards"]))
                self.assertTrue(effective["deck_code"])
                self.assertTrue(effective["model"])
                self.assertTrue(effective["backend_command"])

    def test_lethal_renders_full_turn_and_at_most_three_candidates(self):
        app = self.make_app()
        app._apply_spans = Mock()
        app._render_response({
            "ok": True, "type": "advise", "lethal": True, "winProb": 0.99,
            "posterior": [{"deck": "Deck B", "prob": 0.75}],
            "line": [{"type": "PLAY_CARD", "source": "First"}, {"type": "HERO_POWER"},
                     {"type": "PLAY_CARD", "source": "Final"}],
            "candidates": [
                {"step": {"type": "PLAY_CARD", "source": source},
                 "delta": -index, "winProb": 0.99 - index / 100, "winrateDelta": -index / 100}
                for index, source in enumerate(("First", "Second", "Third", "Fourth"))
            ],
        })
        text = "".join(value for _, value in app._apply_spans.call_args.args[0])
        for name in ("First", "Final", "Second", "Third", "99.0%", "-1.0%"):
            self.assertIn(name, text)
        self.assertNotIn("Fourth", text)
        app.banner_lbl.pack.assert_called_once()
        app.post_var.set.assert_called_with("对手推断：Deck B 75%")

    def test_example_config_fallback_and_preserves_disk_profile_edits(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.json"
            example = Path(folder) / "config.example.json"
            example.write_text(json.dumps({"profiles": {"A": {"model": MODEL}}}), encoding="utf-8")
            with patch.object(overlay, "CONFIG_PATH", config), patch.object(overlay, "EXAMPLE_CONFIG_PATH", example):
                cfg = overlay.load_config()
                self.assertEqual("A", cfg["active_profile"])
                cfg.update(x=150, y=200, alpha=0.65)
                overlay.save_config(cfg)
                disk = json.loads(config.read_text(encoding="utf-8"))
                disk["profiles"]["A"]["model"] = "updated.json"
                config.write_text(json.dumps(disk), encoding="utf-8")
                cfg["alpha"] = 0.7
                overlay.save_config(cfg)
                loaded = overlay.load_config()
            self.assertEqual((150, 200, 0.7), (loaded["x"], loaded["y"], loaded["alpha"]))
            self.assertEqual("updated.json", loaded["profiles"]["A"]["model"])

    def test_trace_accepts_only_fixed_events(self):
        with tempfile.TemporaryDirectory() as folder:
            trace = Path(folder) / "advisor_trace.log"
            with patch.object(overlay, "TRACE_LOG_PATH", trace):
                overlay._trace("unexpected raw content")
                self.assertFalse(trace.exists())
                overlay._trace("log_opened")
                overlay._trace("other raw content")
            records = trace.read_text(encoding="utf-8").splitlines()
            self.assertEqual(1, len(records))
            self.assertTrue(records[0].endswith("] log_opened"))


class GlobalProgressTests(unittest.TestCase):
    def setUp(self):
        self.tracker = make_tracker()

    def power(self, *bodies):
        for body in bodies:
            self.tracker.feed_line("GameState.DebugPrintPower() - " + body)

    def entity(self, eid, card_id, **tags):
        self.power(f"FULL_ENTITY - Creating ID={eid} CardID={card_id}",
                   *(f"tag={tag} value={value}" for tag, value in tags.items()))

    def change(self, eid, tag, value):
        self.power(f"TAG_CHANGE Entity={eid} tag={tag} value={value}")

    def block(self, kind, source, *bodies):
        self.power(f"BLOCK_START BlockType={kind} Entity={source}", *bodies, "BLOCK_END")

    def test_cthun_progress_across_turns_and_new_match(self):
        before = self.tracker.state_signature()
        self.block("TRIGGER", "[id=90 cardId=BE_013t1 player=1]")
        self.assertNotEqual(before, self.tracker.state_signature())
        self.change(1, "TURN", 6)
        self.entity(91, "BE_013t2", ZONE="SETASIDE", CONTROLLER=1)
        self.power("SHOW_ENTITY - Updating Entity=[id=91 zone=REMOVEDFROMGAME player=1] CardID=BE_013t2")
        self.block("ACTION", "[id=92 cardId=BE_013t6 player=1]")
        self.block("PLAY", "[id=94 cardId=BE_013t3 player=1]")
        self.entity(95, "BE_013", CONTROLLER=1, CARDTYPE="MINION", ZONE="PLAY",
                    ACTIVATABLE_MINION_ABILITY_USED_4=1)
        self.change(95, "ZONE", "GRAVEYARD")
        self.entity(96, "BE_013t4", ZONE="PLAY", CONTROLLER=2)
        self.block("POWER", "[id=97 cardId=BE_013t1 player=2]")
        self.entity(98, "BE_013", CONTROLLER=1, CARDTYPE="MINION", ZONE="HAND")
        req = self.tracker.build_advise_request()
        self.assertEqual(req["ownCthunUsedAbilities"], [f"BE_013t{i}" for i in range(1, 5)])
        self.assertEqual(req["enemyCthunUsedAbilities"], ["BE_013t1", "BE_013t4"])
        self.assertEqual(req["ownCthunDiscount"], 0)
        self.change(98, "COST", 6)
        self.change(98, "COST", 6)
        self.change(98, "ZONE", "PLAY")
        self.assertEqual(self.tracker.build_advise_request()["ownCthunDiscount"], 4)

        self.power("CREATE_GAME", "GameEntity EntityID=1",
                   "Player EntityID=2 PlayerID=1 GameAccountId=[hi=0 lo=0]",
                   "Player EntityID=3 PlayerID=2 GameAccountId=[hi=0 lo=0]")
        req = self.tracker.build_advise_request()
        for prefix in ("own", "enemy"):
            self.assertEqual(req[prefix + "CthunUsedAbilities"], [])
            self.assertEqual(req[prefix + "CthunDiscount"], 0)

    def test_cthun_choice_records_only_revealed_setaside_cast(self):
        choices = "GameState.DebugPrintEntityChoices() - "
        for show_enchantment in (False, True):
            with self.subTest(show_enchantment=show_enchantment):
                self.tracker = make_tracker()
                self.tracker.player_names["Local"] = 1
                self.entity(90, "BE_EVENT_106", CONTROLLER=1, CARDTYPE="SPELL", ZONE="PLAY")
                self.tracker.feed_line(choices + "id=55 Player=Local TaskList=10 ChoiceType=GENERAL CountMin=1 CountMax=1")
                self.tracker.feed_line(choices + "Source=[id=90 zone=PLAY cardId=BE_EVENT_106 player=1]")
                for i in range(1, 5):
                    self.entity(90 + i, f"BE_013t{i}", CONTROLLER=1, CARDTYPE="SPELL", ZONE="SETASIDE")
                    self.tracker.feed_line(choices + f"Entities[{i - 1}]=[id={90 + i} zone=SETASIDE cardId=BE_013t{i} player=1]")
                self.assertEqual(len(self.tracker.pending_choice["entities"]), 4)
                self.assertEqual(self.tracker.build_advise_request()["ownCthunUsedAbilities"], [])
                self.entity(97, "BE_013t2", CONTROLLER=1, CARDTYPE="SPELL", ZONE="SETASIDE")
                self.change(97, "REVEALED", 0)
                self.assertEqual(self.tracker.build_advise_request()["ownCthunUsedAbilities"], [])

                self.change(97, "REVEALED", 1)
                req = self.tracker.build_advise_request()
                self.assertEqual(req["ownCthunUsedAbilities"], ["BE_013t2"])
                self.assertEqual(req["ownBoard"], [])
                self.entity(96, "BE_013t2", CONTROLLER=1, CARDTYPE="SPELL", ZONE="SETASIDE")
                if show_enchantment:
                    self.entity(97, "OWN_MINION", CONTROLLER=1, CARDTYPE="MINION", ZONE="PLAY")
                    self.power("SHOW_ENTITY - Updating Entity=[id=98 zone=SETASIDE player=1] CardID=BE_013t2e1",
                               "tag=CARDTYPE value=ENCHANTMENT", "tag=ATTACHED value=97")
                req = self.tracker.build_advise_request()
                self.assertEqual(req["ownCthunUsedAbilities"], ["BE_013t2"])
                self.assertEqual(req["ownCthunDiscount"], 0)

    def test_cthun_attack_discount_from_reveal(self):
        self.entity(90, "BE_204", CONTROLLER=2, CARDTYPE="MINION", ZONE="PLAY")
        self.entity(91, "BE_013t2", CONTROLLER=2, CARDTYPE="SPELL", ZONE="SETASIDE")
        self.block("ATTACK", "[id=90 cardId=BE_204 player=2] Target=[id=20]",
                   "TAG_CHANGE Entity=91 tag=REVEALED value=1",
                   "TAG_CHANGE Entity=91 tag=REVEALED value=1")
        req = self.tracker.build_advise_request()
        self.assertEqual(req["enemyCthunUsedAbilities"], ["BE_013t2"])
        self.assertEqual(req["enemyCthunDiscount"], 1)

    def test_cthun_alternate_text_records_all_abilities(self):
        self.entity(90, "BE_013t2", CONTROLLER=1, CARDTYPE="SPELL", ZONE="SETASIDE")
        self.change(90, "USE_ALTERNATE_CARD_TEXT", 0)
        self.assertEqual(self.tracker.build_advise_request()["ownCthunUsedAbilities"], [])
        self.change(90, "USE_ALTERNATE_CARD_TEXT", 1)
        self.assertEqual(self.tracker.build_advise_request()["ownCthunUsedAbilities"],
                         [f"BE_013t{i}" for i in range(1, 5)])

    def test_cthun_enchantments_independently_record_second_ability(self):
        for card in ("BE_013t2e1", "BE_013t2e2"):
            with self.subTest(card=card):
                self.tracker = make_tracker()
                self.power(f"SHOW_ENTITY - Updating Entity=[id=98 zone=SETASIDE player=1] CardID={card}")
                self.assertEqual(self.tracker.build_advise_request()["ownCthunUsedAbilities"], ["BE_013t2"])

    def test_cthun_attack_discount_deduplicates_nested_casts(self):
        self.entity(90, "BE_204", CONTROLLER=2, CARDTYPE="MINION", ZONE="PLAY")
        for i in (1, 2):
            self.block("ATTACK", "[id=90 cardId=BE_204 player=2] Target=[id=20]",
                       "BLOCK_START BlockType=TRIGGER Entity=[id=91 cardId=BE_013t1 player=2]",
                       "BLOCK_START BlockType=POWER Entity=[id=91 cardId=BE_013t1 player=2]",
                       "BLOCK_END", "BLOCK_END")
            req = self.tracker.build_advise_request()
            self.assertEqual(req["enemyCthunDiscount"], i)
            self.assertEqual(req["enemyCthunUsedAbilities"], ["BE_013t1"])

    def test_native_player_and_hero_progress_tags(self):
        before = self.tracker.state_signature()
        for eid, tags in (
            (2, {"HERALD_PROGRESS": 2, "4534": 3, "IMBUE": 4, "CORPSES_SPENT_THIS_GAME": 5}),
            (3, {"4327": 7, "4534": 8, "3626": 9, "2639": 10}),
            (20, {"4717": 6}), (21, {"4717": 11}),
        ):
            for tag, value in tags.items():
                self.change(eid, tag, value)
        req = self.tracker.build_advise_request()
        fields = ("HeraldProgress", "HeraldProfile", "Imbue", "CorpsesSpent", "HeroPortal")
        self.assertEqual([req["own" + field] for field in fields], [2, 3, 4, 5, 6])
        self.assertEqual([req["enemy" + field] for field in fields], [7, 8, 9, 10, 11])
        self.assertNotEqual(before, self.tracker.state_signature())

    def test_spell_schools_track_casts_and_ignore_uncast_or_invalid_schools(self):
        self.entity(90, "SPELL_A", CONTROLLER=1, CARDTYPE="SPELL", SPELL_SCHOOL="FIRE", ZONE="HAND")
        self.entity(91, "SPELL_B", CONTROLLER=1, CARDTYPE="SPELL", SPELL_SCHOOL=7, ZONE="HAND")
        self.entity(92, "SPELL_C", CONTROLLER=2, CARDTYPE="SPELL", SPELL_SCHOOL=3, ZONE="HAND")
        self.entity(93, "SPELL_D", CONTROLLER=2, CARDTYPE="SPELL", SPELL_SCHOOL=8, ZONE="HAND")
        before = self.tracker.state_signature()
        self.block("PLAY", "[id=90 player=1 zone=HAND]")
        self.assertNotEqual(before, self.tracker.state_signature())
        self.change(1, "TURN", 6)
        self.block("PLAY", "[id=90 player=1 zone=HAND]")
        self.block("PLAY", "[id=92 player=2 zone=HAND]")
        self.block("POWER", "[id=93 player=2]")
        req = self.tracker.build_advise_request()
        self.assertEqual(req["ownSpellSchools"], [2])
        self.assertEqual(req["enemySpellSchools"], [3])
        self.block("POWER", "[id=91 player=1]")
        self.assertEqual(self.tracker.build_advise_request()["ownSpellSchools"], [2, 7])

    def test_distinct_deathrattle_summons_and_enemy_dead_minions(self):
        self.entity(90, "OWN_DR", DEATHRATTLE=1, ZONE="PLAY", CONTROLLER=1, CARDTYPE="MINION")
        self.entity(91, "ENEMY_DR", CONTROLLER=2, CARDTYPE="MINION", DEATHRATTLE=1, ZONE="HAND")
        self.change(91, "ZONE", "PLAY")
        self.change(91, "DEATHRATTLE", 1)
        self.change(91, "ZONE", "GRAVEYARD")
        self.change(90, "CONTROLLER", 2)
        self.entity(92, "DISCARDED_MINION", CONTROLLER=2, CARDTYPE="MINION", DEATHRATTLE=1, ZONE="GRAVEYARD")
        self.entity(93, "ENEMY_SPELL", CONTROLLER=2, CARDTYPE="SPELL", DEATHRATTLE=1, ZONE="PLAY")
        self.change(93, "ZONE", "GRAVEYARD")
        self.entity(94, "ENEMY_DR", CONTROLLER=2, CARDTYPE="MINION", DEATHRATTLE=1, ZONE="PLAY")
        self.change(94, "ZONE", "GRAVEYARD")
        self.change(1, "TURN", 6)
        req = self.tracker.build_advise_request()
        self.assertEqual(req["ownDrSummons"], 1)
        self.assertEqual(req["enemyDrSummons"], 2)
        self.assertEqual(req["enemyDeadMinions"], ["ENEMY_DR", "ENEMY_DR"])


class DeckActionTests(unittest.TestCase):
    def setUp(self):
        self.tracker = make_tracker()
        self.play = {"type": "PLAY_CARD", "sourceEntityId": 32}
        self.prepare = {**self.play, "type": "PREPARE_CARD"}
        self.trade = {**self.play, "type": "TRADE_CARD"}

    def power(self, *bodies):
        for body in bodies:
            self.tracker.feed_line("GameState.DebugPrintPower() - " + body)

    def tags(self, entity, **tags):
        self.power(*(f"TAG_CHANGE Entity={entity} tag={tag} value={value}" for tag, value in tags.items()))

    def options(self, *errors, target_on=None):
        prefix = "GameState.DebugPrintOptions() - "
        self.tracker.feed_line(prefix + "id=4")
        for index, error in enumerate(errors):
            self.tracker.feed_line(prefix + f"option {index} type=POWER mainEntity=[id=32] error={error} errorParam=")
            if index == target_on:
                self.tracker.feed_line(prefix + "target 0 entity=[id=21] error=NONE errorParam=")

    def enchant(self, eid, card_id):
        self.power(f"FULL_ENTITY - Creating ID={eid} CardID={card_id}", "tag=CONTROLLER value=1",
                   "tag=ZONE value=PLAY", "tag=CARDTYPE value=ENCHANTMENT", "tag=ATTACHED value=32")

    def hand_card(self):
        return next(card for card in self.tracker.build_advise_request()["ownHand"] if card["entityId"] == 32)

    def assert_hand_state(self, **expected):
        card = self.hand_card()
        self.assertEqual(expected, {field: card[field] for field in expected})

    def test_hand_lock_enchantments_and_unlock(self):
        for enchantment in ("CATA_215e", "EDR_526e", "EDR_234e2", "JAIL_987e", "BE_EVENT_100e", "BE_EVENT_101e"):
            with self.subTest(enchantment=enchantment):
                self.tracker = make_tracker()
                original = self.tracker.state_signature()
                self.enchant(60, enchantment)
                self.assert_hand_state(cantPlay=True, lockEnchantment=enchantment)
                self.assertFalse(self.tracker.allows_advice(self.play))
                self.assertNotEqual(original, self.tracker.state_signature())
                self.tags(32, LITERALLY_UNPLAYABLE=1, UNPLAYABLE_VISUALS=1)
                self.options("REQ_LITERALLY_UNPLAYABLE")
                self.assert_hand_state(cantPlay=True, lockEnchantment=enchantment)

                self.tags("GameEntity", TURN=7)
                self.tags(60, ZONE="GRAVEYARD")
                self.tags(32, LITERALLY_UNPLAYABLE=0, UNPLAYABLE_VISUALS=0)
                self.options("NONE")
                self.assert_hand_state(cantPlay=False, lockEnchantment="")
                self.assertTrue(self.tracker.allows_advice(self.play))

    def test_option_only_hand_lock_needs_all_options_to_be_lock_errors(self):
        self.tags(32, PREPARE=1, TRADEABLE=1, DECK_ACTION_COST=1)
        self.options("REQ_LITERALLY_UNPLAYABLE", "REQ_CANNOT_PLAY_THIS")
        self.assert_hand_state(cantPlay=True, lockEnchantment="", prepare=False, tradeable=False)
        self.assertFalse(self.tracker.allows_advice(self.play))
        self.assertFalse(self.tracker.allows_advice(self.prepare))
        self.assertFalse(self.tracker.allows_advice(self.trade))
        self.options("REQ_LITERALLY_UNPLAYABLE", "NONE")
        self.assert_hand_state(cantPlay=False, prepare=True, tradeable=True)
        self.assertFalse(self.tracker.allows_advice(self.play))
        self.assertTrue(self.tracker.allows_advice(self.prepare))
        self.tags("GameEntity", TURN=7)
        self.options("NONE", "NONE")
        self.assert_hand_state(cantPlay=False, prepare=True, tradeable=True)
        self.assertTrue(self.tracker.allows_advice(self.play))

    def test_cant_play_tag_blocks_even_when_an_old_option_is_legal(self):
        self.tags(32, CANT_PLAY=1, PREPARE=1, TRADEABLE=1)
        self.assert_hand_state(cantPlay=True)
        for step in (self.play, self.prepare, self.trade):
            self.assertFalse(self.tracker.allows_advice(step))

    def test_prepare_and_play_disambiguate_duplicate_options_in_either_order(self):
        for granted in (False, True):
            for errors in (("NONE", "REQ_ENOUGH_MANA"), ("REQ_ENOUGH_MANA", "NONE")):
                with self.subTest(granted=granted, errors=errors):
                    self.tracker = make_tracker()
                    self.tags(32, COST=7, DECK_ACTION_COST=1)
                    if granted:
                        self.enchant(60, "CAP_407e")
                    else:
                        self.power("CHANGE_ENTITY - Updating Entity=32 CardID=JAIL_435")
                        self.tags(32, PREPARE=1, COST=7, DECK_ACTION_COST=1)
                    self.options(*errors)
                    self.assert_hand_state(prepare=True, preparing=False, prepared=False, cantPlay=False)
                    self.assertFalse(self.tracker.allows_advice(self.play))
                    self.assertTrue(self.tracker.allows_advice(self.prepare))
                    self.tags(32, COST=4)
                    self.options("NONE", "NONE", target_on=0)
                    self.assertEqual([("NONE", {21}), ("NONE", set())], self.tracker.option_entries[("POWER", 32)])
                    self.assertEqual(("NONE", {21}), self.tracker.options[("POWER", 32)])
                    self.assertTrue(self.tracker.allows_advice(self.play))
                    self.assertTrue(self.tracker.allows_advice({**self.play, "targetEntityId": 21}))
                    self.assertFalse(self.tracker.allows_advice({**self.play, "targetEntityId": 20}))
                    self.assertTrue(self.tracker.allows_advice(self.prepare))

    def test_prepare_only_on_full_board_without_target_or_secret_slot(self):
        self.tags(32, PREPARE=1, DECK_ACTION_COST=1)
        for eid in range(40, 47):
            self.power(f"FULL_ENTITY - Creating ID={eid} CardID=CS2_182", "tag=CONTROLLER value=1",
                       "tag=ZONE value=PLAY", "tag=CARDTYPE value=MINION")
        for error in ("REQ_MINION_CAP", "REQ_TARGET_TO_PLAY", "REQ_SECRET_CAP", "REQ_UNIQUE_SECRET"):
            with self.subTest(error=error):
                self.options("NONE", error)
                self.assertFalse(self.tracker.allows_advice(self.play))
                self.assertTrue(self.tracker.allows_advice(self.prepare))

    def test_prepare_stays_in_hand_then_unlocks_with_discount(self):
        self.enchant(60, "CAP_407e")
        self.options("NONE", "NONE")
        before = self.tracker.state_signature()

        self.tracker.feed_line("GameState.SendOption() - selectedOption=1 selectedTarget=0")
        self.power("BLOCK_START BlockType=DECK_ACTION Entity=[id=32 zone=HAND player=1]")
        self.tags(32, IS_USING_PREPARE_OPTION=1, PREPARING=1, PREPARED=3, PREPARE=0,
                  LITERALLY_UNPLAYABLE=1, UNPLAYABLE_VISUALS=1, COST=1)
        self.enchant(61, "JAIL_907e02")
        self.enchant(62, "JAIL_907e")
        self.power("BLOCK_END")
        self.options("REQ_LITERALLY_UNPLAYABLE")
        self.assert_hand_state(prepare=False, preparing=True, prepared=True, cantPlay=True, lockEnchantment="", cost=1)
        self.assertEqual("HAND", self.tracker.entities[32].tag("ZONE"))
        self.assertNotEqual(before, self.tracker.state_signature())
        self.assertEqual(10, self.tracker.build_advise_request()["historyEvents"][-1]["eventType"])
        self.assertFalse(self.tracker.allows_advice(self.prepare))
        self.assertFalse(self.tracker.allows_advice(self.play))

        self.tags("GameEntity", TURN=7)
        self.tags(32, PREPARING=0, LITERALLY_UNPLAYABLE=0, UNPLAYABLE_VISUALS=0)
        self.tags(61, ZONE="GRAVEYARD")
        self.options("NONE")
        self.assert_hand_state(prepare=False, preparing=False, prepared=True, cantPlay=False, cost=1)
        self.assertTrue(self.tracker.allows_advice(self.play))
        self.assertFalse(self.tracker.allows_advice(self.prepare))

    def test_prepared_state_from_tags_and_enchantments_without_block(self):
        for condition in ("PREPARING", "PREPARED", "JAIL_907e", "JAIL_907e02"):
            with self.subTest(condition=condition):
                self.tracker = make_tracker()
                self.tags(32, PREPARE=1)
                if condition.startswith("JAIL"):
                    self.enchant(60, condition)
                else:
                    self.tags(32, **{condition: 3 if condition == "PREPARED" else 1})
                self.assert_hand_state(prepare=False, prepared=True)

    def test_trade_requires_deck_card_and_creates_history(self):
        self.tags(32, TRADEABLE=1, COST=7, DECK_ACTION_COST=1)
        self.options("NONE", "REQ_ENOUGH_MANA")
        self.assert_hand_state(tradeable=True)
        self.assertFalse(self.tracker.allows_advice(self.trade))
        self.power("FULL_ENTITY - Creating ID=40 CardID=CS2_182", "tag=CONTROLLER value=1",
                   "tag=ZONE value=DECK", "tag=CARDTYPE value=MINION")
        self.assertFalse(self.tracker.allows_advice(self.play))
        self.assertTrue(self.tracker.allows_advice(self.trade))
        self.tracker.feed_line("GameState.SendOption() - selectedOption=0 selectedTarget=0")
        self.power("BLOCK_START BlockType=DECK_ACTION Entity=[id=32 zone=HAND player=1]")
        self.tags(32, IS_USING_TRADE_OPTION=1, ZONE="DECK")
        self.power("BLOCK_END")
        self.assertEqual(8, self.tracker.build_advise_request()["historyEvents"][-1]["eventType"])
        self.assertFalse(self.tracker.allows_advice(self.trade))

    def test_cant_attack_tag_propagates_and_option_error_does_not(self):
        self.power("FULL_ENTITY - Creating ID=40 CardID=CS2_182", "tag=CONTROLLER value=1",
                   "tag=ZONE value=PLAY", "tag=CARDTYPE value=MINION", "tag=ATK value=0", "tag=RUSH value=1")
        self.tracker.feed_line("GameState.DebugPrintOptions() - option 4 type=POWER mainEntity=[id=40] "
                               "error=REQ_ATTACKER_CAN_ATTACK errorParam=")
        req = self.tracker.build_advise_request()
        self.assertFalse(req["ownBoard"][0]["cantAttack"])
        self.assertTrue(req["ownBoard"][0]["rush"])
        self.assertFalse(req["ownHero"]["cantAttack"])
        original = self.tracker.state_signature()
        self.tags(40, CANT_ATTACK=1)
        board_locked = self.tracker.state_signature()
        self.assertNotEqual(original, board_locked)
        self.tags(20, CANT_ATTACK=1)
        self.tags(21, CANT_ATTACK=1)
        self.assertNotEqual(board_locked, self.tracker.state_signature())
        req = self.tracker.build_advise_request()
        self.assertTrue(req["ownBoard"][0]["cantAttack"])
        self.assertTrue(req["ownHero"]["cantAttack"])
        self.assertTrue(req["enemyHero"]["cantAttack"])

    def test_change_entity_clears_deck_action_and_lock_tags(self):
        stale = dict(CANT_PLAY=1, LITERALLY_UNPLAYABLE=1, UNPLAYABLE_VISUALS=1, CANT_ATTACK=1,
                     PREPARE=1, PREPARING=1, PREPARED=3, TRADEABLE=1)
        self.tags(32, **stale)
        self.power("CHANGE_ENTITY - Updating Entity=32 CardID=CS2_024")
        self.assertTrue(set(stale).isdisjoint(self.tracker.entities[32].tags))
        self.assert_hand_state(prepare=False, preparing=False, prepared=False, tradeable=False, cantPlay=False)


class MinionReadinessTests(unittest.TestCase):
    def setUp(self):
        self.tracker = make_tracker()

    def power(self, *bodies):
        for body in bodies:
            self.tracker.feed_line("GameState.DebugPrintPower() - " + body)

    def minion(self, eid, card_id, controller=1, **tags):
        tags = {"CONTROLLER": controller, "ZONE": "PLAY", "CARDTYPE": "MINION", "ATK": 1, "HEALTH": 1, **tags}
        self.power(f"FULL_ENTITY - Creating ID={eid} CardID={card_id}",
                   *(f"tag={tag} value={value}" for tag, value in tags.items()))

    def options(self, options_id, *entries):
        prefix = "GameState.DebugPrintOptions() - "
        self.tracker.feed_line(prefix + f"id={options_id}")
        for slot, (eid, error, targets) in enumerate(entries):
            self.tracker.feed_line(prefix + f"option {slot} type=POWER mainEntity=[id={eid}] error={error} errorParam=")
            for target_slot, target in enumerate(targets):
                self.tracker.feed_line(prefix + f"target {target_slot} entity=[id={target}] error=NONE errorParam=")

    def board_card(self, eid, board="ownBoard"):
        return next(card for card in self.tracker.build_advise_request()[board] if card["entityId"] == eid)

    def assert_readiness(self, eid, num_turns, exhausted, board="ownBoard"):
        card = self.board_card(eid, board)
        self.assertEqual((num_turns, exhausted), (card["numTurnsInPlay"], card["exhausted"]))

    def test_potion_of_polymorph_sheep_readiness_and_next_turn_unlock(self):
        self.power("FULL_ENTITY - Creating ID=34 CardID=CFM_620", "tag=CONTROLLER value=2",
                   "tag=ZONE value=SECRET", "tag=CARDTYPE value=SPELL",
                   "FULL_ENTITY - Creating ID=33 CardID=TLC_106", "tag=CONTROLLER value=1",
                   "tag=ZONE value=HAND", "tag=CARDTYPE value=MINION")
        self.power("BLOCK_START BlockType=PLAY Entity=[id=33 cardId=TLC_106 zone=HAND player=1]",
                   "TAG_CHANGE Entity=33 tag=ZONE value=PLAY",
                   "BLOCK_START BlockType=TRIGGER Entity=[id=34 cardId=CFM_620 zone=SECRET player=2]")
        before_transform = self.tracker.state_signature()
        self.power("CHANGE_ENTITY - Updating Entity=[id=33 zone=PLAY cardId=TLC_106 player=1] CardID=CS2_tk1",
                   "tag=EXHAUSTED value=0", "tag=NUM_TURNS_IN_PLAY value=0", "tag=ATK value=1", "tag=HEALTH value=1",
                   "BLOCK_END", "BLOCK_END")
        self.assertIsNone(self.tracker.options_id)
        self.assertEqual("CS2_tk1", self.board_card(33)["cardId"])
        self.assert_readiness(33, 0, False)
        without_options = self.tracker.state_signature()
        self.assertNotEqual(before_transform, without_options)

        self.options(4, (33, "REQ_NOT_MINION_JUST_PLAYED", ()))
        self.assert_readiness(33, 0, True)
        self.assertEqual(0, self.tracker.entities[33].itag("EXHAUSTED"))
        blocked = self.tracker.state_signature()
        self.assertNotEqual(without_options, blocked)
        attack = {"type": "MINION_ATTACK", "sourceEntityId": 33, "targetEntityId": 21}
        self.assertFalse(self.tracker.allows_advice(attack))

        self.power("TAG_CHANGE Entity=1 tag=TURN value=7", "TAG_CHANGE Entity=33 tag=NUM_TURNS_IN_PLAY value=1")
        self.options(5, (33, "NONE", (21,)))
        self.assert_readiness(33, 1, False)
        self.assertNotEqual(blocked, self.tracker.state_signature())
        self.assertTrue(self.tracker.allows_advice(attack))

    def test_board_transform_resets_omitted_age_and_preserves_explicit_age(self):
        for previous_type in ("MINION", ""):
            with self.subTest(previous_type=previous_type):
                self.tracker = make_tracker()
                self.minion(33, "CS2_tk1", CARDTYPE=previous_type, NUM_TURNS_IN_PLAY=3)
                before_transform = self.tracker.state_signature()
                self.power("CHANGE_ENTITY - Updating Entity=33 CardID=CS2_tk1",
                           "tag=CARDTYPE value=MINION", "tag=EXHAUSTED value=0", "tag=ATK value=1", "tag=HEALTH value=1")
                self.assert_readiness(33, 0, False)
                self.assertNotEqual(before_transform, self.tracker.state_signature())
                self.power("tag=NUM_TURNS_IN_PLAY value=3")
                self.assert_readiness(33, 3, False)
                if previous_type == "MINION":
                    self.assertEqual(before_transform, self.tracker.state_signature())
                    self.power("TAG_CHANGE Entity=33 tag=NUM_TURNS_IN_PLAY value=4")
                    self.assertEqual(before_transform, self.tracker.state_signature())

    def test_options_require_unanimous_error_and_only_affect_local_minions(self):
        self.minion(33, "CS2_tk1", NUM_TURNS_IN_PLAY=1)
        self.minion(34, "CS2_tk1", controller=2, NUM_TURNS_IN_PLAY=1)
        self.options(4, (33, "REQ_NOT_MINION_JUST_PLAYED", ()), (33, "NONE", (21,)),
                        (34, "REQ_NOT_MINION_JUST_PLAYED", ()))
        self.assert_readiness(33, 1, False)
        self.assert_readiness(34, 1, False, "enemyBoard")

    def test_exhausted_option_preserves_old_god_raw_activation_counting(self):
        self.minion(33, "CS2_tk1", NUM_TURNS_IN_PLAY=1, EXHAUSTED=0)
        self.minion(34, "BE_017", NUM_TURNS_IN_PLAY=2, EXHAUSTED=0, NUM_ATTACKS_THIS_TURN=1)
        self.options(4, (33, "REQ_NOT_EXHAUSTED_ACTIVATE", ()), (34, "REQ_NOT_EXHAUSTED_ACTIVATE", ()))
        self.assert_readiness(33, 1, True)
        self.assert_readiness(34, 2, True)
        old_god = self.board_card(34)
        self.assertEqual(0, old_god["attacksThisTurn"])
        self.assertEqual(1, old_god["oldGodActivationsThisTurn"])

    def test_rush_face_target_promotes_age_from_one_but_minion_only_rush_stays_fresh(self):
        self.minion(33, "EX1_021", RUSH=1, NUM_TURNS_IN_PLAY=1, EXHAUSTED=0)
        self.minion(34, "EX1_021", RUSH=1, ATTACKABLE_BY_RUSH=1, EXHAUSTED=0)
        self.minion(35, "CS2_tk1", controller=2)
        self.options(4, (33, "NONE", (35,)), (34, "NONE", (35,)))
        self.assert_readiness(33, 1, False)
        self.assert_readiness(34, 0, False)
        before_face_target = self.tracker.state_signature()
        self.options(5, (33, "NONE", (21, 35)), (34, "NONE", (35,)))
        self.assert_readiness(33, 2, False)
        self.assert_readiness(34, 0, False)
        self.assertNotEqual(before_face_target, self.tracker.state_signature())

    def test_granted_rush_with_live_minion_target_overrides_stale_exhaustion(self):
        self.minion(176, "BE_850t", JUST_PLAYED=1, EXHAUSTED=1)
        self.minion(18, "CATA_139", controller=2)
        self.power("TAG_CHANGE Entity=176 tag=RUSH value=1",
                   "TAG_CHANGE Entity=176 tag=ATTACKABLE_BY_RUSH value=1")
        self.assert_readiness(176, 0, True)
        self.options(52, (176, "NONE", (18,)))
        self.assert_readiness(176, 0, False)
        self.assertTrue(self.board_card(176)["rush"])
        # Only the current options can override the tag. Do not change the entity itself.
        self.options(53, (176, "REQ_NOT_EXHAUSTED_ACTIVATE", ()))
        self.assert_readiness(176, 0, True)

    def test_granted_rush_needs_a_valid_enemy_minion_and_unused_attack(self):
        self.minion(18, "CATA_139", controller=2)
        self.minion(33, "CS2_tk1")
        self.minion(176, "BE_850t", JUST_PLAYED=1, RUSH=1, EXHAUSTED=1, ATTACKABLE_BY_RUSH=1)
        for error, targets in (("NONE", ()), ("NONE", (21, 33)), ("REQ_ATTACKER_CAN_ATTACK", (18,))):
            with self.subTest(error=error, targets=targets):
                self.options(52, (176, error, targets))
                self.assert_readiness(176, 0, True)
        self.options(53, (176, "NONE", (18,)))
        for tag, value in (("FROZEN", 1), ("CANT_ATTACK", 1), ("NUM_ATTACKS_THIS_TURN", 1),
                           ("ACTIVATABLE_MINION", 1), ("DORMANT", 1), ("RUSH", 0)):
            with self.subTest(tag=tag):
                self.power(f"TAG_CHANGE Entity=176 tag={tag} value={value}")
                self.assert_readiness(176, 0, True)
                self.power(f"TAG_CHANGE Entity=176 tag={tag} value={1 - value}")

    def test_readiness_tag_changes_mark_state_dirty_and_invalidate_signature(self):
        self.minion(33, "CS2_tk1")
        self.assert_readiness(33, 1, False)
        for tag, value, age in (("JUST_PLAYED", 1, 0), ("JUST_PLAYED", 0, 1),
                                ("ATTACKABLE_BY_RUSH", 1, 0), ("NUM_TURNS_IN_PLAY", 1, 1)):
            with self.subTest(tag=tag, value=value):
                before = self.tracker.state_signature()
                self.tracker.dirty = False
                self.power(f"TAG_CHANGE Entity=33 tag={tag} value={value}")
                self.assertTrue(self.tracker.dirty)
                self.assert_readiness(33, age, False)
                self.assertNotEqual(before, self.tracker.state_signature())


class ClientConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.install = Path(tmp.name)
        self.cfg = self.install / "client.config"

    def test_creates_missing_config_from_power_log_path(self):
        session = self.install / "Logs" / "Hearthstone_2026_11_29_10_00_00"
        session.mkdir(parents=True)
        power_log = session / "Power.log"
        power_log.touch()

        self.assertEqual((self.cfg, True), ensure_client_config(logs_root=power_log))
        self.assertEqual(b"[Log]\nFileSizeLimit.Int=-1\n", self.cfg.read_bytes())

    def test_updates_only_log_limit_preserving_other_settings(self):
        before = (b"\xef\xbb\xbf[Graphics]\r\nFileSizeLimit.Int=42\r\n"
                  b"[lOg]\r\n# Keep this comment\r\nfilesizelimit.INT = 10\r\nOther=1\r\n")
        self.cfg.write_bytes(before)

        self.assertEqual((self.cfg, True), ensure_client_config(hs_install_dir=self.install))
        self.assertEqual(before.replace(b"filesizelimit.INT = 10", b"FileSizeLimit.Int=-1"),
                         self.cfg.read_bytes())

    def test_inserts_key_or_appends_section_when_missing(self):
        for before, after in (
            (b"[Log]\nOther=1\n", b"[Log]\nFileSizeLimit.Int=-1\nOther=1\n"),
            (b"[Other]\nKeep=1", b"[Other]\nKeep=1\n\n[Log]\nFileSizeLimit.Int=-1\n"),
        ):
            with self.subTest(before=before):
                self.cfg.write_bytes(before)
                self.assertEqual((self.cfg, True), ensure_client_config(hs_install_dir=self.install))
                self.assertEqual(after, self.cfg.read_bytes())

    def test_already_unlimited_leaves_file_untouched(self):
        before = b"[LOG]\nfilesizelimit.int = -1\n"
        self.cfg.write_bytes(before)
        with patch.object(Path, "open", autospec=True, side_effect=Path.open) as cfg_open:
            self.assertEqual((self.cfg, False), ensure_client_config(hs_install_dir=self.install))
        self.assertEqual(1, cfg_open.call_count)
        self.assertEqual(before, self.cfg.read_bytes())


if __name__ == "__main__":
    unittest.main()
