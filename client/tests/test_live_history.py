import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from client.power_log_parser import PowerLogTracker


class LiveHistoryTests(unittest.TestCase):
    def setUp(self):
        self.tracker = PowerLogTracker()
        self.power(
            "CREATE_GAME", "GameEntity EntityID=1", "tag=TURN value=0",
            "Player EntityID=2 PlayerID=1 GameAccountId=[hi=0 lo=1]",
            "tag=HERO_ENTITY value=11", "tag=RESOURCES value=5",
            "tag=CURRENT_PLAYER value=1",
            "Player EntityID=3 PlayerID=2 GameAccountId=[hi=0 lo=2]",
            "tag=HERO_ENTITY value=12", "tag=RESOURCES value=5",
        )
        self.entity(11, "HERO_07e", 1, "PLAY", "HERO", HEALTH=30)
        self.entity(12, "HERO_08a", 2, "PLAY", "HERO", HEALTH=30)

    def power(self, *bodies):
        for body in bodies:
            self.tracker.feed_line("D 00:00:00 GameState.DebugPrintPower() - " + body)

    def entity(self, eid, card, controller, zone, kind, **tags):
        self.power(f"FULL_ENTITY - Creating ID={eid} CardID={card}",
                   f"tag=CONTROLLER value={controller}", f"tag=ZONE value={zone}",
                   f"tag=CARDTYPE value={kind}",
                   *(f"tag={tag} value={val}" for tag, val in tags.items()))

    def start(self, block, src, target=0, keyword="0"):
        self.power(f"BLOCK_START BlockType={block} Entity={src} EffectCardId= "
                   f"EffectIndex=-1 Target={target} SubOption=-1 TriggerKeyword={keyword}")

    def turn(self, turn):
        self.power(f"TAG_CHANGE Entity=GameEntity tag=TURN value={turn}")

    @property
    def history(self):
        return self.tracker.history_events

    def begin_turn(self, turn, pid):
        self.power(f"TAG_CHANGE Entity={4 - pid} tag=CURRENT_PLAYER value=0",
                   f"TAG_CHANGE Entity={pid + 1} tag=CURRENT_PLAYER value=1")
        self.turn(turn)
        self.power("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION")

    def hidden_opponent_play(self, eid, card, kind, *effects):
        self.entity(eid, "", 2, "HAND", "INVALID")
        ref = f"[entityName=UNKNOWN ENTITY [cardType=INVALID] id={eid} zone=HAND zonePos=1 cardId= player=2]"
        self.start("PLAY", ref)
        zone = "GRAVEYARD" if kind == "SPELL" else "PLAY"
        self.power(f"SHOW_ENTITY - Updating Entity={ref} CardID={card}",
                   f"tag=CARDTYPE value={kind}", f"tag=ZONE value={zone}", "tag=HEALTH value=5")
        for effect in effects:
            effect()
        self.power("BLOCK_END")

    def test_chrono_lord_tracks_only_live_incarnations_from_last_opponent_turn(self):
        self.entity(19, "TIME_714", 1, "HAND", "MINION")
        self.begin_turn(2, 2)
        self.hidden_opponent_play(20, "BE_013", "MINION")
        self.begin_turn(3, 1)
        self.begin_turn(4, 2)

        def colossal_trigger():
            self.start("TRIGGER", 21)
            self.entity(22, "CATA_139t3", 2, "PLAY", "MINION")
            self.power("BLOCK_END")

        self.hidden_opponent_play(21, "CATA_139", "MINION", colossal_trigger)
        self.hidden_opponent_play(23, "CATA_584", "LOCATION")
        self.hidden_opponent_play(24, "CS2_029", "SPELL")
        self.hidden_opponent_play(25, "HERO_08a", "HERO")
        self.hidden_opponent_play(26, "CS2_182", "MINION")
        self.hidden_opponent_play(27, "CS2_231", "MINION")
        self.hidden_opponent_play(28, "CS2_168", "MINION")
        self.hidden_opponent_play(29, "CS2_172", "MINION")
        self.hidden_opponent_play(30, "CS2_171", "MINION", lambda: self.power(
            "TAG_CHANGE Entity=30 tag=ZONE value=HAND", "TAG_CHANGE Entity=30 tag=ZONE value=PLAY"))

        self.begin_turn(5, 1)
        self.power("TAG_CHANGE Entity=26 tag=ZONE value=HAND",
                   "TAG_CHANGE Entity=26 tag=ZONE value=PLAY",
                   "CHANGE_ENTITY - Updating Entity=27 CardID=CS2_tk1",
                   "tag=CARDTYPE value=MINION", "tag=HEALTH value=1",
                   "TAG_CHANGE Entity=29 tag=ZONE value=DECK",
                   "TAG_CHANGE Entity=29 tag=ZONE value=PLAY")

        def flags(pid):
            return {m["entityId"]: m["playedByOpponentLastTurn"] for m in self.tracker._build_board_dtos(pid)}

        self.assertEqual(flags(2), {20: False, 21: True, 22: False, 23: False,
                                    26: False, 27: False, 28: True, 29: False, 30: False})
        self.assertIsNone(self.tracker.entities[24].hand_play)
        self.assertIsNone(self.tracker.entities[25].hand_play)
        self.power("TAG_CHANGE Entity=28 tag=CONTROLLER value=1")
        self.assertEqual(flags(1), {28: True})
        self.assertNotIn(28, flags(2))

        signature = self.tracker.state_signature()
        self.assertIsNotNone(signature)
        self.power("TAG_CHANGE Entity=28 tag=ZONE value=GRAVEYARD",
                   "TAG_CHANGE Entity=28 tag=ZONE value=PLAY")
        self.assertEqual(flags(1), {28: False})
        self.assertNotEqual(signature, self.tracker.state_signature())

        self.begin_turn(6, 2)  # No hand plays on this turn.
        self.begin_turn(7, 1)
        self.assertFalse(any(flags(2).values()))

        self.power("CREATE_GAME")
        self.entity(21, "CATA_139", 2, "PLAY", "MINION")
        self.assertEqual(flags(2), {21: False})

    def test_be204_target_choice_preserves_enemy_entities_and_effect(self):
        self.tracker.local_player_id = 1
        self.tracker.player_names["me"] = 1
        self.power("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION")
        self.entity(10, "BE_204", 1, "PLAY", "MINION")
        for eid in range(52, 59):
            self.entity(eid, f"CATA_{eid}", 2, "PLAY", "MINION")
        self.tracker.feed_line(
            "GameState.DebugPrintEntityChoices() - id=14 Player=me TaskList= ChoiceType=GENERAL CountMin=1 CountMax=1"
        )
        self.tracker.feed_line(
            "GameState.DebugPrintEntityChoices() - Source=[entityName=x id=10 zone=PLAY zonePos=1 cardId=BE_204 player=1]"
        )
        self.tracker.feed_line(
            "GameState.SendChoices() - id=14 m_chosenEntities[0]=[entityName=x id=194 zone=SETASIDE zonePos=0 cardId=BE_013t3 player=1]"
        )
        self.tracker.feed_line(
            "GameState.DebugPrintEntityChoices() - id=15 Player=me TaskList= ChoiceType=TARGET CountMin=1 CountMax=1"
        )
        self.tracker.feed_line(
            "GameState.DebugPrintEntityChoices() - Source=[entityName=x id=10 zone=PLAY zonePos=1 cardId=BE_204 player=1]"
        )
        for index, eid in enumerate(range(52, 59)):
            self.tracker.feed_line(
                f"GameState.DebugPrintEntityChoices() - Entities[{index}]=[entityName=x id={eid} zone=PLAY zonePos={index + 1} cardId=CATA_{eid} player=2]"
            )
        req = self.tracker.advisor_request()
        self.assertEqual(req["choiceType"], "TARGET")
        self.assertEqual(req["choiceSource"], "BE_204")
        self.assertEqual(req["choiceEffect"], "BE_013t3")
        self.assertEqual([x["entityId"] for x in req["choiceOptions"]], list(range(52, 59)))

    def test_chrono_lord_expires_plays_when_opponent_takes_an_extra_turn(self):
        self.entity(19, "TIME_714", 1, "HAND", "MINION")
        self.begin_turn(2, 2)
        self.hidden_opponent_play(20, "CATA_139", "MINION")
        self.turn(3)
        self.power("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION")
        self.begin_turn(4, 1)
        self.assertFalse(self.tracker.build_advise_request()["enemyBoard"][0]["playedByOpponentLastTurn"])

    def test_snapshot_exports_public_hand_plays_from_both_seats(self):
        self.tracker.local_player_id = 1
        self.begin_turn(1, 1)
        self.entity(30, "CS2_024", 1, "HAND", "SPELL")
        self.start("PLAY", 30)
        self.power("TAG_CHANGE Entity=30 tag=ZONE value=GRAVEYARD", "BLOCK_END")
        self.entity(31, "CORE_CS2_042", 1, "HAND", "MINION")
        self.start("PLAY", 31)
        self.power("TAG_CHANGE Entity=31 tag=ZONE value=PLAY", "BLOCK_END")

        self.begin_turn(2, 2)
        self.hidden_opponent_play(40, "CS2_029", "SPELL")
        self.hidden_opponent_play(41, "CS2_182", "MINION", lambda: self.power(
            "TAG_CHANGE Entity=41 tag=ZONE value=GRAVEYARD"))
        self.hidden_opponent_play(42, "CS2_182", "MINION")
        self.hidden_opponent_play(43, "CATA_584", "LOCATION")
        self.hidden_opponent_play(44, "CS2_106", "WEAPON")
        self.hidden_opponent_play(45, "CS2_231", "MINION", lambda: self.power(
            "CHANGE_ENTITY - Updating Entity=45 CardID=CS2_tk1",
            "tag=CARDTYPE value=MINION"))
        self.entity(46, "CS2_034", 2, "PLAY", "HERO_POWER")
        self.entity(47, "SW_097", 2, "HAND", "SPELL", TRADEABLE=1)
        self.entity(48, "JAIL_435", 2, "HAND", "MINION", PREPARE=1)
        self.entity(49, "", 2, "HAND", "INVALID")
        for eid in (43, 46, 47, 48, 49):
            self.start("PLAY", eid)
            if eid == 47:
                self.power("TAG_CHANGE Entity=47 tag=ZONE value=DECK")
            elif eid == 48:
                self.power("TAG_CHANGE Entity=48 tag=IS_USING_PREPARE_OPTION value=1",
                           "TAG_CHANGE Entity=48 tag=IS_USING_PREPARE_OPTION value=0")
            self.power("BLOCK_END")
        self.start("TRIGGER", 42)
        self.entity(50, "CS2_tk1", 2, "PLAY", "MINION")
        self.start("PLAY", 50)
        self.power("BLOCK_END", "BLOCK_END")

        self.begin_turn(3, 1)
        req = self.tracker.build_advise_request()
        self.assertEqual(req["ownLastTurnPlayedCards"], ["CS2_024", "CORE_CS2_042"])
        self.assertEqual(req["ownPlayedCards"], ["CORE_CS2_042", "CS2_024"])
        self.assertEqual(req["opponentLastTurnOtherPlayedCards"],
                         ["CS2_029", "CS2_182", "CATA_584", "CS2_106", "CS2_231"])
        self.assertEqual([m["entityId"] for m in req["enemyBoard"] if m["playedByOpponentLastTurn"]], [42])
        signature = self.tracker.state_signature()
        for key in ((1, 1), (2, 2)):
            plays = self.tracker.played_cards_by_turn[key]
            play = plays.pop(0)
            self.assertNotEqual(self.tracker.state_signature(), signature)
            plays.insert(0, play)
        self.power("CREATE_GAME")
        self.assertEqual(self.tracker.played_cards_by_turn, {})

    def test_snapshot_carries_retail_spell_count_and_corrupted_readiness(self):
        self.tracker.local_player_id = 1
        self.begin_turn(1, 1)
        self.entity(30, "BE_EVENT_104", 1, "HAND", "MINION")
        player = self.tracker.players[1]
        self.power(f"TAG_CHANGE Entity={player} tag=1780 value=2",
                   "TAG_CHANGE Entity=30 tag=POWERED_UP value=1")
        req = self.tracker.build_advise_request()
        self.assertEqual(req["ownHero"]["spellsPlayedThisGame"], 2)
        self.assertTrue(req["ownHand"][0]["poweredUp"])

    def test_snapshot_history_uses_latest_begun_turns_during_extra_turns(self):
        self.tracker.local_player_id = 1
        self.begin_turn(1, 1)
        self.entity(30, "CS2_024", 1, "HAND", "SPELL")
        self.start("PLAY", 30)
        self.power("BLOCK_END")
        self.begin_turn(2, 2)
        self.hidden_opponent_play(40, "CS2_029", "SPELL")
        self.turn(3)  # Opponent takes an extra turn without changing CURRENT_PLAYER.
        self.power("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION")
        self.hidden_opponent_play(41, "CS2_023", "SPELL")
        self.begin_turn(4, 1)
        req = self.tracker.build_advise_request()
        self.assertEqual(req["ownLastTurnPlayedCards"], ["CS2_024"])
        self.assertEqual(req["opponentLastTurnOtherPlayedCards"], ["CS2_023"])

        self.entity(32, "CS2_022", 1, "HAND", "SPELL")
        self.start("PLAY", 32)
        self.power("BLOCK_END")
        self.turn(5)  # Our extra turn must use turn 4, not turn 3 or turn 1.
        self.power("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION")
        req = self.tracker.build_advise_request()
        self.assertEqual(req["ownLastTurnPlayedCards"], ["CS2_022"])
        self.assertEqual(req["opponentLastTurnOtherPlayedCards"], ["CS2_023"])

        self.turn(6)
        self.power("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION")
        self.assertEqual(self.tracker.build_advise_request()["ownLastTurnPlayedCards"], [])

    def test_state_signature_tracks_equipped_hammer_spell(self):
        self.turn(1)
        self.tracker.local_player_id = 1
        self.power("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION")
        self.entity(40, "CORE_CS2_108", 1, "SETASIDE", "SPELL")
        self.entity(41, "TLC_622", 1, "SETASIDE", "SPELL")
        self.entity(42, "BE_055t", 1, "PLAY", "WEAPON", ATK=3, DURABILITY=3,
                    TAG_SCRIPT_DATA_NUM_1=40)
        before = self.tracker.state_signature()
        self.assertIsNotNone(before)
        self.assertEqual("CORE_CS2_108", self.tracker.build_advise_request()["ownHero"]["weapon"]["storedSpellCardId"])

        self.power("TAG_CHANGE Entity=42 tag=ZONE value=GRAVEYARD")
        self.entity(43, "BE_055t", 1, "PLAY", "WEAPON", ATK=3, DURABILITY=3,
                    TAG_SCRIPT_DATA_NUM_1=41)
        self.assertEqual("TLC_622", self.tracker.build_advise_request()["ownHero"]["weapon"]["storedSpellCardId"])
        self.assertNotEqual(before, self.tracker.state_signature())

    def test_player_attached_event_enchantments_are_synced(self):
        self.entity(60, "CS2_182", 1, "HAND", "MINION")
        self.entity(61, "CS2_120", 1, "HAND", "MINION")
        self.entity(70, "BE_EVENT_108e", 1, "PLAY", "ENCHANTMENT", ATTACHED=2)
        self.entity(71, "BE_EVENT_103e", 1, "PLAY", "ENCHANTMENT", ATTACHED=2,
                    TAG_SCRIPT_DATA_NUM_1=60, TAG_SCRIPT_DATA_NUM_2=61)

        request = self.tracker.build_advise_request()
        self.assertEqual([
            {"entityId": 70, "cardId": "BE_EVENT_108e", "scriptData1": 0, "scriptData2": 0},
            {"entityId": 71, "cardId": "BE_EVENT_103e", "scriptData1": 60, "scriptData2": 61},
        ], request["ownActiveEnchantments"])
        self.power("TAG_CHANGE Entity=70 tag=ZONE value=GRAVEYARD")
        self.assertEqual(["BE_EVENT_103e"], [e["cardId"] for e in
                                              self.tracker.build_advise_request()["ownActiveEnchantments"]])

    def test_nested_actions_deltas_and_duplicate_task_list(self):
        self.entity(20, "TOY_COIN3", 1, "HAND", "SPELL")
        self.entity(21, "CS2_182", 1, "HAND", "MINION")
        self.turn(1)
        self.start("PLAY", "[entityName=River Crocolisk id=21 zone=HAND zonePos=2 cardId=CS2_182 player=1]", 12)
        self.power("TAG_CHANGE Entity=21 tag=ZONE value=PLAY",
                   "TAG_CHANGE Entity=2 tag=RESOURCES_USED value=4")
        self.start("TRIGGER", 21)
        self.start("POWER", 21)
        self.power("TAG_CHANGE Entity=12 tag=DAMAGE value=3",
                   "TAG_CHANGE Entity=11 tag=ARMOR value=2", "BLOCK_END", "BLOCK_END")
        self.assertEqual(self.history, [])
        self.power("BLOCK_END")
        self.tracker.feed_line("PowerTaskList.DebugPrintPower() - BLOCK_START BlockType=PLAY Entity=21")
        self.tracker.feed_line("PowerTaskList.DebugPrintPower() - BLOCK_END")
        self.start("PLAY", 20)
        self.power("TAG_CHANGE Entity=20 tag=ZONE value=GRAVEYARD",
                   "TAG_CHANGE Entity=2 tag=TEMP_RESOURCES value=1", "BLOCK_END")
        self.assertEqual(self.history, [
            dict(turn=1, turnStep=1, eventType=1, isOwn=True, sourceCardId="CS2_182",
                 targetCardId="HERO_08", targetSide=2, delta6=[.4, .2, -.3, .2, 0, -.2]),
            dict(turn=1, turnStep=2, eventType=1, isOwn=True, sourceCardId="GAME_005",
                 targetCardId="", targetSide=0, delta6=[-.1, 0, 0, 0, 0, -.2]),
        ])
        req = self.tracker.build_advise_request()
        self.assertEqual(req["matchId"], self.tracker.match_generation)
        self.assertEqual(req["ownCardsPlayedThisTurn"], 2)
        self.assertEqual(self.tracker.build_winrate_request()["historyEvents"], self.history)
        self.tracker.pending_choice = {"entities": [(20, "GAME_005")]}
        self.assertEqual(self.tracker.build_choice_request()["historyEvents"], self.history)

    def test_start_of_game_actions_and_late_secret_reveal(self):
        start_ref = "[entityName=UNKNOWN ENTITY [cardType=INVALID] id=25 zone=DECK zonePos=0 cardId=REV_018 player=2]"
        self.start("TRIGGER", start_ref, keyword="START_OF_GAME_KEYWORD")
        self.power("BLOCK_END")
        self.start("TRIGGER", start_ref, keyword="START_OF_GAME_KEYWORD")
        self.power("BLOCK_END")
        self.entity(27, "VAC_702", 1, "DECK", "MINION")
        self.start("TRIGGER", 27, keyword="START_OF_GAME_KEYWORD")
        self.power("BLOCK_END")
        self.entity(22, "CS2_182", 1, "HAND", "MINION")
        self.assertEqual([(e["turn"], e["turnStep"], e["eventType"], e["isOwn"], e["sourceCardId"])
                          for e in self.history],
                         [(0, 0, 12, False, "REV_018"), (0, 1, 12, True, "VAC_702")])
        self.entity(23, "HERO_07ebp", 1, "", "HERO_POWER")
        self.entity(24, "LOC_001", 1, "PLAY", "LOCATION")
        self.entity(26, "", 1, "", "MINION")
        god_ref = "[entityName=N'Zoth id=26 zone=PLAY zonePos=2 cardId=BE_017 player=1]"
        self.turn(1)
        for kind, src, target in [("PLAY", 23, 0), ("PLAY", 24, 0), ("PLAY", god_ref, 0),
                                   ("ATTACK", 26, 12), ("ATTACK", 11, 26), ("TRADE", 22, 0)]:
            self.start(kind, src, target)
            self.power("BLOCK_END")
        self.assertEqual([e["eventType"] for e in self.history], [12, 12, 4, 9, 7, 2, 3, 8])
        self.assertEqual(self.history[2]["sourceCardId"], "CS2_056")
        self.assertEqual(self.history[4]["sourceCardId"], "BE_017")
        self.assertEqual(self.history[5]["targetSide"], 2)
        self.assertEqual(self.tracker.own_cards_played_this_turn, 0)
        self.power("TAG_CHANGE Entity=3 tag=CURRENT_PLAYER value=1",
                   "TAG_CHANGE Entity=2 tag=CURRENT_PLAYER value=0")
        self.turn(2)
        self.assertEqual((self.history[-1]["eventType"], self.history[-1]["isOwn"]), (6, True))
        self.entity(30, "", 2, "HAND", "SPELL")
        self.start("PLAY", "[entityName=UNKNOWN ENTITY [cardType=INVALID] id=30 zone=HAND cardId= player=2]")
        self.power("SHOW_ENTITY - Updating Entity=30 CardID=EX1_287", "tag=SECRET value=1",
                   "TAG_CHANGE Entity=30 tag=ZONE value=SECRET", "BLOCK_END")
        self.assertEqual(self.history[-1]["sourceCardId"], "UNKNOWN_SECRET")
        self.entity(31, "", 2, "HAND", "MINION")
        self.start("PLAY", 31)
        self.power("SHOW_ENTITY - Updating Entity=31 CardID=CS2_182",
                   "TAG_CHANGE Entity=31 tag=ZONE value=PLAY", "BLOCK_END")
        self.assertEqual(self.history[-1]["sourceCardId"], "CS2_182")
        self.turn(3)
        self.assertEqual(self.history[-1], dict(turn=2, turnStep=3, eventType=6, isOwn=False, sourceCardId="",
                                               targetCardId="", targetSide=0, delta6=[0] * 6))
        self.power("TAG_CHANGE Entity=3 tag=CURRENT_PLAYER value=0",
                   "TAG_CHANGE Entity=2 tag=CURRENT_PLAYER value=1")
        self.start("PLAY", 22)
        generation = self.tracker.match_generation
        self.power("CREATE_GAME")
        self.assertEqual(self.tracker.match_generation, generation + 1)
        self.assertEqual(self.history, [])
        self.assertEqual(self.tracker.own_cards_played_this_turn, 0)
        self.assertEqual(self.tracker.event_turn, 0)
        self.assertEqual(self.tracker.event_turn_step, 0)
        self.assertEqual(self.tracker.start_of_game_seen, set())
        self.assertEqual(self.tracker.start_of_game_order, 0)
        self.assertIsNone(self.tracker.last_turn_player_id)
        self.assertIsNone(self.tracker._active_action_block)

    def test_tradeable_play_trade_and_overload_delta(self):
        for eid in range(40, 44):
            self.entity(eid, "SW_097", 1, "HAND", "SPELL", TRADEABLE=1)
        self.turn(1)
        self.start("PLAY", 40)
        self.power("TAG_CHANGE Entity=2 tag=OVERLOAD_LOCKED value=2",
                   "TAG_CHANGE Entity=2 tag=RESOURCES_USED value=1",
                   "TAG_CHANGE Entity=40 tag=ZONE value=GRAVEYARD",
                   "TAG_CHANGE Entity=40 tag=ZONE value=DECK", "BLOCK_END")
        self.start("PLAY", 41)
        self.power("TAG_CHANGE Entity=41 tag=ZONE value=DECK", "BLOCK_END")
        self.start("PLAY", 42, keyword="TRADE")
        self.power("BLOCK_END")
        self.start("TRADE", 43)
        self.power("BLOCK_END")
        self.assertEqual([e["eventType"] for e in self.history], [1, 8, 8, 8])
        self.assertEqual(self.history[0]["delta6"][0], .3)
        self.assertEqual(self.tracker.own_cards_played_this_turn, 1)

    def test_deck_actions_distinguish_prepare_trade_and_hidden_prepare(self):
        self.tracker.local_player_id = 1
        self.turn(1)
        self.entity(40, "JAIL_435", 1, "HAND", "MINION", PREPARE=1)
        self.entity(41, "SW_097", 1, "HAND", "SPELL", TRADEABLE=1)
        self.entity(42, "", 2, "HAND", "INVALID")

        self.start("DECK_ACTION", 40)
        self.power("TAG_CHANGE Entity=40 tag=IS_USING_PREPARE_OPTION value=1",
                   "TAG_CHANGE Entity=40 tag=PREPARE value=0",
                   "TAG_CHANGE Entity=40 tag=IS_USING_PREPARE_OPTION value=0", "BLOCK_END")
        self.start("DECK_ACTION", 41)
        self.power("TAG_CHANGE Entity=41 tag=IS_USING_TRADE_OPTION value=1",
                   "TAG_CHANGE Entity=41 tag=ZONE value=DECK", "BLOCK_END")
        self.start("DECK_ACTION", "[entityName=UNKNOWN ENTITY id=42 zone=HAND cardId= player=2]")
        self.start("TRIGGER", 42)
        self.power("TAG_CHANGE Entity=42 tag=PREPARE_REVEALED value=1",
                   "TAG_CHANGE Entity=42 tag=PREPARE_REVEALED value=0", "BLOCK_END", "BLOCK_END")

        self.assertEqual([(e["eventType"], e["isOwn"], e["sourceCardId"]) for e in self.history],
                         [(10, True, "JAIL_435"), (8, True, "SW_097"), (10, False, "")])
        self.assertEqual(self.tracker.own_cards_played_this_turn, 0)

    def test_deck_action_falls_back_to_attached_enchantment_or_zone_change(self):
        self.turn(1)
        self.entity(40, "CS2_182", 1, "HAND", "MINION")
        self.entity(41, "SW_097", 1, "HAND", "SPELL")
        self.start("DECK_ACTION", 40)
        self.entity(70, "JAIL_907e02", 1, "PLAY", "ENCHANTMENT", ATTACHED=40)
        self.power("BLOCK_END")
        self.start("DECK_ACTION", 41)
        self.power("TAG_CHANGE Entity=41 tag=ZONE value=DECK", "BLOCK_END")
        self.assertEqual([10, 8], [e["eventType"] for e in self.history])

    def test_refs_reveals_and_turn_inside_play(self):
        self.entity(20, "CS2_182", 1, "HAND", "MINION")
        self.turn(1)
        src = "[entityName=UNKNOWN ENTITY [cardType=INVALID] id=50 zone= zonePos=0 cardId=CS2_029 player=1]"
        dst = "[entityName=Unknown Minion id=51 zone=PLAY zonePos=1 cardId=CS2_231 player=2]"
        self.start("PLAY", src, dst)
        self.power("SHOW_ENTITY - Updating Entity=50 CardID=CS2_024",
                   "SHOW_ENTITY - Updating Entity=51 CardID=CS2_182",
                   "TAG_CHANGE Entity=3 tag=CURRENT_PLAYER value=1",
                   "TAG_CHANGE Entity=2 tag=CURRENT_PLAYER value=0")
        self.turn(2)
        self.power("BLOCK_END")
        self.start("PLAY", 20)
        self.power("BLOCK_END")
        self.assertEqual([(e["turn"], e["turnStep"], e["eventType"]) for e in self.history],
                         [(1, 1, 1), (1, 2, 6), (2, 1, 1)])
        event = self.history[0]
        self.assertTrue(event["isOwn"])
        self.assertEqual((event["sourceCardId"], event["targetCardId"], event["targetSide"]),
                         ("CS2_024", "CS2_182", 4))
        self.assertEqual(self.tracker.own_cards_played_this_turn, 1)

    def test_attack_requires_minion_or_hero_but_still_updates_last_attack(self):
        self.entity(20, "CS2_182", 1, "HAND", "MINION")
        self.entity(44, "CS2_106", 1, "PLAY", "WEAPON")
        self.tracker.entities[11].tags.pop("CARDTYPE")
        self.tracker.entities[12].tags.pop("CARDTYPE")
        self.turn(1)
        self.start("ATTACK", 44, 12)
        self.power("BLOCK_END")
        self.assertEqual(self.tracker.last_attack, (self.tracker.input_serial, 44, 12))
        self.assertEqual(self.history, [])
        self.start("ATTACK", 11, 12)
        self.power("BLOCK_END")
        self.assertEqual(self.history[0]["eventType"], 3)
        self.assertEqual(self.history[0]["sourceCardId"], "HERO_07")
        self.assertEqual(self.history[0]["targetSide"], 2)

    def test_snapshot_extracts_dormant_timer_from_attached_condition(self):
        self.entity(80, "CORE_UNG_809", 2, "PLAY", "MINION", ZONE_POSITION=1,
                    ATK=1, HEALTH=2, DORMANT=1)
        self.entity(81, "JAIL_850e2", 2, "PLAY", "ENCHANTMENT", ATTACHED=80,
                    TAG_SCRIPT_DATA_NUM_1=1)
        self.entity(82, "JAIL_850e", 2, "PLAY", "ENCHANTMENT", ATTACHED=80,
                    TAG_SCRIPT_DATA_NUM_1=1)
        board = self.tracker.build_advise_request()["enemyBoard"]
        fire_fly = next(card for card in board if card["entityId"] == 80)
        self.assertEqual(["JAIL_850e2", "JAIL_850e"], fire_fly["enchantments"])
        self.assertEqual(1, fire_fly["dormant"])
        self.assertEqual(1, fire_fly["dormantTurns"])

    def test_dormant_crow_awakens_with_condition_still_attached(self):
        self.entity(80, "EDR_840t1", 2, "PLAY", "MINION", ATK=3, HEALTH=3, DORMANT=1)
        self.entity(81, "EDR_840t1e1", 2, "PLAY", "ENCHANTMENT", ATTACHED=80,
                    DORMANT_AWAKEN_CONDITION_ENCHANT=1, SCORE_VALUE_1=1)
        crow = self.tracker.build_advise_request()["enemyBoard"][0]
        self.assertEqual((1, 1), (crow["dormant"], crow["dormantTurns"]))
        self.power("TAG_CHANGE Entity=81 tag=SCORE_VALUE_2 value=1",
                   "TAG_CHANGE Entity=80 tag=DORMANT value=0")
        crow = self.tracker.build_advise_request()["enemyBoard"][0]
        self.assertEqual((0, 0), (crow["dormant"], crow["dormantTurns"]))

    def test_dormant_countdown_invalidates_both_board_signatures(self):
        self.tracker.local_player_id = 1
        self.begin_turn(5, 1)
        for pid, side, card, enchant, turns, condition, total, elapsed in (
            (1, "ownBoard", "EDR_840t", "EDR_840t1e", 2,
             "DORMANT_AWAKEN_CONDITION_ENCHANT", "SCORE_VALUE_1", "SCORE_VALUE_2"),
            (2, "enemyBoard", "EDR_840t2", "EDR_840t2e1", 3, "1512", "451", "452"),
        ):
            with self.subTest(card=card):
                mid = 80 + pid * 2
                self.entity(mid, card, pid, "PLAY", "MINION", ZONE_POSITION=1,
                            ATK=2, HEALTH=2, DORMANT=1)
                self.entity(mid + 1, enchant, pid, "PLAY", "ENCHANTMENT", ATTACHED=mid,
                            **{condition: 1, total: turns})
                snapshot = self.tracker.build_advise_request()
                minion = snapshot[side][0]
                self.assertEqual(turns, minion["dormantTurns"])
                # The DTO can also project the timer into dormant. Isolate the timer field.
                with patch.object(self.tracker, "build_advise_request", return_value=snapshot):
                    before = self.tracker.state_signature()
                    minion["dormantTurns"] -= 1
                    self.assertNotEqual(before, self.tracker.state_signature())
                self.tracker.dirty = False
                self.power(f"TAG_CHANGE Entity={mid + 1} tag={elapsed} value=1")
                self.assertTrue(self.tracker.dirty)
                self.assertNotEqual(before, self.tracker.state_signature())
                self.assertEqual(turns - 1, self.tracker.build_advise_request()[side][0]["dormantTurns"])
                self.power(f"TAG_CHANGE Entity={mid + 1} tag={elapsed} value={turns}",
                           f"TAG_CHANGE Entity={mid} tag=DORMANT value=0")
                awake = self.tracker.build_advise_request()[side][0]
                self.assertEqual((0, 0), (awake["dormant"], awake["dormantTurns"]))

    def test_dormant_timer_tag_changes_mark_state_dirty(self):
        self.entity(81, "EDR_840t1e", 1, "PLAY", "ENCHANTMENT", ATTACHED=80)
        for tag in ("SCORE_VALUE_1", "SCORE_VALUE_2", "451", "452",
                    "DORMANT_AWAKEN_CONDITION_ENCHANT", "1512"):
            with self.subTest(tag=tag):
                self.tracker.dirty = False
                self.power(f"TAG_CHANGE Entity=81 tag={tag} value=1")
                self.assertTrue(self.tracker.dirty)

    def test_legacy_dormant_timer_fallback_and_completed_score(self):
        self.entity(80, "CS2_182", 2, "PLAY", "MINION", HEALTH=5, DORMANT=1)
        self.entity(81, "JAIL_997e3", 2, "PLAY", "ENCHANTMENT", ATTACHED=80,
                    TAG_SCRIPT_DATA_NUM_1=2)
        self.assertEqual(2, self.tracker.build_advise_request()["enemyBoard"][0]["dormantTurns"])
        self.power("TAG_CHANGE Entity=81 tag=SCORE_VALUE_1 value=2",
                   "TAG_CHANGE Entity=81 tag=SCORE_VALUE_2 value=3")
        self.assertEqual(0, self.tracker.build_advise_request()["enemyBoard"][0]["dormantTurns"])

    def test_untimed_dormant_condition_does_not_imply_one_turn(self):
        self.entity(80, "EDR_469", 2, "PLAY", "MINION", HEALTH=3, DORMANT=1)
        self.entity(81, "EDR_469e", 2, "PLAY", "ENCHANTMENT", ATTACHED=80,
                    DORMANT_AWAKEN_CONDITION_ENCHANT=1)
        minion = self.tracker.build_advise_request()["enemyBoard"][0]
        self.assertEqual((1, 0), (minion["dormant"], minion["dormantTurns"]))

    def test_slime_em_tracks_captured_minions_and_excludes_deathrattle_or_dormant(self):
        self.tracker.local_player_id = 1
        self.begin_turn(5, 1)
        self.entity(21, "CS2_182", 1, "PLAY", "MINION", ZONE_POSITION=2, ATK=4, HEALTH=5)
        self.entity(22, "FP1_002", 1, "PLAY", "MINION", ZONE_POSITION=1, ATK=1, HEALTH=2)
        self.entity(23, "EDR_840t1", 1, "PLAY", "MINION", ZONE_POSITION=3, ATK=3, HEALTH=3, DORMANT=1)
        self.entity(24, "FIR_907", 1, "PLAY", "LOCATION", ZONE_POSITION=4, HEALTH=3)
        self.entity(25, "CS2_231", 2, "PLAY", "MINION", ZONE_POSITION=1, ATK=1, HEALTH=1)

        self.begin_turn(6, 2)

        def resolve_slime_em():
            ref = "[entityName=UNKNOWN ENTITY [cardType=INVALID] id=60 zone=HAND zonePos=1 cardId= player=2]"
            self.start("POWER", ref)
            self.entity(90, "CAP_805t", 1, "HAND", "SPELL", COST=3)
            self.entity(91, "", 2, "HAND", "INVALID")
            self.power("BLOCK_END")
            self.start("DEATHS", "GameEntity")
            self.power("TAG_CHANGE Entity=21 tag=ZONE value=GRAVEYARD",
                       "TAG_CHANGE Entity=22 tag=ZONE value=GRAVEYARD",
                       "TAG_CHANGE Entity=25 tag=ZONE value=GRAVEYARD")
            self.start("TRIGGER", 22)
            self.entity(92, "FP1_002t", 1, "PLAY", "MINION", ZONE_POSITION=1, ATK=1, HEALTH=1)
            self.power("BLOCK_END", "BLOCK_END")

        self.hidden_opponent_play(60, "CAP_805", "SPELL", resolve_slime_em)
        self.begin_turn(7, 1)

        req = self.tracker.build_advise_request()
        ectoplasm = next(c for c in req["ownHand"] if c["entityId"] == 90)
        self.assertEqual(["FP1_002", "CS2_182"], ectoplasm["capturedCardIds"])
        sig_before = self.tracker.state_signature()

        # Second Slime 'Em captures only the Deathrattle token without overwriting the first spell.
        self.begin_turn(8, 2)

        def resolve_second_slime_em():
            ref = "[entityName=UNKNOWN ENTITY [cardType=INVALID] id=61 zone=HAND zonePos=1 cardId= player=2]"
            self.start("POWER", ref)
            self.power("TAG_CHANGE Entity=92 tag=TO_BE_DESTROYED value=1")
            self.entity(93, "CAP_805t", 1, "HAND", "SPELL", COST=3)
            self.power("BLOCK_END")

        self.hidden_opponent_play(61, "CAP_805", "SPELL", resolve_second_slime_em)
        self.begin_turn(9, 1)

        hand_by_id = {c["entityId"]: c["capturedCardIds"] for c in self.tracker.build_advise_request()["ownHand"]}
        self.assertEqual(["FP1_002", "CS2_182"], hand_by_id[90])
        self.assertEqual(["FP1_002t"], hand_by_id[93])
        self.assertNotEqual(sig_before, self.tracker.state_signature())

        # Playing/transforming clears tracked capture metadata cleanly.
        self.power("TAG_CHANGE Entity=90 tag=ZONE value=GRAVEYARD",
                   "CHANGE_ENTITY - Updating Entity=93 CardID=CS2_029",
                   "tag=CARDTYPE value=SPELL")
        self.assertNotIn(90, self.tracker.captured_cards)
        self.assertNotIn(93, self.tracker.captured_cards)

    def test_slime_em_attached_enchantment_fallback_ignores_numeric_count(self):
        self.tracker.local_player_id = 1
        self.begin_turn(7, 1)
        self.entity(4, "CS2_120", 1, "DECK", "MINION")
        self.entity(30, "CS2_182", 1, "GRAVEYARD", "MINION")
        self.entity(95, "CAP_805t", 1, "HAND", "SPELL", COST=3)
        # Numeric count must not accidentally look up entity ID 4.
        self.entity(96, "CAP_805e", 1, "PLAY", "ENCHANTMENT", ATTACHED=95, TAG_SCRIPT_DATA_NUM_1=4)
        self.assertEqual([], self.tracker.build_advise_request()["ownHand"][0]["capturedCardIds"])

        # Explicit entity reference on CAP_805e populates capturedCardIds (e.g. mid-game attach).
        self.entity(97, "CAP_805e", 1, "PLAY", "ENCHANTMENT", ATTACHED=95, TAG_SCRIPT_DATA_ENT_1=30)
        self.assertEqual(["CS2_182"], self.tracker.build_advise_request()["ownHand"][0]["capturedCardIds"])
