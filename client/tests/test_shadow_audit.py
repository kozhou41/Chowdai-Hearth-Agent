import copy
import gzip
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import live_shadow_audit as audit


def unit(eid, card="BE_014"):
    return dict(entityId=eid, cardId=card, attack=2, health=3, damage=0, taunt=False,
                divineShield=False, reborn=False, frozen=False, stealth=False, dormant=0, silenced=False)


def request():
    hero = dict(baseHealth=30, damage=0, armor=0, attack=0, baseMana=5, tempMana=0,
                usedMana=0, overloadLocked=0, corpses=0, fatigue=0)
    return dict(ownHero=dict(hero, entityId=11), enemyHero=dict(hero, entityId=12),
                ownHand=[], enemyHandCount=0, ownBoard=[unit(4), unit(5, "BE_204")],
                enemyBoard=[unit(7, "CS2_182")], ownCthunUsedAbilities=[], ownCthunDiscount=0)


def answer(req):
    state = audit.real_state(req)
    return dict(state, initial=copy.deepcopy(state), legalFound=True, legalCount=4,
                usedFallback=False, awaitingChoice=False, ok=True, warnings=[])


class DiffTests(unittest.TestCase):
    def setUp(self):
        self.req = request()
        self.real = audit.real_state(self.req)
        self.sim = answer(self.req)
        self.step = dict(kind="cthun_ability", before=self.req, sourceCardId="BE_014",
                         sourceEntityId=4, targetEntityId=7, chosenCardId="BE_013t2")

    def issues(self):
        return audit.diff(self.step, self.sim, self.real)

    def test_be_014_self_buff_even_with_equal_totals(self):
        for state, index in ((self.real, 1), (self.sim, 0)):
            state["ownBoard"][index]["atk"] += 2
            state["ownBoard"][index]["hp"] += 2
        category, detail = self.issues()[0]
        self.assertEqual(category, "CTHUN_BUFF_COUNT_OR_STATS_DIFF")
        self.assertIn("source buffed", detail)
        self.assertNotIn("total", detail)

    def test_random_other_recipient_is_not_a_diff(self):
        self.req["ownBoard"].append(unit(6))
        self.real, self.sim = audit.real_state(self.req), answer(self.req)
        self.real["ownBoard"][1]["atk"] += 2
        self.sim["ownBoard"][2]["atk"] += 2
        self.assertEqual(self.issues(), [])
        self.sim["ownBoard"][2]["hp"] += 2
        self.assertIn("total hp", self.issues()[0][1])

    def test_be_771_generic_fallback_even_if_stats_match(self):
        self.step.update(kind="target_choice", sourceCardId="BE_771")
        self.sim["usedFallback"] = True
        category, detail = self.issues()[0]
        self.assertEqual(category, "TARGET_CHOICE_DIFF")
        self.assertIn("usedFallback=True", detail)

    def test_legality_precedes_interactive_exclusion(self):
        self.step.update(kind="play_card", hadMidBlockChoice=True)
        self.sim["legalFound"] = False
        self.assertEqual(self.issues()[0][0], "LEGALITY_MISMATCH")
        self.sim["ok"] = False
        self.assertEqual(self.issues()[0][0], "SIM_EXCEPTION")

    def test_missiles_count_shield_armor_and_capped_death(self):
        self.req["enemyBoard"][0]["divineShield"] = True
        self.req["enemyHero"]["armor"] = 2
        self.sim, self.real = answer(self.req), audit.real_state(self.req)
        self.step["chosenCardId"] = "BE_013t1"
        self.real["enemyBoard"].clear()
        self.real["enemyHero"]["armor"] = 0
        self.sim["enemyHero"].update(armor=0, hp=26)
        self.assertEqual(self.issues(), [])
        self.sim["ownCthunProgress"] = {"mask": 1, "count": 1}
        self.assertEqual(self.issues()[0][0], "CTHUN_MISSILE_TOTAL_DMG_DIFF")

    def test_target_shield_and_summon_stats(self):
        self.step.update(kind="target_choice")
        self.sim["enemyBoard"][0]["divineShield"] = True
        self.assertEqual(self.issues()[0][0], "TARGET_CHOICE_DIFF")
        self.step.update(kind="cthun_ability", chosenCardId="BE_013t4", targetEntityId=0)
        self.sim["ownBoard"].append(dict(self.real["ownBoard"][0], liveId=0, cardId="BE_013t5"))
        self.assertEqual(self.issues()[0][0], "CTHUN_GLARE_OR_SUMMON_DIFF")

    def test_attack_death_reborn_and_secret(self):
        self.step.update(kind="minion_attack")
        self.sim["ownBoard"].pop(0)
        self.assertEqual(self.issues()[0][0], "ATTACK_DIFF")
        self.req["enemySecretCount"] = 1
        self.assertEqual(self.issues(), [])
        self.req["enemySecretCount"] = 0
        self.real["ownBoard"].pop(0)
        self.assertEqual(self.issues(), [])
        self.sim["enemyBoard"][0]["reborn"] = True
        self.assertEqual(self.issues()[0][0], "ATTACK_DIFF")

    def test_snapshot_drift_is_not_an_action_delta(self):
        self.step.update(kind="hero_power")
        self.sim["initial"]["ownHero"]["manaAvail"] += 1
        self.sim["ownHero"]["manaAvail"] += 1
        self.assertEqual(self.issues(), [])
        self.step.update(kind="snapshot_only")
        self.assertEqual(self.issues()[0][0], "SNAPSHOT_DIFF")
        self.step.update(kind="hero_power")
        self.real["ownCthunDiscount"] += 1
        self.assertEqual(self.issues()[0][0], "HERO_POWER_OR_PLAY_DIFF")

    def test_board_snapshot_groups_missing_minion_by_retail_card(self):
        self.sim["ownBoard"].pop(0)
        self.sim["enemyBoard"][0]["taunt"] = True
        issues = list(audit.snapshot_board_diffs(self.real, self.sim))
        self.assertEqual([card for card, _ in issues], ["BE_014", "CS2_182"])
        self.assertIn("missing", issues[0][1])
        self.assertIn("taunt", issues[1][1])

    def test_secret_trigger_and_random_choice_skip_state_not_legality(self):
        self.step.update(kind="play_card")
        self.sim["ownBoard"].clear()
        for key in ("secretTrigger", "randomTrigger", "hadMidBlockChoice"):
            self.step[key] = True
            self.assertEqual(self.issues(), [])
            self.step[key] = False
        self.assertEqual(self.issues()[0][0], "HERO_POWER_OR_PLAY_DIFF")


def power(body):
    return "D 00:00:00 GameState.DebugPrintPower() - " + body


def game():
    return list(map(power, ["CREATE_GAME", "GameEntity EntityID=1", "tag=TURN value=3",
        "Player EntityID=2 PlayerID=1 GameAccountId=[hi=0 lo=1]", "tag=HERO_ENTITY value=11",
        "Player EntityID=3 PlayerID=2 GameAccountId=[hi=0 lo=2]", "tag=HERO_ENTITY value=12",
        "FULL_ENTITY - Creating ID=11 CardID=HERO_10", "tag=CARDTYPE value=HERO",
        "tag=CONTROLLER value=1", "tag=ZONE value=PLAY", "tag=HEALTH value=30",
        "FULL_ENTITY - Creating ID=12 CardID=HERO_08", "tag=CARDTYPE value=HERO",
        "tag=CONTROLLER value=2", "tag=ZONE value=PLAY", "tag=HEALTH value=30",
        "FULL_ENTITY - Creating ID=4 CardID=BE_014", "tag=CONTROLLER value=1",
        "tag=CARDTYPE value=MINION", "tag=HEALTH value=2", "tag=ZONE value=PLAY"]))


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def simulate(step):
            self.calls.append(step)
            return answer(step["before"])

        self.audit = audit.Audit(simulate)
        self.replay = audit.Replay("example.log", self.audit)
        self.lines(game())
        tracker = self.replay.tracker
        tracker.local_player_id = 1
        tracker.player_names["Alice"] = 1

    def lines(self, lines):
        for i, line in enumerate(lines, 1):
            self.replay.feed(line, i)

    def test_nested_power_not_action_and_deaths_settle(self):
        self.lines(map(power, [
            "BLOCK_START BlockType=ATTACK Entity=4 EffectCardId= EffectIndex=-1 Target=12 SubOption=-1",
            "BLOCK_START BlockType=POWER Entity=4 EffectCardId= EffectIndex=-1 Target=0 SubOption=-1",
            "BLOCK_END", "BLOCK_END", "BLOCK_START BlockType=DEATHS Entity=GameEntity",
            "TAG_CHANGE Entity=4 tag=ZONE value=GRAVEYARD", "BLOCK_END",
            "TAG_CHANGE Entity=GameEntity tag=TURN value=4"]))
        self.assertEqual([s["kind"] for s in self.calls], ["minion_attack"])
        self.assertEqual(len(self.calls[0]["before"]["ownBoard"]), 1)
        self.assertIn("dead", self.audit.findings[0]["detail"])

    def test_old_god_reordered_suboption(self):
        self.lines(map(power, ["FULL_ENTITY - Creating ID=6 CardID=BE_013", "tag=CARDTYPE value=MINION",
                               "tag=CONTROLLER value=1", "tag=ZONE value=PLAY", "tag=HEALTH value=10"]))
        self.replay.tracker.sub_options[6] = {2: ("BE_013t4", "NONE", set())}
        self.lines(["GameState.SendOption() - selectedOption=1 selectedSubOption=2 selectedTarget=0 selectedPosition=0",
                    power("BLOCK_START BlockType=PLAY Entity=6 EffectCardId= EffectIndex=0 Target=0 SubOption=3"),
                    power("BLOCK_END")])
        self.replay.finish()
        self.assertEqual(self.calls[0]["kind"], "activate_old_god")
        self.assertEqual(self.calls[0]["chosenCardId"], "BE_013t4")
        self.assertEqual(self.calls[0]["chooseOne"], 3)

    def test_chosen_duplicate_and_linked_glare(self):
        def choose(number, kind, eid, card):
            ref = f"[entityName=Test id={eid} zone=PLAY zonePos=1 cardId={card} player=1]"
            prompt = "GameState.DebugPrintEntityChoices() - "
            self.lines([prompt + f"id={number} Player=Alice ChoiceType={kind} CountMin=1 CountMax=1",
                        prompt + "Source=[entityName=Test id=4 zone=PLAY zonePos=1 cardId=BE_014 player=1]",
                        prompt + "Entities[0]=" + ref,
                        f"GameState.SendChoices() - id={number} ChoiceType={kind}",
                        "GameState.SendChoices() - m_chosenEntities[0]=" + ref,
                        f"GameState.DebugPrintEntitiesChosen() - id={number} Player=Alice EntitiesCount=1",
                        "GameState.DebugPrintEntitiesChosen() - Entities[0]=" + ref])
        choose(4, "GENERAL", 20, "BE_013t3")
        choose(5, "TARGET", 12, "HERO_08")
        self.replay.finish()
        self.assertEqual([s["kind"] for s in self.calls], ["cthun_ability", "target_choice"])
        self.assertEqual([s["targetEntityId"] for s in self.calls], [12, 12])
        self.assertEqual(self.calls[0]["sourceEntityId"], 4)

    def test_hero_enchantment_coverage(self):
        self.lines(map(power, ["FULL_ENTITY - Creating ID=55 CardID=TIME_618e",
            "tag=CARDTYPE value=ENCHANTMENT", "tag=CONTROLLER value=1",
            "tag=ATTACHED value=11", "tag=ZONE value=PLAY"]))
        self.replay.snapshot()
        self.assertEqual(self.audit.enchantments, {"own.hero:TIME_618e": 1})

    def test_gzip_and_global_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with gzip.open(folder / "a.log.gz", "wt") as stream:
                stream.write("\n".join(game() + game()) + "\n")
            (folder / "b.log").write_text("\n".join(game()), encoding="utf-8")
            report = audit.audit_logs(audit.paths([folder]), self.audit.run, 2)
            self.assertEqual(report["matches"], 2)


if __name__ == "__main__":
    unittest.main()
