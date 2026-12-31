"""Differential replay of retail Power.log decisions against the live advisor."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

if __package__:
    from . import power_log_parser as log
else:
    import power_log_parser as log


ACTIONS = {1: "play_card", 2: "minion_attack", 3: "hero_attack", 4: "hero_power",
           7: "activate_old_god", 9: "activate_location"}
ATTACKS = {"minion_attack", "hero_attack"}
GLARE = {"BE_013t3", "BE_013t6"}
SIDES = ("own", "enemy")
SEND = re.compile(r"GameState\.SendOption\(\).*?selectedSubOption=(-?\d+).*?selectedTarget=(\d+).*?selectedPosition=(-?\d+)")
PICK = re.compile(r"(?:SendChoices|DebugPrintEntitiesChosen|DebugPrintSendChoices)\(\).*?(?:Entities|m_chosenEntities)\[\d+\]=(.*)")
TURN = re.compile(r"\btag=TURN value=\d+")
RANDOM = re.compile(r"\b(?:RANDOM|RANDOM_TARGET|RANDOM_TRIGGER|SHUFFLE)\b")


@contextmanager
def simulator(dll):
    local = Path.home() / ".dotnet" / ("dotnet.exe" if os.name == "nt" else "dotnet")
    host = str(local) if local.exists() else shutil.which("dotnet")
    if not host or not dll.is_file():
        raise FileNotFoundError(f"Check dotnet and --dll: {dll}")
    with subprocess.Popen([host, str(dll.resolve()), "live-shadow-audit"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, encoding="utf-8") as proc:
        serial = 0

        def run(request):
            nonlocal serial
            serial += 1
            proc.stdin.write(json.dumps(dict(request, id=serial), ensure_ascii=False) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"Shadow process exited on request {serial}: {proc.poll()}")
            result = json.loads(line)
            if result.get("id") != serial:
                raise RuntimeError(f"Unexpected reply to request {serial}: {line[:200]}")
            return result

        yield run


def real_state(req):
    """Normalize live DTOs. HEALTH is maximum health, not remaining health."""
    state = {}
    for side in SIDES:
        h = req[side + "Hero"]
        hp = h["baseHealth"] - h["damage"]
        state[side + "Hero"] = dict(hp=hp, maxHp=h["baseHealth"], armor=h["armor"],
            atk=h["attack"], manaAvail=h["baseMana"] + h["tempMana"] - h["usedMana"] - h["overloadLocked"],
            corpses=h["corpses"], fatigue=h["fatigue"], dead=hp <= 0)
        state[side + "Board"] = [
            dict(liveId=m["entityId"], cardId=m["cardId"], atk=m["attack"],
                 hp=m["health"] - m["damage"], maxHp=m["health"], damage=m["damage"],
                 dormant=m.get("dormantTurns") or m["dormant"],
                 **{k: m[k] for k in ("taunt", "divineShield", "reborn", "frozen", "stealth", "silenced")})
            for m in req[side + "Board"]]
    mask = 0
    for card in req["ownCthunUsedAbilities"]:
        if card in log.CTHUN_ABILITIES:
            mask |= 1 << (2 if card in GLARE else int(card[-1]) - 1)
    state.update(ownHandCount=len(req["ownHand"]), enemyHandCount=req["enemyHandCount"],
                 ownCthunProgress={"mask": mask, "count": bin(mask).count("1")},
                 ownCthunDiscount=req["ownCthunDiscount"])
    return state


def board(state, side):
    return {m["liveId"]: m for m in state[side + "Board"] if m["liveId"]}


def missiles(before, after):
    """Count effective hits, capping lethal hits and including absorbed shields."""
    hero, end = before["enemyHero"], after["enemyHero"]
    total = max(0, hero["hp"] + hero["armor"] - max(0, end["hp"] + end["armor"]))
    survivors = board(after, "enemy")
    for m in before["enemyBoard"]:
        other = survivors.get(m["liveId"], {})
        if m["dormant"]:
            continue
        total += max(0, m["hp"] - max(0, other.get("hp", 0)))
        total += int(m["divineShield"] and not other.get("divineShield"))
    return total


def exclusion(step, sim):
    # An interactive or hidden outcome can still be checked for legality.
    if not sim.get("ok") or not sim["legalFound"] or sim["usedFallback"]:
        return None
    if step.get("hadMidBlockChoice") or sim.get("awaitingChoice"):
        return "interactive"
    if step.get("randomTrigger"):
        return "random"
    if step.get("secretTrigger") or (step["kind"] in ATTACKS and step["before"].get("enemySecretCount")):
        return "secret"
    return None


def diff(step, sim, after):
    """Return (category, detail) pairs. Compare action deltas from each side's own baseline."""
    kind = step["kind"]
    if not sim.get("ok"):
        if kind == "target_choice" and sim.get("usedFallback"):
            return [("SIM_EXCEPTION", sim.get("error") or "ok=false"),
                    ("TARGET_CHOICE_DIFF", "usedFallback=True")]
        return [("SIM_EXCEPTION", sim.get("error") or "ok=false")]
    if kind in ACTIONS.values() and not sim["legalFound"]:
        return [("LEGALITY_MISMATCH", f'{kind} {step["sourceEntityId"]}->{step["targetEntityId"]}, '
                                      f'{sim["legalCount"]} legal options')]
    if kind == "target_choice" and sim["usedFallback"]:
        return [("TARGET_CHOICE_DIFF", "usedFallback=True (generic +2/+2 or deal 3)")]
    if exclusion(step, sim):
        return []

    before = real_state(step["before"])
    initial = sim["initial"]
    changes = []

    def check(label, get, delta=False):
        actual, predicted = get(after), get(sim)
        if delta:
            actual -= get(before)
            predicted -= get(initial)
        if isinstance(actual, dict) and isinstance(predicted, dict):
            for key, value in actual.items():
                if value != predicted.get(key):
                    changes.append(f"{label}.{key}: real={value} sim={predicted.get(key)}")
        elif actual != predicted:
            changes.append(f"{label}: real={actual} sim={predicted}")

    def heroes():
        for side in SIDES:
            for field in ("hp", "armor"):
                check(side + "." + field, lambda s: s[side + "Hero"][field], True)

    def combatant(eid):
        for side in SIDES:
            original = board(before, side).get(eid)
            if not original:
                continue

            def status(s):
                m = board(s, side).get(eid)
                if m and m["hp"] > 0:
                    return ("alive", m["hp"], m["damage"], m["divineShield"], m["reborn"])
                # Reborn creates a new entity; do not confuse it with an existing duplicate.
                replacements = [(n["hp"], n["divineShield"], n["reborn"]) for n in s[side + "Board"]
                                if n["cardId"] == original["cardId"] and n["liveId"] not in board(before, side)]
                return ("dead", sorted(replacements) if original["reborn"] else [])

            check(f'{original["cardId"]}#{eid}', status)

    def progress():
        check("progress", lambda s: s["ownCthunProgress"])

    ability = step.get("chosenCardId", "")
    cthun = kind == "cthun_ability" or (kind == "activate_old_god" and ability in log.CTHUN_ABILITIES)
    if kind == "snapshot_only":
        category = "SNAPSHOT_DIFF"
        for side in SIDES:
            check(side + "Hero", lambda s: s[side + "Hero"])
            check(side + "HandCount", lambda s: s[side + "HandCount"])
        progress()
        check("discount", lambda s: s["ownCthunDiscount"])
    elif cthun and ability == "BE_013t2":
        category = "CTHUN_BUFF_COUNT_OR_STATS_DIFF"
        for field in ("atk", "hp"):
            check("total " + field, lambda s: sum(m[field] for m in s["ownBoard"]), True)
        def recipients(start, end):
            prev, curr = board(start, "own"), board(end, "own")
            return {eid for eid in prev.keys() & curr.keys()
                    if any(curr[eid][k] > prev[eid][k] for k in ("atk", "hp"))}

        retail, engine = recipients(before, after), recipients(initial, sim)
        if len(retail) != len(engine):
            changes.append(f"recipient count: real={len(retail)} sim={len(engine)}")
        source = step["sourceEntityId"]
        if source in board(before, "own"):
            real, predicted = source in retail, source in engine
            if real != predicted:
                changes.append(f"source buffed: real={real} sim={predicted}")
        progress()
    elif cthun and ability == "BE_013t1":
        category = "CTHUN_MISSILE_TOTAL_DMG_DIFF"
        real, predicted = missiles(before, after), missiles(initial, sim)
        if real != predicted:
            changes.append(f"enemy damage lower bound: real={real} sim={predicted}")
        progress()
    elif cthun or kind == "target_choice":
        category = "TARGET_CHOICE_DIFF" if kind == "target_choice" else "CTHUN_GLARE_OR_SUMMON_DIFF"
        heroes()
        combatant(step["targetEntityId"])
        if cthun:
            check("Fanatics", lambda s: sorted((m["atk"], m["hp"], m["maxHp"]) for m in s["ownBoard"]
                                               if m["cardId"] == "BE_013t5"))
            progress()
    elif kind in ATTACKS:
        category = "ATTACK_DIFF"
        heroes()
        combatant(step["sourceEntityId"])
        combatant(step["targetEntityId"])
    else:
        category = "HERO_POWER_OR_PLAY_DIFF"
        heroes()
        check("mana", lambda s: s["ownHero"]["manaAvail"], True)
        check("board size", lambda s: len(s["ownBoard"]), True)
        check("discount", lambda s: s["ownCthunDiscount"], True)
        check("progress mask delta", lambda s: s["ownCthunProgress"]["mask"], True)
    return [(category, "; ".join(changes))] if changes else []


def snapshot_board_diffs(real, sim):
    """Keep a missing entity to one finding and attribute it to its retail card."""
    for side in SIDES:
        actual, predicted = board(real, side), board(sim, side)
        if actual.keys() == predicted.keys() and list(actual) != list(predicted):
            yield "board", f"{side} order: real={list(actual)} sim={list(predicted)}"
        for eid in sorted(actual.keys() | predicted.keys()):
            a, b = actual.get(eid), predicted.get(eid)
            card = (a or b)["cardId"]
            if not a or not b:
                detail = "missing from simulation" if a else "extra in simulation"
            else:
                detail = "; ".join(f"{k}: real={v} sim={b.get(k)}" for k, v in a.items() if b.get(k) != v)
            if detail:
                yield card, f"{side}.{card}#{eid} {detail}"


def missing_enchantments(t, req):
    owners = {}
    synced = set()
    for side, pid in zip(SIDES, (t.local_player_id, 3 - t.local_player_id)):
        player = t.players[pid]
        owners[player] = (side, "player")
        owners[req[side + "Hero"]["entityId"]] = (side, "hero")
        synced.update((side, e["cardId"]) for e in req.get(side + "ActiveEnchantments", ()))
    for e in t.entities.values():
        attached = e.itag("ATTACHED")
        if (attached and attached in owners and e.tag("ZONE") == "PLAY"
                and e.tag("CARDTYPE") == "ENCHANTMENT" and e.card_id):
            side, scope = owners[attached]
            if (side, e.card_id) not in synced:
                yield side, scope, e.card_id, e.id


class Audit:
    def __init__(self, run):
        self.run = run
        self.matches = 0
        self.counts = Counter()
        self.excluded = Counter()
        self.warnings = Counter()
        self.sources = defaultdict(Counter)
        self.enchantments = Counter()
        self.findings = []

    def check(self, replay, step, req):
        kind, before = step["kind"], step["before"]
        self.counts[kind] += 1
        result = self.run(step)
        self.warnings.update(result.get("warnings", ()))
        if kind == "target_choice":
            counts = self.sources["TARGET:" + step["sourceCardId"]]
            counts["fallback" if result.get("usedFallback") else
                   "specific" if result.get("ok") else "failed"] += 1
        after = real_state(req)
        reason = exclusion(step, result)
        if reason:
            self.excluded[reason] += 1
        issues = [(category, step["sourceCardId"], detail) for category, detail in diff(step, result, after)]
        if kind == "snapshot_only" and result["ok"]:
            issues.extend(("SNAPSHOT_DIFF", card, detail) for card, detail in snapshot_board_diffs(after, result))
        for category, source, detail in issues:
            self.findings.append(dict(category=category, log_file=replay.path, match_id=replay.match,
                turn=before["turn"], detail=detail, sourceCardId=source,
                **{k: v for k, v in step.items() if k not in ("before", "sourceCardId")},
                warnings=result.get("warnings", [])))

    def report(self):
        grouped = defaultdict(list)
        for item in self.findings:
            grouped[item["category"], item["sourceCardId"]].append(item)
        groups = [dict(category=k, sourceCardId=c, count=len(v), examples=v[:3])
                  for (k, c), v in sorted(grouped.items(), key=lambda pair: -len(pair[1]))]
        return dict(matches=self.matches, steps=self.counts, excluded=self.excluded, advisor_warnings=self.warnings,
                    choiceSources=dict(self.sources), missingEnchantments=self.enchantments,
                    groups=groups, findings=self.findings)


class Replay:
    """One file. Keep the parent action and its nested decision windows separate."""
    def __init__(self, path, audit):
        self.path = str(path)
        self.audit = audit
        self.match = 0
        self.tracker = log.PowerLogTracker()
        self.reset()

    def reset(self):
        self.action = self.prompt = self.offered = None
        self.resolving = []
        self.seen = set()
        self.selection = None
        self.abilities = {}
        self.waiting_target = None

    def snapshot(self):
        req = self.tracker.build_advise_request()
        for side, scope, card, eid in missing_enchantments(self.tracker, req):
            key = side, scope, card, eid
            if key not in self.seen:
                self.seen.add(key)
                self.audit.enchantments[f"{side}.{scope}:{card}"] += 1
        return req

    def settle(self, parent=True):
        todo = self.resolving
        self.resolving = []
        if parent and self.action:
            todo.append(self.action)
            self.action = None
        if todo:
            req = self.snapshot()
            for step in todo:
                self.audit.check(self, step, req)

    def open_action(self, body, before):
        t = self.tracker
        block = t._active_action_block
        if not block or block.depth != 1 or block.kind not in ACTIONS or block.source_player != t.local_player_id:
            return
        fields = dict(log.RE_BLOCK_FIELD.findall(body))
        pos, option = -1, int(fields.get("SubOption", -1))
        target = block.target.id or 0
        if self.selection:
            sub, selected, slot = self.selection
            pos = slot - 1 if slot > 0 else -1
            if sub >= 0 and block.kind != 7:
                option = sub
            target = target or selected
        # SendOption indexes the displayed (reordered) list. Block SubOption is
        # the catalog index. Preserve the actual card if Options was available.
        ability = self.abilities.get(block.source.id, "") if block.kind == 7 else ""
        self.action = dict(kind=ACTIONS[block.kind], before=before, sourceEntityId=block.source.id,
            sourceCardId=block.source.card_id or block.source_card or "?", targetEntityId=target,
            chosenCardId=ability, chooseOne=option, position=pos, line=self.line, hadMidBlockChoice=False)

    def start_prompt(self):
        t = self.tracker
        pending = t.pending_choice
        if not pending or not pending["entities"] or pending["type"] not in ("GENERAL", "TARGET"):
            return
        req = t.build_choice_request()
        source = req["choiceSource"] or "?"
        stats = self.audit.sources[req["choiceType"] + ":" + source]
        stats["seen"] += 1
        options = {o["entityId"]: o["cardId"] for o in req["choiceOptions"]}
        if req["choiceType"] == "TARGET":
            kind = "target_choice"
        elif options and all(c in log.CTHUN_ABILITIES for c in options.values()):
            kind = "cthun_ability"
            stats["specific"] += 1
        else:
            stats["unhandled"] += 1
            return
        self.prompt = dict(kind=kind, before=req, sourceCardId=source,
                           sourceEntityId=req["choiceSourceEntityId"], targetEntityId=0,
                           line=self.line)
        self.offered = options

    def pick(self, raw):
        if not self.prompt:
            return
        ref = log.RE_BRACKET_ID.search(raw)
        eid = int(ref.group(1)) if ref else self.tracker._resolve_entity_ref(raw)
        options = self.offered
        if eid not in options:
            return
        step, self.prompt = self.prompt, None
        self.offered = None  # DebugPrintEntitiesChosen repeats SendChoices.
        if step["kind"] == "target_choice":
            step["targetEntityId"] = eid
            if self.waiting_target and self.waiting_target["sourceEntityId"] == step["sourceEntityId"]:
                self.waiting_target["targetEntityId"] = eid
                self.resolving.append(self.waiting_target)
                self.waiting_target = None
        else:
            step["chosenCardId"] = options[eid]
            if step["chosenCardId"] in GLARE:
                self.waiting_target = step
                return
        self.resolving.append(step)

    def feed(self, line, number):
        self.line = number
        t = self.tracker
        power = log.RE_POWER.search(line)
        body = power.group(1).strip() if power else ""
        if body == "CREATE_GAME":
            self.finish()
            self.reset()
            self.match += 1
            self.audit.matches += 1
        if not self.match:
            t.feed_line(line)
            return
        send = SEND.search(line)
        if send:
            self.selection = tuple(map(int, send.groups()))
            self.abilities = {eid: subs[self.selection[0]][0] for eid, subs in t.sub_options.items()
                              if self.selection[0] in subs}
        header = log.RE_CHOICES.search(line)
        options = log.RE_OPTIONS.search(line)
        next_choice = header and log.RE_CHOICE_HDR.match(header.group(1).strip())
        new_options = options and options.group(1).strip().startswith("id=")
        root = body.startswith("BLOCK_START") and not t.block_depth
        turn = body.startswith("TAG_CHANGE") and TURN.search(body)
        if next_choice or new_options or turn or (root and "BlockType=DEATHS" not in body):
            self.settle(parent=not t.block_depth or bool(turn))
            if next_choice:
                if self.action:
                    self.action["hadMidBlockChoice"] = True
                self.prompt = self.offered = None
            if new_options or turn:
                self.waiting_target = None
                self.selection = None
                self.abilities = {}

        chosen = log.RE_CHOSEN.search(line)
        if chosen and t.pending_choice and int(chosen.group(1)) == t.pending_choice["id"]:
            self.start_prompt()  # feed_line clears the offer on confirmation
        pick = PICK.search(line)
        if pick:
            self.pick(pick.group(1))

        before = None
        if root and t.local_player_id and re.search(r"BlockType=(PLAY|POWER|ATTACK|ACTIVATE_LOCATION|ACTIVATE_OLD_GOD)\b", body):
            before = self.snapshot()
        if self.action and body:
            if RANDOM.search(body):
                self.action["randomTrigger"] = True
            if "TriggerKeyword=SECRET" in body:
                self.action["secretTrigger"] = True
        t.feed_line(line)
        if before:
            self.open_action(body, before)
            if self.action and self.action["kind"] in ATTACKS:
                source = t.entities.get(self.action["sourceEntityId"])
                if source and source.itag("IMMUNE_WHILE_ATTACKING"):
                    self.action["immuneWhileAttacking"] = True
            self.selection = None
            self.abilities = {}
        # A nested choice may close several POWER blocks before the sibling DEATHS.
        # Keep it pending until the next input, root action or turn boundary.
        if new_options and t.local_player_id:
            req = self.snapshot()
            self.audit.check(self, dict(kind="snapshot_only", before=req, line=number,
                                        sourceCardId="snapshot"), req)
        if power and ("tag=ATTACHED " in body or "tag=ZONE value=PLAY" in body or "tag=CARDTYPE value=ENCHANTMENT" in body):
            if t.local_player_id and len(t.players) == 2:
                e = t.current_entity
                change = log.RE_TAG_CHANGE.match(body)
                if change:
                    e = t.entities.get(t._resolve_entity_ref(change.group(1)))
                if e and e.tag("CARDTYPE") == "ENCHANTMENT" and e.itag("ATTACHED") and e.tag("ZONE") == "PLAY":
                    self.snapshot()

    def finish(self):
        if self.match and not self.tracker.block_depth:
            self.settle()
        elif self.action or self.resolving:
            self.audit.excluded["truncated"] += 1
        if self.waiting_target:
            self.audit.excluded["no target"] += 1


def paths(inputs):
    for entry in inputs:
        if not entry.exists():
            raise FileNotFoundError(entry)
        for path in sorted(entry.rglob("*")) if entry.is_dir() else [entry]:
            if path.is_file() and path.name.lower().endswith((".log", ".log.gz")):
                yield path


def audit_logs(files, run, limit=None):
    audit = Audit(run)
    for path in files:
        replay = Replay(path, audit)
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig", errors="replace") as stream:
            for number, line in enumerate(stream, 1):
                if limit and audit.matches >= limit and "CREATE_GAME" in line and log.RE_POWER.search(line):
                    break
                replay.feed(line, number)
        replay.finish()
        if limit and audit.matches >= limit:
            break
    return audit.report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--logs", type=Path, nargs="+", required=True)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--max-matches", type=int)
    args = parser.parse_args()
    if args.max_matches is not None and args.max_matches < 1:
        parser.error("--max-matches must be positive")
    files = list(dict.fromkeys(paths(args.logs)))
    if not files:
        parser.error("no .log or .log.gz files")
    with simulator(args.dll) as run:
        report = audit_logs(files, run, args.max_matches)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f'{report["matches"]} matches | {dict(report["steps"])} | excluded: {dict(report["excluded"])}')
    print(f'{len(report["findings"])} findings in {len(report["groups"])} groups')
    for group in report["groups"]:
        print(f'{group["category"]} / {group["sourceCardId"]}: {group["count"]}')
        for e in group["examples"]:
            print(f'  {Path(e["log_file"]).name}:{e["line"]} match {e["match_id"]} turn {e["turn"]}: {e["detail"][:260]}')
    for name in ("advisor_warnings", "choiceSources", "missingEnchantments"):
        print(f"{name}: {len(report[name])} distinct")
        for key, value in list(report[name].items())[:15]:
            print(f"  {key}: {dict(value) if isinstance(value, Counter) else value}")


if __name__ == "__main__":
    main()
