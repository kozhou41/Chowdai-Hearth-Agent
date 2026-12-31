"""Stateful Hearthstone Power.log parser for live ladder assistance.

Uses GameState.DebugPrintPower() and GameState.DebugPrintEntityChoices() for authoritative
state and PowerTaskList for visual timing. Emits structured mulligan and turn snapshots
for a JSON-line decision provider.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta

# Match GameState lines for authoritative game state and PowerProcessor/PowerTaskList
# lines solely for client-side visual animation synchronization.
RE_POWER = re.compile(r"GameState\.DebugPrintPower\(\)\s*-\s*(.*)$")
RE_TASK_START = re.compile(r"PowerProcessor\.PrepareHistoryForCurrentTaskList\(\)\s*-\s*m_currentTaskList=(\d+)")
RE_TASK_END = re.compile(r"PowerProcessor\.EndCurrentTaskList\(\)\s*-\s*m_currentTaskList=(\d+)")
RE_TASK_POWER = re.compile(r"PowerTaskList\.DebugPrintPower\(\)\s*-\s*(.*)$")
RE_LOG_TIME = re.compile(r"^\S+\s+(\d{2}:\d{2}:\d{2})(?:\.(\d+))?\s")
RE_GAME_PLAYER = re.compile(r"GameState\.DebugPrintGame\(\)\s*-\s*PlayerID=(\d+),\s*PlayerName=(.+)$")
RE_CHOICES = re.compile(r"GameState\.DebugPrintEntityChoices\(\)\s*-\s*(.*)$")
RE_CHOICE_BEGIN = re.compile(r"ChoiceCardMgr\.WaitThenShowChoices\(\)\s*-\s*id=(\d+)\s+BEGIN\b")
RE_CHOSEN = re.compile(r"GameState\.(?:DebugPrint(?:EntitiesChosen|SendChoices)|SendChoices)\(\)\s*-\s*id=(\d+)\b")
RE_LOCAL_SEND = re.compile(r"GameState\.Send(?:Option|Choices)\(\)\s*-\s")
RE_CHOSEN_ENTITY = re.compile(r"GameState\.DebugPrintEntitiesChosen\(\)\s*-\s*Entities\[\d+\]=\[(.*)\]")
RE_CHOSEN_ENTITY_ANY = re.compile(r"(?:m_chosenEntities|Entities)\[\d+\]=\[(.*)\]")
RE_OPTIONS = re.compile(r"GameState\.DebugPrintOptions\(\)\s*-\s*(.*)$")
RE_OPTION = re.compile(r"^option \d+ type=(\w+) mainEntity=(.*?) error=(\w+)")
RE_SUB_OPTION = re.compile(r"^subOption (\d+) entity=(.*?) error=(\w+)")
RE_OPTION_TARGET = re.compile(r"^target \d+ entity=(.*?) error=(\w+)")

RE_GAME_ENTITY = re.compile(r"^GameEntity EntityID=(\d+)")
RE_PLAYER = re.compile(r"^Player EntityID=(\d+)\s+PlayerID=(\d+)\s+GameAccountId=\[hi=(\d+)\s+lo=(\d+)\]")
RE_FULL_ENTITY = re.compile(r"^FULL_ENTITY\s*-\s*(?:Creating|Updating)\s+(?:ID=(\d+)|\[.*?\bid=(\d+).*?\])\s+CardID=(\S*)")
RE_SHOW_ENTITY = re.compile(r"^SHOW_ENTITY\s*-\s*Updating\s+Entity=(?:\[.*?\bid=(\d+).*?\]|(\d+))\s+CardID=(\S*)")
RE_CHANGE_ENTITY = re.compile(r"^CHANGE_ENTITY\s*-\s*Updating\s+Entity=(?:\[.*?\bid=(\d+).*?\]|(\d+))\s+CardID=(\S*)")
RE_HIDE_ENTITY = re.compile(r"^HIDE_ENTITY\s*-\s*Entity=(?:\[.*?\bid=(\d+).*?\]|(\d+))\s+tag=(\w+)\s+value=(\S+)")
RE_TAG_CHANGE = re.compile(r"^TAG_CHANGE\s+Entity=(.+?)\s+tag=(\w+)\s+value=(\S+)")
RE_TAG_LINE = re.compile(r"^tag=(\w+)\s+value=(\S+)")
BLOCK_FIELDS = r"BlockType|Entity|EffectCardId|EffectIndex|Target|SubOption|TriggerKeyword"
RE_BLOCK_FIELD = re.compile(rf"(?:^| )({BLOCK_FIELDS})=(.*?)(?= (?:{BLOCK_FIELDS})=|$)")
RE_BLOCK_REF_FIELD = re.compile(r"\b(id|cardId|zone|player)=([^\s\]]*)")
RE_BASE_HERO = re.compile(r"(HERO_(?:0[1-9]|1[01]))(?:[a-z]+\d*)?", re.ASCII)
RE_BRACKET_ID = re.compile(r"\bid=(\d+)\b")
RE_ENTITY_NAME_CARD = re.compile(r"\[entityName=(.+?)\s+id=\d+.*?cardId=(\S+).*?\]")
RE_CHOICE_HDR = re.compile(r"^id=(\d+)\s+Player=(.+?)(?:\s+TaskList=(\S*))?\s+ChoiceType=(\w+)(?:.*?CountMax=(\d+))?")
RE_CHOICE_SRC = re.compile(r"^Source=(.+)$")
RE_CHOICE_ENT = re.compile(r"^Entities\[(\d+)\]=\[(.*)\]$")
RE_CHOICE_CARD = re.compile(r"\bcardId=([^\s\]]+)")


def logged_after(line, modified_at, started_at):
    match = RE_LOG_TIME.match(line)
    if modified_at < started_at or not match:
        return False
    hour, minute, second = map(int, match[1].split(":"))
    microsecond = int((match[2] or "").ljust(6, "0")[:6])
    event = datetime.fromtimestamp(modified_at).replace(
        hour=hour, minute=minute, second=second, microsecond=microsecond
    )
    if event.timestamp() > modified_at + 1:
        event -= timedelta(days=1)
    return event.timestamp() >= started_at

def is_coin_card(cid):
    if not cid:
        return False
    u = cid.upper()
    return u == "GAME_005" or "_COIN" in u or u.startswith("COIN_")

def normalize_card_id(cid):
    return "GAME_005" if is_coin_card(cid) else (cid or "")

HERO_CLASS_PREFIX = {
    "HERO_01": "WARRIOR", "HERO_02": "SHAMAN", "HERO_03": "ROGUE", "HERO_04": "PALADIN",
    "HERO_05": "HUNTER", "HERO_06": "DRUID", "HERO_07": "WARLOCK", "HERO_08": "MAGE",
    "HERO_09": "PRIEST", "HERO_10": "DEMONHUNTER", "HERO_11": "DEATHKNIGHT",
}
BASIC_POWERS = dict(zip(HERO_CLASS_PREFIX, (
    "CS2_102", "CS2_049", "CS2_083b", "CS2_101", "DS1h_292", "CS2_017",
    "CS2_056", "CS2_034", "CS1h_001", "HERO_10bp", "HERO_11bp",
)))


def _event_card_id(cid, card_type):
    cid = normalize_card_id(cid)
    skin = RE_BASE_HERO.fullmatch(cid)
    if skin and card_type == "HERO_POWER" and cid.endswith("bp"):
        return BASIC_POWERS[skin[1]]
    if skin and card_type == "HERO" and not cid.endswith("bp"):
        return skin[1]
    return cid

OLD_GOD_CARD_IDS = frozenset({"BE_009", "BE_013", "BE_017", "BE_784"})
OLD_GOD_DEFAULT_ABILITIES = {
    "BE_017": ("BE_017t5", "BE_017t4", "BE_017t3", "BE_017t6"),
    "BE_009": ("BE_009t1", "BE_009t2", "BE_009t3", "BE_009t4"),
    "BE_013": ("BE_013t1", "BE_013t2", "BE_013t3", "BE_013t4"),
    "BE_784": ("BE_784t1", "BE_784t3", "BE_784t2", "BE_784t4"),
}
OLD_GOD_ABILITY_ALIASES = {"BE_013t3": "BE_013t6", "BE_013t6": "BE_013t3"}
CTHUN_ABILITIES = frozenset((*OLD_GOD_DEFAULT_ABILITIES["BE_013"], "BE_013t6"))
CTHUN_ATTACK_SOURCES = frozenset({"BE_014", "BE_204"})
SPELL_SCHOOLS = {name: i for i, name in enumerate(
    ("ARCANE", "FIRE", "FROST", "NATURE", "HOLY", "SHADOW", "FEL"), 1)}
PROGRESS_TAGS = frozenset({"HERALD_PROGRESS", "4327", "HERALD_PROFILE", "4534", "IMBUE", "3626",
                           "CORPSES_SPENT_THIS_GAME", "2639", "4717"})
RAFAAM_MINIONS = frozenset(f"TIME_005t{i}" for i in range(1, 10))
PROGRESS_FIELDS = ("CthunUsedAbilities", "CthunDiscount", "PlayedRafaams", "HeraldProgress", "HeraldProfile", "Imbue",
                   "CorpsesSpent", "HeroPortal", "SpellSchools", "DrSummons", "DeadMinions")

ARRIVAL_LOCKS = {"BE_EVENT_100e": "MINION", "BE_EVENT_101e": "SPELL"}
PLAYER_SYNC_ENCHANTMENTS = frozenset({"BE_EVENT_103e", "BE_EVENT_108e"})
HAND_LOCK_ENCHANTMENTS = frozenset({"CATA_215e", "EDR_526e", "EDR_234e2", "JAIL_987e", *ARRIVAL_LOCKS})
PREPARE_ENCHANTMENTS = frozenset({"CAP_407e", "JAIL_907e", "JAIL_907e02"})
SLEEP_ENCHANTMENTS = frozenset({"MEND_044e3"})
PLAY_LOCK_ERRORS = frozenset({"REQ_LITERALLY_UNPLAYABLE", "REQ_CANNOT_PLAY_THIS"})

CLASS_ENUM_MAP = {
    "2": "DRUID", "3": "HUNTER", "4": "MAGE", "5": "PALADIN", "6": "PRIEST",
    "7": "ROGUE", "8": "SHAMAN", "9": "WARLOCK", "10": "WARRIOR", "14": "DEMONHUNTER", "1": "DEATHKNIGHT",
    "DRUID": "DRUID", "HUNTER": "HUNTER", "MAGE": "MAGE", "PALADIN": "PALADIN", "PRIEST": "PRIEST",
    "ROGUE": "ROGUE", "SHAMAN": "SHAMAN", "WARLOCK": "WARLOCK", "WARRIOR": "WARRIOR",
    "DEMONHUNTER": "DEMONHUNTER", "DEATHKNIGHT": "DEATHKNIGHT",
}


def _to_int(v, default=0):
    try:
        return int(v)
    except (ValueError, TypeError):
        return default


class EntityState:
    __slots__ = ("id", "card_id", "tags", "was_on_board", "hand_play", "was_burned",
                 "show_prev_zone", "show_header_player", "play_entry_controller")

    def __init__(self, eid, card_id=""):
        self.id = eid
        self.card_id = card_id or ""
        self.tags = {}
        self.was_on_board = False
        self.play_entry_controller = 0
        self.hand_play = None  # (playing seat, turn) for this board incarnation
        self.was_burned = False
        self.show_prev_zone = ""
        self.show_header_player = 0

    def tag(self, name, default=""):
        return self.tags.get(name, default)

    def itag(self, name, default=0):
        return _to_int(self.tags.get(name), default)


_ASSEMBLE_HALF_TAGS = (
    ("CRAFTABLE_FIRST_HALF_DBID", "4572"),
    ("CRAFTABLE_SECOND_HALF_DBID", "4573"),
)


def _assemble_half_dbf_ids(entity):
    return tuple(next((value for tag in tags if (value := entity.itag(tag)) > 1), 0)
                 for tags in _ASSEMBLE_HALF_TAGS)


@dataclass
class _ActionBlock:
    depth: int
    kind: int | None
    turn: int
    step: int
    actor: int | None
    source: EntityState
    target: EntityState
    source_card: str
    target_card: str
    source_player: int
    target_player: int
    source_zone: str
    target_type: str
    target_zone: str
    before: list | None
    from_hand: bool = False
    played_card: str = ""
    board_play_invalidated: bool = False
    moved_to_deck: bool = False
    used_prepare: bool = False
    used_trade: bool = False
    turn_ends: list = field(default_factory=list)


class PowerLogTracker:
    def __init__(self, deck_name="防战", own_deck_cards=None, deck_code=""):
        self.deck_name = deck_name
        self.own_deck_list = list(own_deck_cards or [])
        self.deck_code = deck_code or ""
        self.reset()

    def set_deck(self, deck_name, own_deck_cards, deck_code=""):
        self.deck_name = deck_name
        self.own_deck_list = list(own_deck_cards or [])
        self.deck_code = deck_code or ""

    def reset(self):
        self.match_generation = getattr(self, "match_generation", 0) + 1
        self.in_game = False
        self.game_entity_id = 1
        self.entities = {}           # entity_id -> EntityState
        self.players = {}            # player_id (1/2) -> player_entity_id
        self.player_names = {}       # real BattleTag/display_name -> player_id
        self.unknown_player_id = None  # player_id temporarily labeled "UNKNOWN HUMAN PLAYER"
        self.local_player_id = None  # 1 or 2 (auto-detected from revealed hand cards)
        self.current_entity = None
        self.pending_choice = None
        self.confirmed_choice = None
        self.input_serial = 0
        self.last_attack = None
        self.last_deck_action = None
        self.mulligan_offer = None
        self.mulligan_kept = None
        self.reading_mulligan_picks = False
        self.has_task_list_stream = False
        self.active_task_list = None
        self.last_ended_task_list = 0
        self.last_task_list_activity_at = None
        self.has_visual_step_stream = False
        self.visual_turn = 0
        self.visual_step = ""
        self.visual_main_action_seen_turn = 0
        self.visual_turn_ready_turn = 0
        self.visual_turn_ready_at = None
        self.has_visual_options_stream = False
        self.visual_num_options_by_eid = {}
        self.visual_action_ready_key = None
        self.visual_action_ready_at = None
        self.turn_acted_turn = 0
        self.mulligan_task_list_id = None
        self.mulligan_task_list_seen = False
        self.mulligan_client_ready_at = None
        self.options_id = None
        self.options = {}
        self.option_entries = {}
        self.option_entry = None
        self.sub_options = {}
        self.sub_option_entry = None
        self.block_depth = 0
        self.history_events = []
        self.own_cards_played_this_turn = 0
        self.event_turn = 0
        self.event_turn_step = 0
        self.start_of_game_seen = set()
        self.start_of_game_order = 0
        self._active_action_block = None
        self.last_turn_player_id = None
        self._last_begun_turn = {}
        self._previous_begun_turn = {}
        self.played_cards_by_turn: dict[tuple[int, int], list[tuple[int, str]]] = {}
        self.cthun_used_abilities: dict[int, set[str]] = {1: set(), 2: set()}
        self.cthun_discount: dict[int, int] = {1: 0, 2: 0}
        self._cthun_attack_discounts = Counter()
        self._cthun_discount_entities: dict[int, set[int]] = {1: set(), 2: set()}
        self._lash_triggers: dict[int, tuple[int, bool]] = {}
        self._cthun_attack = None
        self.spell_schools: dict[int, set[int]] = {1: set(), 2: set()}
        self._spell_casts = {}
        self.dr_summons: dict[int, set[int]] = {1: set(), 2: set()}
        self.captured_cards: dict[int, list[str]] = {}
        self._slime_em_block = None
        self._pending_history = []
        self.mulligan_emitted = False
        self.dirty = False           # true when a relevant board/hand/turn change happened
        self.own_gained_armor_this_turn = False
        self.live_names = {}         # cardId -> official localized name captured from Power.log
        self.last_chosen_card_id = ""
        self.last_chosen_turn = -1

    def _get_entity(self, eid):
        e = self.entities.get(eid)
        if e is None:
            e = EntityState(eid)
            self.entities[eid] = e
        return e

    def _resolve_entity_ref(self, raw):
        raw = raw.strip()
        if raw.isdigit():
            return int(raw)
        if raw == "GameEntity":
            return self.game_entity_id
        m = RE_BRACKET_ID.search(raw)
        if m:
            return int(m.group(1))
        if raw in self.player_names:
            return self.players.get(self.player_names[raw])
        if raw == "UNKNOWN HUMAN PLAYER" and self.unknown_player_id is not None:
            return self.players.get(self.unknown_player_id)
        return None

    def _infer_local_player(self):
        if self.local_player_id is not None:
            return
        # Whoever has revealed non-Coin CardIDs in HAND is the local player!
        for e in self.entities.values():
            if e.tag("ZONE") == "HAND" and e.card_id and e.card_id != "GAME_005":
                ctrl = e.itag("CONTROLLER")
                if ctrl in (1, 2):
                    self.local_player_id = ctrl
                    self._flush_history()
                    return

    def _event_stats(self):
        # Keep absolute seats until the local player has been identified.
        stats = []
        for pid in (1, 2):
            player = self.entities.get(self.players.get(pid), EntityState(0))
            hero = self.entities.get(player.itag("HERO_ENTITY"), EntityState(0))
            stats.append([
                player.itag("RESOURCES") + player.itag("TEMP_RESOURCES")
                - player.itag("RESOURCES_USED") - player.itag("OVERLOAD_LOCKED"),
                hero.itag("HEALTH", 30) - hero.itag("DAMAGE") + hero.itag("ARMOR"),
                0, 0,
            ])
        for e in self.entities.values():
            pid = e.itag("CONTROLLER")
            if pid not in (1, 2):
                continue
            if e.tag("ZONE") == "HAND":
                stats[pid - 1][3] += 1
            elif e.tag("ZONE") == "PLAY" and e.tag("CARDTYPE") in ("MINION", "LOCATION"):
                stats[pid - 1][2] += 1
        return stats

    def _flush_history(self):
        own = self.local_player_id
        if own not in (1, 2):
            return
        for turn, step, kind, pid, src, dst, target_pid, target_kind, secret, before, after in self._pending_history:
            is_own = pid == own
            delta = [0] * 6
            if before is not None:
                def diff(seat):
                    return [a - b for a, b in zip(after[seat - 1], before[seat - 1])]
                a, b = diff(own), diff(3 - own)
                delta = [round(max(-50, min(50, value / scale)), 4) for value, scale in
                         zip((-a[0], a[1], b[1], a[2], b[2], a[3]), (10, 10, 10, 5, 5, 5))]
            side = target_kind
            if side in (1, 3) and target_pid != own:
                side += 1
            if not is_own and kind in (5, 8):
                src, dst, side = "", "", 0
            elif not is_own and secret:
                src = "UNKNOWN_SECRET"
            self.history_events.append(dict(turn=turn, turnStep=step, eventType=kind, isOwn=is_own,
                                            sourceCardId=src, targetCardId=dst, targetSide=side, delta6=delta))
            if is_own and kind == 1 and turn == self.event_turn:
                self.own_cards_played_this_turn += 1
        self._pending_history.clear()

    def _record_event(self, turn, step, kind, pid, src="", dst="", target_pid=0, target_kind=0,
                      secret=False, before=None, after=None):
        self._pending_history.append((turn, step, kind, pid, src, dst, target_pid, target_kind,
                                      secret, before, after))
        self._flush_history()

    def _burn_cause_card(self):
        action = self._active_action_block
        if action is None:
            return ""
        source = self.entities.get(action.source.id, action.source)
        source_pid = action.source_player or source.itag("CONTROLLER")
        source_zone = source.tag("ZONE") or action.source_zone
        if source_pid == self.local_player_id or source_zone in ("PLAY", "GRAVEYARD", "SETASIDE"):
            return _event_card_id(source.card_id or action.source_card, source.tag("CARDTYPE"))
        return ""

    def _record_burn(self, entity, previous_zone, zone, header_player=0):
        if previous_zone != "DECK" or zone != "GRAVEYARD" or entity.was_burned:
            return
        card = _event_card_id(entity.card_id, entity.tag("CARDTYPE"))
        if not card or card in ("UNKNOWN", "INVALID"):
            return
        pid = entity.itag("CONTROLLER") or header_player
        if pid not in (1, 2):
            return
        if self.event_turn < 1:
            return
        self.event_turn_step += 1
        event = (self.event_turn, self.event_turn_step, 13, pid, card,
                 self._burn_cause_card(), pid, 1, False, None, self._event_stats())
        action = self._active_action_block
        if action is not None:
            action.turn_ends.append(event)
        else:
            self._record_event(*event)
        entity.was_burned = True

    def _event_turn_advance(self, turn):
        if turn <= self.event_turn:
            return
        current = [pid for pid, eid in self.players.items() if self._get_entity(eid).itag("CURRENT_PLAYER") == 1]
        prev = self.last_turn_player_id
        action = self._active_action_block
        if action is not None and action.turn == self.event_turn:
            prev = prev or action.source_player or action.source.itag("CONTROLLER")
        if self.event_turn >= 1 and prev in (1, 2):
            self.event_turn_step += 1
            event = (self.event_turn, self.event_turn_step, 6, prev)
            if action is not None:
                action.turn_ends.append(event)
            else:
                self._record_event(*event)
        self.last_turn_player_id = next((pid for pid in current if pid != prev or self.event_turn == 0), None)
        self.event_turn = turn
        self.last_chosen_card_id = ""
        self.last_chosen_turn = -1
        if self.last_turn_player_id is not None:
            self._record_begun_turn(self.last_turn_player_id)
        self.event_turn_step = 0
        self.own_cards_played_this_turn = 0

    def _note_current_player(self, entity):
        pid = entity.itag("PLAYER_ID")
        if pid in (1, 2) and self.last_turn_player_id in (None, pid):
            self.last_turn_player_id = pid
            self._record_begun_turn(pid)

    def _record_begun_turn(self, pid):
        last = self._last_begun_turn.get(pid)
        if self.event_turn <= (last or 0):
            return
        if last is not None:
            self._previous_begun_turn[pid] = last
        self._last_begun_turn[pid] = self.event_turn

    def _event_hero_owner(self, eid):
        if eid:
            for pid, player_eid in self.players.items():
                if self.entities[player_eid].itag("HERO_ENTITY") == eid:
                    return pid
        return 0

    def _record_cthun_abilities(self, pid, cards):
        used = self.cthun_used_abilities.get(pid)
        if used is not None:
            before = len(used)
            used.update("BE_013t3" if card == "BE_013t6" else card for card in cards if card in CTHUN_ABILITIES)
            self.dirty |= len(used) != before

    def _record_cthun_discount(self, pid, discount):
        discount = min(10, discount)
        if pid in self.cthun_discount and discount > self.cthun_discount[pid]:
            self.cthun_discount[pid] = discount
            self.dirty = True

    def _observe_lash(self, pid=0, eid=0):
        depth = next((d for d in reversed(self._lash_triggers)
                      if not pid or self._lash_triggers[d][0] == pid), None)
        if depth is not None:
            pid, counted = self._lash_triggers[depth]
            self._lash_triggers[depth] = (pid, True)
        elif not eid or pid not in (1, 2):
            return
        if eid:
            if eid in self._cthun_discount_entities[pid]:
                return
            self._cthun_discount_entities[pid].add(eid)
        # A choice/cast can precede the enchantment, or replace it in partial logs.
        if depth is None or not counted:
            self._cthun_attack_discounts[pid] += 1
            self._record_cthun_discount(pid, self._cthun_attack_discounts[pid])

    def _record_cthun_cast(self, pid, card):
        self._record_cthun_abilities(pid, (card,))
        self._observe_lash(pid)
        if self._cthun_attack is not None and self._cthun_attack[1] == pid:
            self._cthun_attack = None  # Nested block and entity lines can describe the same cast.
            self._cthun_attack_discounts[pid] += 1
            self._record_cthun_discount(pid, self._cthun_attack_discounts[pid])

    def _observe_progress_entity(self, entity, tag="", ref_card="", ref_player=0, ref_zone=""):
        pid = entity.itag("CONTROLLER") or ref_player
        zone = (ref_zone if not tag else "") or entity.tag("ZONE") or ref_zone
        card = entity.card_id or ref_card
        if card == "BE_771e" and entity.id:
            self._observe_lash(pid, entity.id)
        elif not tag and card in CTHUN_ABILITIES and self._lash_triggers:
            # Some captures only contain the creation of the four choice cards.
            self._observe_lash(pid)
        if zone == "PLAY":
            entity.was_on_board = True
            if not entity.play_entry_controller:
                entity.play_entry_controller = pid
        elif tag == "ZONE":
            entity.play_entry_controller = 0
        if pid in self.cthun_discount:
            if card in CTHUN_ABILITIES:
                if tag == "REVEALED" and entity.itag("REVEALED") == 1:
                    self._record_cthun_cast(pid, card)
                if tag == "USE_ALTERNATE_CARD_TEXT" and entity.itag("USE_ALTERNATE_CARD_TEXT") == 1:
                    self._record_cthun_abilities(pid, OLD_GOD_DEFAULT_ABILITIES["BE_013"])
                elif zone in ("PLAY", "REMOVEDFROMGAME"):
                    self._record_cthun_abilities(pid, (card,))
            elif card in ("BE_013t2e1", "BE_013t2e2"):
                self._record_cthun_abilities(pid, ("BE_013t2",))
            elif card == "BE_013":
                if zone == "HAND":
                    self._record_cthun_discount(pid, 10 - entity.itag("COST", 10))
                elif zone == "PLAY" and (tag in ("", "ZONE", "CONTROLLER") or
                                         tag.startswith("ACTIVATABLE_MINION_ABILITY_USED_")):
                    self._record_cthun_abilities(pid, self._old_god_used_abilities(entity))
            if (zone == "PLAY" and entity.tag("CARDTYPE") == "MINION" and entity.itag("DEATHRATTLE") == 1
                    and entity.play_entry_controller in self.dr_summons
                    and entity.id not in self.dr_summons[entity.play_entry_controller]):
                self.dr_summons[entity.play_entry_controller].add(entity.id)
                self.dirty = True
        if card in CTHUN_ABILITIES and tag in ("", "LITERALLY_UNPLAYABLE", "PARENT_CARD", "CREATOR"):
            if entity.itag("LITERALLY_UNPLAYABLE") == 1:
                for key in ("PARENT_CARD", "CREATOR"):
                    parent = self.entities.get(entity.itag(key))
                    if parent is not None and parent.card_id == "BE_013" and parent.tag("ZONE") == "PLAY":
                        self._record_cthun_abilities(parent.itag("CONTROLLER"), (card,))
        if tag in PROGRESS_TAGS:
            self.dirty = True

    def _event_block_start(self, body):
        fields = dict(RE_BLOCK_FIELD.findall(body))
        block = fields.get("BlockType")
        src_ref, dst_ref = fields.get("Entity", ""), fields.get("Target", "")
        src_id, dst_id = self._resolve_entity_ref(src_ref), self._resolve_entity_ref(dst_ref)
        src = self.entities.get(src_id, EntityState(src_id))
        dst = self.entities.get(dst_id, EntityState(dst_id))
        src_fields = dict(RE_BLOCK_REF_FIELD.findall(src_ref))
        source_hero_owner = self._event_hero_owner(src_id)
        source_player = src.itag("CONTROLLER") or _to_int(src_fields.get("player")) or source_hero_owner
        progress_card = src_fields.get("cardId") or src.card_id
        if block == "ATTACK" and progress_card in CTHUN_ATTACK_SOURCES and source_player in (1, 2):
            self._cthun_attack = (self.block_depth, source_player)
        if block == "TRIGGER" and progress_card == "BE_771" and source_player in (1, 2):
            self._lash_triggers[self.block_depth] = (source_player, False)
        if block in ("PLAY", "POWER", "TRIGGER", "ACTION") and progress_card in CTHUN_ABILITIES:
            self._record_cthun_cast(source_player, progress_card)
        if block == "PLAY" and progress_card == "CAP_805" and self._slime_em_block is None:
            self._start_slime_em_block(self.block_depth, is_play=True)
        elif block in ("POWER", "TRIGGER") and progress_card == "CAP_805":
            if self._slime_em_block is None:
                self._start_slime_em_block(self.block_depth, is_play=False)
            elif self._slime_em_block["is_play"]:
                if self._slime_em_block["spells"]:
                    play_depth = self._slime_em_block["depth"]
                    self._finish_slime_em_block()
                    self._start_slime_em_block(play_depth, is_play=True)
                elif not self._slime_em_block["destroyed"]:
                    self._slime_em_block["snapshot"] = self._snapshot_slime_em_board()
        if (src_id and block in ("PLAY", "POWER") and
                fields.get("TriggerKeyword") not in ("TRADE", "TRADE_CARD", "TRADEABLE")):
            self._spell_casts[self.block_depth] = (src_id, source_player)
        if block == "ATTACK" and src_id and dst_id:
            self.last_attack = (self.input_serial, src_id, dst_id)
        if block in ("DECK_ACTION", "TRADE") and src_id:
            self.last_deck_action = (self.input_serial, src_id)
        if self._active_action_block is not None or not src_id:
            return
        dst_fields = dict(RE_BLOCK_REF_FIELD.findall(dst_ref))
        source_zone = src.tag("ZONE") or src_fields.get("zone", "")
        effect = fields.get("EffectCardId", "")
        if not re.fullmatch(r"[A-Za-z0-9_]+", effect):
            effect = ""
        source_card = src_fields.get("cardId") or effect
        source_type = src.tag("CARDTYPE")
        target_hero_owner = self._event_hero_owner(dst_id)
        if block == "TRIGGER" and fields.get("TriggerKeyword") == "START_OF_GAME_KEYWORD":
            kind = 12
        elif block == "DECK_ACTION":
            kind = None
        elif block == "ATTACK":
            if source_type == "HERO" or source_hero_owner:
                kind = 3
            elif source_type == "MINION":
                kind = 2
            else:
                return
        elif block in ("PLAY", "TRADE", "ACTIVATE_LOCATION", "ACTIVATE_OLD_GOD") or (
                block == "POWER" and self.block_depth == 1):
            if block == "TRADE":
                kind = 8
            elif block == "ACTIVATE_LOCATION" or (source_zone == "PLAY" and src.tag("CARDTYPE") == "LOCATION"):
                kind = 9
            elif block == "ACTIVATE_OLD_GOD" or (source_zone == "PLAY" and
                    ((src.card_id or source_card) in OLD_GOD_CARD_IDS or
                     src.itag("ACTIVATABLE_MINION") == 1 or src.itag("OLD_GOD") == 1)):
                kind = 7
            elif source_type == "HERO_POWER":
                kind = 4
            elif block == "PLAY":
                kind = 8 if fields.get("TriggerKeyword") in ("TRADE", "TRADE_CARD", "TRADEABLE") else 1
            else:
                return
        else:
            return
        if kind != 12 and self.event_turn >= 1:
            self.event_turn_step += 1
        self._active_action_block = _ActionBlock(
            depth=self.block_depth, kind=kind, turn=self.event_turn, step=self.event_turn_step,
            actor=self.last_turn_player_id, source=src, target=dst,
            source_card=source_card, target_card=dst_fields.get("cardId", ""),
            source_player=source_player,
            target_player=dst.itag("CONTROLLER") or _to_int(dst_fields.get("player")) or target_hero_owner,
            source_zone=source_zone, target_type="HERO" if target_hero_owner else dst.tag("CARDTYPE"),
            target_zone=dst.tag("ZONE") or dst_fields.get("zone", ""),
            before=self._event_stats() if kind != 12 else None,
            from_hand=kind == 1 and self.block_depth == 1 and (src_fields.get("zone") or source_zone) == "HAND",
            played_card=normalize_card_id(src_fields.get("cardId") or src.card_id),
        )

    def _event_source_tag_change(self, entity, tag, value):
        if tag == "ZONE" and value != "PLAY":
            entity.hand_play = None
        action = self._active_action_block
        if action is None or action.kind not in (None, 1, 8) or entity.id != action.source.id:
            return
        if tag == "ZONE":
            if action.source_zone == "PLAY" and value != "PLAY":
                action.board_play_invalidated = True
            if value == "DECK" and action.source_zone in ("HAND", ""):
                action.moved_to_deck = True
            action.source_zone = value
        elif action.kind in (None, 1):
            if (tag == "IS_USING_PREPARE_OPTION" and _to_int(value) == 1
                    or tag == "PREPARE_REVEALED" and _to_int(value) != 0):
                action.used_prepare = True
            elif tag == "IS_USING_TRADE_OPTION" and _to_int(value) == 1:
                action.used_trade = True

    def _snapshot_slime_em_board(self):
        snapshot = {}
        for ent in self.entities.values():
            if (ent.tag("ZONE") == "PLAY" and ent.tag("CARDTYPE") == "MINION"
                    and ent.card_id and ent.itag("CONTROLLER") in (1, 2)
                    and not ent.itag("DORMANT") and not ent.itag("UNTOUCHABLE")):
                snapshot[ent.id] = (ent.itag("CONTROLLER"), ent.card_id, ent.itag("ZONE_POSITION", 99))
        return snapshot

    def _start_slime_em_block(self, depth, is_play):
        self._slime_em_block = {
            "depth": depth,
            "is_play": is_play,
            "snapshot": self._snapshot_slime_em_board(),
            "destroyed": set(),
            "spells": [],
        }

    def _finish_slime_em_block(self):
        slime = self._slime_em_block
        if slime is None:
            return
        self._slime_em_block = None
        for spell_eid in slime["spells"]:
            spell_ent = self.entities.get(spell_eid)
            if spell_ent is None or spell_ent.card_id != "CAP_805t":
                continue
            owner_pid = spell_ent.itag("CONTROLLER")
            if owner_pid not in (1, 2):
                continue
            captured = [
                cid for eid, (pid, cid, _pos) in sorted(
                    slime["snapshot"].items(), key=lambda item: (item[1][2], item[0])
                )
                if pid == owner_pid and eid in slime["destroyed"]
            ]
            self.captured_cards[spell_eid] = captured
            if captured:
                self.dirty = True

    def _event_block_end(self):
        action = self._active_action_block
        if self._slime_em_block is not None and self._slime_em_block["depth"] == self.block_depth:
            self._finish_slime_em_block()
        self._lash_triggers.pop(self.block_depth, None)
        if self._cthun_attack is not None and self._cthun_attack[0] == self.block_depth:
            self._cthun_attack = None
        cast = self._spell_casts.pop(self.block_depth, None)
        if cast is not None:
            self._finish_spell_cast(*cast, action)
        if action is None or action.depth != self.block_depth:
            return
        self._active_action_block = None
        self._finish_event_block(action)
        for event in action.turn_ends:
            self._record_event(*event)

    def _finish_spell_cast(self, eid, pid, action):
        spell = self.entities.get(eid)
        if spell is None or spell.tag("CARDTYPE") != "SPELL":
            return
        if (action is not None and action.source.id == eid and
                (action.kind == 8 or action.used_prepare or action.used_trade or
                 (action.moved_to_deck and spell.itag("TRADEABLE") == 1))):
            return
        pid = pid or spell.itag("CONTROLLER")
        school = spell.tag("SPELL_SCHOOL")
        school_id = SPELL_SCHOOLS.get(school, _to_int(school))
        if pid in self.spell_schools and 1 <= school_id <= 7 and school_id not in self.spell_schools[pid]:
            self.spell_schools[pid].add(school_id)
            self.dirty = True

    def _finish_event_block(self, action):
        kind = action.kind
        src = self.entities.get(action.source.id, action.source)
        dst = self.entities.get(action.target.id, action.target)
        pid = action.source_player or src.itag("CONTROLLER") or action.actor
        if pid not in (1, 2):
            return
        source_type = "HERO" if kind == 3 else src.tag("CARDTYPE")
        card = _event_card_id(src.card_id or action.source_card, source_type)
        if kind == 12:
            key = (pid, card)
            if card and key not in self.start_of_game_seen:
                self.start_of_game_seen.add(key)
                self._record_event(0, min(15, self.start_of_game_order), kind, pid, card)
                self.start_of_game_order += 1
            return
        if action.turn < 1:
            return
        if action.turn == self.event_turn and self.last_turn_player_id is None:
            self.last_turn_player_id = pid
            self._record_begun_turn(pid)
        if kind is None:
            if action.used_prepare:
                kind = 10
            elif action.used_trade or src.itag("IS_USING_TRADE_OPTION") == 1 or action.moved_to_deck:
                kind = 8
            elif (src.itag("IS_USING_PREPARE_OPTION") == 1 or src.itag("PREPARE_REVEALED")
                    or src.itag("PREPARING") or src.itag("PREPARED") or src.itag("PREPARE")
                    or self._active_attached_ids(src.id, {"JAIL_907e", "JAIL_907e02"})):
                kind = 10
            elif src.itag("TRADEABLE") == 1:
                kind = 8
            else:
                return
            self.dirty = True
        if kind == 1:
            if action.used_prepare:
                kind = 10
            elif action.used_trade or (action.moved_to_deck and src.itag("TRADEABLE") == 1):
                kind = 8
        target_pid = action.target_player or dst.itag("CONTROLLER")
        target_type = action.target_type or dst.tag("CARDTYPE")
        target_zone = action.target_zone or dst.tag("ZONE")
        target_kind = (0 if not dst.id else 1 if target_type == "HERO" else 3 if target_zone == "PLAY"
                       else 5 if target_zone == "HAND" else 6)
        secret = kind == 1 and (src.itag("SECRET") == 1 or
                  (src.tag("ZONE") == "SECRET" and src.itag("QUEST") != 1 and not src.itag("QUEST_PROGRESS_TOTAL")))
        if kind == 1 and action.from_hand and source_type != "HERO_POWER":
            played_card = action.played_card
            if (played_card and played_card not in ("UNKNOWN", "UNKNOWN_SECRET", "INVALID")
                    and (not secret or pid == self.local_player_id or src.tag("ZONE") != "SECRET")):
                self.played_cards_by_turn.setdefault((pid, action.turn), []).append((src.id, played_card))
                self.dirty = True
            if not action.board_play_invalidated and source_type == "MINION" and src.tag("ZONE") == "PLAY":
                src.hand_play = (pid, action.turn)
                self.dirty = True
        self._record_event(action.turn, action.step, kind, pid, card,
                           _event_card_id(dst.card_id or action.target_card, target_type), target_pid, target_kind,
                           secret, action.before, self._event_stats())

    def feed_line(self, line):
        """Process one Power.log line. Returns ('mulligan', payload) or ('dirty', None) or None."""
        mg = RE_GAME_PLAYER.search(line)
        if mg:
            pid = int(mg.group(1))
            pname = mg.group(2).strip()
            if pname == "UNKNOWN HUMAN PLAYER":
                self.unknown_player_id = pid
            elif pname:
                self.player_names[pname] = pid
            return None

        if (self.in_game and RE_LOCAL_SEND.search(line)
                and not RE_CHOSEN.search(line) and not RE_CHOSEN_ENTITY_ANY.search(line)):
            self.input_serial += 1
            game = self.entities.get(self.game_entity_id)
            self.turn_acted_turn = game.itag("TURN") if game is not None else 0
            return None

        chosen_entity = RE_CHOSEN_ENTITY_ANY.search(line)
        chosen = RE_CHOSEN.search(line)
        if chosen_entity and self.in_game and ("DebugPrintEntitiesChosen()" in line or "GameState.SendChoices()" in line):
            raw = chosen_entity.group(1)
            card = RE_CHOICE_CARD.search(raw)
            player = re.search(r"\bplayer=(\d+)\b", raw)
            cid = normalize_card_id(card.group(1)) if card else ""
            if not cid:
                eid_match = RE_BRACKET_ID.search(raw)
                if eid_match:
                    cid = normalize_card_id(self._get_entity(int(eid_match.group(1))).card_id)
            self._infer_local_player()
            chosen_pid = int(player.group(1)) if player else None
            if (cid and (not self.pending_choice or self.pending_choice.get("type") != "MULLIGAN")
                    and chosen_pid == self.local_player_id):
                game = self.entities.get(self.game_entity_id)
                self.last_chosen_card_id = cid
                self.last_chosen_turn = game.itag("TURN") if game is not None else self.event_turn
        if chosen:
            choice_id = int(chosen.group(1))
            if self.pending_choice and choice_id == self.pending_choice["id"]:
                self.confirmed_choice = choice_id
                self.pending_choice = None
            self.reading_mulligan_picks = (
                self.mulligan_offer is not None and choice_id == self.mulligan_offer[0]
                and "DebugPrintEntitiesChosen()" in line
            )
            if self.reading_mulligan_picks:
                self.mulligan_kept = set()
            return None

        if self.reading_mulligan_picks:
            picked = RE_CHOSEN_ENTITY.search(line)
            if picked:
                entity_id = RE_BRACKET_ID.search(picked.group(1))
                if entity_id:
                    self.mulligan_kept.add(int(entity_id.group(1)))
                return None
            self.reading_mulligan_picks = False

        mc = RE_CHOICES.search(line)
        if mc:
            return self._feed_choice(mc.group(1).strip()) if self.in_game else None

        mo = RE_OPTIONS.search(line)
        if mo:
            if self.in_game:
                self._feed_option(mo.group(1).strip())
            return None

        if self.in_game:
            mcb = RE_CHOICE_BEGIN.search(line)
            if mcb and self.pending_choice and int(mcb.group(1)) == self.pending_choice["id"]:
                if self.pending_choice.get("shown_at") is None:
                    self.pending_choice["shown_at"] = time.monotonic()
                return None
            mts = RE_TASK_START.search(line)
            if mts:
                self.has_task_list_stream = True
                self.active_task_list = int(mts.group(1))
                self.last_task_list_activity_at = time.monotonic()
                return None
            mte = RE_TASK_END.search(line)
            if mte:
                self.has_task_list_stream = True
                now = self.last_task_list_activity_at = time.monotonic()
                tid = int(mte.group(1))
                if self.active_task_list == tid:
                    self.active_task_list = None
                if tid > self.last_ended_task_list:
                    self.last_ended_task_list = tid
                if (self.pending_choice and self.pending_choice.get("type") == "GENERAL"
                        and self.pending_choice.get("task_list")
                        and tid >= self.pending_choice["task_list"]
                        and self.pending_choice.get("shown_at") is None):
                    self.pending_choice["shown_at"] = now
                if self.mulligan_client_ready_at is None and (
                    self.mulligan_task_list_seen
                    or (self.mulligan_task_list_id is not None and tid >= self.mulligan_task_list_id)
                ):
                    self.mulligan_client_ready_at = now
                if (self.active_task_list is None and self.visual_step == "MAIN_ACTION"
                        and self.visual_main_action_seen_turn > 0
                        and self.visual_turn_ready_turn != self.visual_main_action_seen_turn):
                    self.visual_turn_ready_turn = self.visual_main_action_seen_turn
                    self.visual_turn_ready_at = now
                self._stamp_visual_action_ready(now)
                return None
            mtp = RE_TASK_POWER.search(line)
            if mtp:
                self.has_task_list_stream = True
                now = self.last_task_list_activity_at = time.monotonic()
                mtc = RE_TAG_CHANGE.match(mtp.group(1).strip())
                if mtc:
                    raw_ent, tag, val = mtc.groups()
                    eid = self._resolve_entity_ref(raw_ent)
                    if eid is not None and tag == "NUM_OPTIONS_PLAYED_THIS_TURN":
                        game = self.entities.get(self.game_entity_id)
                        turn = self.visual_turn if self.visual_turn > 0 else (game.itag("TURN") if game else 0)
                        self.has_visual_options_stream = True
                        self.visual_num_options_by_eid[eid] = (turn, _to_int(val))
                    elif eid == self.game_entity_id:
                        if tag == "TURN":
                            self.visual_turn = _to_int(val)
                        elif tag == "STEP":
                            self.has_visual_step_stream = True
                            self.visual_step = val
                            if val == "MAIN_ACTION":
                                game = self.entities.get(self.game_entity_id)
                                self.visual_main_action_seen_turn = (
                                    self.visual_turn if self.visual_turn > 0
                                    else (game.itag("TURN") if game is not None else 0)
                                )
                    elif (tag == "MULLIGAN_STATE" and val == "INPUT"
                            and eid is not None and eid == self.players.get(self.local_player_id)):
                        self.mulligan_task_list_seen = True
                self._stamp_visual_action_ready(now)
                return None

        mp = RE_POWER.search(line)
        if not mp:
            return None
        body = mp.group(1).strip()
        if not body:
            return None

        if body == "CREATE_GAME":
            self.reset()
            self.in_game = True
            return ("game_start", None)

        if not self.in_game:
            return None

        # Capture official Chinese card names straight from Power.log!
        for nm, cid in RE_ENTITY_NAME_CARD.findall(body):
            if cid and nm and not nm.startswith("UNKNOWN"):
                self.live_names[cid] = nm

        if body.startswith("BLOCK_START"):
            if self.block_depth == 0:
                self.options_id = None
            self.block_depth += 1
            self._event_block_start(body)
            self.current_entity = None
            return None
        if body == "BLOCK_END":
            self._event_block_end()
            self.block_depth = max(0, self.block_depth - 1)
            self.current_entity = None
            return ("block_end", None) if (self.dirty and self.block_depth == 0) else None

        m = RE_GAME_ENTITY.match(body)
        if m:
            eid = int(m.group(1))
            self.game_entity_id = eid
            self.current_entity = self._get_entity(eid)
            return None

        m = RE_PLAYER.match(body)
        if m:
            eid, pid = int(m.group(1)), int(m.group(2))
            self.players[pid] = eid
            self.current_entity = self._get_entity(eid)
            self.current_entity.tags["PLAYER_ID"] = str(pid)
            return None

        m = RE_FULL_ENTITY.match(body)
        if m:
            eid = int(m.group(1) or m.group(2))
            cid = normalize_card_id(m.group(3))
            e = self._get_entity(eid)
            if cid:
                e.card_id = cid
                if cid == "CAP_805t" and self._slime_em_block is not None and eid not in self._slime_em_block["spells"]:
                    self._slime_em_block["spells"].append(eid)
            ref_fields = dict(RE_BLOCK_REF_FIELD.findall(body.split(" CardID=", 1)[0])) if m.group(2) else {}
            self._observe_progress_entity(e, ref_player=_to_int(ref_fields.get("player")),
                                          ref_zone=ref_fields.get("zone", ""))
            self.current_entity = e
            self.dirty = True
            return None

        m = RE_SHOW_ENTITY.match(body)
        if m:
            eid = int(m.group(1) or m.group(2))
            cid = normalize_card_id(m.group(3))
            e = self._get_entity(eid)
            ref = re.search(r"Entity=(\[.*?\])", body)
            ref_text = ref.group(1) if ref else ""
            header_zone = re.search(r"\bzone=(\w+)", ref_text)
            header_player = re.search(r"\bplayer=(\d+)\b", ref_text)
            e.show_prev_zone = e.tag("ZONE") or (header_zone.group(1) if header_zone else "")
            e.show_header_player = _to_int(header_player.group(1)) if header_player else 0
            if cid and cid != e.card_id:
                e.tags.pop("TAG_SCRIPT_DATA_ENT_1", None)
                e.tags.pop("TAG_SCRIPT_DATA_NUM_1", None)
            if cid:
                e.card_id = cid
                if cid == "CAP_805t" and self._slime_em_block is not None and eid not in self._slime_em_block["spells"]:
                    self._slime_em_block["spells"].append(eid)
                action = self._active_action_block
                if (cid == "CAP_805" and self._slime_em_block is None
                        and action is not None and action.kind == 1 and action.source.id == eid):
                    self._start_slime_em_block(action.depth, is_play=True)
                if (action is not None and action.from_hand and action.source.id == eid
                        and not action.board_play_invalidated and not action.played_card):
                    action.played_card = cid
            self._observe_progress_entity(e, ref_player=e.show_header_player,
                                          ref_zone=header_zone.group(1) if header_zone else "")
            self.current_entity = e
            self.dirty = True
            self._infer_local_player()
            return None

        m = RE_CHANGE_ENTITY.match(body)
        if m:
            eid = int(m.group(1) or m.group(2))
            cid = normalize_card_id(m.group(3))
            e = self._get_entity(eid)
            e.hand_play = None
            action = self._active_action_block
            if action is not None and action.source.id == eid:
                action.board_play_invalidated = True
            if e.tag("ZONE") == "PLAY" and e.tag("CARDTYPE") in ("", "MINION"):
                e.tags["NUM_TURNS_IN_PLAY"] = "0"
            # Clear transient attributes from the previous card form while keeping zone/position/controller.
            for stale_tag in (
                "TAUNT", "DIVINE_SHIELD", "FROZEN", "STEALTH", "CANT_BE_DAMAGED", "SILENCED",
                "DORMANT", "REBORN", "RUSH", "CHARGE", "WINDFURY", "LIFESTEAL", "POISONOUS",
                "SPELLPOWER", "DAMAGE", "EXHAUSTED", "LOCATION_ACTION_COOLDOWN", "DURABILITY",
                 "ATK", "HEALTH", "TAG_SCRIPT_DATA_NUM_1", "TAG_SCRIPT_DATA_ENT_1", "TAG_SCRIPT_DATA_NUM_2",
                "CANT_PLAY", "LITERALLY_UNPLAYABLE", "UNPLAYABLE_VISUALS", "CANT_ATTACK",
                "PREPARE", "PREPARING", "PREPARED", "TRADEABLE", "DECK_ACTION_COST",
                "IS_USING_PREPARE_OPTION", "IS_USING_TRADE_OPTION", "PREPARE_REVEALED",
            ):
                e.tags.pop(stale_tag, None)
            if cid:
                e.card_id = cid
            if cid != "CAP_805t":
                self.captured_cards.pop(eid, None)
            self._observe_progress_entity(e)
            self.current_entity = e
            self.dirty = True
            self._infer_local_player()
            return None

        m = RE_HIDE_ENTITY.match(body)
        if m:
            eid = int(m.group(1) or m.group(2))
            e = self._get_entity(eid)
            e.tags[m.group(3)] = m.group(4)
            self._event_source_tag_change(e, m.group(3), m.group(4))
            self._observe_progress_entity(e, m.group(3))
            self.current_entity = None
            self.dirty = True
            return None

        m = RE_TAG_CHANGE.match(body)
        if m:
            raw_ent, tag, val = m.group(1), m.group(2), m.group(3)
            eid = self._resolve_entity_ref(raw_ent)
            if eid is None and not raw_ent.startswith("[") and raw_ent not in ("GameEntity", "UNKNOWN HUMAN PLAYER"):
                # Real player display name seen for the first time (e.g. opponent BattleTag resolving after UNKNOWN HUMAN PLAYER)
                if self.unknown_player_id is not None and self.unknown_player_id not in self.player_names.values():
                    pid = self.unknown_player_id
                    self.player_names[raw_ent] = pid
                    eid = self.players.get(pid)
                else:
                    for pid, peid in self.players.items():
                        if pid not in self.player_names.values():
                            self.player_names[raw_ent] = pid
                            eid = peid
                            break
            if eid is not None:
                e = self._get_entity(eid)
                prev_val = e.tags.get(tag)
                ref_fields = dict(RE_BLOCK_REF_FIELD.findall(raw_ent))
                ref_player = _to_int(ref_fields.get("player"))
                self._record_burn(e, prev_val or ref_fields.get("zone", ""), val, ref_player)
                e.tags[tag] = val
                if tag == "ZONE" and val == "DECK":
                    e.was_burned = False
                if tag == "ZONE" and val in ("GRAVEYARD", "REMOVEDFROMGAME"):
                    self.captured_cards.pop(eid, None)
                if (self._slime_em_block is not None and eid in self._slime_em_block["snapshot"]
                        and ((tag == "TO_BE_DESTROYED" and _to_int(val) == 1)
                             or (tag == "ZONE" and val == "GRAVEYARD"))):
                    self._slime_em_block["destroyed"].add(eid)
                self._event_source_tag_change(e, tag, val)
                self._observe_progress_entity(e, tag, ref_fields.get("cardId", ""), ref_player, ref_fields.get("zone", ""))
                if tag in ("CURRENT_PLAYER", "STEP", "TURN") and val != prev_val:
                    self.options_id = None
                if tag == "TURN" and eid == self.game_entity_id:
                    self.own_gained_armor_this_turn = False
                    self._event_turn_advance(_to_int(val))
                if tag == "CURRENT_PLAYER" and val == "1":
                    self._note_current_player(e)
                if (tag == "STEP" and val == "MAIN_ACTION" and eid == self.game_entity_id
                        and self.last_turn_player_id is None):
                    # An extra turn can keep the same CURRENT_PLAYER tag.
                    current = [self.entities[peid] for peid in self.players.values()
                               if self.entities[peid].itag("CURRENT_PLAYER") == 1]
                    if len(current) == 1:
                        self._note_current_player(current[0])
                if self.local_player_id is not None:
                    own_peid = self.players.get(self.local_player_id)
                    own_hero_eid = self._get_entity(own_peid).itag("HERO_ENTITY") if own_peid else None
                    if tag == "ARMOR" and eid == own_hero_eid and _to_int(val) > _to_int(prev_val):
                        self.own_gained_armor_this_turn = True
                    elif tag == "ARMOR_GAINED_THIS_GAME" and eid == own_peid and _to_int(val) > _to_int(prev_val):
                        self.own_gained_armor_this_turn = True
                    elif tag == "POWERED_UP" and e.card_id == "BE_559" and e.itag("CONTROLLER") == self.local_player_id and _to_int(val) == 1:
                        self.own_gained_armor_this_turn = True
                if tag in ("ZONE", "CONTROLLER", "DAMAGE", "ARMOR", "RESOURCES_USED", "RESOURCES", "TEMP_RESOURCES", "CURRENT_PLAYER", "STEP", "EXHAUSTED", "NUM_ATTACKS_THIS_TURN", "ATK", "HEALTH", "COST", "QUEST_PROGRESS", "LOCATION_ACTION_COOLDOWN", "DURABILITY", "DIVINE_SHIELD", "TAUNT", "FROZEN", "DORMANT", "TAG_SCRIPT_DATA_NUM_1", "451", "TAG_SCRIPT_DATA_ENT_1", "LITERALLY_UNPLAYABLE",
                           "SCORE_VALUE_1", "SCORE_VALUE_2", "452", "DORMANT_AWAKEN_CONDITION_ENCHANT", "1512",
                           "CANT_PLAY", "UNPLAYABLE_VISUALS", "CANT_ATTACK", "PREPARE", "PREPARING",
                           "PREPARED", "TRADEABLE", "DECK_ACTION_COST", "ATTACHED", "NUM_TURNS_IN_PLAY",
                           "ATTACKABLE_BY_RUSH", "JUST_PLAYED", "POWERED_UP",
                           "NUM_SPELLS_PLAYED_THIS_GAME", "1780"):
                    self.dirty = True
            self.current_entity = None
            self._infer_local_player()
            if tag == "STATE" and val == "COMPLETE":
                self.in_game = False
                return ("game_over", None)
            return None

        m = RE_TAG_LINE.match(body)
        if m and self.current_entity is not None:
            tname, tval = m.group(1), m.group(2)
            self._record_burn(self.current_entity, self.current_entity.show_prev_zone, tval,
                              self.current_entity.show_header_player)
            self.current_entity.tags[tname] = tval
            if tname == "ZONE" and tval == "DECK":
                self.current_entity.was_burned = False
            if tname == "ZONE":
                self.current_entity.show_prev_zone = tval
            self._event_source_tag_change(self.current_entity, tname, tval)
            if tname == "TURN" and self.current_entity.id == self.game_entity_id:
                self._event_turn_advance(_to_int(tval))
            if tname == "CURRENT_PLAYER" and tval == "1":
                self._note_current_player(self.current_entity)
            self._observe_progress_entity(self.current_entity, tname, ref_player=self.current_entity.show_header_player,
                                          ref_zone=self.current_entity.show_prev_zone)
            self._infer_local_player()
            return None

        return None

    def _feed_option(self, body):
        header = re.fullmatch(r"id=(\d+)", body)
        if header:
            self.options_id = int(header.group(1))
            self.options = {}
            self.option_entries = {}
            self.option_entry = None
            self.sub_options = {}
            self.sub_option_entry = None
            return
        if self.options_id is None:
            return
        option = RE_OPTION.match(body)
        if option:
            kind, entity, error = option.groups()
            source = self._resolve_entity_ref(entity) if kind == "POWER" else 0
            self.option_entry = None
            self.sub_option_entry = None
            if source is not None:
                key = (kind, source)
                self.option_entries.setdefault(key, []).append((error, set()))
                self.option_entry = key
                existing = self.options.get(key)
                if existing is None or existing[0] != "NONE":
                    self.options[key] = (error, set())
            return
        sub = RE_SUB_OPTION.match(body)
        if sub:
            targets = set()
            self.sub_option_entry = targets
            if (self.option_entry and self.option_entry[0] == "POWER"
                    and self.options[self.option_entry][0] == self.option_entries[self.option_entry][-1][0]):
                main_eid = self.option_entry[1]
                index, raw_ent, error = sub.groups()
                sub_eid = self._resolve_entity_ref(raw_ent)
                mcard = RE_CHOICE_CARD.search(raw_ent)
                card_id = normalize_card_id(
                    mcard.group(1) if mcard else (self.entities[sub_eid].card_id if sub_eid in self.entities else "")
                )
                if sub_eid and card_id:
                    self._get_entity(sub_eid).card_id = card_id
                self.sub_options.setdefault(main_eid, {})[int(index)] = (card_id, error, targets)
            return
        if body.lower().startswith("suboption "):
            self.sub_option_entry = set()
            return
        target = RE_OPTION_TARGET.match(body)
        if target and target.group(2) == "NONE":
            target_id = self._resolve_entity_ref(target.group(1))
            if target_id:
                if self.sub_option_entry is not None:
                    self.sub_option_entry.add(target_id)
                elif self.option_entry is not None:
                    error, targets = self.option_entries[self.option_entry][-1]
                    targets.add(target_id)
                    legacy_error, legacy_targets = self.options[self.option_entry]
                    if error == legacy_error:
                        legacy_targets.add(target_id)

    def _feed_choice(self, body):
        m = RE_CHOICE_HDR.match(body)
        if m:
            raw_task_list = m.group(3)
            self.pending_choice = {
                "id": int(m.group(1)),
                "player": m.group(2).strip(),
                "task_list": int(raw_task_list) if raw_task_list and raw_task_list.isdigit() else None,
                "type": m.group(4),
                "count_max": int(m.group(5)) if m.group(5) else 3,
                "source_card_id": "",
                "source_entity_id": None,
                "entities": [],
                "discover_layout": True,
                "effect_card_id": "",
                "created_at": time.monotonic(),
            }
            count_min = re.search(r"\bCountMin=(\d+)\b", body)
            self.pending_choice["count_min"] = int(count_min.group(1)) if count_min else None
            game = self.entities.get(self.game_entity_id)
            current_turn = game.itag("TURN") if game is not None else self.event_turn
            if (self.pending_choice["type"] == "TARGET"
                    and self.last_chosen_turn == current_turn):
                self.pending_choice["effect_card_id"] = self.last_chosen_card_id
            return None
        if not self.pending_choice:
            return None
        ms = RE_CHOICE_SRC.match(body)
        if ms:
            src_raw = ms.group(1)
            self.pending_choice["source_entity_id"] = self._resolve_entity_ref(src_raw)
            source = self.entities.get(self.pending_choice["source_entity_id"])
            if source and source.card_id:
                self.pending_choice["source_card_id"] = normalize_card_id(source.card_id)
            mcid = re.search(r"cardId=(\S+)", src_raw)
            if mcid and not self.pending_choice["source_card_id"]:
                self.pending_choice["source_card_id"] = normalize_card_id(mcid.group(1))
            return None
        me = RE_CHOICE_ENT.match(body)
        if not me:
            return None
        ref = me.group(2)
        entity_id = RE_BRACKET_ID.search(ref)
        if not entity_id:
            return None
        eid = int(entity_id.group(1))
        entity = self._get_entity(eid)
        card = RE_CHOICE_CARD.search(ref)
        # Choice references can retain pre-Rewind card IDs after FULL_ENTITY updates.
        cid = normalize_card_id(entity.card_id)
        if not cid and card:
            cid = normalize_card_id(card.group(1))
            entity.card_id = cid
        if cid in CTHUN_ABILITIES and self._lash_triggers:
            self._observe_lash(entity.itag("CONTROLLER"))
        if self.pending_choice["type"] == "MULLIGAN":
            choice = self.pending_choice
            player = re.search(r"\bplayer=(\d+)\b", ref)
            choice_pid = int(player.group(1)) if player else self.player_names.get(choice["player"])
            if choice_pid is None:
                choice_pid = self._get_entity(eid).itag("CONTROLLER")
            choice["entities"].append((eid, cid))
            self._infer_local_player()
            count_max = choice["count_max"]
            if len(choice["entities"]) != count_max or choice_pid != self.local_player_id or not choice_pid:
                return None
            offered = [
                {"entityId": i, "cardId": c, "cost": self._get_entity(i).itag("COST")}
                for i, c in choice["entities"] if c and not is_coin_card(c)
            ]
            has_coin = count_max >= 5 or len(offered) == 4 or any(is_coin_card(c) for _, c in choice["entities"])
            if not self.mulligan_emitted and len(offered) in (3, 4):
                self.mulligan_emitted = True
                self.mulligan_task_list_id = choice.get("task_list")
                request = self.build_mulligan_request(offered, has_coin)
                if len(offered) == (4 if has_coin else 3):
                    self.mulligan_offer = (choice["id"], request)
                return ("mulligan", request)
        elif self.pending_choice["type"] == "GENERAL":
            choice_pid = self.player_names.get(self.pending_choice["player"])
            if choice_pid is None:
                player = re.search(r"\bplayer=(\d+)\b", ref)
                choice_pid = int(player.group(1)) if player else self._get_entity(eid).itag("CONTROLLER")
            if choice_pid == self.local_player_id and cid and all(i != eid for i, _ in self.pending_choice["entities"]):
                # Discover popups can offer cards from SETASIDE, DECK (e.g. Xavius/Dredge), HAND, or GRAVEYARD;
                # Rewind tokens use buttons, not the Discover card layout.
                if (cid in ("TIME_000ta", "TIME_000tb") or re.search(r"\bzone=PLAY\b", ref)
                        or int(me.group(1)) != len(self.pending_choice["entities"])):
                    self.pending_choice["discover_layout"] = False
                self.pending_choice["entities"].append((eid, cid))
                return ("choice_update", None)
        elif self.pending_choice["type"] == "TARGET":
            choice_pid = self.player_names.get(self.pending_choice["player"])
            if choice_pid == self.local_player_id and all(i != eid for i, _ in self.pending_choice["entities"]):
                self.pending_choice["entities"].append((eid, cid))
                return ("choice_update", None)
        return None

    def _dark_gift_card_id(self, entity):
        dg_eid = entity.itag("DARK_GIFT_ENTITY")
        if dg_eid:
            dg_ent = self.entities.get(dg_eid)
            if dg_ent and dg_ent.card_id:
                return dg_ent.card_id
        for other in self.entities.values():
            if other.itag("ATTACHED") != entity.id or other.tag("ZONE") != "PLAY":
                continue
            if other.itag("IS_NIGHTMARE_BONUS") == 1 or other.card_id.startswith("EDR_100t"):
                creator = self.entities.get(other.itag("CREATOR"))
                if creator and creator.card_id:
                    return creator.card_id
                cid = other.card_id
                return cid[:-1] if cid.endswith("e") else cid
        return ""

    def _attached_enchantment_ids(self, entity):
        attached = (
            other for other in self.entities.values()
            if other.card_id and other.tag("CARDTYPE") == "ENCHANTMENT"
            and other.tag("ZONE") == "PLAY" and other.itag("ATTACHED") == entity.id
        )
        return [other.card_id for other in sorted(attached, key=lambda other: other.id)]

    def _attached_dormant_turns(self, entity):
        """Return the remaining timer from a live dormant-condition enchantment."""
        turns = 0
        for other in self.entities.values():
            if (not other.card_id or other.tag("CARDTYPE") != "ENCHANTMENT"
                    or other.tag("ZONE") != "PLAY" or other.itag("ATTACHED") != entity.id):
                continue
            if not (other.card_id in {"JAIL_850e", "JAIL_997e3"} or other.itag("DORMANT") == 1
                    or other.itag("DORMANT_AWAKEN_CONDITION_ENCHANT") == 1 or other.itag("1512") == 1):
                continue
            total = max(other.itag("SCORE_VALUE_1"), other.itag("451"))
            elapsed = max(other.itag("SCORE_VALUE_2"), other.itag("452"))
            if total > 0:
                timer = max(0, total - elapsed)
            else:
                timer = max(other.itag("TAG_SCRIPT_DATA_NUM_1"), other.itag("DORMANT"))
            turns = max(turns, timer)
        return turns

    def _active_attached_ids(self, entity_id, card_ids):
        if not entity_id:
            return set()
        return {
            e.card_id for e in self.entities.values()
            if e.card_id in card_ids and e.tag("ZONE") == "PLAY" and e.itag("ATTACHED") == entity_id
        }

    def _hand_action_state(self, entity):
        attached = self._active_attached_ids(entity.id, HAND_LOCK_ENCHANTMENTS | PREPARE_ENCHANTMENTS)
        lock = min(attached & HAND_LOCK_ENCHANTMENTS, default="")
        # Arrival effects can restrict the whole hand via an enchantment on the player.
        owner = self.players.get(entity.itag("CONTROLLER"))
        arrival = self._active_attached_ids(owner, ARRIVAL_LOCKS)
        arrival_locked = any(
            entity.tag("CARDTYPE") not in ("", ARRIVAL_LOCKS[card_id]) for card_id in arrival
        )
        preparing = bool(entity.itag("PREPARING") or "JAIL_907e02" in attached)
        prepared = bool(entity.itag("PREPARED") or preparing or "JAIL_907e" in attached)
        entries = self.option_entries.get(("POWER", entity.id), ()) if self.options_id is not None else ()
        client_locked = bool(entries) and all(error in PLAY_LOCK_ERRORS for error, _ in entries)
        return {
            "cantPlay": (
                entity.itag("LITERALLY_UNPLAYABLE") == 1 or entity.itag("CANT_PLAY") == 1
                or preparing or bool(lock) or arrival_locked or client_locked
            ),
            "lockEnchantment": lock,
            "prepare": (bool(entity.itag("PREPARE") or "CAP_407e" in attached)
                        and not prepared and not client_locked),
            "preparing": preparing,
            "prepared": prepared,
            "tradeable": entity.itag("TRADEABLE") != 0 and not client_locked,
        }

    def _cant_attack(self, entity):
        return entity.itag("CANT_ATTACK") == 1 or bool(self._active_attached_ids(entity.id, SLEEP_ENCHANTMENTS))

    def _available_mana(self, pid):
        player = self.entities.get(self.players.get(pid))
        if player is None or not player.tag("RESOURCES"):
            return None
        # RESOURCES_USED already includes the crystals locked by overload.
        return player.itag("RESOURCES") + player.itag("TEMP_RESOURCES") - player.itag("RESOURCES_USED")

    def _play_blocked_by_other_option(self, entity, errors, targets):
        pid = entity.itag("CONTROLLER") or self.local_player_id or 1
        if errors & (PLAY_LOCK_ERRORS | {"REQ_SECRET_CAP", "REQ_UNIQUE_SECRET"}):
            return True
        if "REQ_TARGET_TO_PLAY" in errors and not targets:
            return True
        if "REQ_ENOUGH_MANA" in errors:
            mana = self._available_mana(pid)
            if mana is None or not entity.tag("COST") or entity.itag("COST") > mana:
                return True
        if "REQ_MINION_CAP" in errors:
            occupied = sum(e.itag("CONTROLLER") == pid and e.tag("ZONE") == "PLAY"
                           and e.tag("CARDTYPE") in ("MINION", "LOCATION") for e in self.entities.values())
            return occupied >= 7
        return False

    def _stored_spell_card_id(self, entity):
        if entity.card_id not in ("BE_055t", "MEND_046t"):
            return ""
        spell_eid = entity.itag("TAG_SCRIPT_DATA_ENT_1") or entity.itag("TAG_SCRIPT_DATA_NUM_1")
        if spell_eid:
            spell_ent = self.entities.get(spell_eid)
            if spell_ent and spell_ent.card_id:
                return spell_ent.card_id
        return ""

    def _captured_card_ids(self, entity):
        if entity.card_id != "CAP_805t":
            return []
        attached = []
        for other in sorted(self.entities.values(), key=lambda item: item.id):
            if (other.card_id == "CAP_805e" and other.tag("ZONE") in ("PLAY", "SETASIDE", "HAND")
                    and other.itag("ATTACHED") == entity.id):
                ref_eid = other.itag("TAG_SCRIPT_DATA_ENT_1")
                ref_ent = self.entities.get(ref_eid) if ref_eid else None
                if ref_ent is not None and ref_ent.card_id and ref_ent.tag("CARDTYPE") in ("", "MINION"):
                    attached.append(ref_ent.card_id)
        if attached:
            return attached
        return list(self.captured_cards.get(entity.id, ()))

    def _add_assemble_choice_layout(self, req):
        source = self.entities.get(self.pending_choice.get("source_entity_id"))
        target_id = source.itag("ASSEMBLE_TARGET") if source else 0
        options = req["choiceOptions"]
        markers = [
            tuple(any(self.entities[opt["entityId"]].itag(tag) == 1 for tag in tags)
                  for tags in _ASSEMBLE_HALF_TAGS)
            for opt in options
        ]
        if target_id <= 0 and not any(any(pair) for pair in markers):
            return False

        req["choiceLayout"] = "assemble"
        body = self.entities.get(target_id) if target_id > 0 else None
        if body is not None:
            req["assembleBodyCardId"] = body.card_id
            req["assembleTarget"] = {
                "entityId": body.id, "cardId": body.card_id,
                "cost": body.itag("COST"), "attack": body.itag("ATK"), "health": body.itag("HEALTH"),
            }

        # Retail marks the opposite half from the slot the user clicks.
        slots = [None if first == second else ("first" if second else "second")
                 for first, second in markers]
        sides = ("left", "right")
        donors = list(dict.fromkeys(opt["cardId"] for opt in options))
        split = None
        if len(donors) == 1 and None not in slots:
            # Top then bottom is the only way to continue within a column.
            restarts = [i for i, pair in enumerate(zip(slots, slots[1:]), start=1)
                        if pair != ("first", "second")]
            if len(restarts) <= 1:
                split = restarts[0] if restarts else len(slots)

        for index, (opt, slot) in enumerate(zip(options, slots)):
            if len(donors) == 2:
                side = sides[donors.index(opt["cardId"])]
            elif split is not None:
                side = "left" if index < split else "right"
            else:
                side = None
            opt["assembleSide"] = side
            opt["assembleSlot"] = slot
        return True

    def build_choice_request(self):
        if not self.pending_choice or not self.pending_choice["entities"]:
            return None
        req = self.build_advise_request()
        req["type"] = "choose"
        req["choiceSource"] = self.pending_choice.get("source_card_id", "")
        req["choiceSourceEntityId"] = self.pending_choice.get("source_entity_id") or 0
        req["choiceType"] = self.pending_choice.get("type", "GENERAL")
        req["choiceEffect"] = self.pending_choice.get("effect_card_id", "")
        opts = []
        for eid, cid in self.pending_choice["entities"]:
            e = self._get_entity(eid)
            opts.append({
                "entityId": eid,
                "cardId": cid,
                "cost": e.itag("COST"),
                "attack": e.itag("ATK"),
                "health": e.itag("HEALTH"),
                "darkGiftCardId": self._dark_gift_card_id(e),
            })
        req["choiceOptions"] = opts
        if req["choiceType"] == "GENERAL" and self._add_assemble_choice_layout(req):
            return req
        return req

    def is_our_main_turn(self):
        if not self.in_game or self.local_player_id is None:
            return False
        g = self.entities.get(self.game_entity_id)
        if g is None or g.tag("STEP") != "MAIN_ACTION":
            return False
        peid = self.players.get(self.local_player_id)
        if peid is None:
            return False
        return self.entities.get(peid, EntityState(0)).itag("CURRENT_PLAYER") == 1

    def _mulligan_input(self):
        player = self.entities.get(self.players.get(self.local_player_id))
        game = self.entities.get(self.game_entity_id)
        return bool(self.in_game and game and player and game.tag("STEP") == "BEGIN_MULLIGAN"
                    and player.tag("MULLIGAN_STATE") == "INPUT")

    def choice_wait_remaining(self, now, settle_delay=None):
        """Return seconds left before the choice animation settles, or 0.0 when ready."""
        choice = self.pending_choice
        if not choice or choice.get("type") not in ("GENERAL", "TARGET"):
            return 0.0
        shown_at = choice.get("shown_at")
        if shown_at is None:
            shown_at = choice.get("created_at")
        if shown_at is None:
            return 0.0
        if choice["type"] == "TARGET":
            settle_delay = 0.35 if settle_delay is None else min(float(settle_delay), 0.35)
        elif settle_delay is None:
            slow_discover = choice.get("source_card_id") == "EDR_102t" or len(choice.get("entities") or ()) >= 4
            settle_delay = 1.65 if slow_discover else 1.25
        return max(0.0, shown_at + settle_delay - now)

    def client_animations_idle(self):
        return not self.has_task_list_stream or self.active_task_list is None

    def turn_start_wait_remaining(self, now, settle_delay=2.20):
        """Return seconds until turn-start animations settle, or None before visual readiness."""
        if not self.has_visual_step_stream or not self.is_our_main_turn():
            return 0.0
        turn = self.entities[self.game_entity_id].itag("TURN")
        if turn <= 0 or self.turn_acted_turn == turn:
            return 0.0
        player = self.entities.get(self.players.get(self.local_player_id))
        if player is not None and player.itag("NUM_OPTIONS_PLAYED_THIS_TURN") > 0:
            return 0.0
        if (self.active_task_list is not None or self.visual_turn < turn
                or self.visual_step != "MAIN_ACTION" or self.visual_turn_ready_turn < turn
                or self.visual_turn_ready_at is None):
            return None
        return max(0.0, self.visual_turn_ready_at + float(settle_delay) - now)

    def _action_animation_key(self):
        if not self.has_visual_options_stream or not self.is_our_main_turn():
            return None
        turn = self.entities[self.game_entity_id].itag("TURN")
        player = self.entities[self.players[self.local_player_id]]
        count = player.itag("NUM_OPTIONS_PLAYED_THIS_TURN")
        return (turn, count) if turn > 0 and count > 0 else None

    def _visual_action_caught_up(self, key):
        eid = self.players[self.local_player_id]
        return self.active_task_list is None and self.visual_num_options_by_eid.get(eid, (0, 0)) >= key

    def _stamp_visual_action_ready(self, now):
        if self.active_task_list is not None:
            return
        key = self._action_animation_key()
        if key is not None and self.visual_action_ready_key != key and self._visual_action_caught_up(key):
            self.visual_action_ready_key = key
            self.visual_action_ready_at = now

    def action_animation_wait_remaining(self, now, settle_delay=0.65, stale_timeout=6.0):
        """Return seconds until the last action settles, or None while visuals lag."""
        if self.pending_choice is not None:
            return 0.0
        key = self._action_animation_key()
        if key is None:
            return 0.0
        if not self._visual_action_caught_up(key):
            if (self.active_task_list is None and self.last_task_list_activity_at is not None
                    and now - self.last_task_list_activity_at >= float(stale_timeout)):
                return 0.0
            return None
        if self.visual_action_ready_key != key or self.visual_action_ready_at is None:
            return 0.0
        return max(0.0, self.visual_action_ready_at + float(settle_delay) - now)

    def mulligan_wait_remaining(self, now, override_delay=None):
        """Return seconds left before Mulligan UI is ready, 0.0 when ready, or None while intro is running."""
        if not self.mulligan_offer:
            return None
        if not self.has_task_list_stream:
            return 0.0
        if self.active_task_list is not None or self.mulligan_client_ready_at is None:
            return None
        req = self.mulligan_offer[1]
        if override_delay is not None:
            delay = float(override_delay)
        else:
            delay = 21.5 if req.get("hasCoin") else 20.5
        return max(0.0, self.mulligan_client_ready_at + delay - now)

    def advisor_request(self):
        if self.mulligan_offer and self.mulligan_kept is None and self._mulligan_input():
            return self.mulligan_offer[1]
        if not self.is_our_main_turn():
            return None
        if not self.client_animations_idle():
            return None
        choice = self.pending_choice
        if choice and choice["type"] == "GENERAL":
            if self.has_task_list_stream and choice.get("task_list") and self.last_ended_task_list < choice["task_list"]:
                return None
            if (choice["count_min"], choice["count_max"]) == (1, 1):
                req = self.build_choice_request()
                if req and (req.get("choiceLayout") == "assemble" or choice["discover_layout"]):
                    return req
            return None
        if choice and choice["type"] == "TARGET":
            if (choice.get("count_min"), choice.get("count_max")) == (1, 1) and choice.get("entities"):
                if choice.get("task_list") and self.has_task_list_stream and self.last_ended_task_list < choice["task_list"]:
                    return None
                if choice.get("task_list") and self.active_task_list is not None:
                    return None
                return self.build_choice_request()
            return None
        if self.block_depth or self.options_id is None:
            return None
        request = self.build_advise_request()
        hand = request["ownHand"]
        if [card["zonePosition"] for card in hand] != list(range(1, len(hand) + 1)):
            return None
        return request

    def advisor_choice_id(self, request):
        if request["type"] == "mulligan":
            return self.mulligan_offer[0]
        if request["type"] == "choose":
            return self.pending_choice["id"]
        return self.options_id

    def allows_advice(self, step):
        if self.options_id is None:
            return False
        kind = step["type"]
        if kind == "END_TURN":
            # The client logs INVALID as the placeholder for its END_TURN row.
            return ("END_TURN", 0) in self.options
        source_id = step.get("sourceEntityId")
        entries = self.option_entries.get(("POWER", source_id), ())
        legal_targets = [targets for error, targets in entries if error == "NONE"]
        if not legal_targets:
            return False
        ent = self.entities.get(source_id)
        target_id = step.get("targetEntityId", 0)
        if kind in ("PREPARE_CARD", "TRADE_CARD"):
            if (ent is None or ent.tag("ZONE") != "HAND" or target_id
                    or ent.itag("LITERALLY_UNPLAYABLE") != 0 or ent.itag("CANT_PLAY") != 0
                    or all(legal_targets)):
                return False
            state = self._hand_action_state(ent)
            pid = ent.itag("CONTROLLER") or self.local_player_id or 1
            mana = self._available_mana(pid)
            if mana is not None and mana < ent.itag("DECK_ACTION_COST", 1):
                return False
            if kind == "PREPARE_CARD":
                return state["prepare"] and ent.itag("COST", 1) >= 1
            return state["tradeable"] and any(
                e.tag("ZONE") == "DECK" and e.itag("CONTROLLER") == pid for e in self.entities.values()
            )
        if kind == "PLAY_CARD" and ent is not None:
            if ent.tag("ZONE") == "HAND":
                state = self._hand_action_state(ent)
                if state["cantPlay"]:
                    return False
                if len(entries) >= 2 and len(legal_targets) == 1 and (state["prepare"] or state["tradeable"]):
                    errors = {error for error, _ in entries if error != "NONE"}
                    if self._play_blocked_by_other_option(ent, errors, legal_targets[0]):
                        return False
            elif ent.itag("LITERALLY_UNPLAYABLE") == 1 or ent.itag("CANT_PLAY") == 1 or ent.itag("PREPARING"):
                return False
        sub_options = self.sub_options.get(source_id)
        choose_one = step.get("chooseOne", 0)
        if kind == "PLAY_CARD" and choose_one in (1, 2) and sub_options:
            branch = sub_options.get(choose_one - 1)
            if branch is None:
                return False
            _, sub_error, sub_targets = branch
            return sub_error == "NONE" and (target_id in sub_targets if target_id else not sub_targets)
        if kind in ("HERO_ATTACK", "MINION_ATTACK") and ent is not None and self._cant_attack(ent):
            return False
        if kind == "ACTIVATE_OLD_GOD":
            ability = step.get("ability") or ""
            if not ability:
                return False
            alias = OLD_GOD_ABILITY_ALIASES.get(ability, "")
            used = self._old_god_used_abilities(ent)
            if ability in used or alias in used:
                return False
            by_card = {cid: (error, targets) for cid, error, targets in (sub_options or {}).values() if cid}
            if by_card:
                sub = by_card.get(ability) or by_card.get(alias)
                if sub is None or sub[0] != "NONE":
                    return False
                return target_id in sub[1] if target_id else not sub[1]
            if not target_id:
                return True
            if any(legal_targets):
                return any(target_id in targets for targets in legal_targets)
            target = self.entities.get(target_id)
            return (
                target is not None and self.local_player_id in (1, 2)
                and target.itag("CONTROLLER") == 3 - self.local_player_id
                and target.tag("ZONE") == "PLAY" and target.tag("CARDTYPE") == "MINION"
                and target.itag("HEALTH", 1) > target.itag("DAMAGE")
                and not any(target.itag(tag) for tag in (
                    "STEALTH", "IMMUNE", "CANT_BE_DAMAGED", "DORMANT", "UNTOUCHABLE", "TO_BE_DESTROYED",
                    "ELUSIVE", "CANT_BE_TARGETED_BY_SPELLS",
                ))
                and not self._attached_dormant_turns(target)
            )
        if target_id:
            return any(target_id in targets for targets in legal_targets)
        return any(not targets for targets in legal_targets)

    def _hero_class_of(self, pid):
        peid = self.players.get(pid)
        if peid is None:
            return "WARRIOR"
        hero_eid = self._get_entity(peid).itag("HERO_ENTITY")
        hero = self.entities.get(hero_eid)
        if hero:
            cls_tag = hero.tag("CLASS")
            if cls_tag in CLASS_ENUM_MAP:
                return CLASS_ENUM_MAP[cls_tag]
            for pref, cname in HERO_CLASS_PREFIX.items():
                if hero.card_id.startswith(pref):
                    return cname
        return "WARRIOR"

    def build_mulligan_request(self, offered, has_coin):
        own_pid = self.local_player_id or 1
        opp_pid = 3 - own_pid
        req = {
            "type": "mulligan",
            "deckName": self.deck_name,
            "opponentClass": self._hero_class_of(opp_pid),
            "hasCoin": has_coin,
            "offered": offered,
        }
        if self.deck_code:
            req["deckCode"] = self.deck_code
        return req

    def _build_hero_dto(self, pid):
        pe = self._get_entity(self.players[pid])
        hero = self.entities.get(pe.itag("HERO_ENTITY"), EntityState(0))
        hp_ent = None
        weapon_ent = None
        for e in self.entities.values():
            if e.itag("CONTROLLER") != pid or e.tag("ZONE") != "PLAY":
                continue
            ct = e.tag("CARDTYPE")
            if ct == "HERO_POWER":
                hp_ent = e
            elif ct == "WEAPON":
                weapon_ent = e

        weapon_dto = None
        if weapon_ent is not None and weapon_ent.card_id:
            weapon_dto = {
                "cardId": weapon_ent.card_id,
                "attack": weapon_ent.itag("ATK"),
                "durability": max(1, weapon_ent.itag("DURABILITY", weapon_ent.itag("HEALTH", 1))),
                "damage": weapon_ent.itag("DAMAGE"),
                "storedSpellCardId": self._stored_spell_card_id(weapon_ent),
            }
        return {
            "entityId": hero.id,
            "class": self._hero_class_of(pid),
            "cardId": hero.card_id or None,
            "baseHealth": max(1, hero.itag("HEALTH", 30)),
            "damage": hero.itag("DAMAGE"),
            "armor": hero.itag("ARMOR"),
            "attack": hero.itag("ATK"),
            "frozen": hero.itag("FROZEN") == 1,
            "cantAttack": self._cant_attack(hero),
            "immune": hero.itag("IMMUNE") == 1 or hero.itag("CANT_BE_DAMAGED") == 1,
            "windfury": hero.itag("WINDFURY") == 1,
            "exhausted": hero.itag("EXHAUSTED") == 1,
            "attacksThisTurn": hero.itag("NUM_ATTACKS_THIS_TURN"),
            "baseMana": pe.itag("RESOURCES", 1),
            "usedMana": pe.itag("RESOURCES_USED"),
            "tempMana": pe.itag("TEMP_RESOURCES"),
            "maxMana": max(10, pe.itag("MAXRESOURCES", 10)),
            "overloadOwed": pe.itag("OVERLOAD_OWED"),
            "overloadLocked": pe.itag("OVERLOAD_LOCKED"),
            "fatigue": pe.itag("FATIGUE"),
            "corpses": pe.itag("CORPSES"),
            "spellsPlayedThisGame": pe.itag("NUM_SPELLS_PLAYED_THIS_GAME", pe.itag("1780")),
            "heroPowerId": hp_ent.card_id if hp_ent else None,
            "heroPowerEntityId": hp_ent.id if hp_ent else 0,
            "heroPowerCost": hp_ent.itag("COST", 2) if hp_ent else 2,
            "heroPowerExhausted": (hp_ent.itag("EXHAUSTED") == 1) if hp_ent else False,
            "weapon": weapon_dto,
        }

    def _old_god_abilities(self, entity):
        """Return Old God ability CardIds in Hearthstone's fixed UI slot order (0..3)."""
        if entity is None:
            return []
        if entity.itag("OLD_GOD") != 1 and entity.itag("ACTIVATABLE_MINION") != 1 and entity.card_id not in OLD_GOD_CARD_IDS:
            return []
        defaults = OLD_GOD_DEFAULT_ABILITIES.get(entity.card_id)
        parents, creators = [], []
        for child in self.entities.values():
            if not child.card_id.startswith(entity.card_id + "t") or child.tag("CARDTYPE") not in ("", "SPELL"):
                continue
            if defaults is not None and child.card_id not in defaults:
                continue
            if child.itag("PARENT_CARD") == entity.id:
                parents.append((child.id, child.card_id))
            elif child.itag("CREATOR") == entity.id:
                creators.append((child.id, child.card_id))
        # Unrecognized Old Gods retain the original discovery from either tag.
        children = (parents or creators) if defaults is not None else parents + creators
        if children:
            return list(dict.fromkeys(cid for _, cid in sorted(children)))
        return list(defaults or ())

    def _old_god_used_abilities(self, entity):
        """Return sorted list of used Old God ability CardIds from child tags and slot-used tags."""
        if entity is None:
            return []
        if entity.itag("OLD_GOD") != 1 and entity.itag("ACTIVATABLE_MINION") != 1 and entity.card_id not in OLD_GOD_CARD_IDS:
            return []
        used = set()
        for child in self.entities.values():
            if not child.card_id:
                continue
            if child.itag("PARENT_CARD") == entity.id or child.itag("CREATOR") == entity.id:
                if child.itag("LITERALLY_UNPLAYABLE") == 1:
                    used.add(child.card_id)
        abilities = self._old_god_abilities(entity)
        for idx, cid in enumerate(abilities, start=1):
            if entity.itag(f"ACTIVATABLE_MINION_ABILITY_USED_{idx}") == 1:
                used.add(cid)
        return sorted(used)

    def _has_live_rush_target(self, entity, entries, opponent):
        # A minion can gain Rush after entering play with EXHAUSTED=1. Only
        # trust a current, legal enemy minion target, never the Rush tag alone.
        if (not self.is_our_main_turn() or entity.itag("FROZEN") or entity.itag("DORMANT")
                or self._cant_attack(entity)):
            return False
        for error, targets in entries:
            if error != "NONE":
                continue
            for target_id in targets:
                target = self.entities.get(target_id)
                if (target is not None and target.itag("CONTROLLER") == opponent
                        and target.tag("ZONE") == "PLAY" and target.tag("CARDTYPE") == "MINION"):
                    return True
        return False

    def _build_board_dtos(self, pid):
        items = []
        opponent = 3 - self.local_player_id if self.local_player_id is not None else None
        opponent_last_play = (opponent, self._last_begun_turn.get(opponent))
        for e in self.entities.values():
            if e.itag("CONTROLLER") != pid or e.tag("ZONE") != "PLAY":
                continue
            ct = e.tag("CARDTYPE")
            if ct not in ("MINION", "LOCATION"):
                continue
            is_old_god = (
                ct == "MINION"
                and (e.itag("OLD_GOD") == 1 or e.itag("ACTIVATABLE_MINION") == 1 or e.card_id in OLD_GOD_CARD_IDS)
            )
            used_abilities = self._old_god_used_abilities(e) if is_old_god else []
            raw_attacks = e.itag("NUM_ATTACKS_THIS_TURN")
            num_turns_in_play = e.itag("NUM_TURNS_IN_PLAY", 1)
            exhausted = e.itag("EXHAUSTED") == 1
            # Live Hearthstone sets NUM_ATTACKS_THIS_TURN=1 & EXHAUSTED=0 after an Old God's 1st activation
            # (2 activations per turn), whereas SabberStoneCore keeps NumAttacksThisTurn=0 until the 2nd activation.
            effective_attacks = (
                0 if (is_old_god and not exhausted and len(used_abilities) < 4 and raw_attacks == 1) else raw_attacks
            )
            if ct == "MINION":
                if "NUM_TURNS_IN_PLAY" not in e.tags and (e.itag("JUST_PLAYED") == 1 or e.itag("ATTACKABLE_BY_RUSH") == 1):
                    num_turns_in_play = 0
                if pid == self.local_player_id and self.options_id is not None:
                    entries = self.option_entries.get(("POWER", e.id), ())
                    if entries and all(err == "REQ_NOT_MINION_JUST_PLAYED" for err, _ in entries):
                        num_turns_in_play = 0
                        exhausted = True
                    elif entries and all(err == "REQ_NOT_EXHAUSTED_ACTIVATE" for err, _ in entries):
                        exhausted = True
                    elif (exhausted and not is_old_god and raw_attacks == 0 and num_turns_in_play == 0
                          and e.itag("RUSH") == 1 and self._has_live_rush_target(e, entries, opponent)):
                        exhausted = False
                    elif e.itag("RUSH") == 1 and not exhausted:
                        opp_pe = self.entities.get(self.players.get(3 - pid))
                        opp_hero_eid = opp_pe.itag("HERO_ENTITY") if opp_pe else 0
                        if opp_hero_eid and any(err == "NONE" and opp_hero_eid in targets for err, targets in entries):
                            # The client can allow face attacks after a summon on the opponent's turn at age 1.
                            num_turns_in_play = max(2, num_turns_in_play)
            dormant_turns = self._attached_dormant_turns(e) if ct == "MINION" else 0
            dormant = max(e.itag("DORMANT"), dormant_turns)
            first_dbf, second_dbf = _assemble_half_dbf_ids(e)
            dto = {
                "entityId": e.id,
                "zonePosition": e.itag("ZONE_POSITION"),
                "cardId": e.card_id,
                "cost": e.itag("COST"),
                "attack": e.itag("ATK"),
                "health": max(1, e.itag("HEALTH", 1)),
                "damage": e.itag("DAMAGE"),
                "taunt": e.itag("TAUNT") == 1,
                "divineShield": e.itag("DIVINE_SHIELD") == 1,
                "frozen": e.itag("FROZEN") == 1,
                "cantAttack": self._cant_attack(e),
                "exhausted": exhausted,
                "attacksThisTurn": effective_attacks,
                "numTurnsInPlay": num_turns_in_play,
                "playedByOpponentLastTurn": ct == "MINION" and e.hand_play == opponent_last_play,
                "stealth": e.itag("STEALTH") == 1,
                "immune": e.itag("IMMUNE") == 1 or e.itag("CANT_BE_DAMAGED") == 1,
                "elusive": (e.itag("ELUSIVE") == 1
                            or (e.itag("CANT_BE_TARGETED_BY_SPELLS") == 1
                                and e.itag("CANT_BE_TARGETED_BY_HERO_POWERS") == 1)),
                "silenced": e.itag("SILENCED") == 1,
                "dormant": dormant,
                "dormantTurns": dormant_turns,
                "reborn": e.itag("REBORN") == 1,
                "rush": e.itag("RUSH") == 1,
                "charge": e.itag("CHARGE") == 1,
                "windfury": e.itag("WINDFURY") == 1,
                "spellPower": e.itag("SPELLPOWER"),
                "lifesteal": e.itag("LIFESTEAL") == 1,
                "poisonous": e.itag("POISONOUS") == 1,
                "isLocation": ct == "LOCATION",
                "cooldown": e.itag("LOCATION_ACTION_COOLDOWN"),
                "modularPart1": e.itag("MODULAR_ENTITY_PART_1"),
                "modularPart2": e.itag("MODULAR_ENTITY_PART_2"),
                "assembleFirstHalfDbfId": first_dbf,
                "assembleSecondHalfDbfId": second_dbf,
                "scriptData1": e.itag("TAG_SCRIPT_DATA_NUM_1"),
                "scriptData2": e.itag("TAG_SCRIPT_DATA_NUM_2"),
            }
            if ct == "MINION":
                dto["enchantments"] = self._attached_enchantment_ids(e)
            if is_old_god:
                dto["usedAbilities"] = used_abilities
                dto["oldGodAbilities"] = self._old_god_abilities(e)
                dto["oldGodActivationsThisTurn"] = raw_attacks
            items.append((e.itag("ZONE_POSITION", 99), dto))
        items.sort(key=lambda t: t[0])
        return [x[1] for x in items]

    def _global_progress(self, pid, player, board, dead_minions):
        for minion in board:
            if minion["cardId"] == "BE_013":
                self._record_cthun_abilities(pid, minion.get("usedAbilities", ()))
        hero = self.entities.get(player.itag("HERO_ENTITY"), EntityState(0))
        return {
            "CthunUsedAbilities": sorted(self.cthun_used_abilities[pid]),
            "CthunDiscount": self.cthun_discount[pid],
            "PlayedRafaams": sorted({cid for (player_id, _), plays in self.played_cards_by_turn.items()
                                     if player_id == pid for _, cid in plays if cid in RAFAAM_MINIONS}),
            "HeraldProgress": player.itag("HERALD_PROGRESS", player.itag("4327")),
            "HeraldProfile": player.itag("HERALD_PROFILE", player.itag("4534")),
            "Imbue": player.itag("IMBUE", player.itag("3626")),
            "CorpsesSpent": player.itag("CORPSES_SPENT_THIS_GAME", player.itag("2639")),
            "HeroPortal": hero.itag("4717"),
            "SpellSchools": sorted(self.spell_schools[pid]),
            "DrSummons": len(self.dr_summons[pid]),
            "DeadMinions": sorted(dead_minions),
        }

    def build_advise_request(self):
        own_pid = self.local_player_id or 1
        opp_pid = 3 - own_pid
        g = self.entities.get(self.game_entity_id, EntityState(1))
        own_pe = self._get_entity(self.players[own_pid])
        opp_pe = self._get_entity(self.players[opp_pid])

        own_hand = []
        own_secrets = []
        enemy_quests = []
        enemy_secret_count = 0
        enemy_hand_count = 0
        enemy_deck_count = 0
        own_deck_count = 0
        opp_played = []
        own_seen_from_deck = Counter()
        own_deck_generated = []
        own_deck_known = []
        own_dead_minions = []
        enemy_dead_minions = []
        own_active_enchantments = []
        own_setesh_turns = 0
        started_with_cthun = "BE_013" in self.own_deck_list

        for e in self.entities.values():
            ctrl = e.itag("CONTROLLER")
            zone = e.tag("ZONE")
            ct = e.tag("CARDTYPE")
            creator = e.itag("CREATOR")

            if ctrl == own_pid:
                if e.card_id == "BE_013" and zone in ("DECK", "HAND", "PLAY", "GRAVEYARD"):
                    started_with_cthun = True
                if (zone == "PLAY" and ct == "ENCHANTMENT" and e.card_id in PLAYER_SYNC_ENCHANTMENTS
                        and e.itag("ATTACHED") == own_pe.id):
                    own_active_enchantments.append({
                        "entityId": e.id,
                        "cardId": e.card_id,
                        "scriptData1": e.itag("TAG_SCRIPT_DATA_NUM_1"),
                        "scriptData2": e.itag("TAG_SCRIPT_DATA_NUM_2"),
                    })
                if zone == "DECK":
                    own_deck_count += 1
                    if e.card_id and ct not in ("HERO", "HERO_POWER", "ENCHANTMENT"):
                        own_deck_known.append(e.card_id)
                        if creator != 0:
                            own_deck_generated.append(e.card_id)
                elif zone == "GRAVEYARD" and ct == "MINION" and e.was_on_board and e.card_id:
                    own_dead_minions.append(e.card_id)
                if e.card_id == "BE_557e2" and zone in ("PLAY", "SETASIDE"):
                    own_setesh_turns = max(own_setesh_turns, max(1, e.itag("TAG_SCRIPT_DATA_NUM_1", 2)))
                if zone == "HAND":
                    first_dbf, second_dbf = _assemble_half_dbf_ids(e)
                    own_hand.append((e.itag("ZONE_POSITION", 99), {
                        "entityId": e.id, "cardId": e.card_id,
                        "cardType": ct, "zonePosition": e.itag("ZONE_POSITION"),
                        "cost": e.itag("COST"), "attack": e.itag("ATK"), "health": e.itag("HEALTH"),
                        "modularPart1": e.itag("MODULAR_ENTITY_PART_1"),
                        "modularPart2": e.itag("MODULAR_ENTITY_PART_2"),
                        "assembleFirstHalfDbfId": first_dbf,
                        "assembleSecondHalfDbfId": second_dbf,
                        "scriptData1": e.itag("TAG_SCRIPT_DATA_NUM_1"),
                        "scriptData2": e.itag("TAG_SCRIPT_DATA_NUM_2"),
                        "poweredUp": e.card_id == "BE_EVENT_104" and e.itag("POWERED_UP") == 1,
                        "darkGiftCardId": self._dark_gift_card_id(e),
                        "storedSpellCardId": self._stored_spell_card_id(e),
                        "capturedCardIds": self._captured_card_ids(e),
                        **self._hand_action_state(e),
                        "taunt": e.itag("TAUNT") == 1,
                        "divineShield": e.itag("DIVINE_SHIELD") == 1,
                        "rush": e.itag("RUSH") == 1,
                        "charge": e.itag("CHARGE") == 1,
                        "lifesteal": e.itag("LIFESTEAL") == 1,
                        "reborn": e.itag("REBORN") == 1,
                        "windfury": e.itag("WINDFURY") == 1,
                        "stealth": e.itag("STEALTH") == 1,
                        "poisonous": e.itag("POISONOUS") == 1,
                        "elusive": (e.itag("ELUSIVE") == 1
                                    or (e.itag("CANT_BE_TARGETED_BY_SPELLS") == 1
                                        and e.itag("CANT_BE_TARGETED_BY_HERO_POWERS") == 1)),
                    }))
                elif zone == "SECRET" and e.card_id:
                    own_secrets.append({
                        "entityId": e.id, "cardId": e.card_id,
                        "questProgress": e.itag("QUEST_PROGRESS"),
                        "questTotal": e.itag("QUEST_PROGRESS_TOTAL"),
                    })
                if zone != "DECK" and e.card_id and creator == 0 and ct not in ("HERO", "HERO_POWER", "ENCHANTMENT"):
                    own_seen_from_deck[e.card_id] += 1
            elif ctrl == opp_pid:
                if zone == "HAND":
                    enemy_hand_count += 1
                elif zone == "DECK":
                    enemy_deck_count += 1
                elif zone == "GRAVEYARD" and ct == "MINION" and e.was_on_board and e.card_id:
                    enemy_dead_minions.append(e.card_id)
                elif zone == "SECRET":
                    if e.card_id and (e.itag("QUEST") == 1 or e.itag("QUEST_PROGRESS_TOTAL") > 0):
                        enemy_quests.append({
                            "entityId": e.id, "cardId": e.card_id,
                            "questProgress": e.itag("QUEST_PROGRESS"),
                            "questTotal": e.itag("QUEST_PROGRESS_TOTAL"),
                        })
                    else:
                        enemy_secret_count += 1
                if zone in ("PLAY", "GRAVEYARD", "SECRET") and e.card_id and creator == 0 and ct not in ("HERO", "HERO_POWER", "ENCHANTMENT"):
                    opp_played.append(e.card_id)

        own_hand.sort(key=lambda t: t[0])
        own_active_enchantments.sort(key=lambda e: e["entityId"])

        if self.own_deck_list:
            rem = Counter(self.own_deck_list)
            for cid, cnt in own_seen_from_deck.items():
                if cid in rem:
                    rem[cid] = max(0, rem[cid] - cnt)
            for cid in own_deck_generated:
                rem[cid] += 1
            own_deck_remaining = [cid for cid, cnt in sorted(rem.items()) for _ in range(cnt)]
            if own_deck_count > len(own_deck_remaining):
                own_deck_remaining.extend(["CS2_182"] * (own_deck_count - len(own_deck_remaining)))
        elif own_deck_count > 0:
            own_deck_remaining = sorted(own_deck_known)
            if own_deck_count > len(own_deck_remaining):
                own_deck_remaining.extend(["CS2_182"] * (own_deck_count - len(own_deck_remaining)))
        else:
            own_deck_remaining = []

        own_board = self._build_board_dtos(own_pid)
        enemy_board = self._build_board_dtos(opp_pid)
        own_prev_turn = self._last_begun_turn.get(own_pid)
        if own_prev_turn == self.event_turn:
            own_prev_turn = self._previous_begun_turn.get(own_pid)
        opp_prev_turn = self._last_begun_turn.get(opp_pid)
        surviving_opp_last_turn_eids = {
            m["entityId"] for m in own_board + enemy_board if m["playedByOpponentLastTurn"]
        }
        opponent_other_plays = []
        # Only the latest play of a surviving entity is represented by its board incarnation.
        for eid, cid in reversed(self.played_cards_by_turn.get((opp_pid, opp_prev_turn), ())):
            if eid in surviving_opp_last_turn_eids:
                surviving_opp_last_turn_eids.remove(eid)
            elif cid:
                opponent_other_plays.append(cid)

        req = {
            "type": "advise",
            "deckName": self.deck_name,
            "turn": max(1, g.itag("TURN", 1)),
            "matchId": self.match_generation,
            "ownCardsPlayedThisTurn": self.own_cards_played_this_turn,
            "ownPlayedCards": sorted({cid for (pid, _), plays in self.played_cards_by_turn.items()
                                      if pid == own_pid for _, cid in plays if cid}),
            "ownLastTurnPlayedCards": [cid for _, cid in self.played_cards_by_turn.get((own_pid, own_prev_turn), ()) if cid],
            "opponentLastTurnOtherPlayedCards": list(reversed(opponent_other_plays)),
            "historyEvents": self.history_events[-256:],
            "pendingChoice": self.pending_choice is not None,
            "weWentFirst": own_pe.itag("FIRST_PLAYER") == 1,
            "ownGainedArmorThisTurn": self.own_gained_armor_this_turn,
            "ownSeteshTurns": own_setesh_turns,
            "ownHero": self._build_hero_dto(own_pid),
            "enemyHero": self._build_hero_dto(opp_pid),
            "ownHand": [x[1] for x in own_hand],
            "ownBoard": own_board,
            "enemyBoard": enemy_board,
            "ownSecrets": own_secrets,
            "enemyQuests": enemy_quests,
            "enemySecretCount": enemy_secret_count,
            "ownDeckRemaining": own_deck_remaining,
            "ownActiveEnchantments": own_active_enchantments,
            "enemyHandCount": enemy_hand_count,
            "enemyDeckCount": enemy_deck_count,
            "oppPlayed": sorted(opp_played),
        }
        for prefix, pid, player, board, dead_minions in (
            ("own", own_pid, own_pe, own_board, own_dead_minions),
            ("enemy", opp_pid, opp_pe, enemy_board, enemy_dead_minions),
        ):
            req.update({prefix + name: value for name, value in self._global_progress(pid, player, board, dead_minions).items()})
        if own_pe.tag("CURRENT_PLAYER"):
            req["isOwnTurn"] = own_pe.itag("CURRENT_PLAYER") == 1
        if started_with_cthun or "BE_013" in req["ownPlayedCards"]:
            req["ownDeckStartedWithCthun"] = True
        if self.deck_code:
            req["deckCode"] = self.deck_code
        return req

    def build_winrate_request(self):
        return {**self.build_advise_request(), "type": "winrate"}

    def state_signature(self):
        """Compact fingerprint of the live actionable turn state for reliable per-step re-evaluation."""
        if not self.is_our_main_turn():
            return None
        req = self.build_advise_request()
        oh = req["ownHero"]
        eh = req["enemyHero"]
        w = oh.get("weapon")
        w_sig = (w["cardId"], w["attack"], w["durability"] - w["damage"], w.get("storedSpellCardId", "")) if w else None
        progress = (req[prefix + field] for prefix in ("own", "enemy") for field in PROGRESS_FIELDS)
        return (
            req["turn"],
            oh["baseMana"] + oh["tempMana"] - oh["usedMana"],
            oh["baseHealth"] - oh["damage"],
            oh["armor"],
            oh["attack"],
            oh["exhausted"],
            oh["cantAttack"],
            oh["attacksThisTurn"],
            oh["heroPowerExhausted"],
            oh["spellsPlayedThisGame"],
            w_sig,
            eh["baseHealth"] - eh["damage"],
            eh["armor"],
            eh["cantAttack"],
            req["ownGainedArmorThisTurn"],
            req["ownSeteshTurns"],
            tuple(tuple(value) if isinstance(value, list) else value for value in progress),
            tuple(req["ownPlayedCards"]),
            tuple(req["ownLastTurnPlayedCards"]),
            tuple(req["opponentLastTurnOtherPlayedCards"]),
             tuple((e["cardId"], e.get("scriptData1", 0), e.get("scriptData2", 0))
                   for e in req["ownActiveEnchantments"]),
            tuple((c["cardId"], c["cost"], c.get("scriptData1", 0), c.get("poweredUp", False), c.get("darkGiftCardId", ""),
                   c.get("storedSpellCardId", ""), tuple(c.get("capturedCardIds", ())),
                   c["cantPlay"], c["lockEnchantment"], c["prepare"],
                   c["preparing"], c["prepared"], c["tradeable"],
                   c["modularPart1"], c["modularPart2"],
                   c["assembleFirstHalfDbfId"], c["assembleSecondHalfDbfId"]) for c in req["ownHand"]),
            tuple((m["cardId"], m["attack"], m["health"] - m["damage"], m["exhausted"],
                   min(2, m["numTurnsInPlay"]), m["attacksThisTurn"],
                   m.get("oldGodActivationsThisTurn", 0), tuple(m.get("usedAbilities", ())),
                   m["frozen"], m["cantAttack"], m["dormant"], m["dormantTurns"], m["cooldown"],
                   m["playedByOpponentLastTurn"], m["modularPart1"], m["modularPart2"],
                   m["assembleFirstHalfDbfId"], m["assembleSecondHalfDbfId"],
                   tuple(m.get("enchantments", ()))) for m in req["ownBoard"]),
            tuple((m["cardId"], m["attack"], m["health"] - m["damage"], m["taunt"], m["divineShield"],
                   m["stealth"], m["dormant"], m["dormantTurns"], m["cantAttack"],
                   m["playedByOpponentLastTurn"], m["modularPart1"], m["modularPart2"],
                   m["assembleFirstHalfDbfId"], m["assembleSecondHalfDbfId"],
                   tuple(m.get("enchantments", ()))) for m in req["enemyBoard"]),
            tuple((s["cardId"], s["questProgress"]) for s in req["ownSecrets"]),
        )
