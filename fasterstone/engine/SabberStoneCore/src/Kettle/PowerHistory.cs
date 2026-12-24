#region copyright
// SabberStone, Hearthstone Simulator in C# .NET Core
// Copyright (C) 2017-2019 SabberStone Team, darkfriend77 & rnilva
//
// SabberStone is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License.
// SabberStone is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
#endregion
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.SimpleTasks;
using SabberStoneCore.Presentation;

namespace SabberStoneCore.Kettle
#pragma warning disable CS1591 // Missing XML comment for publicly visible type or member
{
	public class PowerHistoryBuilder
	{
        // Retail: 176014_opponent_sideboard.power.log:3678-3722 (FULL: CREATOR=1254=37);
        // 34104_subspell.power.log:38863-38885 (deck SHOW: CREATOR=0, 1254=summoner 726). History only.
        public const GameTag SummonSourceTag = (GameTag)1254;
        // Older decision tags belong to frozen engine histories; native transport filters their full range.
        internal static Dictionary<GameTag, int> SnapshotTags(IDictionary<GameTag, int> tags) =>
            tags.Where(pair => !Actions.TurnQueueRules.IsInternalTag(pair.Key) && !Actions.RepeatRules.IsInternalTag(pair.Key) && pair.Key != Actions.OutcastRules.PlayedFromEdgeTag && !Actions.LeylineRules.IsInternalTag(pair.Key) && !Actions.ShatterRules.IsInternalTag(pair.Key) && !Actions.HandProgressRules.IsInternalTag(pair.Key)).ToDictionary(pair => pair.Key, pair => pair.Value);

		public static PowerHistoryCreateGame CreateGame(Game game, Controller[] players)
		{
			return new PowerHistoryCreateGame()
			{
				Game = new PowerEntity
				{
					Id = game.Id,
					Tags = SnapshotTags(game._data)
				},
				Players = new[]
						{
					new PowerPlayer
					{
						PlayerId = players[0].PlayerId,
						AccountId = 12718623,
						CardBack = 0,
						PowerEntity = new PowerEntity
						{
							Id = players[0].Id,
							Tags = SnapshotTags(players[0]._data)
						}
					},
					new PowerPlayer
					{
						PlayerId = players[1].PlayerId,
						AccountId = 18463223,
						CardBack = 0,
						PowerEntity = new PowerEntity
						{
							Id = players[1].Id,
							Tags = SnapshotTags(players[1]._data)
						}
					},
						}
			};
		}

		public static PowerHistoryTagChange TagChange(int id, GameTag tag, int value)
		{
			return new PowerHistoryTagChange()
			{
				EntityId = id,
				Tag = tag,
				Value = value
			};
		}

        public static IEnumerable<KeyValuePair<GameTag, int>> ControllerAuraState(Controller controller)
        {
            foreach (var tag in new[] { GameTag.TIMEOUT, GameTag.SPELLPOWER_DOUBLE, GameTag.SPELL_HEALING_DOUBLE,
                GameTag.HERO_POWER_DOUBLE, GameTag.HEALING_DOES_DAMAGE, GameTag.CHOOSE_BOTH, GameTag.SPELLS_COST_HEALTH,
                GameTag.EXTRA_BATTLECRIES_BASE, GameTag.EXTRA_END_TURN_EFFECT, GameTag.HERO_POWER_DISABLED,
                GameTag.ALL_HEALING_DOUBLE, GameTag.EXTRA_MINION_BATTLECRIES_BASE, GameTag.SPELLPOWER })
                yield return new KeyValuePair<GameTag, int>(tag, controller[tag]);
        }

        public static PowerHistoryResetGame ResetGame(Game game)
        {
            var create = CreateGame(game, new[] { game.Player1, game.Player2 });
            foreach (var player in create.Players)
            {
                var controller = game.ControllerById(player.PowerEntity.Id);
                foreach (var tag in ControllerAuraState(controller)) player.PowerEntity.Tags[tag.Key] = tag.Value;
                player.PowerEntity.Tags[(GameTag)291] = controller.CurrentSpellPower;
                // Pinned Entity.GetHealingBonus reads the accumulated player bonus, at this immutable reset boundary.
                int healing = Actions.HealingRules.Bonus(controller);
                if (healing != 0) player.PowerEntity.Tags[(GameTag)2333] = healing;
            }
            return new PowerHistoryResetGame { CreateGame = create, SourceIsRewind = true };
        }

		public static PowerHistoryFullEntity FullEntity(IPlayable playable, bool reset = false)
		{
            // Enchantments implement IPlayable directly; their wire state is the attachment tag map.
            if (playable is Enchantment enchantment)
            {
                var attachmentTags = SnapshotTags(playable.NativeTags);
                // Ordinary attachments keep these references outside NativeTags; reset must freeze them too.
                attachmentTags[GameTag.CARDTYPE] = (int)CardType.ENCHANTMENT;
                if (!attachmentTags.ContainsKey(GameTag.ATTACHED)) attachmentTags[GameTag.ATTACHED] = enchantment.Target?.Id ?? 0;
                if (!attachmentTags.ContainsKey(GameTag.CREATOR)) attachmentTags[GameTag.CREATOR] = enchantment.Creator?.Id ?? 0;
                return new PowerHistoryFullEntity { Entity = new PowerHistoryEntity {
                    Id = playable.Id, Name = playable.Card.Id, Tags = attachmentTags
                } };
            }
			var tags = SnapshotTags(((Entity)playable)._data);
			gameTagsEntities.ForEach(p => tags[p] = playable[p]);
            AddAuraDerivedTags(playable, tags);
            // Offer privacy is history provenance, not an extra gameplay tag.
            if (playable.Game.Facts.CreatingChoiceOffers && tags[GameTag.ZONE] == (int)Zone.SETASIDE)
                tags[Actions.Generic.PrivateDecisionOfferTag] = playable.Controller.PlayerId;
            AddModernSnapshotTags(playable, tags);
            AddLeylineTags(playable, tags);
            if (playable.Card.Shatter != null)
                foreach (var tag in new[] { (GameTag)4239, (GameTag)4240, GameTag.TAG_SCRIPT_DATA_NUM_1, GameTag.TAG_SCRIPT_DATA_NUM_2, (GameTag)401 }) tags[tag] = playable[tag];
            if (playable.Card.HandProgress != null) tags[GameTag.TAG_SCRIPT_DATA_NUM_1] = playable[GameTag.TAG_SCRIPT_DATA_NUM_1];
            int alternate = (int)Actions.CostRules.PaymentKind(playable);
            if (alternate != 0) tags[GameTag.CARD_ALTERNATE_COST] = alternate;
            else tags.Remove(GameTag.CARD_ALTERNATE_COST);
			if (playable is Character c)
			{
				tags[GameTag.ATK] = c.AttackDamage;
				tags[GameTag.HEALTH] = c.Health;
				tags[GameTag.DAMAGE] = c.Damage;
			}

            if (reset)
            {
                // Match ordinary snapshots: definition metadata (e.g. Smoldering IMMOLATING) is not live actor state.
                // Printed client fields use NativeMatch's normal projection; instance zeros still undo gameplay changes.
                foreach (var tag in playable.NativeTags.Keys)
                    if (tag != Actions.OutcastRules.PlayedFromEdgeTag) tags[tag] = playable[tag];
                // A scoped printing can change real state (e.g. text counters); freeze only its differences from the registry.
                Card registered = null;
                try { registered = Cards.FromId(playable.Card.Id); }
                catch (KeyNotFoundException) { }
                if (registered != null && !ReferenceEquals(registered, playable.Card))
                    foreach (var tag in playable.Card.Tags.Keys.Concat(registered.Tags.Keys).Distinct())
                        if (playable.Card[tag] != registered[tag] && tag != Actions.OutcastRules.PlayedFromEdgeTag)
                            tags[tag] = playable[tag];
                tags[GameTag.COST] = playable.Cost;
                if (playable.Card[Actions.HeraldRules.Keyword] > 0 || Actions.HeraldRules.IsSoldier(playable.Card))
                    tags[Actions.HeraldRules.Profile] = (int)Actions.HeraldRules.Class(playable.Controller, playable.Card);
                if (playable is Character character)
                {
                    tags[GameTag.ATK] = character.AttackDamage;
                    tags[GameTag.HEALTH] = character.BaseHealth;
                    tags[GameTag.DAMAGE] = character.Damage;
                    // Armor counts only gained Armor; a hero card that isn't its controller's hero shows its printed Armor (as NativeMatch.VisibleStats).
                    tags[GameTag.ARMOR] = character is Hero armorHero && !ReferenceEquals(armorHero, armorHero.Controller?.Hero)
                        ? armorHero[GameTag.ARMOR] : character.Armor;
                }
                if (playable is Minion minion) tags[GameTag.SPELLPOWER] = minion.SpellPower;
                if (playable is Weapon weapon)
                {
                    tags[GameTag.ATK] = weapon.AttackDamage;
                    tags[GameTag.DURABILITY] = weapon.Durability + weapon.Damage;
                }
                if (playable is BoardObject location)
                {
                    tags[GameTag.EXHAUSTED] = location.IsExhausted ? 1 : 0;
                    tags[GameTag.LOCATION_ACTION_COOLDOWN] = location[GameTag.LOCATION_ACTION_COOLDOWN];
                }
            }

			return new PowerHistoryFullEntity
			{
				Entity = new PowerHistoryEntity
				{
					Id = playable.Id,
					Name = playable.Card.Id,
					Tags = tags
				}
			};
		}

        private static void AddLeylineTags(IPlayable playable, Dictionary<GameTag, int> tags)
        {
            if (!Actions.LeylineRules.IsLeyline(playable.Card)) return;
            tags[GameTag.TAG_SCRIPT_DATA_NUM_1] = Actions.LeylineRules.Magnitude(playable);
            tags[GameTag.TAG_SCRIPT_DATA_NUM_2] = Actions.LeylineRules.Times(playable);
        }

        private static void AddModernSnapshotTags(IPlayable playable, Dictionary<GameTag, int> tags)
        {
            Actions.GeneratedDefinitionRules.CaptureTags(playable, tags);
            if (playable[GameTag.REWIND] != 0 || playable[GameTag.USED_REWIND] != 0)
            {
                tags[GameTag.REWIND] = playable[GameTag.REWIND];
                tags[GameTag.USED_REWIND] = playable[GameTag.USED_REWIND];
            }
            if (playable.Card[(GameTag)1192] != 0) tags[(GameTag)1192] = playable.Card[(GameTag)1192];
            if (!(playable is Spell) || !QuestDefinition.TryGet(playable.Card.AssetId, out var definition)) return;
            tags[GameTag.QUEST] = playable[GameTag.QUEST];
            tags[GameTag.QUEST_PROGRESS] = playable[GameTag.QUEST_PROGRESS];
            tags[GameTag.QUEST_PROGRESS_TOTAL] = playable[GameTag.QUEST_PROGRESS_TOTAL];
            tags[GameTag.QUEST_REWARD_DATABASE_ID] = playable[GameTag.QUEST_REWARD_DATABASE_ID];
            if (definition.Repeatable) tags[GameTag.REPEATABLE] = playable[GameTag.REPEATABLE];
        }

        // Freeze effective-vs-replay-fallback differences, including auras and printed-Elusive targeting.
        // ATK/HEALTH/CHARGE/LIFESTEAL/TAUNT/STEALTH/WINDFURY are already frozen by gameTagsEntities.
        // ELUSIVE is derived by transport from frozen targeting; CARD_COSTS_HEALTH uses the existing
        // CARD_ALTERNATE_COST projection. CANT_ATTACK has no aura indexer contribution; SPELLPOWER,
        // other printed keywords and effect/enchanted values use raw tags or definition fallback.
        // COST is already frozen; CANT_PLAY/CANT_ATTACK also derive from scoped lock/sleep attachments.
        // Dormant/Untouchable and weapon-inherited hero keywords add no further indexer contributions.
        private static readonly GameTag[] auraDerivedTags = {
            GameTag.CANT_BE_TARGETED_BY_SPELLS, GameTag.CANT_BE_TARGETED_BY_HERO_POWERS,
            GameTag.ECHO, GameTag.RUSH, GameTag.IMMUNE, GameTag.HEROPOWER_DAMAGE, GameTag.CANNOT_ATTACK_HEROES,
            GameTag.CANT_PLAY, GameTag.CANT_ATTACK
        };

        private static void AddAuraDerivedTags(IPlayable playable, Dictionary<GameTag, int> tags)
        {
            foreach (GameTag tag in auraDerivedTags)
            {
                // AuraEffects.Rush storage exists only on minions; other types retain raw/printed values.
                if (tag == GameTag.RUSH && !(playable is Minion)) continue;
                int effective = playable is Character character
                    && (tag == GameTag.CANT_BE_TARGETED_BY_SPELLS || tag == GameTag.CANT_BE_TARGETED_BY_HERO_POWERS)
                    ? (character.CantBeTargetedBySpellsNoCache ? 1 : 0) : playable[tag];
                int fallback = tags.TryGetValue(tag, out int value) ? value : playable.Card[tag];
                // Freeze only differences so ordinary snapshots keep their existing tag shape.
                if (effective != fallback) tags[tag] = effective;
            }
            if (!(playable is Minion)) return;
            Card registered;
            try { registered = Cards.FromId(playable.Card.Id); }
            catch (KeyNotFoundException) { return; }
            if (ReferenceEquals(playable.Card, registered)) return;
            // Scoped printings must survive reset without falling back to legacy races.
            foreach (var tag in Card.AdditionalRaceTags.Keys.Concat(new[] { GameTag.CARDRACE }))
                if (playable.Card[tag] != registered[tag]) tags[tag] = playable[tag];
        }

		private static List<GameTag> gameTagsEntities = new List<GameTag>()
		{
			GameTag.PREMIUM,
			GameTag.ATK,
			GameTag.HEALTH,
			GameTag.DURABILITY,
			GameTag.DAMAGE,
			GameTag.COST,
			GameTag.ZONE,
			GameTag.ZONE_POSITION,
			GameTag.CONTROLLER,
			GameTag.ENTITY_ID,
			GameTag.SILENCED,
			GameTag.WINDFURY,
			GameTag.TAUNT,
			GameTag.STEALTH,
			GameTag.DIVINE_SHIELD,
			GameTag.POISONOUS,
			GameTag.LIFESTEAL,
			GameTag.CHARGE,
			GameTag.FACTION,
			GameTag.CARDTYPE,
			GameTag.RARITY,
			GameTag.BATTLECRY,
			GameTag.DEATHRATTLE,
			GameTag.FROZEN,
			GameTag.NUM_ATTACKS_THIS_TURN,
			GameTag.FORCED_PLAY,
			GameTag.TO_BE_DESTROYED,
			GameTag.START_WITH_1_HEALTH,
			GameTag.CUSTOM_KEYWORD_EFFECT,
			GameTag.EXTRA_ATTACKS_THIS_TURN
		};

		public static PowerHistoryShowEntity ShowEntity(IPlayable playable, int creatorId = 0, int summonerId = 0)
		{
			var tags = SnapshotTags(((Entity)playable)._data);
			gameTagsEntities.ForEach(p => tags[p] = playable[p]);
            AddAuraDerivedTags(playable, tags);
            AddModernSnapshotTags(playable, tags);
            AddLeylineTags(playable, tags);
            if (playable.Card.Shatter != null)
                foreach (var tag in new[] { (GameTag)4239, (GameTag)4240, GameTag.TAG_SCRIPT_DATA_NUM_1, GameTag.TAG_SCRIPT_DATA_NUM_2, (GameTag)401 }) tags[tag] = playable[tag];
            if (playable.Card.HandProgress != null) tags[GameTag.TAG_SCRIPT_DATA_NUM_1] = playable[GameTag.TAG_SCRIPT_DATA_NUM_1];
            int alternate = (int)Actions.CostRules.PaymentKind(playable);
            if (alternate != 0) tags[GameTag.CARD_ALTERNATE_COST] = alternate;
            else tags.Remove(GameTag.CARD_ALTERNATE_COST);
            // Only a known PLAY creation supplies creatorId; a hand/deck reveal carries its summoner separately.
            if (creatorId != 0 && (!tags.TryGetValue(GameTag.CREATOR, out int creator) || creator == 0))
                tags[GameTag.CREATOR] = creatorId;
            if (summonerId != 0) tags[SummonSourceTag] = summonerId;
			//tags[GameTag.TAG_LAST_KNOWN_COST_IN_HAND] = playable[GameTag.COST];

			return new PowerHistoryShowEntity
			{
				Entity = new PowerHistoryEntity
				{
					Id = playable.Id,
					Name = playable.Card.Id,
					Tags = tags
				}
			};
		}

		public static IPowerHistoryEntry HideEntity(int entityId, Zone zone)
		{
			return new PowerHistoryHideEntity { EntityID = entityId, Zone = zone };
		}

		public static IPowerHistoryEntry HideEntity(IPlayable playable)
		{
			return new PowerHistoryHideEntity
			{
				EntityID = playable.Id,
				Zone = playable.Zone.Type
			};
		}

		public static PowerHistoryBlockStart BlockStart(BlockType blockType, int source, string effectCardId, int index, int target,
            int? effectIndex = null, int? triggerKeyword = null)
		{
			return new PowerHistoryBlockStart
			{
				BlockType = blockType,
				Source = source,
				EffectCardId = effectCardId,
				Index = index,
				Target = target,
                EffectIndex = effectIndex ?? (blockType == BlockType.POWER || blockType == BlockType.TRIGGER ? 0 : (int?)null),
                TriggerKeyword = triggerKeyword
			};
		}

		public static PowerHistoryBlockEnd BlockEnd()
		{
			return new PowerHistoryBlockEnd();
		}
	}

	//message PowerHistory
	//{
	//    enum PacketID
	//    {
	//        ID_acd5 = 19;
	//    }
	//    repeated PowerHistoryData list = 1;
	//}
	public class PowerHistory
	{
		private readonly bool _enabled = true;
		[NonSerialized] private readonly bool _suppressPackets;
		internal bool CapturesPackets => !_suppressPackets;
		internal bool RecordsEntries => _enabled;
		internal static readonly PowerHistory Suppressed = new PowerHistory(false, null, true);

        private sealed class BlockFrame
        {
            internal PowerHistoryBlockStart Start;
            internal readonly List<int> Targets = new List<int>();
            internal readonly HashSet<int> SelectedTargets = new HashSet<int>();
            internal readonly List<int> BurnedCards = new List<int>();
            internal bool HasEffects;
            internal bool Appendages;
            // A META_DATA TARGET was published in this block (Targets drops ids as their hits land).
            internal bool Targeted;
            // A targeted DAMAGE landed in this block: the play spell's aim, which a following heal does not repeat.
            internal bool DamageTargeted;
        }
        private readonly Stack<BlockFrame> _blocks = new Stack<BlockFrame>();
        private readonly Stack<PowerHistoryBlockStart> _damageGroups = new Stack<PowerHistoryBlockStart>();
        internal PowerHistoryBlockStart CurrentBlock => _blocks.Count == 0 ? null : _blocks.Peek().Start;
        // CAST_RANDOM_SPELLS is published once around a caster's open effect plays (no extra runtime state).
        internal bool HasEffectPlayCaster(int caster) => _blocks.Any(b => b.Start is PowerHistoryEffectPlayStart play && play.Caster == caster);
        internal bool HasPowerAncestor(int source) => _blocks.Any(b => b.Start.BlockType == BlockType.POWER && b.Start.Source == source);
        internal bool HasEffectPlay(int source) => _blocks.Any(b => b.Start is PowerHistoryEffectPlayStart && b.Start.Source == source);
        internal bool HasPlayAncestor(int source) => _blocks.Any(b => b.Start.BlockType == BlockType.PLAY && b.Start.Source == source);

        internal void TargetHeader(IEntity source, IPlayable target)
        {
            if (target != null && (source is Spell || source is HeroPower || source is BoardObject || HasPlayAncestor(source.Id)))
                TargetRange(new[] { target.Id });
        }

        // TRIGGER headers describe the event, not effect targets. Random/explicit task selections authorize
        // resolved hit ranges; fixed-set IncludeTask/AoE does not (retail O:2445 vs F:7704).
        internal void SelectTargets(IEnumerable<IPlayable> targets)
        {
            if (!_enabled || !(CurrentBlock?.BlockType == BlockType.POWER || CurrentBlock?.BlockType == BlockType.TRIGGER)) return;
            var selected = _blocks.Peek().SelectedTargets;
            selected.Clear();
            if (targets != null) selected.UnionWith(targets.OfType<ICharacter>().Select(p => p.Id));
        }

        // Custom recipes resolve targets without passing through RandomTask/IncludeTask.
        internal void SelectResolvedTarget(ICharacter target)
        {
            if (!_enabled) return;
            SelectTargets(new[] { target });
        }

        internal void TargetRange(IEnumerable<IPlayable> targets, EntityType type = EntityType.INVALID)
        {
            if (!_enabled) return;
            var characters = targets.OfType<ICharacter>().ToArray();
            if (type != EntityType.STACK && type != EntityType.INVALID)
                SelectTargets(type == EntityType.TARGET || type == EntityType.EVENT_TARGET || type == EntityType.EVENT_SOURCE ? characters : null);
            if (CurrentBlock?.BlockType == BlockType.TRIGGER)
            {
                TargetRange(characters.Where(p => _blocks.Peek().SelectedTargets.Contains(p.Id)).Select(p => p.Id), resolved: true);
            }
            else TargetRange(characters.Select(p => p.Id));
        }

        internal void TargetRange(IEnumerable<int> targets, bool resolved = false)
        {
            if (!_enabled || !(CurrentBlock?.BlockType == BlockType.POWER || resolved && CurrentBlock?.BlockType == BlockType.TRIGGER)) return;
            var ids = targets.ToList();
            if (ids.Count == 0) return;
            var frame = _blocks.Peek();
            if (!frame.HasEffects && ids.All(id => frame.Targets.Contains(id))) return;
            Add(new PowerHistoryMetaData { Type = MetaDataType.TARGET, Data = frame.Start.Source, Info = ids });
        }

        // Retail publishes no TARGET for a heal that follows a damage target in the same POWER block (Drain Life CS2_061,
        // Tidal Surge UNG_817, RLK_219, UNG_030 in the HearthSim logs): the play spell aims at the first target only.
        // A second TARGET made Lifedrinker's Drain Life play again on its own hero. A heal after a heal keeps its own
        // TARGET list (one per invocation, transport-invariants EmissionRanges).
        internal void HealTargetRange(IEnumerable<IPlayable> targets, EntityType type)
        {
            if (!_enabled || HealFollowsTarget(targets.Select(p => p.Id))) return;
            TargetRange(targets, type);
        }

        internal void HealTarget(int victim)
        {
            if (_enabled && !HealFollowsTarget(new[] { victim })) HitTarget(victim);
        }

        private bool HealFollowsTarget(IEnumerable<int> healed) => CurrentBlock?.BlockType == BlockType.POWER
            && _blocks.Peek().DamageTargeted && !healed.Any(id => _blocks.Peek().Targets.Contains(id));

        internal void HitTarget(int victim)
        {
            if ((CurrentBlock?.BlockType == BlockType.POWER || CurrentBlock?.BlockType == BlockType.TRIGGER && _blocks.Peek().SelectedTargets.Contains(victim))
                && !_blocks.Peek().Targets.Contains(victim))
                TargetRange(new[] { victim }, resolved: true);
        }

        [NonSerialized] private int _damageDepth;
        [NonSerialized] private (int Depth, List<IPowerHistoryEntry> Entries)? _damageWave;
        [NonSerialized] private List<IPowerHistoryEntry> _poisonCapture;

        [NonSerialized] private int _damageReactionDepth;

        internal IDisposable DamageReaction()
        {
            if (!_damageWave.HasValue) return null;
            _damageReactionDepth++;
            return new EffectSourceScope(() => _damageReactionDepth--);
        }

        private void FlushPoisonous()
        {
            if (!_damageWave.HasValue || _damageWave.Value.Entries.Count == 0) return;
            var entries = _damageWave.Value.Entries.ToArray();
            _damageWave.Value.Entries.Clear();
            foreach (var entry in entries) Add(entry);
        }

        internal IDisposable DamageWave(int targets)
        {
            if (!_enabled || targets < 2) return null;
            FlushPoisonous();
            var previous = _damageWave;
            // A wave opened inside a reaction batches its own hits; the outer reaction depth returns on close.
            int outerReactions = _damageReactionDepth;
            _damageReactionDepth = 0;
            var entries = new List<IPowerHistoryEntry>();
            _damageWave = (_damageDepth, entries);
            return new EffectSourceScope(() => {
                _damageWave = previous;
                _damageReactionDepth = outerReactions;
                // hslog-tests/25770_inferrable_player.power.log:1542-1673: all hits, then poison, then collected Lifesteal.
                foreach (var entry in entries) Add(entry);
            });
        }

        internal IDisposable DamageHit()
        {
            if (!_damageWave.HasValue) return null;
            _damageDepth++;
            return new EffectSourceScope(() => _damageDepth--);
        }

        internal IDisposable PoisonousSource(IPlayable source, ICharacter victim)
        {
            // Nested damage callbacks/activations own their poison, even when they use the same source and block.
            bool defer = _damageWave.HasValue && _damageWave.Value.Depth + 1 == _damageDepth;
            if (defer) _poisonCapture = _damageWave.Value.Entries;
            // Native notes 5.2-5.3: keyword 363 selects actor spell 76; -1 suppresses the card's own trigger effect.
            Add(PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, source.Id, "", -1, 0,
                effectIndex: -1, triggerKeyword: (int)GameTag.POISONOUS));
            Add(new PowerHistoryMetaData { Type = MetaDataType.TARGET, Data = 0, Info = new List<int> { victim.Id } });
            Add(new PowerHistoryMetaData { Type = MetaDataType.POISONOUS, Data = 0, Info = new List<int> { victim.Id } });
            return defer ? new EffectSourceScope(() => {
                Add(PowerHistoryBuilder.BlockEnd());
                _poisonCapture = null;
            }) : new EffectSourceScope(this);
        }

        // Inline effects and Discover continuations can resolve without their own queued block.
        internal IDisposable EffectSource(IPlayable source, ICharacter victim)
        {
            var block = CurrentBlock;
            if (block != null && (block.BlockType == BlockType.ATTACK || block.BlockType == BlockType.FATIGUE)) return null;
            if (block != null && (block.BlockType == BlockType.POWER || block.BlockType == BlockType.TRIGGER))
            {
                if (block.Source == source.Id) return null;
                if (source is Enchantment enchantment && (enchantment.Target?.Id == block.Source || enchantment.Creator?.Id == block.Source)) return null;
                if (source is Weapon weapon && weapon.Controller.Hero.Weapon == weapon && weapon.Controller.Hero.Id == block.Source) return null;
                if (source.Game.IdEntityDic.TryGetValue(block.Source, out var owner) && owner is Enchantment effect
                    && (effect.Target?.Id == source.Id || effect.Creator?.Id == source.Id)) return null;
            }
            // Attribute the hit without replaying the contributor card's trigger effect.
            bool selected = _blocks.Count > 0 && _blocks.Peek().SelectedTargets.Contains(victim.Id);
            Add(PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, source.Id, "", -1, victim.Id, effectIndex: -1));
            if (selected) SelectTargets(new[] { victim });
            return new EffectSourceScope(this);
        }

        // Retail 186852 (hsreplay-test-data 186852_hearthstone_access_eoe.power.log L2326-2495, Gigafin): appendages
        // enter inside TRIGGER(body, SubOption -1, EffectIndex 0) nested in the body's PLAY block. The client drops
        // card zone changes made directly in a locally predicted PLAY list (ZoneMgr.CheckAndIgnoreServerChangeList).
        internal IDisposable ColossalAppendages(IPlayable body)
        {
            if (!_enabled || _blocks.Count > 0 && _blocks.Peek().Appendages && _blocks.Peek().Start.Source == body.Id) return null;
            Add(PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, body.Id, "", -1, 0));
            _blocks.Peek().Appendages = true;
            return new EffectSourceScope(this);
        }

        private sealed class EffectSourceScope : IDisposable
        {
            private readonly PowerHistory _history;
            [NonSerialized] private readonly Action _dispose;
            internal EffectSourceScope(PowerHistory history) { _history = history; }
            internal EffectSourceScope(Action dispose) { _dispose = dispose; }
            public void Dispose()
            {
                if (_dispose != null) _dispose();
                else _history.Add(PowerHistoryBuilder.BlockEnd());
            }
        }

        internal IDisposable HandBuff(IEntity target) => _enabled && target.Zone?.Type == Zone.HAND
            ? new HandBuffScope(this, target) : null;

        public const string GeneratedShufflePrefab = "ReuseFX_Generic_SpawnToDeck_NoFX_CardFromScript_Super:cc0ba21e3e5306140870277e116b2c4b";

        internal IDisposable GeneratedShuffleSource(IEntity source)
        {
            if (!_enabled || CurrentBlock != null && CurrentBlock.Source == source.Id
                && (CurrentBlock.BlockType == BlockType.POWER || CurrentBlock.BlockType == BlockType.TRIGGER)) return null;
            Add(PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, source.Id, "", -1, 0, effectIndex: -1));
            return new EffectSourceScope(this);
        }

        // Cards whose own play effect on the client is a deck-spawn spell: it reads the DECK FULL_ENTITYs of its own POWER
        // block (SpawnToDeckSpell.AddPowerTargets) and, with none there, never attaches, so the card's FX is lost (#153).
        // Their generated deck cards stay directly in the POWER block, as retail sends them (Marrowslicer), and keep the
        // FULL/SHOW/HIDE/TARGET shape without the generic sub-spell scope. Chosen from each card's play effect name in the
        // pinned effect census; a card that is wrongly here loses only the generic flight, a card wrongly left out keeps
        // losing its own effect. Cards with another play effect (a missile, a deck swap) keep the generic scope.
        private static readonly HashSet<string> deckSpawnPlaySpells = new HashSet<string> {
            "AT_035", "BOT_087", "BOT_288", "BOT_511", "BRM_007", "CFM_602b", "CFM_660", "DAL_010", "DAL_060", "DAL_565",
            "DAL_582", "GIL_815", "GVG_056", "ICC_091", "ICC_215", "JAIL_882", "LOE_002", "LOE_019t", "LOE_079", "LOE_110",
            "LOE_111", "LOOT_026", "LOOT_106", "LOOT_526", "OG_255", "UNG_851"
        };

        public static bool IsDeckSpawnPlaySpell(string cardId) => cardId != null && deckSpawnPlaySpells.Contains(cardId);

        private bool InOwnDeckSpawnSpell(IPlayable generated)
        {
            var block = CurrentBlock;
            if (block == null || block.BlockType != BlockType.POWER || block.EffectIndex.GetValueOrDefault() != 0) return false;
            string source = block.EffectCardId;
            if (string.IsNullOrEmpty(source))
            {
                if (!generated.Game.IdEntityDic.TryGetValue(block.Source, out var entity)) return false;
                source = entity.Card.Id;
            }
            return IsDeckSpawnPlaySpell(source);
        }

        internal bool GeneratedShuffle(IPlayable card, bool reveal)
        {
            int creation = Last.FindLastIndex(e => e is PowerHistoryFullEntity full && full.Entity.Id == card.Id
                && full.Entity.Tags.TryGetValue(GameTag.ZONE, out int zone) && (zone == (int)Zone.INVALID || zone == (int)Zone.DECK));
            if (creation < 0 || CurrentBlock == null || Last.Skip(creation + 1).Any(e =>
                e is PowerHistoryBlockStart || e is PowerHistoryBlockEnd || e is PowerHistoryResetGame
                || e is PowerHistoryShowEntity show && show.Entity.Id == card.Id
                || e is PowerHistoryHideEntity hide && hide.EntityID == card.Id)) return false;

            var full = (PowerHistoryFullEntity)Last[creation];
            int fullIndex = Full.IndexOf(full);
            if (fullIndex < 0) return false;
            // Retail F:2086-2131: SpawnToDeckSpell targets DECK FULLs, then loads their SHOWs.
            full.Entity.Name = "";
            full.Entity.Tags = new Dictionary<GameTag, int> {
                [GameTag.ZONE] = (int)Zone.DECK, [GameTag.CONTROLLER] = card.Controller.PlayerId, [GameTag.ENTITY_ID] = card.Id
            };
            bool ownSpell = InOwnDeckSpawnSpell(card);
            var presentation = new List<IPowerHistoryEntry>();
            if (!ownSpell) presentation.Add(new PowerHistorySubSpellStart { Source = card.Controller.Hero.Id, SpellPrefabGuid = GeneratedShufflePrefab });
            presentation.Add(full);
            // Random stacks and hidden deck copies must not gain identity through presentation.
            if (reveal) presentation.Add(PowerHistoryBuilder.ShowEntity(card));
            presentation.AddRange(new IPowerHistoryEntry[] {
                PowerHistoryBuilder.HideEntity(card),
                new PowerHistoryMetaData { Type = MetaDataType.TARGET, Data = 0, Info = new List<int> { card.Id } }
            });
            if (!ownSpell) presentation.Add(new PowerHistorySubSpellEnd());
            int open = ownSpell ? -1 : JoinableShuffleEnd(card, creation);
            if (open >= 0)
            {
                // Retail SpawnToDeckSpell.AddPowerTargets flies every DECK FULL of one sub-spell together;
                // separate scopes queue separate task lists and animate one card after another.
                int fullOpen = fullIndex - (creation - open);
                Full.RemoveAt(fullOpen); Last.RemoveAt(open);
                fullIndex--; creation--;
                presentation.RemoveAt(0);
            }
            // Insert at each creation, so preallocated batches cannot produce crossing scopes.
            Full.RemoveAt(fullIndex); Full.InsertRange(fullIndex, presentation);
            Last.RemoveAt(creation); Last.InsertRange(creation, presentation);
            return true;
        }

        // Last index of an unflushed generated spawn scope into the same deck that this creation can join:
        // same block, and in between only the scope cards' own deck-side tag changes and enchantments attached to
        // them (e.g. Academic Espionage's cost buff), Choose One options, or retirement of a replaced card from that deck.
        // Any other row, such as a listener's effect, keeps its own scope.
        private int JoinableShuffleEnd(IPlayable card, int creation)
        {
            var game = card.Game;
            int end = creation - 1;
            while (end >= 0 && (Last[end] is PowerHistoryTagChange || Last[end] is PowerHistoryFullEntity
                || Last[end] is PowerHistoryShowEntity)) end--;
            if (end < 0 || !(Last[end] is PowerHistorySubSpellEnd)) return -1;
            var cards = new HashSet<int>();
            int start = end - 1;
            for (; start >= 0 && !(Last[start] is PowerHistorySubSpellStart); start--)
            {
                var entry = Last[start];
                if (entry is PowerHistoryFullEntity full)
                {
                    if (full.Entity.Tags.TryGetValue(GameTag.ZONE, out int zone) && zone == (int)Zone.DECK) cards.Add(full.Entity.Id);
                }
                else if (!(entry is PowerHistoryShowEntity || entry is PowerHistoryHideEntity || entry is PowerHistoryTagChange
                    || entry is PowerHistoryMetaData meta && meta.Type == MetaDataType.TARGET)) return -1;
            }
            if (start < 0 || !(Last[start] is PowerHistorySubSpellStart scope) || scope.SpellPrefabGuid != GeneratedShufflePrefab
                || scope.Source != card.Controller.Hero.Id || scope.Targets.Count != 0 || scope.RequirePublicOrigin) return -1;
            var attachments = new HashSet<int>();
            var retirements = new List<IPowerHistoryEntry>();
            bool Attached(int id) => game.IdEntityDic.TryGetValue(id, out var entity)
                && (entity is Enchantment enchantment && enchantment.Target != null && cards.Contains(enchantment.Target.Id)
                    || cards.Contains(entity[GameTag.PARENT_CARD])
                    && game.IdEntityDic.TryGetValue(entity[GameTag.PARENT_CARD], out var parent)
                    && parent.ChooseOnePlayables?.Any(option => option.Id == id) == true);
            for (int i = end + 1; i < creation; i++)
            {
                switch (Last[i])
                {
                    case PowerHistoryFullEntity full when Attached(full.Entity.Id): attachments.Add(full.Entity.Id); break;
                    case PowerHistoryShowEntity show when attachments.Contains(show.Entity.Id): break;
                    case PowerHistoryTagChange change when attachments.Contains(change.EntityId): break;
                    case PowerHistoryTagChange change when cards.Contains(change.EntityId) && change.Tag != GameTag.CONTROLLER
                        && (change.Tag != GameTag.ZONE || change.Value == (int)Zone.DECK): break;
                    // Alternate Reality interleaves random picks and shuffles; merge history without changing RNG order (#160).
                    case PowerHistoryTagChange change when game.IdEntityDic.TryGetValue(change.EntityId, out var retired)
                        && retired.Controller == card.Controller && retired.Zone == card.Controller.SetasideZone
                        && retired[Actions.CardStateBoundary.ReplacedHiddenZone] == (int)Zone.DECK
                        && (change.Tag == Actions.CardStateBoundary.ReplacedHiddenZone && change.Value == (int)Zone.DECK
                            || change.Tag == GameTag.ZONE && change.Value == (int)Zone.SETASIDE):
                        retirements.Add(change); break;
                    default: return -1;
                }
            }
            // Both histories must hold the same unflushed run, or a merge would desynchronize them.
            int fullStart = Full.LastIndexOf(Last[start]);
            if (fullStart < 0 || fullStart + creation - start >= Full.Count) return -1;
            for (int i = start; i <= creation; i++)
                if (!ReferenceEquals(Full[fullStart + i - start], Last[i])) return -1;
            // Retired cards must stay outside SpawnToDeck's inferred targets (#160).
            foreach (var retirement in retirements) { Full.Remove(retirement); Last.Remove(retirement); }
            Full.InsertRange(fullStart, retirements); Last.InsertRange(start, retirements);
            return end + retirements.Count;
        }

        /// <summary>The enchantment whose granted Deathrattle is resolving, for presentation recipes only.</summary>
        internal Enchantment GrantedDeathrattle { get; set; }

        /// <summary>
        /// Presentation only, set by the task processor while it resolves a Deathrattle queued by an actual death (DeathId > 0): the
        /// block source is then in the graveyard because of this death, so a stand-in effect may start at its last board slot.
        /// </summary>
        internal bool DeathrattleFromDeath { get; set; }

        /// <summary>
        /// Id of an entity whose power task runs inside another entity's block (Wisprider triggering the hero power).
        /// The hit is attributed in a TRIGGER block of that entity, which no POWER-keyed recipe matches, so the entity
        /// keeps the recipe it has when it runs in its own block. Presentation only.
        /// </summary>
        internal int DelegatedPowerSource { get; set; }

        internal IDisposable Visual(Game game, VisualPhase phase, IPlayable source = null, IEntity target = null)
        {
            if (!_enabled || CurrentBlock == null) return null;
            if (phase == VisualPhase.Damage && target != null && source?.Id == CurrentBlock.Source && _damageGroups.Contains(CurrentBlock)) return null;
            if (source == null) game.IdEntityDic.TryGetValue(CurrentBlock.Source, out source);
            if (source == null) return null;
            IPlayable identity = source;
            bool requirePublicOrigin = CurrentBlock.BlockType == BlockType.TRIGGER
                && CurrentBlock.TriggerKeyword == (int)GameTag.DEATHRATTLE
                || source.Card.Id == "END_024" || source.Card.Id == "FIR_902"
                || source.Card.Id == "JAIL_881t" || source.Card.Id == "JAIL_443t" || source.Card.Id == "TIME_025t" || source.Card.Id == "JAIL_319";
            if (source.Id != CurrentBlock.Source)
            {
                if (phase != VisualPhase.Damage || source.Card.Id != "EDR_482" || target?.Id != source.Controller.Hero.Id
                    || !game.IdEntityDic.TryGetValue(CurrentBlock.Source, out var blockSource) || !(blockSource is Enchantment timer)
                    || timer.Card.Id != "EDR_482e" || timer.Creator?.Id != source.Id || timer.Target?.Id != source.Controller.Id)
                    return null;
                identity = timer; requirePublicOrigin = true;
            }
            // A granted Deathrattle (Past Gnomeregan's, Amphibian's Spirit's) resolves as the dying minion's own TRIGGER block
            // (no effect card id), so the enchantment, not the minion, names the recipe when it has one.
            if (CurrentBlock.BlockType == BlockType.TRIGGER && CurrentBlock.TriggerKeyword == (int)GameTag.DEATHRATTLE
                && GrantedDeathrattle != null && GrantedDeathrattle.Target?.Id == CurrentBlock.Source
                && source.Id == CurrentBlock.Source && SubSpellRecipes.Find(CurrentBlock, GrantedDeathrattle.Card.Id, phase) != null)
                identity = GrantedDeathrattle;
            var recipe = SubSpellRecipes.Find(CurrentBlock, identity.Card.Id, phase);
            if (recipe == null && source.Id == DelegatedPowerSource && CurrentBlock.BlockType == BlockType.TRIGGER
                && CurrentBlock.EffectIndex == -1 && CurrentBlock.TriggerKeyword.GetValueOrDefault() == 0)
                recipe = SubSpellRecipes.FindOwnPower(identity.Card.Id, phase);
            if (recipe == null || (recipe.Group ? target != null
                : recipe.Targets == VisualTargets.Resolved && target == null)) return null;
            int visualSource = recipe.Source == VisualSource.Inherit ? 0
                : recipe.Source == VisualSource.Hero ? source.Controller.Hero.Id
                : recipe.Source == VisualSource.Dying ? DyingSource(source) : source.Id;
            return new VisualScope(this, game, recipe, phase, visualSource, target, requirePublicOrigin);
        }

        // The Deathrattle's own minion (or location or weapon) while the client still has its card at a board slot: in play (an explicit
        // trigger on a living minion) or in the graveyard because of this death. Anything else (replayed from hand, deck or an old
        // graveyard) falls back to the owner's public hero.
        private int DyingSource(IPlayable source)
        {
            var type = source.Zone?.Type;
            bool onBoard = (source is Minion || source is Weapon || source.Card.Type == CardType.LOCATION)
                && (type == Zone.PLAY || type == Zone.GRAVEYARD && DeathrattleFromDeath && source.Id == CurrentBlock.Source);
            return onBoard ? source.Id : source.Controller.Hero.Id;
        }

        private sealed class VisualScope : IDisposable
        {
            private readonly PowerHistory _history;
            private readonly Game _game;
            private readonly SubSpellRecipe _recipe;
            private readonly VisualPhase _phase;
            private readonly PowerHistoryBlockStart _block;
            private readonly int _full, _last, _source, _target, _attack, _health, _rush;
            private readonly bool _requirePublicOrigin;
            private bool _disposed;
            internal VisualScope(PowerHistory history, Game game, SubSpellRecipe recipe, VisualPhase phase, int source, IEntity target, bool requirePublicOrigin)
            {
                _history = history; _game = game; _recipe = recipe; _phase = phase; _source = source; _target = target?.Id ?? 0;
                _requirePublicOrigin = requirePublicOrigin;
                if (phase == VisualPhase.BoardBuff && target != null)
                { _attack = target[GameTag.ATK]; _health = target[GameTag.HEALTH]; _rush = target[GameTag.RUSH]; }
                _block = history.CurrentBlock; _full = history.Full.Count; _last = history.Last.Count;
                if (phase == VisualPhase.DamageGroup) history._damageGroups.Push(_block);
                if (phase == VisualPhase.Summon || phase == VisualPhase.Create)
                {
                    int creation = history.Full.FindLastIndex(e => e is PowerHistoryFullEntity full && full.Entity.Id == _target);
                    if (creation >= 0 && !history.Full.Skip(creation).Any(e => e is PowerHistoryBlockStart
                        || e is PowerHistoryBlockEnd || e is PowerHistorySubSpellEnd || e is PowerHistoryResetGame))
                    {
                        int lastCreation = history.Last.IndexOf(history.Full[creation]);
                        if (lastCreation >= 0) { _full = creation; _last = lastCreation; }
                    }
                }
            }
            public void Dispose()
            {
                if (_disposed) return;
                _disposed = true;
                if (_phase == VisualPhase.DamageGroup) _history._damageGroups.Pop();
                if (_history.CurrentBlock != _block || _last < 0 || _history.Last.Count < _last
                    || _history.Full.Skip(_full).Any(e => e is PowerHistoryResetGame)) return;
                if (_recipe.Group && (_phase == VisualPhase.Damage || _phase == VisualPhase.DamageGroup))
                {
                    var entries = _history.Full.Skip(_full).ToArray();
                    if (!_history.Last.Skip(_last).SequenceEqual(entries)) return;
                    // Owner ruling 2026-11-18: an area effect plays once whenever it runs, on an empty side or with every hit prevented too
                    // (a per-target recipe still plays nothing without a hit).
                    // A pulse before the hits avoids replaying the full-board effect after nested reactions.
                    var pulse = new IPowerHistoryEntry[] {
                        new PowerHistorySubSpellStart { Source = _source, SpellPrefabGuid = _recipe.Prefab },
                        new PowerHistorySubSpellEnd()
                    };
                    _history.Full.InsertRange(_full, pulse); _history.Last.InsertRange(_last, pulse);
                    return;
                }
                if (_recipe.Group)
                {
                    // Invocation-local only: never annotate across blocks, rewinds or a flushed packet.
                    var entries = _history.Full.Skip(_full).ToArray();
                    if (!_history.Last.Skip(_last).SequenceEqual(entries) || entries.Any(e =>
                        e is PowerHistoryBlockStart || e is PowerHistoryBlockEnd)) return;
                    var recipients = entries.OfType<PowerHistoryFullEntity>().Where(e =>
                        _game.IdEntityDic.TryGetValue(e.Entity.Id, out var entity) && entity is Enchantment enchantment
                        && enchantment.Creator.Id == _source && enchantment.Target is Minion
                        && enchantment.Target.Zone?.Type == Zone.PLAY).ToArray();
                    if (recipients.Length == 0) return;
                    var targets = recipients.Select(e => ((Enchantment)_game.IdEntityDic[e.Entity.Id]).Target.Id).ToList();
                    int full = _history.Full.IndexOf(recipients[0]), last = _history.Last.IndexOf(recipients[0]);
                    var group = new IPowerHistoryEntry[] {
                        new PowerHistoryMetaData { Type = MetaDataType.TARGET, Data = 0, Info = targets },
                        new PowerHistorySubSpellStart { Source = _source, SpellPrefabGuid = _recipe.Prefab, Targets = targets }
                    };
                    _history.Full.InsertRange(full, group); _history.Last.InsertRange(last, group);
                    _history.Add(new PowerHistorySubSpellEnd());
                    return;
                }
                bool applicable = false;
                int depth = 0;
                foreach (var entry in _history.Full.Skip(_full))
                {
                    if (entry is PowerHistoryBlockStart) { depth++; continue; }
                    if (entry is PowerHistoryBlockEnd) { depth--; continue; }
                    if (depth == 0 && Applies(entry)) applicable = true;
                }
                if (!applicable) return;
                var start = new PowerHistorySubSpellStart { Source = _source, SpellPrefabGuid = _recipe.Prefab, RequirePublicOrigin = _requirePublicOrigin };
                if (_recipe.Targets == VisualTargets.Resolved) start.Targets.Add(_target);
                // Retail wire (END_010b, data/rules-evidence/choose-one): META_DATA TARGET precedes SUB_SPELL_START, so a
                // hit's lazily published TARGET stays first in its block and the scope opens after it.
                int at = _full, atLast = _last;
                while (_target != 0 && at < _history.Full.Count && atLast < _history.Last.Count
                    && _history.Full[at] is PowerHistoryMetaData meta && meta.Type == MetaDataType.TARGET && meta.Info.Contains(_target)
                    && ReferenceEquals(_history.Last[atLast], meta)) { at++; atLast++; }
                _history.Full.Insert(at, start); _history.Last.Insert(atLast, start);
                if (_recipe.Pulse)
                {
                    var end = new PowerHistorySubSpellEnd();
                    _history.Full.Insert(at + 1, end); _history.Last.Insert(atLast + 1, end);
                }
                else _history.Add(new PowerHistorySubSpellEnd());
            }
            private bool Applies(IPowerHistoryEntry entry) =>
                    entry is PowerHistoryMetaData meta && meta.Info.Contains(_target)
                        && (_phase == VisualPhase.Damage && meta.Type == MetaDataType.DAMAGE
                            || _phase == VisualPhase.Heal && meta.Type == MetaDataType.HEALING)
                    || entry is PowerHistoryTagChange tag && tag.EntityId == _target && _phase == VisualPhase.BoardBuff
                        // Enchantments also publish unchanged stats; only actual changes deserve an impact.
                        && (tag.Tag == GameTag.ATK && tag.Value != _attack
                            || tag.Tag == GameTag.HEALTH && tag.Value != _health
                            || tag.Tag == GameTag.RUSH && tag.Value != _rush)
                    || entry is PowerHistoryTagChange armor && armor.EntityId == _target && _phase == VisualPhase.Armor
                        && armor.Tag == GameTag.ARMOR
                    || entry is PowerHistoryShowEntity show && show.Entity.Id == _target && _phase == VisualPhase.Summon
                        && show.Entity.Tags.TryGetValue(GameTag.ZONE, out int zone) && zone == (int)Zone.PLAY
                    // A minion created straight into play has no SHOW_ENTITY (PublishCreatedInPlay).
                    || entry is PowerHistoryFullEntity created && created.Entity.Id == _target && _phase == VisualPhase.Summon
                        && created.Entity.Tags.TryGetValue(GameTag.ZONE, out int createdZone) && createdZone == (int)Zone.PLAY
                    || entry is PowerHistoryTagChange move && move.EntityId == _target && move.Tag == GameTag.ZONE
                        && ((_phase == VisualPhase.Draw || _phase == VisualPhase.Create) && move.Value == (int)Zone.HAND
                            || _phase == VisualPhase.Summon && move.Value == (int)Zone.PLAY);
        }

        private sealed class HandBuffScope : IDisposable
        {
            private readonly PowerHistory _history;
            private readonly IEntity _target;
            private readonly int _full, _last, _attack, _health, _source;
            internal HandBuffScope(PowerHistory history, IEntity target)
            {
                _history = history; _target = target;
                _full = history.Full.Count; _last = history.Last.Count;
                _attack = target[GameTag.ATK]; _health = target[GameTag.HEALTH];
                _source = target.Controller.Hero.Id;
            }
            public void Dispose()
            {
                if (_target[GameTag.ATK] <= _attack && _target[GameTag.HEALTH] <= _health) return;
                // Retail O:3282-3307 wraps attachment + stats; annotations never change engine state.
                var start = new PowerHistorySubSpellStart { Source = _source, Targets = new List<int> { _target.Id },
                    SpellPrefabGuid = "ReuseFX_Generic_HandBuff_ScaleUp_OpponentAE_Gold_Super:2fb243a4d1ef3324fa09d018ce3f4418" };
                _history.Full.Insert(_full, start);
                _history.Last.Insert(_last, start);
                _history.Add(new PowerHistorySubSpellEnd());
            }
        }

        // Public observations belong to this history branch, even when clone packet output is disabled.
        // Snapshots are frozen on insertion; forks copy the map, never mutate a shared observation.
        [NonSerialized] private Dictionary<int, PowerHistoryEntity> _publicHandReveals;
        private Dictionary<int, PowerHistoryEntity> PublicHandReveals
        {
            get {
                if (_publicHandReveals != null) return _publicHandReveals;
                _publicHandReveals = new Dictionary<int, PowerHistoryEntity>();
                // Legacy snapshots retain packets only; current snapshots carry observations separately.
                if (Full.Count <= 65536) {
                    var snapshots = new Dictionary<int, PowerHistoryEntity>();
                    foreach (var entry in Full) {
                        var snapshot = (entry as PowerHistoryShowEntity)?.Entity ?? (entry as PowerHistoryFullEntity)?.Entity
                            ?? (entry as PowerHistoryChangeEntity)?.Entity;
                        if (snapshot != null) snapshots[snapshot.Id] = new PowerHistoryEntity { Id = snapshot.Id,
                            Name = snapshot.Name, Tags = new Dictionary<GameTag, int>(snapshot.Tags) };
                        if (entry is PowerHistoryTagChange change && snapshots.TryGetValue(change.EntityId, out var actor)) {
                            actor.Tags[change.Tag] = change.Value;
                            if (change.Tag == GameTag.REVEALED && change.Value != 0) RememberRevealedHand(actor);
                        }
                        ObservePublicHand(entry);
                    }
                }
                return _publicHandReveals;
            }
        }
        // Kept outside the positional field schema so legacy snapshots still load.
        internal Dictionary<int, PowerHistoryEntity> SnapshotHandReveals() =>
            _suppressPackets ? new Dictionary<int, PowerHistoryEntity>() : new Dictionary<int, PowerHistoryEntity>(PublicHandReveals);
        internal void RestoreHandReveals(Dictionary<int, PowerHistoryEntity> reveals)
        {
            if (!_suppressPackets) _publicHandReveals = reveals;
        }
        private void ObservePublicHand(IPowerHistoryEntry entry)
        {
            if (entry is PowerHistoryTagChange move && move.Tag == GameTag.ZONE && move.Value != (int)Zone.HAND)
                PublicHandReveals.Remove(move.EntityId);
            var snapshot = (entry as PowerHistoryShowEntity)?.Entity ?? (entry as PowerHistoryFullEntity)?.Entity;
            if (snapshot != null) RememberRevealedHand(snapshot);
        }
        public bool TryGetPublicHandReveal(int entity, int controller, out string cardId, out int cost)
        {
            cardId = null; cost = 0;
            if (!PublicHandReveals.TryGetValue(entity, out var snapshot)
                || snapshot.Tags[GameTag.CONTROLLER] != controller) return false;
            cardId = snapshot.Name; cost = snapshot.Tags[GameTag.COST]; return true;
        }
        // #195: retail names a when-drawn card that leaves the hand in its DECK draw SHOW, with REVEALED=1. Whether it leaves
        // is known only after the draw triggers ran (Eredar Deceptor can fill the board, and the Illusion then stays in
        // hand), so Draw.CompleteDraw marks the SHOW when the card really leaves. Last is cleared per processed task, so a
        // SHOW still in it has not been sent; one already sent stays anonymous, and the card is named in its TOPDECK block.
        internal void RevealDrawShow(int entityId)
        {
            for (int i = Last.Count - 1; i >= 0; i--)
                if (Last[i] is PowerHistoryShowEntity show && show.Entity.Id == entityId
                    && show.Entity.Tags.TryGetValue(GameTag.ZONE, out int zone) && zone == (int)Zone.DECK)
                {
                    show.Entity.Tags[GameTag.REVEALED] = 1;
                    return;
                }
        }

        internal void RememberRevealedHand(IPlayable card)
        {
            if (!_suppressPackets && card[GameTag.ZONE] == (int)Zone.HAND && card[GameTag.REVEALED] != 0)
                RememberRevealedHand(PowerHistoryBuilder.ShowEntity(card).Entity);
        }
        private void RememberRevealedHand(PowerHistoryEntity snapshot)
        {
            if (!snapshot.Tags.TryGetValue(GameTag.ZONE, out int zone) || zone != (int)Zone.HAND
                || !snapshot.Tags.TryGetValue(GameTag.REVEALED, out int flag) || flag == 0
                || !snapshot.Tags.TryGetValue(GameTag.CONTROLLER, out int controller)
                || string.IsNullOrEmpty(snapshot.Name)) return;
            PublicHandReveals[snapshot.Id] = new PowerHistoryEntity { Id = snapshot.Id, Name = snapshot.Name,
                Tags = new Dictionary<GameTag, int> { [GameTag.CONTROLLER] = controller,
                    [GameTag.COST] = snapshot.Tags.TryGetValue(GameTag.COST, out int cost) ? cost : Cards.FromId(snapshot.Name).Cost } };
        }

		public PowerHistory() { _publicHandReveals = new Dictionary<int, PowerHistoryEntity>(); }

        internal PowerHistory(bool enabled, PowerHistory source) : this(enabled, source, false) { }

        internal PowerHistory(bool enabled, PowerHistory source, bool suppressPackets)
        {
            _enabled = enabled;
            _suppressPackets = suppressPackets;
            if (suppressPackets) return;
            _publicHandReveals = source == null || source._suppressPackets ? new Dictionary<int, PowerHistoryEntity>()
                : new Dictionary<int, PowerHistoryEntity>(source.PublicHandReveals);
            if (!enabled || source == null) return;
            // Exact clones start a fresh log but retain the suspended activation's history context.
            foreach (var frame in source._blocks.Reverse())
            {
                var start = frame.Start;
                var copy = new BlockFrame { HasEffects = frame.HasEffects, Appendages = frame.Appendages, Targeted = frame.Targeted, DamageTargeted = frame.DamageTargeted, Start = new PowerHistoryBlockStart {
                    BlockType = start.BlockType, Index = start.Index, EffectIndex = start.EffectIndex,
                    TriggerKeyword = start.TriggerKeyword, Source = start.Source, Target = start.Target, EffectCardId = start.EffectCardId
                } };
                copy.Targets.AddRange(frame.Targets);
                copy.SelectedTargets.UnionWith(frame.SelectedTargets);
                copy.BurnedCards.AddRange(frame.BurnedCards);
                _blocks.Push(copy);
            }
        }

		public List<IPowerHistoryEntry> Full
		{
			get => _suppressPackets ? new List<IPowerHistoryEntry>() : field;
		} = new List<IPowerHistoryEntry>();
		public List<IPowerHistoryEntry> Last
		{
			get => _suppressPackets ? new List<IPowerHistoryEntry>() : field;
		} = new List<IPowerHistoryEntry>();

        internal void ClearLast()
        {
            if (!_suppressPackets) Last.Clear();
        }

        // Diagnostics only (match event log): RNG draws consumed between consecutive entries of the real game. The side table is
        // NonSerialized, never copied to clones and read by no gameplay code, so state, RNG and fingerprints are untouched.
        [NonSerialized] private Func<long> _drawCounter;
        [NonSerialized] private long _lastDrawCount;
        [NonSerialized] private System.Runtime.CompilerServices.ConditionalWeakTable<IPowerHistoryEntry, object> _drawsBefore;
        internal void TrackRandomDraws(Func<long> counter)
        {
            if (_suppressPackets) return;
            _drawCounter = counter; _drawsBefore = new System.Runtime.CompilerServices.ConditionalWeakTable<IPowerHistoryEntry, object>();
            try { _lastDrawCount = counter(); } catch (Exception) { _drawCounter = null; }
        }
        /// <summary>RNG draws consumed since the previous entry was added (0: none, unknown or not the tracked live game).</summary>
        public int RandomDrawsBefore(IPowerHistoryEntry entry) =>
            _drawsBefore != null && entry != null && _drawsBefore.TryGetValue(entry, out object draws) ? (int)draws : 0;
        // AutoPlayRules states what it chose from just before the play opens; EffectPlayRules.Open consumes it for that card only.
        [NonSerialized] private int _noteCard, _noteLegal = -1, _noteMode;
        [NonSerialized] private bool _noteModeRandom;
        [NonSerialized] private string _noteModeCard;
        // legalTargets: candidates the automatic play chose from; -1 unknown; -2 rule-fixed; -3 player-chosen.
        internal void NoteAutoChoice(int card, int legalTargets, int mode, string modeCardId, bool modeRandom)
        {
            if (!_enabled) return;
            _noteCard = card; _noteLegal = legalTargets; _noteMode = mode; _noteModeCard = modeCardId; _noteModeRandom = modeRandom;
        }
        // Kept in a side table, never on the entry: entries are compared field by field (canonical history, snapshots), and a
        // diagnostic must not make a live game's history differ from a reloaded one. No new engine TYPE either: the snapshot codec's
        // type table (and so every encoded card definition inside a replay fingerprint) shifts when one is added.
        [NonSerialized] private System.Runtime.CompilerServices.ConditionalWeakTable<IPowerHistoryEntry, object> _autoChoices;
        internal void ApplyAutoChoice(PowerHistoryEffectPlayStart start)
        {
            if (!_enabled || _noteCard == 0 || _noteCard != start.Source) return;
            if (_autoChoices == null) _autoChoices = new System.Runtime.CompilerServices.ConditionalWeakTable<IPowerHistoryEntry, object>();
            _autoChoices.Add(start, (_noteLegal, _noteMode, _noteModeCard, _noteModeRandom));
            _noteCard = 0;
        }
        /// <summary>What an automatic play chose from (null: not recorded, e.g. a reloaded or cloned history). LegalTargets: candidates it chose
        /// among (-1 unknown, -2 fixed by the card's own rule, -3 player-chosen); Mode: the Choose One mode it picked (0 none) and that option's card id.</summary>
        public (int LegalTargets, int Mode, string ModeCardId, bool ModeRandom)? AutoChoiceOf(IPowerHistoryEntry entry) =>
            _autoChoices != null && entry != null && _autoChoices.TryGetValue(entry, out var note) ? ((int, int, string, bool))note : ((int, int, string, bool)?)null;
        internal void ClearAutoChoice() { if (!_suppressPackets) _noteCard = 0; }
        private void StampRandomDraws(IPowerHistoryEntry entry)
        {
            try
            {
                long now = _drawCounter();
                long delta = now - _lastDrawCount;
                _lastDrawCount = now;
                if (delta > 0) _drawsBefore.Add(entry, (int)Math.Min(delta, int.MaxValue));
            }
            catch (Exception) { }
        }

        internal void BurnedCard(int entity)
        {
            if (!_enabled) return;
            if (_blocks.Count == 0)
                Add(new PowerHistoryMetaData { Type = MetaDataType.BURNED_CARD, Data = 0, Info = new List<int> { entity } });
            else _blocks.Peek().BurnedCards.Add(entity);
        }

        public void FlushBurnedCards()
        {
            // hslog-tests/34104_subspell.power.log:30226,33325: one range inside its enclosing block.
            // Ancestor ranges wait for their own end; appending here would attribute them to the child.
            if (_blocks.Count == 0 || _blocks.Peek().BurnedCards.Count == 0) return;
            var ids = _blocks.Peek().BurnedCards.ToList();
            _blocks.Peek().BurnedCards.Clear();
            Add(new PowerHistoryMetaData { Type = MetaDataType.BURNED_CARD, Data = 0, Info = ids });
        }

		public void Add(IPowerHistoryEntry entry)
		{
            if (_poisonCapture != null) { _poisonCapture.Add(entry); return; }
            if (_damageWave.HasValue && (_damageReactionDepth > 0 || _damageDepth <= _damageWave.Value.Depth)) FlushPoisonous();
            ObservePublicHand(entry);
			if (!_enabled) return;
            if (entry is PowerHistoryBlockEnd) FlushBurnedCards();
            if (_drawCounter != null) StampRandomDraws(entry);
            if (entry is PowerHistoryBlockStart start)
            {
                if (_blocks.Count > 0) _blocks.Peek().HasEffects = true;
                _blocks.Push(new BlockFrame { Start = start });
            }
            else if (entry is PowerHistoryBlockEnd)
            {
                if (_blocks.Count > 0) _blocks.Pop();
            }
            else if (_blocks.Count > 0)
            {
                var frame = _blocks.Peek();
                if (entry is PowerHistoryMetaData meta)
                {
                    if (meta.Type == MetaDataType.TARGET)
                    {
                        frame.Targets.Clear();
                        frame.Targets.AddRange(meta.Info);
                        frame.HasEffects = false;
                        frame.Targeted = true;
                    }
                    else if (meta.Type == MetaDataType.DAMAGE || meta.Type == MetaDataType.HEALING)
                    {
                        if (meta.Type == MetaDataType.DAMAGE && frame.Targeted) frame.DamageTargeted = true;
                        frame.Targets.RemoveAll(id => meta.Info.Contains(id));
                        frame.HasEffects = true;
                    }
                }
                else if (entry is PowerHistoryTagChange tag && frame.Targets.Contains(tag.EntityId)
                    && (tag.Tag == GameTag.DAMAGE || tag.Tag == GameTag.ARMOR || tag.Tag == GameTag.HEALTH
                        || tag.Tag == GameTag.ATK || tag.Tag == GameTag.DIVINE_SHIELD || tag.Tag == GameTag.ZONE
                        || tag.Tag == GameTag.TAUNT || tag.Tag == GameTag.SILENCED || tag.Tag == GameTag.FROZEN
                        || tag.Tag == GameTag.STEALTH || tag.Tag == GameTag.WINDFURY || tag.Tag == GameTag.CHARGE
                        || tag.Tag == GameTag.LIFESTEAL || tag.Tag == GameTag.POISONOUS || tag.Tag == GameTag.RUSH || tag.Tag == GameTag.COST))
                    frame.HasEffects = true;
            }
			Full.Add(entry);
			Last.Add(entry);
		}

        // Moves the anonymous DECK FULL_ENTITYs recorded from fullFrom/lastFrom on (the deck preparations) in front of the opening
        // block start, in order, in both lists. The client creates entities that precede the first block during game creation, as
        // it does the original deck; one created inside the block is placed at the deck zone's transform, and a copy drawn into the
        // opening hand is then shown face up there until the mulligan deal moves it. The match event log's per-entry RNG draw
        // stamps (diagnostics) move with their entries, so the preparation's draws show before the block.
        internal void HoistOpeningDeckEntities(PowerHistoryBlockStart opening, int fullFrom, int lastFrom)
        {
            if (!_enabled) return;
            foreach (var (list, from) in new[] { (Full, fullFrom), (Last, lastFrom) })
            {
                int at = list.FindIndex(e => ReferenceEquals(e, opening));
                if (at < 0 || from <= at) continue;
                var deck = list.Skip(from).Where(e => e is PowerHistoryFullEntity full && string.IsNullOrEmpty(full.Entity.Name)
                    && full.Entity.Tags.TryGetValue(GameTag.ZONE, out int zone) && zone == (int)Zone.DECK).ToList();
                if (deck.Count == 0) continue;
                var moved = new HashSet<IPowerHistoryEntry>(deck);
                list.RemoveAll(moved.Contains);
                list.InsertRange(at, deck);
            }
        }

        // The enclosing block's effect flag before a child opens.
        internal bool CurrentBlockHasEffects => _blocks.Count > 0 && _blocks.Peek().HasEffects;

        // Withdraws the innermost block when nothing was recorded since its start, as if it had never opened.
        // Callers decide when an empty activation is not an activation at all (an unfired Secret).
        internal bool DiscardEmptyBlock(PowerHistoryBlockStart start, bool parentHadEffects)
        {
            if (!_enabled || start == null || _blocks.Count == 0 || !ReferenceEquals(_blocks.Peek().Start, start)
                || Full.Count == 0 || !ReferenceEquals(Full[Full.Count - 1], start)
                || Last.Count == 0 || !ReferenceEquals(Last[Last.Count - 1], start)) return false;
            _blocks.Pop();
            if (_blocks.Count > 0) _blocks.Peek().HasEffects = parentHadEffects;
            Full.RemoveAt(Full.Count - 1);
            Last.RemoveAt(Last.Count - 1);
            return true;
        }

        // Like the entity-reference exception below, these need a client change event, not just a snapshot value. The client
        // sets its real-time Dormant state only from a DORMANT TAG_CHANGE, and NativeMatch.NormalizeDormantVisuals inserts
        // the dormant-entering rows only for one. Retail creates a minion in PLAY without them, then sends DORMANT=1 and
        // UNTOUCHABLE=1 as changes (hsreplay-test-data hslog-tests/49534_cached_tag_for_dormant_change.power.log:2991-3018).
        // DORMANT_VISUAL keeps its pre-#261 shape (a change), as the client's dormant visual follows the same entry.
        private static readonly HashSet<GameTag> CreatedInPlayChangeTags = new HashSet<GameTag>
            { GameTag.DORMANT, GameTag.DORMANT_VISUAL, GameTag.UNTOUCHABLE };

        // Retail publishes all of one activation's summons inside its own block, so the client spawns them in one task list;
        // one block per queued summon makes it play each spawn to the end before the next. Retail, hsreplay-test-data
        // hslog-tests: 34104_subspell.power.log:11268-11359 (Swarm of Locusts: six FULL_ENTITY ZONE=PLAY in its POWER block,
        // no SHOW_ENTITY), :28817-28883 (two Splitting Saplings die together: each Deathrattle is its own TRIGGER block with
        // both of its summons inside), puzzlelab.power.log:6883-6916 (Reincarnate summons for the opponent: FULL_ENTITY
        // CONTROLLER=2 ZONE=PLAY in player 1's POWER block, no ZONE change, no SHOW_ENTITY).
        // History-only: no state, RNG or HistoryFacts change.
        // A minion created straight into PLAY (a Hound, a Silver Hand Recruit, a Leeroy Whelp) is public from its FULL_ENTITY,
        // and retail sends no SHOW_ENTITY for it. The client takes a SHOW_ENTITY as a reveal that a custom spawn spell waits
        // for, so each spawn played to its end before the next one began (Muster for Battle: Recruits ~1.07 s apart, all three
        // together without it). Unobserved PLAY creations also fold their entry state (including the final slot) into FULL;
        // across an edge, only snapshot differences are appended as TAG_CHANGEs. A minion created in no zone (Entity.FromCard
        // without a zone, then SummonBlock: SummonOpTask, SummonCopyTask, a Reborn copy) was never anywhere else, so its
        // FULL_ENTITY is published as created in PLAY with its state at summon (34104_subspell.power.log:35320-35341, a
        // reborn Colossus of the Moon: ZONE=PLAY, DAMAGE=9 in the FULL_ENTITY), and its own TAG_CHANGEs fold into it.
        // False (the caller sends SHOW_ENTITY) for a summon from a hidden zone, a hand or a deck, or across a flushed packet.
        // shortcut: even a no-zone creation loses injected CREATOR after a flush; restore only with proof it never visited HAND/DECK.
        internal bool PublishCreatedInPlay(IPlayable playable, (int Full, int Last) from, int creatorId = 0)
        {
            if (!_enabled) return false;
            Dictionary<GameTag, int> known = null;
            // Anything but this minion's own TAG_CHANGEs to PLAY since its creation: a block or sub-spell edge, or a row naming it.
            bool touched = false;
            int at = Last.Count - 1;
            for (; at >= 0; at--)
            {
                var entry = Last[at];
                if (entry is PowerHistoryHideEntity hide && hide.EntityID == playable.Id
                    || entry is PowerHistoryShowEntity show && show.Entity.Id == playable.Id
                    || entry is PowerHistoryChangeEntity change && change.Entity.Id == playable.Id
                    || entry is PowerHistoryResetGame) return false;
                if (entry is PowerHistoryFullEntity full && full.Entity.Id == playable.Id)
                {
                    if (!full.Entity.Tags.TryGetValue(GameTag.ZONE, out int zone)) zone = (int)Zone.INVALID;
                    if ((zone == (int)Zone.INVALID || zone == (int)Zone.PLAY) && !touched)
                    {
                        // Nothing else has named it since, so its own TAG_CHANGEs and its current snapshot fold into the
                        // FULL_ENTITY, which then carries the state retail creates it with (a reborn copy's DAMAGE).
                        var own = new List<PowerHistoryTagChange>();
                        for (int i = at + 1; i < Last.Count; i++)
                            if (Last[i] is PowerHistoryTagChange tag && tag.EntityId == playable.Id
                                && !CreatedInPlayChangeTags.Contains(tag.Tag))
                            {
                                int inFull = Full.LastIndexOf(tag);
                                if (inFull < 0) return false;
                                own.Add(tag);
                            }
                        MoveSummonNeighbourShifts(full, from);
                        at = Last.IndexOf(full);
                        foreach (var tag in own)
                            full.Entity.Tags[tag.Tag] = tag.Value;
                        for (int k = own.Count - 1; k >= 0; k--)
                        { Full.RemoveAt(Full.LastIndexOf(own[k])); Last.RemoveAt(Last.LastIndexOf(own[k])); }
                        // Keep event tags at their original position and the FULL's value from before those events.
                        foreach (var tag in PowerHistoryBuilder.ShowEntity(playable).Entity.Tags)
                        {
                            if (tag.Key == GameTag.CREATOR && full.Entity.Tags.TryGetValue(GameTag.CREATOR, out int existingCreator)
                                && existingCreator != 0) continue;
                            if (!CreatedInPlayChangeTags.Contains(tag.Key) || !Last.Skip(at + 1).Any(e =>
                                e is PowerHistoryTagChange changeTag && changeTag.EntityId == playable.Id && changeTag.Tag == tag.Key))
                                full.Entity.Tags[tag.Key] = tag.Value;
                        }
                        if (creatorId != 0 && (!full.Entity.Tags.TryGetValue(GameTag.CREATOR, out int creator) || creator == 0))
                            full.Entity.Tags[GameTag.CREATOR] = creatorId;
                        if (full.Entity.Tags.TryGetValue(GameTag.CREATOR, out int fullCreator) && fullCreator != 0)
                            full.Entity.Tags[PowerHistoryBuilder.SummonSourceTag] = fullCreator;
                        full.Entity.Tags[GameTag.ZONE] = (int)Zone.PLAY;
                        full.HealthIsMaximum = true;
                        // The client builds referencing text once when shown; it must already know the target entity.
                        foreach (var tag in full.Entity.Tags.Where(t => Actions.PayloadRules.ReferencesEntity(playable.Card, t.Key)
                            && Last.Skip(at + 1).Any(e => e is PowerHistoryFullEntity target && target.Entity.Id == t.Value)).ToList())
                        {
                            full.Entity.Tags.Remove(tag.Key);
                            Add(PowerHistoryBuilder.TagChange(playable.Id, tag.Key, tag.Value));
                        }
                        return true;
                    }
                    if (zone != (int)Zone.PLAY) return false;
                    if (creatorId != 0 && (!full.Entity.Tags.TryGetValue(GameTag.CREATOR, out int publishedCreator) || publishedCreator == 0))
                        full.Entity.Tags[GameTag.CREATOR] = creatorId;
                    if (full.Entity.Tags.TryGetValue(GameTag.CREATOR, out int knownSource) && knownSource != 0)
                        full.Entity.Tags[PowerHistoryBuilder.SummonSourceTag] = knownSource;
                    known = new Dictionary<GameTag, int>(full.Entity.Tags);
                    break;
                }
                if (entry is PowerHistoryBlockStart || entry is PowerHistoryBlockEnd || entry is PowerHistorySubSpellStart
                    || entry is PowerHistorySubSpellEnd || entry is PowerHistoryMetaData meta && meta.Info != null && meta.Info.Contains(playable.Id)
                    || entry is PowerHistoryTagChange zoneChange && zoneChange.EntityId == playable.Id && zoneChange.Tag == GameTag.ZONE
                        && zoneChange.Value != (int)Zone.PLAY)
                    touched = true;
            }
            if (known == null) return false;
            for (int i = at + 1; i < Last.Count; i++)
                if (Last[i] is PowerHistoryTagChange tag && tag.EntityId == playable.Id) known[tag.Tag] = tag.Value;
            if (known.TryGetValue(GameTag.CREATOR, out int knownCreator) && knownCreator != 0) creatorId = knownCreator;
            // SHOW_ENTITY only sets the tags it carries, so tags missing from the snapshot need no change either; a tag the
            // client never got reads as 0.
            foreach (var tag in PowerHistoryBuilder.ShowEntity(playable, creatorId, creatorId).Entity.Tags)
                if (known.TryGetValue(tag.Key, out int value) ? value != tag.Value : tag.Value != 0)
                    Add(PowerHistoryBuilder.TagChange(playable.Id, tag.Key, tag.Value));
            return true;
        }

        // Retail 186852_hearthstone_access_eoe.power.log:3333-3338,3402-3407: right-most neighbour first, then FULL
        // with its final slot. Move only insertion's shifts backward; never move FULL past another row or across an edge/flush.
        private void MoveSummonNeighbourShifts(PowerHistoryFullEntity full, (int Full, int Last) from)
        {
            int at = Last.IndexOf(full), inFull = Full.IndexOf(full);
            if (from.Last > Last.Count || from.Full > Full.Count || inFull < 0
                || !Last.Skip(from.Last).SequenceEqual(Full.Skip(from.Full))) return;
            if (Last.Skip(Math.Min(at, from.Last)).Any(e => e is PowerHistoryBlockStart || e is PowerHistoryBlockEnd
                || e is PowerHistorySubSpellStart || e is PowerHistorySubSpellEnd || e is PowerHistoryResetGame)) return;
            var shifts = Last.Skip(from.Last).OfType<PowerHistoryTagChange>()
                .Where(t => t.EntityId != full.Entity.Id && t.Tag == GameTag.ZONE_POSITION)
                .OrderByDescending(t => t.Value).ToList();
            // A newly created neighbour must still be introduced before any row names it.
            if (shifts.Any(t => Full.FindLastIndex(e => e is PowerHistoryFullEntity neighbour
                && neighbour.Entity.Id == t.EntityId) >= inFull)) return;
            foreach (var list in new[] { Full, Last })
            {
                foreach (var shift in shifts) list.Remove(shift);
                list.InsertRange(list.IndexOf(full), shifts);
            }
        }

        // One rule for every queued activation of a source's own running effect (EnqueueTask, EnqueueNumberTask, whatever task
        // it queues: a summon, a card made in hand or deck, an enchantment, a ComplexTask): the just-closed child block
        // rejoins the block that queued it, including target headers and hits of its own. The client runs a
        // card's play effect once per POWER task list of it (PowerSpellController), so one block per repeat replayed it per
        // repeat (#195: Halazzi once per Lynx); retail sends one POWER block per effect index and creates every card of one
        // effect in it (hsreplay-test-data: Unleash the Hounds, Burgle, Animal Companion). It joins
        // across closed empty sibling blocks: a second Deathrattle of the same death phase that only queued its own summons
        // (two Haunted Creepers, Rivendare) runs before the first one's summons, and moving rows past an empty block changes
        // nothing the client is told. A child that cannot rejoin (a sibling activation with rows of its own between) becomes
        // where the parent's later continuations gather, so they still run together. A leading death phase starts a new repeat
        // wave (Lord Godfrey); nested blocks later in the child (Knife Juggler) stay nested.
        internal bool JoinQueuedContinuation(PowerHistoryBlockStart child, PowerHistoryBlockStart parent)
        {
            if (!_enabled || child == null || parent == null || child.Source != parent.Source) return false;
            int full = Full.FindLastIndex(e => ReferenceEquals(e, child)), last = Last.FindLastIndex(e => ReferenceEquals(e, child));
            int length = Full.Count - full;
            if (full < 1 || last < 1 || Last.Count - last != length || !(Last[Last.Count - 1] is PowerHistoryBlockEnd)) return false;
            int depth = 0;
            bool header = false;
            for (int i = 0; i < length; i++)
            {
                var entry = Last[last + i];
                if (!ReferenceEquals(Full[full + i], entry) || entry is PowerHistoryResetGame) return false;
                if (entry is PowerHistoryBlockStart) depth++;
                else if (entry is PowerHistoryBlockEnd) depth--;
                // The parent's own target again, as the child's leading header (Sapphire Spellstone's copies): dropped on joining.
                else if (i == 1 && entry is PowerHistoryMetaData repeat && repeat.Type == MetaDataType.TARGET && child.Target != 0
                    && child.Target == parent.Target && repeat.Info != null && repeat.Info.Count == 1 && repeat.Info[0] == child.Target)
                    header = true;
            }
            var home = parent.ContinuationHome ?? parent;
            int end = last - 1;
            while (end >= 2 && Last[end] is PowerHistoryBlockEnd && Last[end - 1] is PowerHistoryBlockStart empty
                && !ReferenceEquals(empty, home)) end -= 2;
            int fullEnd = full - (last - end);
            bool joined = !(Last[last + (header ? 2 : 1)] is PowerHistoryBlockStart deaths && deaths.BlockType == BlockType.DEATHS)
                && fullEnd >= 0 && Last[end] is PowerHistoryBlockEnd;
            for (int i = 0; joined && i < last - end; i++) joined = ReferenceEquals(Full[fullEnd + i], Last[end + i]);
            if (joined)
            {
                depth = 1;
                int open = end - 1;
                for (; open >= 0; open--)
                {
                    if (Last[open] is PowerHistoryBlockEnd) depth++;
                    else if (Last[open] is PowerHistoryBlockStart && --depth == 0) break;
                }
                joined = open >= 0 && ReferenceEquals(Last[open], home);
            }
            if (!joined)
            {
                parent.ContinuationHome = child;
                return false;
            }
            if (header) { Full.RemoveAt(full + 1); Last.RemoveAt(last + 1); }
            // [home end, empty blocks, child start, child rows, child end] -> [child rows, child end (closes home), empty blocks]
            var empties = Last.GetRange(end + 1, last - end - 1);
            Full.RemoveRange(fullEnd, last - end + 1); Full.AddRange(empties);
            Last.RemoveRange(end, last - end + 1); Last.AddRange(empties);
            child.ContinuationHome = home;
            return true;
        }

		public string Print(bool fullFlag = true)
		{
			var str = new StringBuilder();
			if (fullFlag)
				Full.ForEach(p => str.Append(p.Print()));
			else
				Last.ForEach(p => str.Append(p.Print()));
			return str.ToString();
		}
	}

	//message PowerHistoryData
	//{
	//    optional PowerHistoryEntity full_entity = 1;
	//    optional PowerHistoryEntity show_entity = 2;
	//    optional PowerHistoryHide hide_entity = 3;
	//    optional PowerHistoryTagChange tag_change = 4;
	//    optional PowerHistoryCreateGame create_game = 5;
	//    optional PowerHistoryStart power_start = 6;
	//    optional PowerHistoryEnd power_end = 7;
	//    optional PowerHistoryMetaData meta_data = 8;
	//    optional PowerHistoryEntity change_entity = 9;
	//}
	public interface IPowerHistoryEntry
	{
		PowerType PowerType { get; }
		string Print();
	}

    public class PowerHistoryResetGame : IPowerHistoryEntry
    {
        public PowerType PowerType => PowerType.RESET_GAME;
        public PowerHistoryCreateGame CreateGame { get; set; }
        public bool SourceIsRewind { get; set; } = true;
        public string Print() => $"{PowerType} SourceIsRewind={SourceIsRewind}\n{CreateGame.Print()}";
    }

	//message PowerHistoryCreateGame
	//{
	//    required Entity game_entity = 1;
	//    repeated Player players = 2;
	//}
	public class PowerHistoryCreateGame : IPowerHistoryEntry
	{
		public PowerType PowerType => PowerType.CREATE_GAME;
		public PowerEntity Game { get; set; }
		public PowerPlayer[] Players { get; set; }
		public string Print()
		{
			var str = new StringBuilder();
			str.AppendLine($"{PowerType}");
			str.AppendLine($" - Game Entity = [{Game.Print()}]");
			foreach (PowerPlayer player in Players)
			{
				str.AppendLine($" - Player Entity = [{player.Print()}]");
			}
			return str.ToString();
		}
	}

	//message PowerHistoryStart
	//{
	//    required HistoryBlock.Type type = 1;
	//    required int32 index = 2;
	//    required int32 source = 3;
	//    required int32 target = 4;
	//    optional string effect_card_id = 5;
	//}
	public class PowerHistoryBlockStart : IPowerHistoryEntry
	{
		public PowerType PowerType => PowerType.BLOCK_START;
		public BlockType BlockType { get; set; }
		public int Index { get; set; } = -1;
		public int? EffectIndex { get; set; }
		public int? TriggerKeyword { get; set; }
		public int Source { get; set; }
		public int Target { get; set; }
		public string EffectCardId { get; set; } = "";
        // History only, never published: the block this block's queued continuations join (itself until one could not;
        // JoinQueuedContinuation).
        internal PowerHistoryBlockStart ContinuationHome;

		public string Print()
		{
			var str = new StringBuilder();
			str.AppendLine($"{PowerType} {BlockType} Entity=[{Source}] EffectCardId={EffectCardId} EffectIndex={EffectIndex ?? Index} Target={Target}"
                + (TriggerKeyword.HasValue ? $" TriggerKeyword={(GameTag)TriggerKeyword.Value}" : ""));
			return str.ToString();
		}
	}

	// History-only presentation of an automatic play (EffectPlayRules): a PLAY block that is never a card play.
	// Every PLAY consumer that counts plays, paid costs or hand reveals must skip it.
	public sealed class PowerHistoryEffectPlayStart : PowerHistoryBlockStart
	{
		public bool ForceShowBigCard { get; set; }
		// The enclosing caster marked CAST_RANDOM_SPELLS for this play (0: none). Not part of the published entry.
		internal int Caster { get; set; }
	}

	//message PowerHistoryEnd
	//{
	//}
	public class PowerHistoryBlockEnd : IPowerHistoryEntry
	{
		public PowerType PowerType => PowerType.BLOCK_END;

		public string Print()
		{
			var str = new StringBuilder();
			str.AppendLine($"{PowerType}");
			return str.ToString();
		}
	}

	public class PowerHistoryFullEntity : IPowerHistoryEntry
	{
		public PowerType PowerType => PowerType.FULL_ENTITY;
		public PowerHistoryEntity Entity { get; set; }
		// History only, never on the wire: HEALTH is the maximum, next to DAMAGE (ShowEntity's form, as retail creates a summon in
		// PLAY: PublishCreatedInPlay), not the current Health an ordinary FullEntity snapshot carries. A method over an internal
		// field, so history serializers that read public members (the canonical history hash) do not see it.
		internal bool HealthIsMaximum;
		public bool CarriesMaximumHealth() => HealthIsMaximum;

		public string Print()
		{
			var str = new StringBuilder();
			str.AppendLine($"{PowerType} - Creating Entity = [{Entity.Print()}]");
			return str.ToString();
		}
	}

	public class PowerHistoryShowEntity : IPowerHistoryEntry
	{
		public PowerType PowerType => PowerType.SHOW_ENTITY;
		public PowerHistoryEntity Entity { get; set; }
		public string Print()
		{
			var str = new StringBuilder();
			str.AppendLine($"{PowerType} - Updating Entity = [{Entity.Print()}]");
			return str.ToString();
		}
	}

	//message PowerHistoryHide
	//{
	//    required int32 entity = 1;
	//    required int32 zone = 2;
	//}
	public class PowerHistoryHideEntity : IPowerHistoryEntry
	{
		public PowerType PowerType => PowerType.HIDE_ENTITY;
		public int EntityID { get; set; }
		public Zone Zone { get; set; }

		public string Print()
		{
			var str = new StringBuilder();
			str.AppendLine($"{PowerType} Entity = [{EntityID}] tag={Zone}");
			return str.ToString();
		}
	}

	//message PowerHistoryTagChange
	//{
	//    required int32 entity = 1;
	//    required int32 tag = 2;
	//    required int32 value = 3;
	//}
	public class PowerHistoryTagChange : IPowerHistoryEntry
	{
		public PowerType PowerType => PowerType.TAG_CHANGE;
		public int EntityId { get; set; }
		public GameTag Tag { get; set; }
		public int Value { get; set; }

		public string Print()
		{
			var str = new StringBuilder();
			str.AppendLine(Model.Tag.TypedTags.ContainsKey(Tag)
				? $"{PowerType} Entity = [{EntityId}] Tag={Tag} Value={Enum.GetName(Model.Tag.TypedTags[Tag], Value)}"
				: $"{PowerType} Entity = [{EntityId}] Tag={Tag} Value={Value}");
			return str.ToString();
		}

		public override string ToString()
		{
			return $"[{EntityId}][{Tag}][{Value}]";
		}
	}

	//message PowerHistoryMetaData
	//{
	//    repeated int32 info = 2;
	//    HistoryMeta.Type type = 3;
	//    int32 data = 4;
	//}
    // Native projects this frozen public burn onto a disposable actor, never the private retained identity.
    public sealed class PowerHistoryRetainedOverdraw : IPowerHistoryEntry
    {
        public PowerType PowerType => PowerType.META_DATA;
        public PowerHistoryEntity Entity { get; set; }
        public int Player { get; set; }
        public string Print() => $"RETAINED_OVERDRAW Player={Player} Entity=[{Entity.Print()}]";
    }

    public class PowerHistorySubSpellStart : IPowerHistoryEntry
    {
        public PowerType PowerType => PowerType.SUB_SPELL_START;
        public string SpellPrefabGuid { get; set; }
        public int Source { get; set; }
        public bool RequirePublicOrigin { get; set; }
        public List<int> Targets { get; set; } = new List<int>();
        public string Print() => $"{PowerType} SpellPrefabGUID={SpellPrefabGuid} Source={Source} TargetCount={Targets.Count} Targets={string.Join(",", Targets)}";
    }

    public class PowerHistorySubSpellEnd : IPowerHistoryEntry
    {
        public PowerType PowerType => PowerType.SUB_SPELL_END;
        public string Print() => PowerType.ToString();
    }

    public class PowerHistoryShuffleDeck : IPowerHistoryEntry
    {
        public PowerType PowerType => PowerType.SHUFFLE_DECK;
        public int PlayerId { get; set; }
        public string Print() => $"{PowerType} PlayerId={PlayerId}";
    }

	public class PowerHistoryMetaData : IPowerHistoryEntry
	{
		public PowerType PowerType => PowerType.META_DATA;
		public MetaDataType Type { get; set; }
		public int Data { get; set; }
		public List<int> Info { get; set; }

		public string Print()
		{
			var str = new StringBuilder();
			str.AppendLine($"{PowerType} Type={Type} Data={Data} Info={string.Join(", ", Info)}");
			return str.ToString();
		}
	}

	public class PowerHistoryChangeEntity : IPowerHistoryEntry
	{
		public PowerType PowerType => PowerType.CHANGE_ENTITY;
		public string CardId { get; set; }
		public PowerHistoryEntity Entity { get; set; }

		public string Print()
		{
			var str = new StringBuilder();
			str.AppendLine($"{PowerType} Type={CardId} - Change Entity = [{Entity.Print()}]");
			return str.ToString();
		}
	}

	//message PowerHistoryEntity
	//{
	//    required int32 entity = 1;
	//    required string name = 2;
	//    repeated Tag tags = 3;
	//}
	//message Tag
	//{
	//    required int32 name = 1;
	//    required int32 value = 2;
	//}
	public class PowerHistoryEntity
	{
		public int Id { get; set; }
		public string Name { get; set; }
		public IDictionary<GameTag, int> Tags { get; set; } = new Dictionary<GameTag, int>();
		public string Print()
		{
			var str = new StringBuilder();
			str.AppendLine($"Id={Id}, Name={Name}, Tags=[");
			foreach (KeyValuePair<GameTag, int> pair in Tags)
			{
				str.AppendLine(Tag.TypedTags.ContainsKey(pair.Key)
					? $"      [{pair.Key},{Enum.GetName(Tag.TypedTags[pair.Key], pair.Value)}]"
					: $"      [{pair.Key},{pair.Value}]");
			}
			str.Append("]");
			return str.ToString();
		}
	}

	//message Player
	//{
	//    required int32 id = 1;
	//    required pegasus.pegasusshared.BnetId game_account_id = 2;
	//    required int32 card_back = 3;
	//    required Entity entity = 4;
	//}
	public class PowerPlayer
	{
		public int PlayerId { get; set; }
		public int AccountId { get; set; }
		public int CardBack { get; set; }
		public PowerEntity PowerEntity { get; set; }
		public string Print()
		{
			var str = new StringBuilder();
			str.Append($"PlayerId={PlayerId}, AccountId={AccountId}, CardBack={CardBack}, Entity=[{PowerEntity.Print()}]");
			return str.ToString();
		}
	}

	//message Entity
	//{
	//    required int32 id = 1;
	//    repeated Tag tags = 2;
	//}
	public class PowerEntity
	{
		public int Id { get; set; }
		public Dictionary<GameTag, int> Tags { get; set; } = new Dictionary<GameTag, int>();
		public string Print()
		{
			var str = new StringBuilder();
			str.AppendLine($"Id={Id} Tags=[");
			foreach (KeyValuePair<GameTag, int> pair in Tags)
			{
				str.AppendLine($"      [{pair.Key},{pair.Value}]");
			}
			str.Append("]");
			return str.ToString();
		}
	}
}
#pragma warning restore CS1591 // Missing XML comment for publicly visible type or member
