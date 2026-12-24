using EngineZone = SabberStoneCore.Enums.Zone;
using EngineState = SabberStoneCore.Enums.State;
using EngineUnknown = SabberStoneCore.Model.Entities.Unknown;
using EngineWeapon = SabberStoneCore.Model.Entities.Weapon;
using EngineMinion = SabberStoneCore.Model.Entities.Minion;
using EngineHero = SabberStoneCore.Model.Entities.Hero;
using EngineController = SabberStoneCore.Model.Entities.Controller;
using EngineGame = SabberStoneCore.Model.Game;
using EngineEntity = SabberStoneCore.Model.Entities.Entity;
using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Threading;
using System.Linq;
using System.Reflection;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

public sealed class FairOptions
{
    public bool RemoveOpponentSecrets;
    internal bool MaskOpponentHand;
    internal int AdditionalOpponentSecretSlots;
    public bool TrackOwnDeck;
    public bool MaterializeOwnDeckTriggers;
#if ENGINE_SOURCE
    public IReadOnlyDictionary<string, int> ExplicitOwnDeck;
    internal OwnDeckLedger Observations;
#endif
    // Reply views only: the simulated replier's opponent is the bot, whose Secrets the bot itself placed and knows.
    internal bool KeepOpponentSecrets;
    // Reply views only, own-deck-value: keep the simulated deck orders, so a card the line added is not sorted to the top by its new id.
    internal bool KeepDeckOrder;
    // AiFixes "carried-cards" (golden factory): the owner's own stored payload that its own hand/board host displays by
    // identity stays in the fair copy. Default false keeps every stored actor private (pre-fix behaviour).
    public bool ShowOwnCarriedCards;
    // AiFixes "death-held" (golden factory): an opponent card whose rules publicly name the minions it holds stays known.
    public bool ShowPublicCaptures;
    // AiFixes "death-chip" (golden factory): the search-free fallbacks score with the pilot's own evaluator. Null keeps the legacy one-ply score.
    public IStateEvaluator FallbackEvaluator;
}

internal sealed class SimulationFailureException : Exception
{
    internal readonly BotAction Action;
    internal SimulationFailureException(BotAction action, Exception cause) : base("Speculative action failed.", cause) { Action = action; }
}

public interface IStateEvaluator
{
    double Evaluate(FairFacts facts);
}

// Snapshots contain values only, so an evaluator cannot walk back to a mutable engine game.
public sealed class FairCard
{
    public readonly int EntityId, Cost, Attack, Health, Damage, Armor, Durability, Position;
    public readonly string CardId;
    public readonly bool Unknown, Taunt, DivineShield, Frozen, Exhausted, GeneratedQuest;
    internal readonly bool HasAttachedEffects;
    public readonly bool HasStoredSpell;
    // doomed-minions: carries a delayed self-destroy (see DoomedMinions); false off the board and for hidden cards.
    public readonly bool Doomed;
    public readonly CardType Type;
    public readonly IReadOnlyDictionary<GameTag, int> Tags;
    internal readonly int CardInternId, ScriptData1, ScriptData2, SpellPower, Dormant;
    // Publish the search epoch and content ID together: snapshots can be read by concurrent searches.
    internal long EndpointInternStamp;
    internal readonly int EndpointSharedSlot = -1;
#if ENGINE_SOURCE
    private readonly EngineZone? snapshotZone;
    private readonly bool silenced;
    private static readonly FairCard[] MaskedHandSlots = new FairCard[20];
    private static readonly IReadOnlyList<FairCard>[] MaskedHands = new IReadOnlyList<FairCard>[22];
    [ThreadStatic] private static (int[] Tags, long First, long Second, Card Definition, FairCard Card)[] fairCardCache;
    [ThreadStatic] private static (Card Definition, FairCard View)[] branchCards;

    internal static IReadOnlyList<FairCard> MaskedHand(SabberStoneCore.Model.Zones.HandZone hand)
    {
        int count = hand.Count;
        int owner = hand.Controller.PlayerId - 1;
        if ((uint)owner >= 2 || count > 10) return null;
        for (int i = 0; i < count; i++)
            if (!TryMaskedSlot(hand.ReadSlot(i), out int slot) || slot != owner * 10 + i) return null;
        int key = owner * 11 + count;
        var cached = Volatile.Read(ref MaskedHands[key]);
        if (cached != null) return cached;
        var cards = new FairCard[count];
        for (int i = 0; i < count; i++) cards[i] = For(hand.ReadSlot(i));
        return Interlocked.CompareExchange(ref MaskedHands[key], Array.AsReadOnly(cards), null) ?? MaskedHands[key];
    }

    private static bool TryMaskedSlot(IPlayable card, out int slot)
    {
        if (card is EngineUnknown && card.NativeTags.Count == 3 && card.AuraEffects == null &&
            card.Zone?.Type == EngineZone.HAND && card.NativeTags.TryGetValue(GameTag.CONTROLLER, out int owner) &&
            (uint)(owner - 1) < 2 && (uint)card.ZonePosition < 10 &&
            card[GameTag.ZONE] == (int)EngineZone.HAND && card[GameTag.ZONE_POSITION] == card.ZonePosition + 1 &&
            card.Cost == 0)
        {
            slot = (owner - 1) * 10 + card.ZonePosition;
            return true;
        }
        slot = -1;
        return false;
    }
#endif

    internal static FairCard For(IPlayable card)
    {
#if ENGINE_SOURCE
        if (TryMaskedSlot(card, out int slot))
            return MaskedHandSlots[slot] ?? InstallMaskedCard(slot, card);
        if (card.NativeTags is EntityData data && !card.Card.IsQuest && CanCacheEffects(card))
        {
            if (data.CachedFairCard is FairCard cached && ReferenceEquals(data.CachedFairDefinition, card.Card) &&
                cached.Matches(card))
                return cached;
            FairCard created = null;
            if (data.TryReadFrozenIdentity(out var tags, out long first, out long second))
            {
                var cache = fairCardCache ??= new (int[], long, long, Card, FairCard)[512];
                int index = (System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(tags) ^
                    (int)first ^ (int)(first >> 32) ^ (int)second ^ (int)(second >> 32)) & (cache.Length - 1);
                ref var slotCache = ref cache[index];
                if (ReferenceEquals(slotCache.Tags, tags) && slotCache.First == first && slotCache.Second == second &&
                    ReferenceEquals(slotCache.Definition, card.Card) && slotCache.Card.Matches(card))
                {
                    created = slotCache.Card;
                    data.CachedFairTags = created.Tags;
                }
                else
                {
                    created = Capture(card, data);
                    slotCache = (tags, first, second, card.Card, created);
                }
            }
            created ??= Capture(card, data);
            data.CachedFairDefinition = card.Card;
            data.CachedFairCard = created;
            return created;
        }
#endif
        return new FairCard(card);
    }

#if ENGINE_SOURCE
    private static FairCard Capture(IPlayable card, EntityData data)
    {
        // Independent rollout branches can reach the same board with different tag
        // arrays. Only cache plain minions and hand actors, and validate the full tag
        // set plus dynamic attributes on a hit. Never retain mutable actors or games.
        if (!FairBotState.FastPath || card.AuraEffects != null || card.AppliedEnchantments is { Count: > 0 } ||
            card is EngineUnknown || card is not EngineMinion && card.Zone?.Type != EngineZone.HAND)
            return new FairCard(card);
        var cache = branchCards ??= new (Card, FairCard)[1024];
        int index = unchecked(card.Card.InternId * 397 ^ card.Id * 31 ^ data.Count * 127 ^ card.ZonePosition * 11);
        ref var entry = ref cache[index & (cache.Length - 1)];
        if (ReferenceEquals(entry.Definition, card.Card) && entry.View.Tags is FairTags tags &&
            tags.Matches(data) && entry.View.Matches(card))
        {
            // FairCard's constructor initializes the engine's printed stat caches.
            if (card is EngineMinion minion) { _ = minion.AttackDamage; _ = minion.Health; }
            data.CachedFairTags = tags;
            return entry.View;
        }
        var result = new FairCard(card);
        entry = (card.Card, result);
        return result;
    }

    private bool Matches(IPlayable card) =>
        EntityId == (card is EngineUnknown ? 0 : card.Id) &&
        snapshotZone == card.Zone?.Type && Position == card.ZonePosition && Cost == card.Cost &&
        HasAttachedEffects == ((card.AppliedEnchantments?.Count ?? 0) != 0 && card is not EngineUnknown) &&
        HasStoredSpell == (card is not EngineUnknown && SabberStoneCore.Actions.PayloadRules.WeaponSpellDbfId(card) != 0) &&
        (card is not EngineMinion minion || MatchesMinion(minion)) &&
        (card is not EngineHero hero || MatchesHero(hero)) &&
        (card is not BoardObject location || Durability == location.Durability) &&
        (card is not EngineWeapon weapon || Durability == weapon.Durability && Attack == weapon.AttackDamage);

    private static FairCard InstallMaskedCard(int slot, IPlayable card)
    {
        var created = new FairCard(card, slot);
        return Interlocked.CompareExchange(ref MaskedHandSlots[slot], created, null) ?? created;
    }

    private static bool CanCacheEffects(IPlayable card)
    {
        if (card.AppliedEnchantments is not { Count: > 0 } effects) return true;
        if (card is EngineMinion && card.Zone?.Type == EngineZone.PLAY)
        {
            for (int i = 0; i < effects.Count; i++)
                if (effects[i].Power?.DeathrattleTask != null) return false;
            return true;
        }
        return !DeathMeasures.Holds(card.Card.Id);
    }

    private bool MatchesCharacter(Character character) =>
        CantAttack == character.CantAttack && CantAttackHeroes == character.CantAttackHeroes &&
        AttacksThisTurn == character.NumAttacksThisTurn &&
        AttackLimit == (character[GameTag.MEGA_WINDFURY] > 0 ? 4 : character.HasWindfury ? 2 : 1) &&
        Frozen == character.IsFrozen && Stealth == character.HasStealth && Immune == character.IsImmune;

    private bool MatchesMinion(EngineMinion minion)
    {
        minion.PeekStats(out int attack, out int maxHealth, out int damage);
        return Attack == attack && Damage == damage && Health == maxHealth - damage &&
            Armor == minion.Armor && Taunt == minion.HasTaunt && DivineShield == minion.HasDivineShield &&
            silenced == minion.IsSilenced && Untouchable == minion.Untouchable &&
            RushOnly == minion.AttackableByRush && MatchesCharacter(minion) &&
            (snapshotZone != EngineZone.PLAY || Doomed == DoomedMinions.Of(minion));
    }

    private bool MatchesHero(EngineHero hero) =>
        Attack == hero.AttackDamage && Health == hero.Health && Damage == hero.Damage &&
        Armor == hero.Armor && MatchesCharacter(hero);
#endif

    internal FairCard(IPlayable card, int endpointSharedSlot = -1)
    {
        EndpointSharedSlot = endpointSharedSlot;
        Unknown = card is EngineUnknown; EntityId = Unknown ? 0 : card.Id; CardId = Unknown ? null : card.Card.Id;
#if ENGINE_SOURCE
        CardInternId = Unknown ? 0 : card.Card.InternId;
        snapshotZone = card.Zone?.Type;
        silenced = card is EngineMinion snapshotMinion && snapshotMinion.IsSilenced;
#endif
        if (Unknown && !card.Card.IsQuest)
        {
            Type = card.Card.Type; Cost = card.Cost; Position = card.ZonePosition;
            Exhausted = card[GameTag.EXHAUSTED] != 0;
            AttackLimit = card[GameTag.MEGA_WINDFURY] > 0 ? 4 : 1;
            Tags = FairTags.For(card);
            ScriptData1 = ReadTag(GameTag.TAG_SCRIPT_DATA_NUM_1);
            ScriptData2 = ReadTag(GameTag.TAG_SCRIPT_DATA_NUM_2);
            SpellPower = ReadTag(GameTag.SPELLPOWER);
            Dormant = ReadTag(GameTag.DORMANT);
            return;
        }
#if ENGINE_SOURCE
        HasStoredSpell = !Unknown && SabberStoneCore.Actions.PayloadRules.WeaponSpellDbfId(card) != 0;
        if (card.Card.IsQuest) {
            var origin = card;
            // Parallel quest components inherit their root's provenance; installation is not generation.
            for (int i = 0; i < 8 && origin[GameTag.DISPLAYED_CREATOR] != 0
                && card.Game.IdEntityDic.TryGetValue(origin[GameTag.DISPLAYED_CREATOR], out var parent)
                && !(parent is EngineUnknown) && QuestValue.IsQuest(parent.Card.Id); i++) origin = parent;
            GeneratedQuest = origin[GameTag.DISPLAYED_CREATOR] != 0
                || card.Game.HistoryFacts.Query.Discoveries().Any(f => f.EntityIdsKnown && f.SelectedEntityIds.Contains(origin.Id));
        }
#endif
        HasAttachedEffects = !Unknown && (card.AppliedEnchantments?.Count ?? 0) > 0;
        Type = card.Card.Type; Cost = card.Cost; Position = card.ZonePosition;
        var character = card as Character;
        Attack = character?.AttackDamage ?? (card as EngineWeapon)?.AttackDamage ?? 0;
        Health = character?.Health ?? 0; Armor = character?.Armor ?? 0; Damage = character?.Damage ?? 0;
        Durability = (card as EngineWeapon)?.Durability ?? 0;
#if ENGINE_SOURCE
        if (card is BoardObject location) Durability = location.Durability;
#endif
        Taunt = (card as EngineMinion)?.HasTaunt ?? false;
        DivineShield = (card as EngineMinion)?.HasDivineShield ?? false;
        Frozen = character?.IsFrozen ?? false; Exhausted = card[GameTag.EXHAUSTED] != 0;
        CantAttack = character?.CantAttack ?? false;
        CantAttackHeroes = character?.CantAttackHeroes ?? false;
        Stealth = character?.HasStealth ?? false; Immune = character?.IsImmune ?? false;
        AttacksThisTurn = character?.NumAttacksThisTurn ?? 0;
        AttackLimit = card[GameTag.MEGA_WINDFURY] > 0 ? 4 : character?.HasWindfury == true ? 2 : 1;
#if ENGINE_SOURCE
        Untouchable = (card as EngineMinion)?.Untouchable ?? false;
        RushOnly = (card as EngineMinion)?.AttackableByRush ?? false;
#endif
        var minion = card as EngineMinion;
        if (minion != null && card.Zone?.Type == EngineZone.PLAY) {
            FairDeathValue death = default, reborn = default, rebornDeath = default;
            bool hasDeathValues = false;
            Doomed = DoomedMinions.Of(minion);
            if (!minion.IsSilenced) Triggers = TriggerMeasures.For(card.Card.Id);
            if (minion.HasDeathrattle && !minion.IsSilenced && card.Power?.DeathrattleTask != null) {
                death = FairDeathValue.For(card.Card, card.Card);
                hasDeathValues = true;
                Death = DeathMeasures.For(card.Card, card.Card);
            }
            var effects = card.AppliedEnchantments;
            if (effects != null)
                for (int i = 0; i < effects.Count; i++)
                    if (effects[i].Power?.DeathrattleTask != null) {
                        death = death.Plus(FairDeathValue.For(effects[i].Card, card.Card));
                        hasDeathValues = true;
                        var granted = DeathMeasures.For(effects[i].Card, card.Card);
                        Death = Death == null ? granted : Death.Plus(granted);
                    }
            if (card[GameTag.REBORN] != 0 && card[GameTag.HAS_BEEN_REBORN] == 0) {
                reborn = FairDeathValue.Body(card.Card, 1);
                hasDeathValues = true;
                if (card.Card.Power?.DeathrattleTask != null) {
                    rebornDeath = FairDeathValue.For(card.Card, card.Card);
                    RebornDeath = DeathMeasures.For(card.Card, card.Card);
                }
            }
            if (hasDeathValues) deathValues = new DeathValues(death, reborn, rebornDeath);
        }
#if ENGINE_SOURCE
        // Captured minions a held card brings back; the hand's privacy mask removes these enchantments from hidden hands.
        else if (!Unknown && (card.AppliedEnchantments?.Count ?? 0) > 0 && DeathMeasures.Holds(card.Card.Id)) {
            var held = new List<string>();
            foreach (var effect in card.AppliedEnchantments)
                if (effect.CapturedCard != null && effect.CapturedCard.Type == CardType.MINION) held.Add(effect.CapturedCard.Id);
            if (held.Count != 0) Held = held.ToArray();
        }
#endif
        bool quest = card.Card.IsQuest;
        Tags = quest ? new FairTags(card.NativeTags, card[GameTag.QUEST_PROGRESS], card[GameTag.QUEST_PROGRESS_TOTAL], true)
            : FairTags.For(card);
        ScriptData1 = ReadTag(GameTag.TAG_SCRIPT_DATA_NUM_1);
        ScriptData2 = ReadTag(GameTag.TAG_SCRIPT_DATA_NUM_2);
        SpellPower = ReadTag(GameTag.SPELLPOWER);
        Dormant = ReadTag(GameTag.DORMANT);
    }
    private int ReadTag(GameTag tag) => Tags.TryGetValue(tag, out int value) ? value : 0;
    private sealed class DeathValues
    {
        internal readonly FairDeathValue Death, Reborn, RebornDeath;
        internal DeathValues(FairDeathValue death, FairDeathValue reborn, FairDeathValue rebornDeath)
        {
            Death = death;
            Reborn = reborn;
            RebornDeath = rebornDeath;
        }
    }
    private readonly DeathValues deathValues;
    public FairDeathValue DeathValue => deathValues == null ? default : deathValues.Death;
    public FairDeathValue RebornValue => deathValues == null ? default : deathValues.Reborn;
    public FairDeathValue RebornDeathValue => deathValues == null ? default : deathValues.RebornDeath;
    // death-value (AiFixes): measured data for the same public effects; null when there is none. Only that flag reads them.
    public readonly FairDeathMeasure Death, RebornDeath;
    // trigger-value (AiFixes): measured printed event triggers of a working board minion; null when there are none. Only that flag reads them.
    public readonly FairTriggerMeasure[] Triggers;
    public readonly IReadOnlyList<string> Held;
    public readonly bool CantAttack, CantAttackHeroes, Stealth, Immune, Untouchable, RushOnly;
    public readonly int AttacksThisTurn, AttackLimit;
}

// Value-only summaries of public card definitions; never execute tasks or inspect creator/payload identities.
public struct FairDeathValue
{
    public double Bodies, Attack, Health, Cost, Taunt, Shield, Cards, OpponentCards, Other;
    public bool Any => Bodies != 0 || Cards != 0 || OpponentCards != 0 || Other != 0;
    public FairDeathValue Plus(FairDeathValue b) => new FairDeathValue {
        Bodies = Bodies + b.Bodies, Attack = Attack + b.Attack, Health = Health + b.Health,
        Cost = Cost + b.Cost, Taunt = Taunt + b.Taunt, Shield = Shield + b.Shield,
        Cards = Cards + b.Cards, OpponentCards = OpponentCards + b.OpponentCards, Other = Other + b.Other };
    internal static FairDeathValue Body(SabberStoneCore.Model.Card c, int health = 0) => new FairDeathValue {
        Bodies = 1, Attack = c.ATK, Health = health > 0 ? health : c.Health, Cost = c.Cost,
        Taunt = c[GameTag.TAUNT] != 0 ? 1 : 0, Shield = c[GameTag.DIVINE_SHIELD] != 0 ? 1 : 0 };
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, FairDeathValue> definitions
        = new System.Collections.Concurrent.ConcurrentDictionary<string, FairDeathValue>(StringComparer.Ordinal);
    private static readonly Func<string, FairDeathValue> describe = Describe;
    // "Resummon this minion" enchantments bind the host at use; every other row is a pure function of the effect.
    internal static bool HostBound(string effectId) => definitions.GetOrAdd(effectId, describe).Bodies < 0;
    internal static FairDeathValue For(SabberStoneCore.Model.Card effect, SabberStoneCore.Model.Card host)
    {
        // Resummons use the printed body, not buffs, damage, Battlecry or granted Deathrattles.
        var value = definitions.GetOrAdd(effect.Id, describe);
        return value.Bodies < 0 ? Body(host) : value;
    }
    private static int Number(string value)
    {
        switch (value.ToLowerInvariant()) { case "a": case "an": case "one": return 1; case "two": return 2; case "three": return 3; }
        int n; return int.TryParse(value, out n) ? Math.Min(7, n) : 1;
    }
    private static FairDeathValue Describe(string id)
    {
        var card = SabberStoneCore.Model.Cards.FromId(id);
        string text = System.Text.RegularExpressions.Regex.Replace(card.Text ?? "", "<[^>]+>|\\[x\\]", "")
            .Replace("\\n", " ").Replace("&", " ").Replace("#", "").Replace('_', ' ');
        text = System.Text.RegularExpressions.Regex.Replace(text, "\\s+", " ").Trim();
        int start = text.IndexOf("Deathrattle:", StringComparison.OrdinalIgnoreCase);
        if (start >= 0) text = text.Substring(start + "Deathrattle:".Length).Trim();
        if (text.Equals("Resummon this minion.", StringComparison.OrdinalIgnoreCase))
            return new FairDeathValue { Bodies = -1 }; // Cached template; For binds the public host definition.
        if (text.StartsWith("Summon", StringComparison.OrdinalIgnoreCase) && text.IndexOf("opponent", StringComparison.OrdinalIgnoreCase) >= 0)
            return new FairDeathValue { Other = -3 };
        // Recognise only simple standalone promises. Complex/conditional script text keeps the bounded fallback.
        var match = System.Text.RegularExpressions.Regex.Match(text,
            @"^Summon (a|an|one|two|three|[1-7]) random ([1-9])-Cost minions?\.$", System.Text.RegularExpressions.RegexOptions.IgnoreCase);
        if (match.Success) {
            int n = Number(match.Groups[1].Value), cost = Number(match.Groups[2].Value);
            // shortcut: cost-sized vanilla body prior; use pool moments if random-summon decisions need finer pricing.
            return new FairDeathValue { Bodies = n, Attack = n * cost, Health = n * cost, Cost = n * cost };
        }
        match = System.Text.RegularExpressions.Regex.Match(text,
            @"^Summon (a|an|one|two|three|[1-7]) ([0-9]+)/([0-9]+) [^.]+\.$", System.Text.RegularExpressions.RegexOptions.IgnoreCase);
        if (match.Success) {
            int n = Number(match.Groups[1].Value);
            var summon = card.Power?.DeathrattleTask as SabberStoneCore.Tasks.SimpleTasks.SummonTask;
            if (summon?.Card != null) {
                var body = Body(summon.Card); var result = new FairDeathValue();
                for (int i = 0; i < n; i++) result = result.Plus(body);
                return result;
            }
            return new FairDeathValue { Bodies = n, Attack = n * double.Parse(match.Groups[2].Value, System.Globalization.CultureInfo.InvariantCulture),
                Health = n * double.Parse(match.Groups[3].Value, System.Globalization.CultureInfo.InvariantCulture), Taunt = text.IndexOf("Taunt", StringComparison.OrdinalIgnoreCase) >= 0 ? n : 0 };
        }
        match = System.Text.RegularExpressions.Regex.Match(text, @"^Draw (a|one|two|three|[1-7]) cards?\.$", System.Text.RegularExpressions.RegexOptions.IgnoreCase);
        if (match.Success) return new FairDeathValue { Cards = Number(match.Groups[1].Value) };
        match = System.Text.RegularExpressions.Regex.Match(text,
            @"^Your opponent draws (a|one|two|three|[1-7]) cards?\.$", System.Text.RegularExpressions.RegexOptions.IgnoreCase);
        if (match.Success) return new FairDeathValue { OpponentCards = Number(match.Groups[1].Value) };
        // Known drawbacks must not get the generic positive retained-effect premium.
        if (id == "FP1_001" || id == "CORE_FP1_001") return new FairDeathValue { Other = -5 };
        if (id == "FP1_029" || id == "CORE_FP1_029") return new FairDeathValue { OpponentCards = 1 };
        // shortcut: opaque/conditional effects retain a modest prior, not a claim about a sampled outcome.
        return new FairDeathValue { Other = 3 };
    }
}

public sealed class FairPlayer
{
    public readonly int PlayerId, Mana, BaseMana, DeckCount;
    public readonly int MaxMana, Fatigue, Corpses;
    public readonly int CoinReplacement, JadeGolem;
    public readonly CardClass Class;
    public readonly PlayState PlayState;
    public readonly FairCard Hero, HeroPower, Weapon;
    public readonly IReadOnlyList<FairCard> Board, Hand, Locations, Auras, Quests, QuestEffects;
    public readonly IReadOnlyList<FairCard> PlayerEffects;
    public readonly IReadOnlyDictionary<GameTag, int> PublicTags;
    // own-deck-value: deck cards this search added or improved. Simulated identities only: a masked real card stays out.
    public readonly IReadOnlyList<FairCard> DeckAdded, DeckUpgraded;
    public readonly IReadOnlyList<string> PendingQuestRewards;
    // Entity -> publicly completed quest ID; never the hidden reward definition.
    public readonly IReadOnlyDictionary<int, string> OpaqueQuestRewards;
    internal FairPlayer(EngineController player, bool own = false, IReadOnlyDictionary<int, string> opaqueRewards = null,
        HashSet<int> deckRoot = null, int hiddenSecrets = 0, bool hideHand = false)
    {
        List<FairCard> added = null, upgraded = null;
        if (deckRoot != null
#if ENGINE_SOURCE
            && !player.DeckZone.IsCleanDeckObservation(deckRoot)
#endif
            )
        {
            for (int i = 0; i < player.DeckZone.Count; i++) {
#if ENGINE_SOURCE
                var c = player.DeckZone.ReadSlot(i);
#else
                var c = player.DeckZone[i];
#endif
                if (c is EngineUnknown) continue;
                if (!deckRoot.Contains(c.Id)) (added ??= new List<FairCard>()).Add(FairCard.For(c));
                else if (c.AppliedEnchantments?.Count > 0) (upgraded ??= new List<FairCard>()).Add(FairCard.For(c));
            }
#if ENGINE_SOURCE
            if (added == null && upgraded == null) player.DeckZone.CacheCleanDeckObservation(deckRoot);
#endif
        }
        DeckAdded = added == null ? NoCards : Array.AsReadOnly(added.ToArray());
        DeckUpgraded = upgraded == null ? NoCards : Array.AsReadOnly(upgraded.ToArray());
        Dictionary<int, string> handRewards = null;
        if (opaqueRewards != null && opaqueRewards.Count != 0)
            for (int i = 0; i < player.HandZone.Count; i++) {
#if ENGINE_SOURCE
                int id = player.HandZone.ReadSlot(i).Id;
#else
                int id = player.HandZone[i].Id;
#endif
                if (opaqueRewards.TryGetValue(id, out var reward))
                    (handRewards ?? (handRewards = new Dictionary<int, string>())).Add(id, reward);
            }
        OpaqueQuestRewards = handRewards == null ? NoRewards : new ReadOnlyDictionary<int, string>(handRewards);
        PlayerId = player.PlayerId; Mana = player.RemainingMana; BaseMana = player.BaseMana;
        int maxRes = player[GameTag.MAXRESOURCES];
        MaxMana = maxRes > 0 ? maxRes : 10;
        Fatigue = player[GameTag.FATIGUE];
        Corpses = player[GameTag.CORPSES];
#if ENGINE_SOURCE
        CoinReplacement = player[SabberStoneCore.Actions.PayloadRules.CoinReplacement];
        JadeGolem = player.JadeGolem;
#endif
        Class = player.BaseClass;
        OverloadOwed = player.OverloadOwed; OverloadLocked = player.OverloadLocked;
        // One pass over the secret zone, lists only on a hit: most players hold neither secrets nor quests.
        List<int> secretIds = null; List<FairCard> secretCards = null, quests = null;
        foreach (var c in player.SecretZone) {
            if (c.IsSecret) {
                (secretIds ?? (secretIds = new List<int>())).Add(c.Id);
                if (own) (secretCards ??= new List<FairCard>()).Add(FairCard.For(c));
            }
            // Quests are revealed on installation, including the opponent's quests and parallel components.
            if (c.Card.IsQuest) (quests ?? (quests = new List<FairCard>())).Add(new FairCard(c));
        }
        SecretEntityIds = secretIds == null ? NoIds : Array.AsReadOnly(secretIds.ToArray());
        SecretCount = SecretEntityIds.Count + hiddenSecrets;
        Secrets = secretCards == null ? NoCards : Array.AsReadOnly(secretCards.ToArray());
        Quests = quests == null ? NoCards : Array.AsReadOnly(quests.ToArray());
        List<FairCard> questEffects = null;
        var applied = player.AppliedEnchantments;
        if (applied != null)
            for (int i = 0; i < applied.Count; i++)
                if (QuestValue.IsPlayerEffect(applied[i].Card.Id)) (questEffects ?? (questEffects = new List<FairCard>())).Add(FairCard.For(applied[i]));
        QuestEffects = questEffects == null ? NoCards : Array.AsReadOnly(questEffects.ToArray());

        List<FairCard> playerEffects = null;
        AddPlayerEffects(applied, ref playerEffects);
        AddPlayerEffects(player.Hero?.AppliedEnchantments, ref playerEffects);
        PlayerEffects = playerEffects == null ? NoCards : Array.AsReadOnly(playerEffects.ToArray());

        PublicTags = SnapshotPublicTags(player);
#if ENGINE_SOURCE
        // A full hand defers a publicly specified payout. Read only its public creator link, never queued card data.
        if (player.PendingQuestRewards.Count == 0) PendingQuestRewards = Array.Empty<string>();
        else {
            var publicQuests = player.SecretZone.Cast<IPlayable>().Concat(player.GraveyardZone)
                .Where(c => c.Card.IsQuest).ToDictionary(c => c.Id, c => QuestValue.For(c.Card.Id));
            PendingQuestRewards = Array.AsReadOnly(player.PendingQuestRewards.Select(r => {
                QuestValue.Recipe recipe; return publicQuests.TryGetValue(r.CreatorId, out recipe) ? recipe?.Reward : null;
            }).Where(id => id != null).ToArray());
        }
#else
        PendingQuestRewards = new string[0];
#endif
        DeckCount = player.DeckZone.Count; PlayState = player.PlayState;
        Hero = FairCard.For(player.Hero);
#if ENGINE_SOURCE
        var power = player.Hero.ReadHeroPower();
        HeroPower = FairCard.For(power.Game == player.Game || SabberStoneCore.Actions.CostRules.CanReadBorrowedHandCost(player, power)
            ? power : player.Hero.HeroPower);
#else
        HeroPower = FairCard.For(player.Hero.HeroPower);
#endif
        Weapon = player.Hero.Weapon == null ? null : FairCard.For(player.Hero.Weapon);
        Board = Snapshot(player.BoardZone);
        // The count-only view preserves hand size without inspecting hidden definitions.
        Hand = hideHand ? Array.AsReadOnly(new FairCard[player.HandZone.Count]) :
#if ENGINE_SOURCE
            (!own ? FairCard.MaskedHand(player.HandZone) : null) ??
#endif
            Snapshot(player.HandZone);
#if ENGINE_SOURCE
        var locations = player.BoardZone.GetLocations();
        Locations = SnapshotList(locations);
        Auras = SnapshotList(player.SecretZone.Auras);
#else
        Locations = NoCards;
        Auras = NoCards;
#endif
    }

    internal static FairTags SnapshotPublicTags(EngineController player)
    {
#if ENGINE_SOURCE
        if (player.NativeTags is EntityData data)
        {
            if (data.CachedFairTags is FairTags cached) return cached;
            Span<KeyValuePair<GameTag, int>> publicTags = data.Count <= 128
                ? stackalloc KeyValuePair<GameTag, int>[data.Count]
                : new KeyValuePair<GameTag, int>[data.Count];
            int count = 0;
            foreach (var pair in data)
                if (pair.Value != 0 && IsPublicCounterTag(pair.Key))
                    publicTags[count++] = pair;
            var snapshot = count == 0 ? FairTags.Empty : FairTags.FromPublicTags(publicTags.Slice(0, count));
            data.CachedFairTags = snapshot;
            return snapshot;
        }
#endif
        List<KeyValuePair<GameTag, int>> matched = null;
        foreach (var pair in player.NativeTags)
            if (pair.Value != 0 && IsPublicCounterTag(pair.Key))
                (matched ??= new List<KeyValuePair<GameTag, int>>()).Add(pair);
        return matched == null ? FairTags.Empty : new FairTags(matched, 0, 0, false);
    }
    // Shared empties: immutable, and most snapshots have no secrets, quests, locations or auras.
    private static readonly IReadOnlyList<FairCard> NoCards = Array.Empty<FairCard>();
    private static readonly IReadOnlyList<int> NoIds = Array.Empty<int>();
    private static readonly IReadOnlyDictionary<int, string> NoRewards = new ReadOnlyDictionary<int, string>(new Dictionary<int, string>());


    private static void AddPlayerEffects(List<Enchantment> enchantments, ref List<FairCard> effects)
    {
        if (enchantments == null) return;
        foreach (IPlayable e in enchantments)
            if (!(e is EngineUnknown) && !string.IsNullOrEmpty(e?.Card?.Id))
                (effects ?? (effects = new List<FairCard>())).Add(FairCard.For(e));
    }

    private static bool IsPublicCounterTag(GameTag tag)
    {
#if ENGINE_SOURCE
        if (tag == SabberStoneCore.Actions.HeraldRules.Progress
            || tag == SabberStoneCore.Actions.HeraldRules.Profile
            || tag == GameTag.IMBUE
            || tag == GameTag.CORPSES_SPENT_THIS_GAME
            || tag == (GameTag)4806
            || tag == SabberStoneCore.Actions.PayloadRules.CoinReplacement)
            return true;
#endif
        if ((int)tag >= 1000) return false;
        switch (tag) {
            case GameTag.ENTITY_ID:
            case GameTag.PLAYER_ID:
            case GameTag.TEAM_ID:
            case GameTag.CONTROLLER:
            case GameTag.ZONE:
            case GameTag.CARDTYPE:
            case GameTag.PLAYSTATE:
            case GameTag.MULLIGAN_STATE:
            case GameTag.HERO_ENTITY:
            case GameTag.HERO_POWER:
            case GameTag.FIRST_PLAYER:
            case GameTag.CURRENT_PLAYER:
            case GameTag.STARTHANDSIZE:
            case GameTag.MAXHANDSIZE:
            case GameTag.TIMEOUT:
            case GameTag.TURN:
            case GameTag.STEP:
            case GameTag.NEXT_STEP:
            case GameTag.RESOURCES:
            case GameTag.RESOURCES_USED:
            case GameTag.TEMP_RESOURCES:
            case GameTag.MAXRESOURCES:
            case GameTag.OVERLOAD_OWED:
            case GameTag.OVERLOAD_LOCKED:
            case GameTag.FATIGUE:
            case GameTag.CORPSES:
            case GameTag.NUM_TURNS_LEFT:
            case GameTag.NUM_TURNS_IN_PLAY:
            case GameTag.NUM_CARDS_DRAWN_THIS_TURN:
            case GameTag.NUM_CARDS_PLAYED_THIS_TURN:
            case GameTag.NUM_MINIONS_PLAYED_THIS_TURN:
            case GameTag.NUM_OPTIONS_PLAYED_THIS_TURN:
            case GameTag.COMBO_ACTIVE:
            case GameTag.COMBO:
            case GameTag.LAST_CARD_PLAYED:
            case GameTag.LAST_AFFECTED_BY:
            case GameTag.CANT_DRAW:
            case GameTag.CANT_PLAY:
            case GameTag.JUST_PLAYED:
            case GameTag.REVEALED:
            case GameTag.TAG_LAST_KNOWN_COST_IN_HAND:
                return false;
            default:
                return true;
        }
    }

    private static IReadOnlyList<FairCard> Snapshot<T>(SabberStoneCore.Model.Zones.Zone<T> zone) where T : IPlayable
    {
        int count = zone.Count;
        if (count == 0) return NoCards;
#if ENGINE_SOURCE
        var previous = zone.ObservationSnapshot as ReadOnlyCollection<FairCard>;
        FairCard[] cards = previous?.Count == count ? null : new FairCard[count];
#else
        var cards = new FairCard[count];
#endif
        for (int i = 0; i < count; i++)
        {
#if ENGINE_SOURCE
            var card = FairCard.For(zone is SabberStoneCore.Model.Zones.HandZone hand
                ? hand.ReadObservationSlot(i) : zone.ReadSlot(i));
            if (cards == null)
            {
                if (ReferenceEquals(card, previous[i])) continue;
                cards = new FairCard[count];
                for (int j = 0; j < i; j++) cards[j] = previous[j];
            }
            cards[i] = card;
#else
            cards[i] = FairCard.For(zone[i]);
#endif
        }
#if ENGINE_SOURCE
        if (cards == null) return previous;
        var snapshot = Array.AsReadOnly(cards);
        zone.ObservationSnapshot = snapshot;
        return snapshot;
#else
        return cards;
#endif
    }
    private static IReadOnlyList<FairCard> SnapshotList<T>(IReadOnlyList<T> source) where T : IPlayable
    {
        if (source.Count == 0) return NoCards;
        var cards = new FairCard[source.Count];
        for (int i = 0; i < cards.Length; i++) cards[i] = FairCard.For(source[i]);
        return cards;
    }

    public readonly int OverloadOwed, OverloadLocked;
    public readonly int SecretCount;
    public readonly IReadOnlyList<FairCard> Secrets;
    public readonly IReadOnlyList<int> SecretEntityIds;
}

// Sorted arrays in place of SortedDictionary + ReadOnlyDictionary: same order and lookups, far fewer objects per snapshot card, no enum boxing on Mono.
internal sealed class FairTags : IReadOnlyDictionary<GameTag, int>
{
    internal long EndpointInternStamp;
    private readonly int[] keys, values;
    internal static readonly FairTags Empty = new FairTags(Array.Empty<KeyValuePair<GameTag, int>>(), 0, 0, false);
    internal int[] RawKeys => keys;
    internal int[] RawValues => values;
    public int Count { get; }
#if ENGINE_SOURCE
    internal bool Matches(EntityData data)
    {
        if (Count != data.Count) return false;
        for (int i = 0; i < Count; i++)
            if (!data.TryGetValue((GameTag)keys[i], out int value) || value != values[i]) return false;
        return true;
    }

    internal static FairTags FromPublicTags(ReadOnlySpan<KeyValuePair<GameTag, int>> tags)
    {
        var keys = new int[tags.Length];
        var values = new int[tags.Length];
        for (int i = 0; i < tags.Length; i++)
        {
            keys[i] = (int)tags[i].Key;
            values[i] = tags[i].Value;
        }
        Array.Sort(keys, values);
        return new FairTags(keys, values);
    }

    private FairTags(int[] keys, int[] values)
    {
        this.keys = keys;
        this.values = values;
        Count = keys.Length;
    }
#endif
    internal static FairTags For(IPlayable card)
    {
        var tags = card.NativeTags;
        if (tags.Count == 0) return Empty;
#if ENGINE_SOURCE
        if (tags is EntityData data)
        {
            if (data.CachedFairTags is FairTags cached) return cached;
            var created = new FairTags(tags, 0, 0, false);
            data.CachedFairTags = created;
            return created;
        }
#endif
        return new FairTags(tags, 0, 0, false);
    }
    internal FairTags(IEnumerable<KeyValuePair<GameTag, int>> native, int progress, int total, bool quest)
    {
#if ENGINE_SOURCE
        if (!quest && native is EntityData cached)
        {
            Count = cached.GetSortedTagPairs(out keys, out values);
            return;
        }
#endif
        int extra = quest ? 2 : 0;
        int size = native is ICollection<KeyValuePair<GameTag, int>> collection ? collection.Count + extra : 8;
        var k = size == 0 ? Array.Empty<int>() : new int[size];
        var v = size == 0 ? Array.Empty<int>() : new int[size];
        int n = 0;
#if ENGINE_SOURCE
        if (native is EntityData data) n = data.CopyTagPairs(k, v);
        else
#endif
            foreach (var pair in native) {
                if (n + extra >= k.Length) { Array.Resize(ref k, Math.Max(8, k.Length * 2)); Array.Resize(ref v, k.Length); }
                k[n] = (int)pair.Key; v[n++] = pair.Value;
            }
        if (quest) {
            SetQuestTag(GameTag.QUEST_PROGRESS, progress);
            SetQuestTag(GameTag.QUEST_PROGRESS_TOTAL, total);
        }
        Array.Sort(k, v, 0, n);
        keys = k; values = v; Count = n;

        void SetQuestTag(GameTag tag, int value)
        {
            int at = Array.IndexOf(k, (int)tag, 0, n);
            if (at >= 0) v[at] = value;
            else { k[n] = (int)tag; v[n++] = value; }
        }
    }
    public bool TryGetValue(GameTag key, out int value)
    {
        int at = Array.BinarySearch(keys, 0, Count, (int)key);
        value = at >= 0 ? values[at] : 0; return at >= 0;
    }
    public bool ContainsKey(GameTag key) => Array.BinarySearch(keys, 0, Count, (int)key) >= 0;
    public int this[GameTag key] => TryGetValue(key, out int value) ? value : throw new KeyNotFoundException();
    public IEnumerable<GameTag> Keys { get { for (int i = 0; i < Count; i++) yield return (GameTag)keys[i]; } }
    public IEnumerable<int> Values { get { for (int i = 0; i < Count; i++) yield return values[i]; } }
    public IEnumerator<KeyValuePair<GameTag, int>> GetEnumerator() { for (int i = 0; i < Count; i++) yield return new KeyValuePair<GameTag, int>((GameTag)keys[i], values[i]); }
    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
}
public sealed class FairFacts
{
    public readonly int Turn, CurrentPlayerId, DistinctFriendlyCharactersDamagedThisTurn, OpponentSecretCount;
    public readonly bool HealingDoesDamage;
    public readonly FairPlayer Own, Opponent;
    public readonly IReadOnlyDictionary<string, int> OwnDeckKnowledge;
    // Derived public bounds belong to this immutable snapshot, including the reversed reply perspective.
    internal long? OwnThreatBound, OpponentThreatBound;
    internal FairFacts(EngineGame game, EngineController owner, int opponentSecrets, IReadOnlyDictionary<string, int> ownDeck,
        IReadOnlyDictionary<int, string> opaqueRewards = null, Dictionary<int, HashSet<int>> deckRoots = null,
        int hiddenOpponentSecrets = 0, bool hideOpponentHand = false)
    {
        Turn = game.Turn; CurrentPlayerId = game.CurrentPlayer.PlayerId;
        HashSet<int> ownRoot = null, opponentRoot = null;
        if (deckRoots != null) { deckRoots.TryGetValue(owner.PlayerId, out ownRoot); deckRoots.TryGetValue(owner.Opponent.PlayerId, out opponentRoot); }
        Own = new FairPlayer(owner, true, opaqueRewards, ownRoot);
        Opponent = new FairPlayer(owner.Opponent, false, opaqueRewards, opponentRoot, hiddenOpponentSecrets, hideOpponentHand);
        OpponentSecretCount = opponentSecrets; OwnDeckKnowledge = ownDeck;
        HealingDoesDamage = owner.ControllerAuraEffects[GameTag.HEALING_DOES_DAMAGE] != 0;
#if ENGINE_SOURCE
        if (!HealingDoesDamage && owner.AppliedEnchantments is { } effects)
            for (int i = 0; i < effects.Count; i++)
                if (effects[i].Card.Id == "CATA_301e") { HealingDoesDamage = true; break; }
        DistinctFriendlyCharactersDamagedThisTurn = game.HistoryFacts.DistinctCharactersDamagedThisTurn(owner.Id);
#endif
    }
}

public sealed class BotAction : IEquatable<BotAction>
{
    public readonly PlayerTaskType Type;
    public readonly int Source, Target, ChooseOne, Position;
    private readonly string choices;
    internal string ChoicesText => choices;
    private BotAction(PlayerTask task)
    {
        Type = task.PlayerTaskType;
        Source = TaskSource(task);
        Target = TaskTarget(task);
        ChooseOne = task.ChooseOne;
        Position = (task as PlayCardTask)?.ZonePosition ?? -1;
        choices = task is ChooseTask pick ? string.Join(",", pick.Choices) : "";
    }
    internal static int TaskSource(PlayerTask task) => task.Source?.Id ??
        (task.PlayerTaskType == PlayerTaskType.HERO_POWER ? task.Controller.Hero.HeroPower.Id
            : task.PlayerTaskType == PlayerTaskType.HERO_ATTACK ? task.Controller.Hero.Id : 0);
    internal static int TaskTarget(PlayerTask task) =>
#if ENGINE_SOURCE
        task.ActionTarget?.Id ?? 0;
#else
        task.Target?.Id ?? 0;
#endif
    public static BotAction From(PlayerTask task) => new BotAction(task);
    internal static string TaskText(PlayerTask task) =>
        $"{task.PlayerTaskType}:{TaskSource(task)}:{TaskTarget(task)}:{task.ChooseOne}:{(task as PlayCardTask)?.ZonePosition ?? -1}:{(task is ChooseTask pick ? string.Join(",", pick.Choices) : "")}";
    public PlayerTask Resolve(IEnumerable<PlayerTask> legal) => legal.Single(Matches);
    internal bool Matches(PlayerTask task) => Type == task.PlayerTaskType && Source == TaskSource(task)
        && Target == TaskTarget(task) && ChooseOne == task.ChooseOne
        && Position == ((task as PlayCardTask)?.ZonePosition ?? -1)
        && choices == (task is ChooseTask pick ? string.Join(",", pick.Choices) : "");
    public bool Equals(BotAction other) => other != null && Type == other.Type && Source == other.Source
        && Target == other.Target && ChooseOne == other.ChooseOne && Position == other.Position && choices == other.choices;
    public override bool Equals(object obj) => Equals(obj as BotAction);
    public string WithoutPosition => $"{Type}:{Source}:{Target}:{ChooseOne}:{choices}";
    internal int FamilyHash()
    {
        unchecked {
            int hash = (int)Type;
            hash = hash * 397 ^ Source;
            hash = hash * 397 ^ Target;
            hash = hash * 397 ^ ChooseOne;
            return hash * 397 ^ choices.GetHashCode();
        }
    }
    public override int GetHashCode() { unchecked { return FamilyHash() * 397 ^ Position; } }
    public override string ToString() => $"{Type}:{Source}:{Target}:{ChooseOne}:{Position}:{choices}";
}

// A fair view fails closed on hidden history. Debug engines wrap task failures in TaskException, so search
// boundaries must recognise the private-history cause anywhere in the chain (live 2026-10-26: EDR_251).
internal static class FairHistory
{
    internal static bool IsPrivate(Exception error)
    {
        for (var e = error; e != null; e = e.InnerException)
            if (e is NotSupportedException && e.Message.StartsWith("Private historical ", StringComparison.Ordinal)) return true;
        return false;
    }
    internal static string PrivateCause(Exception error)
    {
        for (var e = error; e != null; e = e.InnerException)
            if (e is NotSupportedException && e.Message.StartsWith("Private historical ", StringComparison.Ordinal)) return e.Message;
        return error.Message;
    }
}
internal sealed class PrivateDiscardTally
{
    private int applied, discarded; private string first;
    internal int Applied => Volatile.Read(ref applied);
    internal int Discarded => Volatile.Read(ref discarded);
    internal string First => first;
    private int reported;
    internal bool TryReport() => Interlocked.Exchange(ref reported, 1) == 0;
    internal void Apply() => Interlocked.Increment(ref applied);
    internal void Discard(Exception error)
    {
        if (Interlocked.Increment(ref discarded) == 1) first = FairHistory.PrivateCause(error);
    }
}
// The planner gets this sealed view, never an authoritative EngineGame or a foreign PlayerTask.
public sealed class FairBotState
{
    // Scoped to a synchronous search worker. Root creation and the reference verifier stay opt-in.
    [field: ThreadStatic] internal static bool FastPath { get; set; }
    // Only effects created by this player's known cards can add their identity to a fair search key.
    // carried-reuse: what the bot's own entity-reference hosts carry. A payload hidden from this view reads as its masked definition.
    internal string OwnCarriedKey()
    {
#if ENGINE_SOURCE
        var bot = Bot;
        var b = new System.Text.StringBuilder();
        foreach (var host in bot.HandZone.Cast<IPlayable>().Concat(bot.BoardZone.Slots)) {
            if (host == null || !SabberStoneCore.Actions.PayloadRules.ReferencesEntity(host.Card, GameTag.TAG_SCRIPT_DATA_NUM_1)) continue;
            if (game.IdEntityDic.TryGetValue(host[GameTag.TAG_SCRIPT_DATA_NUM_1], out var payload)) b.Append(host.Id).Append('=').Append(payload.Card.Id).Append(',');
        }
        return b.ToString();
#else
        return "";
#endif
    }
    internal string OwnVisibleEffectsKey()
    {
#if ENGINE_SOURCE
        var effects = VisibleEffects(null);
        if (effects == null) return "";
        effects.Sort(StringComparer.Ordinal);
        return string.Join(",", effects);
#else
        return "";
#endif
    }
#if ENGINE_SOURCE
    internal void CollectOwnVisibleEffects(List<(int Host, int Card, int Creator)> effects)
    {
        effects.Clear();
        VisibleEffects(effects);
        if (effects.Count > 1) effects.Sort();
    }

    // Both key encoders must use the same visibility and residence tests. The
    // structural key needs a canonical multiset, independent of display ordering.
    private List<string> VisibleEffects(List<(int Host, int Card, int Creator)> structural)
    {
        var bot = Bot;
        List<string> effects = null;
        AddPlayer(bot);
        AddPlayer(bot.Opponent);
        AddZone(bot.HandZone);
        AddZone(bot.SecretZone);
        return effects;

        void AddPlayer(EngineController player)
        {
            Add(player);
            Add(player.Hero);
            Add(player.Hero.ReadHeroPower());
            Add(player.Hero.Weapon);
            if (player.BoardZone.HasLocations) {
                var slots = player.BoardZone.Slots;
                for (int i = 0; i < slots.Count; i++) Add(slots[i]);
            } else AddZone(player.BoardZone);
            AddZone(player.GraveyardZone);
        }
        void AddZone<T>(SabberStoneCore.Model.Zones.Zone<T> zone) where T : IPlayable
        {
            for (int i = 0; i < zone.Count; i++)
                if (zone.ReadSlot(i).AppliedEnchantments?.Count > 0) Add(zone[i]);
        }
        void Add(IEntity host)
        {
            var enchantments = host?.AppliedEnchantments;
            if (enchantments == null || enchantments.Count == 0 || host is EngineUnknown) return;
            for (int i = 0; i < enchantments.Count; i++) {
                var effect = enchantments[i];
                var creator = effect.Creator;
                if (creator == null || creator is EngineUnknown || creator.Controller.PlayerId != owner) continue;
                var zone = creator.Zone?.Type;
                if (zone != EngineZone.PLAY && zone != EngineZone.GRAVEYARD && zone != EngineZone.HAND) continue;
                if (structural != null) structural.Add((host.Id, effect.Card.InternId, creator.Id));
                else (effects ?? (effects = new List<string>())).Add(host.Id + ":" + effect.Card.Id + ":" + creator.Id);
            }
        }
    }
#endif
    internal Action<string> FaultReporter;
    // Shared by every state of one decision: how many simulated actions applied, and how many a fair view discarded as private history.
    private PrivateDiscardTally discards;
    // A decision whose every simulated action was discarded as private history has not been searched at all; say so (#81).
    internal void ReportAllDiscarded()
    {
        if (discards != null && discards.Discarded > 0 && discards.Applied == 0 && discards.TryReport())
            FaultReporter?.Invoke("private-history-all-discarded discarded=" + discards.Discarded + " error=" + discards.First);
    }
    // Card.HistoryDisplay targets that render a stored card's identity in its host's text.
    private static readonly GameTag[] DisplayTags = { GameTag.TAG_SCRIPT_DATA_NUM_1, GameTag.TAG_SCRIPT_DATA_NUM_2, (GameTag)2921 }; // 2921 = TAG_SCRIPT_DATA_NUM_6 (absent from the vendor engine DLL)
    internal void ReportFault(SimulationFailureException error) =>
        FaultReporter?.Invoke("simulation-fault action=" + error.Action + " error=" + error.InnerException);
    private FairBotState InheritReporter(FairBotState state)
    {
        state.FaultReporter = FaultReporter;
        state.hideOpponentHand = hideOpponentHand;
        state.discards = discards;
        state.fallbackEvaluator = fallbackEvaluator;
        state.deckRoots = deckRoots;
        if (opaqueQuestRewards.Count != 0)
            state.opaqueQuestRewards = opaqueQuestRewards.Where(p => state.game.IdEntityDic.TryGetValue(p.Key, out var card)
                && card.Zone?.Type == EngineZone.HAND).ToDictionary(p => p.Key, p => p.Value);
        return state;
    }
    private static readonly IReadOnlyDictionary<int, string> emptyQuestRewards = new Dictionary<int, string>();
    private IReadOnlyDictionary<int, string> opaqueQuestRewards = emptyQuestRewards;
    // own-deck-value: each player's deck slots, by PlayerId, when the root view was built. Reply views keep them across the owner flip.
    private Dictionary<int, HashSet<int>> deckRoots;
    private IStateEvaluator fallbackEvaluator;
    // The search-free policies (BoundedFallbackJob, FastFinish) value a state here, so a clock cut plays by the same rules as the search.
    internal bool FallbackUsesEvaluator => fallbackEvaluator != null;
    internal double FallbackValue(bool zeroDoomed = false) => fallbackEvaluator != null ? fallbackEvaluator.Evaluate(Facts) : Evaluate(zeroDoomed);
    private EngineGame game;
    internal EngineGame FingerprintGame => game;
#if ENGINE_SOURCE
    internal HistoryFacts SharedHistoryPrefix { get; private set; }
#endif
    internal int CurrentPlayerId => game.CurrentPlayer.PlayerId;
    internal PlayState OwnPlayState => Bot.PlayState;
    private readonly int owner;
    private readonly DeckStyle style;
    private readonly int opponentSecretCount;
    private bool hideOpponentHand;
    private readonly int[] opponentSecretSlots;
    private readonly IReadOnlyDictionary<string, int> ownDeckKnowledge;
    internal bool OwnDeckKnowledgeIsSorted => ownDeckKnowledge.Count <= 1 || ownDeckKnowledge is SortedOwnDeckKnowledge;

    private sealed class SortedOwnDeckKnowledge : IReadOnlyDictionary<string, int>
    {
        private readonly KeyValuePair<string, int>[] entries;
        private volatile SortedOwnDeckKnowledge lastDeparture;
        private readonly string departedCard;
#if ENGINE_SOURCE
        internal readonly int[] Encoding;
        internal ReadOnlySpan<KeyValuePair<string, int>> Entries => entries;
#endif
        internal SortedOwnDeckKnowledge(IEnumerable<KeyValuePair<string, int>> deck)
            : this(deck.OrderBy(pair => pair.Key, StringComparer.Ordinal).ToArray()) { }

        private SortedOwnDeckKnowledge(KeyValuePair<string, int>[] entries, int[] encoding = null, string departedCard = null)
        {
            this.entries = entries;
            this.departedCard = departedCard;
#if ENGINE_SOURCE
            Encoding = encoding ?? new int[entries.Length * 2];
            if (encoding != null) return;
            int i = 0;
            foreach (var pair in entries)
            {
                Encoding[i++] = Card.InternCardId(pair.Key);
                Encoding[i++] = pair.Value;
            }
#endif
        }

        public int Count => entries.Length;
        public IEnumerable<string> Keys => entries.Select(pair => pair.Key);
        public IEnumerable<int> Values => entries.Select(pair => pair.Value);
        public int this[string key] => TryGetValue(key, out int value) ? value : throw new KeyNotFoundException();
        public bool ContainsKey(string key) => Find(key) >= 0;
        public bool TryGetValue(string key, out int value)
        {
            int index = Find(key);
            value = index >= 0 ? entries[index].Value : 0;
            return index >= 0;
        }
        public IEnumerator<KeyValuePair<string, int>> GetEnumerator() =>
            ((IEnumerable<KeyValuePair<string, int>>)entries).GetEnumerator();
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();

        private int Find(string key)
        {
            int low = 0, high = entries.Length - 1;
            while (low <= high)
            {
                int middle = (low + high) >> 1;
                int order = string.CompareOrdinal(entries[middle].Key, key);
                if (order == 0) return middle;
                if (order < 0) low = middle + 1;
                else high = middle - 1;
            }
            return -1;
        }

        internal SortedOwnDeckKnowledge Departed(string definition)
        {
            var cached = lastDeparture;
            if (cached != null && cached.departedCard == definition) return cached;
            int index = Find(definition);
            if (index < 0) return this;
            int count = entries[index].Value;
            bool remove = count == 1;
            var updated = new KeyValuePair<string, int>[entries.Length - (remove ? 1 : 0)];
            Array.Copy(entries, updated, index);
            int suffix = index;
            if (!remove) updated[suffix++] = new KeyValuePair<string, int>(entries[index].Key, count - 1);
            Array.Copy(entries, index + 1, updated, suffix, entries.Length - index - 1);
#if ENGINE_SOURCE
            var encoding = new int[updated.Length * 2];
            if (!remove)
            {
                Encoding.CopyTo(encoding, 0);
                encoding[index * 2 + 1] = count - 1;
            }
            else
            {
                Array.Copy(Encoding, encoding, index * 2);
                Array.Copy(Encoding, (index + 1) * 2, encoding, index * 2, (updated.Length - index) * 2);
            }
            return lastDeparture = new SortedOwnDeckKnowledge(updated, encoding, definition);
#else
            return lastDeparture = new SortedOwnDeckKnowledge(updated, departedCard: definition);
#endif
        }

        internal void AppendTo(System.Text.StringBuilder builder)
        {
            foreach (var pair in entries) builder.Append('|').Append(pair.Key).Append('=').Append(pair.Value);
        }
    }

#if ENGINE_SOURCE
    internal int[] OwnDeckEncoding => (ownDeckKnowledge as SortedOwnDeckKnowledge)?.Encoding;
#endif

    internal void AppendOwnDeckKnowledge(System.Text.StringBuilder builder)
    {
        if (ownDeckKnowledge is SortedOwnDeckKnowledge sorted) sorted.AppendTo(builder);
        else
            foreach (var pair in OwnDeckKnowledgeIsSorted ? ownDeckKnowledge :
                (IEnumerable<KeyValuePair<string, int>>)ownDeckKnowledge.OrderBy(pair => pair.Key, StringComparer.Ordinal))
                builder.Append('|').Append(pair.Key).Append('=').Append(pair.Value);
    }
    private readonly bool materializeOwnDeckTriggers;
    internal BotAction RewindKeep { get; }
    private EngineController Bot => game.Player1.PlayerId == owner ? game.Player1 : game.Player2;
    private FairBotState(EngineGame game, int owner, DeckStyle style, BotAction rewindKeep = null,
        int opponentSecretCount = 0, IReadOnlyDictionary<string, int> ownDeckKnowledge = null, bool materializeOwnDeckTriggers = false,
        int[] opponentSecretSlots = null)
    {
        this.game = game; this.owner = owner; this.style = style; RewindKeep = rewindKeep;
        this.opponentSecretCount = opponentSecretCount;
        this.opponentSecretSlots = opponentSecretSlots ?? Array.Empty<int>();
        this.materializeOwnDeckTriggers = materializeOwnDeckTriggers;
        this.ownDeckKnowledge = ownDeckKnowledge ?? new ReadOnlyDictionary<string, int>(new Dictionary<string, int>(StringComparer.Ordinal));
    }
    public static FairBotState Create(EngineGame source, int owner, int artificialSeed, DeckStyle style, FairOptions options = null)
        => CreateCore(source, owner, artificialSeed, style, options, false);
    // The caller has already projected and sampled this game. Keep that hypothesis fixed for lethal search.
    internal static FairBotState FromSampledWorld(EngineGame game, int owner, DeckStyle style) =>
        new FairBotState(game, owner, style);
    // The sampled game supplies simulation draws. The actor still knows only the original multiset.
    internal FairBotState WithSampledWorld(EngineGame sampled)
    {
        var state = InheritReporter(new FairBotState(sampled, owner, style, RewindKeep, opponentSecretCount,
            ownDeckKnowledge, materializeOwnDeckTriggers, opponentSecretSlots));
        state.hideOpponentHand = true;
        return state;
    }
    // Bound the optional public-hand reconstruction, never the ability to make a move.
    // These are work bounds for the root-state scans, not a deadline. Past 8,192 history facts or 65,536 packet entries
    // the opponent-hand reconstruction is skipped (the hand stays unknown); past 8,192 facts the Secret-coverage check
    // also reports "incomplete" instead of certifying anything. The bot keeps searching and moving either way.
    internal const int RootHistoryLimit = 8192;
    internal const int RootPacketHistoryLimit = 65536;
#if ENGINE_SOURCE
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<EngineGame, object> historyLimitLogged
        = new System.Runtime.CompilerServices.ConditionalWeakTable<EngineGame, object>();
    internal static Action<string> HistoryLimitLog = message => Console.Error.WriteLine(message);
#endif
    internal sealed class FairWorldTemplate
    {
        private readonly Func<int, FairBotState> instantiate;
        internal FairWorldTemplate(Func<int, FairBotState> instantiate) { this.instantiate = instantiate; }
        internal FairBotState Instantiate(int artificialSeed)
        {
            using var timing = SearchPhaseTiming.Measure(SearchPhaseTiming.Phase.Instantiate);
            return instantiate(artificialSeed);
        }
    }

#if ENGINE_SOURCE
    // The common template has a fixed observed bag and only anonymous deck slots.
    // Keep slot order and ordinal definitions immutable across worlds. Shuffle indices
    // independently per seed so even duplicate definitions retain the same origin flags.
    private sealed class FixedDeckSample
    {
        private readonly (int Id, int Position)[] slots;
        private readonly OwnDeckLedger.Slot[] cards;

        internal static FixedDeckSample TryCreate(EngineController player, SortedOwnDeckKnowledge known,
            Dictionary<string, int> originals)
        {
            if (known == null) return null;
            var deck = player.DeckZone;
            for (int i = 0; i < deck.Count; i++)
                if (deck.ReadSlot(i) is not EngineUnknown) return null;
            int count = 0;
            foreach (var entry in known.Entries) count += entry.Value;
            if (count > deck.Count) return null;
            return new FixedDeckSample(player, known, originals);
        }

        private FixedDeckSample(EngineController player, SortedOwnDeckKnowledge known, Dictionary<string, int> originals)
        {
            var deck = player.DeckZone;
            slots = new (int, int)[deck.Count];
            for (int i = 0; i < slots.Length; ++i) slots[i] = (deck.ReadSlot(i).Id, i);
            Array.Sort(slots, (a, b) => a.Id.CompareTo(b.Id));
            cards = new OwnDeckLedger.Slot[deck.Count];
            int written = 0;
            foreach (var pair in known.Entries)
            {
                originals.TryGetValue(pair.Key, out int original);
                for (int i = 0; i < pair.Value; ++i)
                    cards[written++] = new OwnDeckLedger.Slot(pair.Key, i < original);
            }
        }

        internal void Deal(EngineController player, int seed, bool materialize, Dictionary<int, bool> origins)
        {
            var deck = player.DeckZone;
            Span<int> order = cards.Length <= 128 ? stackalloc int[cards.Length] : new int[cards.Length];
            for (int i = 0; i < order.Length; ++i) order[i] = i;
            var random = new Random(seed);
            for (int i = order.Length - 1; i > 0; --i)
            {
                int j = random.Next(i + 1);
                int saved = order[i]; order[i] = order[j]; order[j] = saved;
            }
            for (int i = 0; i < slots.Length; ++i)
            {
                var card = cards[order[i]];
                var slot = slots[i];
                if (materialize && card.Definition != null)
                    ReplaceUnknown(player.Game, player, deck.ReadSlot(slot.Position), card.Definition, slot.Position);
                origins.Add(slot.Id, card.Original);
            }
        }
    }
#endif

    internal static FairWorldTemplate CreateTemplate(EngineGame source, int owner, DeckStyle style, FairOptions options)
    {
        using var timing = SearchPhaseTiming.Measure(SearchPhaseTiming.Phase.CreateTemplate);
        var chooser = source.Player1.PlayerId == owner ? source.Player1 : source.Player2;
#if ENGINE_SOURCE
        if (chooser.Choice?.ChoiceAction != ChoiceAction.REWIND && source.Rewind?.Stage != SabberStoneCore.Model.Rewind.RewindStage.Offered)
        {
            bool illusion = false;
            for (int id = 0; id < source.IdEntityDic.Capacity; id++)
                if (source.IdEntityDic.At(id) is IPlayable actor && SabberStoneCore.Actions.PayloadRules.IsStored(actor)
                    && actor[SabberStoneCore.Actions.PayloadRules.Key] == SabberStoneCore.Actions.NativeTailRules.IllusionKey)
                { illusion = true; break; }
            if (!illusion) return new FairWorldTemplate(PrepareWorld(source, owner, 0, style, options, exact: false, template: true));
        }
#endif
        return new FairWorldTemplate(seed => Create(source, owner, seed, style, options));
    }

    private static FairBotState CreateCore(EngineGame source, int owner, int artificialSeed, DeckStyle style, FairOptions options, bool exact)
        => PrepareWorld(source, owner, artificialSeed, style, options, exact, template: false)(artificialSeed);

    private static Func<int, FairBotState> PrepareWorld(EngineGame source, int owner, int artificialSeed, DeckStyle style,
        FairOptions options, bool exact, bool template)
    {
#if ENGINE_SOURCE
        bool reconstructHand = source.HistoryFacts.RecordCount <= RootHistoryLimit
            && (source.PowerHistory?.Full.Count ?? 0) <= RootPacketHistoryLimit;
        if (!exact && !reconstructHand) lock (historyLimitLogged) {
            if (!historyLimitLogged.TryGetValue(source, out _)) {
                historyLimitLogged.Add(source, new object());
                HistoryLimitLog?.Invoke("fair-hand-knowledge-limit facts=" + source.HistoryFacts.RecordCount
                    + " packets=" + (source.PowerHistory?.Full.Count ?? 0) + "; opponent hand reconstruction skipped");
            }
        }
#endif
        BotAction keep = null;
        var chooser = source.Player1.PlayerId == owner ? source.Player1 : source.Player2;
        if (chooser.PlayerId != owner) throw new ArgumentOutOfRangeException(nameof(owner));
        // Controller.Opponent initializes a serialized cache; do not touch it on the authoritative game.
        var opponent = chooser == source.Player1 ? source.Player2 : source.Player1;
        int secretCount = opponent.SecretZone.Count(card => card.IsSecret) + (options?.AdditionalOpponentSecretSlots ?? 0);
#if ENGINE_SOURCE
        OwnDeckLedger samplingLedger = null;
        if (!exact && options?.ExplicitOwnDeck == null && options != null && (options.TrackOwnDeck || options.MaterializeOwnDeckTriggers))
        {
            options.Observations = OwnDeckLedger.Observe(source, chooser, options.Observations);
            samplingLedger = options.Observations;
        }
        if (chooser.Choice?.ChoiceAction == ChoiceAction.REWIND)
            keep = BotAction.From(ChooseTask.Pick(chooser, source.Rewind.KeepEntityId));
        // Own Secrets are the bot's own knowledge: the golden path (TrackOwnDeck) keeps them live in the clone so they
        // trigger in simulated replies. Opponent Secrets are always removed and only counted. Legacy views still reject.
        if (keep == null && (chooser.SecretZone.Any(card => card.IsSecret) && options?.TrackOwnDeck != true
            || secretCount != 0 && options?.RemoveOpponentSecrets != true && options?.KeepOpponentSecrets != true))
            throw new NotSupportedException("Fair search does not model secrets.");
        // The chooser sees its own pending offers, including Dark Gift/Tracking picks that are still DECK entities.
        var offered = chooser.Choice?.Choices is { } optionsOffered ? new HashSet<int>(optionsOffered) : new HashSet<int>();
        if (chooser.Choice?.SourceId > 0) offered.Add(chooser.Choice.SourceId);
        foreach (int id in offered.ToArray())
        {
            int bound = source.IdEntityDic[id][SabberStoneCore.Actions.DiscoverRealRules.BoundEntity];
            if (bound != 0) offered.Add(bound);
            int gift = source.IdEntityDic[id][GameTag.DARK_GIFT_ENTITY];
            if (gift != 0) offered.Add(gift);
        }
        var copy = exact ? source.CloneExact() : FastPath && template
            ? source.CloneForSimulation(artificialSeed, history: false, suppressPowerHistory: true, fastPath: true)
            : source.CloneForSimulation(artificialSeed);
        // The summary and simulated delivery must use the same public promise, never a queued private ID.
        foreach (var player in new[] { copy.Player1, copy.Player2 }) {
            if (player.PendingQuestRewards.Count == 0) continue;
            var recipes = player.SecretZone.Cast<IPlayable>().Concat(player.GraveyardZone)
                .Where(c => c.Card.IsQuest).ToDictionary(c => c.Id, c => QuestValue.For(c.Card.Id));
            var pending = player.PendingQuestRewards.ToArray(); player.PendingQuestRewards.Clear();
            foreach (var reward in pending)
                if (recipes.TryGetValue(reward.CreatorId, out var recipe) && recipe != null)
                    player.PendingQuestRewards.Enqueue((recipe.Reward, reward.CreatorId));
        }
        var handProjection = exact || !reconstructHand || options?.MaskOpponentHand == true ? null :
            copy.HistoryFacts.ProjectForFairView(copy, owner);
        var publicHand = handProjection == null ? null :
            PublicHandKnowledge.Read(source, opponent, handProjection, options?.ShowPublicCaptures == true);
        // Retain the public quest as the prior's source, not the privately crafted reward identity.
        var opaqueRewards = publicHand?.Where(p => p.Value.OpaqueQuest != null).ToDictionary(p => p.Key, p => p.Value.OpaqueQuest)
            ?? new Dictionary<int, string>();
        foreach (int id in opaqueRewards.Keys) publicHand.Remove(id);
        // Promoted offers can leave duplicate Setaside references; clone creates a separate actor for each residence.
        bool removedStale = false;
        foreach (var player in new[] { copy.Player1, copy.Player2 })
            foreach (var stale in player.SetasideZone.Where(c => !ReferenceEquals(c, copy.IdEntityDic[c.Id])).ToArray())
            {
                player.SetasideZone.Remove(stale);
                removedStale = true;
            }
        copy.RedactSetupDecksForFairView();
        var copyChooser = copy.Player1.PlayerId == owner ? copy.Player1 : copy.Player2;
        // Rebuild remembered slots before history projection too: current hidden transforms/tags are not observations.
        if (publicHand != null)
            foreach (var pair in publicHand) {
                var actor = copy.IdEntityDic[pair.Key]; var player = actor.Controller;
                Mask(copy, player, actor);
                ReplaceUnknown(copy, player, copy.IdEntityDic[pair.Key], pair.Value.Id);
                copy.IdEntityDic[pair.Key][GameTag.COST] = pair.Value.Cost;
            }
        var choices = copyChooser.Choice?.Choices;
        // Proxy offers reveal their bound deck actors too; project their residence before restoring the real offer list.
        if (!removedStale && choices == null && publicHand?.Count == 0) copy.UseFairHistoryProjection(handProjection);
        else
        {
            if (choices != null) copyChooser.Choice.Choices = offered.ToList();
            try { copy.ProjectHistoryForFairView(owner, publicHand?.Keys); }
            finally { if (choices != null) copyChooser.Choice.Choices = choices; }
        }
#else
        var offered = new HashSet<int>();
        if (options != null && (options.TrackOwnDeck || options.MaterializeOwnDeckTriggers))
            throw new NotSupportedException("Own-deck knowledge requires the source engine history API.");
        if (chooser.SecretZone.Any(card => card.IsSecret) || secretCount != 0 && options?.RemoveOpponentSecrets != true)
            throw new NotSupportedException("Fair search does not model secrets.");
        int cloneIndex = source.NextCloneIndex;
        EngineGame copy;
        try { copy = source.Clone(logging:false, resetRandomSeed:true, history:false); }
        finally { source.NextCloneIndex = cloneIndex; }
#endif
        // Resolve dependents before replacing parents: some Choose One options have no privacy tag.
        var privateActors = new HashSet<int>(new[] { copy.Player1, copy.Player2 }.SelectMany(player =>
            player.DeckZone.Where(card => !offered.Contains(card.Id)
                && !(exact && options?.MaterializeOwnDeckTriggers == true && !(card is EngineUnknown)))
                .Concat(player.PlayerId == owner ? Enumerable.Empty<IPlayable>() : player.HandZone.Where(card => !offered.Contains(card.Id)))
                .Select(card => card.Id)));
#if ENGINE_SOURCE
        var observations = exact ? null : options?.Observations ?? OwnDeckLedger.Observe(source, chooser, null);
        var visibleOffboard = new HashSet<int>();
        var publicAppearances = new Dictionary<int, long>();
        foreach (var fact in copy.HistoryFacts.Records)
            if (fact is HistoryCardFact appearance && appearance.DefinitionKnown)
            {
                visibleOffboard.Add(appearance.EntityId);
                publicAppearances[appearance.EntityId] = appearance.Sequence;
            }
        if (observations != null)
            for (int id = 0; id < copy.IdEntityDic.Capacity; id++)
                if (copy.IdEntityDic.At(id) is IPlayable actor && actor.Controller.PlayerId == owner && observations.Observed(id))
                    visibleOffboard.Add(id);
        // A known definition does not identify the actor after a hidden deck departure.
        var lastResidence = new Dictionary<int, ResidenceChangedFact>(copy.IdEntityDic.Count);
        foreach (var fact in source.HistoryFacts.Records)
            if (fact is ResidenceChangedFact residence) lastResidence[residence.EntityId] = residence;
        foreach (var residence in lastResidence.Values)
            if (residence.Zone == EngineZone.DECK && !residence.Entered
                && (!publicAppearances.TryGetValue(residence.EntityId, out long appearance) || appearance <= residence.Sequence))
                visibleOffboard.Remove(residence.EntityId);
        foreach (var actor in copyChooser.HandZone.Concat(copyChooser.BoardZone.Slots)
            .Concat(offered.Where(copy.IdEntityDic.ContainsKey).Select(id => copy.IdEntityDic[id])))
            foreach (var branch in actor.ChooseOnePlayables ?? Array.Empty<IPlayable>())
                if (branch != null) visibleOffboard.Add(branch.Id);
        // The chooser saw and kept its own Discover selection. A suspended recipe can still hold it offboard
        // (Qonzu's second choice); it stays known until it next enters or leaves a hand or deck.
        foreach (var discovery in source.HistoryFacts.Query.Discoveries().Where(d => d.ControllerId == chooser.Id && d.EntityIdsKnown))
            foreach (int id in discovery.SelectedEntityIds)
                if (copy.IdEntityDic.TryGetValue(id, out var kept) && kept.Controller.PlayerId == owner && kept.Zone?.Type == EngineZone.SETASIDE
                    && (!lastResidence.TryGetValue(id, out var residence) || residence.Sequence <= discovery.Sequence))
                {
                    visibleOffboard.Add(id);
                    foreach (var branch in kept.ChooseOnePlayables ?? Array.Empty<IPlayable>())
                        if (branch != null) visibleOffboard.Add(branch.Id);
                }
        // C'Thun's set-aside proxy (RitualTask) carries the buffs from rituals both players saw played; masked, the next ritual
        // found no ongoing effect on it and the search copy failed.
        foreach (var player in new[] { copy.Player1, copy.Player2 })
            if (player.SeenCthun && copy.IdEntityDic.ContainsKey(player.ProxyCthun)) visibleOffboard.Add(player.ProxyCthun);
        // Nellie's chooser knows its selected crew; a later controller does not inherit that knowledge.
        var knownCrew = new HashSet<int>();
        var crew = copyChooser.SetasideZone.Where(c => c[SabberStoneCore.Actions.PayloadRules.Key] == 74894).ToArray();
        if (crew.Length != 0)
        {
            var crewSources = new HashSet<int>(copy.HistoryFacts.Query.Discoveries().Where(d => d.ControllerId == copyChooser.Id && d.EntityIdsKnown)
                .SelectMany(d => d.SelectedEntityIds).Where(copy.IdEntityDic.ContainsKey)
                .Select(id => copy.IdEntityDic[id][GameTag.DISPLAYED_CREATOR]));
            foreach (var card in crew)
                if (copy.IdEntityDic.TryGetValue(card[SabberStoneCore.Actions.PayloadRules.Owner], out var ship)
                    && ship.Card.Id == "TSC_660t" && crewSources.Contains(ship[GameTag.CREATOR])) knownCrew.Add(card.Id);
        }
        // carried-cards: a stored payload its owner's own hand/board card displays by identity (the card text names it, e.g.
        // a carved Treant's "Battlecry: Cast {0}" = TAG_SCRIPT_DATA_NUM_1 of the stored spell's dbf) is the owner's
        // knowledge. Live 2026-11-01 (tater96): masking it made the search play a carved Typhoon Treant as a plain 2/2.
        // The identity must match exactly, so any other stored actor, and every opponent payload, stays private.
        bool showCarried = !exact && options?.ShowOwnCarriedCards == true;
        var displayedPayloads = new HashSet<int>();
        if (showCarried)
            for (int id = 0; id < copy.IdEntityDic.Capacity; id++)
            {
                var card = copy.IdEntityDic.At(id);
                if (card == null || card.Controller.PlayerId != owner || card.Card.AssetId == 0
                    || !SabberStoneCore.Actions.PayloadRules.IsStored(card)
                    || !copy.IdEntityDic.TryGetValue(card[SabberStoneCore.Actions.PayloadRules.Owner], out var host)
                    || host.Controller.PlayerId != owner) continue;
                if ((host.Zone?.Type == EngineZone.HAND || host.Zone?.Type == EngineZone.PLAY
                    || host is EngineWeapon && ReferenceEquals(host.Controller.Hero.Weapon, host))
                    && (DisplayTags.Any(tag => host[tag] == card.Card.AssetId)
                    // Entity-reference hosts display the stored entity's id instead of its dbfId.
                    || SabberStoneCore.Actions.PayloadRules.ReferencesEntity(host.Card, GameTag.TAG_SCRIPT_DATA_NUM_1)
                        && host[GameTag.TAG_SCRIPT_DATA_NUM_1] == id))
                    displayedPayloads.Add(id);
            }
        for (int id = 0; id < copy.IdEntityDic.Capacity; id++)
        {
            var actor = copy.IdEntityDic.RawAt(id);
            if (actor != null && !(actor is Enchantment)
                && (actor.Zone?.Type == EngineZone.SETASIDE || actor[GameTag.ZONE] == (int)EngineZone.REMOVEDFROMGAME)
                && (!exact || actor.Controller.PlayerId != owner
                    && actor[SabberStoneCore.Actions.PayloadRules.Key] == SabberStoneCore.Actions.PayloadRules.WeaponSpell)
                && !offered.Contains(id) && !knownCrew.Contains(id) && !displayedPayloads.Contains(id)
                && (SabberStoneCore.Actions.PayloadRules.IsStored(actor) || !visibleOffboard.Contains(id)))
                privateActors.Add(id);
        }
        // Retain only the public queue membership, never original links or queue order.
        var retainedSlots = copyChooser.SetasideZone.Where(c => privateActors.Contains(c.Id)
            && copy.IdEntityDic.TryGetValue(c[SabberStoneCore.Actions.PayloadRules.Owner], out var host)
            && (host.Card.Id == "JAIL_719e2" || host.Card.Id == "JAIL_509e"))
            .OrderBy(c => c.Id).Select(c => new { c.Id, Host = c[SabberStoneCore.Actions.PayloadRules.Owner],
                Key = c[SabberStoneCore.Actions.PayloadRules.Key] }).ToArray();
#endif
        int privateCount;
        do
        {
            privateCount = privateActors.Count;
            for (int id = 0; id < copy.IdEntityDic.Capacity; id++)
            {
                var actor = copy.IdEntityDic.At(id);
                if (actor == null) continue;
                if (privateActors.Contains(actor.Id) && actor.ChooseOnePlayables != null)
                    foreach (var branch in actor.ChooseOnePlayables.Where(branch => branch != null)) privateActors.Add(branch.Id);
                if ((actor.Zone?.Type == EngineZone.SETASIDE || actor[GameTag.ZONE] == (int)EngineZone.REMOVEDFROMGAME)
                    && (privateActors.Contains(actor[GameTag.CREATOR]) || privateActors.Contains(actor[GameTag.PARENT_CARD])))
                    privateActors.Add(actor.Id);
            }
        } while (privateCount != privateActors.Count);
#if ENGINE_SOURCE
        // The engine's projector discovers hidden roots through deck membership. Extend that read-only
        // projection input to offboard roots too, without moving actors or recording artificial events.
        var offboard = copy.IdEntityDic.Values.Where(c => privateActors.Contains(c.Id)
            && (c.Zone?.Type == EngineZone.SETASIDE || c[GameTag.ZONE] == (int)EngineZone.REMOVEDFROMGAME)).ToArray();
        if (offboard.Length != 0)
        {
            var firstDeck = copy.Player1.DeckZone; var secondDeck = copy.Player2.DeckZone;
            try
            {
                copy.Player1.DeckZone = new PrivacyDeck(copy.Player1, firstDeck.Concat(offboard.Where(c => c.Controller == copy.Player1)));
                copy.Player2.DeckZone = new PrivacyDeck(copy.Player2, secondDeck.Concat(offboard.Where(c => c.Controller == copy.Player2)));
                if (choices != null) copyChooser.Choice.Choices = offered.ToList();
                copy.ProjectHistoryForFairView(owner, publicHand?.Keys);
            }
            finally
            {
                copy.Player1.DeckZone = firstDeck; copy.Player2.DeckZone = secondDeck;
                if (choices != null) copyChooser.Choice.Choices = choices;
            }
        }
#endif
#if ENGINE_SOURCE
        // Silence every actor about to be masked BEFORE any zone ChangeEntity: HandZone.ChangeEntity refreshes hand
        // auras (HandAdjacencyCostAura, e.g. Stickybomb Saboteur's Sabotage), and a still-live aura owned by a hidden
        // card would re-attach its presentation to a neighbour mid-mask (CATA_186te leak).
#if ENGINE_SOURCE
        var maskBatch = new MaskBatch(copy);
#endif
        foreach (var player in new[] { copy.Player1, copy.Player2 })
            foreach (var card in player.DeckZone.Where(c => !offered.Contains(c.Id)
                    && !(exact && options?.MaterializeOwnDeckTriggers == true && !(c is EngineUnknown)))
                .Concat(player.PlayerId == owner ? Enumerable.Empty<IPlayable>() : player.HandZone.Where(c => !offered.Contains(c.Id))).ToArray())
            {
                card.ActivatedTrigger?.Remove();
                card.OngoingEffect?.Remove();
            }
#endif
        foreach (var player in new[] { copy.Player1, copy.Player2 })
        {
            foreach (var card in player.DeckZone.ToArray())
                // Exact reply inputs are already masked; retain the parent's canonical from-deck actors.
                if (!offered.Contains(card.Id) && !(exact && options?.MaterializeOwnDeckTriggers == true && !(card is EngineUnknown)))
                    MaskInBatch(player, card);
#if ENGINE_SOURCE
            if (!(exact && options?.KeepDeckOrder == true)) player.DeckZone.MaskOrderForFairView();
#else
            var deck = player.DeckZone.OrderBy(c => c.Id).ToArray();
            foreach (var card in player.DeckZone.ToArray()) player.DeckZone.Remove(card);
            foreach (var card in deck) player.DeckZone.Add(card);
#endif
            if (player.PlayerId != owner)
            {
                if (options?.RemoveOpponentSecrets == true)
                    foreach (var secret in player.SecretZone.Where(card => card.IsSecret).ToArray())
                    {
                        secret.ActivatedTrigger?.Remove();
                        secret.OngoingEffect?.Remove();
                        player.SecretZone.Remove(secret);
                        player.SetasideZone.Add(secret);
                        MaskInBatch(player, secret);
                    }
#if ENGINE_SOURCE
                SabberStoneCore.Actions.TurnQueueRules.RedactOpening(player);
#endif
                foreach (var card in player.HandZone.ToArray()) if (!offered.Contains(card.Id)) MaskInBatch(player, card);
#if ENGINE_SOURCE
                foreach (var card in copy.IdEntityDic.Values.Where(c => c.Controller == player && !(c is Enchantment)
                    && (c.Zone?.Type == EngineZone.SETASIDE || c[GameTag.ZONE] == (int)EngineZone.REMOVEDFROMGAME)
                    && (SabberStoneCore.Actions.CardStateBoundary.HasPrivateAttachments(c)
                        || c[SabberStoneCore.Actions.Generic.PrivateDecisionOfferTag] == player.PlayerId)).ToArray()) MaskInBatch(player, card);
#endif
            }
            int count = player.DeckCards.Count;
            player.DeckCards.Clear();
            player.DeckCards.AddRange(Enumerable.Repeat(EngineUnknown.UnknownCard, count));
        }
        foreach (int id in privateActors.OrderBy(id => id))
            if (copy.IdEntityDic.TryGetValue(id, out var actor) && !(actor is EngineUnknown)
                && (actor.Zone?.Type == EngineZone.SETASIDE || actor[GameTag.ZONE] == (int)EngineZone.REMOVEDFROMGAME))
                MaskInBatch(actor.Controller, actor);
#if ENGINE_SOURCE
        // The opponent's equipped Hammer stays public, but its displayed spell reference is private.
        var opponentWeapon = copyChooser.Opponent.Hero.Weapon;
        if (opponentWeapon?.Card.Id == "BE_055t") opponentWeapon[GameTag.TAG_SCRIPT_DATA_NUM_1] = 0;
        var projectedChooser = copy.Player1.PlayerId == owner ? copy.Player1 : copy.Player2;
        for (var next = projectedChooser.Choice?.NextChoice; next != null; next = next.NextChoice)
            foreach (int id in next.Choices.Where(id => !offered.Contains(id)))
                MaskInBatch(copy.IdEntityDic[id].Controller, copy.IdEntityDic[id]);
        // The owner cannot know the designation either; both viewpoints use anonymous pair records.
        foreach (var entry in copy.IdEntityDic.Values.Where(e => !(e is EngineUnknown)
            && SabberStoneCore.Actions.PayloadRules.IsStored(e)
            && e[SabberStoneCore.Actions.PayloadRules.Key] == SabberStoneCore.Actions.NativeTailRules.IllusionKey).ToArray())
            MaskInBatch(entry.Controller, entry);
        maskBatch.RebindBranches();
        SabberStoneCore.Actions.NativeTailRules.RedactIllusions(copy);
        for (int id = 0; id < copy.IdEntityDic.Capacity; id++)
        {
            var actor = copy.IdEntityDic.At(id);
            if (actor == null) continue;
            // Tome forms are sampled from the artificial RNG. Guesses in a fair view count as misses.
            actor.NativeTags.Remove(SabberStoneCore.Actions.TurnQueueRules.TomeSelection);
            actor.NativeTags.Remove(SabberStoneCore.Actions.DiscoverRealRules.CorrectAnswer);
        }
        SabberStoneCore.Actions.DiscoverRealRules.RedactSuspiciousOffers(copy);
        List<GameTag> hiddenTags = null;
        for (int id = 0; id < copy.IdEntityDic.Capacity; ++id)
        {
            var actor = copy.IdEntityDic.At(id);
            if (actor == null || actor.Controller.PlayerId == owner) continue;
            if (actor.NativeTags is EntityData data)
            {
                foreach (var pair in data)
                    if (InternalTag(pair.Key)) (hiddenTags ??= new List<GameTag>()).Add(pair.Key);
            }
            else
                foreach (var tag in actor.NativeTags.Keys)
                    if (InternalTag(tag)) (hiddenTags ??= new List<GameTag>()).Add(tag);
            if (hiddenTags == null) continue;
            foreach (var tag in hiddenTags) actor.NativeTags.Remove(tag);
            hiddenTags.Clear();
        }
        static bool InternalTag(GameTag tag) => SabberStoneCore.Actions.DiscoverRealRules.IsInternalTag(tag) ||
            SabberStoneCore.Actions.StartOfGameRules.IsInternalTag(tag);
        RedactHiddenTargetEnchantments(copy);
#endif
#if !ENGINE_SOURCE
        copy.SetRandomSeed(artificialSeed);
#endif
#if ENGINE_SOURCE
        if (publicHand != null)
            foreach (var pair in publicHand) {
                var actor = copy.IdEntityDic[pair.Key];
                ReplaceUnknown(copy, actor.Controller, actor, pair.Value.Id);
                copy.IdEntityDic[pair.Key][GameTag.COST] = pair.Value.Cost;
            }
        var canonicalIds = exact ? null : CanonicalizePrivateActors(copy, retainedSlots.Select(s => s.Id));
        if (!exact)
        {
            if (choices != null) copyChooser.Choice.Choices = offered.ToList();
            try { copy.ProjectHistoryForFairView(owner, publicHand?.Keys); }
            finally { if (choices != null) copyChooser.Choice.Choices = choices; }
        }
        var projectedRewards = opaqueRewards.Count == 0 ? emptyQuestRewards :
            opaqueRewards.ToDictionary(p => canonicalIds != null && canonicalIds.TryGetValue(p.Key, out int id) ? id : p.Key, p => p.Value);
#endif
        var rootDeckSlots = !exact && options?.TrackOwnDeck == true
            ? new[] { copy.Player1, copy.Player2 }.ToDictionary(p => p.PlayerId, p => new HashSet<int>(p.DeckZone.Select(c => c.Id)))
            : null;
#if ENGINE_SOURCE
        var preparedSample = template ? samplingLedger?.Prepare(source, chooser) : null;
        Dictionary<string, int> fixedKnown = null, fixedOriginals = null;
        List<string> fixedRetained = null;
        if (preparedSample != null)
        {
            fixedOriginals = new Dictionary<string, int>(StringComparer.Ordinal);
            fixedRetained = new List<string>();
            var candidate = preparedSample.Replay(artificialSeed, fixedRetained, fixedOriginals, out bool randomized);
            if (!randomized) fixedKnown = candidate;
        }
        var fixedKnowledge = fixedKnown == null ? null :
            new SortedOwnDeckKnowledge(fixedKnown);
        var fixedDeck = FastPath ? FixedDeckSample.TryCreate(copyChooser, fixedKnowledge, fixedOriginals) : null;
        var originCandidates = template ? UnknownOriginEntities(copy) : null;
        if (template)
        {
            WarmVisibleTags(copy.Player1, rootDeckSlots);
            WarmVisibleTags(copy.Player2, rootDeckSlots);
        }
        return seed => MaterializeWorld(template ? copy.CloneForSimulation(seed, history: false,
            suppressPowerHistory: true, lazyDormant: true, fastPath: FastPath) : copy, seed);

        static void WarmVisibleTags(EngineController player, Dictionary<int, HashSet<int>> deckSlots)
        {
            HashSet<int> deckRoot = null;
            deckSlots?.TryGetValue(player.PlayerId, out deckRoot);
            _ = new FairPlayer(player, own: player.Game.CurrentPlayer == player, deckRoot: deckRoot);
            foreach (var card in player.SecretZone) Warm(card);
            if (player.AppliedEnchantments != null)
                foreach (var effect in player.AppliedEnchantments) Warm(effect);

            static void Warm(IPlayable card)
            {
                if (card == null) return;
                if (card.Card.IsQuest) FairTags.For(card);
                else FairCard.For(card);
                if (card.AppliedEnchantments != null)
                    foreach (var effect in card.AppliedEnchantments) FairTags.For(effect);
            }
        }
#else
        return seed => MaterializeWorld(template ? copy.CloneForSimulation(seed) : copy, seed);
#endif

        void MaskInBatch(EngineController player, IPlayable actor)
        {
#if ENGINE_SOURCE
            Mask(copy, player, actor, maskBatch);
#else
            Mask(copy, player, actor);
#endif
        }

        FairBotState MaterializeWorld(EngineGame world, int seed)
        {
#if ENGINE_SOURCE
            var known = fixedKnown ?? new Dictionary<string, int>(StringComparer.Ordinal);
            var originals = fixedKnown == null ? new Dictionary<string, int>(StringComparer.Ordinal) : fixedOriginals;
            var retained = fixedKnown == null ? new List<string>() : fixedRetained;
            if (!exact && options?.ExplicitOwnDeck != null)
                foreach (var pair in options.ExplicitOwnDeck) known.Add(pair.Key, pair.Value);
            else if (fixedKnown == null && samplingLedger != null)
                known = preparedSample != null ? preparedSample.Replay(seed, retained, originals, out _)
                    : samplingLedger.Sample(source, chooser, seed, retained, originals);
            bool sharedOriginals = fixedKnown != null;
            var worldChooser = world.Player1.PlayerId == owner ? world.Player1 : world.Player2;
            // Sampled own-deck slots carry the bot's belief of their origin.
            var sampledOrigins = new Dictionary<int, bool>(FastPath ? worldChooser.DeckZone.Count : 0);
#else
            var known = new Dictionary<string, int>(StringComparer.Ordinal);
            var originals = new Dictionary<string, int>(StringComparer.Ordinal);
#endif
            // The ledger's slot origins apply whenever it ran; only MaterializeOwnDeckTriggers turns samples into cards.
            bool materialize = options?.MaterializeOwnDeckTriggers == true;
#if ENGINE_SOURCE
            if (fixedDeck != null) fixedDeck.Deal(worldChooser, seed, materialize, sampledOrigins);
            else
#endif
            if (!exact && options != null && (options.TrackOwnDeck || materialize))
            {
                var bot = world.Player1.PlayerId == owner ? world.Player1 : world.Player2;
                // Assign a sampled multiset to canonical slots, never a live card's identity or deck position.
                var remaining = new SortedDictionary<string, int>(known, StringComparer.Ordinal);
                var deck = bot.DeckZone;
                var slots = new List<(int Id, int Position)>(deck.Count);
                for (int position = 0; position < deck.Count; position++)
                {
#if ENGINE_SOURCE
                    var visible = deck.ReadSlot(position);
#else
                    var visible = deck[position];
#endif
                    if (visible is EngineUnknown)
                    {
                        slots.Add((visible.Id, position));
                        continue;
                    }
                    if (remaining.TryGetValue(visible.Card.Id, out int count))
                    {
                        remaining[visible.Card.Id] = count - 1;
#if ENGINE_SOURCE
                        int left;
                        if (world.HistoryFacts.Origin(visible.Id, bot.Id) == true
                            && originals.TryGetValue(visible.Card.Id, out left) && left > 0)
                        {
                            if (sharedOriginals)
                            {
                                originals = new Dictionary<string, int>(originals, StringComparer.Ordinal);
                                sharedOriginals = false;
                            }
                            originals[visible.Card.Id] = left - 1;
                        }
#endif
                    }
                }
                slots.Sort((left, right) => left.Id.CompareTo(right.Id));
                var samples = new List<(string Definition, bool Original)>(slots.Count);
                // Equal definitions are interchangeable: the flags never change the sampled definition order.
                foreach (var pair in remaining)
                {
                    originals.TryGetValue(pair.Key, out int original);
                    for (int i = 0; i < pair.Value; i++) samples.Add((pair.Key, i < original));
                }
                while (samples.Count < slots.Count) samples.Add(default);
                var random = new Random(seed);
                for (int i = samples.Count - 1; i > 0; i--) {
                    int j = random.Next(i + 1); var card = samples[i]; samples[i] = samples[j]; samples[j] = card;
                }
                for (int i = 0; i < slots.Count; i++)
                {
                    var sample = samples[i];
                    var slot = slots[i];
                    if (materialize && sample.Definition != null)
                        ReplaceUnknown(world, bot,
#if ENGINE_SOURCE
                            deck.ReadSlot(slot.Position),
#else
                            deck[slot.Position],
#endif
                            sample.Definition, slot.Position);
#if ENGINE_SOURCE
                    // An unsampled slot is an unobserved addition, so it did not start in this deck.
                    sampledOrigins[slot.Id] = sample.Definition != null && sample.Original;
#endif
                }
            }
#if ENGINE_SOURCE
            if (options?.MaterializeOwnDeckTriggers == true && !exact && retainedSlots.Length != 0)
            {
                if (fixedKnown != null) retained = new List<string>(retained);
                retained.Sort(StringComparer.Ordinal);
                var random = new Random(seed);
                for (int i = retained.Count - 1; i > 0; i--) {
                    int j = random.Next(i + 1); var card = retained[i]; retained[i] = retained[j]; retained[j] = card;
                }
                for (int i = 0; i < retainedSlots.Length; i++)
                {
                    var slot = retainedSlots[i];
                    int id = canonicalIds[slot.Id];
                    if (i < retained.Count && retained[i] != null) ReplaceUnknown(world, worldChooser, world.IdEntityDic[id], retained[i]);
                    var sample = world.IdEntityDic[id];
                    sample[SabberStoneCore.Actions.PayloadRules.Owner] = slot.Host;
                    sample[SabberStoneCore.Actions.PayloadRules.Key] = slot.Key;
                    sample[SabberStoneCore.Actions.PayloadRules.Stored] = 1;
                }
            }
#endif
            var secretSlots = options?.RemoveOpponentSecrets == true && secretCount > 0 ? new int[secretCount] : Array.Empty<int>();
#if ENGINE_SOURCE
            // Reserve from the public count after canonicalization, never the hidden actors' allocation history.
            for (int i = 0; i < secretSlots.Length; i++) {
                int id = world.NextId;
                secretSlots[i] = id;
                world.IdEntityDic[id] = new EngineUnknown(worldChooser.Opponent, new Dictionary<GameTag, int> {
                    [GameTag.CONTROLLER] = worldChooser.Opponent.PlayerId, [GameTag.ZONE] = (int)EngineZone.REMOVEDFROMGAME }, id);
            }
            AssumeFairOrigins(exact ? source : null, world, sampledOrigins, originCandidates, secretSlots);
            // Masking removed the holder's attachments; restore only the public minions, after every id is final.
            if (publicHand != null)
                foreach (var pair in publicHand.Where(p => p.Value.Captured != null)) {
                    int held = canonicalIds != null && canonicalIds.TryGetValue(pair.Key, out int mapped) ? mapped : pair.Key;
                    var holder = world.IdEntityDic[held]; var controller = holder.Controller;
                    foreach (string captured in pair.Value.Captured)
                        Enchantment.GetInstance(controller, controller.Hero, holder, Cards.FromId(pair.Value.CaptureEffect)).CapturedCard = Cards.FromId(captured);
                }
#endif
            var result = new FairBotState(world, owner, style, keep, secretCount,
#if ENGINE_SOURCE
                fixedKnowledge ??
#endif
                new SortedOwnDeckKnowledge(known),
                options?.MaterializeOwnDeckTriggers == true, secretSlots);
            result.fallbackEvaluator = options?.FallbackEvaluator;
            result.discards = new PrivateDiscardTally();
            result.deckRoots = rootDeckSlots;
#if ENGINE_SOURCE
            result.opaqueQuestRewards = projectedRewards;
            if (template) result.SharedHistoryPrefix = copy.HistoryFacts;
#endif
            return result;
        }
    }
#if ENGINE_SOURCE
    // Every erased origin gets a fair belief, so origin-reading cards resolve in search instead of failing closed:
    // the owner's sampled deck slots use the sample's origin; a reply view keeps its parent fair view's beliefs;
    // any other hidden actor (masked hand/deck card) is assumed to have started in its controller's deck.
    private static int[] UnknownOriginEntities(EngineGame game)
    {
        var ids = new List<int>();
        var query = game.HistoryFacts.Query;
        for (int id = 0; id < game.IdEntityDic.Capacity; id++)
            if (game.IdEntityDic.RawAt(id) is { } actor && query.KnownOrigin(actor.Id, actor.Controller.Id) == null)
                ids.Add(id);
        return ids.ToArray();
    }

    private static void AssumeFairOrigins(EngineGame parent, EngineGame copy, IReadOnlyDictionary<int, bool> sampled,
        int[] candidates, int[] extraIds)
    {
        var query = copy.HistoryFacts.Query;
        var initial = new List<KeyValuePair<int, int>>();
        var foreign = new List<int>();
        if (candidates == null)
        {
            for (int id = 0; id < copy.IdEntityDic.Capacity; id++) AddOrigin(id);
        }
        else
        {
            foreach (int id in candidates) AddOrigin(id);
            foreach (int id in extraIds) AddOrigin(id);
        }
        copy.HistoryFacts.AssumeOrigins(initial, foreign);

        void AddOrigin(int id)
        {
            var actor = copy.IdEntityDic.RawAt(id);
            if (actor == null || query.KnownOrigin(actor.Id, actor.Controller.Id) != null) return;
            bool started;
            int controller = actor.Controller.Id;
            if (sampled.TryGetValue(actor.Id, out started)) { }
            else if (parent != null && parent.HistoryFacts.Query.KnownOrigin(actor.Id, parent.Player1.Id) is bool first
                && parent.HistoryFacts.Query.KnownOrigin(actor.Id, parent.Player2.Id) is bool second)
            {
                started = first || second;
                controller = first ? copy.Player1.Id : copy.Player2.Id;
            }
            else started = true;
            if (started) initial.Add(new KeyValuePair<int, int>(actor.Id, controller));
            else foreign.Add(actor.Id);
        }
    }
    private static readonly FieldInfo entityCount = typeof(EntityList).GetField("_count", BindingFlags.Instance | BindingFlags.NonPublic);
    private static readonly FieldInfo zoneEntities = typeof(SabberStoneCore.Model.Zones.Zone<IPlayable>).GetField("_entities", BindingFlags.Instance | BindingFlags.NonPublic);
    private static readonly PropertyInfo enchantmentCreator = typeof(Enchantment).GetProperty(nameof(Enchantment.Creator));
    private static readonly PropertyInfo enchantmentTarget = typeof(Enchantment).GetProperty(nameof(Enchantment.Target));
    // A public aura can still refresh onto a neighbour while that neighbour is masked (the hidden card's id is reused),
    // leaving an enchantment whose Target is Unknown: its presence and counters describe a hidden card. Retire every
    // such enchantment the same way Mask retires attachments (structural Unknown, references redacted).
    private static readonly Dictionary<CardClass, string[]> secretPools = new Dictionary<CardClass, string[]>();
    internal static string[] SecretPool(CardClass cardClass)
    {
        lock (secretPools)
        {
            string[] pool;
            if (secretPools.TryGetValue(cardClass, out pool)) return pool;
            var policy = OfflinePoolPolicy.Load();
            pool = SabberStoneCore.CardSets.Client.StandardSets.CollectibleIds.Select(Cards.FromId)
                .Where(card => card != null && card.Implemented && card.IsSecret && card.Class == cardClass && policy.AllowsCard(card))
                .Select(card => card.Id).Distinct(StringComparer.Ordinal).OrderBy(id => id, StringComparer.Ordinal).ToArray();
            secretPools.Add(cardClass, pool);
            return pool;
        }
    }
    private IReadOnlyList<string[]> secretWorlds;
    private bool secretWorldsComplete;
    private double secretWorldPriorMass;
    // A certificate covers every ordered assignment. Overflow still supplies bounded hypotheses to heuristic replay.
    internal IReadOnlyList<string[]> OpponentSecretWorlds()
    {
        var worlds = PlausibleOpponentSecretWorlds(out bool complete, out _);
        return complete ? worlds : null;
    }
    internal IReadOnlyList<string[]> PlausibleOpponentSecretWorlds(out bool complete, out double priorMass)
    {
        if (secretWorlds != null) { complete = secretWorldsComplete; priorMass = secretWorldPriorMass; return secretWorlds; }
        complete = true;
        priorMass = 1;
        if (opponentSecretCount == 0 || Bot.Opponent.SecretZone.Any(c => c.IsSecret)) return Array.Empty<string[]>();
        var prior = CardFrequencies.ForOrEmpty(Bot.Opponent.BaseClass).Where(f => Cards.FromId(f.CardId).IsSecret)
            .ToDictionary(f => f.CardId, f => f.Weight, StringComparer.Ordinal);
        var pool = new HashSet<string>(SecretPool(Bot.Opponent.BaseClass), StringComparer.Ordinal);
        pool.UnionWith(prior.Keys);
        bool broad = game.HistoryFacts.RecordCount > RootHistoryLimit;
        if (broad) complete = false; // The work cap must not turn a partial history into a certificate.
        else {
            var history = game.HistoryFacts.Query;
            var publicCards = history.Events<HistoryCardFact>().Where(f => f.DefinitionKnown).ToArray();
            pool.UnionWith(publicCards.Where(f => f.ControllerId == Bot.Opponent.Id && Cards.FromAssetId(f.DbfId).IsSecret)
                .Select(f => Cards.FromAssetId(f.DbfId).Id));
            var knownNonSecrets = new HashSet<int>(publicCards.Where(f => f.EntityId != 0
                && !Cards.FromAssetId(f.DbfId).IsSecret).Select(f => f.EntityId));
            long firstTurn = history.Events<TurnStartedFact>().Select(f => f.Sequence).DefaultIfEmpty(0).First();
            var hiddenPlays = history.Plays().Where(f => f.ControllerId == Bot.Opponent.Id && !f.DefinitionKnown).ToArray();
            long lastSecretPlay = hiddenPlays.Length == opponentSecretCount ? hiddenPlays.Max(f => f.Sequence) : long.MaxValue;
            // Coin and ordinary hero powers do not create off-class Secrets. Unexplained installation,
            // generation, transfer or shuffle widens to every implemented Secret, including historical sets.
            broad = firstTurn == 0
                || hiddenPlays.Length != opponentSecretCount
                || history.HandEntries().Any(f => f.Sequence > firstTurn && f.Sequence <= lastSecretPlay && f.ControllerId == Bot.Opponent.Id
                    && f.EntryKind == HistoryHandEntryKind.Generated && !knownNonSecrets.Contains(f.EntityId))
                || history.Events<ShuffleOperationFact>().Any(f => f.Sequence > firstTurn && f.Sequence <= lastSecretPlay && f.DestinationControllerId == Bot.Opponent.Id)
                || history.Events<CardTransferredFact>().Any(f => f.ControllerId == Bot.Opponent.Id)
                || publicCards.Any(f => Cards.FromAssetId(f.DbfId).Id == "TIME_860");
        }
        if (broad || pool.Count < opponentSecretCount) pool.UnionWith(AllImplementedSecrets.Value);
        // Priors order work only: even tiny-prior blockers remain in exhaustive certification.
        var ordered = pool.OrderByDescending(id => prior.TryGetValue(id, out double weight) ? weight : 0)
            .ThenBy(id => id, StringComparer.Ordinal).ToArray();
        // Include omitted assignments in the denominator without enumerating them (ordered, distinct weighted draws).
        var mass = new double[opponentSecretCount + 1]; mass[0] = 1;
        foreach (string id in ordered) {
            double weight = prior.TryGetValue(id, out double frequency) ? frequency : .001;
            for (int n = opponentSecretCount; n > 0; n--) mass[n] += mass[n - 1] * weight;
        }
        priorMass = mass[opponentSecretCount];
        for (int n = 2; n <= opponentSecretCount; n++) priorMass *= n;
        var worlds = new List<string[]>();
        var selected = new string[opponentSecretCount];
        bool Visit(int depth)
        {
            if (depth == selected.Length) {
                if (worlds.Count == 128) return false;
                worlds.Add((string[])selected.Clone()); return true;
            }
            foreach (string id in ordered) {
                bool used = false;
                for (int j = 0; j < depth; j++) if (selected[j] == id) used = true;
                if (used) continue;
                selected[depth] = id;
                if (!Visit(depth + 1)) return false;
            }
            return true;
        }
        complete &= Visit(0) && worlds.Count != 0;
        secretWorldsComplete = complete;
        secretWorldPriorMass = priorMass;
        return secretWorlds = worlds;
    }
    private static readonly Lazy<string[]> AllImplementedSecrets = new Lazy<string[]>(() => Cards.All
        .Where(c => c.Implemented && c.IsSecret).Select(c => c.Id).Distinct(StringComparer.Ordinal).ToArray());
    internal FairBotState WithOpponentSecrets(IReadOnlyList<string> secrets, int sample)
    {
        if (secrets.Count != opponentSecretSlots.Length) throw new ArgumentException("Sample must match the reserved Secret slots.", nameof(secrets));
        var state = WithArtificialSeed(sample);
        for (int i = 0; i < secrets.Count; i++) {
            // A null sample occupies a slot without a trigger when the class has too few modeled secrets.
            var actor = EngineEntity.FromCard(state.Bot.Opponent, Cards.FromId(secrets[i] ?? "EX1_287"),
                zone: state.Bot.Opponent.SecretZone, id: opponentSecretSlots[i]);
            if (secrets[i] != null) actor.Card.Power?.Trigger?.Activate(actor);
        }
        return state;
    }
    private static int StableHash(IEnumerable<string> ids, int seed)
    {
        unchecked
        {
            uint hash = 2166136261u ^ (uint)seed;
            foreach (string id in ids) { foreach (char c in id) hash = (hash ^ c) * 16777619u; hash = (hash ^ '|') * 16777619u; }
            return (int)hash;
        }
    }
    private static void SampleOwnSecrets(EngineGame game, int botId, int seed)
    {
        var bot = game.Player1.PlayerId == botId ? game.Player1 : game.Player2;
        var own = bot.SecretZone.Where(card => card.IsSecret).OrderBy(card => card.Id).ToArray();
        if (own.Length == 0) return;
        var pool = SecretPool(bot.BaseClass).ToList();
        var random = new Random(seed);
        foreach (var old in own)
        {
            old.ActivatedTrigger?.Remove(); old.OngoingEffect?.Remove();
            bot.SecretZone.Remove(old);
            var free = pool.Where(id => !bot.SecretZone.Any(c => c.Card.Id == id)).ToList();
            if (free.Count == 0) { bot.SetasideZone.Add(old); Mask(game, bot, old); continue; }
            var fresh = EngineEntity.FromCard(bot, Cards.FromId(free[random.Next(free.Count)]), zone: bot.SecretZone, id: old.Id);
            fresh.Card.Power?.Trigger?.Activate(fresh);
        }
    }
    private static void RedactHiddenTargetEnchantments(EngineGame game)
    {
        var orphans = game.IdEntityDic.Values.OfType<Enchantment>().Where(e => e.Target is EngineUnknown
            || e.Target is IPlayable target && game.IdEntityDic.TryGetValue(target.Id, out var live) && !ReferenceEquals(live, target))
            .ToArray();
        if (orphans.Length == 0) return;
        var replacements = new List<IPlayable>();
        foreach (var actor in orphans)
        {
            actor.ActivatedTrigger?.Remove(); actor.OngoingEffect?.Remove();
            (actor.Target as IPlayable)?.AppliedEnchantments?.Remove(actor);
            var redacted = new EngineUnknown(actor.Controller, new Dictionary<GameTag, int> {
                [GameTag.CONTROLLER] = actor.Controller.PlayerId, [GameTag.ZONE] = (int)EngineZone.REMOVEDFROMGAME
            }, actor.Id);
            game.IdEntityDic[actor.Id] = redacted;
            replacements.Add(redacted);
        }
        foreach (var actor in game.IdEntityDic.Values.OfType<Enchantment>())
            foreach (var replacement in replacements) actor.RedactReferencesForFairView(replacement);
    }
    private static readonly PropertyInfo effectFrames = typeof(SabberStoneCore.Model.Events.ResolutionScheduler).GetProperty("EffectFrames", BindingFlags.Instance | BindingFlags.NonPublic);
    private static readonly FieldInfo[] assembleBodyFields = new[] { "_number", "_number1" }
        .Select(name => typeof(SabberStoneCore.Model.Effects.EffectFrame).GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)).ToArray();
    private static Dictionary<int, int> CanonicalizePrivateActors(EngineGame game, IEnumerable<int> retained)
    {
        var hidden = new List<EngineUnknown>(game.Player1.DeckZone.Count + game.Player2.DeckZone.Count);
        var privateIds = new HashSet<int>(hidden.Capacity);
        var visible = new List<IPlayable>(game.IdEntityDic.Count);
        int maxVisibleId = 3;
        for (int id = 0; id < game.IdEntityDic.Capacity; id++)
        {
            var actor = game.IdEntityDic.RawAt(id);
            if (actor is EngineUnknown unknown) { hidden.Add(unknown); privateIds.Add(id); }
            else if (actor != null) { visible.Add(actor); maxVisibleId = id; }
        }
        var kept = new HashSet<int>(retained);
        var assembleFrames = ((IEnumerable<SabberStoneCore.Model.Effects.EffectFrame>)effectFrames.GetValue(game.Resolution, null))
            .Where(frame => frame.RecipeKey.StartsWith("assemble/", StringComparison.Ordinal)).ToArray();
        foreach (var frame in assembleFrames)
            foreach (var field in assembleBodyFields)
            {
                int id = (int)field.GetValue(frame);
                if (id != 0) kept.Add(id);
            }
        // Public parents may retain anonymous options after leaving play; their clone links must still resolve.
        foreach (var actor in visible)
            if (actor.ChooseOnePlayables is { } branches)
                foreach (var branch in branches)
                    if (branch != null) kept.Add(branch.Id);
        var queuedChoices = new List<Choice>();
        foreach (var player in new[] { game.Player1, game.Player2 })
            for (var choice = player.Choice?.NextChoice; choice != null; choice = choice.NextChoice)
            {
                queuedChoices.Add(choice);
                kept.UnionWith(choice.Choices);
            }
        // Keep only public memberships; private parents' option topology and retired attachments disappear.
        var slots = hidden.Where(c => c.Zone == c.Controller.HandZone || c.Zone == c.Controller.DeckZone
            || kept.Contains(c.Id) || SabberStoneCore.Actions.PayloadRules.IsStored(c)
            || c[SabberStoneCore.Actions.Generic.RetainedSupplier] != 0)
            .OrderBy(c => c.Controller.PlayerId).ThenBy(c => (int)c.Zone.Type).ThenBy(c => c.ZonePosition).ThenBy(c => c.Id).ToArray();
        kept.UnionWith(slots.Select(c => c.Id));
        var referenceTags = new[] { GameTag.CREATOR, GameTag.PARENT_CARD, GameTag.LAST_CARD_PLAYED, GameTag.LAST_CARD_DRAWN };
        foreach (var actor in visible.Cast<IEntity>().Concat(new IEntity[] { game, game.Player1, game.Player2 }))
            foreach (var tag in referenceTags)
                if (privateIds.Contains(actor[tag])) actor.NativeTags.Remove(tag);
        foreach (var enchantment in visible.OfType<Enchantment>())
            if (privateIds.Contains(enchantment.Creator.Id)) enchantmentCreator.SetValue(enchantment, enchantment.Controller.Hero, null);
        foreach (var actor in hidden)
        {
            if (!kept.Contains(actor.Id) && actor.Controller.SetasideZone.Contains(actor)) actor.Controller.SetasideZone.Remove(actor);
            game.IdEntityDic.Remove(actor.Id);
        }
        // A trigger registered apart from its owner's ActivatedTrigger (an enchantment's hand trigger: Shifting Scroll,
        // Shadow Reflection) outlived its masked owner; cloning the view then failed to find the owner.
        foreach (var stale in game.Triggers.Where(t => !game.IdEntityDic.ContainsKey(t.SourceId)).ToList()) stale.Remove();
        // EntityList.Remove deliberately leaves its count unchanged; repair the clone's registry before reuse.
        entityCount.SetValue(game.IdEntityDic, visible.Count);
        int next = maxVisibleId + 1;
        var free = new Queue<int>();
        for (int id = 4; id < next; id++)
            if (!game.IdEntityDic.ContainsKey(id)) free.Enqueue(id);
        var ids = new Dictionary<int, int>(slots.Length);
        foreach (var old in slots)
        {
            var tags = old.NativeTags is EntityData data ? new EntityData(data) : new EntityData(old.NativeTags);
            int canonical = free.Count == 0 ? next++ : free.Dequeue();
            // A direct update can keep the frozen backing buckets. Removing and
            // reinserting the same tag forces a private copy of every masked slot.
            if (FastPath && game.History) tags[GameTag.ENTITY_ID] = canonical;
            else tags.Remove(GameTag.ENTITY_ID);
            var slot = new EngineUnknown(old.Controller, tags, canonical);
            ids.Add(old.Id, slot.Id);
            var members = (IPlayable[])zoneEntities.GetValue(old.Zone);
            int position = Array.IndexOf(members, old);
            if (position >= 0) members[position] = slot;
            slot.Zone = old.Zone;
            slot.ZonePosition = old.ZonePosition;
            game.IdEntityDic[slot.Id] = slot;
        }
        foreach (var choice in queuedChoices)
            choice.Choices = choice.Choices.Select(id => ids.TryGetValue(id, out int mapped) ? mapped : id).ToList();
        foreach (var frame in assembleFrames)
            foreach (var field in assembleBodyFields)
                if (ids.TryGetValue((int)field.GetValue(frame), out int mapped)) field.SetValue(frame, mapped);
        // Ido's retained-card tag points back to the spell's canonical slot.
        foreach (var actor in visible)
            if (ids.TryGetValue(actor[(GameTag)32120], out int mapped)) actor[(GameTag)32120] = mapped;
        foreach (var actor in visible.Where(c => c.ChooseOnePlayables != null))
            for (int i = 0; i < actor.ChooseOnePlayables.Length; i++)
                if (actor.ChooseOnePlayables[i] != null && ids.TryGetValue(actor.ChooseOnePlayables[i].Id, out int mapped))
                    actor.ChooseOnePlayables[i] = game.IdEntityDic[mapped];
        // Engine spans assume dense ids. Fill only gaps implied by public ids, never private allocation history.
        foreach (int id in free) game.IdEntityDic[id] = new EngineUnknown(game.Player1,
            new Dictionary<GameTag, int> { [GameTag.CONTROLLER] = game.Player1.PlayerId,
                [GameTag.ZONE] = (int)EngineZone.REMOVEDFROMGAME }, id);
        game.SetIndexer(next, game.NextOop);
        return ids;
    }
    private static readonly FieldInfo auraApplied = typeof(SabberStoneCore.Auras.Aura)
        .GetField("AppliedEntityIdCollection", BindingFlags.Instance | BindingFlags.NonPublic);
    // A public aura (the opponent's Sorcerer's Apprentice, Runeforge Haunter) lists the ids it buffed. The masked stand-in
    // carries no aura effects, and canonicalisation later renumbers or drops its id, so the entry would name nothing or
    // another stand-in, and removing the aura threw. The stand-in holds no buff, so the masked id leaves every aura.
    private static void ForgetAuraTarget(EngineGame game, int id)
    {
        foreach (var aura in game.Auras) ForgetAuraTarget(aura, id);
    }

    private static void ForgetAuraTarget(SabberStoneCore.Auras.IAura aura, int id)
    {
        if (aura is SabberStoneCore.Auras.MultiAura multi)
        {
            foreach (var part in multi) ForgetAuraTarget(part, id);
        }
        else if (aura is SabberStoneCore.Auras.Aura)
            ((ICollection<int>)auraApplied.GetValue(aura)).Remove(id);
    }
    private sealed class PrivacyDeck : SabberStoneCore.Model.Zones.DeckZone
    {
        internal PrivacyDeck(EngineController player, IEnumerable<IPlayable> roots) : base(player)
        { _entities = roots.ToArray(); _count = _entities.Length; }
    }
#endif
    private static void ReplaceUnknown(EngineGame game, EngineController player, IPlayable old, string cardId, int deckPosition = -1)
    {
        var card = Cards.FromId(cardId);
        if (card == null || card.Type == CardType.INVALID) throw new ArgumentException("Unknown sampled card: " + cardId);
#if ENGINE_SOURCE
        var tags = new EntityData(4);
#else
        var tags = new Dictionary<GameTag, int>();
#endif
        tags[GameTag.CONTROLLER] = player.PlayerId;
        tags[GameTag.ZONE] = (int)old.Zone.Type;
        tags[GameTag.ZONE_POSITION] = old.ZonePosition + 1;
        var replacement = EngineEntity.FromCard(player, card, tags, id: old.Id);
        if (replacement.ChooseOnePlayables != null)
        {
            // Fixed-id construction expects existing branches. Let the engine resolve fresh options, then bind them to the retained id.
            var fresh = EngineEntity.FromCard(player, card);
            replacement.ChooseOnePlayables = fresh.ChooseOnePlayables;
            foreach (var option in replacement.ChooseOnePlayables)
            {
                option[GameTag.CREATOR] = replacement.Id;
                option[GameTag.PARENT_CARD] = replacement.Id;
            }
            // EntityList.Remove leaves a counted hole; keep an inert placeholder for subsequent clones.
            game.IdEntityDic[fresh.Id] = new EngineUnknown(player, new Dictionary<GameTag, int> {
                [GameTag.CONTROLLER] = player.PlayerId, [GameTag.ZONE] = (int)EngineZone.REMOVEDFROMGAME }, fresh.Id);
        }
        if (old.Zone == player.HandZone) player.HandZone.ChangeEntity(old, replacement);
        else if (old.Zone == player.SetasideZone) player.SetasideZone.ChangeEntity(old, replacement);
        else
        {
            // Projected hidden cards have no residence identity; a real deck actor needs a fresh one before it can leave.
            for (int i = 0; deckPosition < 0 && i < player.DeckZone.Count; i++)
                if (ReferenceEquals(
#if ENGINE_SOURCE
                    player.DeckZone.ReadSlot(i),
#else
                    player.DeckZone[i],
#endif
                    old)) deckPosition = i;
#if ENGINE_SOURCE
            player.DeckZone.ReplaceSampledCard(deckPosition, old, replacement);
#else
            player.DeckZone.Remove(old);
            player.DeckZone.Add(replacement, deckPosition);
#endif
        }
        replacement.ZonePosition = old.ZonePosition;
    }
    private FairFacts facts;
    public FairFacts Facts => facts ?? (facts = new FairFacts(game, Bot, opponentSecretCount, ownDeckKnowledge,
        opaqueQuestRewards, deckRoots, CountMaskedOpponentSecrets(), hideOpponentHand));

    private int CountMaskedOpponentSecrets()
    {
#if ENGINE_SOURCE
        // A sampled slot becomes a real entity. FairPlayer counts it only while it is in the Secret zone.
        int count = 0;
        foreach (int id in opponentSecretSlots)
            if (game.IdEntityDic.TryGetValue(id, out var card) && card is EngineUnknown) count++;
        return count;
#else
        return opponentSecretSlots.Length;
#endif
    }
    public double Evaluate(IStateEvaluator evaluator) => evaluator == null ? Evaluate() : evaluator.Evaluate(Facts);
    // Each worker owns its lazy facts/options, game and RNG; callbacks drain on the pumping thread.
    // Fork on the thread that owns this state: tag arrays are shared copy-on-write, so a write during the fork would reach the fork.
    internal FairBotState ForkForSearch(Action<string> reporter)
    {
#if ENGINE_SOURCE
        var copy = new FairBotState(game.CloneExact(), owner, style, RewindKeep, opponentSecretCount,
            ownDeckKnowledge, materializeOwnDeckTriggers, opponentSecretSlots);
        InheritReporter(copy); copy.FaultReporter = reporter;
        return copy;
#else
        throw new NotSupportedException("Independent search workers require the source engine.");
#endif
    }
    // Sample indices derive distinct seeds from the fair simulation's artificial root seed, never live RNG.
    public FairBotState WithArtificialSeed(int sampleIndex)
    {
#if ENGINE_SOURCE
        var clone = game.CloneExact();
        clone.SetRandomSeed(unchecked((int)game.Seed + sampleIndex * (int)0x9E3779B9u));
        if (materializeOwnDeckTriggers) (clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2).DeckZone.Shuffle();
        return InheritReporter(new FairBotState(clone, owner, style, RewindKeep, opponentSecretCount, ownDeckKnowledge, materializeOwnDeckTriggers, opponentSecretSlots));
#else
        // The vendor clone retains the authoritative root Seed, so it cannot safely derive fair samples.
        throw new NotSupportedException("Artificial seed samples require the source engine.");
#endif
    }
    public FairBotState DeterminizeOwnDeck(int sampleIndex)
    {
#if ENGINE_SOURCE
        var clone = game.CloneExact();
        int seed = unchecked((int)game.Seed + (sampleIndex + 1) * (int)0x9E3779B9u);
        clone.SetRandomSeed(seed);
        var own = clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2;

        var remaining = new SortedDictionary<string, int>(StringComparer.Ordinal);
        if (ownDeckKnowledge != null)
            foreach (var pair in ownDeckKnowledge)
                remaining.Add(pair.Key, pair.Value);

        // The fair clone may already contain sampled or observer-known cards.
        // Reserve those copies so unknown slots can only use the remaining multiset.
        foreach (var card in own.DeckZone.Where(c => !(c is EngineUnknown)))
            if (remaining.TryGetValue(card.Card.Id, out int count) && count > 0)
                remaining[card.Card.Id] = count - 1;
        var deckCards = remaining.SelectMany(pair => Enumerable.Repeat(pair.Key, Math.Max(0, pair.Value))).ToList();
        var random = new System.Random(seed);
        for (int i = deckCards.Count - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (deckCards[i], deckCards[j]) = (deckCards[j], deckCards[i]);
        }

        var unknownSlots = own.DeckZone.Where(c => c is EngineUnknown).ToArray();
        for (int i = 0; i < Math.Min(unknownSlots.Length, deckCards.Count); i++)
            ReplaceUnknown(clone, own, unknownSlots[i], deckCards[i]);
        own.DeckZone.Shuffle();
        return InheritReporter(new FairBotState(clone, owner, style, RewindKeep, opponentSecretCount,
            ownDeckKnowledge, materializeOwnDeckTriggers, opponentSecretSlots));
#else
        throw new NotSupportedException("Own-deck samples require the source engine.");
#endif
    }

    public FairBotState Determinize(IReadOnlyList<string> opponentHand, int seed)
    {
        if (opponentHand == null || opponentHand.Count != Bot.Opponent.HandZone.Count(c => c is EngineUnknown))
            throw new ArgumentException("Sample must match the masked opponent hand.", nameof(opponentHand));
#if ENGINE_SOURCE
        var clone = game.CloneExact();
#else
        var clone = game.Clone(logging:false, resetRandomSeed:false, history:false);
#endif
        clone.SetRandomSeed(seed);
        var enemy = (clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2).Opponent;
        var slots = enemy.HandZone.Where(c => c is EngineUnknown).ToArray();
        for (int i = 0; i < slots.Length; i++) ReplaceUnknown(clone, enemy, slots[i], opponentHand[i]);
        return InheritReporter(new FairBotState(clone, owner, style, RewindKeep, opponentSecretCount, ownDeckKnowledge, materializeOwnDeckTriggers, opponentSecretSlots));
    }
    internal CardClass ReplyClass => Bot.Opponent.BaseClass;
#if ENGINE_SOURCE
    internal TriggerEvidence OwnEvidence => TriggerEvidence.Of(game, Bot);
    internal TriggerEvidence OpponentEvidence => TriggerEvidence.Of(game, Bot.Opponent);
#else
    internal TriggerEvidence OwnEvidence => default(TriggerEvidence);
    internal TriggerEvidence OpponentEvidence => default(TriggerEvidence);
#endif
    internal IReadOnlyList<FairCard> ForReplyHand(FairFacts leaf)
    {
        var known = leaf.Own.Hand.Where(c => !c.Unknown).ToDictionary(c => c.EntityId);
        // Masked snapshots hide ids; join only inside the already-fair simulation.
        return Bot.Opponent.HandZone.Select(c => c is EngineUnknown && known.TryGetValue(c.Id, out var card)
            ? card : new FairCard(c)).ToArray();
    }
    internal bool HasOwnSecrets => Bot.SecretZone.Any(c => c.IsSecret);
    internal bool HasPendingChoice => Bot.Choice != null;
    internal bool IsTerminal => game.State == EngineState.COMPLETE;
    // Only inspect the already-redacted game. Unknown mechanisms/evaluators take the projection path.
    internal bool NeedsEndpointProjection(DeckPlanEvaluator evaluator, bool legacy = false)
    {
        if (HasPendingChoice || IsTerminal || game.CurrentPlayer.PlayerId != owner) return false;
#if ENGINE_SOURCE
        if (!legacy && (evaluator == null || evaluator.BoundaryChangesValue(Facts))) return true;
        if (!game.TaskQueue.IsEmpty || game.Resolution.HasSuspendedEffect || game.OneTurnEffects.Count != 0 || game.OneTurnEffectEnchantments.Count != 0
            || game.GhostlyCards.Count != 0 || game.SummonedMinions.Count != 0 || game.DeadMinions.Count != 0 || game.DeadBoardObjects.Count != 0
            || game.Auras.Count != 0 || SabberStoneCore.Actions.TurnQueueRules.Active(game)
            || SabberStoneCore.Actions.CostRules.HasTurnExpiry(game, game.Turn)) return true;
        // Draw/zone listeners can fire on the opponent's ordinary unknown draw, too.
        foreach (var channel in BoundaryChannels)
            if (game.TriggerManager.Events.GetSubscriptions(channel).Count != 0) return true;
        foreach (var player in new[] { Bot, Bot.Opponent }) {
            if (player.OverloadOwed != 0 || player.OverloadLocked != 0 || player.TemporaryMana != 0
                || player.NumTurnsLeft > 1 || player.TemporusFlag || player.SecretZone.Count != 0
                || player.SecretZone.Auras.Count != 0 || player.BoardZone.HasLocations
                || player.Hero.IsFrozen || player.Hero.ToBeDestroyed || player.Hero.Health <= 0
                || HasBoundaryState(player) || HasBoundaryState(player.Hero) || HasBoundaryState(player.Hero.HeroPower)
                || player.Hero.Weapon != null && (player.Hero.Weapon.ToBeDestroyed || player.Hero.Weapon.Durability <= 0
                    || HasBoundaryState(player.Hero.Weapon))) return true;
            foreach (var minion in player.BoardZone)
                if (minion.IsFrozen || minion.IsDormant || minion.ToBeDestroyed || minion.Health <= 0
                    || HasBoundaryState(minion)) return true;
            foreach (var card in player.HandZone)
                if (HasBoundaryState(card) || card.Card.HandProgress != null || card.Card.Shatter != null
                    || card.Power?.Aura != null) return true;
        }
        // No identity peek: masked opponent deck cards have no effects. Empty deck means fatigue.
        if (Bot.Opponent.DeckZone.Count == 0 || Bot.Opponent.DeckZone.Any(c => !(c is EngineUnknown))) return true;
        return false;
#else
        return true;
#endif
    }
#if ENGINE_SOURCE
    private static readonly string[] BoundaryChannels = {
        nameof(TriggerManager.EndTurnTrigger), nameof(TriggerManager.TurnStartTrigger),
        nameof(TriggerManager.DrawTrigger), nameof(TriggerManager.ZoneTrigger), nameof(TriggerManager.DiscardTrigger)
    };
    private static bool HasBoundaryState(IEntity entity) =>
        (entity.AppliedEnchantments?.Count ?? 0) != 0
        // Custom rule state lives in tags; unfamiliar state is never certified quiet.
        || entity.NativeTags.Any(t => t.Value != 0 && (int)t.Key >= 30000)
        || entity[SabberStoneCore.Actions.TemporaryRules.Temporary] != 0;
#endif
    internal double EndpointFailureValue(double value, DeckPlanEvaluator evaluator)
    {
        // Uncertainty policy: retain current value unless expiry is demonstrable. Unknown triggers,
        // Deathrattles and learned-value interactions are not estimated by this fallback.
        double credit = 0;
#if ENGINE_SOURCE
        foreach (var minion in Bot.BoardZone) {
            var card = Facts.Own.Board.First(c => c.EntityId == minion.Id);
            bool dies = minion.ActivatedTrigger?.UnconditionallyDestroysAtTurnEnd(minion) == true
                || minion.AppliedEnchantments?.Any(e => e.ActivatedTrigger?.UnconditionallyDestroysAtTurnEnd(minion) == true) == true;
            if (dies) {
                credit += evaluator == null ? Math.Max(0, BoardValue(minion)) : evaluator.FriendlyBoardCredit(card);
                continue;
            }
            long attack = 0;
            foreach (var entry in game.OneTurnEffects) {
                if (entry.entityId != minion.Id || entry.effect.Tag != GameTag.ATK) continue;
                if (entry.effect.Operator == SabberStoneCore.Enchants.EffectOperator.ADD) attack += entry.effect.Value;
                else if (entry.effect.Operator == SabberStoneCore.Enchants.EffectOperator.SUB) attack -= entry.effect.Value;
            }
            // Only reversible additive Attack is proven here; retain value for unfamiliar effect operators.
            int expiring = (int)Math.Min(minion.AttackDamage, Math.Max(0, attack));
            credit += evaluator == null ? expiring * 2.2
                - (minion.IsFrozen ? Math.Min(6, minion.AttackDamage) - Math.Min(6, minion.AttackDamage - expiring) : 0)
                : evaluator.FriendlyAttackCredit(card, expiring);
        }
#endif
        return Math.Max(-998000, value - credit);
    }
    internal BotAction ReplyEndTurnAction => BotAction.From(EndTurnTask.Any(Bot));
#if ENGINE_SOURCE
    private static readonly PropertyInfo historyRecorder = typeof(EngineGame).GetProperty("Facts", BindingFlags.Instance | BindingFlags.NonPublic);
    private static readonly MethodInfo recordResidence = historyRecorder.PropertyType
        .GetMethod("Residence", BindingFlags.Instance | BindingFlags.NonPublic);
#endif
    internal FairBotState ForReplyEndTurn()
    {
        if (game.State == EngineState.COMPLETE || game.CurrentPlayer.PlayerId != owner) return this;
        // Unknown draws prohibit expansion, but ending the turn requires no private card identity.
        if (Bot.Choice != null) throw new InvalidOperationException("Cannot end a pending choice.");
        return Apply(BotAction.From(EndTurnTask.Any(Bot)));
    }
    public FairBotState ForReply(bool sampleSecrets = false, bool keepDeckOrder = false)
    {
        if (game.CurrentPlayer.PlayerId == owner || game.State == EngineState.COMPLETE)
            throw new InvalidOperationException("Reply view requires the opponent turn after END_TURN.");
#if ENGINE_SOURCE
        var clone = game.CloneExact();
#else
        var clone = game.Clone(logging:false, resetRandomSeed:false, history:false);
#endif
        var enemy = (clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2).Opponent;
        var samples = enemy.HandZone.ToArray();
        if (samples.Any(c => c is EngineUnknown)) throw new InvalidOperationException("Reply hand must be determinized first.");
        // These are already fair samples. Keep their residence: Remove/Add runs quest and reward mechanics.
#if ENGINE_SOURCE
        // Close anonymous history, then give the new viewer fresh belief residences. No zone callbacks run.
        foreach (var card in samples) recordResidence.Invoke(historyRecorder.GetValue(clone, null), new object[] { card, EngineZone.HAND, false });
#endif
        bool ownSecrets = materializeOwnDeckTriggers
            && (clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2).SecretZone.Any(card => card.IsSecret);
        // The replier's opponent is the bot. Opponent (human) Secrets were removed when the root view was built, so any
        // Secret left on the bot's side is the bot's own: keep it when the root kept own Secrets (golden path).
        var reply = CreateCore(clone, enemy.PlayerId, 0, style,
            new FairOptions { RemoveOpponentSecrets = !ownSecrets, KeepOpponentSecrets = ownSecrets,
                MaterializeOwnDeckTriggers = materializeOwnDeckTriggers, KeepDeckOrder = keepDeckOrder }, true);
        InheritReporter(reply);
#if ENGINE_SOURCE
        foreach (var card in reply.Bot.HandZone) recordResidence.Invoke(historyRecorder.GetValue(reply.game, null), new object[] { card, EngineZone.HAND, true });
        // Policy gets a class belief; the separate outcome replay retains the bot's actual known Secret.
        // Both paths start from the same determinized hand and artificial seed.
        if (ownSecrets && sampleSecrets) SampleOwnSecrets(reply.game, owner, StableHash(samples.Select(c => c.Card.Id), unchecked((int)game.Seed)));
#endif
        return reply;
    }
    private FairBotState WithGame(EngineGame clone)
    {
        SortedOwnDeckKnowledge known = null;
        if (ownDeckKnowledge.Count != 0)
        {
            var next = clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2;
            var deck = Bot.DeckZone;
#if ENGINE_SOURCE
            if (deck.SharesSlots(next.DeckZone)) return WithDeckKnowledge(clone, null);
            for (int i = 0; i < deck.Count; i++)
                if (deck.ReadSlot(i) is { } card && card is not EngineUnknown)
                    RemoveDepartedCard(next, card.Id, card.Card.Id, ref known);
#else
            for (int i = 0; i < deck.Count; i++)
                if (!(deck[i] is EngineUnknown)) RemoveDepartedCard(next, deck[i].Id, deck[i].Card.Id, ref known);
#endif
        }
        return WithDeckKnowledge(clone, known);
    }

    private void RemoveDepartedCard(EngineController next, int id, string definition, ref SortedOwnDeckKnowledge known)
    {
#if ENGINE_SOURCE
        if ((uint)id < (uint)next.Game.IdEntityDic.Capacity && next.Game.IdEntityDic.RawAt(id) is { } actor &&
            actor.Zone?.Type == EngineZone.DECK && actor.Controller.Id == next.Id) return;
#endif
        if (!(known ?? ownDeckKnowledge).ContainsKey(definition)) return;
        for (int i = 0; i < next.DeckZone.Count; i++)
            if (
#if ENGINE_SOURCE
                next.DeckZone.ReadSlot(i).Id
#else
                next.DeckZone[i].Id
#endif
                == id) return;
        known = (known ?? ownDeckKnowledge as SortedOwnDeckKnowledge ?? new SortedOwnDeckKnowledge(ownDeckKnowledge))
            .Departed(definition);
    }

    private FairBotState WithDeckKnowledge(EngineGame clone, SortedOwnDeckKnowledge known)
    {
        return InheritReporter(new FairBotState(clone, owner, style, null, opponentSecretCount,
            known ?? ownDeckKnowledge, materializeOwnDeckTriggers, opponentSecretSlots));
    }
#if ENGINE_SOURCE
    private sealed class MaskBatch
    {
        private readonly EngineGame game;
        internal readonly Dictionary<int, List<IPlayable>> Children = new Dictionary<int, List<IPlayable>>();
        internal readonly List<Enchantment> Enchantments = new List<Enchantment>();
        internal MaskBatch(EngineGame game)
        {
            this.game = game;
            for (int id = 0; id < game.IdEntityDic.Capacity; id++)
            {
                var actor = game.IdEntityDic.At(id);
                if (actor == null) continue;
                if (actor is Enchantment enchantment) Enchantments.Add(enchantment);
                int parent = actor[GameTag.PARENT_CARD];
                if (parent == 0) continue;
                if (!Children.TryGetValue(parent, out var children)) Children[parent] = children = new List<IPlayable>();
                children.Add(actor);
            }
        }

        internal void RebindBranches()
        {
            for (int id = 0; id < game.IdEntityDic.Capacity; id++)
            {
                var branches = game.IdEntityDic.At(id)?.ChooseOnePlayables;
                if (branches == null) continue;
                for (int i = 0; i < branches.Length; i++) branches[i] = game.IdEntityDic[branches[i].Id];
            }
        }
    }
#endif
    private static void Mask(EngineGame game, EngineController player, IPlayable old
#if ENGINE_SOURCE
        , MaskBatch batch = null
#endif
        )
    {
#if ENGINE_SOURCE
        if (game.IdEntityDic[old.Id] is EngineUnknown) return;
        bool standalone = batch == null;
        batch = batch ?? new MaskBatch(game);
        batch.Children.TryGetValue(old.Id, out var children);
#endif
        old.ActivatedTrigger?.Remove();
#if ENGINE_SOURCE
        old.OngoingEffect?.Remove();
        // Include retired actors: their cached references still reveal the old definition and counters.
        List<Enchantment> attachments = null;
        if (batch.Enchantments.Count != 0)
        {
            int before;
            do
            {
                before = attachments?.Count ?? 0;
                foreach (var actor in batch.Enchantments)
                    if (ReferenceEquals(game.IdEntityDic.At(actor.Id), actor)
                        && (actor.Target.Id == old.Id || attachments?.Exists(a => a.Id == actor.Target.Id) == true)
                        && attachments?.Contains(actor) != true)
                        (attachments ?? (attachments = new List<Enchantment>())).Add(actor);
            } while ((attachments?.Count ?? 0) != before);
        }
        // Keep the public schedule, but never the opponent's private ignition target.
        var fires = old.Zone == player.HandZone
            ? old.AppliedEnchantments?.Where(a => a.Card.Id == "CATA_EVENT_001e").ToArray() ?? Array.Empty<Enchantment>()
            : Array.Empty<Enchantment>();
        if (fires.Length != 0) attachments?.RemoveAll(a => fires.Contains(a));
        if (attachments != null) foreach (var actor in attachments)
        {
            if (actor.Target.AppliedEnchantments?.Contains(actor) == true) actor.Remove();
            else { actor.ActivatedTrigger?.Remove(); actor.OngoingEffect?.Remove(); }
        }
#endif
#if ENGINE_SOURCE
        var tags = new EntityData(4) { [GameTag.CONTROLLER] = player.PlayerId,
#else
        var tags = new Dictionary<GameTag, int> { [GameTag.CONTROLLER] = player.PlayerId,
#endif
            [GameTag.ZONE] = old[GameTag.ZONE] == (int)EngineZone.REMOVEDFROMGAME
                ? (int)EngineZone.REMOVEDFROMGAME : (int)old.Zone.Type,
            [GameTag.ZONE_POSITION] = old.Zone == player.HandZone || old.Zone == player.DeckZone ? old.ZonePosition + 1 : 0 };
#if ENGINE_SOURCE
        // Retain only pair structure; RedactIllusions samples Value after all private identities are erased.
        if (SabberStoneCore.Actions.PayloadRules.IsStored(old)
            && old[SabberStoneCore.Actions.PayloadRules.Key] == SabberStoneCore.Actions.NativeTailRules.IllusionKey)
            foreach (var tag in new[] { SabberStoneCore.Actions.PayloadRules.Owner, SabberStoneCore.Actions.PayloadRules.Key,
                SabberStoneCore.Actions.PayloadRules.Policy, SabberStoneCore.Actions.PayloadRules.Link,
                SabberStoneCore.Actions.PayloadRules.Recipient, SabberStoneCore.Actions.PayloadRules.Stored })
                tags[tag] = old[tag];
        // Preserve anonymous return links and order, never the stored minion's identity or state.
        if (SabberStoneCore.Actions.PayloadRules.IsStored(old)
            && old[SabberStoneCore.Actions.PayloadRules.Key] == SabberStoneCore.Actions.HandTimelineRules.RuniKey)
            foreach (var tag in new[] { SabberStoneCore.Actions.PayloadRules.Owner, SabberStoneCore.Actions.PayloadRules.Key,
                SabberStoneCore.Actions.PayloadRules.Value, SabberStoneCore.Actions.PayloadRules.Stored })
                tags[tag] = old[tag];
#endif
        var hidden = new EngineUnknown(player, tags, old.Id);
#if ENGINE_SOURCE
        // Keep source-bound lifetime without retaining the hidden card's definition or effects.
        if (old[SabberStoneCore.Actions.Generic.RetainedSupplier] != 0)
            hidden[SabberStoneCore.Actions.Generic.RetainedSupplier] = old[SabberStoneCore.Actions.Generic.RetainedSupplier];
#endif
        if (old.Zone == player.DeckZone) player.DeckZone.ChangeEntity(old, hidden);
        else if (old.Zone == player.HandZone) player.HandZone.ChangeEntity(old, hidden);
        else if (player.SetasideZone.Contains(old)) player.SetasideZone.ChangeEntity(old, hidden);
        else hidden.Zone = old.Zone;
        game.IdEntityDic[old.Id] = hidden;
#if ENGINE_SOURCE
        ForgetAuraTarget(game, old.Id);
        if (fires.Length != 0)
        {
            if (player.AppliedEnchantments == null) player.AppliedEnchantments = new List<Enchantment>();
            foreach (var fire in fires)
            {
                old.AppliedEnchantments.Remove(fire);
                fire.RedactReferencesForFairView(hidden);
                enchantmentTarget.SetValue(fire, player, null);
                fire[GameTag.ATTACHED] = player.Id;
                player.AppliedEnchantments.Add(fire);
            }
        }
        if (attachments != null) foreach (var actor in attachments)
        {
            // Keep structural identities for any surviving creator links, without retaining an attachment.
            var redacted = new EngineUnknown(actor.Controller, new Dictionary<GameTag, int> {
                [GameTag.CONTROLLER] = actor.Controller.PlayerId, [GameTag.ZONE] = (int)EngineZone.REMOVEDFROMGAME
            }, actor.Id);
            game.IdEntityDic[actor.Id] = redacted;
        }
        foreach (var actor in batch.Enchantments)
        {
            if (!ReferenceEquals(game.IdEntityDic.At(actor.Id), actor)) continue;
            actor.RedactReferencesForFairView(hidden);
            if (attachments != null) foreach (var attachment in attachments)
                actor.RedactReferencesForFairView(game.IdEntityDic[attachment.Id]);
        }
        // A hidden definition must not survive in its Choose One/Either Side descendants.
        if (children != null) foreach (var child in children) Mask(game, child.Controller, child, batch);
        if (standalone) batch.RebindBranches();
#endif
    }
    // shortcut: stop on an unknown draw/choice; replan when revealed. Only the eight curated decks are supported.
    public bool CanExpand
    {
        get
        {
            if (game.State == EngineState.COMPLETE || game.CurrentPlayer.PlayerId != owner) return false;
#if ENGINE_SOURCE
            if (FastPath)
            {
                // Read-only type checks must not clone all borrowed hand actors.
                var bot = Bot;
                var hand = bot.HandZone;
                for (int i = 0; i < hand.Count; ++i)
                {
                    var slot = hand.ReadSlot(i);
                    if (slot is EngineUnknown) return false;
                    // PoweredUp conditions read the current controller, not the frozen parent.
                    if (slot.Game != game && PoweredUp.HasCondition(slot.Card)) _ = hand[i];
                }
                if (bot.Choice?.Choices is { } choices)
                    foreach (int id in choices)
                        if (game.IdEntityDic[id] is EngineUnknown hidden && hidden.Zone != bot.DeckZone) return false;
                return true;
            }
#endif
            return !Bot.HandZone.Any(c => c is EngineUnknown)
#if ENGINE_SOURCE
                && !(Bot.Choice?.Choices.Any(id => game.IdEntityDic[id] is EngineUnknown hidden && hidden.Zone != Bot.DeckZone) ?? false)
#endif
                ;
        }
    }
#if ENGINE_SOURCE
    internal bool HasLocationHand => Bot.HandZone.Any(card => card is BoardObject);
    internal bool IsLocation(int id) => game.IdEntityDic.TryGetValue(id, out var entity) && entity is BoardObject;
#endif
    public BotAction[] Actions => RewindKeep != null ? new[] { RewindKeep } : CanExpand ? Bot.Options().Select(BotAction.From).ToArray() : Array.Empty<BotAction>();
    public BotAction[] OrderedActions => RewindKeep != null ? new[] { RewindKeep } : CanExpand ? Bot.Options().OrderByDescending(LocalBot.Score)
        .ThenBy(t => BotAction.From(t).ToString(), StringComparer.Ordinal).Select(BotAction.From).ToArray() : new BotAction[0];
    public FairBotState Apply(BotAction action) => ApplyCore(action, legal: false, consume: false);
    internal FairBotState ApplyLegal(BotAction action) => ApplyCore(action, legal: true, consume: false);
    internal FairBotState ApplyConsumable(BotAction action, bool legal = false, bool allowEndTurn = false) =>
        ApplyCore(action, legal, consume: true, allowEndTurn: allowEndTurn);

#if ENGINE_SOURCE
    internal bool CanConsume(BotAction action, bool allowEndTurn)
    {
        if (game == null || game._hasLazyChildren || !allowEndTurn && action.Type == PlayerTaskType.END_TURN ||
            RewindKeep != null || opaqueQuestRewards.Count != 0 || game.PowerHistory?.CapturesPackets == true)
            return false;
        if (!FastPath) return true;
        // A suspended choice and its opener can depend on the hand positions and
        // entity references normalized by CloneExact, even when the owner is unique.
        if (action.Type == PlayerTaskType.CHOOSE || game.Player1.Choice != null || game.Player2.Choice != null ||
            game.Rewind != null || game.Resolution.HasSuspendedEffect || game.SpellCompletion != null) return false;
        if (action.Type != PlayerTaskType.PLAY_CARD) return true;
        if ((uint)action.Source >= (uint)game.IdEntityDic.Capacity) return false;
        var source = game.IdEntityDic.RawAt(action.Source);
        return source != null && source.Power?.PowerTask is not
            (SabberStoneCore.Tasks.SimpleTasks.DecisionBattlecryTask or SabberStoneCore.Tasks.SimpleTasks.DecisionSpellTask);
    }

    // Options and direct tasks are valid until synchronous Process / TryAnswer returns.
    // A nested call acquires a different buffer, including on a failed resolution.
    private readonly struct ApplyTasks : IDisposable
    {
        [ThreadStatic] private static EngineController.OptionBuffer spare;
        internal readonly EngineController.OptionBuffer Buffer;

        internal ApplyTasks(bool reuse)
        {
            Buffer = reuse ? spare ?? new EngineController.OptionBuffer() : null;
            if (reuse) spare = null;
        }

        public void Dispose()
        {
            if (Buffer == null) return;
            Buffer.Release();
            if (Buffer.Capacity <= 256) spare = Buffer;
        }

        internal PlayerTask Resolve(EngineController player, BotAction action)
        {
            bool typed = action.Type is PlayerTaskType.END_TURN or PlayerTaskType.PLAY_CARD or
                PlayerTaskType.HERO_POWER or PlayerTaskType.MINION_ATTACK or PlayerTaskType.HERO_ATTACK;
            if (Buffer == null) return action.Resolve(typed ? player.OptionsForAction(action.Type, action.Source) : player.Options());
            var options = typed ? player.OptionsForAction(action.Type, action.Source, Buffer) : player.OptionsInto(Buffer);
            PlayerTask found = null;
            foreach (var candidate in options)
            {
                if (!action.Matches(candidate)) continue;
                if (found != null) return action.Resolve(options);
                found = candidate;
            }
            return found ?? action.Resolve(options);
        }
    }

    internal static bool TryResolveTaskDirect(EngineGame clone, EngineController player, BotAction action, out PlayerTask task,
        EngineController.OptionBuffer buffer = null)
    {
        task = null;
        if (player.Choice != null || clone.CurrentPlayer != player || clone.Step != Step.MAIN_ACTION) return false;
        clone.IdEntityDic.TryGetValue(action.Source, out var source);
        clone.IdEntityDic.TryGetValue(action.Target, out var target);
        if (action.Target != 0 && target == null) return false;
        switch (action.Type)
        {
            case PlayerTaskType.END_TURN:
                task = buffer?.Rent(action.Type, player) ?? EndTurnTask.Any(player);
                break;
            case PlayerTaskType.PLAY_CARD when source != null && !source.ChooseOne
                && !SabberStoneCore.Actions.EitherSideRules.Supports(source.Card):
                task = buffer?.Rent(action.Type, player, source, target, action.ChooseOne, true, action.Position)
                    ?? PlayCardTask.Any(player, source, target, action.Position, action.ChooseOne, skipPrePhase: true);
                break;
            case PlayerTaskType.HERO_POWER when source == player.Hero.HeroPower && source != null && !source.ChooseOne:
                task = buffer?.Rent(action.Type, player, target: target as ICharacter, skip: true)
                    ?? HeroPowerTask.Any(player, target as ICharacter, skipPrePhase: true);
                break;
            case PlayerTaskType.MINION_ATTACK when source is EngineMinion && target is ICharacter minionTarget:
                task = buffer?.Rent(action.Type, player, source, minionTarget, skip: true)
                    ?? MinionAttackTask.Any(player, source, minionTarget, skipPrePhase: true);
                break;
            case PlayerTaskType.HERO_ATTACK when target is ICharacter heroTarget:
                task = buffer?.Rent(action.Type, player, target: heroTarget, skip: true)
                    ?? HeroAttackTask.Any(player, heroTarget, skipPrePhase: true);
                break;
            case PlayerTaskType.TRADE_CARD when source != null:
                task = TradeCardTask.Any(player, source);
                break;
            case PlayerTaskType.PREPARE_CARD when source != null:
                task = PrepareCardTask.Any(player, source);
                break;
            case PlayerTaskType.ACTIVATE_LOCATION when source != null:
                task = new ActivateLocationTask(player, source, target);
                break;
            case PlayerTaskType.ACTIVATE_OLD_GOD when source is EngineMinion god:
                task = new ActivateOldGodTask(player, god);
                break;
        }
        return task != null && action.Matches(task);
    }
#endif

    internal FairBotState ApplyObserved(BotAction action, bool legal, bool consume, bool allowEndTurn,
        Action<EngineGame, PlayerTask> beforeProcess) => ApplyCore(action, legal, consume, allowEndTurn, beforeProcess);

    private FairBotState ApplyCore(BotAction action, bool legal, bool consume, bool allowEndTurn = false,
        Action<EngineGame, PlayerTask> beforeProcess = null)
    {
        using var timing = SearchPhaseTiming.Measure(SearchPhaseTiming.Phase.Apply);
#if ENGINE_SOURCE
        // CloneForSimulation already retained the candidate and removed its transaction/offer.
        if (RewindKeep != null && RewindKeep.Equals(action)) return WithGame(game.CloneExact());
        consume = consume && CanConsume(action, allowEndTurn);
        var clone = consume ? game : opaqueQuestRewards.Count != 0 ? game.CloneExact(history: true) :
            game.CloneExact(history: false, suppressPowerHistory: true, lazyDormant: true, fastPath: FastPath);
#else
        consume = false;
        var clone = game.Clone(logging:false, resetRandomSeed:false, history:false);
#endif
        var player = clone.Player1.PlayerId == owner ? clone.Player1 : clone.Player2;
        PlayerTask task;
#if ENGINE_SOURCE
        using var tasks = new ApplyTasks(FastPath);
        if (!legal || !TryResolveTaskDirect(clone, player, action, out task, tasks.Buffer))
            task = tasks.Resolve(player, action);
#else
        task = action.Resolve(player.Options());
#endif
        beforeProcess?.Invoke(clone, task);
        (int Id, string Definition)[] beforeDeck = null;
        int beforeDeckCount = 0;
        if (consume)
        {
            if (ownDeckKnowledge.Count != 0)
            {
                var deck = player.DeckZone;
                for (int i = 0; i < deck.Count; i++)
                {
                    var card = deck.ReadSlot(i);
                    // The count lookup belongs on the rare departure path. Preserve definitions
                    // before processing because a transform can mutate a live card in place.
                    if (card is not EngineUnknown && (FastPath || ownDeckKnowledge.ContainsKey(card.Card.Id)))
                    {
                        beforeDeck ??= System.Buffers.ArrayPool<(int, string)>.Shared.Rent(deck.Count);
                        beforeDeck[beforeDeckCount++] = (card.Id, card.Card.Id);
                    }
                }
            }
            // Ownership transfers even if the speculative action fails partway through resolution.
            facts = null;
            game = null;
        }
        SortedOwnDeckKnowledge known = null;
        try {
#if ENGINE_SOURCE
        if (task.PlayerTaskType == PlayerTaskType.END_TURN && player.AppliedEnchantments is { } effects)
            foreach (var fire in effects)
            {
                if (fire.Card.Id != "CATA_EVENT_001e" || fire[SabberStoneCore.Actions.PayloadRules.Generation] == clone.Turn) continue;
                // Resolve no fuel or cancellation from private knowledge; replan after the public result.
                if (fire[GameTag.TAG_SCRIPT_DATA_NUM_2] <= 1)
                    throw new NotSupportedException("Private historical Phoenix ignition target is unavailable in a fair view.");
                fire[SabberStoneCore.Actions.PayloadRules.Generation] = clone.Turn;
                fire[GameTag.TAG_SCRIPT_DATA_NUM_2]--;
            }
        if (task is ChooseTask choice)
        {
            var decision = clone.GetPendingDecisions().Single(d => d.ControllerId == player.Id);
            if (!clone.TryAnswer(new SabberStoneCore.Model.Decisions.DecisionAnswer(decision.Id, decision.ControllerId, choice.Choices), out var error))
                throw new InvalidOperationException(error);
        }
        else
#endif
        if (!clone.Process(task)) throw new InvalidOperationException("Simulation action rejected.");
        for (int i = 0; i < beforeDeckCount; i++)
        {
            var card = beforeDeck[i];
            RemoveDepartedCard(player, card.Id, card.Definition, ref known);
        }
        }
        catch (Exception error) when (FairHistory.IsPrivate(error)) { discards?.Discard(error); throw; }
        catch (Exception error) when (!(error is OutOfMemoryException)) { throw new SimulationFailureException(action, error); }
        finally
        {
            if (beforeDeck != null)
                System.Buffers.ArrayPool<(int, string)>.Shared.Return(beforeDeck, clearArray: true);
        }
        discards?.Apply();
#if ENGINE_SOURCE
        SabberStoneCore.Actions.DiscoverRealRules.RedactSuspiciousOffers(clone);
#endif
        var result = consume ? WithDeckKnowledge(clone, known) : WithGame(clone);
#if ENGINE_SOURCE
        if (result.opaqueQuestRewards.Count != 0) {
            // A prior belongs to this hand residence, even if the actor returns or keeps its ID/definition.
            var retired = new HashSet<int>(clone.HistoryFacts.Query.Events<ResidenceChangedFact>()
                .Where(f => f.Sequence > game.HistoryFacts.RecordCount && f.Zone == EngineZone.HAND && !f.Entered)
                .Select(f => f.EntityId));
            foreach (var packet in clone.PowerHistory.Full) {
                if (packet is SabberStoneCore.Kettle.PowerHistoryChangeEntity changed) retired.Add(changed.Entity.Id);
                if (packet is SabberStoneCore.Kettle.PowerHistoryTagChange tag
                    && (tag.Tag == GameTag.CONTROLLER || tag.Tag == GameTag.ZONE && tag.Value != (int)EngineZone.HAND))
                    retired.Add(tag.EntityId);
            }
            result.opaqueQuestRewards = result.opaqueQuestRewards.Where(p => !retired.Contains(p.Key)).ToDictionary(p => p.Key, p => p.Value);
        }
        if (clone.PowerHistory?.CapturesPackets == true)
        {
            clone.PowerHistory.Full.Clear();
            clone.PowerHistory.Last.Clear();
        }
#endif
        return result;
    }
    public double Evaluate() => Evaluate(false);
    // zeroDoomed (AiFixes doomed-minions): the bot's own doomed minions earn no board credit. Enemy ones keep theirs here: this
    // legacy evaluator has no swing term, and zeroing them would make Nightmare on an enemy a free removal.
    internal double Evaluate(bool zeroDoomed)
    {
        var bot = Bot; var enemy = bot.Opponent;
        if (bot.PlayState == PlayState.WON) return 1000000;
        if (bot.PlayState == PlayState.LOST) return -1000000;
        if (bot.PlayState == PlayState.TIED) return -100;
        double hpWeight = style == DeckStyle.Control || style == DeckStyle.Frost ? 1.3 : 1.1;
        double score = hpWeight * Life(bot.Hero) - Life(enemy.Hero)
            + bot.BoardZone.Sum(m => zeroDoomed && DoomedMinions.Of(m) ? 0 : BoardValue(m)) - enemy.BoardZone.Sum(m => BoardValue(m))
            + bot.HandZone.Sum(c => c is EngineUnknown ? 5.5 : 2 + c.Cost * 1.8)
            + WeaponValue(bot.Hero.Weapon) - WeaponValue(enemy.Hero.Weapon);
#if ENGINE_SOURCE
        score += bot.BoardZone.GetLocations().Sum(location => location.Durability * 3.0)
            - enemy.BoardZone.GetLocations().Sum(location => location.Durability * 3.0);
#endif
        long incoming = enemy.BoardZone.Where(m => !m.IsFrozen).Sum(m => (long)m.AttackDamage);
        if (incoming >= (long)bot.Hero.Health + bot.Hero.Armor && !bot.BoardZone.Any(m => m.HasTaunt)) score -= 200;
        return score;
    }
    private static double Life(EngineHero hero) => (long)hero.Health + hero.Armor - Math.Max(0, 12L - hero.Health - hero.Armor) * 2;
    private static double WeaponValue(EngineWeapon weapon) => weapon == null ? 0 : (long)weapon.AttackDamage * weapon.Durability * 1.8;
    private static double BoardValue(EngineMinion minion) => 2 + minion.AttackDamage * 2.2 + minion.Health * 1.2
        + minion.Cost * .6 + (minion.HasTaunt ? 2 : 0) + (minion.HasDivineShield ? 4 : 0)
        - (minion.IsFrozen ? Math.Min(6, minion.AttackDamage) : 0);
    public string Describe() => string.Join("|", new[] { game.Player1, game.Player2 }.Select(p =>
        $"{p.PlayerId}:{p.Hero.Health}:{p.Hero.Armor}:{p.RemainingMana}:" +
#if ENGINE_SOURCE
        (p.BoardZone.HasLocations ? string.Join(",", p.BoardZone.Slots.Select(c => c is BoardObject location
            ? $"{c.Id}:{c.Card.Id}:location:{location.Durability}:{c[GameTag.EXHAUSTED]}:{c[GameTag.LOCATION_ACTION_COOLDOWN]}:{location.Location.UsesCompleted}:{location.Location.Stage}:{location.Location.ConditionLocked}"
            : $"{c.Id}:{c.Card.Id}:{((EngineMinion)c).AttackDamage}:{((EngineMinion)c).Health}")) :
#endif
        string.Join(",", p.BoardZone.Select(c => $"{c.Id}:{c.Card.Id}:{c.AttackDamage}:{c.Health}"))
#if ENGINE_SOURCE
        )
#endif
        + ":" +
        string.Join(",", p.HandZone.Select(c => $"{c.Id}:{(c is EngineUnknown ? "UNKNOWN" : c.Card.Id)}")) + ":" +
        string.Join(",", p.DeckZone.Select(c => $"{c.Id}:UNKNOWN"))));
}
