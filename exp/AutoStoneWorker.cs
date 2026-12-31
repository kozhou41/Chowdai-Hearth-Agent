using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private const int AutoDenseDim = 128, AutoTokAttrDim = 44, AutoMaxComp = 6, AutoMaxEffects = 24;
        private const int AutoStartOfGameEventType = 12, AutoCardBurnedEventType = 13;
    private const byte CompModular = 1, CompAssembleFirstHalf = 2, CompOldGodAbility = 3, CompEnchantment = 4,
        CompStoredSpell = 5, CompHeldMinion = 6, CompCreator = 7, CompAssembleSecondHalf = 8;
    private const GameTag AutoScriptData3 = (GameTag)2889;

    internal sealed record AutoToken(string CardId, int Zone, int Slot, float[] Attrs,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string[] CompIds = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int[] CompRoles = null);
    [ThreadStatic] private static AutoToken[] tokenScratch;

    // Wire encoders use array.Length, so ArrayPool's capacity buckets would
    // introduce phantom tokens/actions. Only synchronous, unretained GPU inputs
    // use these exact-size bins. Recorded steps and sibling states own their data.
    private static class EvalBuffers<T>
    {
        [ThreadStatic] private static Stack<T[]>[] bins;
        private static readonly int Limit = typeof(T) == typeof(float) ? AutoDenseDim : 64;
        internal static T[] Rent(int length)
        {
            if (length == 0) return [];
            return length <= Limit && bins?[length] is { Count: > 0 } bin ? bin.Pop() : new T[length];
        }
        internal static void Return(T[] values)
        {
            if (values is not { Length: > 0 } || values.Length > Limit) return;
            var bin = (bins ??= new Stack<T[]>[Limit + 1])[values.Length] ??= new();
            if (bin.Count >= (typeof(T) == typeof(PlayerTask) ? 64 : 16)) return;
            Array.Clear(values);
            bin.Push(values);
        }
    }
    internal sealed record AutoState(int Turn, float[] Dense128, CountAtom[] OwnDeck, CountAtom[] OppPlayed,
        AutoToken[] Tokens);

    private static void ReturnTransientState(AutoState state)
    {
        EvalBuffers<AutoToken>.Return(state.Tokens);
        if (FairBotState.FastPath) EvalBuffers<float>.Return(state.Dense128);
    }
    internal readonly record struct AutoAction(int ActionType, int SourceTokenIdx, int TargetTokenIdx, string SourceCardId,
        string TargetCardId, int Position, int ChooseOne, bool HasTarget, bool TargetIsOwnHero,
        bool TargetIsEnemyHero, bool IsMinionPlayWithBoard);
    internal sealed record AutoEvent(int Turn, int TurnStep, int EventType, bool IsOwn, string SourceCardId,
        string TargetCardId, int TargetSide, float[] Delta6);

    private const int AutoPlay = 0, AutoHeroAttack = 2, AutoHeroPower = 3, AutoChoose = 4,
        AutoEnd = 5, AutoTrade = 7, AutoPrepare = 9;

    // Simulation and continuation stacks run synchronously on their own worker.
    // Restore the caller's mode even on refusal, nested verification or retries.
    private readonly struct FastPathScope : IDisposable
    {
        private readonly bool previous;
        internal FastPathScope(bool enabled)
        {
            previous = FairBotState.FastPath;
            FairBotState.FastPath = enabled;
        }
        public void Dispose() => FairBotState.FastPath = previous;
    }

    private static PlayerTask[] AutoFilterActions(List<PlayerTask> legal, FairFacts facts, bool hasPendingChoice,
        Func<int, PlayerTask[]> rent = null)
    {
        if (hasPendingChoice) return legal.ToArray();
        var result = TurnBeam.FilterLegalTasks(facts, legal, rent);
        if (ObserveEndpointKey != null && !result.AsSpan().SequenceEqual(V7FilterActions(legal, facts, false)))
            throw new InvalidOperationException("Direct action filtering changed the legal task sequence.");
        return result;
    }

    // A trie node may be revisited in a later halving phase. Lease both the
    // task objects and their filtered array until the entire search returns.
    private sealed class SearchTaskPool : IDisposable
    {
        [ThreadStatic] private static SearchTaskPool spare;
        private readonly List<Controller.OptionBuffer> buffers = [];
        private readonly List<PlayerTask[]> results = [];

        internal static SearchTaskPool Rent()
        {
            var pool = spare ?? new SearchTaskPool();
            spare = null;
            return pool;
        }

        internal Controller.OptionBuffer Next()
        {
            if (buffers.Count == results.Count) buffers.Add(new());
            return buffers[results.Count];
        }

        internal PlayerTask[] Track(PlayerTask[] tasks)
        {
            results.Add(tasks);
            return tasks;
        }

        public void Dispose()
        {
            for (int i = 0; i < results.Count; i++)
            {
                buffers[i].Release();
                EvalBuffers<PlayerTask>.Return(results[i]);
            }
            // Options or filtering may have failed before Track.
            if (results.Count < buffers.Count) buffers[results.Count].Release();
            results.Clear();
            if (buffers.Count <= 256) spare = this;
        }
    }

    private static PlayerTask[] AutoSearchTasks(FairBotState state, SearchTaskPool pool = null)
    {
        using var timing = SearchPhaseTiming.Measure(SearchPhaseTiming.Phase.AutoSearchTasks);
        if (!state.CanExpand) return [];
        var player = state.FingerprintGame.CurrentPlayer;
        var legal = pool == null ? player.Options() : player.OptionsInto(pool.Next());
        if (fastPathAudit != null && pool != null) FastPathAudit.RawOptions(player, legal);
        bool simple = player.Choice != null || legal.Count <= 1;
        if (simple || legal.Count <= 12 && LegalFamiliesDistinct(legal, player))
        {
            var result = pool == null ? legal.ToArray() : pool.Track(EvalBuffers<PlayerTask>.Rent(legal.Count));
            if (pool != null) legal.CopyTo(result);
            if (!simple && ObserveEndpointKey != null && !result.AsSpan().SequenceEqual(AutoFilterActions(legal, state.Facts, false)))
                throw new InvalidOperationException("The distinct-action shortcut changed the legal task sequence.");
            return result;
        }
        return pool == null ? AutoFilterActions(legal, state.Facts, false)
            : pool.Track(AutoFilterActions(legal, state.Facts, false, EvalBuffers<PlayerTask>.Rent));
    }

    private static bool LegalFamiliesDistinct(List<PlayerTask> legal, Controller player)
    {
        for (int i = 1; i < legal.Count; i++)
        {
            var task = legal[i];
            for (int j = 0; j < i; j++)
            {
                var other = legal[j];
                if (task.PlayerTaskType != other.PlayerTaskType || task.ChooseOne != other.ChooseOne) continue;
                if (BotAction.TaskSource(task) == BotAction.TaskSource(other) &&
                    BotAction.TaskTarget(task) == BotAction.TaskTarget(other)) return false;
                if ((task as PlayCardTask)?.ZonePosition != (other as PlayCardTask)?.ZonePosition) continue;
                if (CanMatch(task.Source, other.Source) && CanMatch(task.ActionTarget, other.ActionTarget)) return false;
            }
        }
        return true;

        bool CanMatch(IPlayable left, IPlayable right)
        {
            if (left == null || right == null || left.Id == right.Id || !Visible(left) || !Visible(right)) return true;
            string leftId = left.Card.Id, rightId = right.Card.Id;
            // The legacy definition prefix uses a colon separator.
            return leftId == rightId || leftId.Contains(':') || rightId.Contains(':');
        }

        bool Visible(IPlayable card) => card is not Unknown &&
            (card.Controller == player || card.Zone?.Type == Zone.PLAY || card is Hero or HeroPower or Weapon);
    }

    private static int AutoActionType(PlayerTaskType type) => type switch
    {
        PlayerTaskType.PLAY_CARD => AutoPlay,
        PlayerTaskType.MINION_ATTACK => 1,
        PlayerTaskType.HERO_ATTACK => AutoHeroAttack,
        PlayerTaskType.HERO_POWER => AutoHeroPower,
        PlayerTaskType.CHOOSE => AutoChoose,
        PlayerTaskType.END_TURN => AutoEnd,
        PlayerTaskType.ACTIVATE_OLD_GOD => 6,
        PlayerTaskType.TRADE_CARD => AutoTrade,
        PlayerTaskType.ACTIVATE_LOCATION => 8,
        PlayerTaskType.PREPARE_CARD => AutoPrepare,
        _ => 10
    };

    [ThreadStatic] private static Dictionary<string, int> countScratch;

    private static CountAtom[] AutoCounts(IEnumerable<string> ids)
    {
        var counts = countScratch ?? new Dictionary<string, int>(StringComparer.Ordinal);
        countScratch = null;
        try
        {
            foreach (string id in ids)
                if (!string.IsNullOrEmpty(id))
                {
                    counts.TryGetValue(id, out int count);
                    counts[id] = count + 1;
                }
            if (counts.Count == 0) return [];
            var result = new CountAtom[counts.Count];
            int index = 0;
            foreach (var entry in counts) result[index++] = new CountAtom(entry.Key, entry.Value);
            Array.Sort(result, static (left, right) => StringComparer.Ordinal.Compare(left.Id, right.Id));
            return result;
        }
        finally
        {
            if (counts.Count <= 128)
            {
                counts.Clear();
                countScratch = counts;
            }
        }
    }

    private static string[] AutoPublicPlays(Game game, Controller controller)
    {
        var (history, hidden) = ReadableAutoHistory(game, controller);
        return CollectOpponentPlays(history, controller, hidden);
    }

    private static bool AutoKnown(FairCard card) => card != null && !card.Unknown && !string.IsNullOrEmpty(card.CardId);
    private static string AutoCardId(IPlayable card) => card is null or Unknown ? "" : card.Card.Id ?? "";

    private static readonly string[] AutoBasicPowers = ["CS2_102", "CS2_049", "CS2_083b", "CS2_101",
        "DS1h_292", "CS2_017", "CS2_056", "CS2_034", "CS1h_001", "HERO_10bp", "HERO_11bp"];
    private static readonly System.Text.RegularExpressions.Regex AutoHeroSkin = new(
        @"^(HERO_(?:0[1-9]|1[01]))(?:[a-z]+\d*)?$",
        System.Text.RegularExpressions.RegexOptions.CultureInvariant |
        System.Text.RegularExpressions.RegexOptions.IgnoreCase);

    private static string AutoLiveCardId(string id)
    {
        id = id?.Trim() ?? "";
        if (id.Length > 128 || id.Any(c => !char.IsAsciiLetterOrDigit(c) && c != '_')) return "";
        if (id.Contains("_COIN", StringComparison.OrdinalIgnoreCase) ||
            id.StartsWith("COIN_", StringComparison.OrdinalIgnoreCase)) return "GAME_005";
        var skin = AutoHeroSkin.Match(id);
        if (!skin.Success) return id;
        var baseHero = skin.Groups[1].Value.ToUpperInvariant();
        if (id.EndsWith("bp", StringComparison.OrdinalIgnoreCase))
            return AutoBasicPowers[int.Parse(baseHero.AsSpan(5)) - 1];
        return TryCard(id)?.Type == CardType.HERO || id.Length == baseHero.Length ? baseHero : id;
    }

    private static (string[] CompIds, int[] CompRoles) ExtractComponents(Game game, IPlayable ent,
        FairCard fairCard, bool isOwn, bool includeCreator)
    {
        bool known = ent is not (null or Unknown);
        var printed = known ? PrintedFor(ent.Card) : null;
        int giftId = isOwn && known ? ent[GameTag.DARK_GIFT_ENTITY] : 0;
        string[] ids = null;
        int[] roles = null;
        int count = 0;
        if (known)
        {
            AddPart(CompModular, GameTag.MODULAR_ENTITY_PART_1);
            AddPart(CompModular, GameTag.MODULAR_ENTITY_PART_2);
            AddPart(CompAssembleFirstHalf, AssembleRules.FirstHalf);
            AddPart(CompAssembleSecondHalf, AssembleRules.SecondHalf);
        }
        if (giftId > 0 &&
            ReadEntity(game, giftId) is { } giftEntity && giftEntity is not Unknown &&
            giftEntity.Card?.Id is { } giftCardId)
        {
            Add(CompEnchantment, DarkGifts.Registry.FirstOrDefault(g => g.SpellId == giftCardId)?.EnchantmentId
                ?? giftCardId);
        }
        if (isOwn && known && ent.Controller is { Choice: { } choice } owner &&
            game.Resolution.CurrentEffect is { NextStep: 2 } frame && frame.ControllerId == owner.Id &&
            frame.RecipeKey.StartsWith("assemble/", StringComparison.Ordinal) && frame.DecisionId == choice.DecisionId &&
            choice.Choices.Contains(ent.Id) &&
            ReadEntity(game, frame.Restore(game).Number) is { } body && body is not Unknown &&
            body.Controller == owner && body.Zone?.Type == Zone.SETASIDE)
        {
            Add(CompCreator, body.Card?.Id);
        }
        if (ent is Minion minion && printed.OldGodAbilities.Length != 0 && !minion.IsSilenced)
        {
            var catalog = printed.OldGodAbilities;
            int used = OldGodRules.UsedAbilities(minion);
            for (int i = 0; i < catalog.Length; i++)
                if ((used & (1 << i)) == 0) Add(CompOldGodAbility, catalog[i]);
        }
        if (isOwn && known && (ent.Card?.Id == "MEND_046t" || (fairCard?.HasStoredSpell ?? true)))
        {
            int dbf = PayloadRules.WeaponSpellDbfId(ent);
            if (dbf != 0) Add(CompStoredSpell, Cards.FromAssetId(dbf)?.Id);
            if (ent.Card?.Id == "MEND_046t")
                Add(CompStoredSpell, PayloadRules.Entries(ent, 1).FirstOrDefault()?.Card?.Id);
        }
        if (fairCard?.Held is { Count: > 0 } held)
            foreach (string id in held) Add(CompHeldMinion, id);
        if (includeCreator && known)
        {
            int creatorId = ent[GameTag.DISPLAYED_CREATOR];
            if (creatorId == 0) creatorId = ent[GameTag.CREATOR];
            if (creatorId > 0 && ReadEntity(game, creatorId) is { } creator && creator is not Unknown
                && (isOwn || creator.Zone?.Type is not (Zone.HAND or Zone.DECK)) && creator.Card?.Id != ent.Card?.Id)
                Add(CompCreator, creator.Card?.Id);
        }
        if (known && ent.AppliedEnchantments is { Count: > 0 } enchantments)
            foreach (IPlayable enchantment in enchantments)
            {
                if (count == AutoMaxComp) break;
                if (enchantment is not (null or Unknown) && enchantment.Card?.Id != ent.Card?.Id)
                    Add(CompEnchantment, enchantment.Card?.Id);
            }
        if (ids != null && count != AutoMaxComp)
        {
            Array.Resize(ref ids, count);
            Array.Resize(ref roles, count);
        }
        return (ids, roles);

        void AddPart(byte role, GameTag tag)
        {
            int dbf = ent.Card[tag];
            if (dbf == 0) dbf = ent[tag];
            if (dbf != 0) Add(role, Cards.FromAssetId(dbf)?.Id);
        }

        void Add(byte role, string id)
        {
            if (string.IsNullOrEmpty(id) || count == AutoMaxComp) return;
            ids ??= new string[AutoMaxComp];
            roles ??= new int[AutoMaxComp];
            for (int i = 0; i < count; i++)
                if (roles[i] == role && ids[i] == id) return;
            ids[count] = id;
            roles[count++] = role;
        }
    }

    private static float RaceBucket(Card card) => (card?.GetRawRace() switch
    {
        Race.BEAST => 1, Race.DEMON => 2, Race.DRAGON => 3, Race.MECHANICAL => 4, Race.MURLOC => 5,
        Race.PIRATE => 6, Race.TOTEM => 7, Race.ELEMENTAL => 8, Race.NAGA => 9, Race.UNDEAD => 10,
        Race.QUILBOAR => 11, Race.ALL => 12, Race.DRAENEI => 13, _ => 0
    }) / 13f;

    private static float SpellSchoolNorm(Card card) => Math.Clamp((card?[GameTag.SPELL_SCHOOL] ?? 0) / 8f, 0, 1);
    private static float AutoClass(CardClass value) => Math.Clamp((int)value, 0, 14) / 14f;
    private static float AutoScriptLog(int value) => (float)Math.Log(1.0 + Math.Clamp(value, 0, 100)) / 4f;
    private static float AutoSignedLog(int value) => (float)(Math.Sign(value) * Math.Log(1.0 + Math.Abs((double)value)));
    private static bool AutoHasParts(Card def) => def != null &&
        (def[GameTag.MODULAR_ENTITY_PART_1] != 0 || def[GameTag.MODULAR_ENTITY_PART_2] != 0 ||
         def[AssembleRules.FirstHalf] != 0 || def[AssembleRules.SecondHalf] != 0);
    private static bool AutoHasParts(int[] roles) => roles != null &&
        Array.Exists(roles, role => role is CompModular or CompAssembleFirstHalf or CompAssembleSecondHalf);

    private sealed class AutoPrintedCard
    {
        internal readonly Card Definition;
        internal readonly int Cost, Attack, Health, Durability;
        internal readonly float Race, School;
        internal readonly bool HasParts, OnBoardEffect;
        internal readonly string[] OldGodAbilities;

        internal AutoPrintedCard(Card card)
        {
            Definition = card;
            Cost = card.Cost;
            Attack = card.ATK;
            Health = card.Health;
            Durability = card[GameTag.DURABILITY];
            Race = RaceBucket(card);
            School = SpellSchoolNorm(card);
            HasParts = AutoHasParts(card);
            OldGodAbilities = OldGodRules.Catalog(card.Id);
            var text = card.Text;
            OnBoardEffect = !string.IsNullOrEmpty(text) &&
                (text.Contains("freeze", StringComparison.OrdinalIgnoreCase)
                || text.Contains("at the end of", StringComparison.OrdinalIgnoreCase)
                || text.Contains("at the start of", StringComparison.OrdinalIgnoreCase)
                || text.Contains("after ", StringComparison.OrdinalIgnoreCase)
                || text.Contains("whenever ", StringComparison.OrdinalIgnoreCase));
        }
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Card, AutoPrintedCard> AutoPrinted = new();
    private static AutoPrintedCard PrintedFor(Card card) => card == null ? null :
        AutoPrinted.GetValue(card, static definition => new AutoPrintedCard(definition));
    private static AutoPrintedCard[] AutoPrintedById = new AutoPrintedCard[1024];
    private static readonly object AutoPrintedSync = new();

    private static AutoPrintedCard CanonicalPrinted(FairCard card)
    {
        int id = card.CardInternId;
        var table = Volatile.Read(ref AutoPrintedById);
        if (id < table.Length && Volatile.Read(ref table[id]) is { } hit) return hit;
        if (id == 0) return null;
        lock (AutoPrintedSync)
        {
            table = AutoPrintedById;
            if (id >= table.Length)
            {
                Array.Resize(ref table, Math.Max(id + 1, table.Length * 2));
                Volatile.Write(ref AutoPrintedById, table);
            }
            if (table[id] is { } existing) return existing;
            var feature = PrintedFor(TryCard(card.CardId));
            Volatile.Write(ref table[id], feature);
            return feature;
        }
    }

    private static float[] AutoHandAttrs(CardAtom atom, int slot, FairCard card = null, IPlayable ent = null,
        bool hasParts = false) => AutoHandAttrs(atom, slot, card, ent, hasParts, TryCard(atom.Id));

    private static float[] AutoHandAttrs(CardAtom atom, int slot, FairCard card, IPlayable ent, bool hasParts, Card def)
    {
        var attrs = new float[AutoTokAttrDim];
        FillAutoHandAttrs(atom, slot, card, ent, hasParts, def, attrs);
        return attrs;
    }

    private static void FillAutoHandAttrs(CardAtom atom, int slot, FairCard card, IPlayable ent, bool hasParts,
        Card def, Span<float> attrs, bool sampledHand = false)
    {
        var type = card?.Type ?? def?.Type;
        attrs[0] = (float)atom.Cost;
        attrs[1] = (float)atom.CostDelta;
        attrs[2] = (float)atom.Playable;
        attrs[3] = (float)atom.ScriptData1Log;
        attrs[4] = (float)atom.HasScriptData1;
        attrs[5] = (float)atom.HandStatBoost;
        attrs[6] = (float)atom.HandKeywordScore;
        attrs[7] = (float)atom.HasAttachedOrStored;
        attrs[8] = (float)atom.HandStatsTotal;
        attrs[9] = slot / 10f;
        attrs[10] = Math.Clamp(card?.Attack ?? def?.ATK ?? 0, 0, 30) / 10f;
        attrs[11] = Math.Clamp(card?.Health ?? def?.Health ?? 0, 0, 30) / 10f;
        attrs[12] = Math.Clamp(card?.Durability ?? def?[GameTag.DURABILITY] ?? 0, 0, 10) / 5f;
        attrs[13] = type == CardType.MINION ? 1 : 0;
        attrs[14] = type == CardType.SPELL ? 1 : 0;
        attrs[15] = type == CardType.WEAPON ? 1 : 0;
        attrs[16] = type == CardType.LOCATION ? 1 : 0;
        attrs[17] = type == CardType.HERO ? 1 : 0;
        attrs[18] = (card?.Taunt ?? def?.Taunt ?? false) ? 1 : 0;
        attrs[19] = (card?.DivineShield ?? def?.DivineShield ?? false) ? 1 : 0;
        attrs[20] = Tag(GameTag.RUSH) != 0 ? 1 : 0;
        attrs[21] = Tag(GameTag.CHARGE) != 0 ? 1 : 0;
        attrs[22] = Tag(GameTag.LIFESTEAL) != 0 ? 1 : 0;
        attrs[23] = Tag(GameTag.POISONOUS) != 0 ? 1 : 0;
        attrs[24] = Tag(GameTag.REBORN) != 0 ? 1 : 0;
        attrs[25] = (card != null ? card.AttackLimit >= 2 : def?.Windfury == true || Tag(GameTag.MEGA_WINDFURY) != 0) ? 1 : 0;
        attrs[26] = (card != null ? DeckPlanEvaluator.Deathrattle(card) : def?.Deathrattle == true) ? 1 : 0;
        attrs[27] = (def?[GameTag.BATTLECRY] ?? 0) != 0 || Tag(GameTag.BATTLECRY) != 0 ? 1 : 0;
        attrs[28] = Tag(GameTag.TRADEABLE) != 0 ? 1 : 0;
        attrs[29] = Math.Clamp(Tag(GameTag.SPELLPOWER), 0, 10) / 5f;
        var feature = PrintedFor(ent?.Card ?? def);
        attrs[30] = (feature?.OldGodAbilities.Length ?? 0) > 0 ? 1 : 0;
        attrs[31] = hasParts || feature?.HasParts == true ? 1 : 0;
        attrs[32] = AutoScriptLog(card?.ScriptData2 ?? Tag(GameTag.TAG_SCRIPT_DATA_NUM_2));
        attrs[33] = feature?.School ?? 0;
        attrs[34] = feature?.Race ?? 0;
        try
        {
            attrs[35] = ent?.Game != null && ent.Controller != null && ent.Card != null &&
                PoweredUp.IsMet(ent) ? 1f : 0f;
        }
        catch (Exception error) when (sampledHand && FairHistory.IsPrivate(error))
        {
            // A sampled opponent card has no observable pre-root hand residence.
            attrs[35] = 0;
        }
        int Tag(GameTag tag) => card != null ? DeckPlanEvaluator.Tag(card, tag) : def?[tag] ?? 0;
    }

    private struct AutoProgress(Controller ctrl, FairPlayer player)
    {
        public readonly int CthunMask = CthunRules.Progress(ctrl) & 15;
        public int CthunPop => System.Numerics.BitOperations.PopCount((uint)CthunMask);
        public readonly int CthunDiscount = ctrl[(GameTag)31161];
        public readonly int CompletedRituals = ObjectiveRules.CompletedRituals(ctrl);
        public readonly int Herald = HeraldRules.Count(ctrl), Imbue = ctrl[GameTag.IMBUE];
        public readonly int PendingRewards = player.PendingQuestRewards.Count, HeroPortal = ctrl.Hero[(GameTag)4717];
        public int DrSummons = Math.Max(0, ctrl[(GameTag)32702]);
        public int SpellsCast, SchoolMask, MinionsDied, DrDied, RafaamMask;
        public int RafaamPop => System.Numerics.BitOperations.PopCount((uint)(RafaamMask & 0x1FF));
        public int Schools => System.Numerics.BitOperations.PopCount((uint)SchoolMask);

        public void AddHistory(AutoHistoryProgress history)
        {
            DrSummons += history.DrSummons;
            SpellsCast = history.SpellsCast;
            SchoolMask = history.SchoolMask;
            MinionsDied = history.MinionsDied;
            DrDied = history.DrDied;
            RafaamMask |= history.RafaamMask;
        }

        public void FillDense(Span<float> dense, int side)
        {
            dense[108 + side] = CthunPop / 4f;
            dense[110 + side] = Math.Clamp(Herald, 0, 8) / 4f;
            dense[112 + side] = Math.Clamp(Imbue, 0, 10) / 5f;
            dense[114 + side] = Math.Clamp(DrSummons, 0, 20) / 10f;
            dense[116 + side] = Math.Clamp(SpellsCast, 0, 30) / 10f;
            dense[118 + side] = Math.Clamp(Schools, 0, 7) / 7f;
            dense[120 + side] = Math.Clamp(MinionsDied, 0, 30) / 15f;
            dense[122 + side] = Math.Clamp(PendingRewards, 0, 5) / 3f;
            dense[124 + side] = HeroPortal != 0 ? 1 : 0;
            dense[126 + side] = AutoClass(player.Class);
        }
    }

    private static AutoState AutoTurn0State(MetaSample sample, CardClass ownClass, CardClass enemyClass,
        string ownHeroId = null, string enemyHeroId = null)
    {
        var dense = new float[AutoDenseDim];
        for (int i = 0; i < 64; i++) dense[i] = (float)sample.Dense64[i];
        MetaSearchNet.FillGlobalRules20(sample, dense.AsSpan(64, 20));
        dense[126] = (int)ownClass / 14f;
        dense[127] = (int)enemyClass / 14f;
        string ownId = ownHeroId ?? Cards.HeroCard(ownClass).Id;
        string enemyId = enemyHeroId ?? Cards.HeroCard(enemyClass).Id;
        var tokens = new List<AutoToken>
        {
            new(ownId, 1, 0, HeroAttrs(sample.OwnDeck.Sum(c => c.Count), sample.Hand.Length, 0.1f, ownClass)),
            new(enemyId, 2, 0, HeroAttrs((float)(sample.Dense64[22] * 10), (float)sample.Dense64[17], 0, enemyClass))
        };
        for (int i = 0; i < sample.Hand.Length; i++)
            tokens.Add(new AutoToken(sample.Hand[i].Id, 3, i, AutoHandAttrs(sample.Hand[i], i)));
        return new AutoState(0, dense, sample.OwnDeck, [], tokens.ToArray());

        static float[] HeroAttrs(float deck, float hand, float mana, CardClass cardClass)
        {
            var attrs = new float[AutoTokAttrDim];
            attrs[0] = 3;
            attrs[2] = 3;
            attrs[9] = 0.2f;
            attrs[10] = 1;
            attrs[11] = mana;
            attrs[12] = mana;
            attrs[13] = deck / 30f;
            attrs[14] = hand / 10f;
            attrs[27] = AutoClass(cardClass);
            return attrs;
        }
    }

    private static AutoState EncodeAutoState(Game game, Controller controller, FairFacts facts,
        string[] played, ReadOnlySpan<double> temporal, int intraTurnStep, out Dictionary<int, int> entityToToken,
        CountAtom[] deckOverride = null, CountAtom[] playedAtoms = null,
        (AutoHistoryProgress Own, AutoHistoryProgress Enemy)? historyProgress = null, bool needPointers = true,
        TurnEvalCache cache = null, Dictionary<int, int> pointerBuffer = null, bool sampledHand = false,
        bool transient = false)
    {
        var own = facts.Own;
        var enemy = facts.Opponent;
        var opponent = controller.Opponent;
        bool active = game.CurrentPlayer == controller;
        bool heroCanAttack = active && controller.Hero.CanAttack;
        bool heroPowerReady = false;
        if (active && !controller.HeroPowerDisabled)
            foreach (var power in controller.HeroPowers)
                if (!power.IsExhausted && !power.IsPassiveHeroPower && CostRules.CanPlay(controller, power))
                {
                    heroPowerReady = true;
                    break;
                }
        bool pending = controller.Choice != null && game.Step != Step.BEGIN_MULLIGAN;
        int cardsPlayed = active ? controller.NumCardsPlayedThisTurn : 0;
        Span<float> dense = stackalloc float[AutoDenseDim];
        dense.Clear();
        MetaSearchNet.FillDense64(own, enemy, facts.Turn, own.Hand, dense[..64]);
        Span<double> rules = stackalloc double[20];
        MetaSearchNet.FillLiveGlobalRules20(own, enemy, rules);
        for (int i = 0; i < rules.Length; i++) dense[64 + i] = (float)rules[i];
        if (!temporal.IsEmpty)
            for (int i = 0; i < 12; i++) dense[84 + i] = (float)temporal[i];
        MetaSearchNet.FillAura4(own, enemy, dense.Slice(96, 4));
        dense[100] = Math.Clamp(cardsPlayed, 0, 15) / 5f;
        dense[101] = Math.Clamp(controller.CurrentSpellPower, 0, 10) / 5f;
        dense[102] = Math.Clamp(opponent.CurrentSpellPower, 0, 10) / 5f;
        dense[103] = heroCanAttack ? 1f : 0f;
        dense[104] = heroPowerReady ? 1f : 0f;
        dense[105] = pending ? 1f : 0f;
        dense[106] = cardsPlayed > 0 ? 1f : 0f;
        dense[107] = Math.Clamp(intraTurnStep, 0, 15) / 10f;

        var ownProgress = new AutoProgress(controller, own);
        var enemyProgress = new AutoProgress(opponent, enemy);
        var progress = historyProgress.GetValueOrDefault();
        if (!historyProgress.HasValue)
        {
            var (history, hidden) = ReadableAutoHistory(game, controller);
            ReadHistoryProgress(history, controller, hidden, 0, ref progress.Own, ref progress.Enemy);
        }
        ownProgress.AddHistory(progress.Own);
        enemyProgress.AddHistory(progress.Enemy);
        ownProgress.FillDense(dense, 0);
        enemyProgress.FillDense(dense, 1);

        var tokens = tokenScratch ?? new AutoToken[64];
        tokenScratch = null;
        int tokenCount = 0;
        var pointers = needPointers || pending ? pointerBuffer ?? new Dictionary<int, int>(24) : null;
        AddHero(own, controller, ownProgress, 1, heroCanAttack, heroPowerReady, own.Mana);
        AddHero(enemy, opponent, enemyProgress, 2, false, enemy.HeroPower is { Exhausted: false }, enemy.BaseMana);
        Span<float> handAttrs = stackalloc float[AutoTokAttrDim];
        for (int slot = 0; slot < own.Hand.Count; slot++)
        {
            var card = own.Hand[slot];
            if (AutoKnown(card))
            {
                var ent = Entity(card);
                int mana = own.Mana;
                bool affordable = card.Cost <= mana;
                var reusable = ReusableToken(card, ent, inHand: true) ? cache : null;
                var token = reusable?.FindToken(card, ent.Card, 3, slot, affordable);
                if (token != null)
                {
                    AddToken(token, card.EntityId);
                    continue;
                }
                var components = ExtractComponents(game, ent, card, true, false);
                var printed = CanonicalPrinted(card);
                handAttrs.Clear();
                FillAutoHandAttrs(BuildHandAtom(card, mana, printed), slot, card, ent,
                    AutoHasParts(components.CompRoles), printed?.Definition, handAttrs, sampledHand);
                token = new AutoToken(card.CardId, 3, slot, Features(handAttrs), components.CompIds, components.CompRoles);
                reusable?.CacheToken(card, ent.Card, token, affordable);
                AddToken(token, card.EntityId);
            }
        }

        AddBoard(own, 4);
        AddBoard(enemy, 5);
        AddEffects(own, controller, ownProgress, 6, heroPowerReady);
        AddEffects(enemy, opponent, enemyProgress, 7, false);
        if (pending)
        {
            int slot = 0;
            foreach (int id in controller.Choice.Choices)
            {
                if (pointers.ContainsKey(id) || ReadEntity(game, id) is not { } ent || ent is Unknown)
                    continue;
                var card = ent.Card;
                var components = ExtractComponents(game, ent, null, true, false);
                var attrs = handAttrs;
                attrs.Clear();
                attrs[0] = AutoScaled(ent.Cost);
                attrs[1] = ent.Cost <= own.Mana ? 1 : 0;
                attrs[2] = AutoScaled(card.ATK);
                attrs[3] = AutoScaled(card.Health);
                attrs[4] = ent is Minion m && m.HasTaunt || card.Taunt ? 1 : 0;
                attrs[5] = ent is Minion n && n.HasDivineShield || card.DivineShield ? 1 : 0;
                attrs[6] = ent[GameTag.DEATHRATTLE] != 0 || card.Deathrattle ? 1 : 0;
                attrs[7] = card.Type == CardType.SPELL ? 1 : 0;
                attrs[8] = card.Type == CardType.MINION ? 1 : 0;
                attrs[9] = card.Type is CardType.WEAPON or CardType.LOCATION ? 1 : 0;
                attrs[10] = Math.Clamp((ent as Character)?.AttackDamage ?? card.ATK, 0, 30) / 10f;
                attrs[11] = Math.Clamp((ent as Character)?.Health ?? card.Health, 0, 30) / 10f;
                attrs[12] = Keyword(GameTag.RUSH);
                attrs[13] = Keyword(GameTag.CHARGE);
                attrs[14] = Keyword(GameTag.LIFESTEAL);
                attrs[15] = Keyword(GameTag.POISONOUS);
                attrs[16] = Keyword(GameTag.REBORN);
                attrs[17] = card.Windfury || Keyword(GameTag.WINDFURY) != 0 || Keyword(GameTag.MEGA_WINDFURY) != 0 ? 1 : 0;
                attrs[18] = Keyword(GameTag.BATTLECRY);
                attrs[19] = SpellSchoolNorm(card);
                attrs[20] = AutoHasParts(components.CompRoles) || AutoHasParts(card) ? 1 : 0;
                Add(card.Id, 8, Math.Min(slot++, 7), Features(attrs), id, components);

                float Keyword(GameTag tag) => ent[tag] != 0 || card[tag] != 0 ? 1 : 0;
            }
        }

        entityToToken = pointers;
        var deck = deckOverride ?? EncodeOwnDeck(facts.OwnDeckKnowledge);
        var encoded = transient ? EvalBuffers<AutoToken>.Rent(tokenCount) : new AutoToken[tokenCount];
        tokens.AsSpan(0, tokenCount).CopyTo(encoded);
        Array.Clear(tokens, 0, tokenCount);
        tokenScratch = tokens;
        bool leaseDense = transient && FairBotState.FastPath;
        var vector = leaseDense ? EvalBuffers<float>.Rent(AutoDenseDim) : Features(dense);
        if (leaseDense) dense.CopyTo(vector);
        return new AutoState(facts.Turn, vector, deck, playedAtoms ?? AutoCounts(played), encoded);

        float[] Features(ReadOnlySpan<float> values) => cache == null ? values.ToArray() : cache.Features(values);

        IPlayable Entity(FairCard card) => ReadEntity(game, card.EntityId);

        bool ReusableToken(FairCard card, IPlayable entity, bool inHand = false) => cache != null &&
            entity is not (null or Unknown) && (entity.AppliedEnchantments?.Count ?? 0) == 0 &&
            (!inHand || entity.Card is { ConsumesHistory: false } definition && !PoweredUp.HasCondition(definition)) &&
            !card.HasStoredSpell && entity.Card?.Id != "MEND_046t" &&
            // ExtractComponents reads payload 1 only for MEND_046t, excluded above.
            (FairBotState.FastPath || PayloadRules.Entries(entity, 1).Length == 0) && card.Held == null &&
            PrintedFor(entity.Card).OldGodAbilities.Length == 0 &&
            entity[GameTag.MODULAR_ENTITY_PART_1] == 0 && entity[GameTag.MODULAR_ENTITY_PART_2] == 0 &&
            entity[AssembleRules.FirstHalf] == 0 && entity[AssembleRules.SecondHalf] == 0 &&
            entity[GameTag.DARK_GIFT_ENTITY] == 0;

        void Add(string cardId, int zone, int slot, float[] attrs, int entityId = 0,
            (string[] CompIds, int[] CompRoles) components = default)
        {
            AddToken(new AutoToken(cardId, zone, slot, attrs, components.CompIds, components.CompRoles), entityId);
        }

        void AddToken(AutoToken token, int entityId)
        {
            if (tokenCount == tokens.Length) Array.Resize(ref tokens, tokenCount * 2);
            tokens[tokenCount++] = token;
            if (entityId > 0) pointers?.TryAdd(entityId, tokenCount);
        }

        void AddHero(FairPlayer player, Controller ctrl, AutoProgress progress, int zone, bool canAttack, bool powerReady, int mana)
        {
            Span<float> attrs = stackalloc float[AutoTokAttrDim];
            attrs.Clear();
            FillHeroAttrs(player, ctrl, progress, canAttack, powerReady, mana, attrs);
            var hero = ctrl.Hero;
            var components = (hero.AppliedEnchantments?.Count ?? 0) == 0 &&
                player.Hero.Held == null && !player.Hero.HasStoredSpell &&
                hero[GameTag.MODULAR_ENTITY_PART_1] == 0 && hero[GameTag.MODULAR_ENTITY_PART_2] == 0 &&
                hero[AssembleRules.FirstHalf] == 0 && hero[AssembleRules.SecondHalf] == 0
                ? default : ExtractComponents(game, hero, player.Hero, zone == 1, false);
            bool reusable = cache != null && components == default;
            var token = reusable ? (zone == 1 ? cache.OwnHeroToken : cache.EnemyHeroToken) : null;
            if (token == null || token.CardId != player.Hero.CardId ||
                !System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(attrs)
                    .SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(token.Attrs.AsSpan())))
            {
                token = new AutoToken(player.Hero.CardId, zone, 0, Features(attrs), components.CompIds, components.CompRoles);
                if (reusable)
                {
                    if (zone == 1) cache.OwnHeroToken = token;
                    else cache.EnemyHeroToken = token;
                }
            }
            AddToken(token, player.Hero.EntityId);
        }

        void AddBoard(FairPlayer player, int zone)
        {
            int slot = 0;
            Span<float> attrs = stackalloc float[AutoTokAttrDim];
            for (int i = 0; i < player.Board.Count + player.Locations.Count; i++)
            {
                var card = i < player.Board.Count ? player.Board[i] : player.Locations[i - player.Board.Count];
                if (!AutoKnown(card)) continue;
                var ent = Entity(card);
                bool isLocation = i >= player.Board.Count;
                int tokenSlot = Math.Min(slot++, 7);
                var reusable = ReusableToken(card, ent) ? cache : null;
                var token = reusable?.FindToken(card, ent.Card, zone, tokenSlot, false);
                if (token != null)
                {
                    AddToken(token, card.EntityId);
                    continue;
                }
                var components = ExtractComponents(game, ent, card, zone == 4, false);
                attrs.Clear();
                var atom = BuildBoardAtom(card, isLocation);
                FillBoardAtomAttributes(atom, attrs[..20]);
                attrs[20] = Math.Clamp(card.Cost, 0, 15) / 10f;
                attrs[40] = card.HasAttachedEffects || (isLocation && AutoHasParts(components.CompRoles)) ? 1 : 0;
                attrs[41] = AutoScriptLog(BoundedScriptData1(card));
                attrs[42] = AutoScriptLog(card.ScriptData2);
                if (isLocation)
                    attrs[21] = card.Exhausted ? 1 : 0;
                else
                {
                    var minion = ent as Minion;
                    var printed = ent == null ? CanonicalPrinted(card) : PrintedFor(ent.Card);
                    int abilityCount = minion != null && !minion.IsSilenced ? printed.OldGodAbilities.Length : 0;
                    bool oldGod = abilityCount != 0;
                    bool blocksAttack = oldGod && OldGodRules.UsedAbilities(minion) != 15;
                    int remaining = oldGod ? abilityCount -
                        System.Numerics.BitOperations.PopCount((uint)(OldGodRules.UsedAbilities(minion) &
                        ((1 << abilityCount) - 1))) : 0;
                    bool canActivate = oldGod && (active && zone == 4 ? OldGodRules.CanActivate(controller, minion) :
                        remaining > 0 && !card.Frozen && !card.CantAttack && !card.Untouchable &&
                        card.AttacksThisTurn < card.AttackLimit);
                    int attacks = card.Frozen || card.CantAttack || card.Exhausted || card.Untouchable ||
                        card.Dormant > 0 || blocksAttack ? 0 : Math.Clamp(card.AttackLimit - card.AttacksThisTurn, 0, 4);
                    attrs[21] = card.CantAttack ? 1 : 0;
                    attrs[22] = card.CantAttackHeroes ? 1 : 0;
                    attrs[23] = card.RushOnly ? 1 : 0;
                    attrs[24] = attacks / 4f;
                    attrs[25] = card.Untouchable ? 1 : 0;
                    attrs[26] = card.Doomed ? 1 : 0;
                    attrs[27] = Math.Clamp(card.SpellPower, 0, 10) / 5f;
                    attrs[28] = card.Stealth ? 1 : 0;
                    attrs[29] = Tag(GameTag.CANT_BE_TARGETED_BY_SPELLS) != 0 ? 1 : 0;
                    attrs[30] = Tag(GameTag.CHARGE) != 0 ? 1 : 0;
                    attrs[31] = Tag(GameTag.RUSH) != 0 ? 1 : 0;
                    attrs[32] = oldGod ? 1 : 0;
                    attrs[33] = remaining / 4f;
                    attrs[34] = canActivate ? 1 : 0;
                    attrs[35] = blocksAttack ? 1 : 0;
                    attrs[36] = Math.Clamp((float)card.DeathValue.Bodies, -4, 8) / 4f;
                    attrs[37] = Math.Clamp((float)(card.DeathValue.Attack + card.DeathValue.Health), 0, 40) / 20f;
                    attrs[38] = Math.Clamp((float)card.DeathValue.Cards, 0, 8) / 4f;
                    attrs[39] = Math.Clamp((float)card.DeathValue.Other, -10, 10) / 5f;
                    attrs[43] = printed?.Race ?? 0;
                }
                token = new AutoToken(atom.Id, zone, tokenSlot, Features(attrs), components.CompIds, components.CompRoles);
                reusable?.CacheToken(card, ent.Card, token, false);
                AddToken(token, card.EntityId);

                int Tag(GameTag tag) => DeckPlanEvaluator.Tag(card, tag);
            }
        }

        void AddEffects(FairPlayer player, Controller ctrl, AutoProgress progress, int zone, bool hpUsable)
        {
            int slot = 0;
            bool isOwn = zone == 6;
            if (AutoKnown(player.HeroPower))
                Emit(player.HeroPower.CardId, 0, player.HeroPower.Cost / 10f, player.HeroPower.Exhausted ? 1 : 0,
                    flag14: hpUsable, entityId: player.HeroPower.EntityId);

            // At most AutoMaxEffects entries can be emitted. Store their source and token
            // positions so duplicate effects still point at the first emitted token.
            Span<(int Source, int Token)> seen = stackalloc (int, int)[AutoMaxEffects];
            int seenCount = 0;
            int effectCount = player.PlayerEffects.Count + player.Auras.Count;
            for (int i = 0; i < effectCount; i++)
            {
                bool aura = i >= player.PlayerEffects.Count;
                var card = aura ? player.Auras[i - player.PlayerEffects.Count] : player.PlayerEffects[i];
                if (!AutoKnown(card)) continue;
                int s1 = card.ScriptData1;
                int s2 = card.ScriptData2;
                int s3 = card.Tags.GetValueOrDefault(AutoScriptData3);
                int duplicate = 0;
                for (int j = 0; j < seenCount; j++)
                {
                    int source = seen[j].Source;
                    var previous = source < player.PlayerEffects.Count ? player.PlayerEffects[source] :
                        player.Auras[source - player.PlayerEffects.Count];
                    if (previous.CardId == card.CardId && previous.ScriptData1 == s1 &&
                        previous.ScriptData2 == s2 && previous.Tags.GetValueOrDefault(AutoScriptData3) == s3)
                    {
                        duplicate = seen[j].Token;
                        break;
                    }
                }
                if (duplicate != 0)
                {
                    if (isOwn) pointers?.TryAdd(card.EntityId, duplicate);
                    continue;
                }
                if (slot == AutoMaxEffects) continue;
                var entity = Entity(card);
                float val3 = aura ? Math.Clamp(entity is Spell spell ? AuraSpellRules.Remaining(spell) : 0, 0, 10) / 5f
                    : Math.Clamp(AutoSignedLog(s3), -10, 10);
                Emit(card.CardId, 1, AutoSignedLog(s1), AutoSignedLog(s2), val3, flag11: aura, entityId: card.EntityId,
                    components: ExtractComponents(game, entity, card, isOwn, true));
                if (effectCount > 1) seen[seenCount++] = (i, tokenCount);
            }

            for (int i = 0; i < player.Quests.Count; i++)
            {
                var card = player.Quests[i];
                if (!AutoKnown(card)) continue;
                int current = card.Tags.GetValueOrDefault(GameTag.QUEST_PROGRESS);
                int total = card.Tags.GetValueOrDefault(GameTag.QUEST_PROGRESS_TOTAL);
                Emit(card.CardId, 2, (float)current / Math.Max(1, total), (float)Math.Log(1.0 + Math.Max(0, current)),
                    flag12: card.GeneratedQuest, entityId: card.EntityId);
            }
            if (player.Weapon is { } weapon && AutoKnown(weapon) && slot < AutoMaxEffects)
                Emit(weapon.CardId, 5, weapon.Attack / 5f, weapon.Durability / 5f,
                    flag13: isOwn && weapon.HasStoredSpell, flag14: weapon.AttackLimit >= 2,
                    entityId: weapon.EntityId,
                    components: ExtractComponents(game, ctrl.Hero.Weapon, weapon, isOwn, false));

            int knownSecrets = 0;
            if (isOwn)
                for (int i = 0; i < player.Secrets.Count; i++)
                {
                    var card = player.Secrets[i];
                    if (!AutoKnown(card)) continue;
                    Emit(card.CardId, 6, 1, entityId: card.EntityId);
                    knownSecrets++;
                }
            if (player.SecretCount > knownSecrets)
                Emit("UNKNOWN_SECRET", 6, Math.Clamp(player.SecretCount - knownSecrets, 0, 5) / 5f, 1);
            for (int i = 0; i < player.Locations.Count && slot < AutoMaxEffects; i++)
            {
                var card = player.Locations[i];
                if (!AutoKnown(card)) continue;
                Emit(card.CardId, 3, card.Durability / 5f, card.Exhausted ? 1 : 0,
                    components: ExtractComponents(game, Entity(card), card, isOwn, false));
            }

            float spellsCast = Math.Clamp(progress.SpellsCast, 0, 30) / 10f;
            float schools = progress.Schools / 7f;
            if (progress.CthunMask != 0 || progress.CthunDiscount != 0)
            {
                int mask = progress.CthunMask;
                (string[] CompIds, int[] CompRoles) components = default;
                if (mask != 15)
                {
                    var remaining = OldGodRules.Catalog("BE_013").Where((_, i) => (mask & (1 << i)) == 0).ToArray();
                    components = (remaining, Enumerable.Repeat((int)CompOldGodAbility, remaining.Length).ToArray());
                }
                Emit("GLOBAL_CTHUN_PROGRESS", 7, progress.CthunPop / 4f, progress.CthunMask == 15 ? 1 : 0,
                    progress.CthunDiscount / 10f, components: components, extraBits: mask);
            }
            if (progress.RafaamMask != 0)
            {
                int mask = progress.RafaamMask & 0x1FF;
                int pop = progress.RafaamPop;
                Emit("GLOBAL_RAFAAM_PROGRESS", 7, pop / 9f, mask == 0x1FF ? 1 : 0, (9 - pop) / 9f, extraBits: mask);
            }
            if (progress.CompletedRituals > 0)
                Emit("GLOBAL_COMPLETED_RITUALS", 7, Math.Clamp(progress.CompletedRituals, 0, 5) / 3f);
            if (progress.DrSummons > 0)
                Emit("GLOBAL_NZOTH_DR_POOL", 7, Math.Clamp(progress.DrSummons, 0, 20) / 10f, progress.DrDied / 10f);
            if (progress.SpellsCast > 0) Emit("GLOBAL_SPELLS_PLAYED", 7, spellsCast, schools);
            if (progress.Schools > 0)
                Emit("GLOBAL_SPELL_SCHOOLS", 7, schools, spellsCast, extraBits: progress.SchoolMask);
            if (progress.PendingRewards > 0) Emit("GLOBAL_PENDING_QUEST_REWARD", 7, progress.PendingRewards / 3f);
            if (progress.HeroPortal != 0) Emit("GLOBAL_HERO_PORTAL", 7, AutoSignedLog(progress.HeroPortal));

            var publicTags = (FairTags)player.PublicTags;
            for (int i = 0; i < publicTags.Count; i++)
            {
                if (slot == AutoMaxEffects) break;
                var tag = (GameTag)publicTags.RawKeys[i];
                int value = publicTags.RawValues[i];
                if (value == 0) continue;
                string replacement = tag == PayloadRules.CoinReplacement ? Cards.FromAssetId(value)?.Id : null;
                Emit(replacement ?? AutoPublicTagId(tag), 4, AutoSignedLog(value));
            }

            void Emit(string id, int kind, float val1, float val2 = 0, float val3 = 0,
                bool flag11 = false, bool flag12 = false, bool flag13 = false, bool flag14 = false,
                int entityId = 0, (string[] CompIds, int[] CompRoles) components = default, int extraBits = 0)
            {
                if (slot == AutoMaxEffects) return;
                int tokenSlot = slot++;
                var shared = components.CompIds == null && components.CompRoles == null ? cache?.EffectTokens : null;
                var key = (id, zone, tokenSlot, kind, (flag11 ? 1 : 0) | (flag12 ? 2 : 0) |
                    (flag13 ? 4 : 0) | (flag14 ? 8 : 0), BitConverter.SingleToInt32Bits(val1),
                    BitConverter.SingleToInt32Bits(val2), BitConverter.SingleToInt32Bits(val3), extraBits);
                if (shared != null && shared.TryGetValue(key, out var token))
                {
                    AddToken(token, isOwn ? entityId : 0);
                    return;
                }
                Span<float> attrs = stackalloc float[AutoTokAttrDim];
                attrs.Clear();
                attrs[kind] = 1;
                attrs[8] = val1;
                attrs[9] = val2;
                attrs[10] = val3;
                attrs[11] = flag11 ? 1 : 0;
                attrs[12] = flag12 ? 1 : 0;
                attrs[13] = flag13 ? 1 : 0;
                attrs[14] = flag14 ? 1 : 0;
                if (id == "GLOBAL_CTHUN_PROGRESS")
                    for (int i = 0; i < 4; i++) attrs[15 + i] = (extraBits >> i) & 1;
                else if (id == "GLOBAL_RAFAAM_PROGRESS")
                    for (int i = 0; i < 9; i++) attrs[15 + i] = (extraBits >> i) & 1;
                else if (id == "GLOBAL_SPELL_SCHOOLS")
                    for (int i = 0; i < 7; i++) attrs[15 + i] = (extraBits >> (i + 1)) & 1;
                token = new AutoToken(id, zone, tokenSlot, Features(attrs), components.CompIds, components.CompRoles);
                shared?.Add(key, token);
                AddToken(token, isOwn ? entityId : 0);
            }
        }

        static void FillHeroAttrs(FairPlayer player, Controller ctrl, AutoProgress progress, bool canAttack, bool hpReady, int mana,
            Span<float> attrs)
        {
            attrs[0] = AutoScaled(player.Hero.Health);
            attrs[1] = AutoScaled(player.Hero.Armor);
            attrs[2] = AutoScaled(ctrl.Hero.BaseHealth);
            attrs[3] = AutoScaled(player.Hero.Attack);
            attrs[4] = player.Hero.Frozen ? 1 : 0;
            attrs[5] = player.Hero.Immune ? 1 : 0;
            attrs[6] = canAttack ? 1 : 0;
            attrs[7] = AutoScaled(player.Weapon?.Attack ?? 0);
            attrs[8] = AutoScaled(player.Weapon?.Durability ?? 0, 5);
            attrs[9] = AutoScaled(player.HeroPower?.Cost ?? 0);
            attrs[10] = hpReady ? 1 : 0;
            attrs[11] = mana / 10f;
            attrs[12] = player.BaseMana / 10f;
            attrs[13] = player.DeckCount / 30f;
            attrs[14] = player.Hand.Count / 10f;
            attrs[15] = player.Fatigue / 10f;
            attrs[16] = player.Corpses / 10f;
            attrs[17] = player.SecretCount / 5f;
            attrs[18] = progress.CthunPop / 4f;
            attrs[19] = Math.Clamp(progress.Herald, 0, 8) / 4f;
            attrs[20] = Math.Clamp(progress.Imbue, 0, 10) / 5f;
            attrs[21] = Math.Clamp(progress.PendingRewards, 0, 5) / 3f;
            attrs[22] = progress.HeroPortal != 0 ? 1 : 0;
            attrs[23] = Math.Clamp(ctrl.CurrentSpellPower, 0, 10) / 5f;
            attrs[24] = Math.Clamp(progress.SpellsCast, 0, 30) / 10f;
            attrs[25] = Math.Clamp(progress.Schools, 0, 7) / 7f;
            attrs[26] = Math.Clamp(progress.DrSummons, 0, 20) / 10f;
            attrs[27] = AutoClass(player.Class);
        }
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<GameTag, string> AutoPublicTagIds = new();
    private static string AutoPublicTagId(GameTag tag) => AutoPublicTagIds.GetOrAdd(tag, static t => $"TAG_{(int)t}");

    private static IPlayable ReadEntity(Game game, int id) =>
        (uint)id < (uint)game.IdEntityDic.Capacity ? game.IdEntityDic.RawAt(id) : null;

    private static (IPlayable Source, IPlayable Target) AutoEntities(PlayerTask task, int type)
    {
        var controller = task.Controller;
        var source = task.Source;
        var target = task.ActionTarget;
        if (type == AutoHeroPower) source ??= controller.Hero.HeroPower;
        if (type == AutoHeroAttack) source ??= controller.Hero;
        if (task is ChooseTask choice)
        {
            if (controller.Choice is { SourceId: > 0 } pending)
                controller.Game.IdEntityDic.TryGetValue(pending.SourceId, out source);
            if (choice.Choices.Count == 1)
                controller.Game.IdEntityDic.TryGetValue(choice.Choices[0], out target);
        }
        return (source, target);
    }

    private static AutoAction DescribeAutoAction(PlayerTask task, Dictionary<int, int> pointers)
    {
        int type = AutoActionType(task.PlayerTaskType);
        var (source, target) = AutoEntities(task, type);
        int src = source == null ? -1 : pointers.GetValueOrDefault(source.Id, -1);
        int dst = target == null ? -1 : pointers.GetValueOrDefault(target.Id, -1);
        int position = (task as PlayCardTask)?.ZonePosition ?? -1;
        int chooseOne = task is PlayCardTask play && (play.Source?.Card.ChooseOne == true || play.ChooseOne > 0)
            ? play.ChooseOne : -1;
        return new AutoAction(type, src, dst, AutoCardId(source), AutoCardId(target), position, chooseOne,
            target != null, dst == 1, dst == 2, type == AutoPlay && task.Controller.BoardZone.Count > 0 && position >= 0);
    }

    internal sealed class AutoEventLog
    {
        // Forks share the existing event prefix and append without copying its backing array.
        private sealed class EventTail(AutoEvent value, EventTail previous)
        {
            internal readonly AutoEvent Value = value;
            internal readonly EventTail Previous = previous;
        }

        private readonly int seat;
        private AutoEvent[] events = [];
        private int count;
        private bool shared;
        private bool fork;
        private int prefixCount;
        private EventTail tail;
        private int turn = -1;
        private int burnedHistoryCursor;
        public int TurnStep { get; private set; }
        public int Count => count;

        public AutoEventLog(int seat)
        {
            this.seat = seat;
        }

        private AutoEventLog(AutoEventLog source)
        {
            seat = source.seat;
            turn = source.turn;
            TurnStep = source.TurnStep;
            burnedHistoryCursor = source.burnedHistoryCursor;
            count = source.count;
            fork = true;
            prefixCount = source.fork ? source.prefixCount : source.count;
            tail = source.tail;
            if (count != 0)
            {
                events = source.events;
                shared = source.shared = true;
            }
        }

        public AutoEventLog Clone() => new(this);
        public AutoEvent[] All() => Since(0);
        public AutoEvent[] Since(int cursor)
        {
            if (!fork) return events.AsSpan(cursor, count - cursor).ToArray();
            if ((uint)cursor > (uint)count) throw new ArgumentOutOfRangeException(nameof(cursor));
            if (cursor == count) return [];
            var result = new AutoEvent[count - cursor];
            var node = tail;
            for (int i = count - 1; i >= Math.Max(cursor, prefixCount); i--)
            {
                result[i - cursor] = node.Value;
                node = node.Previous;
            }
            if (prefixCount > cursor) events.AsSpan(cursor, prefixCount - cursor).CopyTo(result);
            return result;
        }
        public AutoEvent[] Recent() => Since(Math.Max(0, count - 256));

        // Negotiated history-free slots use only the final event's own-EOT bit.
        // The complete log remains available for records, fallback and delta heads.
        internal AutoEvent[] ForInference(IAutoStoneEvaluator model)
        {
            if (model is not AutoStoneGpuClient { UsesSlimWire: true }) return Recent();
            if (count == 0) return [];
            var last = tail?.Value ?? events[count - 1];
            return last is { EventType: 6, IsOwn: true } ? [last] : [];
        }

        private void OwnEvents(int required)
        {
            if (!shared && required <= events.Length) return;
            int capacity = required <= events.Length ? events.Length : Math.Max(required, Math.Max(4, events.Length * 2));
            var copy = new AutoEvent[capacity];
            Array.Copy(events, copy, count);
            events = copy;
            shared = false;
        }

        private void Add(AutoEvent item)
        {
            if (fork)
            {
                tail = new EventTail(item, tail);
                count++;
                return;
            }
            // Siblings only read the prefix they inherited. One branch can extend it in place.
            if (shared && count < events.Length && Interlocked.CompareExchange(ref events[count], item, null) == null)
            {
                count++;
                return;
            }
            OwnEvents(count + 1);
            events[count++] = item;
        }

        public void SeedHistory(IEnumerable<AutoEvent> history, int currentTurn)
        {
            if (history == null) return;
            if (shared) events = [];
            else Array.Clear(events, 0, count);
            shared = false;
            count = 0;
            fork = false;
            tail = null;
            foreach (var ev in history.TakeLast(256))
            {
                if (ev == null || ev.EventType is < 1 or > AutoCardBurnedEventType) continue;
                var delta = new float[6];
                for (int i = 0; i < Math.Min(delta.Length, ev.Delta6?.Length ?? 0); i++)
                    if (float.IsFinite(ev.Delta6[i])) delta[i] = Math.Clamp(ev.Delta6[i], -50, 50);
                string source = AutoLiveCardId(ev.SourceCardId);
                string target = AutoLiveCardId(ev.TargetCardId);
                int side = Math.Clamp(ev.TargetSide, 0, 6);
                if (!ev.IsOwn)
                {
                    if (ev.EventType is AutoChoose + 1 or AutoTrade + 1 or AutoPrepare + 1)
                        (source, target, side) = ("", "", 0);
                    else if (ev.EventType == AutoPlay + 1 && TryCard(source)?.IsSecret == true)
                        source = "UNKNOWN_SECRET";
                }
                Add(ev with { Turn = Math.Max(0, ev.Turn), TurnStep = Math.Clamp(ev.TurnStep, 0, int.MaxValue - 256),
                    SourceCardId = source, TargetCardId = target, TargetSide = side, Delta6 = delta });
            }
            turn = currentTurn;
            int turnCount = 0;
            int maxStep = 0;
            foreach (var ev in events.AsSpan(0, this.count))
            {
                if (ev.Turn != currentTurn) continue;
                turnCount++;
                maxStep = Math.Max(maxStep, ev.TurnStep);
            }
            TurnStep = Math.Max(turnCount, maxStep);
        }

        public AutoEvent[] FromOtherSeat()
        {
            var result = All();
            for (int i = 0; i < count; i++)
            {
                var ev = result[i];
                bool hide = ev.IsOwn && ev.EventType is AutoChoose + 1 or AutoTrade + 1 or AutoPrepare + 1;
                bool publicBurn = ev.EventType == AutoCardBurnedEventType;
                string source = publicBurn ? ev.SourceCardId : hide ? "" : ev.IsOwn && ev.EventType == AutoPlay + 1 && TryCard(ev.SourceCardId)?.IsSecret == true
                    ? "UNKNOWN_SECRET" : ev.SourceCardId;
                int side = publicBurn ? ev.TargetSide switch { 1 => 2, 2 => 1, _ => ev.TargetSide }
                    : hide ? 0 : ev.TargetSide switch { 1 => 2, 2 => 1, 3 => 4, 4 => 3, _ => ev.TargetSide };
                result[i] = ev with
                {
                    IsOwn = !ev.IsOwn, SourceCardId = source, TargetCardId = publicBurn || !hide ? ev.TargetCardId : "", TargetSide = side,
                    Delta6 = [0, ev.Delta6[2], ev.Delta6[1], ev.Delta6[4], ev.Delta6[3], 0]
                };
            }
            return result;
        }

        public double RecentPlayFrequency(int currentTurn, bool isOwn)
        {
            int plays = 0, firstTurn = Math.Max(1, currentTurn - 2);
            int length = fork ? prefixCount : count;
            foreach (var ev in events.AsSpan(0, length))
                if (Matches(ev) && ++plays == 10) return 2.0;
            for (var node = tail; node != null; node = node.Previous)
                if (Matches(node.Value) && ++plays == 10) return 2.0;
            return plays / 5.0;

            bool Matches(AutoEvent ev) => ev.EventType == AutoPlay + 1 &&
                ev.IsOwn == isOwn && ev.Turn >= firstTurn && ev.Turn < currentTurn;
        }

        public AutoEventLog CloneForSampledReply(AutoEventLog other)
        {
            // The real replier's private plays and choices do not belong to a sampled world.
            var clone = Clone();
            var originals = All();
            var observations = other.fork ? other.All() : other.events;
            clone.events = originals;
            clone.prefixCount = count;
            clone.tail = null;
            for (int i = 0; i < count; i++)
            {
                var ev = originals[i];
                if (!ev.IsOwn || ev.EventType is AutoStartOfGameEventType or AutoCardBurnedEventType) continue;
                var visible = observations[i];
                originals[i] = ev with
                {
                    SourceCardId = visible.SourceCardId,
                    TargetCardId = visible.TargetCardId,
                    TargetSide = visible.TargetSide == 0 ? 0 : ev.TargetSide
                };
            }
            return clone;
        }

        public void StartTurn(Game game)
        {
            if (game.Step == Step.BEGIN_MULLIGAN || game.State == State.COMPLETE || turn == game.Turn) return;
            SyncBurned(game, turn);
            turn = game.Turn;
            TurnStep = 0;
            SyncBurned(game, turn);
        }

        public void AddStartOfGame(int controllerId, string cardId, int order) =>
            Add(new AutoEvent(0, Math.Clamp(order, 0, 15), AutoStartOfGameEventType,
                controllerId == seat, cardId ?? "", "", 0, new float[6]));

        public PendingEvent Before(Game game, PlayerTask task)
        {
            if (game.Step == Step.BEGIN_MULLIGAN) return default;
            StartTurn(game);
            int type = AutoActionType(task.PlayerTaskType);
            bool isOwn = task.Controller.PlayerId == seat;
            string src = "", dst = "";
            int side = 0;
            if (!isOwn && type == AutoPlay && task.Source?.Card.IsSecret == true)
                src = "UNKNOWN_SECRET";
            else if (isOwn || type is not (AutoTrade or AutoChoose or AutoPrepare))
            {
                var (source, target) = AutoEntities(task, type);
                src = isOwn || type == AutoPlay || IsPublic(source) ? AutoCardId(source) : "";
                dst = isOwn || IsPublic(target) ? AutoCardId(target) : "";
                side = target switch
                {
                    null => 0,
                    Hero => target.Controller.PlayerId == seat ? 1 : 2,
                    _ when target.Zone?.Type == Zone.PLAY => target.Controller.PlayerId == seat ? 3 : 4,
                    _ when type == AutoChoose || target.Zone?.Type == Zone.HAND => 5,
                    _ => 6
                };
            }
            return new PendingEvent(game.Turn, TurnStep + 1, type + 1, isOwn, src, dst, side,
                AutoStats.Read(Seat(game, seat)));

            static bool IsPublic(IPlayable card) => card is not null and not Unknown &&
                (card is Hero or HeroPower or Weapon || card.Zone?.Type == Zone.PLAY);
        }

        public void After(Game game, PendingEvent? action)
        {
            if (action is { EventType: not 0 } pending)
            {
                var before = pending.Before;
                var after = AutoStats.Read(Seat(game, seat));
                Add(new AutoEvent(pending.Turn, pending.Step, pending.EventType, pending.IsOwn,
                    pending.Source, pending.Target, pending.Side,
                    [Delta(before.Mana, after.Mana), Delta(after.OwnHp, before.OwnHp),
                        Delta(after.EnemyHp, before.EnemyHp), Delta(after.OwnBoard, before.OwnBoard, 5),
                        Delta(after.EnemyBoard, before.EnemyBoard, 5), Delta(after.Hand, before.Hand, 5)]));
                TurnStep++;
            }
            SyncBurned(game, turn);
            StartTurn(game);
        }

        public void MarkHistorySynchronized(Game game) => burnedHistoryCursor = game?.HistoryFacts.Count ?? 0;

        private void SyncBurned(Game game, int? throughTurn = null)
        {
            if (game?.HistoryFacts == null) return;
            int ownControllerId = Seat(game, seat).Id;
            var history = game.HistoryFacts;
            int count = history.Count;
            int cursor = Math.Clamp(burnedHistoryCursor, 0, count);
            int i = cursor;
            for (; i < count; i++)
            {
                var fact = history.RecordAt(i + 1L);
                if (throughTurn.HasValue && fact.Turn > throughTurn.Value) break;
                if (fact is not CardBurnedFact burn) continue;
                IPlayable card = ReadEntity(game, burn.CardId);
                string burnedCard = AutoCardId(card);
                if (!string.IsNullOrEmpty(burnedCard))
                {
                    IPlayable cause = burn.SourceId > 0 ? ReadEntity(game, burn.SourceId) : null;
                    string causeCard = cause is not null and not Unknown &&
                        (cause.Controller?.PlayerId == seat || cause.Zone?.Type is Zone.PLAY or Zone.GRAVEYARD or Zone.SETASIDE)
                        ? AutoCardId(cause) : "";
                    bool isOwn = burn.ControllerId == ownControllerId;
                    int side = isOwn ? 1 : 2;
                    TurnStep = Math.Min(15, TurnStep + 1);
                    Add(new AutoEvent(Math.Max(0, burn.Turn), Math.Clamp(TurnStep, 0, 15), AutoCardBurnedEventType,
                        isOwn, burnedCard, causeCard, side, new float[6]));
                }
            }
            burnedHistoryCursor = i;
        }

        internal readonly record struct PendingEvent(int Turn, int Step, int EventType, bool IsOwn,
            string Source, string Target, int Side, AutoStats Before);

        private static float Delta(double left, double right, double scale = 10) =>
            (float)Math.Clamp((left - right) / scale, -50.0, 50.0);
    }

    private static float AutoScaled(double value, double scale = 10) => (float)(Math.Clamp(value, -100, 100) / scale);
    private static int AutoJsonHp(long value) => (int)Math.Clamp(value, -10000, 10000);

    internal readonly record struct AutoStats(int Mana, long OwnHp, long EnemyHp, int OwnBoard, int EnemyBoard,
        int Hand, long OwnAttack, long EnemyAttack)
    {
        public static AutoStats Read(Controller own)
        {
            var enemy = own.Opponent;
            return new AutoStats(own.RemainingMana, (long)own.Hero.Health + own.Hero.Armor, (long)enemy.Hero.Health + enemy.Hero.Armor,
                own.BoardZone.Count, enemy.BoardZone.Count, own.HandZone.Count,
                Attack(own), Attack(enemy));

            static long Attack(Controller ctrl)
            {
                long total = 0;
                foreach (var minion in ctrl.BoardZone.GetSpan())
                    if (!minion.IsDead && !minion.Untouchable) total += Math.Max(0, minion.AttackDamage);
                return total;
            }
        }
    }

    private sealed record AutoStep(int Seat, int Turn, int EventCursor, AutoState State, AutoAction[] Actions,
        int ChosenIdx, double[] SoftProbs, int OwnHp, int OppHp, string[] OppHandIds = null, CountAtom[] OppDeckCounts = null,
        double? OldLogProb = null, double? OldValueProb = null, double? PbrsEotValue = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double[] SearchQ = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int[] SearchVisits = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? RootValueLogit = null);
    private sealed record AutoOpening(int Seat, AutoState State);
    private sealed record AutoEot(int Seat, int Turn, int EventCursor, AutoState State, int OwnHp, int OppHp);
    private sealed record AutoSiblingCand(AutoState EotState, AutoEvent[] DeltaEvents, double SearchQ, double VLogit,
        bool IsTerminal, double? TerminalOutcome,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherH = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherV63Static = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherV63Deep = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string PlanKey = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherV63Minimax = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherV63ReplyRaw = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherNeuralReply = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherV5Rollout = null);
    private sealed record AutoSiblingGroup(int Seat, int Turn, int RootEventCursor, AutoState RootState,
        AutoSiblingCand[] Candidates,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? GroupWeight = null);
    private sealed record AutoGame(int Seed, int Seat, string Primary, string Opponent, int Winner, int Turns,
        AutoOpening[] Turn0Samples, AutoEot[] EotSamples, AutoStep[] Steps, AutoEvent[] EventsSeat1, AutoEvent[] EventsSeat2,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] AutoSiblingGroup[] SiblingGroups = null,
        int TurnsSeat1 = 0, int TurnsSeat2 = 0, int MissedFreeDamageSeat1 = 0, int MissedFreeDamageSeat2 = 0);
    private sealed record AutoRolloutGame(int Seed, int Seat, int GroupId, string Primary, string Opponent, int Winner,
        int Turns, AutoOpening[] Turn0Samples, AutoEot[] EotSamples, AutoStep[] Steps, AutoEvent[] EventsSeat1, AutoEvent[] EventsSeat2,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] AutoSiblingGroup[] SiblingGroups = null,
        int TurnsSeat1 = 0, int TurnsSeat2 = 0, int MissedFreeDamageSeat1 = 0, int MissedFreeDamageSeat2 = 0);

    private sealed class AutoMatchTrace(int seed, ImportedDeck deck1, ImportedDeck deck2, BrainOptions brain,
        bool captureOpening, bool privileged, UniStoneEnsemble pbrs = null, bool trackMissedFreeDamage = true)
    {
        private readonly ImportedDeck[] decks = [null, deck1, deck2];
        private readonly AutoEventLog[] logs = [null, new(1), new(2)];
        private readonly OwnDeckLedger[] ledgers = new OwnDeckLedger[3];
        private readonly AutoStats[] previous = new AutoStats[3], turnStart = new AutoStats[3];
        private readonly int[] seenTurn = new int[3];
        private readonly Dictionary<int, int> handEntered = [];
        private readonly HashSet<int> mulliganKept = [];
        private readonly AutoEventLog.PendingEvent[] pending = new AutoEventLog.PendingEvent[3];
        private bool opened;
        private bool capturedStartOfGame;
        private (int ControllerId, string CardId)[] startOfGameTriggers = [];
        private int pendingEotSeat;
        private int pbrsIndex = -1;
        private (PlayerTask[] Options, double LogProb, double ValueProb, AutoSearchResult Search,
            AutoState State, AutoAction[] Actions)? policyStats;
        private AutoStoneGpuClient.TurnCache nnCache;
        private IReadOnlyList<KeyValuePair<BotAction, double>> candidates;

        public List<AutoStep> Steps { get; } = [];
        public List<AutoEot> EotSamples { get; } = [];
        private List<AutoSiblingGroup> siblingGroups;
        public IReadOnlyList<AutoSiblingGroup> SiblingGroups => siblingGroups is null ? Array.Empty<AutoSiblingGroup>() : siblingGroups;
        public int TurnsSeat1 { get; private set; }
        public int TurnsSeat2 { get; private set; }
        public int MissedFreeDamageSeat1 { get; private set; }
        public int MissedFreeDamageSeat2 { get; private set; }
        public void AddSiblingGroup(AutoSiblingGroup group) => (siblingGroups ??= []).Add(group);

        public void BeforeEndTurn(Game game, List<PlayerTask> tasks, PlayerTask task)
        {
            if (task.PlayerTaskType != PlayerTaskType.END_TURN) return;
            int seat = game.CurrentPlayer.PlayerId;
            if (seat == 1) TurnsSeat1++; else if (seat == 2) TurnsSeat2++;
            if (!trackMissedFreeDamage) return;
            if (game.CurrentPlayer.Opponent.SecretZone.Count != 0 ||
                !tasks.Any(candidate => candidate.PlayerTaskType is PlayerTaskType.HERO_ATTACK or PlayerTaskType.MINION_ATTACK or PlayerTaskType.HERO_POWER)) return;
            bool missed = false;
            foreach (var candidate in tasks)
            {
                if (candidate.PlayerTaskType is not (PlayerTaskType.HERO_ATTACK or PlayerTaskType.MINION_ATTACK or PlayerTaskType.HERO_POWER)) continue;
                try
                {
                    var after = game.CloneExact();
                    var cloneTask = after.CurrentPlayer.Options().FirstOrDefault(option =>
                        BotAction.From(option).Equals(BotAction.From(candidate)));
                    if (cloneTask == null) continue;
                    Apply(after, cloneTask);
                    if (IsStrictlyDominatingEnemyDamage(game, after, seat, cloneTask.PlayerTaskType,
                        game.CurrentPlayer.Opponent.SecretZone.Count > 0, out _)) { missed = true; break; }
                }
                catch (Exception error) when (error is not OutOfMemoryException) { }
            }
            if (!missed) return;
            if (seat == 1) MissedFreeDamageSeat1++; else if (seat == 2) MissedFreeDamageSeat2++;
        }
        public AutoOpening[] Openings { get; private set; } = [];
        public AutoEventLog Log(int seat) => logs[seat];
        public OwnDeckLedger Ledger(int seat) => ledgers[seat];
        public string DeckLabel(int seat) => decks[seat]?.Label;
        public BrainOptions Brain => brain;

        // Preserve the actor's visible timing information without copying the other seat's
        // private log, opening hand, observations or deck. Rebuild ledgers in the sampled game.
        public AutoMatchTrace ForFairRoot(Game game, int ownSeat)
        {
            var copy = ForTruncatedRollout(game, seed, ownSeat, logs[ownSeat], null, brain);
            copy.previous[ownSeat] = previous[ownSeat];
            copy.turnStart[ownSeat] = turnStart[ownSeat];
            copy.seenTurn[ownSeat] = seenTurn[ownSeat];
            foreach (var card in Seat(game, ownSeat).HandZone)
            {
                if (handEntered.TryGetValue(card.Id, out int turn)) copy.handEntered[card.Id] = turn;
                if (mulliganKept.Contains(card.Id)) copy.mulliganKept.Add(card.Id);
            }
            return copy;
        }

        public void StartFairDecks(Game sampled, int actor, IReadOnlyDictionary<string, int> own)
        {
            BeforeDecision(sampled);
            var player = Seat(sampled, actor);
            var enemy = player.Opponent;
            var opponent = enemy.DeckZone.GroupBy(c => c.Card.Id).ToDictionary(g => g.Key, g => g.Count());
            ledgers[actor] = ledgers[actor].AtFairRoot(sampled, player, own);
            ledgers[3 - actor] = ledgers[3 - actor].AtFairRoot(sampled, enemy, opponent);
        }

        public static AutoMatchTrace ForTruncatedRollout(Game branch, int seed, int ownSeat,
            AutoEventLog ownLog, AutoEventLog oppLog, BrainOptions brain)
        {
            var trace = new AutoMatchTrace(seed, null, null, brain, captureOpening: false, privileged: false)
            {
                opened = true, capturedStartOfGame = true
            };
            trace.logs[ownSeat] = ownLog.Clone();
            if (oppLog != null) trace.logs[3 - ownSeat] = oppLog.Clone();
            else trace.logs[3 - ownSeat].SeedHistory(ownLog.FromOtherSeat(), branch.Turn);
            return trace;
        }

        public static AutoMatchTrace ForFairTruncatedRollout(AutoMatchTrace source, Game branch, int seed, int ownSeat,
            AutoEventLog ownLog, AutoEventLog oppLog, IReadOnlyDictionary<string, int> knownDeck)
        {
            var deck = source.decks[ownSeat];
            var copy = new AutoMatchTrace(seed, ownSeat == 1 ? deck : null, ownSeat == 2 ? deck : null,
                source.Brain, captureOpening: false, privileged: false, trackMissedFreeDamage: false)
            {
                opened = true, capturedStartOfGame = true
            };
            copy.logs[ownSeat] = ownLog.Clone();
            if (oppLog != null) copy.logs[3 - ownSeat] = oppLog.Clone();
            else copy.logs[3 - ownSeat].SeedHistory(ownLog.FromOtherSeat(), branch.Turn);

            var own = Seat(branch, ownSeat);
            if (deck != null && own.DeckCards.All(card => string.IsNullOrEmpty(card.Id)))
            {
                own.DeckCards.Clear();
                own.DeckCards.AddRange(deck.Main);
            }
            // Re-anchor at the sampled endpoint. The original ledger can reference unprojected history.
            var ledger = OwnDeckLedger.Observe(branch, own, null).AtFairRoot(branch, own, knownDeck);
            if (source.ledgers[ownSeat] is { } observed)
            {
                // History projection can omit private packets previously observed by the owner.
                // Merge into the new snapshot only, keeping newer sampled observations authoritative.
                var definitions = new Dictionary<int, string>(RolloutLedgerDefinitions(ledger));
                foreach (var (id, name) in RolloutLedgerDefinitions(observed)) definitions.TryAdd(id, name);
                RolloutLedgerDefinitions(ledger) = definitions;
            }
            copy.ledgers[ownSeat] = ledger;
            source.previous.CopyTo(copy.previous, 0);
            source.turnStart.CopyTo(copy.turnStart, 0);
            source.seenTurn.CopyTo(copy.seenTurn, 0);
            foreach (var card in own.HandZone)
            {
                if (source.handEntered.TryGetValue(card.Id, out int turn)) copy.handEntered[card.Id] = turn;
                if (source.mulliganKept.Contains(card.Id)) copy.mulliganKept.Add(card.Id);
            }
            return copy;
        }

        [System.Runtime.CompilerServices.UnsafeAccessor(System.Runtime.CompilerServices.UnsafeAccessorKind.Field, Name = "definitions")]
        private static extern ref Dictionary<int, string> RolloutLedgerDefinitions(OwnDeckLedger ledger);

        public AutoMatchTrace ForkReplay()
        {
            var copy = new AutoMatchTrace(seed, decks[1], decks[2], brain, false, false)
            {
                opened = opened, capturedStartOfGame = capturedStartOfGame, startOfGameTriggers = startOfGameTriggers
            };
            for (int seat = 1; seat <= 2; seat++) copy.logs[seat] = logs[seat].Clone();
            ledgers.CopyTo(copy.ledgers, 0);
            previous.CopyTo(copy.previous, 0);
            turnStart.CopyTo(copy.turnStart, 0);
            seenTurn.CopyTo(copy.seenTurn, 0);
            foreach (var pair in handEntered) copy.handEntered.Add(pair.Key, pair.Value);
            copy.mulliganKept.UnionWith(mulliganKept);
            return copy;
        }

        public void BeforeDecision(Game game)
        {
            if (game.Step == Step.BEGIN_MULLIGAN)
            {
                if (!capturedStartOfGame)
                {
                    capturedStartOfGame = true;
                    startOfGameTriggers = game.IdEntityDic.Values
                        .Where(e => e is not Unknown && e[StartOfGameRules.Pending] == 1 &&
                            !string.IsNullOrEmpty(e.Card?.Id))
                        .OrderBy(e => e.Controller == game.FirstPlayer ? 0 : 1).ThenBy(e => e.Id)
                        .Select(e => (e.Controller.PlayerId, e.Card.Id)).ToArray();
                }
                return;
            }
            if (!opened)
                for (int i = 0; i < startOfGameTriggers.Length; i++)
                {
                    var (controllerId, cardId) = startOfGameTriggers[i];
                    logs[1].AddStartOfGame(controllerId, cardId, i);
                    logs[2].AddStartOfGame(controllerId, cardId, i);
                }
            int actor = game.CurrentPlayer.PlayerId;
            for (int seat = 1; seat <= 2; seat++)
            {
                logs[seat].StartTurn(game);
                var ctrl = Seat(game, seat);
                foreach (var card in ctrl.HandZone)
                {
                    handEntered.TryAdd(card.Id, opened ? game.Turn : 0);
                    if (!opened) mulliganKept.Add(card.Id);
                }
                // Update on every action boundary so future own samples include cards drawn and played between turns.
                ledgers[seat] = OwnDeckLedger.Observe(game, ctrl, ledgers[seat]);
            }
            if (seenTurn[actor] != game.Turn || !opened)
            {
                var current = AutoStats.Read(Seat(game, actor));
                previous[actor] = seenTurn[actor] == 0 ? current : turnStart[actor];
                turnStart[actor] = current;
                seenTurn[actor] = game.Turn;
            }
            if (opened) return;
            opened = true;
            if (captureOpening) Openings = [Opening(game, 1), Opening(game, 2)];
        }

        private AutoOpening Opening(Game game, int seat)
        {
            var ctrl = Seat(game, seat);
            var enemy = ctrl.Opponent;
            var hand = ctrl.HandZone.Where(c => c is not Unknown).Select(c => (c.Card.Id, c.Cost)).ToArray();
            var deck = ledgers[seat].Sample(game, ctrl, Salt(seed, seat, 0));
            var sample = MetaSearchEnsemble.BuildTurn0MetaSample(seat, decks[seat].Label, decks[3 - seat].Label,
                game.FirstPlayer != ctrl, ctrl.BaseClass, enemy.BaseClass, hand, deck, enemy.HandZone.Count, enemy.DeckZone.Count);
            return new AutoOpening(seat, AutoTurn0State(sample, ctrl.BaseClass, enemy.BaseClass, ctrl.Hero.Card.Id, enemy.Hero.Card.Id));
        }

        public FairFacts Facts(Game game, Controller ctrl)
        {
            int seat = ctrl.PlayerId;
            return new FairFacts(game, ctrl, ctrl.Opponent.SecretZone.Count(c => c.IsSecret),
                ledgers[seat].Sample(game, ctrl, Salt(seed, seat, game.Turn)), hideOpponentHand: true);
        }

        public double[] TemporalBase(Game game, Controller ctrl, string[] played) =>
            ComputeTemporalBase(game, ctrl, ctrl.Opponent, handEntered, mulliganKept, played, brain);

        public double[] Temporal(Game game, Controller ctrl, FairFacts facts, string[] played,
            double[] liveBase = null, AutoEventLog liveLog = null, AutoTemporalHistory? history = null)
        {
            var temporal = new double[12];
            Temporal(temporal, game, ctrl, facts, played, liveBase, liveLog, history);
            return temporal;
        }

        public void Temporal(Span<double> temporal, Game game, Controller ctrl, FairFacts facts, string[] played,
            double[] liveBase = null, AutoEventLog liveLog = null, AutoTemporalHistory? history = null)
        {
            var prior = seenTurn[ctrl.PlayerId] == 0 ? AutoStats.Read(ctrl) : previous[ctrl.PlayerId];
            if (liveBase == null)
                ComputeTemporalBase(temporal, game, ctrl, ctrl.Opponent, handEntered, mulliganKept, played, brain, history);
            else liveBase.AsSpan(0, 12).CopyTo(temporal);
            WithActionTemporal(temporal, facts, prior.OwnHp, prior.EnemyHp, prior.OwnAttack, prior.EnemyAttack);
            if (liveLog != null)
            {
                temporal[9] = liveLog.RecentPlayFrequency(game.Turn, false);
                temporal[10] = liveLog.RecentPlayFrequency(game.Turn, true);
            }
        }

        public void Candidates(IReadOnlyList<KeyValuePair<BotAction, double>> value) => candidates = value;
        public void PolicyStats(PlayerTask[] options, double logProb, double valueProb, AutoSearchResult search,
            AutoState state, AutoAction[] actions) => policyStats = (options, logProb, valueProb, search, state, actions);

        public AutoStoneGpuClient.TurnCache.Scope BeginTurnCache(IAutoStoneEvaluator model, int turn, int actor) =>
            model is AutoStoneGpuClient client ? (nnCache ??= new()).Enter(client, turn, actor) : default;

        public void BeforeTask(Game game, List<PlayerTask> legal, PlayerTask task, bool record)
        {
            if (game.Step == Step.BEGIN_MULLIGAN) return;
            for (int seat = 1; seat <= 2; seat++) pending[seat] = logs[seat].Before(game, task);
            if (record)
            {
                var ctrl = task.Controller;
                int actor = ctrl.PlayerId;
                var facts = policyStats?.State == null ? Facts(game, ctrl) : null;
                var options = policyStats?.Options ?? AutoFilterActions(legal, facts, ctrl.Choice != null);
                int chosen = Array.IndexOf(options, task);
                if (chosen < 0)
                {
                    var move = BotAction.From(task);
                    chosen = Array.FindIndex(options, candidate => move.Equals(BotAction.From(candidate)));
                    if (chosen < 0)
                    {
                        chosen = options.Length;
                        options = [.. options, task];
                    }
                }
                var state = policyStats?.State;
                var actions = policyStats?.Actions;
                // A fallback can append a task that wasn't in the evaluated action set.
                if (state == null || !ReferenceEquals(options, policyStats?.Options))
                {
                    facts ??= Facts(game, ctrl);
                    var played = AutoPublicPlays(game, ctrl);
                    state = EncodeAutoState(game, ctrl, facts, played, Temporal(game, ctrl, facts, played),
                        logs[actor].TurnStep, out var pointers);
                    actions = Array.ConvertAll(options, t => DescribeAutoAction(t, pointers));
                }
                var stats = AutoStats.Read(ctrl);
                var soft = AutoSoftProbs(options, candidates, chosen);
                Steps.Add(new AutoStep(actor, game.Turn, logs[actor].Count, state, actions, chosen, soft, AutoJsonHp(stats.OwnHp),
                    AutoJsonHp(stats.EnemyHp), privileged ? ctrl.Opponent.HandZone.Select(AutoCardId).ToArray() : null,
                    privileged ? AutoCounts(ctrl.Opponent.DeckZone.Select(AutoCardId)) : null,
                    policyStats?.LogProb, policyStats?.ValueProb, SearchQ: policyStats?.Search?.Q,
                    SearchVisits: policyStats?.Search?.Visits, RootValueLogit: policyStats?.Search?.RootValue));
                if (task.PlayerTaskType == PlayerTaskType.END_TURN)
                {
                    pendingEotSeat = actor;
                    if (pbrs != null) pbrsIndex = Steps.Count - 1;
                }
            }
            candidates = null;
            policyStats = null;
        }

        public void AfterTask(Game game)
        {
            for (int seat = 1; seat <= 2; seat++)
            {
                logs[seat].After(game, pending[seat]);
                if (seat == pendingEotSeat && game.State != State.COMPLETE)
                {
                    var ending = Seat(game, seat);
                    var eotFacts = Facts(game, ending);
                    var played = AutoPublicPlays(game, ending);
                    var state = EncodeAutoState(game, ending, eotFacts, played, Temporal(game, ending, eotFacts, played),
                        logs[seat].TurnStep, out _);
                    var stats = AutoStats.Read(ending);
                    EotSamples.Add(new AutoEot(seat, game.Turn, logs[seat].Count, state, AutoJsonHp(stats.OwnHp), AutoJsonHp(stats.EnemyHp)));
                }
                pending[seat] = default;
            }
            pendingEotSeat = 0;
            if (pbrsIndex < 0) return;
            var step = Steps[pbrsIndex];
            var ctrl = Seat(game, step.Seat);
            var facts = Facts(game, ctrl);
            double value = pbrs.FastPredict(facts.Own, facts.Opponent, facts.Turn, facts.OwnDeckKnowledge, facts.Own.Hand,
                AutoPublicPlays(game, ctrl));
            Steps[pbrsIndex] = step with { PbrsEotValue = value };
            pbrsIndex = -1;
        }
    }

    private static double[] AutoSoftProbs(PlayerTask[] legal, IReadOnlyList<KeyValuePair<BotAction, double>> candidates,
        int chosenIdx)
    {
        if (candidates is not { Count: > 0 }) return null;
        var scores = new Dictionary<BotAction, double>();
        foreach (var (action, score) in candidates)
            if (action != null && double.IsFinite(score) && score > scores.GetValueOrDefault(action, double.NegativeInfinity))
                scores[action] = score;
        var logits = Array.ConvertAll(legal, task => scores.GetValueOrDefault(BotAction.From(task), double.NegativeInfinity));
        double max = logits.Max();
        if (!double.IsFinite(max)) return null;
        var weights = Array.ConvertAll(logits, score => Math.Exp((score - max) / 25.0));
        if (Array.IndexOf(weights, weights.Max()) != chosenIdx) return null;
        double total = weights.Sum();
        for (int i = 0; i < weights.Length; i++) weights[i] /= total;
        return weights;
    }

    internal static double BlendReplyProbs(IReadOnlyList<double> probs, double beta)
    {
        if (probs.Count == 1) return probs[0];
        return (1 - beta) * probs.Average() + beta * probs.Min();
    }

    private const string DefaultV63UniStone =
        "runs/v63-unistone-g4/unistone-s0.json|runs/v63-unistone-g4/unistone-s1.json|runs/v63-unistone-g4/unistone-s2.json";

    private readonly record struct AutoSearchOptions(int RolloutK, double RolloutTemp, int ReplyTop, int ReplyWorlds,
        string SearchMode, int GumbelM, double? GumbelScale, double GumbelCVisit, double GumbelCScale, bool PlanReuse, int LethalK,
        string QAgg = "max", string ReplyMode = "neural", int ReplyNodes = 48, double ReplyBeta = 0.25,
        double ReplyBlend = 1.0, bool ReplyUpdateQ = false, string ReplyGate = "always",
        string QNorm = "none", double QNormEps = 0.01, string EotEval = "neural",
        string V63UniStone = DefaultV63UniStone, double V63HMix = 0.35, double V63NnScale = 55.0, double V63TfBlend = 0.85,
        double EotHLambda = 0.0, string SiblingLog = "off", string SiblingTeacher = "none", double DeltaVBeta = 0.0,
        int TruncPlies = 2, int TruncWorlds = 8, int TruncRolloutK = 1, double TruncTemp = 0.0,
        int TruncLethalK = 0, string TruncOpp = "self", string TruncOppBudget = "trunc_fast", double TruncMargin = 0.0,
        bool TwoLayer = false, bool RootDedupePos = false, bool AntiOptimism = false, bool IntentSearch = false,
        bool PlanEval = false, bool ThreatEval = false, bool DefenseFallback = false, string DeckPlans = "",
        string ExplainLog = "", double PlanScale = 0.40,
        bool ExactLethal = false, bool TrailingHp = false, bool BlunderGuards = false,
        string ClockMode = "off", double ClockLambda = 0, bool ClockDisableDeckSetup = false,
        int BeamW = 8, int BeamBoostW = 12, int BeamBranch = 4, int BeamTopK = 8, int EvWorlds = 12,
        int EvRerankTop = 0, bool EvRerankRollout = false, string EvPick = "argmax", double EvPickTemp = 0.02,
        bool EndTurnCompletion = false, int ChoiceCoverMax = 4, double EvPriorLambda = 0.0, string EvDiagLog = "",
        bool DeterministicSearch = false, bool PassiveCapture = false, bool SlimWire = false, bool ProfilePhases = false,
        bool NnDedup = false, string ShardFormat = "jsonl", string SampleTurn = "first", bool TrackMissedFreeDamage = true,
        int EvMaxPerRoot = 0, bool EvKeepPolicyTop = false, bool EvFreshWorlds = false)
    {
        public bool AnalyzeIntent => AntiOptimism || IntentSearch || PlanEval || ThreatEval || DefenseFallback || BlunderGuards ||
            !string.IsNullOrEmpty(ExplainLog);
        public bool UseClock => ClockMode != "off";
        public bool UseBeamEv => SearchMode == "beam_ev";
        public bool UseBatchedEvReply => ReplyMode is "ev_reply_crn" or "ev_reply_own_sot";

        public void RequireClockHead(IAutoStoneEvaluator model)
        {
            if (!UseClock) return;
            if (EotEval != "delta") throw new ArgumentException("Active clock_mode requires eot_eval=delta.");
            if (!model.HasClockHead) throw new InvalidOperationException("Active clock_mode requires a model with a clock head.");
        }
    }

    private sealed class AutoV63Context
    {
        public UniStoneEnsemble UniEns { get; }
        public (
            Func<FairPlayer, FairPlayer, int, IReadOnlyDictionary<string, int>, IReadOnlyList<FairCard>, IReadOnlyList<string>, double, bool, double> SearchHook,
            Func<FairBotState, FairFacts, DeckPlanEvaluator, string[], BrainOptions, double> ReplyHook
        ) Hooks { get; }
        public Budget Budget { get; }
        public BrainOptions Brain { get; }
        public double TfBlend { get; }

        public static AutoV63Context Create(AutoSearchOptions search, BrainOptions brain)
        {
            if (search.UseBeamEv) return null;
            if (search.EotEval is ("neural" or "neural_h" or "delta") && search.ReplyMode != "v63_minimax"
                && search.SiblingTeacher is ("none" or "h" or "neural_reply")) return null;
            return new AutoV63Context(search, brain);
        }

        internal AutoV63Context(AutoSearchOptions search, BrainOptions brain, UniStoneEnsemble ensemble = null)
        {
            UniEns = ensemble ?? UniStoneEnsemble.Load(AutoModelPaths(search.V63UniStone));
            Hooks = UniEns.CreateHooks(search.V63HMix, search.V63NnScale, "minimax");
            Budget = ResolveSearchBudget("fast", brain);
            Brain = brain;
            TfBlend = search.V63TfBlend;
        }
    }

    private sealed record AutoEndpoint(FairBotState State, AutoEventLog Log, int FirstAction,
        FairBotState BeforeEnd, AutoEventLog ReplyLog);

    private sealed partial class AutoStoneSeatPolicy(IAutoStoneEvaluator model, int seed, int actor, ImportedDeck deck,
        double temperature, int lethalMs, AutoSearchOptions search, AutoMatchTrace trace, int group, int mullDraws,
        AutoV63Context v63 = null, IReadOnlyDictionary<string, int> explicitOwnDeck = null,
        string[] liveOppPlayed = null, double[] liveTemporal = null, AutoTruncOppContext truncOpp = null,
        bool sampledHand = false)
    {
        private readonly Random random = new(Salt(seed, actor, unchecked(707 + group * 1009)));
        private readonly GoldenPilot v63Pilot = v63 != null && deck != null ? BuildCleanGolden(deck, v63.Brain, v63.Budget) : null;
        public long DecisionTicks { get; private set; }
        public long MaxDecisionTicks { get; private set; }
        public long MaxTurnTicks { get; private set; }
        public int TimedTurns { get; private set; }
        private int timedTurn = -1;
        private long turnTicks;
        public int DecisionCount { get; private set; }
        public int LethalHits { get; private set; }
        public int MaxDistinctSearchRoots { get; private set; }

        public PlayerTask Choose(Game game, List<PlayerTask> legal, bool recordPolicy,
            Action<AutoTurnCandidate> collect = null, Action<double, int> observeSelection = null)
        {
            LastRerank = null;
            var ctrl = legal[0].Controller;
            using var turnCache = search.NnDedup ? trace.BeginTurnCache(model, game.Turn, ctrl.PlayerId) : default;
            if (game.Step == Step.BEGIN_MULLIGAN)
            {
                if (legal.Count == 1) return legal[0];
                var offered = ctrl.Choice.Choices.Select(id =>
                {
                    var card = game.IdEntityDic[id].Card;
                    return new MulliganCard(id, card.Id, card.Cost);
                }).ToArray();
                var keep = model.ChooseMulligan(offered, game.FirstPlayer != ctrl, deck.Main.Select(c => c.Id).ToArray(),
                    ctrl.BaseClass, ctrl.Opponent.BaseClass, unchecked(seed * 131 + actor),
                    drawsPerMask: mullDraws).Order().ToArray();
                return legal.OfType<ChooseTask>().Single(task => task.Choices.SequenceEqual(keep));
            }

            long started = Stopwatch.GetTimestamp();
            DecisionCount++;
            try
            {
                var facts = trace.Facts(game, ctrl);
                var tasks = AutoFilterActions(legal, facts, ctrl.Choice != null);
                if ((collect == null || search.PassiveCapture) && TryReusePlan(game, ctrl, tasks, recordPolicy) is { } cached)
                    return cached;
                if (tasks.Length == 1 && !ActivePolicyRecording(recordPolicy)) return tasks[0];
                bool lethalPlausible = tasks.Length > 1 && (lethalMs > 0 || search.UseBeamEv ||
                    search.RolloutK > 1 && search.SearchMode == "gumbel")
                    && LethalBound.Plausible(facts);
                int chosen = -1;
                if (lethalMs > 0 && lethalPlausible)
                {
                    chosen = V7Lethal(game, actor, tasks, lethalMs, search.DeterministicSearch);
                    if (chosen < 0 && search.ExactLethal) chosen = TryExactFairLethal(game, tasks, recordPolicy);
                }
                if (chosen >= 0)
                {
                    LethalHits++;
                    if (!ActivePolicyRecording(recordPolicy)) return tasks[chosen];
                }
                var (value, logits) = EvaluateRoot(game, ctrl, facts, tasks, out var rootSample, out var rootActions);
                bool searched = false;
                double? legacyQ = null;
                AutoSearchResult searchResult = null;
                if (chosen < 0 && tasks.Length > 1 && (search.UseBeamEv || search.RolloutK > 1))
                {
                    if (search.UseBeamEv)
                    {
                        searchResult = ChooseBeamEvSearch(game, tasks, value, logits, lethalPlausible, recordPolicy,
                            collect: collect, rootSample: rootSample);
                        chosen = searchResult.Chosen;
                    }
                    else if (search.SearchMode == "gumbel")
                    {
                        searchResult = ChooseGumbelSearch(game, tasks, value, logits, lethalPlausible, recordPolicy,
                            collect: collect, rootSample: rootSample);
                        chosen = searchResult.Chosen;
                    }
                    else chosen = ChooseSearch(game, tasks, logits, out _, value,
                        observeQ: observeSelection == null ? null : q => legacyQ = q);
                    searched = chosen >= 0;
                }
                if (chosen < 0) chosen = V7Select(logits, temperature, random);
                observeSelection?.Invoke(searchResult != null && double.IsFinite(searchResult.BestQ[chosen])
                    ? searchResult.BestQ[chosen] : legacyQ ?? value, searchResult?.Visits[chosen] ?? 0);
                if (recordPolicy)
                {
                    // PPO probabilities describe the root distribution only for direct sampling.
                    double logProb = searched || temperature <= 0 ? 0 : AutoLogProb(logits, chosen, temperature);
                    bool reuse = search.NnDedup && explicitOwnDeck == null && liveOppPlayed == null &&
                        liveTemporal == null && !sampledHand && ctrl.PlayerId == actor;
                    trace.PolicyStats(tasks, logProb, 1 / (1 + Math.Exp(-value)), searchResult,
                        reuse ? rootSample : null, reuse ? rootActions : null);
                }
                return tasks[chosen];
            }
            finally
            {
                long ticks = Stopwatch.GetTimestamp() - started;
                DecisionTicks += ticks;
                MaxDecisionTicks = Math.Max(MaxDecisionTicks, ticks);
                if (timedTurn != game.Turn)
                {
                    timedTurn = game.Turn;
                    TimedTurns++;
                    turnTicks = 0;
                }
                turnTicks += ticks;
                MaxTurnTicks = Math.Max(MaxTurnTicks, turnTicks);
            }
        }

        private int TryExactFairLethal(Game game, PlayerTask[] tasks, bool recordPolicy)
        {
            int chosen = TryExactFairLethal(game, tasks, lethalMs, out var state, out var moves, restrictRoot: false);
            if (chosen < 0 || !search.PlanReuse || ActivePolicyRecording(recordPolicy) || moves.Length <= 1) return chosen;
            try
            {
                var keys = new string[moves.Length];
                for (int i = 0; i < moves.Length; i++)
                {
                    if (!state.CanExpand) return chosen;
                    var before = state;
                    var move = moves[i];
                    state = TryV7Simulation(() => before.Apply(move));
                    if (state == null) return chosen;
                    keys[i] = StrictPlanKey(state.FingerprintGame, actor);
                }
                cachedPlan = new TurnPlan(game.Turn, moves, keys);
            }
            catch (Exception error) when (error is not OutOfMemoryException) { }
            return chosen;
        }

        internal int TryExactFairLethal(Game game, PlayerTask[] tasks, int timeBudgetMs,
            out FairBotState lethalRoot, out BotAction[] lethalLine, bool restrictRoot = true)
        {
            lethalRoot = null;
            lethalLine = null;
            try
            {
                var own = Seat(game, actor);
                if (own.Choice != null || own.Opponent.Hero[GameTag.IMMUNE] != 0) return -1;

                var fairRoot = TryV7Simulation(() => FairBotState.Create(game, actor, Salt(seed, actor, game.Turn),
                    DeckStyle.Control, new FairOptions { TrackOwnDeck = true, Observations = trace.Ledger(actor),
                        RemoveOpponentSecrets = false, MaterializeOwnDeckTriggers = true, ExplicitOwnDeck = explicitOwnDeck,
                        ShowOwnCarriedCards = true, ShowPublicCaptures = true }));
                if (fairRoot?.CanExpand != true) return -1;
                long started = search.DeterministicSearch ? 0 : Stopwatch.GetTimestamp();
                // Live action filtering may keep only one placement. Verify that exact placement.
                BotAction[] roots = null;
                if (restrictRoot)
                {
                    var available = tasks.Select(BotAction.From).ToHashSet();
                    roots = LethalJob.OrderedActions(fairRoot).Where(available.Contains).ToArray();
                }
                var job = new LethalJob(fairRoot, 800, null, roots);
                while (!job.IsDone && (search.DeterministicSearch ||
                    Stopwatch.GetElapsedTime(started).TotalMilliseconds < timeBudgetMs)) job.StepNode();
                var result = job.Result;
                if (result.Outcome != LethalOutcome.Found || result.Line.Count == 0) return -1;
                int chosen = Array.FindIndex(tasks, task => result.Line[0].Equals(BotAction.From(task)));
                if (chosen < 0) return -1;
                lethalLine = result.Line.ToArray();
                lethalRoot = fairRoot;
                return chosen;
            }
            catch (Exception error) when (error is not OutOfMemoryException) { }
            return -1;
        }

        public (float ValueLogit, float[] PolicyLogits) EvaluateRoot(Game game, Controller ctrl, FairFacts facts, PlayerTask[] tasks)
            => EvaluateRoot(game, ctrl, facts, tasks, out _);

        public (float ValueLogit, float[] PolicyLogits) EvaluateRoot(Game game, Controller ctrl, FairFacts facts,
            PlayerTask[] tasks, out AutoState state) => EvaluateRoot(game, ctrl, facts, tasks, out state, out _);

        public (float ValueLogit, float[] PolicyLogits) EvaluateRoot(Game game, Controller ctrl, FairFacts facts,
            PlayerTask[] tasks, out AutoState state, out AutoAction[] actions)
        {
            var (history, hidden) = ReadableAutoHistory(game, ctrl);
            var played = WithLivePlays(CollectOpponentPlays(history, ctrl, hidden), ctrl.PlayerId == actor ? liveOppPlayed : null);
            (AutoHistoryProgress Own, AutoHistoryProgress Enemy) progress = default;
            ReadHistoryProgress(history, ctrl, hidden, 0, ref progress.Own, ref progress.Enemy);
            var log = trace.Log(actor);
            state = EncodeAutoState(game, ctrl, facts, played, liveTemporal ?? trace.Temporal(game, ctrl, facts, played),
                log.TurnStep, out var pointers, explicitOwnDeck == null ? null :
                    explicitOwnDeck.OrderBy(p => p.Key, StringComparer.Ordinal).Select(p => new CountAtom(p.Key, p.Value)).ToArray(),
                historyProgress: progress, sampledHand: sampledHand);
            actions = Array.ConvertAll(tasks, t => DescribeAutoAction(t, pointers));
            return model.EvaluateStep(state, log.ForInference(model), actions);
        }

        public int ChooseSearch(Game game, PlayerTask[] legal, float[] rootLogits, out bool won, float? rootValue = null,
            Action<double> observeQ = null)
        {
            won = false;
            int turnSeed = Salt(seed, actor, game.Turn);
            var root = TryV7Simulation(() => FairBotState.Create(game, actor, turnSeed, DeckStyle.Control,
                new FairOptions { TrackOwnDeck = true, Observations = trace.Ledger(actor), RemoveOpponentSecrets = true,
                    MaterializeOwnDeckTriggers = true, ExplicitOwnDeck = explicitOwnDeck,
                    ShowOwnCarriedCards = true, ShowPublicCaptures = true }));
            if (root == null || !root.CanExpand) return -1;
            bool neuralEot = search.EotEval is "neural" or "neural_h";
            var v63Turn = neuralEot ? null : CreateV63Turn(game, root);
            var moves = Array.ConvertAll(legal, BotAction.From);
            var sortedRoot = Enumerable.Range(0, legal.Length).OrderByDescending(i => rootLogits[i]).ToArray();
            int distinctRoot = Math.Min(legal.Length, Math.Max(2, search.RolloutK / 2 + search.RolloutK % 2));
            int coveredRoots = 0;
            var unique = new Dictionary<AutoEndpointKey, AutoEndpoint>();
            // One fair world, one fixed policy. Repeated first actions share a
            // frozen transition, never the mutable log or continuation state.
            var prefixes = FairBotState.FastPath ? new FairBotState[legal.Length] : null;
            using var taskPool = FairBotState.FastPath ? SearchTaskPool.Rent() : null;
            using TurnEvalScope? evalScope = FairBotState.FastPath ? CacheTurnEvaluation(root) : null;
            var rootLog = trace.Log(actor);
            bool runReply = CanRunReply(game, legal, rootValue);
            bool v63Reply = search.ReplyMode == "v63_minimax";
            var replyRoot = runReply && !v63Reply ? trace.Log(3 - actor).CloneForSampledReply(rootLog) : null;
            for (int k = 0; k < search.RolloutK; k++)
            {
                double temp = k == 0 ? 0 : search.RolloutTemp;
                var state = root;
                var log = rootLog.Clone();
                var replyLog = replyRoot?.Clone();
                int first = k < distinctRoot ? sortedRoot[k] : V7Select(rootLogits, temp, random);
                for (int step = 0; step < 16; step++)
                {
                    PlayerTask task;
                    BotAction move;
                    if (step == 0)
                    {
                        task = legal[first];
                        move = moves[first];
                    }
                    else
                    {
                        var tasks = AutoSearchTasks(state, taskPool);
                        if (tasks.Length == 0) break;
                        int index = tasks.Length == 1 ? 0 : PickSimulation(state, log, tasks, temp);
                        task = tasks[index];
                        move = BotAction.From(task);
                    }
                    var before = state.FingerprintGame;
                    var actionEvent = log.Before(before, task);
                    var replyEvent = replyLog?.Before(before, task);
                    bool consume = prefixes != null && step > 1 && move.Type != PlayerTaskType.END_TURN;
                    var next = step == 0 ? prefixes?[first] : null;
                    try { next ??= consume ? state.ApplyConsumable(move, legal: true) : state.Apply(move); }
                    catch (Exception error) when (error is not OutOfMemoryException) { break; }
                    if (next == null) break;
                    if (step == 0 && prefixes != null) prefixes[first] = next;
                    if (step == 0 && k < distinctRoot)
                        MaxDistinctSearchRoots = Math.Max(MaxDistinctSearchRoots, ++coveredRoots);
                    log.After(next.FingerprintGame, actionEvent);
                    if (next.OwnPlayState == PlayState.WON)
                    {
                        won = true;
                        return first;
                    }
                    if (move.Type == PlayerTaskType.END_TURN || next.IsTerminal || next.CurrentPlayerId != actor)
                    {
                        // Keep the pre-pass world for sampling the reply before its turn-start draw.
                        if (move.Type != PlayerTaskType.END_TURN)
                            replyLog?.After(next.FingerprintGame, replyEvent);
                        var beforeEnd = move.Type == PlayerTaskType.END_TURN ? state : null;
                        var endpoint = new AutoEndpoint(next, log, first, beforeEnd, replyLog);
                        var key = FairBotState.FastPath && search.EotEval == "neural"
                            ? FastV7EotKey(next, cards: turnEvalCache?.EndpointCards)
                            : new AutoEndpointKey(search.EotEval == "neural" ? V7EotKey(next) : V63EotKey(next, beforeEnd));
                        unique.TryAdd(key, endpoint);
                        break;
                    }
                    replyLog?.After(next.FingerprintGame, replyEvent);
                    state = next;
                }
            }
            if (unique.Count == 0) return -1;
            var endpoints = unique.Values.ToArray();
            float[] eotVLogits = null;
            double[] scores;
            if (neuralEot)
            {
                eotVLogits = model.EvaluateValues(Array.ConvertAll(endpoints, e => SimulationSample(e.State, e.Log, out _, needPointers: false)),
                    Array.ConvertAll(endpoints, e => e.Log.Recent()));
                scores = endpoints.Select((e, i) => e.State.IsTerminal ? V7TerminalScore(e.State, 1_000_000)
                    : search.EotEval == "neural_h" ? NeuralHScore(e.State, e.BeforeEnd, eotVLogits[i]) : (double)eotVLogits[i]).ToArray();
            }
            else
                scores = Array.ConvertAll(endpoints, e => (double)ScoreV63StaticLeaf(e.State, e.BeforeEnd, v63Turn));
            var ranked = Enumerable.Range(0, endpoints.Length).OrderByDescending(i => scores[i]);
            if (!runReply) return Select(ranked.First());
            var top = ranked.Take(search.ReplyTop).ToArray();
            if (search.ReplyMode == "neural_delta")
            {
                var (finalScores, _) = EvaluateNeuralReplyDeltas(
                    Array.ConvertAll(top, i => endpoints[i]), Array.ConvertAll(top, i => scores[i]),
                    Array.ConvertAll(top, i => eotVLogits?[i]), turnSeed, search.ReplyNodes, search.ReplyWorlds,
                    search.ReplyBlend, search.ReplyBeta);
                int bestIdx = Enumerable.Range(0, top.Length).MaxBy(i => finalScores[i]);
                return Select(top[bestIdx], finalScores[bestIdx]);
            }
            if (v63Reply)
            {
                if (top.Length == 1) return Select(top[0]);
                var finalScores = EvaluateV63MinimaxReplies(game, root, top.Select(i => endpoints[i]).ToArray(),
                    top.Select(i => ScoreToProb(scores[i])).ToArray(), turnSeed, v63Turn);
                int bestIdx = Enumerable.Range(0, top.Length).MaxBy(i => finalScores[i]);
                return Select(top[bestIdx], finalScores[bestIdx]);
            }
            if (search.ReplyMode == "beam")
            {
                var finalProbs = EvaluateBeamReplies(top.Select(i => endpoints[i]).ToArray(),
                    top.Select(i => ScoreToProb(scores[i])).ToArray(), turnSeed);
                int bestIdx = Enumerable.Range(0, top.Length).MaxBy(i => finalProbs[i]);
                return Select(top[bestIdx], ProbToLogit(finalProbs[bestIdx]));
            }
            foreach (int i in top) scores[i] = ReplyScore(endpoints[i], scores[i], turnSeed);
            return Select(top.MaxBy(i => scores[i]));

            int Select(int index, double? q = null)
            {
                observeQ?.Invoke(q ?? scores[index]);
                return endpoints[index].FirstAction;
            }
        }

        private string[] PolicyPublicPlays(Game game, Controller ctrl)
        {
            var simulated = AutoPublicPlays(game, ctrl);
            return WithLivePlays(simulated, ctrl.PlayerId == actor ? liveOppPlayed : null);
        }

        private AutoState SimulationSample(FairBotState state, AutoEventLog log, out Dictionary<int, int> pointers,
            bool reply = false, bool needPointers = true, Dictionary<int, int> pointerBuffer = null, bool transient = false)
        {
            using var timing = SearchPhaseTiming.Measure(SearchPhaseTiming.Phase.SimulationSample);
            var game = state.FingerprintGame;
            var facts = state.Facts;
            var ctrl = Seat(game, facts.Own.PlayerId);
            string[] played = null;
            CountAtom[] playedAtoms = null;
            AutoTemporalHistory? temporalHistory = null;
            (AutoHistoryProgress Own, AutoHistoryProgress Enemy) progress = default;
            if (turnEvalCache == null || !turnEvalCache.TryRead(game, ctrl, out played, out playedAtoms, out temporalHistory, out progress))
            {
                var (history, hidden) = ReadableAutoHistory(game, ctrl);
                played = WithLivePlays(CollectOpponentPlays(history, ctrl, hidden), ctrl.PlayerId == actor ? liveOppPlayed : null);
                ReadHistoryProgress(history, ctrl, hidden, 0, ref progress.Own, ref progress.Enemy);
            }
            else played ??= PolicyPublicPlays(game, ctrl);
            var deckCounts = reply ? AutoCounts(ctrl.DeckZone.Select(AutoCardId))
                : turnEvalCache?.OwnDeckAtoms(facts.OwnDeckKnowledge, state.OwnDeckKnowledgeIsSorted) ??
                  EncodeOwnDeck(facts.OwnDeckKnowledge, state.OwnDeckKnowledgeIsSorted);
            Span<double> temporal = stackalloc double[12];
            if (ctrl.PlayerId == actor && liveTemporal is { Length: >= 12 })
                trace.Temporal(temporal, game, ctrl, facts, played, liveTemporal, log);
            else trace.Temporal(temporal, game, ctrl, facts, played, history: temporalHistory);
            var sample = EncodeAutoState(game, ctrl, facts, played, temporal,
                log.TurnStep, out pointers, deckCounts, playedAtoms, progress, needPointers, turnEvalCache, pointerBuffer,
                sampledHand, transient);
            fastPathAudit?.Sample(sample);
            return sample;
        }

        [ThreadStatic] private static Dictionary<int, int> policyPointerScratch;

        private PolicyInput SampleSimulationPolicy(FairBotState state, AutoEventLog log, PlayerTask[] tasks,
            bool reply = false, bool transient = false)
        {
            var buffer = policyPointerScratch ?? new Dictionary<int, int>(24);
            policyPointerScratch = null;
            try
            {
                var sample = SimulationSample(state, log, out var pointers, reply, pointerBuffer: buffer, transient: transient);
                var events = log.ForInference(model);
                var actions = transient ? EvalBuffers<AutoAction>.Rent(tasks.Length) : new AutoAction[tasks.Length];
                for (int i = 0; i < tasks.Length; i++) actions[i] = DescribeAutoAction(tasks[i], pointers);
                return new PolicyInput(sample, events, actions);
            }
            finally
            {
                buffer.Clear();
                policyPointerScratch = buffer;
            }
        }

        private int PickSimulation(FairBotState state, AutoEventLog log, PlayerTask[] tasks, double temp, bool reply = false)
        {
            bool transient = FairBotState.FastPath && model is AutoStoneGpuClient;
            var input = SampleSimulationPolicy(state, log, tasks, reply, transient);
            try
            {
                var (_, logits) = model.EvaluateStep(input.State, input.Events, input.Actions);
                return V7Select(logits, temp, random);
            }
            finally
            {
                if (transient)
                {
                    ReturnTransientState(input.State);
                    EvalBuffers<AutoAction>.Return(input.Actions);
                }
            }
        }

        private double ReplyScore(AutoEndpoint endpoint, double value, int turnSeed)
        {
            if (endpoint.State.IsTerminal) return V7TerminalScore(endpoint.State, 1_000_000);
            double baseProb = ScoreToProb(value);
            var probs = new double[search.ReplyWorlds];
            for (int world = 0; world < search.ReplyWorlds; world++)
            {
                var log = endpoint.ReplyLog.Clone();
                var ended = SampleReplyEnd(endpoint, log, turnSeed, world);
                if (ended == null) probs[world] = baseProb;
                else if (ended.IsTerminal) probs[world] = ScoreToProb(V7TerminalScore(ended, 1_000_000));
                else
                {
                    var reply = TryV7Simulation(() => ended.ForReply(keepDeckOrder: true));
                    probs[world] = reply == null ? baseProb : ScoreToProb(PlayReply(reply, log));
                }
            }
            return ProbToLogit(BlendWithEndOfTurn(baseProb, probs));
        }

        private FairBotState SampleReplyEnd(AutoEndpoint endpoint, AutoEventLog log, int turnSeed, int world)
        {
            int replySeat = 3 - actor;
            return TryV7Simulation(() =>
            {
                var sampled = (endpoint.BeforeEnd ?? endpoint.State).WithArtificialSeed(world + 1);
                var game = sampled.FingerprintGame;
                MaterializeFair(game, Seat(game, replySeat), new Random(Salt(turnSeed, replySeat, world)));
                if (endpoint.BeforeEnd == null) return sampled;
                var pass = EndTurnTask.Any(Seat(game, actor));
                var actionEvent = log.Before(game, pass);
                var next = sampled.ForReplyEndTurn();
                log.After(next.FingerprintGame, actionEvent);
                return next;
            });
        }

        private double BlendWithEndOfTurn(double baseProb, IReadOnlyList<double> worldProbs) =>
            (1 - search.ReplyBlend) * baseProb + search.ReplyBlend * BlendReplyProbs(worldProbs, search.ReplyBeta);

        private static TurnLine FindBeamReply(FairBotState reply, int nodes)
        {
            var beam = new TurnBeam(reply, s => s.Evaluate(), nodes, ReplyModel.BeamWidth, true);
            while (!beam.IsDone) beam.StepNode();
            return beam.Leaves.Where(n => !double.IsNegativeInfinity(n.Value))
                .OrderByDescending(n => n.Value).ThenBy(n => n.Key, StringComparer.Ordinal).FirstOrDefault();
        }

        private (double[] FinalScores, double[] ReplyDeltas) EvaluateNeuralReplyDeltas(
            IReadOnlyList<AutoEndpoint> endpoints, IReadOnlyList<double> baseScores, IReadOnlyList<float?> eotVLogits,
            int turnSeed, int replyNodes, int replyWorlds, double replyBlend, double replyBeta)
        {
            const double limit = 6;
            var baselines = new double[endpoints.Count];
            var missing = Enumerable.Range(0, endpoints.Count)
                .Where(i => !endpoints[i].State.IsTerminal && !eotVLogits[i].HasValue).ToArray();
            for (int i = 0; i < endpoints.Count; i++)
                if (eotVLogits[i] is float logit) baselines[i] = Math.Clamp((double)logit, -limit, limit);
            if (missing.Length > 0)
            {
                var values = model.EvaluateValues(
                    Array.ConvertAll(missing, i => SimulationSample(endpoints[i].State, endpoints[i].Log, out _, needPointers: false)),
                    Array.ConvertAll(missing, i => endpoints[i].Log.Recent()));
                for (int i = 0; i < missing.Length; i++)
                    baselines[missing[i]] = Math.Clamp((double)values[i], -limit, limit);
            }

            var finalScores = new double[endpoints.Count];
            var replyDeltas = new double[endpoints.Count];
            var worldValues = new double[endpoints.Count][];
            var pending = new List<(int Endpoint, int World, AutoState State, AutoEvent[] Events)>();
            for (int i = 0; i < endpoints.Count; i++)
            {
                var endpoint = endpoints[i];
                if (endpoint.State.IsTerminal)
                {
                    finalScores[i] = V7TerminalScore(endpoint.State, 1_000_000);
                    continue;
                }

                var values = worldValues[i] = new double[replyWorlds];
                Array.Fill(values, baselines[i]);
                for (int world = 0; world < replyWorlds; world++)
                {
                    var log = endpoint.ReplyLog.Clone();
                    var ended = SampleReplyEnd(endpoint, log, turnSeed, world);
                    if (ended == null) continue;
                    if (ended.IsTerminal)
                    {
                        values[world] = V7TerminalScore(ended, (float)limit);
                        continue;
                    }

                    var reply = TryV7Simulation(() => ended.ForReply(keepDeckOrder: true));
                    if (reply == null) continue;
                    var best = TryV7Simulation(() => FindBeamReply(reply, replyNodes));
                    if (best?.State == null) continue;
                    if (best.State.IsTerminal)
                    {
                        values[world] = -V7TerminalScore(best.State, (float)limit);
                        continue;
                    }

                    ReplayBeamReply(reply, best.Actions, log);
                    pending.Add((i, world, SimulationSample(best.State, log, out _, reply: true, needPointers: false), log.Recent()));
                }
            }

            if (pending.Count > 0)
            {
                var values = model.EvaluateValues(pending.Select(p => p.State).ToArray(),
                    pending.Select(p => p.Events).ToArray());
                for (int i = 0; i < pending.Count; i++)
                    worldValues[pending[i].Endpoint][pending[i].World] = Math.Clamp(-(double)values[i], -limit, limit);
            }
            for (int i = 0; i < endpoints.Count; i++)
            {
                if (worldValues[i] is not { } values) continue;
                double aggregate = values.Length == 1 ? values[0]
                    : (1 - replyBeta) * values.Average() + replyBeta * values.Min();
                replyDeltas[i] = Math.Clamp(aggregate - baselines[i], -limit, limit);
                finalScores[i] = baseScores[i] + replyBlend * replyDeltas[i];
            }
            return (finalScores, replyDeltas);
        }

        private double[] EvaluateBeamReplies(IReadOnlyList<AutoEndpoint> endpoints, IReadOnlyList<double> eotProbs, int turnSeed)
        {
            var finalProbs = new double[endpoints.Count];
            var worldProbs = new double[endpoints.Count][];
            var pending = new List<(int Endpoint, int World, AutoState State, AutoEvent[] Events)>();
            for (int eIdx = 0; eIdx < endpoints.Count; eIdx++)
            {
                var endpoint = endpoints[eIdx];
                if (endpoint.State.IsTerminal)
                {
                    finalProbs[eIdx] = ScoreToProb(V7TerminalScore(endpoint.State, 1_000_000));
                    continue;
                }

                var probs = worldProbs[eIdx] = new double[search.ReplyWorlds];
                for (int world = 0; world < probs.Length; world++)
                {
                    probs[world] = eotProbs[eIdx];
                    var log = endpoint.ReplyLog.Clone();
                    var ended = SampleReplyEnd(endpoint, log, turnSeed, world);
                    if (ended == null) continue;
                    if (ended.IsTerminal)
                    {
                        probs[world] = ScoreToProb(V7TerminalScore(ended, 1_000_000));
                        continue;
                    }
                    var reply = TryV7Simulation(() => ended.ForReply(keepDeckOrder: true));
                    if (reply == null) continue;
                    var best = FindBeamReply(reply, search.ReplyNodes);
                    if (best?.State == null) continue;
                    if (best.State.IsTerminal)
                    {
                        probs[world] = ScoreToProb(-V7TerminalScore(best.State, 1_000_000));
                        continue;
                    }
                    ReplayBeamReply(reply, best.Actions, log);
                    pending.Add((eIdx, world, SimulationSample(best.State, log, out _, reply: true, needPointers: false), log.Recent()));
                }
            }

            if (pending.Count > 0)
            {
                var values = model.EvaluateValues(pending.Select(p => p.State).ToArray(),
                    pending.Select(p => p.Events).ToArray());
                for (int i = 0; i < pending.Count; i++)
                    worldProbs[pending[i].Endpoint][pending[i].World] = ScoreToProb(-values[i]);
            }
            for (int i = 0; i < endpoints.Count; i++)
                if (worldProbs[i] is { } probs)
                    finalProbs[i] = BlendWithEndOfTurn(eotProbs[i], probs);
            return finalProbs;
        }

        private static void ReplayBeamReply(FairBotState current, IReadOnlyList<BotAction> actions, AutoEventLog log)
        {
            try
            {
                foreach (var action in actions)
                {
                    var game = current.FingerprintGame;
                    var task = Array.Find(AutoSearchTasks(current), t => BotAction.From(t).Equals(action))
                        ?? Legal(game, 0).Find(t => BotAction.From(t).Equals(action));
                    if (task == null) break;
                    var actionEvent = log.Before(game, task);
                    // TurnBeam settles its pass sentinel with ForReplyEndTurn.
                    var next = action.Type == PlayerTaskType.END_TURN ? current.ForReplyEndTurn() : current.Apply(action);
                    if (next == null) break;
                    log.After(next.FingerprintGame, actionEvent);
                    current = next;
                }
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                // Keep the successfully replayed events. The beam's leaf is still the value sample.
            }
        }

        private double PlayReply(FairBotState state, AutoEventLog log)
        {
            int replySeat = 3 - actor;
            for (int step = 0; step < 12; step++)
            {
                var tasks = AutoSearchTasks(state);
                if (tasks.Length == 0) break;
                var task = tasks[tasks.Length == 1 ? 0 : PickSimulation(state, log, tasks, 0, reply: true)];
                var actionEvent = log.Before(state.FingerprintGame, task);
                var next = TryV7Simulation(() => state.Apply(BotAction.From(task)));
                if (next == null) break;
                log.After(next.FingerprintGame, actionEvent);
                state = next;
                if (state.IsTerminal) return -V7TerminalScore(state, 1_000_000);
                if (task.PlayerTaskType == PlayerTaskType.END_TURN || state.CurrentPlayerId != replySeat) break;
            }
            return -model.EvaluateValues([SimulationSample(state, log, out _, reply: true, needPointers: false)], [log.Recent()])[0];
        }
    }

    private static double AutoLogProb(float[] logits, int chosen, double temperature)
    {
        double max = logits.Max();
        return (logits[chosen] - max) / temperature - Math.Log(logits.Sum(logit => Math.Exp((logit - max) / temperature)));
    }

    private static readonly JsonSerializerOptions AutoJson = new()
    {
        PropertyNameCaseInsensitive = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    private const string ZeeShaman = "随从萨（Zee）", MugShaman = "法术萨（Mug）";
    private const string LegacyZee = "吉兆萨", LegacyMug = "法术萨";

    // Old plan files are keyed by display name. Never infer a plan from the ambiguous bare label.
    private static string LegacyPlanName(string label) => label switch
    {
        ZeeShaman => LegacyZee,
        MugShaman => LegacyMug,
        _ => null
    };

    private static ImportedDeck ResolveDeck(IReadOnlyDictionary<string, ImportedDeck> decks, string name)
    {
        if (name == null) return null;
        if (decks.TryGetValue(name, out var exact)) return exact;
        if (name == "随从萨" && (decks.ContainsKey(ZeeShaman) || decks.ContainsKey(MugShaman)))
            throw new ArgumentException($"'随从萨' is ambiguous across legacy deck pools: standard-decks.json = Zee, " +
                $"v3722/top50/legend18 = Mug. Specify '{ZeeShaman}' or '{MugShaman}'.");
        return name switch
        {
            ClockMojibakeEgg => decks.GetValueOrDefault(ClockEgg),
            LegacyZee => decks.GetValueOrDefault(ZeeShaman),
            LegacyMug => decks.GetValueOrDefault(MugShaman),
            _ => null
        };
    }

    private sealed class AutoRun
    {
        public readonly int Workers;
        public readonly GameSeeds Seeds;
        public int First => Seeds.First;
        public int Games => Seeds.Games;
        public readonly ExperimentMeta Meta;
        public readonly ImportedDeck[] Decks;
        public readonly BrainOptions Brain;
        public readonly DeckScheduleKind DeckSchedule;
        private readonly int[] primarySubset;
        public bool HasPrimarySubset => primarySubset != null;
        private readonly Dictionary<string, string> options;

        public AutoRun(Dictionary<string, string> options, int seeds)
        {
            this.options = options;
            Seeds = ReadGameSeeds(options, seeds);
            DeckSchedule = ReadDeckSchedule(options);
            Workers = V7Int(options, "workers", Math.Min(4, Environment.ProcessorCount));
            if (Workers < 1) throw new ArgumentException("Expected workers >= 1.");
            Meta = ExperimentMeta.Load("black-empire");
            Decks = V7ReadDecks(V7Path(options.GetValueOrDefault("decks", "standard-decks-top50.json")), Meta);
            if (Decks.Length < 2) throw new ArgumentException("AutoStone requires at least two decks.");
            bool hasAlias = options.TryGetValue("primary_deck", out string alias);
            bool hasPlural = options.TryGetValue("primary_decks", out string plural);
            if (hasAlias && hasPlural)
                throw new ArgumentException("Use either primary_deck or primary_decks, not both.");
            primarySubset = ReadPrimaryDecks(Decks, hasAlias ? alias : plural);
            Brain = V7SearchBrain(options);
            InstallPool(Decks);
        }

        public void Play(int groupK, Action<int, int, int, int, ImportedDeck, ImportedDeck> play,
            AutoStoneAsyncBatcher batcher = null, Action<int> publish = null, bool serial = false)
        {
            int count = checked(Games * groupK);
            if (serial)
            {
                for (int i = 0; i < count; i++)
                {
                    PlayGame(i);
                    publish?.Invoke(i);
                }
            }
            else if (batcher != null) batcher.Run(count, PlayGame, publish);
            else if (publish != null)
            {
                // Keep the binary rank independent of completion order, with bounded retention.
                for (int start = 0; start < count;)
                {
                    int end = start + Math.Min(Workers, count - start);
                    Parallel.For(start, end, PlayGame);
                    while (start < end) publish(start++);
                }
            }
            else Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = Workers }, PlayGame);

            void PlayGame(int i)
            {
                int pair = i / groupK, group = i % groupK;
                int seed = Seeds.At(pair / 2), seat = pair % 2 + 1;
                var (primary, opponent) = DeckPair(seed);
                play(i, seed, seat, group, primary, opponent);
            }
        }

        public (ImportedDeck Primary, ImportedDeck Opponent) DeckPair(int seed)
        {
            ValidateDevSeedRange(seed, 1, options);
            return V7DeckPair(Decks, seed, DeckSchedule, primarySubset);
        }

        internal static int[] ReadPrimaryDecks(ImportedDeck[] decks, string selection)
        {
            if (string.IsNullOrWhiteSpace(selection)) return null;
            string content = selection.StartsWith('@') ? File.ReadAllText(V7Path(selection[1..])) : selection;
            string[] names = content.TrimStart().StartsWith('[') ? JsonSerializer.Deserialize<string[]>(content)
                : content.Split([',', '\r', '\n'], StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
            if (names is not { Length: > 0 }) throw new ArgumentException("primary_decks contains no deck names.");
            var byName = decks.ToDictionary(d => d.Label, StringComparer.Ordinal);
            var subset = names.Select(name => ResolveDeck(byName, name)
                ?? throw new ArgumentException($"Unknown primary_decks deck '{name}'. Use the exact deck label.")).ToArray();
            if (subset.Distinct().Count() != subset.Length)
                throw new ArgumentException("primary_decks contains duplicate deck names.");
            return subset.Select(deck => Array.IndexOf(decks, deck)).ToArray();
        }
    }

    private static string AutoModelPaths(string paths) => string.Join("|", paths.Split('|').Select(V7Path));

    private static MetaPlaySettings AutoExpertSettings(Dictionary<string, string> options, BrainOptions brain)
    {
        string uni = V7Required(options, "unistone");
        options["unistone"] = uni.Equals("none", StringComparison.OrdinalIgnoreCase) ? "" : AutoModelPaths(uni);
        options.TryAdd("hmix", "0.35");
        options.TryAdd("nscale", "55");
        options.TryAdd("sreply", "minimax");
        options.TryAdd("tf_blend", "0.85");
        options.TryAdd("mull", "1");
        return ReadMetaPlaySettings(options, opponent: false, logSamples: false, brain, "fast");
    }

    private static MetaPlaySettings AutoOpponentSettings(Dictionary<string, string> options, BrainOptions brain, bool v5)
    {
        if (v5)
        {
            V5PathGuard.OnV5Entry("AutoOpponentSettings.v5");
            options.TryAdd("opp_meta_spec", V7Baseline("p3702-net-v5-full", "meta"));
            options.TryAdd("opp_tf", V7Baseline("p3702-tf-v5-full", "tf"));
        }
        else options["opp_unistone"] = AutoModelPaths(V7Required(options, "opp_unistone"));
        return V7SearchOpponent(options, brain, v5 ? "medium" : "fast");
    }

    private static MetaPlaySettings CreateTruncOppSettings(string oppMode, string budgetName,
        Dictionary<string, string> options, BrainOptions brain)
    {
        if (oppMode == "self") return null;
        var budget = ResolveSearchBudget(budgetName, brain);
        switch (oppMode)
        {
            case "v63fast":
                return new MetaPlaySettings(null, 0.35, 55.0, "minimax", true, null, 0.85, budget, null, null,
                    UniEns: UniStoneEnsemble.Load(AutoModelPaths(options.GetValueOrDefault("v63_unistone", DefaultV63UniStone))));
            case "v5fast":
                V5PathGuard.OnV5Entry("CreateTruncOppSettings.v5fast");
                return new MetaPlaySettings(MetaSearchEnsemble.Load(V7Baseline("p3702-net-v5-full", "meta")),
                    0.35, 55.0, "minimax", true, MetaTransformerEnsemble.Load(V7Baseline("p3702-tf-v5-full", "tf")),
                    0.85, budget, null, null);
            default:
                throw new ArgumentException("Expected trunc_opp=self, v63fast, or v5fast.");
        }
    }

    private static string ReadTruncOppBudget(Dictionary<string, string> options)
    {
        string budget = options.GetValueOrDefault("trunc_opp_budget", "trunc_fast").ToLowerInvariant();
        if (budget.Length == 0) throw new ArgumentException("Expected a named trunc_opp_budget.");
        _ = ResolveSearchBudget(budget, null);
        return budget;
    }

    private static int ReadTruncLethalK(Dictionary<string, string> options, int defaultValue = 0)
    {
        int lethalK = V7Int(options, "trunc_lethal_k", defaultValue);
        if (lethalK is < 0 or > ushort.MaxValue)
            throw new ArgumentException("Expected trunc_lethal_k in 0..65535.");
        return lethalK;
    }

    internal static bool ShouldRunReply(string gate, double rootValue, int ownEffHp, int enemyBoardAtk,
        int enemyBoardCount, int enemyMana) => gate switch
        {
            "always" => true,
            "threat" => rootValue < 0.0 || enemyBoardAtk >= 5 || enemyBoardCount >= 2
                || ownEffHp <= (long)enemyBoardAtk + enemyMana + 6,
            _ => throw new ArgumentException("Invalid AutoStone reply_gate. Expected always or threat.")
        };

    private static string ReadSampleTurn(Dictionary<string, string> options)
    {
        string value = options.GetValueOrDefault("sample_turn", "first");
        return value is "first" or "random" ? value : throw new ArgumentException("Expected sample_turn=first or random.");
    }

    private static string ReadShardFormat(Dictionary<string, string> options)
    {
        string value = options.GetValueOrDefault("shard_format", "jsonl");
        return value is "jsonl" or "bin" ? value : throw new ArgumentException("Expected shard_format=jsonl or bin.");
    }

    private static Dictionary<string, string> SamplingOptions(string[] args)
    {
        int output = Array.IndexOf(args, "--out");
        if (output >= 0)
        {
            if (output + 1 >= args.Length) throw new ArgumentException("Expected --out PATH.");
            args = [.. args[..output], "out=" + args[output + 1], .. args[(output + 2)..]];
        }
        var options = V7Options(args);
        if (SrbFlag(options, "forbid_v5", false) || SrbFlag(options, "fasterstone_fastpath", false) ||
            ReadShardFormat(options) == "bin" || ReadSampleTurn(options) == "random" ||
            options.GetValueOrDefault("track_missed_free_damage") == "0")
        {
            // Locked evaluation seeds and the ruler are never training data.
            options["allow_locked_test_seeds"] = "0";
            if (options.GetValueOrDefault("opp_model")?.Equals("v5", StringComparison.OrdinalIgnoreCase) == true ||
                options.GetValueOrDefault("trunc_opp")?.Equals("v5fast", StringComparison.OrdinalIgnoreCase) == true)
                throw new ArgumentException("Sampling requires a v5-free policy.");
        }
        return options;
    }

    private static AutoSearchOptions AutoSearch(Dictionary<string, string> options, bool duel = false)
    {
        bool Flag(string name, bool fallback = false) => V7Int(options, name, fallback ? 1 : 0) switch
        {
            0 => false,
            1 => true,
            _ => throw new ArgumentException($"Expected {name}=0 or 1.")
        };
        bool twoLayer = Flag("two_layer");
        int k = V7Int(options, "rollout_k", 1);
        string searchMode = options.GetValueOrDefault("search_mode", k > 1 ? "gumbel" : "legacy").ToLowerInvariant();
        bool beamEv = searchMode == "beam_ev";
        int evRerankTop = V7Int(options, "ev_rerank_top", 0);
        if (evRerankTop is < 0 or > 32)
            throw new ArgumentException("Expected ev_rerank_top in 0..32.");
        int evMaxPerRoot = V7Int(options, "ev_max_per_root", 0);
        bool evKeepPolicyTop = Flag("ev_keep_policy_top"), evFreshWorlds = Flag("ev_fresh_worlds");
        if (evMaxPerRoot is < 0 or > 32)
            throw new ArgumentException("Expected ev_max_per_root in 0..32.");
        if (evMaxPerRoot > 0 && evRerankTop <= 0)
            throw new ArgumentException("ev_max_per_root > 0 requires ev_rerank_top > 0.");
        if (evKeepPolicyTop && evRerankTop <= 0)
            throw new ArgumentException("ev_keep_policy_top=1 requires ev_rerank_top > 0.");
        if (evFreshWorlds && evRerankTop <= 0)
            throw new ArgumentException("ev_fresh_worlds=1 requires ev_rerank_top > 0.");
        string evPick = options.GetValueOrDefault("ev_pick", "argmax").ToLowerInvariant();
        if (evPick is not ("argmax" or "softmax"))
            throw new ArgumentException("Expected ev_pick=argmax or softmax.");
        if (evPick == "softmax" && evRerankTop <= 0)
            throw new ArgumentException("ev_pick=softmax requires ev_rerank_top > 0.");
        double evPickTemp = 0.02;
        if (options.TryGetValue("ev_pick_temp", out var evPickTempText) &&
            !double.TryParse(evPickTempText, NumberStyles.Float, CultureInfo.InvariantCulture, out evPickTemp))
            throw new ArgumentException("Expected a number for ev_pick_temp.");
        if (evPick == "softmax" && (!double.IsFinite(evPickTemp) || evPickTemp <= 0))
            throw new ArgumentException("Expected finite ev_pick_temp > 0 for ev_pick=softmax.");
        int reuse = V7Int(options, "plan_reuse", duel && (beamEv || k > 1) ? 1 : 0);
        string qAgg = options.GetValueOrDefault("q_agg", "max").ToLowerInvariant();
        if (qAgg is not ("max" or "mean" or "world2max" or "world2max_lethal"))
            throw new ArgumentException("Invalid AutoStone q_agg. Expected max, mean, world2max, or world2max_lethal.");
        string eotEval = options.GetValueOrDefault("eot_eval", "neural");
        string clockMode = options.GetValueOrDefault("clock_mode", "off").ToLowerInvariant();
        double clockLambda = V7Double(options, "clock_lambda", 0);
        if (clockMode is not ("off" or "add" or "only") || !Nonnegative(clockLambda))
            throw new ArgumentException("Expected clock_mode=off, add, or only and a finite, nonnegative clock_lambda.");
        if (clockMode != "off" && eotEval != "delta")
            throw new ArgumentException("Active clock_mode requires eot_eval=delta.");
        if (beamEv && clockMode != "off")
            throw new ArgumentException("search_mode=beam_ev requires clock_mode=off.");
        if (clockMode != "off" && (searchMode != "gumbel" || k <= 1))
            throw new ArgumentException("Active clock_mode requires search_mode=gumbel and rollout_k > 1.");
        string qNorm = options.GetValueOrDefault("q_norm", eotEval == "delta" ? "minmax" : "none").ToLowerInvariant();
        if (eotEval == "delta" && qNorm == "none")
            throw new ArgumentException("eot_eval=delta requires q_norm=minmax.");
        double qNormEps = V7Double(options, "q_norm_eps", 0.01);
        if (qNorm is not ("none" or "minmax") || !double.IsFinite(qNormEps) || qNormEps <= 0)
            throw new ArgumentException("Expected q_norm=none or minmax and a finite, positive q_norm_eps.");
        double planScale = V7Double(options, "plan_scale", 0.40);
        if (!double.IsFinite(planScale) || planScale < 0)
            throw new ArgumentException("Expected a finite, nonnegative plan_scale.");
        int replyUpdateQ = V7Int(options, "reply_update_q", 0);
        string replyGate = options.GetValueOrDefault("reply_gate", "always");
        if (replyGate is not ("always" or "threat"))
            throw new ArgumentException("Invalid AutoStone reply_gate. Expected always or threat.");
        var search = new AutoSearchOptions(k, V7Double(options, "rollout_temp", 0.7),
            V7Int(options, "reply_top", 4), V7Int(options, "reply_w", 0),
            searchMode,
            Math.Max(1, V7Int(options, "gumbel_m", 8)), options.ContainsKey("gumbel_scale") ? V7Double(options, "gumbel_scale", 0) : null,
            V7Double(options, "gumbel_cvisit", 10), V7Double(options, "gumbel_cscale", 0.5),
            reuse == 1, V7Int(options, "lethal_k", k > 1 ? 64 : 0), qAgg,
            options.GetValueOrDefault("reply_mode", "neural"), V7Int(options, "reply_nodes", 48),
            V7Double(options, "reply_beta", 0.25), V7Double(options, "reply_blend", 1.0), replyUpdateQ == 1, replyGate,
            qNorm, qNormEps, eotEval,
            options.GetValueOrDefault("v63_unistone", DefaultV63UniStone), V7Double(options, "v63_hmix", 0.35),
            V7Double(options, "v63_nscale", 55.0), V7Double(options, "v63_tf_blend", 0.85),
            V7Double(options, "eot_h_lambda", 0.0), options.GetValueOrDefault("sibling_log", "off"),
            options.GetValueOrDefault("sibling_teacher", "none"), V7Double(options, "delta_v_beta", 0.0),
            TwoLayer: twoLayer, RootDedupePos: Flag("root_dedupe_pos", twoLayer), AntiOptimism: Flag("anti_optimism", twoLayer),
            IntentSearch: Flag("intent_search", twoLayer), PlanEval: Flag("plan_eval", twoLayer),
            ThreatEval: Flag("threat_eval", twoLayer), DefenseFallback: Flag("defense_fallback", twoLayer),
            DeckPlans: options.GetValueOrDefault("deck_plans", ""), ExplainLog: options.GetValueOrDefault("explain_log", ""),
            PlanScale: planScale, ExactLethal: Flag("exact_lethal", twoLayer),
            TrailingHp: Flag("trailing_hp", twoLayer), BlunderGuards: Flag("blunder_guards", twoLayer),
            ClockMode: clockMode, ClockLambda: clockLambda, ClockDisableDeckSetup: Flag("clock_disable_deck_setup"),
            BeamW: BeamOption("beam_w", 8), BeamBoostW: BeamOption("beam_boost_w", 12),
            BeamBranch: BeamOption("beam_branch", 4, 32), BeamTopK: BeamOption("beam_top_k", 8),
            EvWorlds: beamEv || evRerankTop > 0 ? BoundedEvOption("ev_worlds", 12, 64) : 12,
            EvRerankTop: evRerankTop, EvRerankRollout: Flag("ev_rerank_rollout"),
            EvMaxPerRoot: evMaxPerRoot, EvKeepPolicyTop: evKeepPolicyTop, EvFreshWorlds: evFreshWorlds,
            EvPick: evPick, EvPickTemp: evPickTemp, EndTurnCompletion: Flag("end_turn_completion"),
            ChoiceCoverMax: Math.Max(0, V7Int(options, "choice_cover_max", 4)),
            EvPriorLambda: ReadEvPriorLambda(options, "ev_prior_lambda", 0.0),
            EvDiagLog: options.GetValueOrDefault("ev_diag_log", ""), DeterministicSearch: Flag("deterministic_search"),
            PassiveCapture: Flag("passive_capture"), SlimWire: Flag("slim_wire"), ProfilePhases: Flag("profile_phases"),
            NnDedup: Flag("nn_dedup"), ShardFormat: ReadShardFormat(options), SampleTurn: ReadSampleTurn(options),
            TrackMissedFreeDamage: Flag("track_missed_free_damage", true));
        if (search.EvRerankRollout && search.EvRerankTop <= 0)
            throw new ArgumentException("ev_rerank_rollout=1 requires ev_rerank_top > 0.");
        if (evRerankTop > 0 && (searchMode != "gumbel" || search.SiblingLog != "off" || clockMode != "off" ||
            search.ReplyMode == "trunc_crn" || search.EotEval is not ("neural" or "delta")))
            throw new ArgumentException("Positive ev_rerank_top requires search_mode=gumbel, sibling_log=off, " +
                "clock_mode=off, eot_eval=neural or delta, and cannot use reply_mode=trunc_crn.");
        if (beamEv && (search.SiblingLog != "off" || search.ReplyMode == "trunc_crn" ||
            search.EotEval is not ("neural" or "delta")))
            throw new ArgumentException("search_mode=beam_ev requires sibling_log=off, eot_eval=neural or delta, and cannot use reply_mode=trunc_crn.");
        if (search.DeckPlans.Length > 0) _ = TwoLayerPlanBook.Load(search.DeckPlans);
        if (search.ReplyMode == "trunc_crn" || search.UseBatchedEvReply)
        {
            bool batchedEvReply = search.UseBatchedEvReply;
            search = search with
            {
                TruncPlies = V7Int(options, "trunc_plies", batchedEvReply ? 1 : 2), TruncWorlds = V7Int(options, "trunc_worlds", 8),
                TruncRolloutK = V7Int(options, "trunc_rollout_k", 1), TruncTemp = V7Double(options, "trunc_temp", 0.0),
                TruncLethalK = ReadTruncLethalK(options, batchedEvReply ? 64 : 0),
                TruncOpp = options.GetValueOrDefault("trunc_opp", "self").ToLowerInvariant(),
                TruncOppBudget = ReadTruncOppBudget(options), TruncMargin = V7Double(options, "trunc_margin",
                    search.ReplyMode == "ev_reply_own_sot" ? 0.12 : batchedEvReply ? 0.10 : 0.0)
            };
            if (search.TruncOpp is not ("self" or "v63fast" or "v5fast"))
                throw new ArgumentException("Expected trunc_opp=self, v63fast, or v5fast.");
            if (!UnitInterval(search.TruncMargin))
                throw new ArgumentException("Expected finite trunc_margin in 0..1.");
            if (search.TruncPlies < 1 || search.TruncWorlds < 1 || search.TruncRolloutK > ushort.MaxValue
                || !Nonnegative(search.TruncTemp) || (k > 1 && search.SearchMode != "gumbel"))
                throw new ArgumentException("Invalid trunc_crn options. Expected positive plies and worlds, finite nonnegative temperature, and Gumbel search.");
        }
        if (k is < 1 or > ushort.MaxValue || search.LethalK is < 0 or > ushort.MaxValue
            || search.SearchMode is not ("legacy" or "gumbel" or "beam_ev") || reuse is not (0 or 1)
            || !Nonnegative(search.RolloutTemp) || search.ReplyTop < 0 || search.ReplyWorlds < 0
            || !Nonnegative(search.GumbelScale ?? 0) || !Nonnegative(search.GumbelCVisit) || !Nonnegative(search.GumbelCScale))
            throw new ArgumentException("Invalid AutoStone search options.");
        double maxReplyBlend = search.ReplyMode == "neural_delta" ? 4 : 1;
        if ((search.ReplyMode is not ("none" or "neural" or "beam" or "v63_minimax" or "neural_delta" or "trunc_crn") && !search.UseBatchedEvReply)
            || search.ReplyNodes is < 1 or > 1000
            || !UnitInterval(search.ReplyBeta) || !Nonnegative(search.ReplyBlend) || search.ReplyBlend > maxReplyBlend
            || replyUpdateQ is not (0 or 1))
            throw new ArgumentException("Invalid AutoStone reply options.");
        if (search.EotEval is not ("neural" or "neural_h" or "v63_static" or "v63_fast" or "v63_deep" or "delta")
            || !double.IsFinite(search.EotHLambda)
            || !Nonnegative(search.V63HMix) || !Nonnegative(search.V63NnScale) || !Nonnegative(search.V63TfBlend))
            throw new ArgumentException("Invalid AutoStone v63 options.");
        if (search.SiblingLog is not ("off" or "first" or "all") ||
            search.SiblingTeacher is not ("none" or "h" or "v63_static" or "v63_deep" or "all" or "v63_minimax" or "all_minimax"
                or "neural_reply" or "all_neural_reply") ||
            !double.IsFinite(search.DeltaVBeta))
            throw new ArgumentException("Invalid sibling_log, sibling_teacher, or delta_v_beta.");
        if (k > 1 && search.SearchMode == "legacy" && (eotEval == "delta" || search.SiblingLog != "off"))
            throw new ArgumentException("Delta evaluation and sibling logging require search_mode=gumbel.");
        return search;

        int BeamOption(string name, int fallback, int max = 64) =>
            beamEv ? BoundedEvOption(name, fallback, max) : fallback;

        int BoundedEvOption(string name, int fallback, int max)
        {
            int value = V7Int(options, name, fallback);
            if (value < 1 || value > max) throw new ArgumentException($"Expected {name} in 1..{max}.");
            return value;
        }

        static bool Nonnegative(double value) => double.IsFinite(value) && value >= 0;
        static bool UnitInterval(double value) => value >= 0 && value <= 1;
    }

    private static double ReadEvPriorLambda(Dictionary<string, string> options, string key, double fallback)
    {
        string message = $"Expected a finite, nonnegative {key}.";
        double value;
        try { value = V7Double(options, key, fallback); }
        catch (FormatException error) { throw new ArgumentException(message, error); }
        if (!double.IsFinite(value) || value < 0) throw new ArgumentException(message);
        return value;
    }

    private static void AutoWrite<T>(StreamWriter output, T game)
    {
        string line = JsonSerializer.Serialize(game, AutoJson);
        lock (output)
        {
            output.WriteLine(line);
            output.Flush();
        }
    }

    private static int AutoCollectExpert(Dictionary<string, string> options, AutoRun run, Action<AutoGame> collect)
    {
        var settings = AutoExpertSettings(options, run.Brain);
        bool privileged = options.GetValueOrDefault("include_privileged", "1") == "1";
        int completed = 0;
        run.Play(1, (_, seed, seat, _, primary, opponent) =>
        {
            try
            {
                var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
                var trace = new AutoMatchTrace(seed, deck1, deck2, run.Brain, captureOpening: true, privileged);
                var match = MetaPlayMatch(deck1, deck2, seed, run.Meta, settings, settings, 0, 0, false, false, run.Brain,
                    observeDecision: (game, legal, task) => { trace.BeforeEndTurn(game, legal, task); trace.BeforeTask(game, legal, task, record: true); },
                    beforeDecision: trace.BeforeDecision, afterTask: trace.AfterTask, observeCandidates: trace.Candidates);
                collect(new AutoGame(seed, seat, primary.Label, opponent.Label, match.Winner, match.Turns, trace.Openings,
                    trace.EotSamples.ToArray(), trace.Steps.ToArray(), trace.Log(1).All(), trace.Log(2).All(),
                    trace.SiblingGroups.Count > 0 ? trace.SiblingGroups.ToArray() : null,
                    trace.TurnsSeat1, trace.TurnsSeat2, trace.MissedFreeDamageSeat1, trace.MissedFreeDamageSeat2));
                Interlocked.Increment(ref completed);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"seed {seed} seat {seat}: {error.GetType().Name}: {error.Message}");
            }
        });
        return completed;
    }

    public static int AutoStoneExpertCollect(string[] args)
    {
        var options = V7Options(args);
        var run = new AutoRun(options, seeds: 1);
        using var output = V7Output(V7Required(options, "out"));
        int games = AutoCollectExpert(options, run, game => AutoWrite(output, game));
        Console.WriteLine(JsonSerializer.Serialize(new { games, errors = run.Games - games }));
        return games > 0 ? 0 : 1;
    }

    private static (int Winner, int Turns) AutoPlayMatch(AutoRun run, int seed, int seat,
        ImportedDeck primary, ImportedDeck opponent, AutoMatchTrace trace, AutoStoneSeatPolicy learner,
        AutoStoneSeatPolicy other, MetaPlaySettings settings, bool record, bool recordOther = false,
        AutoAutopsyTracker autopsy = null, Action<Game, List<PlayerTask>, PlayerTask> observeDecision = null,
        Func<Game, List<PlayerTask>, bool> stopBeforeDecision = null, Action<Game> observeAfterTask = null)
    {
        if (settings != null)
        {
            var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
            var match = MetaPlayMatch(deck1, deck2, seed, run.Meta, seat == 1 ? null : settings,
                seat == 1 ? settings : null, 0, 0, false, false, run.Brain,
                (game, _, legal) => learner.Choose(game, legal, record), seat,
                (game, legal, task) =>
                {
                     trace.BeforeEndTurn(game, legal, task);
                    trace.BeforeTask(game, legal, task, record && task.Controller.PlayerId == seat);
                    autopsy?.ObserveDecision(game, legal, task);
                    observeDecision?.Invoke(game, legal, task);
                },
                trace.BeforeDecision, autopsy == null && observeAfterTask == null ? trace.AfterTask : game =>
                {
                    trace.AfterTask(game);
                    autopsy?.AfterTask(game);
                    observeAfterTask?.Invoke(game);
                }, allowSearchFallback: false, stopBeforeDecision: stopBeforeDecision);
            return (match.Winner, match.Turns);
        }

        var live = CreateGame(primary, opponent, seat, seed, run.Meta);
        for (int step = 0; live.State != State.COMPLETE; step++)
        {
            var legal = Legal(live, step);
            trace.BeforeDecision(live);
            if (stopBeforeDecision?.Invoke(live, legal) == true) break;
            bool ours = legal[0].Controller.PlayerId == seat;
            bool capture = record && (ours || recordOther);
            var task = (ours ? learner : other).Choose(live, legal, capture);
            trace.BeforeEndTurn(live, legal, task);
            trace.BeforeTask(live, legal, task, capture);
            autopsy?.ObserveDecision(live, legal, task);
            observeDecision?.Invoke(live, legal, task);
            Apply(live, task);
            trace.AfterTask(live);
            autopsy?.AfterTask(live);
            observeAfterTask?.Invoke(live);
        }
        return (Winner(live), live.Turn);
    }

    private static AutoSearchOptions ResolveOpponentSearch(Dictionary<string, string> options, AutoSearchOptions search,
        bool self, bool duel = false)
    {
        if (self) return search;
        string[] isolated = ["ev_max_per_root", "ev_keep_policy_top", "ev_fresh_worlds", "end_turn_completion"];
        string[] replyKeys = ["reply_top", "reply_w", "reply_nodes", "reply_beta", "reply_blend", "reply_update_q",
            "reply_gate", "trunc_plies", "trunc_worlds", "trunc_rollout_k", "trunc_temp", "trunc_lethal_k",
            "trunc_opp", "trunc_opp_budget", "trunc_margin"];
        string[] twoLayerKeys = ["deck_plans", "plan_scale", "threat_eval", "defense_fallback", "blunder_guards",
            "trailing_hp", "intent_search", "plan_eval"];
        string[] beamKeys = ["beam_w", "beam_boost_w", "beam_branch", "beam_top_k"];
        string[] overrides = ["search_mode", "rollout_k", "gumbel_m", "ev_rerank_top", "ev_rerank_rollout", "ev_worlds",
            "ev_prior_lambda", "exact_lethal", "lethal_k", "plan_reuse", "root_dedupe_pos", "anti_optimism",
            "q_agg", "q_norm", "eot_eval", "delta_v_beta", "reply_mode", "two_layer", "choice_cover_max",
            "deterministic_search"];
        var other = new Dictionary<string, string>(options, options.Comparer);
        foreach (string key in isolated) other.Remove(key);
        other.Remove("ev_diag_log");
        other.Remove("explain_log");

        static bool LearnerOnly(AutoSearchOptions config) => config.ReplyMode == "ev_reply_own_sot" ||
            config is { ReplyMode: "ev_reply_crn", TruncPlies: 2 };
        bool explicitReply = options.ContainsKey("opp_reply_mode");
        if (LearnerOnly(search) || explicitReply &&
            !string.Equals(search.ReplyMode, options["opp_reply_mode"], StringComparison.OrdinalIgnoreCase))
        {
            other["reply_mode"] = "none";
            foreach (string key in replyKeys) other.Remove(key);
        }
        if (options.GetValueOrDefault("opp_two_layer") == "0")
            foreach (string key in twoLayerKeys) other.Remove(key);
        if (options.TryGetValue("opp_search_mode", out var mode) && mode != "beam_ev")
            foreach (string key in beamKeys) other.Remove(key);
        foreach (string key in overrides.Concat(isolated).Concat(replyKeys).Concat(twoLayerKeys).Concat(beamKeys))
            if (options.TryGetValue("opp_" + key, out var value) && !(key == "eot_eval" && value == "same"))
                other[key] = value;
        var resolved = AutoSearch(other, duel);
        // Only a fully specified frozen opponent may opt into two-ply replies.
        if (LearnerOnly(resolved) && !(resolved.ReplyMode == "ev_reply_crn" && explicitReply &&
            options.ContainsKey("opp_trunc_plies") && options.ContainsKey("opp_trunc_rollout_k") &&
            options.ContainsKey("opp_trunc_worlds")))
            throw new ArgumentException($"Opponent search does not support {resolved.ReplyMode} with trunc_plies={resolved.TruncPlies}.");
        return resolved;
    }

    private static int ResolveOpponentMullDraws(Dictionary<string, string> options, bool self, int own, int fallback)
    {
        int draws = self ? own : V7Int(options, "opp_mull_draws", fallback);
        if (draws < 1) throw new ArgumentException("Expected opp_mull_draws >= 1.");
        return draws;
    }

    private static System.Text.Json.Nodes.JsonObject AutoRolloutOpponentConfig(AutoSearchOptions search, int lethalMs, bool full)
    {
        var config = JsonSerializer.SerializeToNode(new
        {
            search.RolloutK, search.GumbelM, search.EvRerankTop, search.EvWorlds, search.SearchMode, search.ExactLethal,
            search.LethalK, LethalMs = lethalMs, search.PlanReuse, search.EvPriorLambda, search.EvMaxPerRoot,
            search.EvKeepPolicyTop, search.EvFreshWorlds,
            AdvSpreadGate = 0, PriorTemp = 1, SearchRandomProb = 0, MullTemp = 0
        }).AsObject();
        if (!full) return config;
        config["QAgg"] = search.QAgg;
        config["QNorm"] = search.QNorm;
        config["EvRerankRollout"] = search.EvRerankRollout;
        config["EotEval"] = search.EotEval;
        config["RootDedupePos"] = search.RootDedupePos;
        config["AntiOptimism"] = search.AntiOptimism;
        config["EndTurnCompletion"] = search.EndTurnCompletion;
        config["DeterministicSearch"] = search.DeterministicSearch;
        config["TwoLayer"] = search.TwoLayer;
        config["ReplyMode"] = search.ReplyMode;
        config["ChoiceCoverMax"] = search.ChoiceCoverMax;
        if (search.UseBatchedEvReply)
        {
            config["ReplyTop"] = search.ReplyTop;
            config["ReplyBlend"] = search.ReplyBlend;
            config["ReplyBeta"] = search.ReplyBeta;
            config["TruncPlies"] = search.TruncPlies;
            config["TruncWorlds"] = search.TruncWorlds;
            config["TruncRolloutK"] = search.TruncRolloutK;
            config["TruncLethalK"] = search.TruncLethalK;
            config["TruncMargin"] = search.TruncMargin;
        }
        return config;
    }

    public static int AutoStoneRollout(string[] args)
    {
        var options = SamplingOptions(args);
        bool recordPolicy = SrbFlag(options, "record", true);
        bool swapDecks = SrbFlag(options, "swap_decks", false);
        bool reportFull = SrbFlag(options, "report_full_opp_cfg", false);
        int groups = V7Int(options, "group_k", 1), lethalMs = V7Int(options, "lethal_ms", 0);
        int mullDraws = V7Int(options, "mull_draws", 4);
        double temp = V7Double(options, "temp", 1);
        if (groups is < 1 or > 8 || lethalMs < 0 || !double.IsFinite(temp) || temp < 0)
            throw new ArgumentException("Expected group_k in 1..8 and nonnegative lethal_ms and temp.");
        if (mullDraws < 1) throw new ArgumentException("Expected mull_draws >= 1.");
        var search = AutoSearch(options);
        _ = ReadEvPriorLambda(options, "opp_ev_prior_lambda", search.EvPriorLambda);
        var run = new AutoRun(options, seeds: 1);
        using var batcher = AutoBatch(options, run.Workers, out var ipc);
        string outPath = V7Required(options, "out");
        if (!string.IsNullOrEmpty(search.EvDiagLog)) AutopsyCheckOutputPaths(outPath, search.EvDiagLog);
        string spec = options.GetValueOrDefault("opp_model", "self");
        bool self = spec.Equals("self", StringComparison.OrdinalIgnoreCase);
        var otherSearch = ResolveOpponentSearch(options, search, self);
        bool isolateMulligan = reportFull || search.ReplyMode == "ev_reply_own_sot" ||
            search is { ReplyMode: "ev_reply_crn", TruncPlies: 2 };
        int oppMullDraws = ResolveOpponentMullDraws(options, self, mullDraws, isolateMulligan ? 4 : mullDraws);
        int oppLethalMs = self ? lethalMs : V7Int(options, "opp_lethal_ms", lethalMs);
        if (oppLethalMs < 0) throw new ArgumentException("Expected opp_lethal_ms >= 0.");
        bool v5 = spec.Equals("v5", StringComparison.OrdinalIgnoreCase);
        long v5Before = V5PathGuard.Hits;
        bool binary = search.ShardFormat == "bin";
        bool fastPath = SrbFlag(options, "fasterstone_fastpath", false);
        bool guarded = SrbFlag(options, "forbid_v5", false) || fastPath || binary ||
            !search.TrackMissedFreeDamage || search.SampleTurn == "random" ||
            batcher != null && !v5 && search.TruncOpp != "v5fast";
        using var guard = guarded ? V5PathGuard.Forbid() : null;
        var v63 = AutoV63Context.Create(search, run.Brain);
        var truncOpp = AutoTruncOppContext.Create(search, options, run);
        var otherV63 = self ? v63 : AutoV63Context.Create(otherSearch, run.Brain);
        var otherTrunc = self ? truncOpp : AutoTruncOppContext.Create(otherSearch, options, run);
        using var model = new AutoStoneGpuClient(V7Required(options, "model"), search.SlimWire, batcher, ipc);
        bool v6 = spec.Equals("v6fast", StringComparison.OrdinalIgnoreCase);
        var settings = v5 || v6 ? AutoOpponentSettings(options, run.Brain, v5) : null;
        if (search.DeterministicSearch && settings?.MctsCfg is { } mcts) mcts.MaxMs = 0;
        using var otherModel = self || settings != null ? null : new AutoStoneGpuClient(spec, otherSearch.SlimWire, batcher, ipc);
        search.RequireClockHead(model);
        if (otherModel != null) otherSearch.RequireClockHead(otherModel);
        var pbrs = options.TryGetValue("pbrs_unistone", out var pbrsSpec)
            ? UniStoneEnsemble.Load(AutoModelPaths(pbrsSpec)) : null;
        bool privileged = options.GetValueOrDefault("include_privileged", "1") == "1";
        using var shard = binary ? new AutoShard(outPath, 1, options, search, model, otherModel) : null;
        using var output = binary ? null : V7Output(outPath);
        int games = 0;
        long steps = 0;
        long turnsSeat1 = 0, turnsSeat2 = 0, missedFreeDamageSeat1 = 0, missedFreeDamageSeat2 = 0;
        var rootCoverage = new int[checked(run.Games * groups)];
        var records = batcher == null || binary ? null : new string[rootCoverage.Length];
        var binaryRecords = binary ? new AutoRolloutGame[rootCoverage.Length] : null;
        var profile = search.ProfilePhases ? new RolloutProfile() : null;
        run.Play(groups, (index, seed, seat, group, primary, opponent) =>
        {
            using var mode = new FastPathScope(fastPath);
            using var timing = profile?.StartGame();
            try
            {
                if (swapDecks) (primary, opponent) = (opponent, primary);
                var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
                var trace = new AutoMatchTrace(seed, deck1, deck2, run.Brain, captureOpening: recordPolicy, privileged, pbrs,
                    search.TrackMissedFreeDamage);
                var learner = new AutoStoneSeatPolicy(model, seed, seat, primary, temp, lethalMs, search, trace, group, mullDraws,
                    v63, truncOpp: truncOpp);
                var other = settings != null ? null : new AutoStoneSeatPolicy(otherModel ?? model, seed, 3 - seat, opponent,
                    temp, oppLethalMs, otherSearch, trace, group, oppMullDraws, otherV63, truncOpp: otherTrunc);
                var (winner, turns) = AutoPlayMatch(run, seed, seat, primary, opponent, trace, learner, other, settings,
                    record: recordPolicy, recordOther: self);
                var record = new AutoRolloutGame(seed, seat, group, primary.Label, opponent.Label, winner, turns,
                    trace.Openings, trace.EotSamples.ToArray(), trace.Steps.ToArray(),
                    recordPolicy ? trace.Log(1).All() : [], recordPolicy ? trace.Log(2).All() : [],
                    trace.SiblingGroups.Count > 0 ? trace.SiblingGroups.ToArray() : null,
                    trace.TurnsSeat1, trace.TurnsSeat2, trace.MissedFreeDamageSeat1, trace.MissedFreeDamageSeat2);
                if (binary) binaryRecords[index] = record;
                else if (records == null) AutoWrite(output, record);
                else records[index] = JsonSerializer.Serialize(record, AutoJson);
                Interlocked.Increment(ref games);
                Interlocked.Add(ref steps, trace.Steps.Count);
                Interlocked.Add(ref turnsSeat1, trace.TurnsSeat1);
                Interlocked.Add(ref turnsSeat2, trace.TurnsSeat2);
                Interlocked.Add(ref missedFreeDamageSeat1, trace.MissedFreeDamageSeat1);
                Interlocked.Add(ref missedFreeDamageSeat2, trace.MissedFreeDamageSeat2);
                rootCoverage[index] = Math.Max(learner.MaxDistinctSearchRoots, other?.MaxDistinctSearchRoots ?? 0);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"seed {seed} seat {seat} group {group}: {error.GetType().Name}: {error.Message}");
            }
        }, batcher, binary ? index =>
        {
            if (binaryRecords[index] is { } game) shard.Add(game);
            binaryRecords[index] = null;
        } : records == null ? null : index =>
        {
            if (records[index] is not { } line) return;
            output.WriteLine(line);
            output.Flush();
            records[index] = null;
        });
        int errors = run.Games * groups - games;
        if (errors == 0 && games > 0) shard?.Finish();
        profile?.Report();
        var summary = JsonSerializer.SerializeToNode(new { games, errors, steps, mull_draws = mullDraws,
            swap_decks = swapDecks, record = recordPolicy,
            TurnsSeat1 = turnsSeat1, TurnsSeat2 = turnsSeat2,
            MissedFreeDamageSeat1 = missedFreeDamageSeat1, MissedFreeDamageSeat2 = missedFreeDamageSeat2,
            max_distinct_search_roots = rootCoverage.DefaultIfEmpty().Max(),
            v5_hits = batcher == null && !binary && !fastPath ? (long?)null : V5PathGuard.Hits - v5Before }, AutoJson).AsObject();
        if (reportFull || options.ContainsKey("opp_mull_draws")) summary["opp_mull_draws"] = oppMullDraws;
        summary["opp_cfg"] = settings == null ? AutoRolloutOpponentConfig(otherSearch, oppLethalMs, reportFull) : null;
        Console.WriteLine(summary.ToJsonString());
        return games > 0 && (!binary || errors == 0) ? 0 : 1;
    }

    private sealed record AutoDuelGame(int Seed, int Seat, string Primary, string Opponent, int Winner, int Turns,
        int Steps, double? AvgDecisionMs, int LethalHits, int PlanReuseHits, int PlanReuseMisses, int LethalBoostHits,
        [property: JsonIgnore] long DecisionTicks, double? MaxDecisionMs = null, double? MaxTurnMs = null,
        double? AvgTurnMs = null, int? TimedTurns = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string Error = null,
        int TurnsSeat1 = 0, int TurnsSeat2 = 0, int MissedFreeDamageSeat1 = 0, int MissedFreeDamageSeat2 = 0,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int? DeckSwap = null);

    public static int AutoStoneDuel(string[] args) => AutoStoneDuelCore(args, mineHpProbe: false);

    private static int AutoStoneDuelCore(string[] args, bool mineHpProbe)
    {
        var options = V7Options(args);
        bool swapDecks = SrbFlag(options, "swap_decks", false);
        bool fastPath = SrbFlag(options, "fasterstone_fastpath", false);
        if (fastPath) options["allow_locked_test_seeds"] = "0";
        string opponentSpec = options.GetValueOrDefault("opp_model", "v5");
        bool heuristicOpponent = opponentSpec.Equals("v5", StringComparison.OrdinalIgnoreCase);
        long v5Before = V5PathGuard.Hits;
        using var guard = fastPath || !heuristicOpponent ? V5PathGuard.Forbid() : null;
        string outPath = mineHpProbe ? V7Required(options, "out") : options.GetValueOrDefault("out", "games.jsonl");
        string turnLogPath = options.GetValueOrDefault("turn_log");
        bool logTurns = !string.IsNullOrWhiteSpace(turnLogPath);
        int lethalCap = logTurns ? V7Int(options, "autopsy_lethal_cap", 4000) : 0;
        int defenseCap = logTurns ? V7Int(options, "autopsy_defense_cap", 2500) : 0;
        if (logTurns)
        {
            AutopsyCheckOutputPaths(outPath, turnLogPath);
            if (lethalCap < 0 || defenseCap < 0)
                throw new ArgumentException("Expected nonnegative autopsy_lethal_cap and autopsy_defense_cap.");
        }
        var search = AutoSearch(options, duel: true);
        string oppEot = options.GetValueOrDefault("opp_eot_eval", "same");
        if (oppEot is not ("same" or "neural" or "delta"))
            throw new ArgumentException("Expected opp_eot_eval=same, neural, or delta.");
        var opponentSearch = search;
        if (oppEot != "same" || options.ContainsKey("opp_delta_v_beta"))
        {
            // Reuse all search checks, including delta's q_norm default and clock compatibility.
            var otherOptions = new Dictionary<string, string>(options);
            if (oppEot != "same") otherOptions["eot_eval"] = oppEot;
            if (options.TryGetValue("opp_delta_v_beta", out var beta)) otherOptions["delta_v_beta"] = beta;
            opponentSearch = AutoSearch(otherOptions, duel: true);
        }
        if (search.ExplainLog.Length > 0)
        {
            AutopsyCheckOutputPaths(outPath, search.ExplainLog);
            if (logTurns) AutopsyCheckOutputPaths(turnLogPath, search.ExplainLog);
        }
        if (!string.IsNullOrEmpty(search.EvDiagLog))
        {
            AutopsyCheckOutputPaths(outPath, search.EvDiagLog);
            if (logTurns) AutopsyCheckOutputPaths(turnLogPath, search.EvDiagLog);
            if (search.ExplainLog.Length > 0) AutopsyCheckOutputPaths(search.ExplainLog, search.EvDiagLog);
        }
        var run = new AutoRun(options, seeds: 50);
        if (swapDecks && (mineHpProbe || run.HasPrimarySubset))
            throw new ArgumentException("swap_decks=1 cannot be combined with primary_deck, primary_decks or autostone-hp-probe-mine.");
        int totalGames = checked(run.Games * (swapDecks ? 2 : 1));
        using var batcher = AutoBatch(options, run.Workers, out var ipc);
        var v63 = AutoV63Context.Create(search, run.Brain);
        var truncOpp = AutoTruncOppContext.Create(search, options, run);
        int lethalMs = V7Int(options, "lethal_ms", 15);
        int mullDraws = V7Int(options, "mull_draws", 16);
        if (lethalMs < 0) throw new ArgumentException("Expected lethal_ms >= 0.");
        if (mullDraws < 1) throw new ArgumentException("Expected mull_draws >= 1.");
        using var model = new AutoStoneGpuClient(V7Required(options, "model"), search.SlimWire, batcher, ipc);
        search.RequireClockHead(model);
        using var opponentModel = heuristicOpponent ? null : new AutoStoneGpuClient(opponentSpec, search.SlimWire, batcher, ipc);
        var settings = heuristicOpponent ? AutoOpponentSettings(options, run.Brain, v5: true) : null;
        opponentSearch = opponentSearch with
        {
            EvPriorLambda = ReadEvPriorLambda(options, "opp_ev_prior_lambda", search.EvPriorLambda),
            ExplainLog = "",
            EvDiagLog = "",
        };
        if (opponentModel != null) opponentSearch.RequireClockHead(opponentModel);
        // Variable GPU batch shapes can change close decisions even with identical weights and RNG.
        // Keep each request independent when checking a deterministic checkpoint against itself.
        bool isolateMirror = false;
        if (swapDecks && search.DeterministicSearch && opponentModel != null && search == opponentSearch)
        {
            _ = model.ShardVocabulary;
            _ = opponentModel.ShardVocabulary;
            isolateMirror = options["model"] == opponentSpec
                || SrbFlag(options, "mirror_isolate", false)
                || model.CheckpointSha256 != null && model.CheckpointSha256 == opponentModel.CheckpointSha256;
        }
        var writers = logTurns ? AutopsyOpenOutputs(outPath, turnLogPath) : (V7Output(outPath), null);
        using var output = writers.Item1;
        using var turnOutput = writers.Item2;
        var results = new AutoDuelGame[totalGames];
        int probeCount = 0;
        var timer = Stopwatch.StartNew();
        var profile = search.ProfilePhases ? new RolloutProfile() : null;
        run.Play(swapDecks ? 2 : 1, (index, seed, seat, deckSwap, rawPrimary, rawOpponent) =>
        {
            using var mode = new FastPathScope(fastPath);
            using var timing = profile?.StartGame();
            // Only swap deck ownership. Both policies keep group 0 so each physical seat replays the same RNG.
            var (primary, opponent) = deckSwap == 1 ? (rawOpponent, rawPrimary) : (rawPrimary, rawOpponent);
            var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
            var trace = new AutoMatchTrace(seed, deck1, deck2, run.Brain, captureOpening: false, privileged: false,
                trackMissedFreeDamage: search.TrackMissedFreeDamage);
            var learner = new AutoStoneSeatPolicy(model, seed, seat, primary, 0, lethalMs, search, trace, group: 0, mullDraws,
                v63, truncOpp: truncOpp);
            var autopsy = turnOutput == null ? null : new AutoAutopsyTracker(seed, seat, primary.Label, opponent.Label,
                trace, learner, lethalCap, defenseCap);
            int winner = -1, turns = 0;
            string errorMessage = null;
            try
            {
                var adversary = opponentModel == null ? null : new AutoStoneSeatPolicy(
                    opponentModel, seed, 3 - seat, opponent, 0, lethalMs, opponentSearch, trace,
                    group: 0, mullDraws, v63, truncOpp: truncOpp);
                (winner, turns) = AutoPlayMatch(run, seed, seat, primary, opponent, trace, learner, adversary, settings,
                    record: false, autopsy: autopsy, stopBeforeDecision: mineHpProbe ? CaptureProbe : null);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                errorMessage = $"{error.GetType().Name}: {error.Message}";
                Console.Error.WriteLine($"seed {seed} seat {seat}: {errorMessage}");
            }
            var result = new AutoDuelGame(seed, seat, primary.Label, opponent.Label, winner, turns, learner.DecisionCount,
                AutoLatency(learner.DecisionTicks, learner.DecisionCount), learner.LethalHits, learner.PlanReuseHits,
                learner.PlanReuseMisses, learner.LethalBoostHits, learner.DecisionTicks,
                AutoLatency(learner.MaxDecisionTicks, learner.DecisionCount > 0 ? 1 : 0),
                AutoLatency(learner.MaxTurnTicks, learner.TimedTurns > 0 ? 1 : 0),
                AutoLatency(learner.DecisionTicks, learner.TimedTurns), learner.TimedTurns, errorMessage,
                trace.TurnsSeat1, trace.TurnsSeat2, trace.MissedFreeDamageSeat1, trace.MissedFreeDamageSeat2,
                DeckSwap: swapDecks ? deckSwap : null);
            results[index] = result;
            if (!mineHpProbe) AutoWrite(output, result);
            if (winner >= 0 && autopsy != null)
                foreach (var turnRecord in autopsy.OnGameFinished(winner, turns))
                    AutoWrite(turnOutput, turnRecord);

            bool CaptureProbe(Game game, List<PlayerTask> legal)
            {
                var probe = learner.CaptureHpProbe(game, legal, opponent.Label);
                if (probe != null)
                {
                    AutoWrite(output, probe);
                    Interlocked.Increment(ref probeCount);
                }
                return false;
            }
        }, batcher, serial: isolateMirror);
        profile?.Report();
        var valid = results.Where(g => g.Winner >= 0).ToArray();
        if (mineHpProbe)
        {
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                games = results.Length, valid = valid.Length, errors = results.Length - valid.Length,
                probes = probeCount, seconds = timer.Elapsed.TotalSeconds
            }));
            return valid.Length == results.Length ? 0 : 1;
        }
        var stats = Count(valid);
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            games = results.Length, valid = stats.games, errors = results.Length - stats.games, stats.wins, stats.draws, stats.winrate,
            swap_decks = swapDecks ? 1 : 0,
            v5_hits = V5PathGuard.Hits - v5Before,
            eot_eval = search.EotEval, opp_eot_eval = opponentSearch.EotEval,
            delta_v_beta = search.DeltaVBeta, opp_delta_v_beta = opponentSearch.DeltaVBeta,
            S1 = SeatStats(1), S2 = SeatStats(2),
            avgDecisionMs = AutoLatency(valid.Sum(g => g.DecisionTicks), valid.Sum(g => (long)g.Steps)),
            avgSteps = valid.Length == 0 ? (double?)null : valid.Average(g => g.Steps),
            lethalHits = valid.Sum(g => g.LethalHits), lethalBoostHits = valid.Sum(g => g.LethalBoostHits),
            planReuseHits = valid.Sum(g => g.PlanReuseHits), planReuseMisses = valid.Sum(g => g.PlanReuseMisses),
            planReuseRate = AutoRate(valid.Sum(g => g.PlanReuseHits), valid.Sum(g => (long)g.PlanReuseHits + g.PlanReuseMisses)),
            TurnsSeat1 = valid.Sum(g => g.TurnsSeat1), TurnsSeat2 = valid.Sum(g => g.TurnsSeat2),
            MissedFreeDamageSeat1 = valid.Sum(g => g.MissedFreeDamageSeat1),
            MissedFreeDamageSeat2 = valid.Sum(g => g.MissedFreeDamageSeat2),
            seconds = timer.Elapsed.TotalSeconds
        }));
        return valid.Length == results.Length ? 0 : 1;

        static (int games, int wins, int draws, double? winrate) Count(AutoDuelGame[] games)
        {
            int wins = games.Count(g => g.Winner == g.Seat);
            return (games.Length, wins, games.Count(g => g.Winner == 0), AutoRate(wins, games.Length));
        }

        object SeatStats(int seat)
        {
            var counts = Count(valid.Where(g => g.Seat == seat).ToArray());
            return new { counts.games, counts.wins, counts.draws, counts.winrate };
        }
    }

    private static double? AutoLatency(long ticks, long decisions) => AutoRate(1000.0 * ticks / Stopwatch.Frequency, decisions);
    private static double? AutoRate(double numerator, long denominator) => denominator == 0 ? null : numerator / denominator;

    public static int AutoStoneAudit(string[] args)
    {
        var optionArgs = new List<string>();
        for (int i = 0; i < args.Length; i++)
            if (args[i] == "--vocab")
                optionArgs.Add("vocab=" + (i + 1 < args.Length ? args[++i] :
                    throw new ArgumentException("Missing path after --vocab.")));
            else
                optionArgs.Add(args[i].StartsWith("--vocab=", StringComparison.Ordinal) ? args[i][2..] : args[i]);
        var options = V7Options(optionArgs.ToArray());
        HashSet<string> vocab = null;
        if (options.TryGetValue("vocab", out string vocabPath) || options.TryGetValue("emb", out vocabPath))
        {
            using var json = JsonDocument.Parse(File.ReadAllBytes(V7Path(vocabPath)));
            var entries = json.RootElement;
            if (entries.TryGetProperty("embeddings", out var embeddings)) entries = embeddings;
            else if (entries.TryGetProperty("vocab", out var vocabulary)) entries = vocabulary;
            vocab = entries.EnumerateObject()
                .Where(p => p.Value.ValueKind != JsonValueKind.Number || p.Value.GetInt32() > 0)
                .Select(p => p.Name).ToHashSet(StringComparer.Ordinal);
        }
        var games = new List<AutoGame>();
        int expected;
        if (options.TryGetValue("in", out string path))
        {
            foreach (string line in File.ReadLines(V7Path(path)))
                if (!string.IsNullOrWhiteSpace(line))
                    games.Add(JsonSerializer.Deserialize<AutoGame>(line, AutoJson)
                        ?? throw new InvalidDataException("Null AutoStone game record."));
            expected = games.Count;
        }
        else
        {
            options.TryAdd("include_privileged", "0");
            var run = new AutoRun(options, seeds: 5);
            expected = run.Games;
            AutoCollectExpert(options, run, game => { lock (games) games.Add(game); });
        }

        long total = 0, mulligan = 0, duplicate = 0, noSource = 0, noTarget = 0, tokenCount = 0, eventCount = 0;
        long secretLeaks = 0, hiddenChooseLeaks = 0, badCursors = 0;
        long actionCount = 0, turnStarts = 0, staleSoftTargets = 0;
        long startOfGameEvents = 0, invalidStartEvents = 0, tokensWithComponents = 0, totalComponents = 0;
        long effectTokens = 0, unkEffectTokens = 0, syntheticEffectTokens = 0;
        var unknownEffects = new SortedSet<string>(StringComparer.Ordinal);
        foreach (var game in games)
        {
            ValidateDevSeedRange(game.Seed, 1, options);
            eventCount += game.EventsSeat1.Length + game.EventsSeat2.Length;
            foreach (var state in game.Steps.Select(s => s.State).Concat(game.EotSamples.Select(s => s.State))
                .Concat(game.Turn0Samples.Select(s => s.State)))
                foreach (var token in state.Tokens)
                {
                    if (token.CompIds is { Length: > 0 } ids)
                    {
                        tokensWithComponents++;
                        totalComponents += ids.Length;
                    }
                    if (token.Zone is not (6 or 7)) continue;
                    effectTokens++;
                    if (token.CardId.StartsWith("TAG_", StringComparison.Ordinal) ||
                        token.CardId.StartsWith("GLOBAL_", StringComparison.Ordinal))
                        syntheticEffectTokens++;
                    if (vocab != null && !vocab.Contains(token.CardId))
                    {
                        unkEffectTokens++;
                        unknownEffects.Add(token.CardId);
                    }
                }
            foreach (var ev in game.EventsSeat1.Concat(game.EventsSeat2))
            {
                if (ev.EventType == 0) turnStarts++;
                if (ev.EventType == AutoStartOfGameEventType)
                {
                    startOfGameEvents++;
                    if (ev.Turn != 0 || string.IsNullOrEmpty(ev.SourceCardId)) invalidStartEvents++;
                }
                if (ev.IsOwn) continue;
                if (ev.EventType == AutoPlay + 1 && (TryCard(ev.SourceCardId)?.IsSecret == true ||
                    ev.SourceCardId == "UNKNOWN_SECRET" && !string.IsNullOrEmpty(ev.TargetCardId)))
                    secretLeaks++;
                if (ev.EventType is AutoChoose + 1 or AutoTrade + 1 or AutoPrepare + 1 &&
                    (!string.IsNullOrEmpty(ev.SourceCardId) || !string.IsNullOrEmpty(ev.TargetCardId)))
                    hiddenChooseLeaks++;
            }
            foreach (var step in game.Steps)
            {
                total++;
                actionCount += step.Actions.Length;
                if (step.Turn == 0 || step.State.Turn == 0) mulligan++;
                tokenCount += step.State.Tokens.Length;
                var history = step.Seat == 1 ? game.EventsSeat1 : game.EventsSeat2;
                if (step.Seat is < 1 or > 2 || step.EventCursor < 0 || step.EventCursor >= history.Length
                    || history[step.EventCursor].EventType is < 1 or > 11 || !history[step.EventCursor].IsOwn
                    || history[step.EventCursor].Turn != step.Turn)
                    badCursors++;
                if (step.SoftProbs is { Length: > 0 } soft && Array.IndexOf(soft, soft.Max()) != step.ChosenIdx)
                    staleSoftTargets++;
                if (step.Actions.DistinctBy(a => (a.ActionType, a.SourceTokenIdx, a.TargetTokenIdx, a.Position, a.ChooseOne,
                        a.TargetIsOwnHero, a.TargetIsEnemyHero)).Count() < step.Actions.Length)
                    duplicate++;
                if (step.Actions.Any(a => a.SourceTokenIdx < 1 &&
                        (a.ActionType is 0 or 1 or 2 or 3 or 6 or 7 or 8 or 9 || !string.IsNullOrEmpty(a.SourceCardId))))
                    noSource++;
                if (step.Actions.Any(a => a.HasTarget && a.TargetTokenIdx < 1)) noTarget++;
            }
        }
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            games = games.Count, errors = expected - games.Count, total_steps = total, mulligan_steps = mulligan,
            duplicate_action_encoding_steps = duplicate, rate = AutoRate(duplicate, total),
            unresolved_source_steps = noSource, unresolved_target_steps = noTarget,
            opp_secret_leaks = secretLeaks, opp_hidden_choose_leaks = hiddenChooseLeaks, bad_event_cursors = badCursors,
            turn_start_events = turnStarts, stale_soft_target_steps = staleSoftTargets,
            start_of_game_events = startOfGameEvents, invalid_start_of_game_events = invalidStartEvents,
            tokens_with_components = tokensWithComponents, total_components = totalComponents,
            effect_tokens = effectTokens, synthetic_effect_tokens = syntheticEffectTokens,
            unk_effect_tokens = vocab == null ? (long?)null : unkEffectTokens, unknown_effect_ids = unknownEffects,
            avg_events_per_game = AutoRate(eventCount, games.Count), avg_tokens_per_step = AutoRate(tokenCount, total),
            avg_actions_per_step = AutoRate(actionCount, total)
        }));
        return games.Count > 0 && games.Count == expected && mulligan == 0 && duplicate == 0 && secretLeaks == 0
            && hiddenChooseLeaks == 0 && badCursors == 0 && turnStarts == 0 && staleSoftTargets == 0
            && invalidStartEvents == 0 && unkEffectTokens == 0 ? 0 : 1;
    }
}
