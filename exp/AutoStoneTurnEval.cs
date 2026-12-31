using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

internal static partial class TurnValueExperiment
{
    private static bool IsProjectedFor(HistoryFacts history, Controller owner) =>
        history.IsProjected && history.ProjectionOwner == owner.Id;

    // Only the features below can read the matching owner's ledger without reprojecting.
    private static (HistoryFacts History, HashSet<int> Hidden) ReadableAutoHistory(Game game, Controller owner)
    {
        var history = game.HistoryFacts;
        if (!IsProjectedFor(history, owner))
            return (history.ProjectForFairView(game, owner.PlayerId), null);
        var hidden = new HashSet<int>();
        HistoryFacts.CollectHiddenForFairView(game, owner, hidden);
        return (history, hidden);
    }

    private static bool IsOpponentDeckPlay(CardPlayedFact fact, Controller owner) =>
        fact.ControllerId == owner.Opponent.Id && fact.DefinitionKnown && fact.OriginKnown && fact.StartedInDeck;

    private static string[] CollectOpponentPlays(HistoryFacts history, Controller owner, HashSet<int> hidden)
    {
        HashSet<int> seen = null;
        List<string> cards = null;
        for (int i = 0, count = history.Count; i < count; i++)
        {
            if (history.RecordAt(i + 1L) is not CardPlayedFact play || !IsOpponentDeckPlay(play, owner) ||
                hidden?.Contains(play.EntityId) == true)
                continue;
            if ((seen ??= []).Add(play.EntityId))
                (cards ??= []).Add(Cards.FromAssetId(play.DbfId).Id);
        }
        return cards?.ToArray() ?? [];
    }

    private struct AutoHistoryProgress
    {
        internal int DrSummons, SpellsCast, SchoolMask, MinionsDied, DrDied, RafaamMask;
    }

    private static int RafaamBit(CardPlayedFact play)
    {
        if (!play.DefinitionKnown) return 0;
        string id = play.Definition.ReadDefinition().Id;
        return id is { Length: 10 } && id[9] is >= '1' and <= '9' && id.StartsWith("TIME_005t", StringComparison.Ordinal)
            ? 1 << (id[9] - '1') : 0;
    }

    private static void ReadHistoryProgress(HistoryFacts history, Controller owner, HashSet<int> hidden,
        int start, ref AutoHistoryProgress own, ref AutoHistoryProgress enemy, bool checkResidence = false)
    {
        int ownId = owner.Id, enemyId = owner.Opponent.Id;
        for (int i = start, count = history.Count; i < count; i++)
        {
            var fact = history.RecordAt(i + 1L);
            int id = fact.ControllerId;
            if (id != ownId && id != enemyId) continue;
            ref var progress = ref (id == ownId ? ref own : ref enemy);
            switch (fact)
            {
                case CardPlayedFact play:
                    int bit = RafaamBit(play);
                    if (bit != 0 && !HistoryFacts.IsPrivateDefinition(play, owner, IsHidden(play.EntityId)))
                        progress.RafaamMask |= bit;
                    break;
                case SpellCastFact cast:
                    progress.SpellsCast++;
                    int school = cast.SpellSchool;
                    if (IsHidden(cast.EntityId))
                        school = HistoryFacts.IsPrivateDefinition(cast, owner, true)
                            ? 0 : cast.Definition.ReadDefinition()[GameTag.SPELL_SCHOOL];
                    if (school is > 0 and < 32) progress.SchoolMask |= 1 << school;
                    break;
                case MinionDiedFact death:
                    progress.MinionsDied++;
                    if (IsVisibleDeathrattle(death)) progress.DrDied++;
                    break;
                case MinionSummonedFact summon:
                    if (IsVisibleDeathrattle(summon)) progress.DrSummons++;
                    break;
            }
        }

        bool IsHidden(int id) => checkResidence
            ? HistoryFacts.IsHiddenInFairView(owner.Game, owner, id) : hidden?.Contains(id) == true;

        bool IsVisibleDeathrattle(HistoryCardFact fact) =>
            fact.DefinitionKnown && Cards.FromAssetId(fact.DbfId)?.Deathrattle == true &&
            !HistoryFacts.IsPrivateDefinition(fact, owner, IsHidden(fact.EntityId));
    }

    private readonly record struct AutoTemporalHistory(int OppPlays, int OwnPlays, double MaxPosterior);

    private sealed class TurnEvalCache
    {
        private readonly HistoryFacts rootHistory;
        private readonly int rootCount, rootTurn, ownerId;
        private readonly CardClass opponentClass;
        private readonly HashSet<int> sensitiveIds = [];
        private readonly HashSet<int> hidden = [];
        private readonly bool rootReusable;
        private readonly string[] rootOppPlayed;
        private readonly CountAtom[] rootOppPlayedAtoms;
        private readonly double rootMaxPosterior;
        [ThreadStatic] private static (FairCard Card, Card Definition, AutoToken Token, bool Affordable)[] tokenCacheScratch;
        private (FairCard Card, Card Definition, AutoToken Token, bool Affordable)[] tokens;
        // Entries are immutable snapshots. Eviction never overwrites vectors
        // retained by another search or a recorded sibling.
        [ThreadStatic] private static float[][] attributeArrays;
        private float[][] featureArrays;
        internal readonly Dictionary<(string Id, int Zone, int Slot, int Kind, int Flags, int First, int Second, int Third, int ExtraBits), AutoToken> EffectTokens = new();
        internal readonly EndpointCardInterner EndpointCards = EndpointCardInterner.Rent();
        internal AutoToken OwnHeroToken, EnemyHeroToken;
        private readonly (int Opp, int Own) recentThisTurn, recentNextTurn;
        private readonly AutoHistoryProgress rootOwnProgressBase, rootEnemyProgressBase;
        private readonly Dictionary<IReadOnlyDictionary<string, int>, CountAtom[]> ownDeckAtoms =
            new(ReferenceEqualityComparer.Instance);

        private const int TokenCacheSize = 1024;
        private const int FeatureCacheSize = 512;

        internal float[] Features(ReadOnlySpan<float> values)
        {
            var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(values);
            var hash = new HashCode();
            hash.AddBytes(bytes);
            var cache = values.Length == AutoTokAttrDim
                ? attributeArrays ??= new float[FeatureCacheSize][]
                : featureArrays ??= new float[FeatureCacheSize][];
            int index = hash.ToHashCode() & (FeatureCacheSize - 1);
            var candidate = cache[index];
            if (candidate != null && bytes.SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(candidate.AsSpan())))
                return candidate;
            return cache[index] = values.ToArray();
        }
        private static int TokenIndex(FairCard card, int zone, int slot, bool affordable) =>
            (System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(card) ^ (zone * 127 + slot * 17) ^
                (affordable ? 512 : 0)) & (TokenCacheSize - 1);

        internal AutoToken FindToken(FairCard card, Card definition, int zone, int slot, bool affordable)
        {
            if (tokens == null) return null;
            ref var entry = ref tokens[TokenIndex(card, zone, slot, affordable)];
            return ReferenceEquals(entry.Card, card) && ReferenceEquals(entry.Definition, definition) &&
                entry.Affordable == affordable && entry.Token.Zone == zone && entry.Token.Slot == slot
                ? entry.Token : null;
        }

        internal void CacheToken(FairCard card, Card definition, AutoToken token, bool affordable)
        {
            if (tokens == null)
            {
                tokens = tokenCacheScratch ?? new (FairCard, Card, AutoToken, bool)[TokenCacheSize];
                tokenCacheScratch = null;
            }
            tokens[TokenIndex(card, token.Zone, token.Slot, affordable)] = (card, definition, token, affordable);
        }

        internal void ReleaseTokens()
        {
            EndpointCards.Release();
            if (tokens == null) return;
            Array.Clear(tokens, 0, tokens.Length);
            tokenCacheScratch = tokens;
            tokens = null;
        }

        internal TurnEvalCache(FairBotState root, Controller owner, string[] liveOppPlayed, BrainOptions brain)
        {
            var game = root.FingerprintGame;
            // World materialization can append residence records for the sampled deck slots.
            rootHistory = root.SharedHistoryPrefix ?? game.HistoryFacts;
            rootCount = rootHistory.Count;
            rootTurn = game.Turn;
            ownerId = owner.Id;
            opponentClass = owner.Opponent.BaseClass;
            if (!IsProjectedFor(rootHistory, owner)) return;

            HistoryFacts.CollectHiddenForFairView(game, owner, hidden);
            for (int i = 0; i < rootCount; i++)
            {
                var fact = rootHistory.RecordAt(i + 1L);
                if (fact is CardPlayedFact play)
                {
                    CountRecent(play, rootTurn, owner, ref recentThisTurn);
                    CountRecent(play, rootTurn + 1, owner, ref recentNextTurn);
                    if (IsOpponentDeckPlay(play, owner) || play.ControllerId == owner.Opponent.Id && RafaamBit(play) != 0)
                        sensitiveIds.Add(play.EntityId);
                }
                // A previously public identity can return to a hidden zone during a simulated action.
                else if (fact is SpellCastFact { DefinitionKnown: true } cast &&
                    (cast.ControllerId != ownerId && cast.SpellSchool != 0 ||
                     cast.SpellSchool != cast.Definition.ReadDefinition()[GameTag.SPELL_SCHOOL]))
                    sensitiveIds.Add(cast.EntityId);
                else if (fact.ControllerId != ownerId && fact is HistoryCardFact { DefinitionKnown: true } card &&
                    fact is MinionSummonedFact or MinionDiedFact && Cards.FromAssetId(card.DbfId)?.Deathrattle == true)
                    sensitiveIds.Add(card.EntityId);
            }
            rootReusable = !hidden.Overlaps(sensitiveIds);
            if (!rootReusable) return;

            rootOppPlayed = WithLivePlays(CollectOpponentPlays(rootHistory, owner, hidden), liveOppPlayed);
            rootOppPlayedAtoms = AutoCounts(rootOppPlayed);
            rootMaxPosterior = MaxDeckPosterior(opponentClass, rootOppPlayed, brain);
            ReadHistoryProgress(rootHistory, owner, hidden, 0, ref rootOwnProgressBase, ref rootEnemyProgressBase);
        }

        internal bool TryRead(Game game, Controller owner, out string[] played, out CountAtom[] playedAtoms,
            out AutoTemporalHistory? temporal, out (AutoHistoryProgress Own, AutoHistoryProgress Enemy) progress)
        {
            played = null;
            playedAtoms = null;
            temporal = null;
            progress = default;
            var history = game.HistoryFacts;
            if (!rootReusable || owner.Id != ownerId || !IsProjectedFor(history, owner) ||
                game.Turn < rootTurn || game.Turn > rootTurn + 1 || !history.SharesPrefix(rootHistory, rootCount))
                return false;

            foreach (int id in sensitiveIds)
                if (HistoryFacts.IsHiddenInFairView(game, owner, id)) return false;
            var recent = game.Turn == rootTurn ? recentThisTurn : recentNextTurn;
            bool newOpponentPlay = false;
            for (int i = rootCount, count = history.Count; i < count; i++)
                if (history.RecordAt(i + 1L) is CardPlayedFact play)
                {
                    CountRecent(play, game.Turn, owner, ref recent);
                    if (IsOpponentDeckPlay(play, owner) && !HistoryFacts.IsHiddenInFairView(game, owner, play.EntityId))
                        newOpponentPlay = true;
                }
            progress = (rootOwnProgressBase, rootEnemyProgressBase);
            ReadHistoryProgress(history, owner, null, rootCount, ref progress.Own, ref progress.Enemy, checkResidence: true);
            if (!newOpponentPlay)
            {
                played = rootOppPlayed;
                playedAtoms = rootOppPlayedAtoms;
                if (owner.Opponent.BaseClass == opponentClass)
                    temporal = new AutoTemporalHistory(recent.Opp, recent.Own, rootMaxPosterior);
            }
            return true;
        }

        internal CountAtom[] OwnDeckAtoms(IReadOnlyDictionary<string, int> knowledge, bool sorted)
        {
            if (!ownDeckAtoms.TryGetValue(knowledge, out var atoms))
                ownDeckAtoms.Add(knowledge, atoms = EncodeOwnDeck(knowledge, sorted));
            return atoms;
        }

        private static void CountRecent(CardPlayedFact fact, int turn, Controller owner, ref (int Opp, int Own) counts)
        {
            if (fact.Turn < Math.Max(1, turn - 2) || fact.Turn >= turn) return;
            if (fact.ControllerId == owner.Id) counts.Own++;
            else if (fact.ControllerId == owner.Opponent.Id) counts.Opp++;
        }
    }

    private static string[] WithLivePlays(string[] simulated, string[] live) =>
        live == null ? simulated : simulated.Length == 0 ? live : live.Concat(simulated).ToArray();

    private static CountAtom[] EncodeOwnDeck(IReadOnlyDictionary<string, int> knowledge, bool sorted = false)
    {
        if (knowledge.Count == 0) return [];
        if (!sorted)
            return knowledge.Where(kv => kv.Value > 0).OrderBy(kv => kv.Key, StringComparer.Ordinal)
                .Select(kv => new CountAtom(kv.Key, kv.Value)).ToArray();

        var atoms = new CountAtom[knowledge.Count];
        int count = 0;
        foreach (var (id, copies) in knowledge)
            if (copies > 0) atoms[count++] = new CountAtom(id, copies);
        if (count != atoms.Length) Array.Resize(ref atoms, count);
        return atoms;
    }

    private sealed partial class AutoStoneSeatPolicy
    {
        private TurnEvalCache turnEvalCache;

        private TurnEvalScope CacheTurnEvaluation(FairBotState root)
        {
            var prior = turnEvalCache;
            turnEvalCache = root?.CanExpand == true
                ? new TurnEvalCache(root, Seat(root.FingerprintGame, actor), liveOppPlayed, trace.Brain)
                : null;
            return new TurnEvalScope(this, prior);
        }

        private readonly struct TurnEvalScope(AutoStoneSeatPolicy policy, TurnEvalCache prior) : IDisposable
        {
            public void Dispose()
            {
                policy.turnEvalCache?.ReleaseTokens();
                policy.turnEvalCache = prior;
            }
        }
    }
}
