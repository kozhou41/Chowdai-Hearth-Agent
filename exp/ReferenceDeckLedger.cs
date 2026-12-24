// Full-rescan oracle from e00ef79. Only the immutable replay routine is shared with the incremental path.
using static OwnDeckLedger;
using EngineGame = SabberStoneCore.Model.Game;
using EngineController = SabberStoneCore.Model.Entities.Controller;
using EngineZone = SabberStoneCore.Enums.Zone;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

// Observation memory contains definitions seen by this player, never a hidden-zone snapshot.
internal sealed class ReferenceDeckLedger
{
    // CloneExact shares immutable fact objects but intentionally drops presentation history.
    private static readonly ConditionalWeakTable<HistoryFact, Dictionary<int, ReferenceDeckLedger>> observations
        = new ConditionalWeakTable<HistoryFact, Dictionary<int, ReferenceDeckLedger>>();
    private readonly HistoryFact first, last;
    private readonly int owner;
    private readonly int powerHistoryCount;
    private readonly bool hadChoice;
    private readonly WeakReference<EngineGame> observedGame;
    private readonly Dictionary<int, string> definitions;
    private readonly Dictionary<long, string> moveDefinitions;
    private readonly HashSet<long> neutralTransforms;
    private sealed record FairStart(long Sequence, Slot[] Cards);
    private readonly FairStart fairStart;
    internal bool Matches(Dictionary<int, string> observed, Dictionary<long, string> frozen, HashSet<long> transforms) =>
        observed.Count == definitions.Count && definitions.All(pair => observed.TryGetValue(pair.Key, out var value) && value == pair.Value)
        && frozen.Count == moveDefinitions.Count && moveDefinitions.All(pair => frozen.TryGetValue(pair.Key, out var value) && value == pair.Value)
        && neutralTransforms.SetEquals(transforms);
    private ReferenceDeckLedger(EngineGame game, EngineController player, HistoryFact first, HistoryFact last,
        Dictionary<int, string> definitions, Dictionary<long, string> moveDefinitions, HashSet<long> neutralTransforms,
        FairStart fairStart = null)
    {
        this.first = first;
        this.last = last;
        owner = player.Id;
        powerHistoryCount = game.PowerHistory?.Full.Count ?? 0;
        hadChoice = player.Choice != null;
        observedGame = new WeakReference<EngineGame>(game);
        this.definitions = definitions;
        this.moveDefinitions = moveDefinitions;
        this.neutralTransforms = neutralTransforms;
        this.fairStart = fairStart;
    }

    // Projection replaces masked actors and creates synthetic residences. Start with
    // the remaining multiset, then replay only real movements after that boundary.
    internal ReferenceDeckLedger AtFairRoot(EngineGame game, EngineController player, IReadOnlyDictionary<string, int> known)
    {
        var bag = known.OrderBy(p => p.Key, StringComparer.Ordinal)
            .SelectMany(p => Enumerable.Repeat(new Slot(p.Key, true), p.Value)).ToList();
        while (bag.Count < player.DeckZone.Count) bag.Add(default);
        return new ReferenceDeckLedger(game, player, first, last, definitions, moveDefinitions, neutralTransforms,
            new FairStart(last?.Sequence ?? 0, bag.ToArray()));
    }

    internal static ReferenceDeckLedger Observe(EngineGame game, EngineController player, ReferenceDeckLedger previous)
    {
        var first = game.HistoryFacts.FirstRecord;
        var last = game.HistoryFacts.LastRecord;
        int packetCount = game.PowerHistory?.Full.Count ?? 0;
        // Forks can share facts while carrying different visible entities or presentation history.
        bool Matches(ReferenceDeckLedger ledger) => ledger != null && last != null && ledger.owner == player.Id
            && ReferenceEquals(ledger.first, first) && ReferenceEquals(ledger.last, last)
            && ledger.powerHistoryCount == packetCount && !ledger.hadChoice && player.Choice == null
            && ledger.observedGame.TryGetTarget(out var observed) && ReferenceEquals(game, observed);
        if (Matches(previous)) return previous;
        Dictionary<int, ReferenceDeckLedger> remembered = last == null ? null : observations.GetValue(last, _ => new Dictionary<int, ReferenceDeckLedger>());
        ReferenceDeckLedger inherited = null;
        if (remembered != null) lock (remembered) remembered.TryGetValue(player.Id, out inherited);
        if (Matches(inherited)) return inherited;
        var facts = game.HistoryFacts.Records;
        if (previous == null || !ReferenceEquals(previous.first, first) || previous.owner != player.Id
            || !facts.Contains(previous.last)) previous = inherited;
        bool same = previous != null && previous.owner == player.Id && ReferenceEquals(previous.first, first);
        var definitions = same ? new Dictionary<int, string>(previous.definitions) : new Dictionary<int, string>();
        if (inherited != null)
            foreach (var pair in inherited.definitions)
                definitions[pair.Key] = pair.Value;
        var frozen = same ? new Dictionary<long, string>(previous.moveDefinitions) : new Dictionary<long, string>();
        if (inherited != null) foreach (var pair in inherited.moveDefinitions) if (!frozen.ContainsKey(pair.Key)) frozen.Add(pair.Key, pair.Value);
        var transforms = same ? new HashSet<long>(previous.neutralTransforms) : new HashSet<long>();
        if (inherited != null) transforms.UnionWith(inherited.neutralTransforms);
        var plays = facts.OfType<CardPlayedFact>().Where(f => f.ControllerId == player.Id).ToLookup(f => f.EntityId);
        var playCounts = new Dictionary<int, int>();
        CardPlayedFact currentPlay = null;
        var deckMoves = facts.OfType<ResidenceChangedFact>().Where(f => f.ControllerId == player.Id && f.Zone == EngineZone.DECK).ToLookup(f => f.EntityId);
        var hand = facts.OfType<HandEnteredFact>().Where(f => f.ControllerId == player.Id).ToLookup(f => f.EntityId);
        void Remember(int id, string definition)
        {
            if (string.IsNullOrEmpty(definition)) return;
            definitions[id] = definition;
        }
        // SHOW precedes HAND for generated cards. Read the frozen definition only once admission makes it visible.
        var snapshots = new Dictionary<int, PowerHistoryEntity>();
        var visibleSnapshots = new HashSet<int>();
        var zones = new Dictionary<int, int>();
        var arrivals = new Dictionary<int, int>();
        var deckArrivals = new Dictionary<int, int>();
        var revealedArrivals = new Dictionary<int, long>();
        var tentativeArrivals = new HashSet<long>();
        void ObserveDeck(int id, bool entered, bool visible)
        {
            int index = deckArrivals.TryGetValue(id, out int count) ? count : 0;
            if (!entered) index = Math.Max(0, index - 1);
            var arrival = deckMoves[id].Where(f => f.Entered).Skip(index).FirstOrDefault();
            if (arrival != null && visible && snapshots.TryGetValue(id, out var snapshot) && !string.IsNullOrEmpty(snapshot.Name))
            {
                if (!entered) revealedArrivals[id] = arrival.Sequence;
                if (!frozen.ContainsKey(arrival.Sequence))
                {
                    frozen.Add(arrival.Sequence, snapshot.Name);
                    if (!entered) tentativeArrivals.Add(arrival.Sequence);
                }
                Remember(id, snapshot.Name);
            }
            if (entered) { deckArrivals[id] = index + 1; visibleSnapshots.Remove(id); }
        }
        void ObserveHand(int id, bool entered)
        {
            if (!snapshots.TryGetValue(id, out var snapshot)) return;
            int index = arrivals.TryGetValue(id, out int count) ? count : 0;
            if (!entered) index = Math.Max(0, index - 1);
            var arrival = hand[id].Skip(index).FirstOrDefault();
            if (arrival == null) return;
            Remember(id, snapshot.Name);
            visibleSnapshots.Add(id);
            if (entered)
            {
                var departure = deckMoves[id].LastOrDefault(f => !f.Entered && f.Sequence < arrival.Sequence);
                if (departure != null && !string.IsNullOrEmpty(snapshot.Name) && !frozen.ContainsKey(departure.Sequence))
                    frozen.Add(departure.Sequence, snapshot.Name);
            }
            if (entered) arrivals[id] = index + 1;
        }
        foreach (var entry in game.PowerHistory?.Full ?? Enumerable.Empty<IPowerHistoryEntry>())
        {
            if (entry is PowerHistoryBlockStart block)
            {
                // An automatic play (Fyrakk's casts, autoplay) is not one of the deck's card plays.
                if (block.BlockType == BlockType.PLAY && !(block is PowerHistoryEffectPlayStart))
                {
                    int index = playCounts.TryGetValue(block.Source, out int count) ? count : 0;
                    currentPlay = plays[block.Source].Skip(index).FirstOrDefault();
                    playCounts[block.Source] = index + 1;
                }
                // dbf 116495 is EDR_873, Envoy of the Glade: its Battlecry turns the Neutral cards in its player's deck
                // into Druid cards in place, without revealing which. The ledger can no longer track those entries by
                // identity, so it keeps a "?druid" slot and later matches a departing card only against the Druid pool
                // for this dbf.
                // Observe activation, not CHANGE_ENTITY targets/definitions or an unsuccessful play.
                if (block.BlockType == BlockType.POWER && currentPlay != null && block.Source == currentPlay.EntityId
                    && currentPlay.DefinitionKnown && currentPlay.DbfId == 116495) transforms.Add(currentPlay.Sequence);
            }
            var snapshot = (entry as PowerHistoryShowEntity)?.Entity ?? (entry as PowerHistoryFullEntity)?.Entity
                ?? (entry as PowerHistoryChangeEntity)?.Entity;
            if (entry is PowerHistoryChangeEntity transformed && snapshots.TryGetValue(transformed.Entity.Id, out var priorSnapshot))
            {
                snapshot = new PowerHistoryEntity { Id = transformed.Entity.Id, Name = transformed.CardId,
                    Tags = new Dictionary<GameTag, int>(priorSnapshot.Tags) };
                foreach (var tag in transformed.Entity.Tags) snapshot.Tags[tag.Key] = tag.Value;
                if (zones.TryGetValue(snapshot.Id, out int currentZone)) snapshot.Tags[GameTag.ZONE] = currentZone;
            }
            if (snapshot != null)
            {
                if (!snapshot.Tags.TryGetValue(GameTag.CONTROLLER, out int controller) || controller != player.PlayerId)
                { snapshots.Remove(snapshot.Id); zones.Remove(snapshot.Id); visibleSnapshots.Remove(snapshot.Id); continue; }
                snapshots[snapshot.Id] = snapshot;
                if (snapshot.Tags.TryGetValue(GameTag.ZONE, out int zone))
                {
                    if (zone == (int)EngineZone.HAND) ObserveHand(snapshot.Id, !zones.TryGetValue(snapshot.Id, out int old) || old != zone);
                    if (zone == (int)EngineZone.DECK)
                        ObserveDeck(snapshot.Id, !zones.TryGetValue(snapshot.Id, out int prior) || prior != zone,
                            entry is PowerHistoryShowEntity && (!snapshot.Tags.TryGetValue(SabberStoneCore.Actions.Generic.PrivateDecisionOfferTag, out int privateOwner) || privateOwner == 0)
                            && (!snapshot.Tags.TryGetValue(SabberStoneCore.Actions.PayloadRules.Stored, out int stored) || stored == 0));
                    zones[snapshot.Id] = zone;
                }
            }
            else if (entry is PowerHistoryTagChange change)
            {
                if (change.Tag == GameTag.CONTROLLER && change.Value != player.PlayerId)
                { snapshots.Remove(change.EntityId); zones.Remove(change.EntityId); visibleSnapshots.Remove(change.EntityId); }
                if (change.Tag == GameTag.ZONE && snapshots.ContainsKey(change.EntityId))
                {
                    if (zones.TryGetValue(change.EntityId, out int origin) && origin == (int)EngineZone.DECK
                        && (change.Value == (int)EngineZone.GRAVEYARD || change.Value == (int)EngineZone.REMOVEDFROMGAME))
                    {
                        var departure = deckMoves[change.EntityId].Where(f => !f.Entered)
                            .Skip(Math.Max(0, (deckArrivals.TryGetValue(change.EntityId, out int count) ? count : 0) - 1)).FirstOrDefault();
                        // The public SHOW immediately before this exit describes the burn, not its old insertion.
                        if (departure != null && revealedArrivals.TryGetValue(change.EntityId, out long arrival))
                        {
                            if (tentativeArrivals.Remove(arrival)) frozen.Remove(arrival);
                            if (!frozen.ContainsKey(departure.Sequence)) frozen.Add(departure.Sequence, snapshots[change.EntityId].Name);
                        }
                    }
                    if (change.Value == (int)EngineZone.HAND && (!zones.TryGetValue(change.EntityId, out int old) || old != change.Value))
                        ObserveHand(change.EntityId, true);
                    if (change.Value == (int)EngineZone.DECK && (!zones.TryGetValue(change.EntityId, out int prior) || prior != change.Value))
                        ObserveDeck(change.EntityId, true, visibleSnapshots.Contains(change.EntityId));
                    zones[change.EntityId] = change.Value;
                }
            }
        }
        foreach (var fact in facts.OfType<HistoryCardFact>().Where(f => f.ControllerId == player.Id && f.DefinitionKnown))
            Remember(fact.EntityId, Cards.FromAssetId(fact.DbfId).Id);
        // Snapshot-only callers can recover visible cards; absent observations stay unknown.
        foreach (var actor in player.HandZone.Concat(player.BoardZone.Slots).Concat(player.GraveyardZone))
            Remember(actor.Id, actor.Card.Id);
        foreach (int id in player.Choice?.Choices ?? new List<int>())
        {
            var offer = game.IdEntityDic[id];
            Remember(id, offer.Card.Id);
            int bound = offer[SabberStoneCore.Actions.DiscoverRealRules.BoundEntity];
            if (bound != 0) Remember(bound, offer.Card.Id);
        }
        // Offers can be shuffled without a HAND packet. Freeze the last observation before that move,
        // so a later draw/transform cannot rewrite the insertion either.
        if (same && previous.last != null)
        {
            var residences = facts.OfType<ResidenceChangedFact>().ToLookup(f => f.EntityId);
            foreach (var move in deckMoves.SelectMany(group => group).Where(f => f.Entered && f.Sequence > previous.last.Sequence))
            {
                var origin = residences[move.EntityId].LastOrDefault(f => f.Sequence < move.Sequence);
                if (!frozen.ContainsKey(move.Sequence) && (origin == null || origin.ControllerId == player.Id)
                    && previous.definitions.TryGetValue(move.EntityId, out string definition)) frozen.Add(move.Sequence, definition);
            }
        }
        var result = new ReferenceDeckLedger(game, player, first, last, definitions, frozen, transforms, same ? previous.fairStart : null);
        if (remembered != null) lock (remembered) remembered[player.Id] = result;
        return result;
    }

    internal PreparedDeckSample Prepare(EngineGame game, EngineController player)
    {
        var initialBag = fairStart?.Cards ?? player.DeckCards.Select(c => new Slot(string.IsNullOrEmpty(c.Id) ? null : c.Id, true)).ToArray();
        var facts = game.HistoryFacts.Records;
        var operations = new List<HistoryFact>();
        var moved = new HashSet<int>();
        long openingEnd = long.MaxValue;
        int initial = player.DeckCards.Count;
        foreach (var fact in facts)
        {
            if (fairStart != null && fact.Sequence <= fairStart.Sequence) continue;
            if (fact is ResidenceChangedFact move && move.ControllerId == player.Id && move.Zone == EngineZone.DECK)
            {
                if (move.Entered && move.Turn == 0 && initial > 0) { initial--; continue; }
                operations.Add(move);
                moved.Add(move.EntityId);
            }
            else if (fact is CardPlayedFact && neutralTransforms.Contains(fact.Sequence)) operations.Add(fact);
            else if (fact is TurnStartedFact && openingEnd == long.MaxValue) openingEnd = fact.Sequence;
        }
        var residences = moved.Count == 0 ? null : facts.OfType<ResidenceChangedFact>().Where(f => moved.Contains(f.EntityId)).ToLookup(f => f.EntityId);
        var publicCards = moved.Count == 0 ? null : facts.OfType<HistoryCardFact>()
            .Where(f => f.ControllerId == player.Id && f.DefinitionKnown && moved.Contains(f.EntityId)).ToLookup(f => f.EntityId);
        // Hogger's declared copies are known from the decklist, including originals already drawn at game start.
        var copies = player.DeckCards.Where(c => c.Id == "JAIL_384").SelectMany(_ =>
            player.DeckCards.Where(c => c.Id != "JAIL_384" && c[GameTag.ELITE] == 1)).Select(c => c.Id).OrderBy(id => id, StringComparer.Ordinal).ToArray();
        var startCopies = copies.Length == 0 ? null : new HashSet<long>(operations.OfType<ResidenceChangedFact>()
            .Where(f => f.Entered && f.Sequence < openingEnd).Reverse().Take(copies.Length).Select(f => f.Sequence));
        int copy = 0;
        var prepared = new List<DeckOperation>(operations.Count);
        // The owner sees whether its own observed cards were created; unobserved cards never read an origin.
        bool Original(int entity) => game.HistoryFacts.Query.KnownOrigin(entity, player.Id) == true;
        foreach (var operation in operations)
        {
            if (operation is CardPlayedFact)
            {
                // Envoy's public battlecry changes neutral slots, but never reveals their replacement identities.
                prepared.Add(new DeckOperation(DeckOperationKind.Transform, default, false));
                continue;
            }
            var move = (ResidenceChangedFact)operation;
            if (move.Entered)
            {
                Slot slot;
                if (startCopies?.Contains(move.Sequence) == true) slot = new Slot(copies[copy++], Original(move.EntityId));
                else
                {
                    var previousResidence = residences[move.EntityId].LastOrDefault(f => f.Sequence < move.Sequence);
                    var previousAppearance = publicCards[move.EntityId].LastOrDefault(f => f.Sequence < move.Sequence);
                    bool hiddenSource = previousResidence != null && previousResidence.ControllerId != player.Id
                        && (previousAppearance == null || previousAppearance.Sequence < previousResidence.Sequence);
                    string definition = moveDefinitions.TryGetValue(move.Sequence, out string addition) ? addition
                        : !hiddenSource && previousAppearance != null ? Cards.FromAssetId(previousAppearance.DbfId).Id : null;
                    slot = new Slot(definition, definition != null && Original(move.EntityId));
                }
                prepared.Add(new DeckOperation(DeckOperationKind.Add, slot, false));
                continue;
            }
            var destination = residences[move.EntityId].FirstOrDefault(f => f.Sequence > move.Sequence);
            var appearance = publicCards[move.EntityId].FirstOrDefault(f => f.Sequence > move.Sequence);
            // A later return from an opponent's private zone cannot identify an earlier secret removal.
            bool observed = destination != null && destination.Entered && destination.Zone == EngineZone.HAND && destination.ControllerId == player.Id
                || appearance != null && (destination == null || appearance.Sequence < destination.Sequence)
                || destination == null && player.GraveyardZone.Any(c => c.Id == move.EntityId);
            string departure = moveDefinitions.TryGetValue(move.Sequence, out string frozenDeparture) ? frozenDeparture
                : appearance != null && (destination == null || appearance.Sequence < destination.Sequence) ? Cards.FromAssetId(appearance.DbfId).Id : null;
            if (fairStart != null && observed && departure == null && move.EntityId != 0)
                definitions.TryGetValue(move.EntityId, out departure);
            bool departed = departure != null && Original(move.EntityId);
            bool known = (observed || moveDefinitions.ContainsKey(move.Sequence)) && departure != null;
            bool retained = game.IdEntityDic.TryGetValue(move.EntityId, out var actor)
                && actor.Zone == player.SetasideZone && SabberStoneCore.Actions.PayloadRules.IsStored(actor);
            prepared.Add(new DeckOperation(DeckOperationKind.Remove, new Slot(known ? departure : null, departed), retained));
        }
        var druidPool = neutralTransforms.Count == 0 ? null : OfflineCardPools.Candidates(game, player.BaseClass,
            new OfflinePoolFilter(classMode: PoolClassMode.Exact, exactClass: CardClass.DRUID), 116495);
        return new PreparedDeckSample(initialBag, prepared.ToArray(), player.DeckZone.Count, druidPool);
    }
}
