#if ENGINE_SOURCE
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
internal sealed class OwnDeckLedger
{
    // CloneExact shares immutable fact objects but intentionally drops presentation history.
    private static readonly ConditionalWeakTable<HistoryFact, Dictionary<int, OwnDeckLedger>> observations
        = new ConditionalWeakTable<HistoryFact, Dictionary<int, OwnDeckLedger>>();
    // Independently sampled worlds can have identical last facts but different private hands.
    // Within a projection only an explicit fork carries its parent's observation snapshot.
    private static readonly ConditionalWeakTable<HistoryFacts, Dictionary<int, OwnDeckLedger>> projections
        = new ConditionalWeakTable<HistoryFacts, Dictionary<int, OwnDeckLedger>>();

    // Facts are immutable across exact forks. A version owns its dictionary heads and deck
    // timeline until publication. An append copies only the containers that it changes.
    private sealed class FactIndex
    {
        private sealed record Entry(HistoryFact Fact, Entry Older);
        private readonly Dictionary<int, Entry> entities;
        internal readonly List<HistoryFact> Timeline;
        internal readonly Dictionary<int, string> PublicDefinitions;
        internal readonly int Count;
        internal readonly int ProjectionOwner;
        private readonly int owner;

        internal FactIndex(HistoryFacts facts, int owner, FactIndex prefix, ref PacketCursor packets)
        {
            this.owner = owner;
            Count = facts.Count;
            ProjectionOwner = facts.ProjectionOwner;
            entities = prefix?.entities ?? new Dictionary<int, Entry>();
            Timeline = prefix?.Timeline ?? new List<HistoryFact>();
            PublicDefinitions = prefix?.PublicDefinitions ?? new Dictionary<int, string>();
            for (int i = prefix?.Count ?? 0; i < Count; ++i)
            {
                var fact = facts.RecordAt(i + 1L);
                if (fact is TurnStartedFact ||
                    fact is ResidenceChangedFact deck && deck.ControllerId == owner && deck.Zone == EngineZone.DECK ||
                    fact is CardPlayedFact play && play.ControllerId == owner && play.DefinitionKnown && play.DbfId == 116495)
                {
                    if (Timeline == prefix?.Timeline) Timeline = new List<HistoryFact>(Timeline);
                    Timeline.Add(fact);
                }

                int id;
                if (fact is ResidenceChangedFact residence) id = residence.EntityId;
                else if (fact.ControllerId != owner) continue;
                else if (fact is HandEnteredFact hand) id = hand.EntityId;
                else if (fact is HistoryCardFact card)
                {
                    id = card.EntityId;
                    if (card.DefinitionKnown)
                    {
                        if (PublicDefinitions == prefix?.PublicDefinitions)
                            PublicDefinitions = new Dictionary<int, string>(PublicDefinitions);
                        string name = Cards.FromAssetId(card.DbfId).Id;
                        if (!string.IsNullOrEmpty(name)) PublicDefinitions[id] = name;
                    }
                    else if (!(fact is CardPlayedFact)) continue;
                }
                else continue;
                // A suspended task can emit SHOW before its matching admission fact arrives.
                // Reconcile only when a later fact might change a previously missed match.
                if (packets?.Missing != null && fact.ControllerId == owner &&
                    (!(fact is ResidenceChangedFact move) || move.Zone == EngineZone.DECK) &&
                    packets.Missing.Contains((id, fact.GetType(), fact is ResidenceChangedFact { Entered: true })))
                    packets = null;
                if (entities == prefix?.entities) entities = new Dictionary<int, Entry>(entities);
                entities.TryGetValue(id, out var older);
                entities[id] = new Entry(fact, older);
            }
        }

        // Nearest visible definition or residence on the specified side of a movement.
        internal T Adjacent<T>(int id, long sequence, bool after = false) where T : HistoryFact
        {
            entities.TryGetValue(id, out var entry);
            T next = null;
            for (; entry != null; entry = entry.Older)
            {
                if (after && entry.Fact.Sequence <= sequence) break;
                if (!(entry.Fact is T match) || match is HistoryCardFact card && !card.DefinitionKnown) continue;
                if (after) next = match;
                else if (match.Sequence < sequence) return match;
            }
            return next;
        }

        internal ResidenceChangedFact DepartureBefore(int id, long sequence)
        {
            entities.TryGetValue(id, out var entry);
            for (; entry != null; entry = entry.Older)
                if (entry.Fact is ResidenceChangedFact move && move.ControllerId == owner && !move.Entered
                    && move.Zone == EngineZone.DECK && move.Sequence < sequence) return move;
            return null;
        }

        // Packet ordinals are oldest first. Most entities have one or two matching entries.
        internal T Nth<T>(int id, int index, PacketCursor packets, bool entered = false) where T : HistoryFact
        {
            entities.TryGetValue(id, out var head);
            int count = 0;
            for (var entry = head; entry != null; entry = entry.Older)
                if (Matches(entry.Fact)) ++count;
            for (var entry = head; entry != null; entry = entry.Older)
                if (Matches(entry.Fact) && --count == index) return (T)entry.Fact;
            (packets.Missing ??= new HashSet<(int, System.Type, bool)>()).Add((id, typeof(T), entered));
            return null;

            bool Matches(HistoryFact fact) => fact is T && (!(fact is ResidenceChangedFact move)
                || move.ControllerId == owner && move.Zone == EngineZone.DECK && move.Entered == entered);
        }
    }

    // This scratch cursor is exclusively moved to the next observation of the same game.
    // Forks get a fresh cursor because CloneExact starts a new packet log even with history on.
    private sealed class PacketCursor
    {
        internal readonly Dictionary<int, string> SnapshotNames = new Dictionary<int, string>();
        internal readonly Dictionary<int, int> Zones = new Dictionary<int, int>();
        internal readonly Dictionary<int, int> PlayCounts = new Dictionary<int, int>();
        internal readonly Dictionary<int, int> Arrivals = new Dictionary<int, int>();
        internal readonly Dictionary<int, int> DeckArrivals = new Dictionary<int, int>();
        internal readonly Dictionary<int, long> RevealedArrivals = new Dictionary<int, long>();
        internal readonly HashSet<int> Visible = new HashSet<int>();
        internal readonly Dictionary<int, string> Definitions = new Dictionary<int, string>();
        internal HashSet<(int Id, System.Type Kind, bool Entered)> Missing;
        internal CardPlayedFact CurrentPlay;
        internal IPowerHistoryEntry Last;
        internal int Count;
    }

    private readonly FactIndex index;
    private PacketCursor packetCursor;

    private bool IsPrefixOf(HistoryFacts facts, int controller) =>
        owner == controller && index.ProjectionOwner == facts.ProjectionOwner
        && ReferenceEquals(first, facts.FirstRecord) && last != null
        && index.Count <= facts.Count && ReferenceEquals(last, facts.RecordAt(index.Count));

    private PacketCursor TakeCursor(EngineGame game)
    {
        if (!observedGame.TryGetTarget(out var source) || !ReferenceEquals(source, game)) return null;
        var cursor = System.Threading.Interlocked.Exchange(ref packetCursor, null);
        if (cursor == null || cursor.Count == 0) return cursor;
        var log = game.PowerHistory?.Full;
        return log != null && cursor.Count <= log.Count && ReferenceEquals(log[cursor.Count - 1], cursor.Last)
            ? cursor : null;
    }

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
    internal bool Observed(int id) => definitions.ContainsKey(id);
    private OwnDeckLedger(EngineGame game, EngineController player, HistoryFact first, HistoryFact last,
        Dictionary<int, string> definitions, Dictionary<long, string> moveDefinitions, HashSet<long> neutralTransforms,
        FactIndex index, PacketCursor packetCursor, FairStart fairStart = null)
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
        this.index = index;
        this.packetCursor = packetCursor;
    }

    // Projection replaces masked actors and creates synthetic residences. Start with
    // the remaining multiset, then replay only real movements after that boundary.
    internal OwnDeckLedger AtFairRoot(EngineGame game, EngineController player, IReadOnlyDictionary<string, int> known)
    {
        var bag = known.OrderBy(p => p.Key, StringComparer.Ordinal)
            .SelectMany(p => Enumerable.Repeat(new Slot(p.Key, true), p.Value)).ToList();
        while (bag.Count < player.DeckZone.Count) bag.Add(default);
        return new OwnDeckLedger(game, player, first, last, definitions, moveDefinitions, neutralTransforms,
            index, TakeCursor(game), new FairStart(last?.Sequence ?? 0, bag.ToArray()));
    }

    internal static OwnDeckLedger Observe(EngineGame game, EngineController player, OwnDeckLedger previous)
    {
        var first = game.HistoryFacts.FirstRecord;
        var last = game.HistoryFacts.LastRecord;
        var log = game.PowerHistory?.Full;
        int packetCount = log?.Count ?? 0;
        // Forks can share facts while carrying different visible entities or presentation history.
        bool Matches(OwnDeckLedger ledger) => ledger != null && last != null && ledger.owner == player.Id
            && ledger.index.ProjectionOwner == game.HistoryFacts.ProjectionOwner
            && ReferenceEquals(ledger.first, first) && ReferenceEquals(ledger.last, last)
            && ledger.powerHistoryCount == packetCount && !ledger.hadChoice && player.Choice == null
            && ledger.observedGame.TryGetTarget(out var observed) && ReferenceEquals(game, observed);
        if (Matches(previous)) return previous;
        Dictionary<int, OwnDeckLedger> remembered = last == null ? null
            : game.HistoryFacts.IsProjected ? projections.GetOrCreateValue(game.HistoryFacts)
            : observations.GetOrCreateValue(last);
        OwnDeckLedger inherited = null;
        if (remembered != null) lock (remembered) remembered.TryGetValue(player.Id, out inherited);
        if (inherited != null && !ReferenceEquals(inherited.last, last)) inherited = null;
        if (Matches(inherited)) return inherited;
        if (previous?.IsPrefixOf(game.HistoryFacts, player.Id) != true) previous = inherited;
        // An explicit branch snapshot takes precedence over any sibling at the same boundary.
        else if (inherited != null && (!inherited.observedGame.TryGetTarget(out var source) || !ReferenceEquals(source, game)))
            inherited = null;
        bool same = previous?.IsPrefixOf(game.HistoryFacts, player.Id) == true;
        var packets = same ? previous.TakeCursor(game) : null;
        var prefix = same ? previous.index : null;
        var facts = prefix?.Count == game.HistoryFacts.Count ? prefix
            : new FactIndex(game.HistoryFacts, player.Id, prefix, ref packets);
        // Published snapshots are immutable. Most actions change only one of these maps,
        // and an exact sibling can share the entire prefix without sharing its cursor.
        var shared = same ? previous : null;
        var definitions = shared?.definitions ?? new Dictionary<int, string>();
        var frozen = shared?.moveDefinitions ?? new Dictionary<long, string>();
        var transforms = shared?.neutralTransforms ?? new HashSet<long>();
        void Define(int id, string name)
        {
            if (definitions.TryGetValue(id, out var known) && known == name) return;
            if (definitions == shared?.definitions) definitions = new Dictionary<int, string>(definitions);
            definitions[id] = name;
        }
        bool Freeze(long sequence, string name)
        {
            if (frozen.ContainsKey(sequence)) return false;
            if (frozen == shared?.moveDefinitions) frozen = new Dictionary<long, string>(frozen);
            frozen.Add(sequence, name);
            return true;
        }
        void Transform(long sequence)
        {
            if (transforms.Contains(sequence)) return;
            if (transforms == shared?.neutralTransforms) transforms = new HashSet<long>(transforms);
            transforms.Add(sequence);
        }
        if (inherited != null && inherited != shared)
        {
            foreach (var pair in inherited.definitions) Define(pair.Key, pair.Value);
            foreach (var pair in inherited.moveDefinitions) Freeze(pair.Key, pair.Value);
            foreach (long sequence in inherited.neutralTransforms) Transform(sequence);
        }
        packets ??= new PacketCursor();
        var playCounts = packets.PlayCounts;
        var currentPlay = packets.CurrentPlay;
        // SHOW precedes HAND for generated cards. Read the frozen definition only once admission makes it visible.
        var snapshots = packets.SnapshotNames;
        var visibleSnapshots = packets.Visible;
        var zones = packets.Zones;
        var arrivals = packets.Arrivals;
        var deckArrivals = packets.DeckArrivals;
        var revealedArrivals = packets.RevealedArrivals;
        HashSet<long> tentativeArrivals = null;
        void ObserveDeck(int id, bool entered, bool visible)
        {
            int index = deckArrivals.TryGetValue(id, out int count) ? count : 0;
            if (!entered) index = Math.Max(0, index - 1);
            var arrival = facts.Nth<ResidenceChangedFact>(id, index, packets, entered: true);
            if (arrival != null && visible && snapshots.TryGetValue(id, out var name) && !string.IsNullOrEmpty(name))
            {
                if (!entered) revealedArrivals[id] = arrival.Sequence;
                if (Freeze(arrival.Sequence, name) && !entered)
                    (tentativeArrivals ??= new HashSet<long>()).Add(arrival.Sequence);
                packets.Definitions[id] = name;
            }
            if (entered) { deckArrivals[id] = index + 1; visibleSnapshots.Remove(id); }
        }
        void ObserveHand(int id, bool entered)
        {
            if (!snapshots.TryGetValue(id, out var name)) return;
            int index = arrivals.TryGetValue(id, out int count) ? count : 0;
            if (!entered) index = Math.Max(0, index - 1);
            var arrival = facts.Nth<HandEnteredFact>(id, index, packets);
            if (arrival == null) return;
            if (!string.IsNullOrEmpty(name)) packets.Definitions[id] = name;
            visibleSnapshots.Add(id);
            if (entered)
            {
                var departure = facts.DepartureBefore(id, arrival.Sequence);
                if (departure != null && !string.IsNullOrEmpty(name)) Freeze(departure.Sequence, name);
            }
            if (entered) arrivals[id] = index + 1;
        }
        for (int i = packets.Count; i < packetCount; ++i)
        {
            var entry = log[i];
            if (entry is PowerHistoryBlockStart block)
            {
                // An automatic play (Fyrakk's casts, autoplay) is not one of the deck's card plays.
                if (block.BlockType == BlockType.PLAY && !(block is PowerHistoryEffectPlayStart))
                {
                    int index = playCounts.TryGetValue(block.Source, out int count) ? count : 0;
                    currentPlay = facts.Nth<CardPlayedFact>(block.Source, index, packets);
                    playCounts[block.Source] = index + 1;
                }
                // dbf 116495 is EDR_873, Envoy of the Glade: its Battlecry turns the Neutral cards in its player's deck
                // into Druid cards in place, without revealing which. The ledger can no longer track those entries by
                // identity, so it keeps a "?druid" slot and later matches a departing card only against the Druid pool
                // for this dbf.
                // Observe activation, not CHANGE_ENTITY targets/definitions or an unsuccessful play.
                if (block.BlockType == BlockType.POWER && currentPlay != null && block.Source == currentPlay.EntityId
                    && currentPlay.DefinitionKnown && currentPlay.DbfId == 116495) Transform(currentPlay.Sequence);
            }
            var snapshot = (entry as PowerHistoryShowEntity)?.Entity ?? (entry as PowerHistoryFullEntity)?.Entity
                ?? (entry as PowerHistoryChangeEntity)?.Entity;
            if (snapshot != null)
            {
                // CHANGE_ENTITY inherits the previous owner and live zone. No mutable packet
                // tag dictionary needs to outlive this pass through the presentation log.
                bool changed = entry is PowerHistoryChangeEntity && snapshots.ContainsKey(snapshot.Id);
                if (snapshot.Tags.TryGetValue(GameTag.CONTROLLER, out int controller)
                    ? controller != player.PlayerId : !changed)
                { snapshots.Remove(snapshot.Id); zones.Remove(snapshot.Id); visibleSnapshots.Remove(snapshot.Id); continue; }
                snapshots[snapshot.Id] = changed ? ((PowerHistoryChangeEntity)entry).CardId : snapshot.Name;
                if (changed && zones.TryGetValue(snapshot.Id, out int zone) || snapshot.Tags.TryGetValue(GameTag.ZONE, out zone))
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
                        deckArrivals.TryGetValue(change.EntityId, out int count);
                        var departure = facts.Nth<ResidenceChangedFact>(change.EntityId, Math.Max(0, count - 1), packets);
                        // The public SHOW immediately before this exit describes the burn, not its old insertion.
                        if (departure != null && revealedArrivals.TryGetValue(change.EntityId, out long arrival))
                        {
                            if (tentativeArrivals?.Remove(arrival) == true) frozen.Remove(arrival);
                            Freeze(departure.Sequence, snapshots[change.EntityId]);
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
        packets.Count = packetCount;
        packets.Last = packetCount > 0 ? log[packetCount - 1] : null;
        packets.CurrentPlay = currentPlay;
        // Match legacy overwrite order even after an actor leaves a visible zone.
        foreach (var pair in packets.Definitions) Define(pair.Key, pair.Value);
        foreach (var pair in facts.PublicDefinitions) Define(pair.Key, pair.Value);
        void Remember(int id, string definition)
        {
            if (!string.IsNullOrEmpty(definition)) Define(id, definition);
        }
        foreach (var actor in player.HandZone) Remember(actor.Id, actor.Card.Id);
        foreach (var actor in player.BoardZone.Slots) Remember(actor.Id, actor.Card.Id);
        foreach (var actor in player.GraveyardZone) Remember(actor.Id, actor.Card.Id);
        if (player.Choice?.Choices != null)
            foreach (int id in player.Choice.Choices)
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
            for (int i = previous.index.Timeline.Count; i < facts.Timeline.Count; ++i)
            {
                if (!(facts.Timeline[i] is ResidenceChangedFact move) || !move.Entered) continue;
                var origin = facts.Adjacent<ResidenceChangedFact>(move.EntityId, move.Sequence);
                if (!frozen.ContainsKey(move.Sequence) && (origin == null || origin.ControllerId == player.Id)
                    && previous.definitions.TryGetValue(move.EntityId, out string definition)) Freeze(move.Sequence, definition);
            }
        }
        var result = new OwnDeckLedger(game, player, first, last, definitions, frozen, transforms, facts, packets, same ? previous.fairStart : null);
        if (remembered != null)
            lock (remembered)
                if (!remembered.TryGetValue(player.Id, out var prior) ||
                    prior.observedGame.TryGetTarget(out var priorGame) && ReferenceEquals(priorGame, game))
                    remembered[player.Id] = result;
        return result;
    }

    // originals (optional) receives, per sampled definition, how many sampled copies are bag slots that started
    // in this deck: decklist slots, and observed returns of the owner's own original cards. Flags ride along with
    // definitions, so the sampled multiset and its RNG draws are unchanged.
    internal Dictionary<string, int> Sample(EngineGame game, EngineController player, int seed, List<string> retained = null,
        Dictionary<string, int> originals = null)
        => Prepare(game, player).Replay(seed, retained, originals, out _);

    internal PreparedDeckSample Prepare(EngineGame game, EngineController player)
    {
        var prefix = IsPrefixOf(game.HistoryFacts, player.Id) ? index : null;
        PacketCursor unused = null;
        var facts = prefix?.Count == game.HistoryFacts.Count ? prefix
            : new FactIndex(game.HistoryFacts, player.Id, prefix, ref unused);
        var initialBag = fairStart?.Cards ?? new Slot[player.DeckCards.Count];
        int initial = player.DeckCards.Count;
        int hoggers = 0;
        for (int i = 0; i < initial; ++i)
        {
            string id = player.DeckCards[i].Id;
            if (fairStart == null) initialBag[i] = new Slot(string.IsNullOrEmpty(id) ? null : id, true);
            if (id == "JAIL_384") ++hoggers;
        }

        // Hogger's declared copies are known from the decklist, including originals already drawn at game start.
        List<string> copies = null;
        if (hoggers > 0)
        {
            copies = new List<string>();
            foreach (var card in player.DeckCards)
                if (card.Id != "JAIL_384" && card[GameTag.ELITE] == 1)
                    for (int i = 0; i < hoggers; ++i) copies.Add(card.Id);
            copies.Sort(StringComparer.Ordinal);
        }
        int beforeOpening = 0, count = 0;
        bool opening = true;
        var operations = facts.Timeline;
        int start = 0;
        while (start < operations.Count && operations[start].Sequence <= (fairStart?.Sequence ?? 0)) ++start;
        for (int i = start; i < operations.Count; ++i)
        {
            var operation = operations[i];
            if (operation is TurnStartedFact) { opening = false; continue; }
            if (operation is CardPlayedFact && !neutralTransforms.Contains(operation.Sequence)) continue;
            if (operation is ResidenceChangedFact move && move.Entered)
            {
                if (move.Turn == 0 && initial > 0) { --initial; continue; }
                if (opening) ++beforeOpening;
            }
            ++count;
        }
        int copy = 0, written = 0;
        var prepared = new DeckOperation[count];
        initial = player.DeckCards.Count;
        // The owner sees whether its own observed cards were created; unobserved cards never read an origin.
        var query = game.HistoryFacts.Query;
        bool Original(int entity) => query.KnownOrigin(entity, player.Id) == true;
        bool InGraveyard(int id)
        {
            foreach (var card in player.GraveyardZone) if (card.Id == id) return true;
            return false;
        }
        for (int i = start; i < operations.Count; ++i)
        {
            var operation = operations[i];
            if (operation is TurnStartedFact) continue;
            if (operation is CardPlayedFact)
            {
                // Envoy's public battlecry changes neutral slots, but never reveals their replacement identities.
                if (neutralTransforms.Contains(operation.Sequence))
                    prepared[written++] = new DeckOperation(DeckOperationKind.Transform, default, false);
                continue;
            }
            var move = (ResidenceChangedFact)operation;
            if (move.Entered)
            {
                if (move.Turn == 0 && initial > 0) { --initial; continue; }
                Slot slot;
                if (beforeOpening > 0 && beforeOpening <= (copies?.Count ?? 0))
                    slot = new Slot(copies[copy++], Original(move.EntityId));
                else
                {
                    var previousResidence = facts.Adjacent<ResidenceChangedFact>(move.EntityId, move.Sequence);
                    var previousAppearance = facts.Adjacent<HistoryCardFact>(move.EntityId, move.Sequence);
                    bool hiddenSource = previousResidence != null && previousResidence.ControllerId != player.Id
                        && (previousAppearance == null || previousAppearance.Sequence < previousResidence.Sequence);
                    string definition = moveDefinitions.TryGetValue(move.Sequence, out string addition) ? addition
                        : !hiddenSource && previousAppearance != null ? Cards.FromAssetId(previousAppearance.DbfId).Id : null;
                    slot = new Slot(definition, definition != null && Original(move.EntityId));
                }
                if (beforeOpening > 0) --beforeOpening;
                prepared[written++] = new DeckOperation(DeckOperationKind.Add, slot, false);
                continue;
            }
            var destination = facts.Adjacent<ResidenceChangedFact>(move.EntityId, move.Sequence, after: true);
            var appearance = facts.Adjacent<HistoryCardFact>(move.EntityId, move.Sequence, after: true);
            // A later return from an opponent's private zone cannot identify an earlier secret removal.
            bool observed = destination != null && destination.Entered && destination.Zone == EngineZone.HAND && destination.ControllerId == player.Id
                || appearance != null && (destination == null || appearance.Sequence < destination.Sequence)
                || destination == null && InGraveyard(move.EntityId);
            string departure = moveDefinitions.TryGetValue(move.Sequence, out string frozenDeparture) ? frozenDeparture
                : appearance != null && (destination == null || appearance.Sequence < destination.Sequence) ? Cards.FromAssetId(appearance.DbfId).Id : null;
            if (fairStart != null && observed && departure == null && move.EntityId != 0)
                definitions.TryGetValue(move.EntityId, out departure);
            bool departed = departure != null && Original(move.EntityId);
            bool known = (observed || moveDefinitions.ContainsKey(move.Sequence)) && departure != null;
            bool retained = game.IdEntityDic.TryGetValue(move.EntityId, out var actor)
                && actor.Zone == player.SetasideZone && SabberStoneCore.Actions.PayloadRules.IsStored(actor);
            prepared[written++] = new DeckOperation(DeckOperationKind.Remove, new Slot(known ? departure : null, departed), retained);
        }
        var druidPool = neutralTransforms.Count == 0 ? null : OfflineCardPools.Candidates(game, player.BaseClass,
            new OfflinePoolFilter(classMode: PoolClassMode.Exact, exactClass: CardClass.DRUID), 116495);
        return new PreparedDeckSample(initialBag, prepared, player.DeckZone.Count, druidPool);
    }

    internal enum DeckOperationKind { Add, Remove, Transform }
    internal readonly struct DeckOperation
    {
        internal readonly DeckOperationKind Kind;
        internal readonly Slot Slot;
        internal readonly bool Retained;
        internal DeckOperation(DeckOperationKind kind, Slot slot, bool retained)
        { Kind = kind; Slot = slot; Retained = retained; }
    }

    internal sealed class PreparedDeckSample
    {
        private const string DruidSlot = "?druid";
        private readonly Slot[] initialBag;
        private readonly DeckOperation[] operations;
        private readonly int deckCount;
        private readonly IReadOnlyList<SabberStoneCore.Model.Card> druidPool;

        internal PreparedDeckSample(Slot[] initialBag, DeckOperation[] operations, int deckCount,
            IReadOnlyList<SabberStoneCore.Model.Card> druidPool)
        {
            this.initialBag = initialBag;
            this.operations = operations;
            this.deckCount = deckCount;
            this.druidPool = druidPool;
        }

        internal Dictionary<string, int> Replay(int seed, List<string> retained, Dictionary<string, int> originals, out bool randomized)
        {
            var bag = new List<Slot>(initialBag);
            Random random = null;
            string SampleDruid() => druidPool == null || druidPool.Count == 0 ? null
                : druidPool[(random ??= new Random(seed)).Next(druidPool.Count)].Id;
            bool Remove(string definition, bool original)
            {
                int fallback = -1;
                for (int i = 0; i < bag.Count; i++)
                {
                    if (bag[i].Definition != definition) continue;
                    if (fallback < 0) fallback = i;
                    if (bag[i].Original != original) continue;
                    fallback = i;
                    break;
                }
                if (fallback < 0) return false;
                bag.RemoveAt(fallback);
                return true;
            }
            string RemoveUnknown()
            {
                if (bag.Count == 0) return null;
                bag.Sort(Slot.Order);
                int index = (random ??= new Random(seed)).Next(bag.Count);
                string definition = bag[index].Definition;
                bag.RemoveAt(index);
                return definition == DruidSlot ? SampleDruid() : definition;
            }
            foreach (var operation in operations)
            {
                switch (operation.Kind)
                {
                    case DeckOperationKind.Transform:
                        for (int i = 0; i < bag.Count; i++)
                            if (bag[i].Definition != null && bag[i].Definition != DruidSlot && Cards.FromId(bag[i].Definition).Class == CardClass.NEUTRAL)
                                bag[i] = new Slot(DruidSlot, bag[i].Original);
                        break;
                    case DeckOperationKind.Add:
                        bag.Add(operation.Slot);
                        break;
                    case DeckOperationKind.Remove:
                        string definition = operation.Slot.Definition;
                        bool original = operation.Slot.Original;
                        if (definition != null && (Remove(definition, original)
                            || druidPool != null && druidPool.Any(c => c.Id == definition) && Remove(DruidSlot, original)
                            || Remove(null, original))) break;
                        var removed = RemoveUnknown();
                        if (operation.Retained) retained?.Add(removed);
                        break;
                }
            }
            // Counts remain observable even when a restored snapshot has no definition witness.
            while (bag.Count > deckCount) RemoveUnknown();
            var sampled = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var slot in bag)
            {
                string definition = slot.Definition == DruidSlot ? SampleDruid() : slot.Definition;
                if (definition == null) continue;
                sampled.TryGetValue(definition, out int count);
                sampled[definition] = count + 1;
                if (slot.Original && originals != null)
                {
                    originals.TryGetValue(definition, out int originalCount);
                    originals[definition] = originalCount + 1;
                }
            }
            randomized = random != null;
            return sampled;
        }
    }
    internal readonly struct Slot
    {
        internal readonly string Definition; internal readonly bool Original;
        internal Slot(string definition, bool original) { Definition = definition; Original = original; }
        // Definitions keep the former ordinal order; the origin flag only orders equal definitions.
        internal static readonly Comparison<Slot> Order = (a, b) => {
            int order = StringComparer.Ordinal.Compare(a.Definition, b.Definition);
            return order != 0 ? order : a.Original.CompareTo(b.Original);
        };
    }
}
#endif
