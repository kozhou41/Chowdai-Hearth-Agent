using System.Runtime.CompilerServices;
using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;

internal static partial class TurnValueExperiment
{
    public static int OwnDeckLedgerVerify()
    {
        const int games = 12, first = 6_961_100;
        using var guard = V5PathGuard.Forbid();
        long hits = V5PathGuard.Hits;
        var run = new AutoRun(new() { ["first"] = first.ToString() }, games);
        int branches = 0, checks = 0, samples = 0;
        long incrementalBytes = 0, referenceBytes = 0;
        for (int seed = first; seed < first + games; ++seed)
        {
            var (primary, opponent) = run.DeckPair(seed);
            var game = CreateGame(primary, opponent, seed % 2 + 1, seed, run.Meta);
            Walk(game, new OwnDeckLedger[3], new ReferenceDeckLedger[3], seed, 18, fork: true);
        }
        long v5_hits = V5PathGuard.Hits - hits;
        bool passed = branches == 2 * games && checks > 100 && samples == 2 * checks && v5_hits == 0;
        Console.WriteLine(JsonSerializer.Serialize(new { passed, games, branches, checks, samples, v5_hits,
            observe_prepare_bytes = incrementalBytes, full_rescan_bytes = referenceBytes }));
        return passed ? 0 : 1;

        void Walk(Game game, OwnDeckLedger[] ledgers, ReferenceDeckLedger[] oracle, int seed, int turnLimit, bool fork)
        {
            var random = new Random(seed);
            bool forked = false;
            for (int step = 0; game.State != State.COMPLETE && game.Turn <= turnLimit; ++step)
            {
                var legal = Legal(game, step);
                for (int seat = 1; seat <= 2; ++seat)
                {
                    var player = Seat(game, seat);
                    long before = GC.GetAllocatedBytesForCurrentThread();
                    ledgers[seat] = OwnDeckLedger.Observe(game, player, ledgers[seat]);
                    var actual = ledgers[seat].Prepare(game, player);
                    incrementalBytes += GC.GetAllocatedBytesForCurrentThread() - before;
                    before = GC.GetAllocatedBytesForCurrentThread();
                    oracle[seat] = ReferenceDeckLedger.Observe(game, player, oracle[seat]);
                    var expected = oracle[seat].Prepare(game, player);
                    referenceBytes += GC.GetAllocatedBytesForCurrentThread() - before;
                    string where = $"seed={seed} turn={game.Turn} step={step} seat={seat}";
                    ++checks;
                    if (!oracle[seat].Matches(Definitions(ledgers[seat]), Frozen(ledgers[seat]), Transforms(ledgers[seat])))
                        throw new InvalidOperationException($"Observation mismatch {where}");
                    if (!Operations(actual).SequenceEqual(Operations(expected)) || !Bag(actual).SequenceEqual(Bag(expected)))
                        throw new InvalidOperationException($"Prepared operations mismatch {where}");
                    for (int draw = 0; draw < 2; ++draw)
                    {
                        int sampleSeed = random.Next(1, 7_000_000);
                        var retained = new List<string>();
                        var expectedRetained = new List<string>();
                        var originals = new Dictionary<string, int>();
                        var expectedOriginals = new Dictionary<string, int>();
                        var counts = actual.Replay(sampleSeed, retained, originals, out bool randomized);
                        var expectedCounts = expected.Replay(sampleSeed, expectedRetained, expectedOriginals, out bool expectedRandom);
                        if (randomized != expectedRandom || !counts.SequenceEqual(expectedCounts)
                            || !retained.SequenceEqual(expectedRetained) || !originals.SequenceEqual(expectedOriginals))
                            throw new InvalidOperationException($"Deck sample mismatch {where} sample={sampleSeed}");
                        ++samples;
                    }
                }

                if (fork && !forked && game.Turn >= 4)
                {
                    forked = true;
                    CheckSiblingIsolation(game, ledgers[1]);
                    foreach (bool history in new[] { true, false })
                    {
                        var branch = game.CloneExact(history: history);
                        var child = (OwnDeckLedger[])ledgers.Clone();
                        var reference = (ReferenceDeckLedger[])oracle.Clone();
                        if (!history)
                        {
                            for (int seat = 1; seat <= 2; ++seat)
                            {
                                var ctrl = Seat(branch, seat);
                                var known = ledgers[seat].Sample(game, Seat(game, seat), seed);
                                child[seat] = child[seat].AtFairRoot(branch, ctrl, known);
                                reference[seat] = reference[seat].AtFairRoot(branch, ctrl, known);
                            }
                        }
                        Walk(branch, child, reference, random.Next(1, 7_000_000), game.Turn + 4, fork: false);
                        ++branches;
                    }
                }
                Apply(game, legal[random.Next(legal.Count)]);
            }
        }

        static void CheckSiblingIsolation(Game parent, OwnDeckLedger previous)
        {
            // Both forks share every history fact. Only one receives an extra public SHOW.
            var exposed = parent.CloneExact(history: true);
            var sibling = parent.CloneExact(history: true);
            var card = exposed.Player1.DeckZone.First(c => !previous.Observed(c.Id));
            exposed.PowerHistory.Add(PowerHistoryBuilder.ShowEntity(card));
            var revealed = OwnDeckLedger.Observe(exposed, exposed.Player1, previous);
            var hidden = OwnDeckLedger.Observe(sibling, sibling.Player1, previous);
            if (!revealed.Observed(card.Id) || hidden.Observed(card.Id) || previous.Observed(card.Id)
                || OwnDeckLedger.Observe(sibling, sibling.Player1, null).Observed(card.Id))
                throw new InvalidOperationException("A packet observation crossed a fork boundary.");
        }
    }

    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "definitions")]
    private static extern ref Dictionary<int, string> Definitions(OwnDeckLedger ledger);
    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "moveDefinitions")]
    private static extern ref Dictionary<long, string> Frozen(OwnDeckLedger ledger);
    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "neutralTransforms")]
    private static extern ref HashSet<long> Transforms(OwnDeckLedger ledger);
    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "operations")]
    private static extern ref OwnDeckLedger.DeckOperation[] Operations(OwnDeckLedger.PreparedDeckSample sample);
    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "initialBag")]
    private static extern ref OwnDeckLedger.Slot[] Bag(OwnDeckLedger.PreparedDeckSample sample);
}
