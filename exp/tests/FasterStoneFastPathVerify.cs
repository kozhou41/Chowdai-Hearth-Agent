using System.Runtime.InteropServices;
using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    [ThreadStatic] private static FastPathAudit fastPathAudit;

    // Keep the reference decisions alive for exactly one ply. Its Apply never
    // consumes a state, so even intermediate transitions remain inspectable.
    private sealed class FastPathAudit
    {
        internal bool Reference;
        internal long Branches, Consumed, Reused, Samples, Refusals;
        private readonly Queue<BotAction[]> legal = new();
        private readonly Queue<(BotAction Move, FairBotState State, string Key, bool Reused)> steps = new();
        private readonly Queue<AutoState> samples = new();
        private readonly Dictionary<AutoEndpointKey, string> byBytes = new();
        private readonly Dictionary<string, AutoEndpointKey> byText = new(StringComparer.Ordinal);

        internal void Endpoint(AutoEndpointKey key, FairBotState state, int world)
        {
            if (Reference) return;
            var text = world + "|" + V7EotKey(state);
            if (byBytes.TryGetValue(key, out var prior)) Check(text == prior, "merged distinct V7EotKey values");
            else byBytes.Add(key, text);
            if (byText.TryGetValue(text, out var priorKey)) Check(key.Equals(priorKey), "split identical V7EotKey values");
            else byText.Add(text, key);
        }

        internal static void RawOptions(Controller player, List<PlayerTask> actual)
        {
            var expected = player.Options();
            Check(actual.Count == expected.Count, "unfiltered legal count");
            for (int i = 0; i < expected.Count; ++i)
                Check(BotAction.From(expected[i]).Matches(actual[i]), "unfiltered legal order/target/position");
        }

        internal void Legal(IReadOnlyList<PlayerTask> tasks)
        {
            if (Reference) legal.Enqueue(tasks.Select(BotAction.From).ToArray());
            else
            {
                var expected = legal.Dequeue();
                Check(tasks.Count == expected.Length, "legal count");
                for (int i = 0; i < expected.Length; ++i)
                    Check(expected[i].Matches(tasks[i]), $"legal[{i}] {expected[i]} vs {BotAction.TaskText(tasks[i])}");
            }
        }

        internal void Refusal(BotAction move, Exception error)
        {
            string cause = error.GetBaseException().GetType().Name + "/" + error.GetBaseException().Message;
            if (Reference) steps.Enqueue((move, null, cause, false));
            else
            {
                var expected = steps.Dequeue();
                Check(move.Equals(expected.Move) && expected.State == null && cause == expected.Key, "branch refusal");
                Refusals++;
            }
        }

        internal void Transition(BotAction move, FairBotState state, bool reused, bool consumed)
        {
            string key = V7EotKey(state);
            if (Reference)
            {
                Check(!consumed, "reference mutated parent");
                steps.Enqueue((move, state, key, reused));
                return;
            }
            var expected = steps.Dequeue();
            Check(move.Equals(expected.Move) && expected.Reused == reused && expected.State != null, "branch transition");
            try { CheckGame(expected.State.FingerprintGame, state.FingerprintGame); }
            catch (Exception error)
            {
                var game = state.FingerprintGame;
                var card = game.IdEntityDic.TryGetValue(move.Source, out var source) ? source.Card.Id : null;
                throw new InvalidOperationException($"after {move}/{card} reused={reused} consumed={consumed}", error);
            }
            if (expected.Key != key)
            {
                int offset = Math.Max(0, expected.Key.AsSpan().CommonPrefixLength(key) - 32);
                throw new InvalidOperationException($"V7EotKey after {move} reused={reused} consumed={consumed} " +
                    $"{expected.Key.AsSpan(offset, Math.Min(96, expected.Key.Length - offset))} vs " +
                    $"{key.AsSpan(offset, Math.Min(96, key.Length - offset))}");
            }
            Check(EndpointKeyWriter.Encode(expected.State, -1).Equals(EndpointKeyWriter.Encode(state, -1)), "structural key");
            Branches++;
            if (consumed) Consumed++;
            if (reused) Reused++;
        }

        internal void Sample(AutoState state)
        {
            if (Reference) samples.Enqueue(state);
            else
            {
                CheckState(samples.Dequeue(), state);
                Samples++;
            }
        }

        internal void Finish()
        {
            Check(legal.Count == 0 && steps.Count == 0 && samples.Count == 0, "missing search events");
            byBytes.Clear();
            byText.Clear();
        }

        internal static void Check(bool condition, string message)
        {
            if (!condition) throw new InvalidOperationException("FasterStone parity: " + message);
        }

        private static bool Bits(float[] a, float[] b) =>
            MemoryMarshal.AsBytes(a.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(b.AsSpan()));

        internal static void CheckState(AutoState a, AutoState b)
        {
            Check(a.Turn == b.Turn && Bits(a.Dense128, b.Dense128) && a.OwnDeck.SequenceEqual(b.OwnDeck) &&
                a.OppPlayed.SequenceEqual(b.OppPlayed) && a.Tokens.Length == b.Tokens.Length, "state features");
            for (int i = 0; i < a.Tokens.Length; i++)
            {
                var x = a.Tokens[i];
                var y = b.Tokens[i];
                if (x.CardId != y.CardId || x.Zone != y.Zone || x.Slot != y.Slot || !Bits(x.Attrs, y.Attrs) ||
                    !x.CompIds.AsSpan().SequenceEqual(y.CompIds) || !x.CompRoles.AsSpan().SequenceEqual(y.CompRoles))
                    throw new InvalidOperationException($"token {i} {JsonSerializer.Serialize(x)} vs {JsonSerializer.Serialize(y)}");
            }
        }

        internal static void CheckGame(Game a, Game b)
        {
            Check(a.Random.CaptureState().Equals(b.Random.CaptureState()), "RNG");
            Check(a.Turn == b.Turn && a.Step == b.Step && a.State == b.State &&
                a.CurrentPlayer?.PlayerId == b.CurrentPlayer?.PlayerId && Winner(a) == Winner(b), "turn/winner");
            CheckEntity(a, b);
            CheckSeat(a.Player1, b.Player1);
            CheckSeat(a.Player2, b.Player2);
            var left = a.IdEntityDic;
            var right = b.IdEntityDic;
            if (left.Count != right.Count) throw new InvalidOperationException($"entity count {left.Count} vs {right.Count}");
            for (int i = 0; i < Math.Max(left.Capacity, right.Capacity); i++)
            {
                // Reading via the indexer would eagerly detach the very CoW
                // entities whose isolation subsequent transitions exercise.
                var x = i < left.Capacity ? left.RawAt(i) : null;
                var y = i < right.Capacity ? right.RawAt(i) : null;
                if (x == null && y == null) continue;
                CheckEntity(x, y);
            }
        }

        private static void CheckEntity(IEntity x, IEntity y)
        {
            Check(x != null && y != null && x.Id == y.Id && x.GetType() == y.GetType() && x.Card?.Id == y.Card?.Id &&
                x.Controller?.Id == y.Controller?.Id && x.Zone?.Type == y.Zone?.Type, "entity identity");
            var lhs = x.NativeTags;
            var rhs = y.NativeTags;
            if (lhs.Count != rhs.Count) throw new InvalidOperationException($"tag count {x.Id}/{x.Card?.Id} {x.Zone?.Type} " +
                $"only reference {string.Join(",", lhs.Except(rhs))}, only fast {string.Join(",", rhs.Except(lhs))}");
            foreach (var (tag, value) in lhs)
                if (!rhs.TryGetValue(tag, out int actual) || value != actual)
                    throw new InvalidOperationException($"tag {x.Id}/{x.Card?.Id}/{tag}: {value} vs {actual}");
        }

        private static void CheckSeat(Controller a, Controller b)
        {
            CheckEntity(a, b);
            Check(a.Hero.Health == b.Hero.Health && a.Hero.Armor == b.Hero.Armor &&
                a.RemainingMana == b.RemainingMana && a.BaseMana == b.BaseMana && a.PlayState == b.PlayState &&
                a.HandZone.Count == b.HandZone.Count && a.DeckZone.Count == b.DeckZone.Count &&
                a.BoardZone.SlotCount == b.BoardZone.SlotCount, "hero or zones");
            for (int i = 0; i < a.HandZone.Count; i++)
                Check(a.HandZone.ReadSlot(i).Id == b.HandZone.ReadSlot(i).Id, "hand order");
            for (int i = 0; i < a.DeckZone.Count; i++)
                Check(a.DeckZone.ReadSlot(i).Id == b.DeckZone.ReadSlot(i).Id, "deck order");
            for (int i = 0; i < a.BoardZone.SlotCount; i++)
            {
                var x = a.BoardZone.GetSlot(i);
                var y = b.BoardZone.GetSlot(i);
                Check(x.Id == y.Id && (x as Minion)?.Health == (y as Minion)?.Health, "board order/health");
            }
        }
    }

    internal static int FasterStoneFastPathVerify()
    {
        using var guard = V5PathGuard.Forbid();
        long hits = V5PathGuard.Hits;
        const int first = 6885000, count = 100;
        var run = new AutoRun(new() { ["first"] = first.ToString(), ["seeds"] = count.ToString(),
            ["decks"] = "standard-decks-v3722.json", ["deck_schedule"] = "balanced" }, count);
        var search = AutoSearch(new() { ["rollout_k"] = "16", ["nn_dedup"] = "1",
            ["deterministic_search"] = "1", ["reply_mode"] = "none", ["plan_reuse"] = "0" });
        long steps = 0, branches = 0, consumed = 0, reused = 0, samples = 0, eot = 0, refusals = 0;
        int games = 0, errors = 0;
        Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = 8 }, (index, loop) =>
        {
            int seed = first + index;
            int step = 0;
            try
            {
                var audit = fastPathAudit = new FastPathAudit();
                var (primary, opponent) = run.DeckPair(seed);
                int seat = seed % 2 + 1;
                var (one, two) = seat == 1 ? (primary, opponent) : (opponent, primary);
                var reference = CreateSide();
                var fast = CreateSide();
                FastPathAudit.CheckGame(reference.Game, fast.Game);
                while (reference.Game.State != State.COMPLETE)
                {
                    int next = Play(reference.Game, reference.Trace, reference.Policies, false);
                    int actual = Play(fast.Game, fast.Trace, fast.Policies, true);
                    FastPathAudit.Check(next == actual, "chosen action");
                    audit.Finish();
                    FastPathAudit.CheckGame(reference.Game, fast.Game);
                    step++;
                }
                var left = reference.Trace.EotSamples;
                var right = fast.Trace.EotSamples;
                FastPathAudit.Check(left.Count == right.Count && audit.Branches > 0, "EotSamples or search coverage");
                FastPathAudit.Check(reference.Trace.Steps.Count == fast.Trace.Steps.Count, "recorded steps");
                for (int i = 0; i < reference.Trace.Steps.Count; i++)
                {
                    var x = reference.Trace.Steps[i];
                    var y = fast.Trace.Steps[i];
                    FastPathAudit.CheckState(x.State, y.State);
                    FastPathAudit.Check(x.Actions.AsSpan().SequenceEqual(y.Actions) &&
                        x.SearchVisits.AsSpan().SequenceEqual(y.SearchVisits) &&
                        MemoryMarshal.AsBytes(x.SearchQ.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(y.SearchQ.AsSpan())),
                        "recorded actions, visits or Q values");
                }
                for (int i = 0; i < left.Count; i++)
                {
                    FastPathAudit.Check((left[i] with { State = right[i].State }) == right[i], "EotSamples metadata");
                    FastPathAudit.CheckState(left[i].State, right[i].State);
                }
                Interlocked.Add(ref steps, step);
                Interlocked.Add(ref eot, left.Count);
                Interlocked.Add(ref branches, audit.Branches);
                Interlocked.Add(ref consumed, audit.Consumed);
                Interlocked.Add(ref reused, audit.Reused);
                Interlocked.Add(ref samples, audit.Samples);
                Interlocked.Add(ref refusals, audit.Refusals);
                Interlocked.Increment(ref games);

                (Game Game, AutoMatchTrace Trace, AutoStoneSeatPolicy[] Policies) CreateSide()
                {
                    var trace = new AutoMatchTrace(seed, one, two, run.Brain, true, false, trackMissedFreeDamage: false);
                    var model = new SrbMockEvaluator();
                    // Both policies receive the same seeded Gumbel and rollout draws.
                    return (CreateGame(primary, opponent, seat, seed, run.Meta), trace,
                        [null, new(model, seed, 1, one, 1, 0, search, trace, 0, 4),
                               new(model, seed, 2, two, 1, 0, search, trace, 0, 4)]);
                }

                int Play(Game game, AutoMatchTrace trace, AutoStoneSeatPolicy[] policies, bool enabled)
                {
                    using var path = new FastPathScope(enabled);
                    audit.Reference = !enabled;
                    var legal = Legal(game, step);
                    audit.Legal(legal);
                    trace.BeforeDecision(game);
                    var task = policies[legal[0].Controller.PlayerId].Choose(game, legal, true);
                    var index = legal.IndexOf(task);
                    FastPathAudit.Check(index >= 0, "unresolved action");
                    trace.BeforeEndTurn(game, legal, task);
                    trace.BeforeTask(game, legal, task, true);
                    Apply(game, task);
                    trace.AfterTask(game);
                    return index;
                }
            }
            catch (Exception ex)
            {
                if (Interlocked.Increment(ref errors) <= 2) Console.Error.WriteLine($"seed={seed} step={step} {ex}");
                loop.Stop();
            }
            finally { fastPathAudit = null; }
        });
        long v5_hits = V5PathGuard.Hits - hits;
        bool passed = games == count && errors == 0 && v5_hits == 0 && consumed > 0 && reused > 0 && samples > 0 && eot > 0;
        Console.WriteLine(JsonSerializer.Serialize(new { passed, first, games, steps, branches, consumed, reused,
            samples, EotSamples = eot, refusals, errors, v5_hits }));
        return passed ? 0 : 1;
    }
}
