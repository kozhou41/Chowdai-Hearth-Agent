using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static readonly string[] AoeTurnBuckets = ["T1-6", "T7-10", "T11-16", "T17+"];
    private static readonly ConcurrentDictionary<string, AutoRole> AoeRoles = new(StringComparer.Ordinal);
    private static readonly JsonSerializerOptions AoeJson = new() { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };

    private static int AoeBucket(int turn) => turn <= 6 ? 0 : turn <= 10 ? 1 : turn <= 16 ? 2 : 3;

    private static AutoRole AoeRole(string cardId) => string.IsNullOrEmpty(cardId) ? AutoRole.None :
        AoeRoles.GetOrAdd(cardId, id =>
        {
            try { return CardRoleClassifier.Classify(id).Auto; }
            catch (Exception error) when (error is not OutOfMemoryException) { return AutoRole.None; }
        });

    private static bool IsImmediateClear(string cardId) => (AoeRole(cardId) & AutoRole.ImmediateClear) != 0;
    private static bool IsBroadAoe(string cardId) => (AoeRole(cardId) & AutoRole.Aoe) != 0;
    private static bool IsRemoval(string cardId) => (AoeRole(cardId) & (AutoRole.ImmediateClear | AutoRole.Removal)) != 0;
    private static bool IsClearCast(PlayerTask task) => task is PlayCardTask && IsImmediateClear(task.Source?.Card.Id);
    private static long AoeLife(Controller player) => (long)player.Hero.Health + player.Hero.Armor;

    private sealed class AoePolicy : IDisposable
    {
        public readonly string Name;
        public readonly MetaPlaySettings Settings;
        private readonly IAutoStoneEvaluator model;
        private readonly AutoStoneGpuClient client;
        private readonly AutoSearchOptions search;
        private readonly AutoV63Context v63;
        private readonly AutoTruncOppContext truncOpp;
        private readonly int lethalMs, mullDraws;

        public AoePolicy(Dictionary<string, string> options, AutoRun run)
        {
            Name = options.GetValueOrDefault("policy", "autostone").ToLowerInvariant();
            switch (Name)
            {
                case "v5":
                    break;
                case "v63":
                    options.TryAdd("unistone", DefaultV63UniStone);
                    options["unistone"] = AutoModelPaths(options["unistone"]);
                    options.TryAdd("hmix", "0.35");
                    options.TryAdd("nscale", "55");
                    options.TryAdd("sreply", "minimax");
                    options.TryAdd("tf_blend", "0.85");
                    options.TryAdd("mull", "1");
                    if (options.GetValueOrDefault("mode", "ismcts") != "ismcts" ||
                        options.GetValueOrDefault("search", "ismcts") != "ismcts")
                        throw new ArgumentException("policy=v63 requires ISMCTS.");
                    options["search"] = "ismcts";
                    options.TryAdd("mcts_sims", options.GetValueOrDefault("ismcts_sims", "256"));
                    options.TryAdd("mcts_cpuct", "1.4");
                    options.TryAdd("mcts_fast", "1");
                    options.TryAdd("mcts_ev", "logit");
                    if (options.TryGetValue("ismcts_worlds", out string worlds))
                    {
                        // The existing ISMCTS planner consumes reply samples, with no separate world-count knob.
                        options.TryAdd("mcts_reply_k", worlds);
                        if (V7Int(options, "mcts_reply_k", 0) < 1)
                            throw new ArgumentException("Expected positive ismcts_worlds/mcts_reply_k.");
                    }
                    Settings = ReadMetaPlaySettings(options, opponent: false, logSamples: false, run.Brain, "fast");
                    break;
                case "autostone":
                    search = AutoSearch(options, duel: true);
                    v63 = AutoV63Context.Create(search, run.Brain);
                    truncOpp = AutoTruncOppContext.Create(search, options, run);
                    lethalMs = V7Int(options, "lethal_ms", 15);
                    mullDraws = V7Int(options, "mull_draws", 16);
                    if (lethalMs < 0 || mullDraws < 1)
                        throw new ArgumentException("Expected lethal_ms >= 0 and mull_draws >= 1.");
                    model = SrbFlag(options, "fixture", false)
                        ? new SrbMockEvaluator() : client = new AutoStoneGpuClient(V7Required(options, "model"));
                    break;
                default:
                    throw new ArgumentException("Expected policy=autostone, v5, or v63.");
            }
        }

        public AutoStoneSeatPolicy ForSeat(int seed, int seat, ImportedDeck deck, AutoMatchTrace trace) =>
            model == null ? null : new AutoStoneSeatPolicy(model, seed, seat, deck, 0, lethalMs, search, trace, 0, mullDraws,
                v63, truncOpp: truncOpp);

        public void Dispose() => client?.Dispose();
    }

    private sealed record AoeCast(
        int Seed, int Seat, string Primary, string Opponent, int Turn, string DecisionBucket, string CardId,
        int ManaCost, int OwnManaBefore, long OwnLifeBefore, int OwnMinionsBefore, int EnemyMinionsBefore,
        long EnemyTotalAtkBefore, long EnemyTotalHpBefore)
    {
        public bool Won { get; set; }
        public int EnemyHits { get; set; }
        public int EnemyKills { get; set; }
        public int RemainingClearsInHand { get; set; }
        public int RemainingRemovalInHand { get; set; }
        public bool OppNextTurnObserved { get; set; }
        public int OppNextTurnMinionsPlayed { get; set; }
        public int OppNextTurnPeakBoardCount { get; set; }
        public long OppNextTurnPeakBoardAtk { get; set; }
        public long? OppNextTurnHeroDamage { get; set; }
        public bool? OwnHadClearNextTurn { get; set; }
    }

    private sealed class AoeFollowUp(AoeCast cast)
    {
        public AoeCast Cast { get; } = cast;
        private long? ownLifeAtOppTurnStart;

        public bool Observe(Game game, Controller own)
        {
            if (game.Turn == Cast.Turn + 1 && game.CurrentPlayer.PlayerId == own.Opponent.PlayerId &&
                game.State != State.COMPLETE)
            {
                Cast.OppNextTurnObserved = true;
                ownLifeAtOppTurnStart ??= AoeLife(own);
            }

            bool ownNextTurn = game.Turn == Cast.Turn + 2 && game.State != State.COMPLETE &&
                game.CurrentPlayer.PlayerId == own.PlayerId;
            if (ownLifeAtOppTurnStart.HasValue && (game.Turn == Cast.Turn + 1 || ownNextTurn))
            {
                var board = own.Opponent.BoardZone;
                Cast.OppNextTurnPeakBoardCount = Math.Max(Cast.OppNextTurnPeakBoardCount, board.Count);
                Cast.OppNextTurnPeakBoardAtk = Math.Max(Cast.OppNextTurnPeakBoardAtk, board.Sum(m => (long)m.AttackDamage));
            }
            if (!ownNextTurn) return false;
            if (ownLifeAtOppTurnStart is long start)
                Cast.OppNextTurnHeroDamage = Math.Max(0, start - AoeLife(own));
            Cast.OwnHadClearNextTurn = own.HandZone.Any(c => IsImmediateClear(c.Card.Id));
            return true;
        }
    }

    public static int AutoStoneAoeTelemetry(string[] args)
    {
        var options = V7Options(args);
        var run = new AutoRun(options, seeds: 50);
        int includeBroad = V7Int(options, "include_broad_aoe", 0);
        if (includeBroad is not (0 or 1)) throw new ArgumentException("Expected include_broad_aoe=0 or 1.");
        string outPath = options.GetValueOrDefault("out", "aoe-telemetry.jsonl");
        string summaryPath = options.GetValueOrDefault("summary", "aoe-telemetry-summary.json");
        AoeDistinctPaths(outPath, summaryPath);
        using var policy = new AoePolicy(options, run);
        var opponentSettings = AutoOpponentSettings(options, run.Brain, v5: true);
        var results = new (bool Won, List<AoeCast> Casts)[run.Games];
        run.Play(1, (index, seed, seat, _, primary, opponent) =>
        {
            try
            {
                var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
                var trace = ComboTrace(run, seed, seat, primary, opponent);
                var learner = policy.ForSeat(seed, seat, primary, trace);
                var casts = new List<AoeCast>();
                var pending = new List<AoeFollowUp>();
                AoeCast cast = null;
                Dictionary<int, (int Health, bool DivineShield)> beforeEnemy = null;
                var match = MetaPlayMatch(deck1, deck2, seed, run.Meta,
                    seat == 1 ? policy.Settings : opponentSettings, seat == 1 ? opponentSettings : policy.Settings,
                    0, 0, false, false, run.Brain,
                    selectAction: learner == null ? null : (game, _, legal) => learner.Choose(game, legal, recordPolicy: false),
                    externalSeat: learner == null ? 0 : seat,
                    beforeDecision: learner == null ? null : trace.BeforeDecision,
                    observeDecision: ObserveDecision, afterTask: AfterTask, allowSearchFallback: learner == null);
                bool won = match.Winner == seat;
                foreach (var row in casts) row.Won = won;
                results[index] = (won, casts);

                void ObserveDecision(Game game, List<PlayerTask> legal, PlayerTask task)
                {
                    if (learner != null) trace.BeforeTask(game, legal, task, record: false);
                    var own = Seat(game, seat);
                    pending.RemoveAll(tracker => tracker.Observe(game, own));
                    if (task.Controller.PlayerId != seat)
                    {
                        if (task is PlayCardTask && task.Source is Minion)
                            foreach (var tracker in pending.Where(p => p.Cast.Turn + 1 == game.Turn))
                                tracker.Cast.OppNextTurnMinionsPlayed++;
                        return;
                    }
                    if (task is not PlayCardTask || task.Source?.Card.Id is not string cardId ||
                        !(IsImmediateClear(cardId) || includeBroad == 1 && IsBroadAoe(cardId))) return;
                    var board = own.Opponent.BoardZone;
                    cast = new AoeCast(seed, seat, primary.Label, opponent.Label, game.Turn,
                        AoeTurnBuckets[AoeBucket(game.Turn)], cardId, task.Source.Cost, own.RemainingMana, AoeLife(own),
                        own.BoardZone.Count, board.Count, board.Sum(m => (long)m.AttackDamage), board.Sum(m => (long)m.Health));
                    beforeEnemy = board.ToDictionary(m => m.Id, m => (m.Health, m.HasDivineShield));
                }

                void AfterTask(Game game)
                {
                    if (learner != null) trace.AfterTask(game);
                    var own = Seat(game, seat);
                    if (cast != null)
                    {
                        var afterEnemy = own.Opponent.BoardZone.ToDictionary(m => m.Id);
                        foreach (var (id, before) in beforeEnemy)
                        {
                            if (!afterEnemy.TryGetValue(id, out var minion))
                            {
                                cast.EnemyKills++;
                                cast.EnemyHits++;
                            }
                            else if (minion.Health < before.Health || before.DivineShield && !minion.HasDivineShield)
                                cast.EnemyHits++;
                        }
                        cast.RemainingClearsInHand = own.HandZone.Count(c => IsImmediateClear(c.Card.Id));
                        cast.RemainingRemovalInHand = own.HandZone.Count(c => IsRemoval(c.Card.Id));
                        pending.Add(new AoeFollowUp(cast));
                        casts.Add(cast);
                        cast = null;
                        beforeEnemy = null;
                    }
                    pending.RemoveAll(tracker => tracker.Observe(game, own));
                }
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                AoeError("telemetry", seed, seat, error);
                Console.Error.WriteLine(error.StackTrace);
            }
        });

        var completed = results.Where(result => result.Casts != null).ToArray();
        int games = completed.Length, wins = completed.Count(result => result.Won);
        var rows = completed.SelectMany(result => result.Casts).ToArray();
        using (var output = V7Output(outPath))
            foreach (var row in rows) output.WriteLine(JsonSerializer.Serialize(row, AoeJson));
        var summary = AoeCastStats(rows, games);
        summary["policy"] = policy.Name;
        summary["games"] = games;
        summary["wins"] = wins;
        summary["winrate"] = AutoRate(wins, games);
        summary["errors"] = run.Games - games;
        summary["by_decision_turn"] = AoeTurnBuckets.ToDictionary(bucket => bucket,
            bucket => AoeCastStats(rows.Where(row => row.DecisionBucket == bucket).ToArray(), games));
        AoeSummary(summaryPath, summary);
        return games == run.Games ? 0 : 1;
    }

    private static Dictionary<string, object> AoeCastStats(AoeCast[] casts, int games)
    {
        int n = casts.Length;
        var observed = casts.Where(c => c.OppNextTurnObserved).ToArray();
        var followed = observed.Where(c => c.OwnHadClearNextTurn.HasValue).ToArray();
        return new Dictionary<string, object>
        {
            ["total_aoe_casts"] = n,
            ["casts_per_game"] = AutoRate(n, games),
            ["pct_cast_vs_0_minions"] = AutoRate(casts.Count(c => c.EnemyMinionsBefore == 0), n),
            ["pct_cast_vs_1_2_minions"] = AutoRate(casts.Count(c => c.EnemyMinionsBefore is 1 or 2), n),
            ["pct_cast_vs_3plus_minions"] = AutoRate(casts.Count(c => c.EnemyMinionsBefore >= 3), n),
            ["avg_enemy_minions_before"] = AutoRate(casts.Sum(c => (long)c.EnemyMinionsBefore), n),
            ["avg_hits"] = AutoRate(casts.Sum(c => (long)c.EnemyHits), n),
            ["avg_kills"] = AutoRate(casts.Sum(c => (long)c.EnemyKills), n),
            ["avg_remaining_clears"] = AutoRate(casts.Sum(c => (long)c.RemainingClearsInHand), n),
            ["pct_zero_clears_left"] = AutoRate(casts.Count(c => c.RemainingClearsInHand == 0), n),
            ["opp_next_turns_observed"] = observed.Length,
            ["own_next_turns_observed"] = followed.Length,
            ["avg_opp_next_peak_board"] = AutoRate(observed.Sum(c => (long)c.OppNextTurnPeakBoardCount), observed.Length),
            ["avg_opp_next_peak_atk"] = AutoRate(observed.Sum(c => c.OppNextTurnPeakBoardAtk), observed.Length),
            ["pct_opp_flooded_3plus_with_0_clears"] = AutoRate(
                followed.Count(c => c.OppNextTurnPeakBoardCount >= 3 && c.OwnHadClearNextTurn == false), followed.Length)
        };
    }

    private sealed record AoePosition(int Seed, int Seat, string Primary, string Opponent, int Turn, int StepIndex,
        int[] PrefixLegalIndices, string StateKey, string[] AoeCardIds, int EnemyMinionsBefore,
        long EnemyTotalAtkBefore, long EnemyTotalHpBefore)
    {
        public string CastAction { get; init; }
        public string HoldAction { get; init; }
        public string Label { get; init; }
        public int UsableWorlds { get; init; }
        public double CastWins { get; init; }
        public double HoldWins { get; init; }
        public double? CastWr { get; init; }
        public double? HoldWr { get; init; }
        public double? Diff { get; init; }
        public int CastBetter { get; init; }
        public int HoldBetter { get; init; }
        public double PValue { get; init; }
    }

    private static (Game Game, AutoMatchTrace Trace, List<PlayerTask> Current, ImportedDeck Primary, ImportedDeck Opponent)
        ReplayAoePosition(AoePosition item, AutoRun run, Dictionary<string, ImportedDeck[]> decks)
    {
        if (string.IsNullOrEmpty(item.StateKey) || item.PrefixLegalIndices == null || item.PrefixLegalIndices.Any(i => i < 0))
            throw new InvalidDataException("Invalid AOE replay prefix or state key.");
        return ReplayComboCase(new ComboCase(item.Seed, item.Seat, item.Primary, item.Opponent,
            item.Turn, item.StepIndex, item.PrefixLegalIndices, null, null, null, null, 0, 0, 0,
            false, "aoe", item.StateKey), run, decks);
    }

    private static Dictionary<string, ImportedDeck[]> AoeDeckLookup(AutoRun run) =>
        run.Decks.GroupBy(deck => deck.Label).ToDictionary(group => group.Key, group => group.ToArray());

    public static int AutoStoneAoeMine(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("first", "6960000");
        options.TryAdd("workers", "12");
        options.TryAdd("unistone", "runs/v63-unistone-g4/unistone-s0.json");
        var run = new AutoRun(options, seeds: 120);
        if (run.Seeds.Explicit?.Any(s => s is >= 6800000 and < 6810400)
            ?? (run.First < 6810400 && (long)run.First + run.Games / 2 > 6800000))
            throw new ArgumentException("Mining seeds must be disjoint from 6800000..6810399.");
        int maxCases = V7Int(options, "max_cases", 120), worlds = V7Int(options, "worlds", 24);
        int minWorlds = V7Int(options, "min_worlds", 16);
        double minDiff = V7Double(options, "min_diff", 0.08), maxP = V7Double(options, "max_p", 0.25);
        if (maxCases < 1 || worlds < 1 || minWorlds < 1 || minWorlds > worlds ||
            !(minDiff >= 0 && minDiff <= 1) || !(maxP >= 0 && maxP <= 1))
            throw new ArgumentException("Invalid max_cases, worlds, min_worlds, min_diff, or max_p.");
        if (options.GetValueOrDefault("search", "beam") != "beam")
            throw new ArgumentException("AOE mining requires search=beam.");
        string outPath = options.GetValueOrDefault("out", "aoe-timing-v1.jsonl");
        string reportPath = options.GetValueOrDefault("report", "aoe-timing-v1-report.json");
        AoeDistinctPaths(outPath, reportPath);
        var beam = AutoExpertSettings(options, run.Brain);
        var decks = AoeDeckLookup(run);
        var harvested = new List<AoePosition>[run.Games];
        var timer = Stopwatch.StartNew();
        run.Play(1, (index, seed, seat, _, primary, opponent) =>
        {
            try
            {
                var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
                var trace = ComboTrace(run, seed, seat, primary, opponent);
                var prefix = new List<int>();
                var found = new List<AoePosition>();
                int harvestedTurn = -1;
                MetaPlayMatch(deck1, deck2, seed, run.Meta, beam, beam, 0, 0, false, false, run.Brain,
                    beforeDecision: trace.BeforeDecision, afterTask: trace.AfterTask,
                    observeDecision: (game, legal, task) =>
                    {
                        var own = task.Controller;
                        if (own.PlayerId == seat && game.Step == Step.MAIN_ACTION && own.Choice == null &&
                            game.Turn != harvestedTurn && own.Opponent.BoardZone.Count is 1 or 2 &&
                            legal.Any(IsClearCast) && !LethalBound.Plausible(trace.Facts(game, own)))
                        {
                            var board = own.Opponent.BoardZone;
                            found.Add(new AoePosition(seed, seat, primary.Label, opponent.Label, game.Turn, prefix.Count,
                                prefix.ToArray(), ComboStateKey(game, seat),
                                own.HandZone.Select(c => c.Card.Id).Where(IsImmediateClear).Distinct(StringComparer.Ordinal).ToArray(),
                                board.Count, board.Sum(m => (long)m.AttackDamage), board.Sum(m => (long)m.Health)));
                            harvestedTurn = game.Turn;
                        }
                        int legalIndex = legal.IndexOf(task);
                        if (legalIndex < 0) legalIndex = legal.FindIndex(t => BotAction.From(t).Equals(BotAction.From(task)));
                        if (legalIndex < 0) throw new InvalidOperationException("Harvest action not found in legal list.");
                        prefix.Add(legalIndex);
                        trace.BeforeTask(game, legal, task, record: false);
                    });
                harvested[index] = found;
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                AoeError("harvest", seed, seat, error);
            }
        });

        var positions = harvested.OfType<List<AoePosition>>().SelectMany(rows => rows).ToArray();
        Console.Error.WriteLine($"AOE mining harvested {positions.Length} positions from {harvested.Count(rows => rows != null)} games.");
        var results = new AoePosition[positions.Length];
        Parallel.For(0, positions.Length, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, index =>
        {
            var item = positions[index];
            try
            {
                results[index] = Label(item);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                AoeError("label", item.Seed, item.Seat, error, item.Turn, item.StepIndex);
            }
        });
        var labeled = results.Where(result => result != null).ToArray();
        var kept = labeled.Where(result => result.Label is "hold" or "cast").Take(maxCases).ToArray();
        using (var output = V7Output(outPath))
            foreach (var item in kept) output.WriteLine(JsonSerializer.Serialize(item, AoeJson));
        int harvestErrors = harvested.Count(rows => rows == null), labelErrors = positions.Length - labeled.Length;
        AoeSummary(reportPath, new
        {
            first = run.First, seeds = run.Games / 2, games = run.Games - harvestErrors, harvested = positions.Length,
            labeled_hold = labeled.Count(item => item.Label == "hold"),
            labeled_cast = labeled.Count(item => item.Label == "cast"),
            ambiguous = labeled.Count(item => item.Label == "ambiguous"),
            written = kept.Length, worlds, min_worlds = minWorlds, min_diff = minDiff, max_p = maxP,
            mean_abs_diff = labeled.Average(item => item.Diff is double diff ? Math.Abs(diff) : (double?)null),
            unusable_world_pairs = labeled.Sum(item => (long)worlds - item.UsableWorlds),
            harvest_errors = harvestErrors, label_errors = labelErrors, seconds = timer.Elapsed.TotalSeconds
        });
        return harvestErrors + labelErrors == 0 ? 0 : 1;

        AoePosition Label(AoePosition item)
        {
            var (game, trace, legal, primary, opponent) = ReplayAoePosition(item, run, decks);
            var (deck1, deck2) = item.Seat == 1 ? (primary, opponent) : (opponent, primary);
            var teacher = new AoeTurnTeacher(BuildCleanGolden(primary, run.Brain, beam.Budget), beam);
            int rootSeed = Salt(item.Seed, item.Seat, unchecked(item.StepIndex * 31 + 10007));
            var root = AoeFairView(game, item.Seat, rootSeed, trace);
            var castAction = legal.Where(IsClearCast).Select(BotAction.From).Distinct()
                .Select(action => (Action: action, Plan: teacher.Plan(root, hold: false, action)))
                .Where(candidate => candidate.Plan.Line.Length > 0)
                .OrderByDescending(candidate => candidate.Plan.Score)
                .ThenBy(candidate => candidate.Action.ToString(), StringComparer.Ordinal)
                .Select(candidate => candidate.Action).FirstOrDefault()
                ?? throw new InvalidDataException("No AOE cast could be planned from the replay.");
            var holdAction = teacher.Plan(root, hold: true).Line.FirstOrDefault()
                ?? throw new InvalidDataException("No hold move could be planned from the replay.");
            _ = holdAction.Resolve(legal.Where(task => !IsClearCast(task)));

            int usable = 0, holdBetter = 0, castBetter = 0;
            double holdWins = 0, castWins = 0;
            string firstWorldError = null;
            for (int w = 0; w < worlds; w++)
            {
                int worldSeed = Salt(item.Seed, item.Seat, unchecked(w * 7919 + item.StepIndex * 31 + 10007));
                try
                {
                    var view = w == 0 ? root : AoeFairView(game, item.Seat, worldSeed, trace);
                    var world = World(view, primary, opponent, item.Seat, worldSeed);
                    double castScore = Score(world.CloneExact(history: true), view, castAction, hold: false, worldSeed);
                    double holdScore = Score(world.CloneExact(history: true), view, holdAction, hold: true, worldSeed);
                    usable++;
                    castWins += castScore;
                    holdWins += holdScore;
                    if (castScore > holdScore) castBetter++;
                    if (holdScore > castScore) holdBetter++;
                }
                catch (Exception error) when (error is not OutOfMemoryException)
                {
                    firstWorldError ??= $"{error.GetType().Name}: {error.Message}";
                }
            }
            if (usable == 0)
                Console.Error.WriteLine($"AOE label seed {item.Seed} seat {item.Seat} turn {item.Turn}: no usable world pairs ({firstWorldError}).");

            double? castWr = AutoRate(castWins, usable), holdWr = AutoRate(holdWins, usable);
            double? diff = holdWr - castWr;
            double p = ComboSignTest(holdBetter, castBetter);
            string label = usable >= minWorlds && diff is double d && Math.Abs(d) >= minDiff && p <= maxP
                ? (d > 0 ? "hold" : "cast") : "ambiguous";
            return item with
            {
                Label = label, CastAction = castAction.ToString(), HoldAction = holdAction.ToString(), UsableWorlds = usable,
                CastWins = castWins, HoldWins = holdWins, CastWr = castWr, HoldWr = holdWr, Diff = diff,
                CastBetter = castBetter, HoldBetter = holdBetter, PValue = p
            };

            double Score(Game branch, FairBotState view, BotAction firstAction, bool hold, int worldSeed)
            {
                teacher.PlayTurn(branch, view, item, firstAction, hold, worldSeed);
                int winner = branch.State == State.COMPLETE ? Winner(branch)
                    : MetaPlayMatch(deck1, deck2, worldSeed, run.Meta, beam, beam, 0, 0, false, false, run.Brain,
                        initialGame: branch).Winner;
                return winner == item.Seat ? 1.0 : winner == 0 ? 0.5 : 0.0;
            }
        }
    }

    private static FairBotState AoeFairView(Game game, int seat, int seed, AutoMatchTrace trace = null) =>
        FairBotState.Create(game, seat, seed, DeckStyle.Control,
            new FairOptions { TrackOwnDeck = true, Observations = trace?.Ledger(seat),
                RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
                ShowOwnCarriedCards = true, ShowPublicCaptures = true });

    private sealed class AoeTurnTeacher(GoldenPilot pilot, MetaPlaySettings settings)
    {
        public (BotAction[] Line, double Score) Plan(FairBotState view, bool hold, BotAction first = null)
        {
            var profile = pilot.Profile;
            var evaluator = new DeckPlanEvaluator(pilot.Plan, profile.Budget.Brain)
            {
                RecurringValue = profile.Fixes.On("recurring-value"), ZeroDoomed = profile.Fixes.On("doomed-minions"),
                DeathFixes = profile.Fixes, TriggerFixes = profile.Fixes, OwnDeckValue = profile.Fixes.On("own-deck-value")
            };
            var own = Seat(view.FingerprintGame, view.Facts.Own.PlayerId);
            evaluator.SetOpponentEvidence(view.ReplyClass, ExtractPublicPlays(view.FingerprintGame, own.Opponent.Id));
            if (evaluator.TriggerValue) evaluator.SetTriggerEvidence(view.OwnEvidence, view.OpponentEvidence);
            var hooks = settings.MetaEns?.CreateHooks(settings.HMix, settings.NnScale, settings.ReplyMode)
                ?? settings.UniEns?.CreateHooks(settings.HMix, settings.NnScale, settings.ReplyMode);
            var savedHook = DeckPlanEvaluator.NeuralSearchOverride;
            try
            {
                DeckPlanEvaluator.NeuralSearchOverride = hooks?.SearchHook;
                var hand = view.Facts.Own.Hand;
                var held = hold ? hand.Where(c => IsImmediateClear(c.CardId)).Select(c => c.EntityId).ToArray() : [];
                var beam = new TurnBeam(view, s => s.Evaluate(evaluator), profile.Budget.PlanNodes,
                    profile.Budget.OwnBeamWidth, endTurn: false, plan: evaluator,
                    dedupe: profile.Budget.Dedupe, prune: profile.Budget.Brain?.Prune == true,
                    firstAction: first, heldSources: held, attackAllocation: profile.Fixes.On("attack-allocation"),
                    faceTieBreak: profile.Fixes.On("face-tiebreak"));
                while (!beam.IsDone) beam.StepNode();

                var best = TurnLine.Rank(beam.ScoredLeaves)
                    .FirstOrDefault(line => (first == null || first.Equals(line.Actions.FirstOrDefault())) &&
                        (!hold || IsHoldLine(line.Actions)));
                if (best != null && best.Actions.Count > 0)
                {
                    var end = best.Actions[^1].Type == PlayerTaskType.END_TURN ? null :
                        best.State.Actions.FirstOrDefault(action => action.Type == PlayerTaskType.END_TURN);
                    return (end == null ? best.Actions.ToArray() : [.. best.Actions, end], best.Value);
                }
                var pass = first == null
                    ? view.Actions.FirstOrDefault(action => action.Type == PlayerTaskType.END_TURN)
                        ?? view.Actions.FirstOrDefault(action => action.Type == PlayerTaskType.CHOOSE)
                    : null;
                return pass == null ? ([], double.NegativeInfinity) : ([pass], best?.Value ?? view.Evaluate(evaluator));

                bool IsHoldLine(List<BotAction> line)
                {
                    // A newly drawn, generated, or transformed clear is not covered by the starting held-source set.
                    var simulated = view;
                    try
                    {
                        int lastPlay = line.FindLastIndex(action => action.Type == PlayerTaskType.PLAY_CARD);
                        for (int i = 0; i <= lastPlay; i++)
                        {
                            var action = line[i];
                            if (action.Type == PlayerTaskType.END_TURN) break;
                            if (action.Type == PlayerTaskType.PLAY_CARD && simulated.Facts.Own.Hand
                                .Any(c => c.EntityId == action.Source && IsImmediateClear(c.CardId))) return false;
                            if (i < lastPlay) simulated = simulated.Apply(action);
                        }
                        return true;
                    }
                    catch (Exception error) when (FairHistory.IsPrivate(error) || error is SimulationFailureException)
                    {
                        return false;
                    }
                }
            }
            finally
            {
                DeckPlanEvaluator.NeuralSearchOverride = savedHook;
            }
        }

        public void PlayTurn(Game game, FairBotState root, AoePosition item, BotAction first, bool hold, int seed)
        {
            bool cast = false;
            var line = new Queue<BotAction>(Plan(root, hold, first).Line);
            for (int offset = 0; game.State != State.COMPLETE && game.Turn == item.Turn; offset++)
            {
                var all = Legal(game, item.StepIndex + offset);
                if (all[0].Controller.PlayerId != item.Seat)
                    throw new InvalidOperationException("Unexpected actor during AOE benchmark turn.");
                var legal = hold ? all.Where(task => !IsClearCast(task)).ToList() : all;
                PlayerTask task;
                if (offset == 0)
                {
                    task = first.Resolve(legal);
                    if (line.TryPeek(out var head) && head.Equals(first)) line.Dequeue();
                }
                else if (line.TryDequeue(out var next) && legal.FirstOrDefault(t => next.Equals(BotAction.From(t))) is { } planned)
                    task = planned;
                else if (legal.Count == 1)
                {
                    task = legal[0];
                    line.Clear();
                }
                else
                {
                    var view = AoeFairView(game, item.Seat, Salt(seed, item.Seat, offset));
                    line = new Queue<BotAction>(Plan(view, hold).Line);
                    task = line.TryDequeue(out next) ? legal.FirstOrDefault(t => next.Equals(BotAction.From(t))) : null;
                    task ??= legal.FirstOrDefault(t => t.PlayerTaskType == PlayerTaskType.END_TURN)
                        ?? throw new InvalidOperationException("Could not settle a legal benchmark action.");
                }
                cast |= IsClearCast(task);
                Apply(game, task);
            }
            if (cast == hold || game.State != State.COMPLETE &&
                (game.Turn != item.Turn + 1 || game.CurrentPlayer.PlayerId != 3 - item.Seat))
                throw new InvalidOperationException("AOE branch did not finish the required turn.");
        }
    }

    private sealed record AoeEvaluation(bool ChoseCast, double ElapsedMs);

    public static int AutoStoneAoeEval(string[] args)
    {
        var options = V7Options(args);
        string inputPath = V7Path(V7Required(options, "in"));
        string outPath = options.GetValueOrDefault("out", "aoe-timing-v1-eval.json");
        AoeDistinctPaths(inputPath, outPath);
        var cases = File.ReadLines(inputPath).Where(line => !string.IsNullOrWhiteSpace(line))
            .Select(line => JsonSerializer.Deserialize<AoePosition>(line, AutoJson)
                ?? throw new InvalidDataException("Null AOE case.")).ToArray();
        foreach (var item in cases) ValidateDevSeedRange(item.Seed, 1, options);
        if (cases.Any(item => item.Label is not ("hold" or "cast") || item.HoldWr is not (>= 0 and <= 1) ||
            item.CastWr is not (>= 0 and <= 1)))
            throw new InvalidDataException("Expected labeled AOE cases with valid holdWr and castWr.");
        var run = new AutoRun(options, seeds: 1);
        using var policy = new AoePolicy(options, run);
        var decks = AoeDeckLookup(run);
        var replayed = new bool[cases.Length];
        var results = new AoeEvaluation[cases.Length];
        Parallel.For(0, cases.Length, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, index =>
        {
            var item = cases[index];
            try
            {
                var (game, trace, _, primary, opponent) = ReplayAoePosition(item, run, decks);
                replayed[index] = true;
                var (deck1, deck2) = item.Seat == 1 ? (primary, opponent) : (opponent, primary);
                var learner = policy.ForSeat(item.Seed, item.Seat, primary, trace);
                bool choseCast = false, endedTurn = false;
                var timer = Stopwatch.StartNew();
                MetaPlayMatch(deck1, deck2, item.Seed, run.Meta, item.Seat == 1 ? policy.Settings : null,
                    item.Seat == 2 ? policy.Settings : null, 0, 0, false, false, run.Brain,
                    selectAction: learner == null ? null : (state, _, legal) => learner.Choose(state, legal, recordPolicy: false),
                    externalSeat: learner == null ? 0 : item.Seat, initialGame: game,
                    beforeDecision: trace.BeforeDecision,
                    observeDecision: (state, legal, task) =>
                    {
                        choseCast |= IsClearCast(task);
                        endedTurn = task.PlayerTaskType == PlayerTaskType.END_TURN;
                        trace.BeforeTask(state, legal, task, record: false);
                    },
                    afterTask: trace.AfterTask, allowSearchFallback: learner == null,
                    stopBeforeDecision: (state, legal) => endedTurn || state.Turn != item.Turn ||
                        legal[0].Controller.PlayerId != item.Seat);
                results[index] = new AoeEvaluation(choseCast, timer.Elapsed.TotalMilliseconds);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                AoeError("eval", item.Seed, item.Seat, error, item.Turn, item.StepIndex);
            }
        });

        var all = Enumerable.Range(0, cases.Length).ToArray();
        var summary = Stats(all);
        summary["policy"] = policy.Name;
        summary["by_decision_turn"] = AoeTurnBuckets.Select((bucket, i) => (bucket, i)).ToDictionary(
            pair => pair.bucket, pair => Stats(all.Where(i => AoeBucket(cases[i].Turn) == pair.i).ToArray()));
        AoeSummary(outPath, summary);
        return results.All(result => result != null) ? 0 : 1;

        Dictionary<string, object> Stats(int[] indices)
        {
            var evaluated = indices.Where(i => results[i] != null).ToArray();
            var holds = evaluated.Where(i => cases[i].Label == "hold").ToArray();
            var casts = evaluated.Where(i => cases[i].Label == "cast").ToArray();
            bool Correct(int i) => results[i].ChoseCast == (cases[i].Label == "cast");
            return new Dictionary<string, object>
            {
                ["cases"] = indices.Length, ["replayed_ok"] = indices.Count(i => replayed[i]),
                ["evaluated"] = evaluated.Length, ["errors"] = indices.Length - evaluated.Length,
                ["hold_cases"] = indices.Count(i => cases[i].Label == "hold"),
                ["cast_cases"] = indices.Count(i => cases[i].Label == "cast"),
                ["overall_acc"] = AutoRate(evaluated.Count(Correct), evaluated.Length),
                ["hold_recall"] = AutoRate(holds.Count(Correct), holds.Length),
                ["cast_recall"] = AutoRate(casts.Count(Correct), casts.Length),
                ["mean_wr_regret"] = AutoRate(evaluated.Where(i => !Correct(i))
                    .Sum(i => Math.Abs(cases[i].HoldWr.Value - cases[i].CastWr.Value)), evaluated.Length),
                ["avg_turn_ms"] = AutoRate(evaluated.Sum(i => results[i].ElapsedMs), evaluated.Length)
            };
        }
    }

    private static void AoeSummary(string path, object summary)
    {
        string json = JsonSerializer.Serialize(summary);
        using var output = V7Output(path);
        output.WriteLine(json);
        Console.WriteLine(json);
    }

    private static void AoeDistinctPaths(string first, string second)
    {
        if (string.Equals(Path.GetFullPath(first), Path.GetFullPath(second),
            OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
            throw new ArgumentException("Input and output paths must be distinct.");
    }

    private static void AoeError(string phase, int seed, int seat, Exception error, int? turn = null, int? step = null) =>
        Console.Error.WriteLine($"AOE {phase} seed {seed} seat {seat}" +
            (turn.HasValue ? $" turn {turn} step {step}" : "") + $": {error.GetType().Name}: {error.Message}");
}
