extern alias simulator;
using System.Diagnostics;
using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using Simulation = simulator::HsSim.Simulation;

internal static partial class TurnValueExperiment
{
    private sealed record CandidateDumpTarget(string CaseId, string Category, int Seed, int Seat, int Turn,
        string Deck, string OppDeck, string[] ExpectedActions, string[] ReferenceBetterLine, string Note);

    private sealed record DumpRootAction(int Index, string ActionText, double PriorLogit, double PriorProb,
        int PriorRank, bool InActiveTopM, int Visits, double? AggScore, bool Chosen);

    private sealed record DumpCandidatePlan(int RankByA, bool IsChosenBestLane, int RootIndex, string RootActionText,
        int WorldIndex, int RolloutCount, string[] Actions, double ScoreA, float? VLogit, bool IsTerminal,
        int? EndUnspentMana, int EndOwnEffHp, int EndOppEffHp, string[] EndOwnBoard, string[] EndOppBoard,
        string BoardLethalOutcome, bool SurvivesBoardLethal, string[] OppBoardLethalLine);

    private sealed record CandidateDumpRecord(string CaseId, string Category, int Seed, int Seat, int Turn,
        int SearchIndexInTurn, string Deck, string OppDeck, string Note, int StartMana, int StartOwnEffHp,
        int StartOppEffHp, string[] StartOwnHandCardIds, string[] StartOwnBoard, string[] StartOppBoard,
        int TotalK, int GumbelM, bool LethalBoostTriggered, int TotalRolloutsRecorded, int DistinctPlanCount,
        int ChosenRootIndex, string ChosenActionText, DumpRootAction[] RootActions, DumpCandidatePlan[] Candidates,
        bool AnyCandidateSurvivesBoardLethal, int? BestSurvivingRankByA, bool ChosenSurvivesBoardLethal,
        string[] ActualTurnActions, string[] ExpectedActions, string[] ReferenceBetterLine);

    private sealed record GumbelSearchSnapshot(Game Start, int Actor, BotAction[] Moves, float[] RootLogits,
        int[] InitialActive, int[] Visits, AutoQAggregation QStats, int Chosen,
        AutoStoneSeatPolicy.SearchLane ChosenBestLane,
        IReadOnlyList<(AutoStoneSeatPolicy.SearchLane Lane, double Score)> AllRollouts,
        FairBotState Root, FairBotState SecondRoot, int TotalK, bool LethalBoostTriggered);

    private sealed class CandidateDumpTracker(int seed, int seat, string deck, string oppDeck, HashSet<int> targetTurns = null)
    {
        private sealed class TurnCapture
        {
            public readonly List<CandidateDumpRecord> Searches = [];
            public readonly List<string> Actions = [];
        }

        private readonly Dictionary<int, TurnCapture> turns = [];
        private readonly SrbRenderCards cards = new();

        public bool ShouldObserve(int turn) => targetTurns == null || targetTurns.Contains(turn);

        private TurnCapture Capture(int turn)
        {
            if (!turns.TryGetValue(turn, out var capture)) turns.Add(turn, capture = new TurnCapture());
            return capture;
        }

        public void ObserveSearch(GumbelSearchSnapshot snapshot)
        {
            var searches = Capture(snapshot.Start.Turn).Searches;
            searches.Add(BuildCandidateDump(snapshot, seed, deck, oppDeck, searches.Count, cards));
        }

        public void ObserveDecision(Game game, List<PlayerTask> _, PlayerTask task)
        {
            if (game.Step == Step.BEGIN_MULLIGAN || task.Controller.PlayerId != seat || !ShouldObserve(game.Turn))
                return;
            var snapshot = game.CloneExact(history: true);
            var move = BotAction.From(task);
            var cloneTask = Simulation.Legal(snapshot).FirstOrDefault(t => t.Controller.PlayerId == seat &&
                move.Equals(BotAction.From(t)));
            Capture(snapshot.Turn).Actions.Add(cloneTask == null ? move.ToString() : AutopsyRender(snapshot, cloneTask, cards));
        }

        public IEnumerable<CandidateDumpRecord> Records(CandidateDumpTarget target = null)
        {
            foreach (var (turn, capture) in turns)
            {
                if (target != null && target.Turn != turn) continue;
                var actions = capture.Actions.ToArray();
                foreach (var record in capture.Searches)
                    yield return record with
                    {
                        CaseId = target?.CaseId, Category = target?.Category, Note = target?.Note,
                        Deck = target?.Deck ?? record.Deck, OppDeck = target?.OppDeck ?? record.OppDeck,
                        ActualTurnActions = actions, ExpectedActions = target?.ExpectedActions ?? [],
                        ReferenceBetterLine = target?.ReferenceBetterLine ?? []
                    };
            }
        }
    }

    private static CandidateDumpRecord BuildCandidateDump(GumbelSearchSnapshot snapshot, int seed, string deck,
        string oppDeck, int searchIndex, SrbRenderCards cards)
    {
        var (start, actor, moves, logits, initialActive, visits, qStats, chosen, chosenBest, rollouts,
            root, secondRoot, totalK, boost) = snapshot;
        var own = Seat(start, actor);
        var opp = own.Opponent;
        var tasks = new Dictionary<BotAction, PlayerTask>();
        foreach (var task in Simulation.Legal(start))
            if (task.Controller.PlayerId == actor) tasks.TryAdd(BotAction.From(task), task);
        var actionTexts = Array.ConvertAll(moves, move => tasks.TryGetValue(move, out var task)
            ? AutopsyRender(start, task, cards) : move.ToString());
        var active = initialActive.ToHashSet();
        var rootActions = Enumerable.Range(0, moves.Length).OrderByDescending(i => logits[i])
            .Select((i, rank) => new DumpRootAction(i, actionTexts[i], logits[i], Math.Exp(AutoLogProb(logits, i, 1)),
                rank + 1, active.Contains(i), visits[i], visits[i] > 0 ? qStats.AggScore(i) : null, i == chosen))
            .ToArray();

        // The full action key preserves different lines that happen to reach the same evaluation state.
        var candidates = rollouts.GroupBy(item => string.Join("|", item.Lane.Path.Select(action => action.ToString())),
                StringComparer.Ordinal)
            .Select(group => (Best: group.MaxBy(item => (item.Score, item.Lane == chosenBest)), Count: group.Count()))
            .OrderByDescending(item => item.Best.Score)
            .Select((item, rank) =>
            {
                var (lane, score) = item.Best;
                return BuildDumpCandidate(lane, score, rank + 1, lane == chosenBest, item.Count,
                    actionTexts[lane.RootIndex], lane.WorldIndex == 0 ? root : secondRoot, actor, seed, cards);
            }).ToArray();
        int? bestSurvivingRank = candidates.FirstOrDefault(candidate => candidate.SurvivesBoardLethal)?.RankByA;
        return new CandidateDumpRecord(null, null, seed, actor, start.Turn, searchIndex, deck, oppDeck, null,
            own.RemainingMana, AutopsyHp(own), AutopsyHp(opp), own.HandZone.Select(AutoCardId).ToArray(),
            AutopsyBoard(own), AutopsyBoard(opp), totalK, initialActive.Length, boost, rollouts.Count, candidates.Length,
            chosen, chosen >= 0 ? actionTexts[chosen] : null, rootActions, candidates,
            bestSurvivingRank.HasValue, bestSurvivingRank,
            candidates.Any(candidate => candidate.IsChosenBestLane && candidate.SurvivesBoardLethal), [], [], []);
    }

    private static DumpCandidatePlan BuildDumpCandidate(AutoStoneSeatPolicy.SearchLane lane, double score, int rank,
        bool chosenBest, int count, string rootAction, FairBotState root, int actor, int seed, SrbRenderCards cards)
    {
        var end = lane.State.FingerprintGame.CloneExact(history: true);
        var own = Seat(end, actor);
        var opp = own.Opponent;
        bool terminal = lane.State.IsTerminal;
        string outcome = LethalOutcome.Incomplete.ToString();
        bool survives = false;
        string[] lethalLine = [];
        if (terminal)
        {
            survives = Winner(end) == actor;
            outcome = survives ? "TerminalOwnWin" : "TerminalOwnLoss";
        }
        else if (end.CurrentPlayer.PlayerId == 3 - actor)
        {
            var result = BoardOnlyLethalSearch(end, 3 - actor, seed, null, allowHeroPower: true, cap: 1500);
            outcome = result.Outcome.ToString();
            survives = result.Outcome == LethalOutcome.None;
            lethalLine = result.Line;
        }

        int? mana = lane.BeforeEnd == null ? null
            : Seat(lane.BeforeEnd.FingerprintGame.CloneExact(history: true), actor).RemainingMana;
        return new DumpCandidatePlan(rank, chosenBest, lane.RootIndex, rootAction, lane.WorldIndex, count,
            RenderDumpPlan(root, lane.Path, actor, cards), score, lane.EvaluatedVLogit, terminal, mana,
            AutopsyHp(own), AutopsyHp(opp), AutopsyBoard(own), AutopsyBoard(opp), outcome, survives, lethalLine);
    }

    private static string[] RenderDumpPlan(FairBotState root, IReadOnlyList<BotAction> path, int actor, SrbRenderCards cards)
    {
        var game = root.FingerprintGame.CloneExact(history: true);
        var actions = path.Select(action => action.ToString()).ToArray();
        for (int i = 0; i < path.Count; i++)
        {
            try
            {
                var task = Simulation.Legal(game).FirstOrDefault(t => t.Controller.PlayerId == actor &&
                    path[i].Equals(BotAction.From(t)));
                if (task == null) break;
                actions[i] = AutopsyRender(game, task, cards);
                if (i + 1 < path.Count) Apply(game, task);
            }
            catch (Exception error) when (error is not OutOfMemoryException) { break; }
        }
        return actions;
    }

    private static Dictionary<string, string> CandidateDumpOptions(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("opp_model", "v5");
        options.TryAdd("opp_budget", "medium");
        options.TryAdd("workers", "12");
        options.TryAdd("search_mode", "gumbel");
        options.TryAdd("q_agg", "world2max");
        options.TryAdd("rollout_k", "16");
        options.TryAdd("gumbel_m", "8");
        options.TryAdd("lethal_k", "64");
        options.TryAdd("plan_reuse", "1");
        options.TryAdd("eot_eval", "delta");
        options.TryAdd("q_norm", "minmax");
        options.TryAdd("delta_v_beta", "0.0");
        options.TryAdd("lethal_ms", "15");
        options.TryAdd("mull_draws", "16");
        return options;
    }

    public static int AutoStoneCandidateDump(string[] args)
    {
        var timer = Stopwatch.StartNew();
        var options = CandidateDumpOptions(args);
        string targetsPath = V7Required(options, "targets"), outputPath = V7Required(options, "out");
        if (string.Equals(Path.GetFullPath(targetsPath), Path.GetFullPath(outputPath),
                OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
            throw new ArgumentException("targets and out must refer to distinct files.");
        var targets = File.ReadLines(targetsPath).Select((line, index) => (Line: line, Number: index + 1))
            .Where(row => !string.IsNullOrWhiteSpace(row.Line))
            .Select(row => JsonSerializer.Deserialize<CandidateDumpTarget>(row.Line, AutoJson) ??
                throw new InvalidDataException($"Null target at line {row.Number}.")).ToArray();
        if (targets.Any(target => target.Seat is not (1 or 2) || target.Turn < 1))
            throw new InvalidDataException("Each target must have a seat in 1..2 and a positive turn.");
        foreach (var target in targets) ValidateDevSeedRange(target.Seed, 1, options);

        var run = new AutoRun(options, seeds: 1);
        var search = AutoSearch(options, duel: true);
        if (search.SearchMode != "gumbel" || search.RolloutK <= 1)
            throw new ArgumentException("Candidate dump requires search_mode=gumbel and rollout_k > 1.");
        if (!options["opp_model"].Equals("v5", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Candidate dump requires opp_model=v5.");
        int lethalMs = V7Int(options, "lethal_ms", 15), mullDraws = V7Int(options, "mull_draws", 16);
        if (lethalMs < 0 || mullDraws < 1)
            throw new ArgumentException("Expected lethal_ms >= 0 and mull_draws >= 1.");
        bool fixture = options.GetValueOrDefault("fixture") == "1";
        using var client = fixture ? null : new AutoStoneGpuClient(V7Required(options, "model"));
        IAutoStoneEvaluator model = fixture ? new SrbMockEvaluator() : client;
        var v63 = AutoV63Context.Create(search, run.Brain);
        var truncOpp = AutoTruncOppContext.Create(search, options, run);
        var settings = AutoOpponentSettings(options, run.Brain, v5: true);
        using var output = V7Output(outputPath);

        var groups = targets.GroupBy(target => (target.Seed, target.Seat)).ToArray();
        int dumped = 0, errors = 0;
        Parallel.ForEach(groups, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, group =>
        {
            var (seed, seat) = group.Key;
            try
            {
                var (primary, opponent) = run.DeckPair(seed);
                var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
                var trace = new AutoMatchTrace(seed, deck1, deck2, run.Brain, captureOpening: false, privileged: false);
                var tracker = new CandidateDumpTracker(seed, seat, primary.Label, opponent.Label,
                    group.Select(target => target.Turn).ToHashSet());
                var policy = new AutoStoneSeatPolicy(model, seed, seat, primary, 0, lethalMs, search, trace, 0, mullDraws,
                    v63, truncOpp: truncOpp)
                {
                    ObserveGumbel = tracker.ObserveSearch,
                    ShouldObserveGumbelTurn = tracker.ShouldObserve
                };
                int maxTargetTurn = group.Max(target => target.Turn);
                AutoPlayMatch(run, seed, seat, primary, opponent, trace, policy, null, settings, record: false,
                    observeDecision: tracker.ObserveDecision,
                    stopBeforeDecision: (live, _) => live.Step != Step.BEGIN_MULLIGAN && live.Turn > maxTargetTurn);

                foreach (var target in group)
                {
                    var lines = tracker.Records(target).Select(record => JsonSerializer.Serialize(record)).ToArray();
                    if (lines.Length == 0)
                    {
                        Console.Error.WriteLine($"seed {seed} seat {seat} turn {target.Turn}: no Gumbel search recorded for {target.CaseId}.");
                        Interlocked.Increment(ref errors);
                        continue;
                    }
                    lock (output)
                        foreach (var line in lines) output.WriteLine(line);
                    Interlocked.Add(ref dumped, lines.Length);
                }
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"seed {seed} seat {seat}: {error.GetType().Name}: {error.Message}");
                Interlocked.Increment(ref errors);
            }
        });

        output.Flush();
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            targets = targets.Length, games = groups.Length, dumped_records = dumped, errors, seconds = timer.Elapsed.TotalSeconds
        }));
        return errors == 0 && dumped >= targets.Length ? 0 : 1;
    }

    public static int AutoStoneCandidateDumpVerify(string[] args)
    {
        using var guard = V5PathGuard.Forbid();
        long hitsBefore = V5PathGuard.Hits;
        const int seed = 6975000;
        var checks = new Dictionary<string, bool>();
        var errors = new Dictionary<string, string>();
        var records = new List<CandidateDumpRecord>();
        int matches = 0;
        try
        {
            var options = CandidateDumpOptions(args);
            options["opp_model"] = "self";
            var run = new AutoRun(options, seeds: 1);
            var (primary, opponent) = V7DeckPair(run.Decks, seed);
            var search = AutoSearch(options, duel: true);
            var model = new SrbMockEvaluator();

            Verify("zero_perturbation", () =>
            {
                for (int seat = 1; seat <= 2; seat++)
                {
                    var baseline = Play(observe: false);
                    var observed = Play(observe: true);
                    Require(baseline == observed, $"Duel counters changed at seed {seed}, seat {seat}: {baseline} / {observed}.");
                    matches++;

                    (int Winner, int Turns, int DecisionCount, int LethalHits, int ReuseHits, int ReuseMisses, int BoostHits)
                        Play(bool observe)
                    {
                        var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
                        var trace = new AutoMatchTrace(seed, deck1, deck2, run.Brain, false, false);
                        var policy = new AutoStoneSeatPolicy(model, seed, seat, primary, 0, 0, search, trace, 0, 1);
                        var other = new AutoStoneSeatPolicy(model, seed, 3 - seat, opponent, 0, 0, search, trace, 0, 1);
                        var tracker = observe ? new CandidateDumpTracker(seed, seat, primary.Label, opponent.Label) : null;
                        if (tracker != null) policy.ObserveGumbel = tracker.ObserveSearch;
                        var (winner, turns) = AutoPlayMatch(run, seed, seat, primary, opponent, trace, policy, other,
                            null, record: false, observeDecision: tracker == null ? null : tracker.ObserveDecision);
                        if (tracker != null) records.AddRange(tracker.Records());
                        return (winner, turns, policy.DecisionCount, policy.LethalHits,
                            policy.PlanReuseHits, policy.PlanReuseMisses, policy.LethalBoostHits);
                    }
                }
            });

            Verify("rollout_accounting_and_topm", () =>
            {
                Require(records.Count > 0, "No Gumbel searches captured.");
                foreach (var group in records.GroupBy(record => (record.Seat, record.Turn)))
                    Require(group.Select(record => record.SearchIndexInTurn).SequenceEqual(Enumerable.Range(0, group.Count())),
                        $"Nonconsecutive search indices at {group.Key}.");
                foreach (var record in records)
                {
                    string where = $"seat {record.Seat} turn {record.Turn} search {record.SearchIndexInTurn}";
                    Require(record.TotalRolloutsRecorded == record.Candidates.Sum(candidate => candidate.RolloutCount),
                        $"Rollout accounting mismatch at {where}.");
                    Require(record.TotalRolloutsRecorded == record.RootActions.Sum(action => action.Visits) &&
                        record.TotalRolloutsRecorded <= record.TotalK, $"Visit accounting mismatch at {where}.");
                    Require(record.RootActions.Count(action => action.InActiveTopM) == record.GumbelM,
                        $"Top-m mismatch at {where}.");
                    Require(record.ChosenRootIndex == record.RootActions.Single(action => action.Chosen).Index,
                        $"Chosen root mismatch at {where}.");
                    Require(record.DistinctPlanCount == record.Candidates.Length &&
                        record.Candidates.Select(candidate => candidate.ScoreA).SequenceEqual(
                            record.Candidates.Select(candidate => candidate.ScoreA).OrderDescending()),
                        $"Candidate ordering mismatch at {where}.");
                    Require(record.ActualTurnActions.Length > 0, $"Missing executed actions at {where}.");
                }
            });

            Verify("board_lethal_classification", () =>
            {
                var game = CreateGame(primary, opponent, 1, seed, run.Meta);
                for (int step = 0; game.Step == Step.BEGIN_MULLIGAN; step++)
                    Apply(game, FastMove(game, Legal(game, step)));
                var own = game.CurrentPlayer;
                int actor = own.PlayerId;
                foreach (var player in new[] { own, own.Opponent })
                {
                    foreach (var card in player.HandZone.ToArray()) player.SetasideZone.Add(player.HandZone.Remove(card));
                    player.HeroPowerDisabled = true;
                }
                own.Hero.Health = 4;
                own.Hero.Armor = 0;
                own.BaseMana = 4;
                ((Minion)Entity.FromCard(own.Opponent, Cards.FromId("CS2_182"),
                    zone: own.Opponent.BoardZone)).IsExhausted = true;
                var taunt = Entity.FromCard(own, Cards.FromId("CS2_179"), zone: own.HandZone);
                var root = SrbFair(game.CloneExact(history: true), actor, seed, OwnDeckLedger.Observe(game, own, null));
                var tauntMove = root.Actions.Single(action => action.Type == PlayerTaskType.PLAY_CARD && action.Source == taunt.Id);
                var cards = new SrbRenderCards();
                var defended = Candidate(root.Apply(tauntMove), [tauntMove]);
                var bare = Candidate(root, []);
                Require(defended.SurvivesBoardLethal && defended.BoardLethalOutcome == "None" && defended.EndUnspentMana == 0,
                    $"Taunt candidate was not classified as safe: {defended.BoardLethalOutcome}.");
                Require(!bare.SurvivesBoardLethal && bare.BoardLethalOutcome == "Found" &&
                    bare.OppBoardLethalLine.Length > 0 && bare.EndUnspentMana == 4,
                    $"Bare pass was not classified as lethal: {bare.BoardLethalOutcome}.");

                DumpCandidatePlan Candidate(FairBotState beforeEnd, BotAction[] prefix)
                {
                    var end = beforeEnd.Actions.Single(action => action.Type == PlayerTaskType.END_TURN);
                    var lane = new AutoStoneSeatPolicy.SearchLane(0, 0, 0, beforeEnd.Apply(end), null, null)
                        { BeforeEnd = beforeEnd };
                    lane.Path.AddRange(prefix);
                    lane.Path.Add(end);
                    return BuildDumpCandidate(lane, 0, 1, false, 1, null, root, actor, seed, cards);
                }
            });
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            errors["setup"] = error.ToString();
        }
        long v5_hits = V5PathGuard.Hits - hitsBefore;
        bool passed = errors.Count == 0 && v5_hits == 0;
        Console.WriteLine(JsonSerializer.Serialize(new { passed, matches, recorded_searches = records.Count, checks, errors, v5_hits }, AutoJson));
        return passed ? 0 : 1;

        void Verify(string name, Action check)
        {
            try { check(); checks[name] = true; }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                checks[name] = false;
                errors[name] = error.Message;
            }
        }

        static void Require(bool condition, string message)
        {
            if (!condition) throw new InvalidOperationException(message);
        }
    }
}
