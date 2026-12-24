using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private sealed record ClockLabelDistribution(double[] Cdf, double Expected, int[] Counts, int ValidWorlds, int ErrorWorlds)
    {
        public static ClockLabelDistribution From(ClockDist dist) =>
            new(dist.Cdf, dist.Expected, dist.Counts, dist.ValidWorlds, dist.ErrorWorlds);
    }

    private sealed record ClockLabelRow(int Seed, int Seat, string Primary, string Opponent, int Turn,
        int OwnTurnIndex, string Kind, string RootId, int? CandIndex, bool IsChosen, bool Won,
        AutoState EotState, AutoEvent[] History, ClockLabelDistribution Goldfish, ClockLabelDistribution Survival,
        double PWinRace, bool HasNextTurnOutcome, bool? NextSurvived, int? NextOwnHp, int? NextOwnBoardCount,
        long? NextOwnBoardAtk);

    private sealed record ClockLabelOutcome(bool Survived, int OwnHp, int OwnBoardCount, long OwnBoardAtk);
    private sealed record ClockLabelPosition(Game Game, Game BeforeEnd, int HiddenSecrets, AutoState State,
        AutoEvent[] History, bool IsChosen);
    private sealed record ClockLabelEot(int Turn, int OwnTurnIndex, ClockLabelPosition Position)
    {
        public ClockLabelOutcome Outcome { get; set; }
    }

    private sealed record ClockLabelRoot(int Turn, int OwnTurnIndex, int SearchIndex, ClockLabelPosition[] Candidates);
    private sealed record ClockLabelGame(int Seed, int Seat, ImportedDeck Primary, string Opponent, int Winner,
        List<ClockLabelEot> Trajectory, List<ClockLabelRoot> Roots);

    private sealed partial class AutoStoneSeatPolicy
    {
        public (AutoState State, AutoEvent[] History) EncodeClockCandidate(SearchLane lane) =>
            (SimulationSample(lane.State, lane.Log, out _), lane.Log.Recent());
    }

    public static int AutoStoneClockLabel(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("first", "6860000");
        if (!options.ContainsKey("primary_decks")) options.TryAdd("primary_deck", ClockEgg);
        options.TryAdd("opp_model", "v5");
        options.TryAdd("opp_budget", "medium");
        options.TryAdd("two_layer", "1");
        options.TryAdd("deck_plans", V7Path("runs/v97-two-layer/deck_plans_all51_v31.json"));
        if (options["two_layer"] != "1" || options["opp_model"] != "v5" || options["opp_budget"] != "medium")
            throw new ArgumentException("Clock labeling requires two_layer=1, opp_model=v5 and opp_budget=medium.");

        int worlds = V7Int(options, "worlds", 16), horizon = V7Int(options, "max_turns", 8);
        int lethalCap = V7Int(options, "lethal_cap", 1500), includeTraj = V7Int(options, "include_traj", 1);
        int rootsPerGame = V7Int(options, "cand_roots_per_game", 4);
        int? rootLimit = options.ContainsKey("cand_roots") ? V7Int(options, "cand_roots", 0) : null;
        int maxCandidates = V7Int(options, "max_cands_per_root", 16);
        if (worlds < 1 || horizon is < 1 or > 8 || lethalCap < 1 || includeTraj is < 0 or > 1 ||
            rootsPerGame < 0 || rootLimit is < 0 || maxCandidates < 1)
            throw new ArgumentException("Invalid clock, trajectory or candidate limits.");

        string output = options.GetValueOrDefault("out", "exp/runs/v98-clock/b2-labels.jsonl");
        string summary = options.GetValueOrDefault("summary_out", "exp/runs/v98-clock/b2-summary.json");
        ClockCheckPaths(output, summary);
        foreach (string path in new[] { output, summary })
            for (var dir = new FileInfo(path).Directory; dir != null; dir = dir.Parent)
                if (dir.Name.StartsWith("snap-", StringComparison.OrdinalIgnoreCase))
                    throw new ArgumentException("Clock outputs cannot be written to a snapshot directory.");

        var run = new AutoRun(options, seeds: 8);
        if (Enumerable.Range(0, run.Games / 2).Any(i => run.DeckPair(run.Seeds.At(i)).Primary.Label != ClockEgg))
            throw new ArgumentException("Clock labeling requires primary_deck=Egg Warrior (the label is " + ClockEgg + ").");
        var search = AutoSearch(new()
        {
            ["search_mode"] = "gumbel", ["q_agg"] = "world2max", ["rollout_k"] = "16", ["gumbel_m"] = "8",
            ["lethal_k"] = "64", ["plan_reuse"] = "1", ["eot_eval"] = "delta", ["q_norm"] = "minmax",
            ["delta_v_beta"] = "0.0", ["two_layer"] = "1", ["deck_plans"] = options["deck_plans"]
        }, duel: true);
        string modelSpec = V7Required(options, "model");
        using var gpu = modelSpec == "mock" ? null : new AutoStoneGpuClient(modelSpec);
        IAutoStoneEvaluator model = (IAutoStoneEvaluator)gpu ?? new SrbMockEvaluator();
        var liveOpponent = AutoOpponentSettings(options, run.Brain, v5: true);
        int replayErrors = 0, clockErrors = 0;
        var replays = new ClockLabelGame[run.Games];

        // Live v5 replay must finish before the process-wide clock guard is entered.
        run.Play(1, (index, seed, seat, _, primary, opponent) =>
        {
            try
            {
                replays[index] = ClockLabelReplay(run, seed, seat, primary, opponent, model, search,
                    liveOpponent, includeTraj != 0, Math.Min(rootsPerGame, rootLimit ?? rootsPerGame), maxCandidates);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Interlocked.Increment(ref replayErrors);
                Console.Error.WriteLine($"Clock label replay {seed}/{seat}: {error.GetType().Name}: {error.Message}");
            }
        });

        var games = replays.OfType<ClockLabelGame>().ToArray();
        var trajectory = games.SelectMany(game => game.Trajectory.Select(eot => (Game: game, Eot: eot))).ToArray();
        var orderedRoots = games.SelectMany(game => game.Roots.Select((root, i) => (Game: game, Root: root, Ordinal: i)))
            .OrderBy(item => item.Ordinal);
        var roots = (rootLimit is int limit ? orderedRoots.Take(limit) : orderedRoots).ToArray();
        var trajectoryRows = new ClockLabelRow[trajectory.Length];
        var candidateRows = new ClockLabelRow[roots.Length][];
        var parallel = new ParallelOptions { MaxDegreeOfParallelism = run.Workers };
        long initialHits = V5PathGuard.Hits;
        using (V5PathGuard.Forbid())
        {
            var survival = CreateTruncOppSettings("v63fast", "trunc_fast", options, PoolBrain);
            Action<string> Fail(ClockLabelGame game, int turn) => message =>
            {
                Interlocked.Increment(ref clockErrors);
                Console.Error.WriteLine($"Clock label {game.Seed}/{game.Seat} turn {turn}: {message}");
            };

            Parallel.For(0, trajectory.Length, parallel, i =>
            {
                var (game, eot) = trajectory[i];
                trajectoryRows[i] = ClockLabelTrajectory(game, eot, model, run.Meta, survival,
                    worlds, horizon, lethalCap, Fail(game, eot.Turn));
            });
            Parallel.For(0, roots.Length, parallel, i =>
            {
                var (game, root, _) = roots[i];
                candidateRows[i] = ClockLabelCandidates(game, root, model, run.Meta, survival,
                    worlds, horizon, lethalCap, Fail(game, root.Turn));
            });
        }

        using (var writer = V7Output(output))
            ClockWriteLabels(writer, trajectoryRows.Concat(candidateRows.SelectMany(rows => rows)));
        long v5Hits = V5PathGuard.Hits - initialHits;
        int errors = replayErrors + clockErrors;
        string json = JsonSerializer.Serialize(new
        {
            first = run.First, requested_games = run.Games, replayed_games = games.Length,
            traj_rows = trajectoryRows.Length, cand_roots = roots.Length, cand_rows = candidateRows.Sum(rows => rows.Length),
            next_turn_outcomes = trajectoryRows.Count(row => row.HasNextTurnOutcome),
            worlds, max_turns = horizon, lethal_cap = lethalCap, replay_errors = replayErrors,
            clock_errors = clockErrors, errors, v5_hits = v5Hits, passed = errors == 0 && v5Hits == 0
        });
        using (var writer = V7Output(summary)) writer.WriteLine(json);
        Console.WriteLine(json);
        return errors == 0 && v5Hits == 0 ? 0 : 1;
    }

    private static ClockLabelGame ClockLabelReplay(AutoRun run, int seed, int seat, ImportedDeck primary,
        ImportedDeck opponent, IAutoStoneEvaluator model, AutoSearchOptions search, MetaPlaySettings liveOpponent,
        bool includeTraj, int rootsPerGame, int maxCandidates)
    {
        var trace = ComboTrace(run, seed, seat, primary, opponent);
        var policy = new AutoStoneSeatPolicy(model, seed, seat, primary, 0, 15, search, trace, 0, 16);
        var capture = new ClockLabelCapture(seat, trace, includeTraj);
        if (rootsPerGame > 0)
        {
            int searchIndex = 0;
            policy.ShouldObserveGumbelTurn = turn => turn >= 3 && capture.Roots.Count < rootsPerGame &&
                (capture.Roots.Count == 0 || capture.Roots[^1].Turn != turn);
            policy.ObserveGumbel = snapshot => capture.ObserveSearch(snapshot, policy, searchIndex++, maxCandidates);
        }
        var (winner, _) = AutoPlayMatch(run, seed, seat, primary, opponent, trace, policy, null, liveOpponent,
            record: false, observeDecision: capture.BeforeTask, observeAfterTask: capture.AfterTask);
        return new(seed, seat, primary, opponent.Label, winner, capture.Trajectory, capture.Roots);
    }

    private sealed class ClockLabelCapture(int seat, AutoMatchTrace trace, bool includeTraj)
    {
        public List<ClockLabelEot> Trajectory { get; } = [];
        public List<ClockLabelRoot> Roots { get; } = [];
        private int ownTurnIndex, lastOwnTurn = -1;
        private Game beforeEnd;
        private ClockLabelEot pending;
        private bool opponentStarted;

        private void TrackOwnTurn(Game game)
        {
            if (game.Step == Step.BEGIN_MULLIGAN || game.CurrentPlayer.PlayerId != seat || game.Turn == lastOwnTurn)
                return;
            lastOwnTurn = game.Turn;
            ownTurnIndex++;
        }

        public void BeforeTask(Game game, List<PlayerTask> _, PlayerTask task)
        {
            TrackOwnTurn(game);
            if (includeTraj && task.Controller.PlayerId == seat && task.PlayerTaskType == PlayerTaskType.END_TURN)
                beforeEnd = game.CloneExact(history: true);
        }

        public void AfterTask(Game game)
        {
            bool terminal = game.State == State.COMPLETE;
            if (beforeEnd != null)
            {
                int turn = beforeEnd.Turn;
                // END_TURN can resolve both our end effects and the opponent's startup.
                bool terminalReply = terminal && OpponentStarted(game, turn);
                if (!terminal || terminalReply)
                {
                    var (state, history) = SrbEncode(game, trace, seat);
                    var prePass = !terminal && Seat(game, 3 - seat).Choice != null ? beforeEnd : null;
                    pending = new(turn, ownTurnIndex,
                        new(game.CloneExact(history: true), prePass, 0, state, history, true));
                    Trajectory.Add(pending);
                    opponentStarted = terminalReply;
                }
                beforeEnd = null;
            }
            if (pending == null) return;

            var own = Seat(game, seat);
            opponentStarted = opponentStarted || OpponentStarted(game, pending.Turn);
            bool nextStart = game.Turn > pending.Turn && game.CurrentPlayer.PlayerId == seat &&
                game.Step == Step.MAIN_ACTION && own.Choice == null && own.Opponent.Choice == null;
            if (opponentStarted && (terminal || nextStart))
            {
                int winner = terminal ? Winner(game) : seat;
                if (winner == seat)
                    pending.Outcome = new(true, AutopsyHp(own), own.BoardZone.Count(ActiveMinion),
                        own.BoardZone.Where(ActiveMinion).Sum(minion => (long)Math.Max(0, minion.AttackDamage)));
                else if (winner == 3 - seat) pending.Outcome = new(false, 0, 0, 0);
            }
            if (terminal || (opponentStarted && nextStart)) pending = null;
        }

        private bool OpponentStarted(Game game, int turn)
        {
            var opponent = Seat(game, 3 - seat);
            if (game.State == State.COMPLETE)
            {
                // END_TURN can advance the turn after fatal end effects.
                var fatal = game.HistoryFacts.Query.HeroFatals().FirstOrDefault(fact => fact.Turn >= turn);
                if (fatal != null)
                    return fatal.Turn > turn && fatal.ActiveControllerId == opponent.Id;
            }
            return game.Turn > turn && game.CurrentPlayer.PlayerId == opponent.PlayerId;
        }

        public void ObserveSearch(GumbelSearchSnapshot snapshot, AutoStoneSeatPolicy policy, int searchIndex, int maxCandidates)
        {
            TrackOwnTurn(snapshot.Start);
            var seen = new HashSet<(string Post, string Pre)>();
            var candidates = new List<ClockLabelPosition>();
            var chosen = snapshot.ChosenBestLane;
            if (chosen != null) Capture(chosen);
            foreach (var (lane, _) in snapshot.AllRollouts.OrderByDescending(item => item.Score))
            {
                if (candidates.Count == maxCandidates) break;
                Capture(lane);
            }
            if (candidates.Count >= Math.Min(2, maxCandidates))
                Roots.Add(new(snapshot.Start.Turn, ownTurnIndex, searchIndex, candidates.ToArray()));

            void Capture(AutoStoneSeatPolicy.SearchLane lane)
            {
                // B1 identifies completed passes with BeforeEnd even when a choice delays the transition.
                if (!lane.State.IsTerminal && lane.BeforeEnd == null) return;
                var end = lane.State.FingerprintGame;
                var prePass = !lane.State.IsTerminal && Seat(end, 3 - seat).Choice != null ? lane.BeforeEnd : null;
                if (!seen.Add((V7EotKey(lane.State), prePass == null ? null : V7EotKey(prePass)))) return;
                int hiddenSecrets = lane.State.Facts.Opponent.SecretCount -
                    Seat(end, 3 - seat).SecretZone.Count(card => card.IsSecret);
                var (state, history) = policy.EncodeClockCandidate(lane);
                candidates.Add(new(end.CloneExact(history: true), prePass?.FingerprintGame.CloneExact(history: true),
                    hiddenSecrets, state, history, lane == chosen));
            }
        }
    }

    private static ClockLabelRow ClockLabelTrajectory(ClockLabelGame game, ClockLabelEot eot, IAutoStoneEvaluator model,
        ExperimentMeta meta, MetaPlaySettings survival, int worlds, int horizon, int lethalCap, Action<string> reportError) =>
        ClockMakeLabel(game, eot.Position, eot.Turn, eot.OwnTurnIndex, "trajectory", null, null, eot.Outcome,
            Salt(game.Seed, game.Seat, eot.Turn), model, meta, survival, worlds, horizon, lethalCap, reportError);

    private static ClockLabelRow[] ClockLabelCandidates(ClockLabelGame game, ClockLabelRoot root, IAutoStoneEvaluator model,
        ExperimentMeta meta, MetaPlaySettings survival, int worlds, int horizon, int lethalCap, Action<string> reportError)
    {
        int commonSeed = Salt(game.Seed, game.Seat, root.Turn, root.SearchIndex);
        string rootId = $"{game.Seed}:{game.Seat}:{root.Turn}:{root.SearchIndex}";
        return root.Candidates.Select((position, i) => ClockMakeLabel(game, position, root.Turn, root.OwnTurnIndex,
            "candidate", rootId, i, null, commonSeed, model, meta, survival, worlds, horizon, lethalCap, reportError)).ToArray();
    }

    private static ClockLabelRow ClockMakeLabel(ClockLabelGame game, ClockLabelPosition position, int turn,
        int ownTurnIndex, string kind, string rootId, int? candIndex, ClockLabelOutcome outcome, int clockSeed,
        IAutoStoneEvaluator model, ExperimentMeta meta, MetaPlaySettings survival, int worlds, int horizon,
        int lethalCap, Action<string> reportError)
    {
        var clocks = EvaluateClocks(position.Game, game.Seat, game.Primary, clockSeed, model, meta, survival,
            worlds, horizon, lethalCap, reportError, beforeEnd: position.BeforeEnd, hiddenSecrets: position.HiddenSecrets);
        return new(game.Seed, game.Seat, game.Primary.Label, game.Opponent, turn, ownTurnIndex, kind, rootId, candIndex,
            position.IsChosen, game.Winner == game.Seat, position.State, position.History,
            ClockLabelDistribution.From(clocks.Goldfish), ClockLabelDistribution.From(clocks.Survival), clocks.PWinRace,
            outcome != null, outcome?.Survived, outcome?.OwnHp, outcome?.OwnBoardCount, outcome?.OwnBoardAtk);
    }

    private static void ClockWriteLabels(TextWriter writer, IEnumerable<ClockLabelRow> rows)
    {
        foreach (var row in rows) writer.WriteLine(JsonSerializer.Serialize(row));
    }
}
