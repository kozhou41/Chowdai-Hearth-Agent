using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private sealed record ClockB1Eot(int Turn, int OwnTurnIndex, Game Game, Game BeforeEnd);
    private sealed record ClockB1Candidate(string[] Actions, Game Game, Game BeforeEnd, int HiddenSecrets);
    private sealed record ClockB1Root(int Turn, int SearchIndex, ClockB1Candidate[] Candidates);
    private sealed record ClockB1Game(int Seed, int Seat, ImportedDeck Primary, string Opponent, int Winner,
        int TerminalTurn, int KillOwnTurnIndex, ClockB1Eot[] Trajectory, ClockB1Root[] Roots);
    private sealed record ClockB1TrajectoryRow(int Seed, int Seat, string Primary, string Opponent, int Turn,
        int OwnTurnIndex, bool Won, int? ActualKillGameTurn, int? ActualTurnsToKill, ClockDist Goldfish, ClockDist Survival,
        double PWinRace, double ElapsedMs);
    private sealed record ClockB1CandidateRow(string[] Actions, ClockDist Goldfish, ClockDist Survival,
        double PWinRace, double ElapsedMs);
    private sealed record ClockB1RootRow(int Seed, int Seat, int Turn, int SearchIndex, int NumCandidates,
        double GoldfishExpectedMin, double GoldfishExpectedMax, double GoldfishSpread, double SurvivalSpread,
        ClockB1CandidateRow[] Candidates);

    public static int AutoStoneClockB1(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("first", "6859000");
        if (!options.ContainsKey("primary_decks")) options.TryAdd("primary_deck", ClockEgg);
        options.TryAdd("two_layer", "1");
        options.TryAdd("deck_plans", V7Path("runs/v97-two-layer/deck_plans_all51_v31.json"));
        options.TryAdd("opp_model", "v5");
        options.TryAdd("opp_budget", "medium");
        if (options["two_layer"] != "1" || options["opp_model"] != "v5" || options["opp_budget"] != "medium")
            throw new ArgumentException("B1 requires two_layer=1, opp_model=v5 and opp_budget=medium.");
        int worlds = V7Int(options, "worlds", 16), horizon = V7Int(options, "max_turns", 8);
        int lethalCap = V7Int(options, "lethal_cap", 1500), rootLimit = V7Int(options, "cand_roots", 120);
        if (worlds < 1 || horizon is < 1 or > 8 || lethalCap < 1 || rootLimit < 0)
            throw new ArgumentException("Expected positive worlds and lethal_cap, max_turns in 1..8 and cand_roots >= 0.");
        string trajPath = options.GetValueOrDefault("traj_out", "exp/runs/v98-clock/b1-trajectory.jsonl");
        string candPath = options.GetValueOrDefault("cand_out", "exp/runs/v98-clock/b1-candidates.jsonl");
        string summaryPath = options.GetValueOrDefault("out", "exp/runs/v98-clock/b1-summary.json");
        ClockCheckPaths(trajPath, candPath, summaryPath);
        var run = new AutoRun(options, seeds: 8);
        if (Enumerable.Range(0, run.Games / 2).Any(i => run.DeckPair(run.Seeds.At(i)).Primary.Label != ClockEgg))
            throw new ArgumentException("B1 requires primary_deck=Egg Warrior (the label is " + ClockEgg + ").");
        var search = AutoSearch(new()
        {
            ["search_mode"] = "gumbel", ["q_agg"] = "world2max", ["rollout_k"] = "16", ["gumbel_m"] = "8",
            ["lethal_k"] = "64", ["plan_reuse"] = "1", ["eot_eval"] = "delta", ["q_norm"] = "minmax",
            ["delta_v_beta"] = "0.0", ["two_layer"] = "1", ["deck_plans"] = options["deck_plans"]
        }, duel: true);
        using var model = new AutoStoneGpuClient(V7Required(options, "model"));
        var liveOpponent = AutoOpponentSettings(options, run.Brain, v5: true);
        var replays = new ClockB1Game[run.Games];
        int errors = 0;
        void ReportError(string context, string message)
        {
            Interlocked.Increment(ref errors);
            Console.Error.WriteLine($"Clock B1 {context}: {message}");
        }

        // V5PathGuard is process-wide. Finish every live game before evaluating any clock.
        run.Play(1, (index, seed, seat, _, primary, opponent) =>
        {
            try
            {
                var trace = ComboTrace(run, seed, seat, primary, opponent);
                var policy = new AutoStoneSeatPolicy(model, seed, seat, primary, 0, 15, search, trace, 0, 16);
                var eots = new List<ClockB1Eot>();
                var roots = new List<ClockB1Root>();
                var rootTurns = new HashSet<int>();
                int searchIndex = 0, ownTurns = 0, lastOwnTurn = -1, endedTurn = -1, endedIndex = 0;
                int killOwnTurnIndex = 0;
                Game beforeEnd = null;

                void TrackOwnTurn(Game game)
                {
                    if (game.Step == Step.BEGIN_MULLIGAN || game.CurrentPlayer.PlayerId != seat || lastOwnTurn == game.Turn)
                        return;
                    lastOwnTurn = game.Turn;
                    ownTurns++;
                }

                if (rootLimit != 0)
                {
                    policy.ShouldObserveGumbelTurn = turn => turn >= 3 && !rootTurns.Contains(turn) && roots.Count < rootLimit;
                    policy.ObserveGumbel = snapshot =>
                    {
                        int indexInGame = searchIndex++;
                        var candidates = ClockCaptureCandidates(snapshot);
                        if (candidates.Length < 2) return;
                        roots.Add(new(snapshot.Start.Turn, indexInGame, candidates));
                        rootTurns.Add(snapshot.Start.Turn);
                    };
                }

                var (winner, terminalTurn) = AutoPlayMatch(run, seed, seat, primary, opponent, trace, policy, null,
                    liveOpponent, record: false,
                    observeDecision: (game, _, task) =>
                    {
                        TrackOwnTurn(game);
                        if (task.PlayerTaskType == PlayerTaskType.END_TURN && task.Controller.PlayerId == seat)
                        {
                            endedTurn = game.Turn;
                            endedIndex = ownTurns;
                            beforeEnd = game.CloneExact(history: true);
                        }
                    },
                    observeAfterTask: game =>
                    {
                        if (endedTurn >= 0 && game.State != State.COMPLETE)
                            eots.Add(new(endedTurn, endedIndex, game.CloneExact(history: true),
                                Seat(game, 3 - seat).Choice != null ? beforeEnd : null));
                        endedTurn = -1;
                        beforeEnd = null;
                        TrackOwnTurn(game);
                        if (game.State == State.COMPLETE)
                        {
                            // Terminal turn ownership distinguishes own end effects from opponent fatigue or responses.
                            killOwnTurnIndex = ownTurns + (game.CurrentPlayer.PlayerId == seat ? 0 : 1);
                        }
                    });
                replays[index] = new(seed, seat, primary, opponent.Label, winner, terminalTurn, killOwnTurnIndex,
                    eots.ToArray(), roots.ToArray());
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                ReportError($"replay {seed}/{seat}", $"{error.GetType().Name}: {error.Message}");
            }
        });

        var survival = CreateTruncOppSettings("v63fast", "trunc_fast", options, PoolBrain);
        var games = replays.OfType<ClockB1Game>().ToArray();
        var trajectory = games.SelectMany(game => game.Trajectory.Select(eot => (Game: game, Eot: eot))).ToArray();
        var selected = ClockBalancedRoots(games, rootLimit);
        var trajectoryRows = new ClockB1TrajectoryRow[trajectory.Length];
        var candidateRows = new ClockB1RootRow[selected.Length];
        var timings = new System.Collections.Concurrent.ConcurrentBag<ClockEvalResult>();
        var parallel = new ParallelOptions { MaxDegreeOfParallelism = run.Workers };

        ClockEvalResult Evaluate(ClockB1Game game, Game position, Game beforeEnd, int seed, string context,
            int hiddenSecrets = 0)
        {
            var clocks = EvaluateClocks(position, game.Seat, game.Primary, seed, model, run.Meta, survival,
                worlds, horizon, lethalCap, error => ReportError(context, error),
                beforeEnd: beforeEnd, hiddenSecrets: hiddenSecrets);
            timings.Add(clocks);
            return clocks;
        }

        Parallel.For(0, trajectory.Length, parallel, i =>
        {
            var (game, eot) = trajectory[i];
            var clocks = Evaluate(game, eot.Game, eot.BeforeEnd, Salt(game.Seed, game.Seat, eot.Turn),
                $"trajectory {game.Seed}/{game.Seat}/{eot.Turn}");
            bool wonGame = game.Winner == game.Seat;
            trajectoryRows[i] = new(game.Seed, game.Seat, game.Primary.Label, game.Opponent, eot.Turn,
                eot.OwnTurnIndex, wonGame, wonGame ? game.TerminalTurn : null,
                wonGame ? game.KillOwnTurnIndex - eot.OwnTurnIndex : null,
                clocks.Goldfish, clocks.Survival, clocks.PWinRace, clocks.TotalElapsedMs);
        });
        Parallel.For(0, selected.Length, parallel, i =>
        {
            var (game, root) = selected[i];
            int commonSeed = Salt(game.Seed, game.Seat, root.Turn, root.SearchIndex);
            var candidates = root.Candidates.Select(candidate =>
            {
                var clocks = Evaluate(game, candidate.Game, candidate.BeforeEnd, commonSeed,
                    $"candidate {game.Seed}/{game.Seat}/{root.Turn}", candidate.HiddenSecrets);
                return new ClockB1CandidateRow(candidate.Actions, clocks.Goldfish, clocks.Survival,
                    clocks.PWinRace, clocks.TotalElapsedMs);
            }).ToArray();
            double min = candidates.Min(candidate => candidate.Goldfish.Expected);
            double max = candidates.Max(candidate => candidate.Goldfish.Expected);
            double survivalSpread = candidates.Max(candidate => candidate.Survival.Expected) -
                candidates.Min(candidate => candidate.Survival.Expected);
            candidateRows[i] = new(game.Seed, game.Seat, root.Turn, root.SearchIndex, candidates.Length,
                min, max, max - min, survivalSpread, candidates);
        });

        using (var writer = V7Output(trajPath))
            foreach (var row in trajectoryRows) writer.WriteLine(JsonSerializer.Serialize(row));
        using (var writer = V7Output(candPath))
            foreach (var row in candidateRows) writer.WriteLine(JsonSerializer.Serialize(row));
        var won = trajectoryRows.Where(row => row.Won).ToArray();
        double? spearman = ClockSpearman(won.Select(row => row.Goldfish.Expected).ToArray(),
            won.Select(row => (double)row.ActualTurnsToKill.Value).ToArray());
        double? spread = candidateRows.Length == 0 ? null :
            100.0 * candidateRows.Count(row => row.GoldfishSpread >= 1) / candidateRows.Length;
        var measured = timings.ToArray();
        string json = JsonSerializer.Serialize(new
        {
            traj_states = trajectoryRows.Length, won_traj_states = won.Length, cand_roots = candidateRows.Length,
            cand_spread_ge_1_pct = spread, spearman, mean_goldfish_ms = ClockMean(measured, r => r.Goldfish.ElapsedMs),
            mean_survival_ms = ClockMean(measured, r => r.Survival.ElapsedMs),
            mean_total_ms = ClockMean(measured, r => r.TotalElapsedMs),
            replayed_games = games.Length, errors, passed = errors == 0 && spearman >= 0.4 && spread >= 30
        });
        using (var writer = V7Output(summaryPath)) writer.WriteLine(json);
        Console.WriteLine(json);
        return errors == 0 ? 0 : 1;
    }

    private static ClockB1Candidate[] ClockCaptureCandidates(GumbelSearchSnapshot snapshot)
    {
        var seen = new HashSet<(string Post, string Pre)>();
        var candidates = new List<ClockB1Candidate>();
        foreach (var (lane, _) in snapshot.AllRollouts.OrderByDescending(item => item.Score))
        {
            // BeforeEnd marks a simulated pass, even when a choice delays the turn transition.
            if (!lane.State.IsTerminal && lane.BeforeEnd == null) continue;
            var end = lane.State.FingerprintGame;
            bool enemyChoice = !lane.State.IsTerminal && Seat(end, 3 - snapshot.Actor).Choice != null;
            var beforeEnd = enemyChoice ? lane.BeforeEnd : null;
            if (!seen.Add((V7EotKey(lane.State), beforeEnd == null ? null : V7EotKey(beforeEnd)))) continue;
            int hiddenSecrets = lane.State.Facts.Opponent.SecretCount -
                Seat(end, 3 - snapshot.Actor).SecretZone.Count(card => card.IsSecret);
            candidates.Add(new(lane.Path.Select(action => action.ToString()).ToArray(),
                end.CloneExact(history: true), beforeEnd?.FingerprintGame.CloneExact(history: true), hiddenSecrets));
            if (candidates.Count == 16) break;
        }
        return candidates.ToArray();
    }

    private static (ClockB1Game Game, ClockB1Root Root)[] ClockBalancedRoots(ClockB1Game[] games, int limit)
    {
        var result = new List<(ClockB1Game, ClockB1Root)>();
        var countsByTurn = new Dictionary<int, int>();
        var remaining = games.Where(game => game.Roots.Length > 0)
            .Select(game => (Game: game, Roots: game.Roots.ToList())).ToArray();
        for (int round = 0; remaining.Length > 0 && result.Count < limit; round = (round + 1) % remaining.Length)
        {
            bool any = false;
            for (int i = 0; i < remaining.Length && result.Count < limit; i++)
            {
                var (game, roots) = remaining[(i + round) % remaining.Length];
                if (roots.Count == 0) continue;
                var root = roots.MinBy(candidate => (countsByTurn.GetValueOrDefault(candidate.Turn), candidate.Turn));
                countsByTurn[root.Turn] = countsByTurn.GetValueOrDefault(root.Turn) + 1;
                roots.Remove(root);
                result.Add((game, root));
                any = true;
            }
            if (!any) break;
        }
        return result.ToArray();
    }

    private static double? ClockSpearman(double[] x, double[] y)
    {
        if (x.Length < 2) return null;
        double[] a = Rank(x), b = Rank(y);
        double center = (x.Length + 1) / 2.0;
        double covariance = 0, varA = 0, varB = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double dx = a[i] - center, dy = b[i] - center;
            covariance += dx * dy;
            varA += dx * dx;
            varB += dy * dy;
        }
        return varA > 0 && varB > 0 ? covariance / Math.Sqrt(varA * varB) : null;

        static double[] Rank(double[] values)
        {
            var order = Enumerable.Range(0, values.Length).OrderBy(i => values[i]).ToArray();
            var ranks = new double[values.Length];
            for (int start = 0; start < order.Length;)
            {
                int end = start + 1;
                while (end < order.Length && values[order[end]] == values[order[start]]) end++;
                double rank = (start + 1 + end) / 2.0;
                for (int i = start; i < end; i++) ranks[order[i]] = rank;
                start = end;
            }
            return ranks;
        }
    }

    private static void ClockCheckPaths(params string[] paths)
    {
        var fullPaths = paths.Select(Path.GetFullPath).ToArray();
        if (fullPaths.Distinct(StringComparer.OrdinalIgnoreCase).Count() != fullPaths.Length)
            throw new ArgumentException("Clock output paths must be distinct.");
        string frozen = Path.GetFullPath(V7Path("bin/snap-v8-32")) + Path.DirectorySeparatorChar;
        if (fullPaths.Any(path => path.StartsWith(frozen, StringComparison.OrdinalIgnoreCase)))
            throw new ArgumentException("Clock outputs cannot be written to the frozen v32 snapshot.");
    }
}
