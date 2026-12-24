using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private sealed record ComboCase(int Seed, int Seat, string Primary, string Opponent, int Turn, int StepIndex,
        int[] PrefixLegalIndices, string TargetAction, string BeamAction, string TargetCardId, string BeamCardId,
        double K64Value, double BeamValue, double GreedyValue, bool IsLethalCombo, string Kind, string StateKey,
        int? VerifyWorlds = null, double? VerifyTargetWins = null, double? VerifyBeamWins = null,
        double? VerifyTargetWr = null, double? VerifyBeamWr = null, double? VerifyDiff = null,
        int? VerifyTargetBetter = null, int? VerifyBeamBetter = null, double? VerifyPValue = null);

    private static string ComboStateKey(Game game, int seat) =>
        Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(StrictPlanKey(game, seat, includeWeaponSpell: false))));

    private static AutoMatchTrace ComboTrace(AutoRun run, int seed, int seat, ImportedDeck primary, ImportedDeck opponent)
    {
        var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
        return new AutoMatchTrace(seed, deck1, deck2, run.Brain, captureOpening: false, privileged: false);
    }

    private static void ComboApply(Game game, AutoMatchTrace trace, List<PlayerTask> legal, PlayerTask task)
    {
        trace.BeforeTask(game, legal, task, record: false);
        Apply(game, task);
        trace.AfterTask(game);
    }

    private static void SetComboBeamDefault(Dictionary<string, string> options)
    {
        const string model = "runs/v63-unistone-g4/unistone-s0.json";
        options.TryAdd("unistone", File.Exists(V7Path(model)) ? model : "none");
    }

    public static int AutoStoneComboProbe(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("first", "6950000");
        options.TryAdd("workers", "12");
        SetComboBeamDefault(options);
        var run = new AutoRun(options, seeds: 30);
        int target = V7Int(options, "target_states", 120);
        int k = V7Int(options, "probe_k", 64);
        int maxPerGame = V7Int(options, "max_per_game", 3);
        if (target < 1 || k is < 1 or > ushort.MaxValue) throw new ArgumentException("Invalid target_states or probe_k.");
        if (maxPerGame < 1) throw new ArgumentException("Expected max_per_game >= 1.");
        var beam = AutoExpertSettings(options, run.Brain);
        using var model = new AutoStoneGpuClient(V7Required(options, "model"));
        using var output = V7Output(options.GetValueOrDefault("out", "runs/combo-bench/combo-states.jsonl"));
        var greedy = AutoSearch(new Dictionary<string, string>());
        var probe = greedy with { RolloutK = k, SearchMode = "gumbel", GumbelM = 12, GumbelScale = 0, RolloutTemp = 0.8 };
        int written = 0, games = 0, errors = 0;
        var distinctGames = new HashSet<(int Seed, int Seat)>();
        // Finish each group of games before taking cases in seed and seat order.
        for (int first = 0; first < run.Games && written < target;)
        {
            int count = Math.Min(run.Workers, run.Games - first);
            var collected = new List<ComboCase>[count];
            Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, i =>
            {
                int pair = first + i;
                int seed = run.Seeds.At(pair / 2), seat = pair % 2 + 1;
                var (primary, opponent) = run.DeckPair(seed);
                try { collected[i] = ProbeGame(seed, seat, primary, opponent); }
                catch (Exception error) when (error is not OutOfMemoryException)
                {
                    Console.Error.WriteLine($"combo probe seed {seed} seat {seat}: {error.GetType().Name}: {error.Message}");
                    Interlocked.Increment(ref errors);
                }
            });
            foreach (var cases in collected.OfType<List<ComboCase>>())
                foreach (var item in cases)
                {
                    if (written == target) break;
                    AutoWrite(output, item);
                    distinctGames.Add((item.Seed, item.Seat));
                    written++;
                }
            first += count;
            games += count;
        }
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            states = written, games, errors, target_states = target,
            distinct_games = distinctGames.Count, distinct_seeds = distinctGames.Select(g => g.Seed).Distinct().Count()
        }));
        return errors == 0 ? 0 : 1;

        List<ComboCase> ProbeGame(int seed, int seat, ImportedDeck primary, ImportedDeck opponent)
        {
            var trace = ComboTrace(run, seed, seat, primary, opponent);
            var game = CreateGame(primary, opponent, seat, seed, run.Meta);
            var own = new AutoStoneSeatPolicy(model, seed, seat, primary, 0, 0, greedy, trace, 0, 4);
            var other = new AutoStoneSeatPolicy(model, seed, 3 - seat, opponent, 0, 0, greedy, trace, 0, 4);
            var searcher = new AutoStoneSeatPolicy(model, seed, seat, primary, 0, 0, probe, trace, 0, 4);
            var comparator = new AutoStoneSeatPolicy(model, seed, seat, primary, 0, 0,
                probe with { RolloutK = 1 }, trace, 0, 4);
            var prefix = new List<int>();
            var cases = new List<ComboCase>();
            var seen = new HashSet<(int Turn, string Card, string Kind)>();
            int turn = -1, probes = 0;
            while (game.State != State.COMPLETE && cases.Count < maxPerGame)
            {
                var legal = Legal(game, prefix.Count);
                trace.BeforeDecision(game);
                var ctrl = legal[0].Controller;
                bool ours = ctrl.PlayerId == seat;
                if (game.Turn != turn) { turn = game.Turn; probes = 0; }
                if (ours && game.Step != Step.BEGIN_MULLIGAN && turn >= 4 && ctrl.Choice == null && probes < 2)
                {
                    var facts = trace.Facts(game, ctrl);
                    var tasks = AutoFilterActions(legal, facts, false);
                    if (tasks.Length >= 4)
                    {
                        probes++;
                        var (value, logits) = searcher.EvaluateRoot(game, ctrl, facts, tasks);
                        var result = searcher.ChooseGumbelSearch(game, tasks, value, logits, false, true);
                        if (result.Chosen >= 0)
                        {
                            var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
                            PlayerTask beamTask = null;
                            MetaPlayMatch(deck1, deck2, seed, run.Meta, beam, beam, 0, 0, false, false, run.Brain,
                                observeDecision: (_, _, task) => beamTask = task, singleDecisionGame: game.CloneExact(history: true),
                                finalistTemporal: (state, played) => trace.Temporal(state.FingerprintGame,
                                    Seat(state.FingerprintGame, seat), state.Facts, played));
                            var beamAction = BotAction.From(beamTask);
                            int beamIndex = Array.FindIndex(tasks, task => BotAction.From(task).Equals(beamAction));
                            if (beamIndex < 0) tasks = [.. tasks, legal.First(task => BotAction.From(task).Equals(beamAction))];
                            if (beamIndex < 0) beamIndex = tasks.Length - 1;
                            var compareLogits = logits.Length == tasks.Length ? logits : [.. logits, logits.Min()];
                            double Compare(int index)
                            {
                                if (index < result.Visits.Length && result.Visits[index] > 0)
                                    return result.BestQ[index];
                                var fallback = comparator.ChooseGumbelSearch(game, tasks, value, compareLogits, false, true, index);
                                return fallback.Chosen < 0 ? value : fallback.BestQ[index];
                            }
                            double best = result.BestQ[result.Chosen];
                            double beamValue = Compare(beamIndex);
                            double greedyValue = Compare(Array.IndexOf(logits, logits.Max()));
                            var chosenTask = tasks[result.Chosen];
                            var chosenAction = BotAction.From(chosenTask);
                            bool lethal = best == 1_000_000 && V7Lethal(game, seat, tasks, 15) < 0;
                            bool setup = !chosenAction.Equals(beamAction) && (best - Math.Max(greedyValue, beamValue) >= 0.35
                                || best - beamValue >= 0.25 && SacrificesImmediateValue(game, seat, seed, chosenAction, beamAction));
                            var kind = lethal ? "lethal" : "setup";
                            var cardId = chosenTask.Source?.Card.Id;
                            if ((lethal || setup) && seen.Add((turn, cardId, kind)))
                                cases.Add(new ComboCase(seed, seat, primary.Label, opponent.Label, turn, prefix.Count, prefix.ToArray(),
                                    chosenAction.ToString(), beamAction.ToString(), cardId, beamTask.Source?.Card.Id,
                                    best, beamValue, greedyValue, lethal, kind,
                                    ComboStateKey(game, seat)));
                        }
                    }
                }
                var move = (ours ? own : other).Choose(game, legal, recordPolicy: false);
                prefix.Add(legal.IndexOf(move));
                ComboApply(game, trace, legal, move);
            }
            return cases;
        }
    }

    private static bool SacrificesImmediateValue(Game game, int seat, int seed, BotAction target, BotAction beam)
    {
        var pair = TryV7Simulation(() => FairBotState.Create(game, seat, Salt(seed, seat, game.Turn), DeckStyle.Control));
        if (pair == null) return false;
        var afterTarget = TryV7Simulation(() => pair.Apply(target));
        var afterBeam = TryV7Simulation(() => pair.Apply(beam));
        return afterTarget != null && afterBeam != null && afterTarget.Evaluate() < afterBeam.Evaluate();
    }

    private static ComboCase[] ReadComboCases(Dictionary<string, string> options)
    {
        var cases = File.ReadLines(V7Path(V7Required(options, "in"))).Where(line => !string.IsNullOrWhiteSpace(line))
            .Select(line => JsonSerializer.Deserialize<ComboCase>(line, AutoJson) ?? throw new InvalidDataException("Null combo case.")).ToArray();
        foreach (var item in cases) ValidateDevSeedRange(item.Seed, 1, options);
        return cases;
    }

    private static (Game Game, AutoMatchTrace Trace, List<PlayerTask> Current, ImportedDeck Primary, ImportedDeck Opponent)
        ReplayComboCase(ComboCase item, AutoRun run, Dictionary<string, ImportedDeck[]> decks)
    {
        if (item.Seat is < 1 or > 2 || item.StepIndex != item.PrefixLegalIndices.Length)
            throw new InvalidDataException("Invalid combo seat or replay length.");
        var (primary, opponent) = run.DeckPair(item.Seed);
        if (primary.Label != item.Primary) primary = decks[item.Primary].Single();
        if (opponent.Label != item.Opponent) opponent = decks[item.Opponent].Single();
        var game = CreateGame(primary, opponent, item.Seat, item.Seed, run.Meta);
        var trace = ComboTrace(run, item.Seed, item.Seat, primary, opponent);
        for (int step = 0; step < item.StepIndex; step++)
        {
            var legal = Legal(game, step);
            trace.BeforeDecision(game);
            ComboApply(game, trace, legal, legal[item.PrefixLegalIndices[step]]);
        }
        var current = Legal(game, item.StepIndex);
        trace.BeforeDecision(game);
        if (game.State == State.COMPLETE || game.Turn != item.Turn || current[0].Controller.PlayerId != item.Seat ||
            (item.StateKey != null && item.StateKey != ComboStateKey(game, item.Seat)))
            throw new InvalidDataException("Replayed game does not match the recorded state.");
        return (game, trace, current, primary, opponent);
    }

    private sealed record SetupGapBranch(double VLogit, double VProb, double Delta, double? WinRate, double? Std,
        int ValidWorlds, int TerminalWins, int TerminalLosses);

    private sealed record SetupGapCase(int Seed, int Seat, int Turn, int StepIndex, bool IsLethalCombo,
        string TargetAction, string BeamAction, double ElapsedMs, SetupGapBranch Target = null, SetupGapBranch Beam = null,
        double? Gap = null, double? VGap = null, double? DeltaGap = null, int TargetBetterWorlds = 0,
        int BeamBetterWorlds = 0, string Error = null);

    public static int AutoStoneSetupGap(string[] args)
    {
        var options = V7Options(args);
        options["reply_mode"] = "trunc_crn";
        options.TryAdd("workers", "12");
        options.TryAdd("trunc_worlds", "16");
        options.TryAdd("trunc_lethal_k", "32");
        var search = AutoSearch(options);
        if (search.TruncRolloutK < 1 || search.TruncWorlds > ushort.MaxValue)
            throw new ArgumentException("Expected positive trunc_rollout_k and trunc_worlds in 1..65535.");
        int limit = SrbPositive(options, "limit", int.MaxValue);
        bool includeLethal = SrbFlag(options, "include_lethal", false);
        string inputPath = Path.GetFullPath(V7Path(V7Required(options, "in")));
        string outPath = Path.GetFullPath(V7Required(options, "out"));
        string summaryPath = options.TryGetValue("summary", out var path) ? Path.GetFullPath(path) : null;
        if (SamePath(inputPath, outPath) || SamePath(inputPath, summaryPath) || SamePath(outPath, summaryPath))
            throw new ArgumentException("Setup-gap input, output, and summary must be separate files.");

        var cases = ReadComboCases(options).Where(item => includeLethal || !item.IsLethalCombo).Take(limit).ToArray();
        var run = new AutoRun(options, seeds: 1);
        var decks = run.Decks.GroupBy(d => d.Label).ToDictionary(g => g.Key, g => g.ToArray());
        var truncOpp = AutoTruncOppContext.Create(search, options, run);
        using var client = SrbFlag(options, "fixture", false) ? null : new AutoStoneGpuClient(V7Required(options, "model"));
        IAutoStoneEvaluator model = client is null ? new SrbMockEvaluator() : client;
        bool hasDeltaHead = client?.HasDeltaHead == true;
        var greedy = AutoSearch([]) with { RolloutTemp = 0, ReplyMode = "none" };
        var rolloutSearch = greedy with
        {
            RolloutK = search.TruncRolloutK, RolloutTemp = search.TruncTemp, LethalK = search.TruncLethalK,
            SearchMode = search.TruncRolloutK > 1 ? "gumbel" : greedy.SearchMode
        };
        var results = new SetupGapCase[cases.Length];
        Parallel.For(0, cases.Length, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, i =>
        {
            var item = cases[i];
            var timer = Stopwatch.StartNew();
            var row = new SetupGapCase(item.Seed, item.Seat, item.Turn, item.StepIndex, item.IsLethalCombo,
                item.TargetAction, item.BeamAction, 0);
            try
            {
                results[i] = Evaluate(item, row);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                results[i] = row with { Error = $"{error.GetType().Name}: {error.Message}" };
            }
            results[i] = results[i] with { ElapsedMs = timer.Elapsed.TotalMilliseconds };
            if (results[i].Error is { } message)
                Console.Error.WriteLine($"setup gap seed {item.Seed} seat {item.Seat} step {item.StepIndex}: {message}");
        });

        var evaluated = results.Where(row => row.Error == null).ToArray();
        int errors = cases.Length - evaluated.Length;
        long totalWorlds = evaluated.Sum(row => (long)row.Target.ValidWorlds);
        var summary = new
        {
            cases = cases.Length, evaluated = evaluated.Length, errors,
            v_gap_mean = evaluated.Average(row => row.VGap),
            v_pos_rate = AutoRate(evaluated.Count(row => row.VGap > 0), evaluated.Length),
            delta_gap_mean = evaluated.Average(row => row.DeltaGap),
            delta_pos_rate = AutoRate(evaluated.Count(row => row.DeltaGap > 0), evaluated.Length),
            trunc_gap_mean = evaluated.Average(row => row.Gap),
            trunc_pos_rate = AutoRate(evaluated.Count(row => row.Gap > 0), evaluated.Length),
            trunc_mean_std = evaluated.Average(row => (row.Target.Std + row.Beam.Std) / 2),
            target_term_win_rate = AutoRate(evaluated.Sum(row => (long)row.Target.TerminalWins), totalWorlds),
            target_term_loss_rate = AutoRate(evaluated.Sum(row => (long)row.Target.TerminalLosses), totalWorlds),
            beam_term_win_rate = AutoRate(evaluated.Sum(row => (long)row.Beam.TerminalWins), totalWorlds),
            beam_term_loss_rate = AutoRate(evaluated.Sum(row => (long)row.Beam.TerminalLosses), totalWorlds),
            avg_case_ms = results.Average(row => (double?)row.ElapsedMs),
            trunc_opp = search.TruncOpp, trunc_opp_budget = search.TruncOppBudget, trunc_lethal_k = search.TruncLethalK,
            trunc_plies = search.TruncPlies, trunc_worlds = search.TruncWorlds
        };
        using (var output = V7Output(outPath))
            foreach (var row in results) AutoWrite(output, row);
        if (summaryPath != null)
        {
            using var output = V7Output(summaryPath);
            AutoWrite(output, summary);
        }
        Console.WriteLine(JsonSerializer.Serialize(summary));
        return errors == 0 ? 0 : 1;

        SetupGapCase Evaluate(ComboCase item, SetupGapCase row)
        {
            var (game, trace, current, primary, opponent) = ReplayComboCase(item, run, decks);
            int[] firstActions = [FindAction(item.TargetAction), FindAction(item.BeamAction)];
            var (rootState, rootHistory) = SrbEncode(game, trace, item.Seat);
            var root = new SrbPosition(game, trace, primary, opponent);
            var endpoints = Array.ConvertAll(firstActions, Follow);
            var live = Enumerable.Range(0, endpoints.Length).Where(i => endpoints[i].Game.State != State.COMPLETE).ToArray();
            var values = new double[endpoints.Length];
            var probs = new double[endpoints.Length];
            var deltas = new double[endpoints.Length];
            for (int i = 0; i < endpoints.Length; i++)
            {
                if (endpoints[i].Game.State != State.COMPLETE) continue;
                probs[i] = SrbOutcome(Winner(endpoints[i].Game), item.Seat);
                deltas[i] = values[i] = 1_000_000 * (2 * probs[i] - 1);
            }
            if (live.Length > 0)
            {
                var encoded = Array.ConvertAll(live, i => SrbEncode(endpoints[i].Game, endpoints[i].Trace, item.Seat));
                var states = Array.ConvertAll(encoded, x => x.State);
                var histories = Array.ConvertAll(encoded, x => x.History);
                var (advantage, logits) = hasDeltaHead ? model.EvaluateDeltaValues(rootState, rootHistory, states, histories)
                    : (null, model.EvaluateValues(states, histories));
                for (int i = 0; i < live.Length; i++)
                {
                    values[live[i]] = logits[i];
                    probs[live[i]] = ScoreToProb(logits[i]);
                    deltas[live[i]] = advantage?[i] ?? 0;
                }
            }

            int worlds = search.TruncWorlds;
            double[][] outcomes = [new double[worlds], new double[worlds]];
            bool[][] terminal = [new bool[worlds], new bool[worlds]];
            Exception firstWorldError = null;
            for (int side = 0; side < endpoints.Length; side++)
            {
                var endpoint = endpoints[side];
                Array.Fill(outcomes[side], double.NaN);
                var leaves = new TruncatedLeaves(outcomes[side]);
                for (int w = 0; w < worlds; w++)
                {
                    int worldSeed = Salt(item.Seed, item.Seat, unchecked(w * 7919 + item.StepIndex * 31 + 10007));
                    try
                    {
                        if (endpoint.Game.State == State.COMPLETE)
                        {
                            leaves.Add(w, endpoint.Game, endpoint.Trace, item.Seat);
                            terminal[side][w] = true;
                            continue;
                        }
                        var (branch, rolloutTrace) = SrbTruncatedFairWorld(endpoint, primary, item.Seat, worldSeed, run.Brain);
                        PlayTruncatedFairRollout(branch, rolloutTrace, worldSeed, item.Turn, search.TruncPlies,
                            model, rolloutSearch, search.TruncTemp, item.Seat, primary, truncOpp);
                        leaves.Add(w, branch, rolloutTrace, item.Seat);
                        terminal[side][w] = branch.State == State.COMPLETE;
                    }
                    catch (Exception error) when (FairHistory.IsPrivate(error) || error is SimulationFailureException)
                    {
                        firstWorldError ??= error;
                    }
                }
                leaves.Evaluate(model);
            }

            var paired = Enumerable.Range(0, worlds)
                .Where(w => double.IsFinite(outcomes[0][w]) && double.IsFinite(outcomes[1][w])).ToArray();
            var target = Summarize(0);
            var beam = Summarize(1);
            return row with
            {
                Target = target, Beam = beam, Gap = target.WinRate - beam.WinRate,
                VGap = target.VProb - beam.VProb, DeltaGap = target.Delta - beam.Delta,
                TargetBetterWorlds = paired.Count(w => outcomes[0][w] > outcomes[1][w]),
                BeamBetterWorlds = paired.Count(w => outcomes[1][w] > outcomes[0][w]),
                Error = paired.Length == 0 ? $"No valid paired worlds. {firstWorldError?.Message}" : null
            };

            int FindAction(string action)
            {
                int index = current.FindIndex(task => BotAction.From(task).ToString() == action);
                return index >= 0 ? index : throw new InvalidDataException($"Action is missing after replay: {action}");
            }

            SrbEndpoint Follow(int firstAction)
            {
                AutoStoneSeatPolicy policy = null;
                return SrbFollowTurn(root, item.Seat, item.StepIndex, (branch, branchTrace, index, legal) =>
                {
                    if (index == 0) return firstAction;
                    policy ??= new AutoStoneSeatPolicy(model, item.Seed, item.Seat, primary, 0, 0, greedy, branchTrace, 0, 4);
                    return legal.IndexOf(policy.Choose(branch, legal, false));
                }, captureBeforeEndLog: true) ?? throw new InvalidDataException("Forced branch did not reach end of turn.");
            }

            SetupGapBranch Summarize(int side)
            {
                var valid = paired.Select(w => outcomes[side][w]).ToArray();
                double? mean = valid.Length == 0 ? null : valid.Average();
                return new SetupGapBranch(values[side], probs[side], deltas[side], mean,
                    mean is double m ? Math.Sqrt(valid.Average(x => (x - m) * (x - m))) : null, valid.Length,
                    paired.Count(w => terminal[side][w] && outcomes[side][w] == 1),
                    paired.Count(w => terminal[side][w] && outcomes[side][w] == 0));
            }
        }

        static bool SamePath(string a, string b) => string.Equals(a, b, StringComparison.OrdinalIgnoreCase);
    }

    public static int AutoStoneComboEval(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("workers", "16");
        options.TryAdd("rollout_k", "16");
        var run = new AutoRun(options, seeds: 1);
        var search = AutoSearch(options);
        var v63 = AutoV63Context.Create(search, run.Brain);
        var truncOpp = AutoTruncOppContext.Create(search, options, run);
        var decks = run.Decks.GroupBy(d => d.Label).ToDictionary(g => g.Key, g => g.ToArray());
        var cases = ReadComboCases(options);
        using var model = new AutoStoneGpuClient(V7Required(options, "model"));
        var results = new (int Rank, bool Hit, bool Beam, bool Lethal, double Ms)[cases.Length];
        Parallel.For(0, cases.Length, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, i =>
        {
            var item = cases[i];
            try
            {
                var (game, trace, current, primary, _) = ReplayComboCase(item, run, decks);
                var ctrl = current[0].Controller;
                var facts = trace.Facts(game, ctrl);
                var tasks = AutoFilterActions(current, facts, ctrl.Choice != null);
                int target = Array.FindIndex(tasks, task => BotAction.From(task).ToString() == item.TargetAction);
                if (target < 0) throw new InvalidDataException("Target action is missing after replay.");
                var policy = new AutoStoneSeatPolicy(model, item.Seed, item.Seat, primary, 0, 0, search, trace, 0, 4,
                    v63, truncOpp: truncOpp);
                long start = Stopwatch.GetTimestamp();
                var (value, logits) = policy.EvaluateRoot(game, ctrl, facts, tasks);
                var order = Enumerable.Range(0, logits.Length).OrderByDescending(idx => logits[idx]).ToArray();
                bool won = false;
                int chosen = order[0];
                if (search.UseBeamEv || search.RolloutK > 1)
                {
                    if (search.UseBeamEv)
                    {
                        var result = policy.ChooseBeamEvSearch(game, tasks, value, logits, LethalBound.Plausible(facts), false);
                        chosen = result.Chosen;
                        won = result.DeterministicWin;
                    }
                    else if (search.SearchMode == "gumbel")
                    {
                        var result = policy.ChooseGumbelSearch(game, tasks, value, logits, LethalBound.Plausible(facts), false);
                        chosen = result.Chosen;
                        won = chosen >= 0 && result.BestQ[chosen] == 1_000_000;
                    }
                    else chosen = policy.ChooseSearch(game, tasks, logits, out won);
                    if (chosen < 0) chosen = order[0];
                }
                results[i] = (Array.IndexOf(order, target) + 1, chosen == target || item.IsLethalCombo && won,
                    item.BeamAction == item.TargetAction, item.IsLethalCombo, Stopwatch.GetElapsedTime(start).TotalMilliseconds);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"combo replay seed {item.Seed} seat {item.Seat} step {item.StepIndex}: {error.GetType().Name}: {error.Message}");
            }
        });
        var ok = results.Where(r => r.Rank > 0).ToArray();
        var lethal = ok.Where(r => r.Lethal).ToArray();
        var distinctGames = cases.Where((_, i) => results[i].Rank > 0).Select(c => (c.Seed, c.Seat)).ToHashSet();
        var json = JsonSerializer.Serialize(new
        {
            states = cases.Length, replayed_ok = ok.Length,
            prior_recall_at_1 = AutoRate(ok.Count(r => r.Rank == 1), ok.Length),
            prior_recall_at_4 = AutoRate(ok.Count(r => r.Rank <= 4), ok.Length),
            prior_mrr = AutoRate(ok.Sum(r => 1.0 / r.Rank), ok.Length),
            search_hit_rate = AutoRate(ok.Count(r => r.Hit), ok.Length),
            lethal_search_hit_rate = AutoRate(lethal.Count(r => r.Hit), lethal.Length),
            beam_hit_rate = AutoRate(ok.Count(r => r.Beam), ok.Length),
            avg_ms = AutoRate(ok.Sum(r => r.Ms), ok.Length),
            setup_search_hit_rate = AutoRate(ok.Count(r => !r.Lethal && r.Hit), ok.Length - lethal.Length),
            lethal_states = lethal.Length, setup_states = ok.Length - lethal.Length,
            distinct_games = distinctGames.Count, distinct_seeds = distinctGames.Select(g => g.Seed).Distinct().Count()
        });
        using var output = V7Output(options.GetValueOrDefault("out", "summary.json"));
        output.WriteLine(json);
        Console.WriteLine(json);
        return ok.Length == cases.Length ? 0 : 1;
    }

    public static int AutoStoneComboEvalV63(string[] args)
    {
        var timer = Stopwatch.StartNew();
        var options = V7Options(args);
        options.TryAdd("unistone", "runs/v63-unistone-g4/unistone-s0.json|runs/v63-unistone-g4/unistone-s1.json|runs/v63-unistone-g4/unistone-s2.json");
        options["unistone"] = AutoModelPaths(options["unistone"]);
        options.TryAdd("hmix", "0.35");
        options.TryAdd("nscale", "55.0");
        options.TryAdd("sreply", "minimax");
        options.TryAdd("tf_blend", "0.85");
        options.TryAdd("mull", "1");
        options.TryAdd("search", "ismcts");
        options.TryAdd("mcts_sims", "256");
        options.TryAdd("mcts_cpuct", "1.4");
        options.TryAdd("mcts_fast", "1");
        options.TryAdd("mcts_ev", "logit");
        options.TryAdd("workers", "14");
        var run = new AutoRun(options, seeds: 1);
        var v63 = ReadMetaPlaySettings(options, opponent: false, logSamples: false, run.Brain, "fast");
        var decks = run.Decks.GroupBy(d => d.Label).ToDictionary(g => g.Key, g => g.ToArray());
        var cases = ReadComboCases(options);
        var replayed = new bool[cases.Length];
        var results = new (bool ExactHit, bool LethalTurnWin, bool Lethal, double Ms)?[cases.Length];
        Parallel.For(0, cases.Length, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, i =>
        {
            var item = cases[i];
            try
            {
                var (game, trace, _, primary, opponent) = ReplayComboCase(item, run, decks);
                replayed[i] = true;
                var (deck1, deck2) = item.Seat == 1 ? (primary, opponent) : (opponent, primary);
                var action = Decide(game.CloneExact(history: true), out double firstDecisionMs);
                bool exactHit = action.ToString() == item.TargetAction;
                bool lethalTurnWin = false;
                if (item.IsLethalCombo)
                {
                    var turnGame = game.CloneExact(history: true);
                    ApplyDecision(turnGame, Legal(turnGame, item.StepIndex), action);
                    for (int offset = 1; offset < 16 && turnGame.State != State.COMPLETE && turnGame.Turn == item.Turn; offset++)
                    {
                        var legal = Legal(turnGame, item.StepIndex + offset);
                        if (legal[0].Controller.PlayerId != item.Seat) break;
                        trace.BeforeDecision(turnGame);
                        ApplyDecision(turnGame, legal, Decide(turnGame.CloneExact(history: true), out _));
                    }
                    lethalTurnWin = turnGame.State == State.COMPLETE && Winner(turnGame) == item.Seat;
                }
                results[i] = (exactHit, lethalTurnWin, item.IsLethalCombo, firstDecisionMs);

                BotAction Decide(Game decisionGame, out double ms)
                {
                    PlayerTask chosenTask = null;
                    long start = Stopwatch.GetTimestamp();
                    MetaPlayMatch(deck1, deck2, item.Seed, run.Meta, v63, v63, 0, 0, false, false, run.Brain,
                        observeDecision: (_, _, task) => chosenTask = task, singleDecisionGame: decisionGame,
                        finalistTemporal: (state, played) => trace.Temporal(state.FingerprintGame,
                            Seat(state.FingerprintGame, item.Seat), state.Facts, played));
                    ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    return BotAction.From(chosenTask ?? throw new InvalidOperationException("v63 did not choose an action."));
                }

                void ApplyDecision(Game turnGame, List<PlayerTask> legal, BotAction move) =>
                    ComboApply(turnGame, trace, legal, legal.First(task => BotAction.From(task).Equals(move)));
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"v63 combo seed {item.Seed} seat {item.Seat} step {item.StepIndex}: {error.GetType().Name}: {error.Message}");
            }
        });
        var ok = results.OfType<(bool ExactHit, bool LethalTurnWin, bool Lethal, double Ms)>().ToArray();
        var lethal = ok.Where(r => r.Lethal).ToArray();
        var setup = ok.Where(r => !r.Lethal).ToArray();
        var timings = ok.Select(r => r.Ms).Order().ToArray();
        var distinctGames = cases.Where((_, i) => replayed[i]).Select(c => (c.Seed, c.Seat)).ToHashSet();
        int errors = cases.Length - ok.Length;
        var json = JsonSerializer.Serialize(new
        {
            states = cases.Length, replayed_ok = replayed.Count(r => r),
            lethal_states = lethal.Length, setup_states = setup.Length,
            exact_hit_rate = AutoRate(ok.Count(r => r.ExactHit), ok.Length),
            lethal_exact_hit_rate = AutoRate(lethal.Count(r => r.ExactHit), lethal.Length),
            lethal_turn_win_rate = AutoRate(lethal.Count(r => r.LethalTurnWin), lethal.Length),
            setup_exact_hit_rate = AutoRate(setup.Count(r => r.ExactHit), setup.Length),
            avg_ms = AutoRate(timings.Sum(), timings.Length),
            median_ms = timings.Length == 0 ? (double?)null :
                (timings[(timings.Length - 1) / 2] + timings[timings.Length / 2]) / 2,
            distinct_games = distinctGames.Count, distinct_seeds = distinctGames.Select(g => g.Seed).Distinct().Count(),
            errors, seconds = timer.Elapsed.TotalSeconds
        });
        using var output = V7Output(options.GetValueOrDefault("out", "summary-v63.json"));
        output.WriteLine(json);
        Console.WriteLine(json);
        return errors == 0 ? 0 : 1;
    }

    public static int AutoStoneComboVerify(string[] args)
    {
        var timer = Stopwatch.StartNew();
        var options = V7Options(args);
        options.TryAdd("workers", "16");
        SetComboBeamDefault(options);
        string outPath = V7Required(options, "out");
        string reportPath = options.GetValueOrDefault("report");
        int worlds = V7Int(options, "worlds", 20);
        int minWorlds = V7Int(options, "min_worlds", Math.Max(1, worlds / 2));
        double minDiff = V7Double(options, "min_diff", 0.10);
        double maxP = V7Double(options, "max_p", 1.0);
        int keepLethal = V7Int(options, "keep_lethal", 1);
        int verifyLethal = V7Int(options, "verify_lethal", 0);
        if (worlds < 1 || minWorlds < 1 || !double.IsFinite(minDiff) || !(maxP >= 0 && maxP <= 1) ||
            keepLethal is not (0 or 1) || verifyLethal is not (0 or 1))
            throw new ArgumentException("Expected positive worlds and min_worlds, finite min_diff, max_p in [0, 1], and lethal flags of 0 or 1.");
        if (reportPath != null && string.Equals(Path.GetFullPath(outPath), Path.GetFullPath(reportPath),
            OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
            throw new ArgumentException("out and report must be different paths.");

        var cases = ReadComboCases(options);
        var run = new AutoRun(options, seeds: 1);
        var beam = AutoExpertSettings(options, run.Brain);
        var decks = run.Decks.GroupBy(d => d.Label).ToDictionary(g => g.Key, g => g.ToArray());
        var results = new (ComboCase Item, bool Kept)[cases.Length];
        int errors = 0;
        Parallel.For(0, cases.Length, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, i =>
        {
            var item = cases[i];
            try
            {
                var (game, trace, current, primary, opponent) = ReplayComboCase(item, run, decks);
                bool keepByLethal = item.IsLethalCombo && keepLethal == 1;
                if (keepByLethal && verifyLethal == 0)
                {
                    results[i] = (item, true);
                    return;
                }

                var targetAction = FindAction(item.TargetAction);
                var beamAction = FindAction(item.BeamAction);
                bool sameAction = targetAction.Equals(beamAction);
                int usableWorlds = 0, targetBetter = 0, beamBetter = 0;
                double targetWins = 0, beamWins = 0;
                var (deck1, deck2) = item.Seat == 1 ? (primary, opponent) : (opponent, primary);
                for (int w = 0; !sameAction && w < worlds; w++)
                {
                    int worldSeed = Salt(item.Seed, item.Seat, unchecked(w * 7919 + item.StepIndex * 31 + 10007));
                    var view = TryV7Simulation(() => FairBotState.Create(game, item.Seat, worldSeed, DeckStyle.Control,
                        new FairOptions { TrackOwnDeck = true, Observations = trace.Ledger(item.Seat),
                            RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
                            ShowOwnCarriedCards = true, ShowPublicCaptures = true }));
                    if (view == null) continue;
                    try
                    {
                        // The fair view already shuffles materialized own-deck cards using worldSeed.
                        var worldGame = World(view, primary, opponent, item.Seat, worldSeed);
                        var targetGame = worldGame.CloneExact(history: true);
                        var beamGame = worldGame.CloneExact(history: true);
                        double targetScore = Score(targetGame, targetAction, worldSeed);
                        double beamScore = Score(beamGame, beamAction, worldSeed);
                        usableWorlds++;
                        targetWins += targetScore;
                        beamWins += beamScore;
                        if (targetScore > beamScore) targetBetter++;
                        if (beamScore > targetScore) beamBetter++;
                    }
                    catch (Exception error) when (error is not OutOfMemoryException)
                    {
                        // A failed branch makes the whole pair unusable.
                    }
                }
                double targetWr = AutoRate(targetWins, usableWorlds) ?? 0;
                double beamWr = AutoRate(beamWins, usableWorlds) ?? 0;
                double diff = targetWr - beamWr;
                double pValue = ComboSignTest(targetBetter, beamBetter);
                bool kept = keepByLethal || (usableWorlds >= minWorlds && diff >= minDiff && pValue <= maxP);
                results[i] = (item with
                {
                    VerifyWorlds = usableWorlds, VerifyTargetWins = targetWins, VerifyBeamWins = beamWins,
                    VerifyTargetWr = targetWr, VerifyBeamWr = beamWr, VerifyDiff = diff,
                    VerifyTargetBetter = targetBetter, VerifyBeamBetter = beamBetter, VerifyPValue = pValue
                }, kept);

                BotAction FindAction(string name) => current.Select(BotAction.From).FirstOrDefault(action => action.ToString() == name)
                    ?? throw new InvalidDataException($"Action is missing after replay: {name}");

                double Score(Game branch, BotAction action, int seed)
                {
                    var move = Legal(branch, item.StepIndex).First(task => BotAction.From(task).Equals(action));
                    Apply(branch, move);
                    int winner = branch.State == State.COMPLETE ? Winner(branch)
                        : MetaPlayMatch(deck1, deck2, seed, run.Meta, beam, beam, 0, 0, false, false, run.Brain,
                            initialGame: branch).Winner;
                    return winner == item.Seat ? 1.0 : winner == 0 ? 0.5 : 0.0;
                }
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"combo verify seed {item.Seed} seat {item.Seat} step {item.StepIndex}: {error.GetType().Name}: {error.Message}");
                Interlocked.Increment(ref errors);
            }
        });

        var replayed = results.Where(r => r.Item != null).ToArray();
        using (var output = V7Output(outPath))
        using (var report = reportPath != null ? V7Output(reportPath) : null)
        {
            foreach (var (item, kept) in replayed)
            {
                if (kept) AutoWrite(output, item);
                if (report != null) AutoWrite(report, item);
            }
        }
        var keptCases = replayed.Where(r => r.Kept).Select(r => r.Item).ToArray();
        var setup = replayed.Where(r => !r.Item.IsLethalCombo).Select(r => r.Item).ToArray();
        var keptSetup = keptCases.Where(c => !c.IsLethalCombo).ToArray();
        var keptGames = keptCases.Select(c => (c.Seed, c.Seat)).ToHashSet();
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            input_states = cases.Length, replayed_ok = replayed.Length, kept_states = keptCases.Length,
            kept_lethal = keptCases.Length - keptSetup.Length, kept_setup = keptSetup.Length,
            rejected_setup = setup.Length - keptSetup.Length,
            distinct_games_in = cases.Select(c => (c.Seed, c.Seat)).Distinct().Count(),
            distinct_games_kept = keptGames.Count, distinct_seeds_kept = keptGames.Select(g => g.Seed).Distinct().Count(),
            worlds, min_diff = minDiff, mean_diff_all_setup = setup.Average(c => c.VerifyDiff),
            mean_diff_kept_setup = keptSetup.Average(c => c.VerifyDiff), errors, seconds = timer.Elapsed.TotalSeconds
        }));
        return errors == 0 ? 0 : 1;
    }

    private static double ComboSignTest(int targetBetter, int beamBetter)
    {
        int n = targetBetter + beamBetter;
        int tail = Math.Min(targetBetter, beamBetter);
        if (n - 2 * tail <= 1) return 1.0;

        // Sum the smaller binomial tail relative to its largest term to avoid underflow.
        double logProbability = -n * Math.Log(2);
        for (int i = 1; i <= tail; i++)
            logProbability += Math.Log((double)(n - i + 1) / i);
        double term = 1, sum = 1;
        for (int i = tail; i > 0; i--)
        {
            term *= (double)i / (n - i + 1);
            sum += term;
        }
        return Math.Min(1.0, Math.Exp(logProbability + Math.Log(2 * sum)));
    }
}
