using System.Text.Json;
using System.Text.Json.Serialization;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private sealed record CfCase(
        [property: JsonRequired] string CaseId,
        [property: JsonRequired] int Seed,
        [property: JsonRequired] int Seat,
        [property: JsonRequired] string Primary,
        [property: JsonRequired] string Opponent,
        [property: JsonRequired] int Turn,
        [property: JsonRequired] int TurnRerankOrdinal,
        [property: JsonRequired] int ExpectedLegalCount,
        [property: JsonRequired] int ExpectedPolicyTopIdx,
        [property: JsonRequired] int ExpectedEvTopIdx,
        [property: JsonRequired] int ExpectedChosenIdx,
        [property: JsonRequired] int ActionAIdx,
        [property: JsonRequired] string ActionAType,
        [property: JsonRequired] string ActionASrc,
        [property: JsonRequired] string ActionATgt,
        [property: JsonRequired] int ActionBIdx,
        [property: JsonRequired] string ActionBType,
        [property: JsonRequired] string ActionBSrc,
        [property: JsonRequired] string ActionBTgt,
        string Group = null, string EvGapBucket = null, int? OwnTurn = null, double? EvGap = null,
        double? PolicyGap = null, bool? PolicyTopInFinalists = null, bool? PriorFlippedChoice = null);

    private sealed record CfPolicies(IAutoStoneEvaluator Learner, IAutoStoneEvaluator Other,
        AutoSearchOptions Search, AutoSearchOptions OtherSearch, double Temp, int LethalMs, int MullDraws, bool Self,
        AutoV63Context V63 = null, AutoTruncOppContext TruncOpp = null, MetaPlaySettings Pilot = null)
    {
        public AutoStoneSeatPolicy Create(int seed, int seat, ImportedDeck deck, AutoMatchTrace trace, bool learner) =>
            new(learner ? Learner : Other, seed, seat, deck, Temp, LethalMs, learner ? Search : OtherSearch,
                trace, group: 0, MullDraws, V63, truncOpp: TruncOpp);
    }

    private sealed record CfCapture(CfCase Case, Game Game, AutoMatchTrace Trace, int Step, bool ExactReplayMatch);
    private sealed record CfTarget(CfCase Case, CfCapture Capture, string Error);
    private sealed record CfBranchResult(int Winner, int Turns, int Steps);
    private sealed record CfPair(int Replicate, CfBranchResult A, CfBranchResult B, double OwnWinA, double OwnWinB)
    {
        public double Delta => OwnWinA - OwnWinB;
    }

    public static int AutoStoneCfEval(string[] args)
    {
        var options = V7Options(args);
        string casesPath = V7Required(options, "cases"), outPath = V7Required(options, "out");
        string modelUrl = V7Required(options, "model");
        AutopsyCheckOutputPaths(casesPath, outPath);
        int workers = V7Int(options, "workers", 4);
        int replicates = Math.Clamp(V7Int(options, "cf_replicates", 1), 1, 16);
        int lethalMs = V7Int(options, "lethal_ms", 15), mullDraws = V7Int(options, "mull_draws", 16);
        double temp = V7Double(options, "temp", 0);
        if (workers < 1 || lethalMs < 0 || mullDraws < 1 || !double.IsFinite(temp) || temp < 0)
            throw new ArgumentException("Expected workers and mull_draws >= 1, nonnegative lethal_ms and finite nonnegative temp.");

        var cases = ReadCfCases(casesPath);
        foreach (var item in cases) ValidateDevSeedRange(item.Seed, 1, options);
        var search = AutoSearch(options);
        if (!string.IsNullOrEmpty(search.ExplainLog))
        {
            AutopsyCheckOutputPaths(casesPath, search.ExplainLog);
            AutopsyCheckOutputPaths(outPath, search.ExplainLog);
        }
        var baseSearch = search with { EvDiagLog = "" };
        double oppLambda = ReadEvPriorLambda(options, "opp_ev_prior_lambda", search.EvPriorLambda);
        string spec = options.GetValueOrDefault("opp_model", "self");
        bool self = spec.Equals("self", StringComparison.OrdinalIgnoreCase);
        bool v5 = spec.Equals("v5", StringComparison.OrdinalIgnoreCase);
        bool v6 = spec.Equals("v6fast", StringComparison.OrdinalIgnoreCase);
        var run = new AutoRun(options, seeds: 1);
        var decks = run.Decks.ToDictionary(deck => deck.Label, StringComparer.Ordinal);
        var v63 = AutoV63Context.Create(baseSearch, run.Brain);
        var truncOpp = AutoTruncOppContext.Create(baseSearch, options, run);
        var pilot = v5 || v6 ? AutoOpponentSettings(options, run.Brain, v5) : null;
        using var model = new AutoStoneGpuClient(modelUrl);
        using var otherModel = self || pilot != null ? null : new AutoStoneGpuClient(spec);
        var otherSearch = self ? baseSearch : baseSearch with { EvPriorLambda = oppLambda };
        baseSearch.RequireClockHead(model);
        if (otherModel != null) otherSearch.RequireClockHead(otherModel);
        var policies = new CfPolicies(model, otherModel ?? model, baseSearch, otherSearch, temp, lethalMs, mullDraws,
            self, v63, truncOpp, pilot);

        using var output = V7Output(outPath);
        object gate = new();
        long rows = 0, errors = 0, matches = 0;
        double deltaSum = 0;
        Parallel.ForEach(cases.GroupBy(c => (c.Seed, c.Seat, c.Primary, c.Opponent)),
            new ParallelOptions { MaxDegreeOfParallelism = workers }, group =>
        {
            var (seed, seat, primaryLabel, opponentLabel) = group.Key;
            var primary = decks.GetValueOrDefault(primaryLabel);
            var opponent = decks.GetValueOrDefault(opponentLabel);
            if (primary == null || opponent == null)
            {
                string error = $"unknown_deck: '{(primary == null ? primaryLabel : opponentLabel)}'";
                foreach (var c in group) Write(c, false, error);
                return;
            }
            var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
            CfTarget[] targets;
            try
            {
                var game = CreateGame(primary, opponent, seat, seed, run.Meta);
                var trace = new AutoMatchTrace(seed, deck1, deck2, run.Brain, captureOpening: false, privileged: false);
                targets = CaptureCfTargets(group.ToArray(), game, trace, primary, opponent, run.Meta, run.Brain, policies);
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                foreach (var c in group) Write(c, false, $"base_replay_error: {e.GetType().Name}: {e.Message}");
                return;
            }
            foreach (var target in targets)
            {
                if (target.Error != null)
                {
                    Write(target.Case, false, target.Error);
                    continue;
                }
                for (int r = 0; r < replicates; r++)
                {
                    CfPair pair;
                    try
                    {
                        pair = PlayCfPair(target.Capture, r, primary, opponent, run.Meta, run.Brain, policies);
                    }
                    catch (Exception e) when (e is not OutOfMemoryException)
                    {
                        Write(target.Case, target.Capture.ExactReplayMatch,
                            $"branch_error: {e.GetType().Name}: {e.Message}", r);
                        continue;
                    }
                    Write(target.Case, target.Capture.ExactReplayMatch, null, r, pair);
                }
            }
        });

        Console.WriteLine(JsonSerializer.Serialize(new
        {
            cases = cases.Length, rows, errors, exact_replay_matches = matches,
            mean_delta_pp = rows == errors ? (double?)null : 100 * deltaSum / (rows - errors)
        }));
        return 0;

        void Write(CfCase c, bool exact, string error, int? replicate = null, CfPair pair = null)
        {
            string json = JsonSerializer.Serialize(new
            {
                c.CaseId, c.Seed, c.Seat, c.Primary, c.Opponent, c.Turn, c.OwnTurn, c.TurnRerankOrdinal,
                c.Group, c.EvGapBucket, c.EvGap, c.PolicyGap, c.PolicyTopInFinalists, c.PriorFlippedChoice,
                c.ActionAIdx, c.ActionAType, c.ActionASrc, c.ActionATgt, c.ActionBIdx, c.ActionBType, c.ActionBSrc,
                c.ActionBTgt, Replicate = replicate, ExactReplayMatch = exact, WinnerA = pair?.A.Winner,
                WinnerB = pair?.B.Winner, OwnWinA = pair?.OwnWinA, OwnWinB = pair?.OwnWinB, Delta = pair?.Delta,
                TurnsA = pair?.A.Turns, TurnsB = pair?.B.Turns, StepsA = pair?.A.Steps, StepsB = pair?.B.Steps,
                Error = error
            });
            lock (gate)
            {
                output.WriteLine(json);
                rows++;
                if (exact) matches++;
                if (error != null) errors++;
                else deltaSum += pair.Delta;
            }
        }
    }

    private static CfCase[] ReadCfCases(string path)
    {
        var cases = new List<CfCase>();
        int lineNumber = 0;
        foreach (string line in File.ReadLines(path))
        {
            lineNumber++;
            if (string.IsNullOrWhiteSpace(line)) continue;
            try
            {
                var c = JsonSerializer.Deserialize<CfCase>(line, V7Json);
                if (c == null || string.IsNullOrWhiteSpace(c.CaseId) || string.IsNullOrWhiteSpace(c.Primary) ||
                    string.IsNullOrWhiteSpace(c.Opponent) || c.Seat is not (1 or 2) || c.Turn < 1 ||
                    c.TurnRerankOrdinal < 0 || c.ExpectedLegalCount <= 1 ||
                    string.IsNullOrEmpty(c.ActionAType) || c.ActionASrc == null || c.ActionATgt == null ||
                    string.IsNullOrEmpty(c.ActionBType) || c.ActionBSrc == null || c.ActionBTgt == null)
                    throw new JsonException("Invalid required case fields.");
                cases.Add(c);
            }
            catch (JsonException e)
            {
                throw new ArgumentException($"Invalid counterfactual case at {path}:{lineNumber}: {e.Message}", e);
            }
        }
        return cases.ToArray();
    }

    private static CfTarget[] CaptureCfTargets(CfCase[] cases, Game live, AutoMatchTrace trace,
        ImportedDeck primary, ImportedDeck opponent, ExperimentMeta meta, BrainOptions brain, CfPolicies policies)
    {
        int seed = cases[0].Seed, seat = cases[0].Seat;
        int maxTurn = cases.Max(c => c.Turn), turn = -1, ordinal = 0, remaining = cases.Length;
        var byDecision = cases.Select((c, i) => (c, i)).ToLookup(item => (item.c.Turn, item.c.TurnRerankOrdinal));
        var results = new CfTarget[cases.Length];
        var learner = policies.Create(seed, seat, primary, trace, learner: true);
        learner.TrackLastRerank = true;

        PlayCfGame(live, trace, seed, seat, primary, opponent, meta, brain, policies, 0, Choose,
            otherRecordPolicy: policies.Self, stop: game => remaining == 0 || game.Turn > maxTurn);
        return results.Select((target, i) => target ?? new CfTarget(cases[i], null, "target_decision_not_reached")).ToArray();

        PlayerTask Choose(Game game, List<PlayerTask> legal, int step)
        {
            if (turn != game.Turn)
            {
                turn = game.Turn;
                ordinal = 0;
            }
            var targets = byDecision[(turn, ordinal)];
            Game snapshot = null;
            AutoMatchTrace snapshotTrace = null;
            if (legal.Count > 1 && game.Step != Step.BEGIN_MULLIGAN && targets.Any())
            {
                snapshot = game.CloneExact(history: true);
                snapshotTrace = trace.ForkReplay();
            }

            var selected = learner.Choose(game, legal, recordPolicy: true);
            if (learner.LastRerank is not { } rerank) return selected;
            ordinal++;
            if (snapshot == null) return selected;
            var filtered = CfRerankLegal(game, trace, legal);
            foreach (var (c, index) in targets)
            {
                string error = ValidateCfTarget(c, filtered);
                bool exact = c.ExpectedPolicyTopIdx == rerank.PolicyTopIdx && c.ExpectedEvTopIdx == rerank.EvTopIdx
                    && c.ExpectedChosenIdx == rerank.ChosenIdx;
                results[index] = new(c, error == null ? new CfCapture(c, snapshot, snapshotTrace, step, exact) : null, error);
                remaining--;
            }
            return selected;
        }
    }

    private static PlayerTask[] CfRerankLegal(Game game, AutoMatchTrace trace, List<PlayerTask> legal)
    {
        // Diagnostic indices refer to the filtered learner root, not the engine's full list.
        var ctrl = legal[0].Controller;
        return AutoFilterActions(legal, trace.Facts(game, ctrl), ctrl.Choice != null);
    }

    private static string ValidateCfTarget(CfCase c, PlayerTask[] filtered)
    {
        if (filtered.Length != c.ExpectedLegalCount)
            return $"legal_count_mismatch: expected {c.ExpectedLegalCount}, got {filtered.Length}";
        return Check("A", c.ActionAIdx, (c.ActionAType, c.ActionASrc, c.ActionATgt))
            ?? Check("B", c.ActionBIdx, (c.ActionBType, c.ActionBSrc, c.ActionBTgt));

        string Check(string label, int index, (string Type, string Src, string Tgt) expected)
        {
            if ((uint)index >= (uint)filtered.Length)
                return $"action_index_out_of_bounds: {label} index {index}, legal count {filtered.Length}";
            var actual = DescribeAutoRerankAction(filtered[index]);
            return actual == expected ? null : $"action_mismatch: {label} index {index}, expected {expected}, got {actual}";
        }
    }

    private static CfPair PlayCfPair(CfCapture capture, int replicate, ImportedDeck primary, ImportedDeck opponent,
        ExperimentMeta meta, BrainOptions brain, CfPolicies policies,
        Action<Game, AutoMatchTrace, int, PlayerTask> observeForced = null)
    {
        var c = capture.Case;
        int branchSeed = replicate == 0 ? c.Seed : Salt(c.Seed, c.Seat, c.Turn, unchecked(c.TurnRerankOrdinal * 31 + replicate));
        var a = Branch(c.ActionAIdx);
        var b = Branch(c.ActionBIdx);
        return new(replicate, a, b, Score(a.Winner), Score(b.Winner));

        double Score(int winner) => winner == 0 ? 0.5 : winner == c.Seat ? 1 : 0;

        CfBranchResult Branch(int forcedIdx)
        {
            var game = capture.Game.CloneExact(history: true);
            var trace = capture.Trace.ForkReplay();
            if (replicate > 0) game.Reseed(branchSeed);
            var learner = policies.Create(branchSeed, c.Seat, primary, trace, learner: true);
            int steps = PlayCfGame(game, trace, branchSeed, c.Seat, primary, opponent, meta, brain, policies, capture.Step,
                (g, legal, _) => learner.Choose(g, legal, recordPolicy: false),
                otherRecordPolicy: false,
                force: (g, legal, step) =>
                {
                    if (step != capture.Step) return null;
                    var filtered = CfRerankLegal(g, trace, legal);
                    if ((uint)forcedIdx >= (uint)filtered.Length)
                        throw new InvalidOperationException(
                            $"Counterfactual case {c.CaseId}: action index {forcedIdx} is outside the filtered legal list of {filtered.Length} at step {step}.");
                    var task = filtered[forcedIdx];
                    observeForced?.Invoke(g, trace, step, task);
                    return task;
                });
            return new(Winner(game), game.Turn, steps);
        }
    }

    private static int PlayCfGame(Game game, AutoMatchTrace trace, int seed, int seat, ImportedDeck primary,
        ImportedDeck opponent, ExperimentMeta meta, BrainOptions brain, CfPolicies policies, int startStep,
        Func<Game, List<PlayerTask>, int, PlayerTask> choose, bool otherRecordPolicy,
        Func<Game, bool> stop = null, Func<Game, List<PlayerTask>, int, PlayerTask> force = null,
        Action<Game, AutoMatchTrace, List<PlayerTask>, PlayerTask> onAfterApply = null)
    {
        int step = startStep;
        if (policies.Pilot is { } pilot)
        {
            var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
            MetaPlayMatch(deck1, deck2, seed, meta, seat == 1 ? null : pilot, seat == 1 ? pilot : null,
                0, 0, false, false, brain, (g, _, legal) => choose(g, legal, step), seat,
                beforeDecision: g =>
                {
                    if (stop?.Invoke(g) != true) trace.BeforeDecision(g);
                }, allowSearchFallback: false,
                initialGame: game, applyTask: ApplyStep, stopBeforeDecision: (g, _) => stop?.Invoke(g) == true,
                overrideTask: (g, legal) => force?.Invoke(g, legal, step),
                beforeLegal: _ =>
                {
                    // MetaPlayMatch's local action counter starts at zero even for a resumed game.
                    if (step >= 4000) throw new InvalidOperationException("Simulation turn or action limit exceeded.");
                });
        }
        else
        {
            var other = policies.Create(seed, 3 - seat, opponent, trace, learner: false);
            while (game.State != State.COMPLETE && stop?.Invoke(game) != true)
            {
                var legal = Legal(game, step);
                trace.BeforeDecision(game);
                var task = force?.Invoke(game, legal, step) ?? (legal[0].Controller.PlayerId == seat
                    ? choose(game, legal, step) : other.Choose(game, legal, recordPolicy: otherRecordPolicy));
                ApplyStep(game, legal, task);
            }
        }
        return step - startStep;

        void ApplyStep(Game g, List<PlayerTask> legal, PlayerTask task)
        {
            if (stop?.Invoke(g) == true) return;
            trace.BeforeEndTurn(g, legal, task);
            trace.BeforeTask(g, legal, task, record: false);
            Apply(g, task);
            trace.AfterTask(g);
            onAfterApply?.Invoke(g, trace, legal, task);
            step++;
        }
    }
}
