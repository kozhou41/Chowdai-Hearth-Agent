using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static class V5PathGuard
{
    private static int forbiddenDepth;
    private static long hits;

    public static bool IsForbidden => Volatile.Read(ref forbiddenDepth) > 0;
    public static long Hits => Volatile.Read(ref hits);

    public static IDisposable Forbid()
    {
        Interlocked.Increment(ref forbiddenDepth);
        return new Scope();
    }

    public static void OnV5Entry(string caller)
    {
        Interlocked.Increment(ref hits);
        if (IsForbidden) throw new InvalidOperationException($"Forbidden v5 code path entered: {caller}");
    }

    private sealed class Scope : IDisposable
    {
        private int disposed;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref disposed, 1) == 0)
                Interlocked.Decrement(ref forbiddenDepth);
        }
    }
}

internal static partial class TurnValueExperiment
{
    private sealed record AutoTurnCandidate(BotAction[] Path, double Q, int Visits);
    private sealed record SrbCandidate(int CandId, string PlanKey, int[] ActionSteps, bool Stochastic,
        bool IsTerminal, double? TerminalOutcome, int Visits, double S0_VLogit, double S0b_SearchQ,
        double? S5_NeuralReply);
    private sealed record SrbRootRecord(string RootId, int Seed, int Seat, int Turn, string TurnBucket,
        int StepIndex, string Primary, string Opponent, string StateKey, int[] PrefixLegalIndices,
        SrbCandidate[] Candidates);
    private sealed record SrbRolloutRecord(string RootId, SrbRolloutCandidate[] Candidates);
    private sealed record SrbRolloutCandidate(int CandId,
        [property: JsonNumberHandling(JsonNumberHandling.AllowNamedFloatingPointLiterals)] double[] Outcomes);

    private sealed class SrbRolloutStats
    {
        private double sum, sumSquares;
        public int Count { get; private set; }
        public double Mean => sum / Count;
        public double SeSquared => Count > 1 ? Math.Max(0.0, sumSquares - sum * Mean) / (Count - 1) / Count : 0.0;

        public void Add(double outcome)
        {
            if (!double.IsFinite(outcome) || outcome < 0.0) return;
            Count++;
            sum += outcome;
            sumSquares += outcome * outcome;
        }
    }
    private sealed record SrbPosition(Game Game, AutoMatchTrace Trace, ImportedDeck Primary, ImportedDeck Opponent);
    private sealed record SrbEndpoint(Game Game, AutoMatchTrace Trace, Game BeforeEnd, OwnDeckLedger BeforeDeck,
        AutoEventLog ReplyLog, int[] Actions, bool Stochastic, AutoEventLog BeforeEndLog = null);

    private static double SrbOutcome(int winner, int seat) => winner == seat ? 1.0 : winner == 0 ? 0.5 : 0.0;
    private static string SrbBucket(int turn) => turn <= 5 ? "1-5" : turn <= 9 ? "6-9" : "10+";

    private static int SrbPositive(Dictionary<string, string> options, string key, int fallback)
    {
        int value = V7Int(options, key, fallback);
        return value > 0 ? value : throw new ArgumentException($"Expected {key} >= 1.");
    }

    private static bool SrbFlag(Dictionary<string, string> options, string key, bool fallback) =>
        V7Int(options, key, fallback ? 1 : 0) switch
        {
            0 => false, 1 => true, _ => throw new ArgumentException($"Expected {key}=0 or 1.")
        };

    private static (int Index, int Count) SrbShard(Dictionary<string, string> options)
    {
        int count = SrbPositive(options, "shard_count", 1), index = V7Int(options, "shard_idx", 0);
        if (index < 0 || index >= count) throw new ArgumentException("Expected 0 <= shard_idx < shard_count.");
        return (index, count);
    }

    public static int AutoStoneCrnVerify(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("first", "6910000");
        options.TryAdd("workers", "8");
        int cases = SrbPositive(options, "cases", 200);
        var run = new AutoRun(options, seeds: 1);
        ValidateDevSeedRange(run.First, cases, options);
        int identical = 0, outcomeDiff = 0, turnDiff = 0, eitherDiff = 0, errors = 0;
        Parallel.For(0, cases, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, i =>
        {
            int seed = run.First + i;
            var (primary, opponent) = run.DeckPair(seed);
            var game = CreateGame(primary, opponent, i % 2 + 1, seed, run.Meta);
            int step = 0, turn = 4 + i % 5;
            try
            {
                while (game.State != State.COMPLETE && game.Turn <= turn)
                    Apply(game, SrbFastMove(game, Legal(game, step++)));
                if (game.State == State.COMPLETE) throw new InvalidOperationException("Game ended before the EOT root.");
                int seedA = Salt(seed, step, 0), seedB = Salt(seed, step, 1);
                var a = Complete(game.CloneExact(history: true), seedA, seedA);
                var b = Complete(game.CloneExact(history: true), seedA, seedA);
                // Hold policy tie-breaking fixed to isolate engine RNG variance.
                var c = Complete(game.CloneExact(history: true), seedB, seedA);
                if (a == b) Interlocked.Increment(ref identical);
                if (a.Winner != c.Winner) Interlocked.Increment(ref outcomeDiff);
                if (a.Turns != c.Turns) Interlocked.Increment(ref turnDiff);
                if (a.Winner != c.Winner || a.Turns != c.Turns) Interlocked.Increment(ref eitherDiff);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"CRN seed {seed} at root step {step}: {error}");
                Interlocked.Increment(ref errors);
            }
        });
        bool passed = identical == cases && eitherDiff > 0.05 * cases;
        var summary = new
        {
            cases, identical_same_seed = identical, identical_rate = (double)identical / cases,
            diff_seed_outcome_diff = outcomeDiff, diff_seed_turn_diff = turnDiff,
            diff_seed_winner_or_turn_diff = eitherDiff, errors, crn_verify = passed
        };
        Console.WriteLine(JsonSerializer.Serialize(summary));
        if (options.TryGetValue("out", out var path))
        {
            using var output = V7Output(path);
            AutoWrite(output, summary);
        }
        return passed ? 0 : 1;

        static (int Winner, int Turns, int StepCount) Complete(Game game, int gameSeed, int policySeed)
        {
            game.Reseed(gameSeed);
            var tie = new Random(policySeed);
            int steps = 0;
            while (game.State != State.COMPLETE)
            {
                var legal = Legal(game, steps++);
                var best = SrbFastMove(game, legal);
                if (legal.Count > 1 && game.Step != Step.BEGIN_MULLIGAN && OpeningQuest(game, legal) == null)
                {
                    double score = LocalBot.Score(best);
                    var tied = legal.Where(task => LocalBot.Score(task) == score).ToArray();
                    if (tied.Length > 1) best = tied[tie.Next(tied.Length)];
                }
                Apply(game, best);
            }
            return (Winner(game), game.Turn, steps);
        }
    }

    public static int AutoStoneSimLabelVerify(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("first", "6980000");
        options.TryAdd("workers", "8");
        int cases = SrbPositive(options, "cases", 200);
        int nonLeakCases = SrbPositive(options, "non_leak_cases", 16);
        string mode = options.GetValueOrDefault("mode", "both").ToLowerInvariant();
        if (mode is not ("both" or "p1" or "p2"))
            throw new ArgumentException("Expected mode=both, p1, or p2.");
        bool p1 = mode != "p2", p2 = mode != "p1";
        string modelSpec = options.GetValueOrDefault("model", "mock");
        bool mock = modelSpec.Equals("mock", StringComparison.OrdinalIgnoreCase);
        if (!mock && !modelSpec.StartsWith("gpu:", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Expected model=mock or gpu:HOST:PORT[/SLOT].");
        if (!mock && modelSpec.IndexOf('/', 4) < 0) modelSpec += "/0";
        string truncOppBudget = ReadTruncOppBudget(options);

        using var v5Guard = V5PathGuard.Forbid();
        long v5HitsBefore = V5PathGuard.Hits;
        var run = new AutoRun(options, seeds: 1);
        int totalCases = Math.Max(cases, nonLeakCases);
        ValidateDevSeedRange(run.First, totalCases, options);
        using var client = p1 && !mock ? new AutoStoneGpuClient(modelSpec) : null;
        IAutoStoneEvaluator model = p1 && mock ? new SrbMockEvaluator() : client;
        var search = AutoSearch(new Dictionary<string, string>()) with
        {
            RolloutK = 1, RolloutTemp = 0, ReplyMode = "none", PlanReuse = false, LethalK = 0
        };
        var p2Settings = p2 ? CreateTruncOppSettings("v63fast", truncOppBudget, options, run.Brain) : null;
        int p1DetIdentical = 0, p2DetIdentical = 0, seedVarCount = 0;
        int p1NonLeakIdentical = 0, p2NonLeakIdentical = 0, errors = 0;
        int seedVarCases = Math.Min(cases, 20);
        Parallel.For(0, totalCases, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, i =>
        {
            int seed = run.First + i, seat = i % 2 + 1;
            try
            {
                var (position, endpoint, step) = SrbSimLabelEndpoint(run, seed, seat, 4 + i % 5);
                int crnSeed = Salt(seed, step, 0);
                var expectedHidden = i < Math.Max(seedVarCases, nonLeakCases) ? Hidden(endpoint, crnSeed) : null;
                if (i < seedVarCases && !expectedHidden.SequenceEqual(Hidden(endpoint, Salt(seed, step, 1))))
                    Interlocked.Increment(ref seedVarCount);

                var originalP1 = p1 ? Rollout(position, endpoint, null) : default;
                var originalP2 = p2 ? Rollout(position, endpoint, p2Settings) : default;
                if (i < cases)
                {
                    if (p1 && originalP1 == Rollout(position, endpoint, null))
                        Interlocked.Increment(ref p1DetIdentical);
                    if (p2 && originalP2 == Rollout(position, endpoint, p2Settings))
                        Interlocked.Increment(ref p2DetIdentical);
                }
                if (i < nonLeakCases)
                {
                    var changedEndpoint = endpoint with
                    {
                        Game = SrbSimLabelMutateHidden(endpoint.Game, position.Primary, seat),
                        BeforeEnd = SrbSimLabelMutateHidden(endpoint.BeforeEnd, position.Primary, seat)
                    };
                    var changedOpponent = run.Decks.First(deck => deck != position.Opponent &&
                        !deck.Main.Select(card => card.Id).SequenceEqual(position.Opponent.Main.Select(card => card.Id)));
                    var changedPosition = position with { Opponent = changedOpponent };
                    if (!expectedHidden.SequenceEqual(Hidden(changedEndpoint, crnSeed)))
                        throw new InvalidOperationException("Adversarial mutation changed the fair world's hidden cards.");
                    if (p1 && originalP1 == Rollout(changedPosition, changedEndpoint, null))
                        Interlocked.Increment(ref p1NonLeakIdentical);
                    if (p2 && originalP2 == Rollout(changedPosition, changedEndpoint, p2Settings))
                        Interlocked.Increment(ref p2NonLeakIdentical);
                }

                string[] Hidden(SrbEndpoint from, int worldSeed)
                {
                    var (game, _) = SrbTruncatedFairWorld(from, position.Primary, seat, worldSeed, run.Brain);
                    var enemy = Seat(game, 3 - seat);
                    return enemy.HandZone.Concat(enemy.DeckZone).Select(card => card.Card.Id).ToArray();
                }

                (double Outcome, int Turns, int Steps) Rollout(SrbPosition from, SrbEndpoint end, MetaPlaySettings settings)
                {
                    var (game, trace, deck1, deck2) = SrbRolloutWorld(end, from, seat, crnSeed, run.Brain, fairWorld: true);
                    var result = SrbPlayFullRollout(run, game, trace, crnSeed, seat, deck1, deck2,
                        settings, settings, model, search, null, fairWorld: true);
                    if (!result.Terminal)
                        throw new InvalidOperationException("Fair full-game rollout did not complete.");
                    return (result.Outcome, result.Turns, result.Steps);
                }
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"SimLabel seed {seed} seat {seat}: {error}");
                Interlocked.Increment(ref errors);
            }
        });

        long rolloutV5Hits = V5PathGuard.Hits - v5HitsBefore;
        bool directProbe = CaughtV5Entry(() => V5PathGuard.OnV5Entry("verify-probe"), "verify-probe");
        bool settingsProbe = CaughtV5Entry(
            () => CreateTruncOppSettings("v5fast", truncOppBudget, new Dictionary<string, string>(), run.Brain),
            "CreateTruncOppSettings.v5fast");
        bool guardProbeCaught = directProbe && settingsProbe;
        bool passed = errors == 0 && rolloutV5Hits == 0 && guardProbeCaught && seedVarCount > seedVarCases / 2 &&
            (!p1 || p1DetIdentical == cases && p1NonLeakIdentical == nonLeakCases) &&
            (!p2 || p2DetIdentical == cases && p2NonLeakIdentical == nonLeakCases);
        var summary = new
        {
            cases, mode, model_mode = mock ? "mock" : "gpu", trunc_opp_budget = truncOppBudget,
            p1_det_identical = p1DetIdentical, p1_det_rate = p1 ? (double)p1DetIdentical / cases : (double?)null,
            p2_det_identical = p2DetIdentical, p2_det_rate = p2 ? (double)p2DetIdentical / cases : (double?)null,
            seed_var_count = seedVarCount, non_leak_cases = nonLeakCases,
            p1_non_leak_identical = p1NonLeakIdentical, p2_non_leak_identical = p2NonLeakIdentical,
            rollout_v5_hits = rolloutV5Hits, v5_guard_probe_caught = guardProbeCaught, errors, passed
        };
        string json = JsonSerializer.Serialize(summary);
        Console.WriteLine(json);
        if (options.TryGetValue("out", out string path))
        {
            using var output = V7Output(path);
            output.WriteLine(json);
        }
        return passed ? 0 : 1;

        static bool CaughtV5Entry(Action probe, string caller)
        {
            try { probe(); }
            catch (InvalidOperationException error) when (error.Message == $"Forbidden v5 code path entered: {caller}")
            {
                return true;
            }
            return false;
        }
    }

    private static (SrbPosition Position, SrbEndpoint Endpoint, int Step) SrbSimLabelEndpoint(
        AutoRun run, int seed, int seat, int targetTurn)
    {
        var (primary, opponent) = run.DeckPair(seed);
        foreach (int turn in new[] { targetTurn, 3, 1 })
        {
            var game = CreateGame(primary, opponent, seat, seed, run.Meta);
            var trace = ComboTrace(run, seed, seat, primary, opponent);
            var position = new SrbPosition(game, trace, primary, opponent);
            int attemptedTurn = -1;
            for (int step = 0; game.State != State.COMPLETE; step++)
            {
                var legal = Legal(game, step);
                trace.BeforeDecision(game);
                if (game.Step != Step.BEGIN_MULLIGAN && game.Turn >= turn && game.Turn != attemptedTurn &&
                    game.CurrentPlayer.PlayerId == seat && legal[0].Controller.PlayerId == seat)
                {
                    attemptedTurn = game.Turn;
                    var endpoint = SrbFollowTurn(position, seat, step, (live, _, _, tasks) =>
                        tasks.IndexOf(turn == 1
                            ? tasks.FirstOrDefault(task => task.PlayerTaskType == PlayerTaskType.END_TURN) ?? SrbFastMove(live, tasks)
                            : SrbFastMove(live, tasks)), captureBeforeEndLog: true);
                    if (endpoint?.BeforeEnd != null && endpoint.Game.State != State.COMPLETE)
                        return (position, endpoint, step);
                }
                ComboApply(game, trace, legal, SrbFastMove(game, legal));
            }
        }
        throw new InvalidOperationException("Could not generate a non-terminal own EOT endpoint.");
    }

    private static Game SrbSimLabelMutateHidden(Game source, ImportedDeck primary, int seat)
    {
        if (source == null) return null;
        var changed = source.CloneExact(history: true);
        var enemy = Seat(changed, 3 - seat);
        foreach (var slot in enemy.HandZone.Concat(enemy.DeckZone).ToArray())
        {
            var replacement = primary.Main.First(card => card.Id != slot.Card.Id && !card.ChooseOne);
            ReplaceUnknown(null, changed, enemy, slot, replacement.Id);
        }
        enemy.DeckCards.Clear();
        enemy.DeckCards.AddRange(primary.Main);
        return changed;
    }

    private static PlayerTask SrbFastMove(Game game, List<PlayerTask> legal)
    {
        if (game.Step != Step.BEGIN_MULLIGAN) return FastMove(game, legal);
        var offered = legal[0].Controller.Choice?.Choices;
        if (offered == null) return legal[0];
        var keep = offered.Where(id => game.IdEntityDic[id].Card.Id == LostCityQuest).ToArray();
        return legal.OfType<ChooseTask>().FirstOrDefault(t => t.Choices.Count == keep.Length &&
            t.Choices.All(keep.Contains)) ?? legal[0];
    }

    private sealed class SrbMockEvaluator : IAutoStoneEvaluator
    {
        public (float, float[]) EvaluateStep(AutoState state, AutoEvent[] events, AutoAction[] actions) =>
            (0, Array.ConvertAll(actions, Logit));

        private static float Logit(AutoAction action)
        {
            if (action.ActionType == AutoEnd) return -4f;
            if (action.ActionType == AutoPlay && TryCard(action.SourceCardId)?.Type == CardType.MINION)
                return 4f;
            return 0f;
        }

        public (float, float[])[] EvaluateSteps(AutoState[] states, AutoEvent[][] events, AutoAction[][] actions) =>
            actions.Select((set, i) => EvaluateStep(states[i], events[i], set)).ToArray();

        public float[] EvaluateValues(AutoState[] states, AutoEvent[][] histories) => new float[states.Length];

        public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask) => [];
    }

    // Proposal, replay and continuation only receive the actor's observations.
    private sealed record FairObservation(int Seed, int Seat, int Step, ImportedDeck Own, AutoMatchTrace Trace,
        FairBotState.FairWorldTemplate Template)
    {
        public static FairObservation Project(Game source, AutoMatchTrace trace, ImportedDeck own, int seed,
            int seat, int step) => new(seed, seat, step, own, trace.ForFairRoot(source, seat),
                FairBotState.CreateTemplate(source, seat, DeckStyle.Control, SrbFairOptions(trace.Ledger(seat), maskHand: true)));

        public FairSample Sample(int salt)
        {
            var view = Template.Instantiate(salt);
            var secrets = view.PlausibleOpponentSecretWorlds(out _, out _);
            if (secrets.Count > 0)
                view = view.WithOpponentSecrets(secrets[new Random(Salt(salt, Seat, 13)).Next(secrets.Count)], 0);
            var game = TruncatedFairWorld(view, Own, Seat, salt);
            var trace = Trace.ForkReplay();
            trace.StartFairDecks(game, Seat, view.Facts.OwnDeckKnowledge);
            return new FairSample(game, trace, view.WithSampledWorld(game));
        }
    }

    private sealed record FairSample(Game Game, AutoMatchTrace Trace, FairBotState View)
    {
        public string Digest() => Convert.ToHexString(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(
            new[] { Game.Player1, Game.Player2 }.Select(p => new
            {
                Hand = p.HandZone.Select(CardKey), Deck = p.DeckZone.Select(CardKey),
                Secrets = p.SecretZone.Select(CardKey)
            }))));

        private static string CardKey(IPlayable card) => $"{card.Id}:{card.Card.Id}";
    }

    private sealed record FairSettings(AutoRun Run, IAutoStoneEvaluator Proposer, IAutoStoneEvaluator Model0,
        IAutoStoneEvaluator Model1, AutoSearchOptions Search, AutoSearchOptions Continuation,
        int Worlds, int MaxCandidates, int ChallengerPool);
    private sealed record FairCandidate(int ProposalRank, double ProposalProb, double InclusionProb,
        AutoAction FirstAction, int[] ActionSteps, AutoState EndpointState, AutoEvent[] DeltaEvents,
        bool Stochastic, double[] Outcomes);
    private readonly record struct FairOutcome(int TurnsToEnd, int HeroHp, int OppHp, bool Terminal);
    private sealed record FairMetadata(int Turn, string ActiveHero, string OppHero, float RootV,
        FairCandidate[] Candidates, float[] RootLogits, double[] RootPi, FairOutcome[] Outcomes);
    private sealed record FairLabel(int Seed, int Seat, int StepIndex, string LabelMode, AutoState RootState,
        AutoEvent[] RootEvents, int ProposalSeed, string ProposalDigest, int[] WorldSeeds, string[] WorldDigests,
        FairCandidate[] Candidates = null, AutoAction? A0Action = null, AutoAction? A1Action = null,
        double? A1Prob = null, double? InclusionProb = null, double[] Outcomes0 = null, double[] Outcomes1 = null,
        [property: JsonIgnore] FairMetadata Metadata = null);
    private sealed record FairPlan(BotAction[] Moves, string[] After, FairCandidate Candidate);

    private static readonly JsonSerializerOptions FairJson = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower, DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    private static FairSettings FairParameters(Dictionary<string, string> options, AutoRun run,
        IAutoStoneEvaluator proposer, IAutoStoneEvaluator model0, IAutoStoneEvaluator model1)
    {
        int max = SrbPositive(options, "max_candidates", 4);
        if (max is < 2 or > 4) throw new ArgumentException("Expected max_candidates in 2..4.");
        int k = SrbPositive(options, "rollout_k", 8);
        int contK = SrbPositive(options, "cont_k", 1);
        double temp = V7Double(options, "cont_temp", 0);
        if (k is < 2 or > ushort.MaxValue || contK > ushort.MaxValue || !double.IsFinite(temp) || temp < 0)
            throw new ArgumentException("Expected rollout_k in 2..65535, cont_k in 1..65535 and finite cont_temp >= 0.");
        var search = AutoSearch([]) with
        {
            RolloutK = k, RolloutTemp = 0, SearchMode = "gumbel", GumbelScale = 0, ReplyMode = "none",
            GumbelM = SrbPositive(options, "gumbel_m", 8), LethalK = 0, DeterministicSearch = true,
            SampleTurn = ReadSampleTurn(options), ShardFormat = ReadShardFormat(options),
            NnDedup = SrbFlag(options, "nn_dedup", false), ProfilePhases = SrbFlag(options, "profile_phases", false)
        };
        return new FairSettings(run, proposer, model0, model1, search,
            search with { RolloutK = contK, RolloutTemp = temp }, SrbPositive(options, "n_worlds", 2),
            max, SrbPositive(options, "challenger_pool", 6));
    }

    // A matching pending-choice flag alone could replay a different discovery.
    private static string FairReplayKey(Game game, int seat)
    {
        string key = StrictPlanKey(game, seat);
        var choice = Seat(game, seat).Choice;
        return choice == null ? key : key + "|" + string.Join(",", choice.Choices.Select(id => AutoCardId(game.IdEntityDic[id])));
    }

    private static FairPlan FairDescribePlan(FairSample sample, FairProposal proposal, BotAction rootMove,
        AutoAction action, int seat, int worlds)
    {
        BotAction[] moves = proposal.Lane?.Path.ToArray() ?? [rootMove];
        if (moves.Length == 0 || !rootMove.Equals(moves[0]))
            throw new InvalidDataException("Plan does not start with the selected root action.");

        var game = sample.Game.CloneExact(history: true);
        var trace = sample.Trace.ForkReplay();
        int cursor = trace.Log(seat).Count;
        var indices = new int[moves.Length];
        var after = new string[moves.Length];
        int applied = 0;
        bool stochastic = false;
        for (int i = 0; i < moves.Length; i++)
        {
            if (game.State == State.COMPLETE || game.CurrentPlayer.PlayerId != seat) break;
            var legal = Legal(game, i);
            int index = legal.FindIndex(moves[i].Matches);
            if (index < 0 || legal[index].Controller.PlayerId != seat) break;
            indices[i] = index;
            ComboApply(game, trace, legal, legal[index]);
            // Match FairBotState.ApplyCore before the next choice. An unredacted Watfin
            // pick can grant a bonus and shift the entity IDs of subsequent summons.
            DiscoverRealRules.RedactSuspiciousOffers(game);
            trace.BeforeDecision(game);
            after[i] = FairReplayKey(game, seat);
            applied++;
            if (proposal.Lane != null && after[i] != proposal.Lane.ProposalAfter[i])
            {
                stochastic = true;
                break;
            }
        }
        if (applied == 0) throw new InvalidDataException("First action was not legal in the proposal world.");
        if (applied < moves.Length)
        {
            stochastic = true;
            moves = moves[..applied];
            after = after[..applied];
            indices = indices[..applied];
        }
        var endpoint = SrbEncode(game, trace, seat).State;
        return new FairPlan(moves, after, new FairCandidate(proposal.Rank, proposal.ProposalProb, proposal.InclusionProb,
            action, indices, endpoint, trace.Log(seat).Since(cursor), stochastic, new double[worlds]));
    }

    private static FairLabel LabelFairRoot(FairObservation root, FairSettings cfg, string mode,
        AutoStoneAsyncBatcher batcher = null, RolloutProfile profile = null)
    {
        int seat = root.Seat, proposalSeed = Salt(root.Seed, seat, root.Step, -1);
        var sample = root.Sample(proposalSeed);
        var game = sample.Game;
        var ctrl = Seat(game, seat);
        var facts = sample.View.Facts;
        var tasks = AutoFilterActions(Legal(game, root.Step), facts, ctrl.Choice != null);
        if (tasks.Length < 2 || tasks[0].Controller.PlayerId != seat) return null;
        GumbelSearchSnapshot snapshot = null;
        var policy = new AutoStoneSeatPolicy(cfg.Proposer, proposalSeed, seat, root.Own, 0, 0, cfg.Search,
            sample.Trace, 0, 4) { ObserveGumbel = s => snapshot = s };
        // Proposals bypass Choose, unlike continuation decisions.
        using var turnCache = cfg.Search.NnDedup ? sample.Trace.BeginTurnCache(cfg.Proposer, game.Turn, seat) : default;
        var (value, logits) = policy.EvaluateRoot(game, ctrl, facts, tasks, out var state, out var actions);
        var result = policy.ChooseGumbelSearch(game, tasks, value, logits, false, false,
            rootSample: state, proposalRoot: sample.View);
        bool siblings = mode == "siblings";
        var rng = new Random(Salt(proposalSeed, seat, 17));
        var proposals = siblings ? FairSiblingPlans(snapshot, result, cfg.MaxCandidates, rng)
            : FairFirstActions(snapshot, result, cfg.ChallengerPool, rng);
        if (proposals.Length < 2) return null;
        var plans = proposals.Select(p => FairDescribePlan(sample, p, snapshot.Moves[p.RootIndex],
            actions[p.RootIndex], seat, cfg.Worlds)).ToArray();
        var candidates = plans.Select(plan => plan.Candidate).ToArray();

        var seeds = new int[cfg.Worlds];
        var digests = new string[cfg.Worlds];
        int count = checked(cfg.Worlds * plans.Length);
        var outcomes = cfg.Search.ShardFormat == "bin" ? new FairOutcome[count] : null;
        var diverged = new bool[count];
        var worlds = new (FairSample Sample, int Used)[cfg.Worlds];
        bool fastPath = FairBotState.FastPath;
        if (batcher == null)
            for (int index = 0; index < count; ++index) Continue(index);
        else batcher.RunContinuations(count, Continue);

        for (int index = 0; index < count; ++index)
            if (diverged[index])
            {
                int i = index % plans.Length;
                candidates[i] = candidates[i] with { Stochastic = true };
            }
        var metadata = outcomes == null ? null : new FairMetadata(game.Turn, ctrl.Hero.Card.Id, ctrl.Opponent.Hero.Card.Id,
            value, candidates, proposals.Select(p => logits[p.RootIndex]).ToArray(),
            proposals.Select(p => p.ProposalProb).ToArray(), outcomes);
        var label = new FairLabel(root.Seed, seat, root.Step, mode, state, sample.Trace.Log(seat).All(),
            proposalSeed, sample.Digest(), seeds, digests, Metadata: metadata);
        return siblings ? label with { Candidates = candidates } : label with
        {
            A0Action = candidates[0].FirstAction, A1Action = candidates[1].FirstAction,
            A1Prob = candidates[1].InclusionProb, InclusionProb = candidates[1].InclusionProb,
            Outcomes0 = candidates[0].Outcomes, Outcomes1 = candidates[1].Outcomes
        };

        void Continue(int index)
        {
            using var path = new FastPathScope(fastPath);
            using var timing = batcher == null ? null : profile?.StartGame();
            var (w, i) = Math.DivRem(index, plans.Length);
            Game branch;
            AutoMatchTrace trace;
            // Sample once per CRN world. Only the template and fork are shared;
            // release a world as soon as all its independent clones have started.
            lock (worlds)
            {
                ref var slot = ref worlds[w];
                if (slot.Sample == null)
                {
                    seeds[w] = Salt(root.Seed, seat, root.Step, w);
                    slot.Sample = root.Sample(seeds[w]);
                    digests[w] = slot.Sample.Digest();
                }
                // Every branch needs a fresh packet sink, including the last
                // consumer. Sampling hidden entities populated the source sink.
                branch = slot.Sample.Game.CloneExact(history: true);
                trace = slot.Sample.Trace.ForkReplay();
                if (++slot.Used == plans.Length) slot.Sample = null;
            }
            var plan = plans[i];
            for (int j = 0; j < plan.Moves.Length; j++)
            {
                var legal = Legal(branch, j);
                var task = legal.FirstOrDefault(plan.Moves[j].Matches);
                if (task == null && j == 0) throw new InvalidDataException("First action was not legal in a paired world.");
                if (task != null) ComboApply(branch, trace, legal, task);
                if (task == null || FairReplayKey(branch, seat) != plan.After[j])
                {
                    diverged[index] = true;
                    break;
                }
                if (branch.State == State.COMPLETE || branch.CurrentPlayer.PlayerId != seat) break;
                trace.BeforeDecision(branch);
            }
            // Keep every outcome at its original world index. On divergence
            // the continuation policy takes over at the next decision.
            var rollout = SrbPlayFullRollout(cfg.Run, branch, trace, seeds[w], seat, null, null, null, null,
                cfg.Model0, cfg.Continuation, null, fairWorld: true, secondModel: cfg.Model1);
            if (!rollout.Terminal) throw new InvalidOperationException("Incomplete fair continuation.");
            candidates[i].Outcomes[w] = rollout.Outcome;
            if (outcomes != null)
                outcomes[index] = new(rollout.Turns - game.Turn, Seat(rollout.End, seat).Hero.Health,
                    Seat(rollout.End, 3 - seat).Hero.Health, rollout.Terminal);
        }
    }

    // Play up to a public decision boundary. Apply the live move only after the
    // caller has finished using that boundary. All candidate filtering is downstream of Project.
    private static IEnumerable<(Game Game, AutoMatchTrace Trace, int Step)> FairBoundaries(
        FairSettings cfg, ImportedDeck own, ImportedDeck opponent, int seed, int seat, int minTurn, int stepIndex = -1)
    {
        var game = CreateGame(own, opponent, seat, seed, cfg.Run.Meta);
        var trace = ComboTrace(cfg.Run, seed, seat, own, opponent);
        var self = cfg.Continuation with { RolloutK = 1, RolloutTemp = 0 };
        var policies = new AutoStoneSeatPolicy[3];
        policies[seat] = new(cfg.Proposer, seed, seat, own, 0, 0, self, trace, 0, 4);
        policies[3 - seat] = new(cfg.Proposer, seed, 3 - seat, opponent, 0, 0, self, trace, 0, 4);
        // An explicit step still addresses that exact decision. Random mode stores
        // every active decision as an offset in one replay prefix, not a game clone.
        var prefix = cfg.Search.SampleTurn == "random" && stepIndex < 0 ? new List<int>() : null;
        var eligible = prefix == null ? null : new List<(int Step, int Turn, string Key)>();
        int last = -1;
        for (int step = 0; game.State != State.COMPLETE; step++)
        {
            trace.BeforeDecision(game);
            bool active = game.Step == Step.MAIN_ACTION && game.CurrentPlayer.PlayerId == seat;
            if (prefix == null && active &&
                (stepIndex >= 0 ? step == stepIndex : game.Turn >= minTurn && game.Turn != last))
            {
                last = game.Turn;
                yield return (game, trace, step);
            }
            if (stepIndex == step) yield break;
            var legal = Legal(game, step);
            if (eligible != null && active && game.Turn >= minTurn && legal[0].Controller.PlayerId == seat && legal.Count > 1)
                eligible.Add((step, game.Turn, ComboStateKey(game, seat)));
            var task = policies[legal[0].Controller.PlayerId].Choose(game, legal, false);
            prefix?.Add(legal.IndexOf(task));
            ComboApply(game, trace, legal, task);
        }
        if (eligible == null) yield break;
        // Draw without replacement so a private refusal or a root with fewer
        // than two distinct proposals can fall through to another eligible root.
        var rng = new Random(Salt(seed, seat, 9001));
        while (eligible.Count > 0)
        {
            int index = rng.Next(eligible.Count);
            var (step, turn, key) = eligible[index];
            eligible[index] = eligible[^1];
            eligible.RemoveAt(eligible.Count - 1);
            var replay = SrbReplayRoot(new SrbRootRecord($"fair/{seed}/{seat}/{step}", seed, seat, turn,
                SrbBucket(turn), step, own.Label, opponent.Label, key, prefix.Take(step).ToArray(), []), cfg.Run);
            yield return (replay.Game, replay.Trace, step);
        }
    }

    public static int AutoStoneFairLabel(string[] args)
    {
        using var guard = V5PathGuard.Forbid();
        var options = SamplingOptions(args);
        options.TryAdd("first", "6880000");
        var run = new AutoRun(options, seeds: 1);
        using var batcher = AutoBatch(options, run.Workers, out var ipc);
        string mode = options.GetValueOrDefault("label_mode", "siblings");
        if (mode is not ("siblings" or "first_action")) throw new ArgumentException("Expected label_mode=siblings or first_action.");
        int minTurn = SrbPositive(options, "min_turn", 1), perGame = SrbPositive(options, "max_per_game", 1);
        int seat = V7Int(options, "seat", 0), stepIndex = V7Int(options, "step_index", -1);
        if (seat is < 0 or > 2 || stepIndex < -1) throw new ArgumentException("Invalid seat or step_index.");
        string path = V7Required(options, "out");
        bool fixture = SrbFlag(options, "fixture", false);
        bool slimWire = SrbFlag(options, "slim_wire", false);
        using var proposer = fixture ? null : new AutoStoneGpuClient(V7Required(options, "propose_model"), slimWire, batcher, ipc);
        using var cont0 = fixture ? null : new AutoStoneGpuClient(V7Required(options, "cont_model0"), slimWire, batcher, ipc);
        using var cont1 = fixture || !options.ContainsKey("cont_model1") ? null :
            new AutoStoneGpuClient(V7Required(options, "cont_model1"), slimWire, batcher, ipc);
        IAutoStoneEvaluator mock = fixture ? new SrbMockEvaluator() : null;
        var cfg = FairParameters(options, run, proposer ?? mock, cont0 ?? mock, cont1 ?? cont0 ?? mock);
        var profile = cfg.Search.ProfilePhases ? new RolloutProfile() : null;
        int written = 0, skippedFairView = 0, errors = 0;
        using var shard = cfg.Search.ShardFormat == "bin"
            ? new AutoShard(path, 2, options, cfg.Search, proposer, cont0, cont1) : null;
        using var output = shard == null ? V7Output(path) : null;
        var rows = new List<FairLabel>[run.Games];
        bool fastPath = SrbFlag(options, "fasterstone_fastpath", false);
        if (batcher != null) batcher.Run(run.Games, PlayGame, Publish, checked(cfg.Worlds * cfg.MaxCandidates));
        else for (int start = 0; start < run.Games; start += run.Workers)
        {
            int end = start + Math.Min(run.Workers, run.Games - start);
            Parallel.For(start, end, PlayGame);
            for (int i = start; i < end; i++) Publish(i);
        }

        void PlayGame(int i)
        {
            using var pathMode = new FastPathScope(fastPath);
            int seed = run.Seeds.At(i / 2), actor = i % 2 + 1;
            rows[i] = [];
            if (seat != 0 && seat != actor) return;
            try
            {
                using var timing = profile?.StartGame();
                var (own, enemy) = run.DeckPair(seed);
                foreach (var (game, trace, step) in FairBoundaries(cfg, own, enemy, seed, actor, minTurn, stepIndex))
                {
                    try
                    {
                        // Only publish a root once every candidate finished every paired world.
                        var root = FairObservation.Project(game, trace, own, seed, actor, step);
                        var label = LabelFairRoot(root, cfg, mode, batcher, profile);
                        if (label == null) continue;
                        rows[i].Add(label);
                        if (cfg.Search.SampleTurn == "random" || rows[i].Count == perGame) break;
                    }
                    catch (Exception error) when (error is not OutOfMemoryException)
                    {
                        Report(error, step);
                    }
                }
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Report(error, null);
            }

            void Report(Exception error, int? step)
            {
                string where = $"Fair label seed {seed}, seat {actor}" + (step.HasValue ? $", step {step}" : "");
                if (FairHistory.IsPrivate(error))
                {
                    if (Interlocked.Increment(ref skippedFairView) == 1)
                        Console.Error.WriteLine($"{where}: skipped_fair_view: {FairHistory.PrivateCause(error)}");
                    return;
                }
                Interlocked.Increment(ref errors);
                Console.Error.WriteLine($"{where}: {error}");
            }
        }

        void Publish(int i)
        {
            foreach (var label in rows[i])
            {
                if (shard != null) shard.Add(label);
                else output.WriteLine(JsonSerializer.Serialize(label, FairJson));
                written++;
            }
            rows[i] = null;
        }
        if (written > 0 && errors == 0 && V5PathGuard.Hits == 0) shard?.Finish(skippedFairView);
        profile?.Report();
        Console.WriteLine(JsonSerializer.Serialize(new { label_mode = mode, roots = written, n_worlds = cfg.Worlds,
            fixture, skipped_fair_view = skippedFairView, errors, v5_hits = V5PathGuard.Hits }));
        return written > 0 && errors == 0 && V5PathGuard.Hits == 0 ? 0 : 1;
    }

    private static Game FairAdversary(Game source, int seat, ImportedDeck replacement)
    {
        var game = source.CloneExact(history: true);
        var own = Seat(game, seat);
        var enemy = own.Opponent;
        game.Reseed(unchecked((int)game.Seed + 1531));
        Shuffle(own);
        Shuffle(enemy);
        // Replace before Swap, which would otherwise combine adjacent assemble pieces.
        int at = 0;
        foreach (var card in enemy.HandZone.ToArray())
        {
            var next = replacement.Main.Skip(at++).Concat(replacement.Main)
                .First(c => !c.ChooseOne && c.Id != card.Card.Id);
            Replace(card, next.Id);
        }
        enemy.HandZone.Swap(enemy.HandZone[0], enemy.HandZone[enemy.HandZone.Count - 1]);
        enemy.DeckCards.Clear();
        enemy.DeckCards.AddRange(replacement.Main);
        at = 0;
        foreach (var card in enemy.DeckZone.ToArray())
            Replace(card, replacement.Main[at++ % replacement.Main.Length].Id);

        // Allocate fresh secret ids without changing the public count.
        foreach (var secret in enemy.SecretZone.Where(c => c.IsSecret).ToArray())
        {
            string id = secret.Card.Id == "EX1_295" ? "EX1_287" : "EX1_295";
            secret.ActivatedTrigger?.Remove();
            enemy.SecretZone.Remove(secret);
            game.IdEntityDic[secret.Id] = new Unknown(enemy, new Dictionary<GameTag, int>
            {
                [GameTag.CONTROLLER] = enemy.PlayerId, [GameTag.ZONE] = (int)Zone.REMOVEDFROMGAME
            }, secret.Id);
            AddFairTestSecret(enemy, id);
        }
        game.PowerHistory.Full.Clear();
        game.PowerHistory.Full.AddRange(source.PowerHistory.Full);
        return game;

        void Replace(IPlayable old, string id)
        {
            old.ActivatedTrigger?.Remove();
            old.OngoingEffect?.Remove();
            ReplaceUnknown(null, game, enemy, old, id);
        }

        static void Shuffle(Controller player)
        {
            int top = player.DeckZone.TopCard.Id;
            do player.DeckZone.Shuffle(); while (player.DeckZone.TopCard.Id == top);
        }
    }

    private static void AddFairTestSecret(Controller player, string id)
    {
        var secret = Entity.FromCard(player, Cards.FromId(id), zone: player.SecretZone);
        secret.Card.Power.Trigger.Activate(secret);
    }

    private static (FairSample Sample, ImportedDeck Own, int Step) FairVerifyOpening(FairSettings cfg)
    {
        int seed = cfg.Run.First;
        var (own, enemy) = cfg.Run.DeckPair(seed);
        var opening = cfg with { Search = cfg.Search with { SampleTurn = "first" } };
        var (live, trace, step) = FairBoundaries(opening, own, enemy, seed, seat: 1, minTurn: 1).First();
        return (FairObservation.Project(live, trace, own, seed, 1, step).Sample(seed), own, step);
    }

    private static void VerifyFairProposalReplay(FairSettings cfg)
    {
        var (sample, own, step) = FairVerifyOpening(cfg);
        var game = sample.Game;
        game.CurrentPlayer.BaseMana = 2;
        var watfin = Add(game.CurrentPlayer, "JAIL_EVENT_100", Zone.HAND);
        sample.Trace.BeforeDecision(game);
        var legal = Legal(game, step);
        var play = legal.First(t => t.Source == watfin);
        var action = DescribeAutoAction(play, []);
        GumbelSearchSnapshot snapshot = null;
        var policy = new AutoStoneSeatPolicy(cfg.Proposer, cfg.Run.First, 1, own, 0, 0,
            cfg.Search with { RolloutK = 3 }, sample.Trace, 0, 4) { ObserveGumbel = s => snapshot = s };
        policy.ChooseGumbelSearch(game, [play], 0, [0], false, false, proposalRoot: sample.View);
        var root = snapshot.Moves.Single();
        var lanes = snapshot.AllRollouts.Select(r => r.Lane).ToArray();
        Require(lanes.Select(l => l.Path[1]).Distinct().Count() == 3, "Expected all three Watfin picks.");
        foreach (var lane in lanes)
        {
            var plan = FairDescribePlan(sample, new FairProposal(0, 1, 1, 1, lane), root, action, 1, cfg.Worlds);
            Require(!plan.Candidate.Stochastic && plan.Moves.SequenceEqual(lane.Path) &&
                plan.After[^1] == FairReplayKey(lane.State.FingerprintGame, 1) &&
                !JsonSerializer.Serialize(plan.Candidate, FairJson).Contains("JAIL_EVENT_100t"),
                "Watfin replay must match the fair lane without revealing the suspicious offer.");
        }

        var proposal = new FairProposal(0, 1, 1, 1, lanes[0]);
        var choice = lanes[0].Path[1];
        var pass = BotAction.From(legal.Single(t => t.PlayerTaskType == PlayerTaskType.END_TURN));
        Reject(proposal, pass);
        Reject(proposal with { Lane = null }, choice);

        // The choice entity IDs can still match when a different set of cards was offered.
        var changed = game.CloneExact(history: true);
        changed.Reseed(cfg.Run.First + 1);
        CheckPrefix(sample with { Game = changed, View = sample.View.WithSampledWorld(changed) });
        lanes[0].Path[1] = root; // Already played, so the next move is illegal.
        CheckPrefix(sample);

        void CheckPrefix(FairSample world)
        {
            var plan = FairDescribePlan(world, proposal, root, action, 1, cfg.Worlds);
            var first = FairDescribePlan(world, proposal with { Lane = null }, root, action, 1, cfg.Worlds);
            Require(plan.Moves.SequenceEqual(first.Moves) && plan.After.SequenceEqual(first.After) &&
                JsonSerializer.Serialize(plan.Candidate, FairJson) ==
                JsonSerializer.Serialize(first.Candidate with { Stochastic = true }, FairJson),
                "Divergent replay must keep only the applied prefix, its endpoint and its events.");
        }

        void Reject(FairProposal p, BotAction expected)
        {
            try { FairDescribePlan(sample, p, expected, action, 1, cfg.Worlds); }
            catch (InvalidDataException) { return; }
            throw new InvalidOperationException("Accepted an illegal or mismatched proposal root.");
        }
    }

    private static void VerifyTaughtMark(FairSettings cfg)
    {
        const string mark = "CORE_CS2_009";
        var (sample, _, step) = FairVerifyOpening(cfg);
        var player = sample.Game.CurrentPlayer;
        player.BaseMana = 10;

        // The first Treant has no target when played. Its own body cannot become the locked target.
        var first = PlayTreant(null);
        Require(player.GraveyardZone.Any(card => card.Card.Id == mark) && !first.HasTaunt &&
            first.AttackDamage == first.Card.ATK && first.Health == first.Card.Health,
            "Targetless Mark of the Wild must retire without buffing the new Treant.");
        PlayTreant(first);
        Require(first.HasTaunt && first.AttackDamage == first.Card.ATK + 2 && first.Health == first.Card.Health + 3,
            "Taught Core Mark of the Wild must give its chosen minion +2/+3 and Taunt.");

        Minion PlayTreant(Minion target)
        {
            var treant = (Minion)Add(player, "MEND_046t", Zone.HAND);
            var spell = PayloadRules.StoreCard(treant, 1, Cards.FromId(mark),
                PayloadPolicy.Copy | PayloadPolicy.Silence | PayloadPolicy.ShowOwner);
            treant[GameTag.TAG_SCRIPT_DATA_NUM_1] = spell.Id;
            sample.Trace.BeforeDecision(sample.Game);
            var legal = Legal(sample.Game, step++);
            var play = legal.OfType<PlayCardTask>().First(t => t.Source == treant && t.Target == target);
            ComboApply(sample.Game, sample.Trace, legal, play);
            return treant;
        }
    }

    public static int AutoStoneFairLabelVerify(string[] args)
    {
        using var guard = V5PathGuard.Forbid();
        var options = V7Options(args);
        options.TryAdd("first", "6880000");
        options.TryAdd("rollout_k", "4");
        int cases = SrbPositive(options, "cases", 32);
        var run = new AutoRun(options, seeds: 1);
        if (cases < 32 || run.First < 6880000 || (long)run.First + cases > 7000000)
            throw new ArgumentException("Fair label verification requires >= 32 dev cases in [6880000, 7000000).");
        var mock = new SrbMockEvaluator();
        var cfg = FairParameters(options, run, mock, mock, mock);
        VerifyTaughtMark(cfg);
        VerifyFairProposalReplay(cfg);
        int identical = 0, errors = 0, branches = 0, stochastic = 0;
        // Compare serial proposals and outcomes with a parallel run on mutated
        // hidden state. Oversubscribe the root workers to exercise parent joins.
        using var batcher = new AutoStoneAsyncBatcher(Math.Min(cases, run.Workers + 1), run.Workers, 8, 0, 1);
        batcher.Run(cases, i =>
        {
            int seed = run.First + i, seat = i % 2 + 1;
            var (own, opponent) = run.DeckPair(seed);
            try
            {
                // A short game can end before the target turn. Keep the same seed and
                // seat and check an earlier decision only when no later root qualifies.
                int targetTurn = 4 + i % 5;
                foreach (var (live, trace, step) in FairBoundaries(cfg, own, opponent, seed, seat, targetTurn)
                    .Concat(FairBoundaries(cfg, own, opponent, seed, seat, 1).TakeWhile(p => p.Game.Turn < targetTurn)))
                {
                    var game = live.CloneExact(history: true);
                    var enemy = Seat(game, 3 - seat);
                    if (enemy.HandZone.Count < 2 || enemy.DeckZone.Count < 2 || Seat(game, seat).DeckZone.Count < 2) continue;
                    if (!enemy.SecretZone.Any(c => c.IsSecret)) AddFairTestSecret(enemy, "EX1_287");
                    var root = FairObservation.Project(game, trace, own, seed, seat, step);
                    var baseline = LabelFairRoot(root, cfg, "siblings");
                    if (baseline == null) continue;
                    var changed = FairAdversary(game, seat, own);
                    var changedEnemy = Seat(changed, 3 - seat);
                    var secrets = enemy.SecretZone.Where(c => c.IsSecret).ToArray();
                    var altered = changedEnemy.SecretZone.Where(c => c.IsSecret).ToArray();
                    if (enemy.HandZone.Count != changedEnemy.HandZone.Count ||
                        enemy.DeckZone.Count != changedEnemy.DeckZone.Count || secrets.Length == 0 || secrets.Length != altered.Length ||
                        secrets.Zip(altered).Any(pair => pair.First.Id == pair.Second.Id || pair.First.Card.Id == pair.Second.Card.Id))
                        throw new InvalidOperationException("Secret/hidden id mutation failed.");
                    var adversary = FairObservation.Project(changed, trace, own, seed, seat, step);
                    Compare(baseline, LabelFairRoot(adversary, cfg, "siblings", batcher));
                    Compare(LabelFairRoot(root, cfg, "first_action"), LabelFairRoot(adversary, cfg, "first_action", batcher));
                    Interlocked.Add(ref branches, (baseline.Candidates.Length + 2) * cfg.Worlds);
                    Interlocked.Add(ref stochastic, baseline.Candidates.Count(c => c.Stochastic));
                    Interlocked.Increment(ref identical);
                    return;
                }
                throw new InvalidOperationException("No paired decision in fixture.");
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"Fair label seed {seed}, seat {seat}: {error}");
                Interlocked.Increment(ref errors);
            }
        }, maxContinuations: checked(cfg.Worlds * cfg.MaxCandidates));
        bool passed = identical == cases && errors == 0 && V5PathGuard.Hits == 0;
        Console.WriteLine(JsonSerializer.Serialize(new { cases, siblings_identical = identical, first_action_identical = identical,
            paired_outcomes = branches, stochastic, errors, v5_hits = V5PathGuard.Hits, passed }));
        return passed ? 0 : 1;

        static void Compare(FairLabel expected, FairLabel actual)
        {
            if (expected == null || actual == null || expected.WorldDigests.Append(expected.ProposalDigest).Distinct().Count()
                != expected.WorldSeeds.Length + 1)
                throw new InvalidOperationException("Missing label or repeated fair world.");
            // Compare complete wire bytes, including features, moves, histories and all terminal outcomes.
            if (!JsonSerializer.SerializeToUtf8Bytes(expected, FairJson).AsSpan()
                    .SequenceEqual(JsonSerializer.SerializeToUtf8Bytes(actual, FairJson)))
                throw new InvalidOperationException($"Hidden mutation changed {expected.LabelMode} at step {expected.StepIndex}.");
        }
    }

    private static SrbPosition SrbReplayRoot(SrbRootRecord root, AutoRun run)
    {
        if (root.Seat is < 1 or > 2 || root.StepIndex != root.PrefixLegalIndices.Length)
            throw new InvalidDataException($"Invalid replay prefix for {root.RootId}.");
        var (primary, opponent) = run.DeckPair(root.Seed);
        if (primary.Label != root.Primary) primary = run.Decks.Single(d => d.Label == root.Primary);
        if (opponent.Label != root.Opponent) opponent = run.Decks.Single(d => d.Label == root.Opponent);
        var game = CreateGame(primary, opponent, root.Seat, root.Seed, run.Meta);
        var trace = ComboTrace(run, root.Seed, root.Seat, primary, opponent);
        for (int step = 0; step < root.StepIndex; step++)
        {
            var legal = Legal(game, step);
            trace.BeforeDecision(game);
            ComboApply(game, trace, legal, legal[root.PrefixLegalIndices[step]]);
        }
        trace.BeforeDecision(game);
        if (game.State == State.COMPLETE || game.Turn != root.Turn || game.CurrentPlayer.PlayerId != root.Seat ||
            ComboStateKey(game, root.Seat) != root.StateKey)
            throw new InvalidDataException($"Root fingerprint mismatch for {root.RootId}.");
        return new SrbPosition(game, trace, primary, opponent);
    }

    private static SrbEndpoint SrbReplayCandidate(SrbPosition root, int seat, int stepIndex, int length,
        Func<int, List<PlayerTask>, int> choose, bool allowMultiplePasses = false, bool captureBeforeEndLog = false) =>
        SrbFollowTurn(root, seat, stepIndex, (_, _, index, legal) => choose(index, legal), length, allowMultiplePasses,
            captureBeforeEndLog);

    private static SrbEndpoint SrbFollowTurn(SrbPosition root, int seat, int stepIndex,
        Func<Game, AutoMatchTrace, int, List<PlayerTask>, int> choose, int? length = null, bool allowMultiplePasses = true,
        bool captureBeforeEndLog = false)
    {
        var game = root.Game.CloneExact(history: true);
        var trace = root.Trace.ForkReplay();
        var replyLog = trace.Log(3 - seat).CloneForSampledReply(trace.Log(seat));
        bool stochastic = false;
        var actions = new List<int>();
        Game beforeEnd = null;
        OwnDeckLedger beforeDeck = null;
        AutoEventLog beforeEndLog = null;
        while (game.State != State.COMPLETE && game.CurrentPlayer.PlayerId == seat &&
               (length == null || actions.Count < length))
        {
            int index = actions.Count;
            var legal = Legal(game, stepIndex + index);
            int selected = choose(game, trace, index, legal);
            if ((uint)selected >= (uint)legal.Count) return null;
            actions.Add(selected);
            var task = legal[selected];
            bool pass = task.PlayerTaskType == PlayerTaskType.END_TURN;
            if (pass)
            {
                beforeEnd = game.CloneExact(history: true);
                beforeDeck = trace.Ledger(seat);
                if (captureBeforeEndLog) beforeEndLog = trace.Log(seat).Clone();
            }
            // The engine snapshots suspended choices and cannot serialize an external event subscriber.
            long draws = SrbRandom(game).DrawCount;
            stochastic |= task.Controller.Choice != null;
            var evt = pass ? (AutoEventLog.PendingEvent?)null : replyLog.Before(game, task);
            ComboApply(game, trace, legal, task);
            stochastic |= SrbRandom(game).DrawCount != draws || game.Player1.Choice != null || game.Player2.Choice != null;
            if (evt != null) replyLog.After(game, evt);
            if (game.State != State.COMPLETE) trace.BeforeDecision(game);
            if (pass && !allowMultiplePasses && actions.Count != length) return null;
        }
        if (length != null && actions.Count != length) return null;
        if (game.State != State.COMPLETE && game.CurrentPlayer.PlayerId == seat) return null;
        return new SrbEndpoint(game, trace, beforeEnd, beforeDeck, replyLog, actions.ToArray(), stochastic, beforeEndLog);
    }

    [UnsafeAccessor(UnsafeAccessorKind.Method, Name = "get_Random")]
    private static extern Util.DeepCloneableRandom SrbRandom(Game game);

    private static string SrbPlanKey(SrbEndpoint endpoint, int seat) => ComboStateKey(endpoint.Game, seat) +
        (endpoint.BeforeEnd == null ? "" : ":" + ComboStateKey(endpoint.BeforeEnd, seat));

    private static SrbEndpoint SrbReplayRecorded(SrbPosition position, SrbRootRecord root, SrbCandidate candidate,
        bool captureBeforeEndLog = false)
    {
        var endpoint = SrbReplayCandidate(position, root.Seat, root.StepIndex, candidate.ActionSteps.Length,
            (index, _) => candidate.ActionSteps[index], allowMultiplePasses: true, captureBeforeEndLog);
        if (endpoint == null || SrbPlanKey(endpoint, root.Seat) != candidate.PlanKey ||
            endpoint.Stochastic != candidate.Stochastic ||
            (endpoint.Game.State == State.COMPLETE) != candidate.IsTerminal ||
            (candidate.IsTerminal && SrbOutcome(Winner(endpoint.Game), root.Seat) != candidate.TerminalOutcome))
            throw new InvalidDataException($"Candidate replay mismatch for {root.RootId}/{candidate.CandId}.");
        return endpoint;
    }

    private static FairOptions SrbFairOptions(OwnDeckLedger ledger, bool maskHand = false) =>
        new()
        {
            TrackOwnDeck = true, Observations = ledger, RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
            ShowOwnCarriedCards = true, ShowPublicCaptures = true, MaskOpponentHand = maskHand
        };

    private static FairBotState SrbFair(Game game, int seat, int seed, OwnDeckLedger ledger) =>
        FairBotState.Create(game, seat, seed, DeckStyle.Control, SrbFairOptions(ledger));

    private static (Game Game, AutoMatchTrace Trace) SrbTruncatedFairWorld(SrbEndpoint endpoint, ImportedDeck ownDeck,
        int seat, int seed, BrainOptions brain)
    {
        // A pass can open an opponent choice whose real offers are removed by the fair projection.
        bool replayPass = Seat(endpoint.Game, 3 - seat).Choice != null && endpoint.BeforeEndLog != null;
        var view = replayPass ? SrbFair(endpoint.BeforeEnd, seat, seed, endpoint.BeforeDeck)
            : SrbFair(endpoint.Game, seat, seed, endpoint.Trace.Ledger(seat));
        var game = TruncatedFairWorld(view, ownDeck, seat, seed);
        var trace = AutoMatchTrace.ForTruncatedRollout(game, seed, seat,
            replayPass ? endpoint.BeforeEndLog : endpoint.Trace.Log(seat), endpoint.ReplyLog, brain);
        if (replayPass)
        {
            var legal = Legal(game, 0);
            ComboApply(game, trace, legal, legal.Single(task => task.PlayerTaskType == PlayerTaskType.END_TURN));
        }
        return (game, trace);
    }

    private static double SrbValue(IAutoStoneEvaluator model, Game game, AutoMatchTrace trace, int seat)
    {
        if (game.State == State.COMPLETE) return 1_000_000 * (2 * SrbOutcome(Winner(game), seat) - 1);
        var (sample, history) = SrbEncode(game, trace, seat);
        return model.EvaluateValues([sample], [history])[0];
    }

    private static (AutoState State, AutoEvent[] History) SrbEncode(Game game, AutoMatchTrace trace, int seat)
    {
        var ctrl = Seat(game, seat);
        var facts = trace.Facts(game, ctrl);
        var played = AutoPublicPlays(game, ctrl);
        var log = trace.Log(seat);
        var sample = EncodeAutoState(game, ctrl, facts, played, trace.Temporal(game, ctrl, facts, played),
            log.TurnStep, out _);
        return (sample, log.Recent());
    }

    private sealed class SrbRootQuota(int target, int maxPerGame)
    {
        private static readonly string[] Buckets = ["1-5", "6-9", "10+"];
        private readonly Dictionary<string, int> quotas = Buckets
            .Select((name, i) => (name, count: target / 3 + (i < target % 3 ? 1 : 0)))
            .ToDictionary(x => x.name, x => x.count);
        private readonly List<SrbRootRecord> pool = [];
        private readonly Dictionary<(int, string, string), int> perGame = [];
        private readonly Dictionary<string, int> perDeck = [];

        public List<SrbRootRecord> Selected { get; } = [];

        public void AddBatch(IEnumerable<SrbRootRecord> roots)
        {
            pool.AddRange(roots);
            foreach (string bucket in Buckets)
                while (quotas[bucket] > 0 && TakeRoot(bucket)) quotas[bucket]--;
        }

        public void FillRemaining()
        {
            while (Selected.Count < target && TakeRoot(null)) { }
        }

        private bool TakeRoot(string bucket)
        {
            var best = pool.Where(r => (bucket == null || r.TurnBucket == bucket) &&
                    perGame.GetValueOrDefault(GameKey(r)) < maxPerGame)
                .OrderBy(r => perDeck.GetValueOrDefault(r.Primary)).FirstOrDefault();
            if (best == null) return false;
            pool.Remove(best);
            Selected.Add(best);
            var gameKey = GameKey(best);
            perGame[gameKey] = perGame.GetValueOrDefault(gameKey) + 1;
            string deck = best.Primary;
            perDeck[deck] = perDeck.GetValueOrDefault(deck) + 1;
            return true;
        }

        private static (int, string, string) GameKey(SrbRootRecord root) =>
            root.Seat == 1 ? (root.Seed, root.Primary, root.Opponent) : (root.Seed, root.Opponent, root.Primary);
    }

    public static int AutoStoneSrbSample(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("first", "6910000");
        options.TryAdd("workers", "16");
        options.TryAdd("rollout_k", "16");
        options.TryAdd("q_agg", "world2max");
        options.TryAdd("plan_reuse", "1");
        var run = new AutoRun(options, seeds: 300);
        var (shard, shards) = SrbShard(options);
        int target = SrbPositive(options, "target_roots", 300), maxPerGame = SrbPositive(options, "max_per_game", 3);
        int maxCandidates = V7Int(options, "max_candidates", 8);
        if (maxCandidates is < 2 or > 8) throw new ArgumentException("Expected max_candidates in 2..8.");
        string oppMode = options.GetValueOrDefault("opp_mode", "self");
        if (oppMode is not ("self" or "v5")) throw new ArgumentException("Expected opp_mode=self or v5.");
        bool scoreS5 = SrbFlag(options, "score_s5", true);
        var search = AutoSearch(options);
        if (search.SearchMode != "gumbel" || search.RolloutK <= 1)
            throw new ArgumentException("SRB sampling requires Gumbel search with rollout_k > 1.");
        var v63 = AutoV63Context.Create(search, run.Brain);
        var v5 = oppMode == "v5" ? AutoOpponentSettings(options, run.Brain, v5: true) : null;
        bool fixture = SrbFlag(options, "fixture", false);
        using var client = fixture ? null : new AutoStoneGpuClient(V7Required(options, "model"));
        IAutoStoneEvaluator model = fixture ? new SrbMockEvaluator() : client;
        var pairs = Enumerable.Range(0, run.Games).Where(i => (i / 2) % shards == shard).ToArray();
        string path = V7Required(options, "out");
        var quota = new SrbRootQuota(target, maxPerGame);
        var selected = quota.Selected;
        int errors = 0, games = 0;
        for (int start = 0; start < pairs.Length && selected.Count < target; start += run.Workers)
        {
            int count = Math.Min(run.Workers, pairs.Length - start);
            var results = new List<SrbRootRecord>[count];
            Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, i =>
            {
                int pair = pairs[start + i];
                try { results[i] = SampleGame(run.Seeds.At(pair / 2), pair % 2 + 1); }
                catch (Exception error) when (error is not OutOfMemoryException)
                {
                    Console.Error.WriteLine($"SRB sample game {pair}: {error.GetType().Name}: {error.Message}");
                    Interlocked.Increment(ref errors);
                }
            });
            games += count;
            quota.AddBatch(results.OfType<List<SrbRootRecord>>().SelectMany(roots => roots));
        }
        quota.FillRemaining();
        using (var output = V7Output(path))
            foreach (var root in selected) AutoWrite(output, root);
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            roots = selected.Count, target, games, errors, first = run.First, seeds = run.Games / 2,
            buckets = selected.GroupBy(r => r.TurnBucket).ToDictionary(g => g.Key, g => g.Count())
        }));
        return errors == 0 && selected.Count > 0 ? 0 : 1;

        List<SrbRootRecord> SampleGame(int seed, int primarySeat)
        {
            var (primary, opponent) = run.DeckPair(seed);
            var game = CreateGame(primary, opponent, primarySeat, seed, run.Meta);
            var trace = ComboTrace(run, seed, primarySeat, primary, opponent);
            ImportedDeck[] decks = [null, primarySeat == 1 ? primary : opponent, primarySeat == 2 ? primary : opponent];
            AutoStoneSeatPolicy Policy(int seat, AutoSearchOptions settings, AutoMatchTrace history, AutoV63Context ctx) =>
                new(model, seed, seat, decks[seat], 0, 0, settings, history, 0, 4, ctx);
            var s5 = search with { ReplyMode = "neural", ReplyWorlds = 2, ReplyBlend = 1.0 };
            var roots = new List<SrbRootRecord>();
            var prefix = new List<int>();
            var random = new Random(Salt(seed, primarySeat, 19));
            int lastTurn = -1;
            if (v5 != null)
            {
                var own = Policy(primarySeat, search, trace, v63);
                SrbPlayMatch(run, game, trace, seed, decks[1], decks[2],
                    primarySeat == 1 ? null : v5, primarySeat == 2 ? null : v5, primarySeat,
                    Choose, ApplyMove, stopAtBoundary: fixture ? live => live.Turn > 12 : null);

                PlayerTask Choose(Game live, int seat, List<PlayerTask> legal)
                {
                    bool first = live.Step != Step.BEGIN_MULLIGAN && live.Turn != lastTurn;
                    if (live.Step != Step.BEGIN_MULLIGAN) lastTurn = live.Turn;
                    if (!first || seat != primarySeat || seat != live.CurrentPlayer.PlayerId || legal.Count < 2)
                        return own.Choose(live, legal, false);
                    var plans = new List<AutoTurnCandidate>();
                    var task = own.Choose(live, legal, false, plans.Add);
                    RecordRoot(live, seat, prefix.Count, plans);
                    return task;
                }

                void ApplyMove(Game live, List<PlayerTask> legal, PlayerTask task)
                {
                    int index = legal.IndexOf(task);
                    if (index < 0) throw new InvalidDataException("Selected task is not in the legal move list.");
                    prefix.Add(index);
                    ComboApply(live, trace, legal, task);
                }
            }
            else
            {
                AutoStoneSeatPolicy[] policies = [null, Policy(1, search, trace, v63), Policy(2, search, trace, v63)];
                for (int step = 0; game.State != State.COMPLETE && (!fixture || game.Turn <= 12); step++)
                {
                    var legal = Legal(game, step);
                    trace.BeforeDecision(game);
                    int seat = legal[0].Controller.PlayerId;
                    bool first = game.Step != Step.BEGIN_MULLIGAN && game.Turn != lastTurn;
                    if (game.Step != Step.BEGIN_MULLIGAN) lastTurn = game.Turn;
                    var plans = first && seat == game.CurrentPlayer.PlayerId && legal.Count > 1
                        ? new List<AutoTurnCandidate>() : null;
                    var task = policies[seat].Choose(game, legal, false, plans == null ? null : plans.Add);
                    RecordRoot(game, seat, step, plans);
                    prefix.Add(legal.IndexOf(task));
                    ComboApply(game, trace, legal, task);
                }
            }
            return roots.GroupBy(r => r.TurnBucket)
                .SelectMany(group => group.OrderBy(_ => random.Next()).Take(maxPerGame)).ToList();

            void RecordRoot(Game live, int seat, int step, List<AutoTurnCandidate> plans)
            {
                if (plans?.Count is not >= 2) return;
                var position = new SrbPosition(live, trace, primary, opponent);
                var endpoints = new List<(AutoTurnCandidate Plan, SrbEndpoint Endpoint, string Key)>();
                var seen = new HashSet<string>(StringComparer.Ordinal);
                foreach (var plan in plans.OrderByDescending(p => p.Q))
                {
                    var endpoint = SrbReplayCandidate(position, seat, step, plan.Path.Length, (index, tasks) =>
                        tasks.FindIndex(t => BotAction.From(t).Equals(plan.Path[index])));
                    if (endpoint == null) continue;
                    string key = SrbPlanKey(endpoint, seat);
                    if (seen.Add(key)) endpoints.Add((plan, endpoint, key));
                }
                if (endpoints.Count < 2) return;
                var picked = maxCandidates <= 6 ? endpoints.Take(maxCandidates) :
                    endpoints.Take(6).Concat(endpoints.Skip(6).OrderBy(_ => random.Next()).Take(maxCandidates - 6));
                var candidates = picked.Take(fixture ? 2 : maxCandidates).Select((candidate, id) =>
                {
                    var (plan, endpoint, key) = candidate;
                    bool terminal = endpoint.Game.State == State.COMPLETE;
                    double value = SrbValue(model, endpoint.Game, endpoint.Trace, seat);
                    double? reply = scoreS5 ? Policy(seat, s5, endpoint.Trace, null)
                        .SrbNeuralReply(endpoint, value, Salt(seed, seat, live.Turn)) : null;
                    return new SrbCandidate(id, key, endpoint.Actions, endpoint.Stochastic, terminal,
                        terminal ? SrbOutcome(Winner(endpoint.Game), seat) : null, plan.Visits, value, plan.Q, reply);
                }).ToArray();
                var root = new SrbRootRecord($"{seed}:{primarySeat}:{step}", seed, seat, live.Turn,
                    SrbBucket(live.Turn), step, decks[seat].Label, decks[3 - seat].Label,
                    ComboStateKey(live, seat), prefix.ToArray(), candidates);
                var replay = SrbReplayRoot(root, run);
                foreach (var candidate in root.Candidates) SrbReplayRecorded(replay, root, candidate);
                roots.Add(root);
            }
        }
    }

    public static int AutoStoneSrbDisagree(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("first", "6920000");
        options.TryAdd("workers", "16");
        options.TryAdd("rollout_k", "16");
        options.TryAdd("q_agg", "world2max");
        options.TryAdd("plan_reuse", "1");
        options.TryAdd("search_mode", "gumbel");
        options.TryAdd("gumbel_m", "8");
        options.TryAdd("lethal_k", "64");
        var run = new AutoRun(options, seeds: 400);
        int seeds = run.Games / 2;
        var (shard, shards) = SrbShard(options);
        int target = SrbPositive(options, "target_roots", 250);
        string pickMode = options.GetValueOrDefault("pick_mode", "first");
        if (pickMode is not ("first" or "stratified")) throw new ArgumentException("Expected pick_mode=first or stratified.");
        bool stratified = pickMode == "stratified";
        var quota = stratified ? new SrbRootQuota(target, SrbPositive(options, "max_per_game", 1)) : null;
        int maxCandidates = V7Int(options, "max_candidates", 2);
        if (maxCandidates is < 2 or > 8) throw new ArgumentException("Expected max_candidates in 2..8.");
        string path = V7Required(options, "out");
        bool scoreS5 = SrbFlag(options, "score_s5", true);
        bool detOnly = SrbFlag(options, "det_only", false);
        bool fixture = SrbFlag(options, "fixture", false);
        string oppMode = options.GetValueOrDefault("opp_mode", fixture ? "self" : "v5");
        if (oppMode is not ("self" or "v5")) throw new ArgumentException("Expected opp_mode=self or v5.");

        var searchA = AutoSearch(options);
        var overrides = options.Where(option => option.Key.StartsWith("b_", StringComparison.OrdinalIgnoreCase)).ToArray();
        var optionsB = new Dictionary<string, string>(options, options.Comparer);
        if (overrides.Length == 0) optionsB["eot_eval"] = "v63_static";
        foreach (var option in overrides)
            optionsB[option.Key[2..]] = option.Value;
        var searchB = AutoSearch(optionsB);
        var v63A = AutoV63Context.Create(searchA, run.Brain);
        var v63B = AutoV63Context.Create(searchB, run.Brain);
        var selfSearch = searchA with { EotEval = "neural", ReplyMode = "neural" };
        var v5 = oppMode == "v5" ? AutoOpponentSettings(options, run.Brain, v5: true) : null;
        var s5 = searchA with { ReplyMode = "neural", ReplyWorlds = 2, ReplyBlend = 1.0 };
        using var client = fixture ? null : new AutoStoneGpuClient(V7Required(options, "model"));
        IAutoStoneEvaluator model = fixture ? new SrbMockEvaluator() : client;
        var indices = Enumerable.Range(0, seeds).Where(i => i % shards == shard).ToArray();
        int games = 0, noDivergence = 0, errors = 0, written = 0, detBoth = 0;
        using var output = V7Output(path);
        while (games < indices.Length && (quota?.Selected.Count ?? written) < target)
        {
            int count = Math.Min(run.Workers, indices.Length - games);
            if (!stratified) count = Math.Min(count, target - written);
            var results = new List<SrbRootRecord>[count];
            Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, i =>
            {
                int idx = indices[games + i];
                int seed = run.Seeds.At(idx);
                try
                {
                    results[i] = CompareGame(seed, idx % 2 + 1);
                    if (results[i].Count == 0) Interlocked.Increment(ref noDivergence);
                }
                catch (Exception error) when (error is not OutOfMemoryException)
                {
                    Console.Error.WriteLine($"SRB disagree seed {seed}: {error.GetType().Name}: {error.Message}");
                    Interlocked.Increment(ref errors);
                }
            });
            games += count;
            var roots = results.OfType<List<SrbRootRecord>>().SelectMany(roots => roots);
            if (stratified) quota.AddBatch(roots);
            else WriteRoots(roots);
        }
        if (stratified)
        {
            quota.FillRemaining();
            WriteRoots(quota.Selected);
        }
        var summary = new
        {
            roots = written, target, games, no_divergence = noDivergence, errors, det_both = detBoth, first = run.First, seeds,
            buckets = quota?.Selected.GroupBy(r => r.TurnBucket).ToDictionary(g => g.Key, g => g.Count())
        };
        Console.WriteLine(JsonSerializer.Serialize(summary, AutoJson));
        return errors == 0 && written > 0 ? 0 : 1;

        void WriteRoots(IEnumerable<SrbRootRecord> roots)
        {
            foreach (var root in roots)
            {
                AutoWrite(output, root);
                written++;
                if (root.Candidates.All(c => !c.Stochastic)) detBoth++;
            }
        }

        List<SrbRootRecord> CompareGame(int seed, int seat)
        {
            var (primary, opponent) = run.DeckPair(seed);
            var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
            var game = CreateGame(primary, opponent, seat, seed, run.Meta);
            var trace = ComboTrace(run, seed, seat, primary, opponent);
            var own = new AutoStoneSeatPolicy(model, seed, seat, primary, 0, 0, searchA, trace, 0, 4, v63A);
            var other = v5 != null ? null :
                new AutoStoneSeatPolicy(model, seed, 3 - seat, opponent, 0, 0, selfSearch, trace, 0, 4);
            var prefix = new List<int>();
            var pending = new Queue<int>();
            int checkedTurn = -1;
            var roots = new List<SrbRootRecord>();
            SrbPlayMatch(run, game, trace, seed, deck1, deck2, seat == 1 ? null : v5, seat == 2 ? null : v5,
                seat, Choose, ApplyMove, CheckTurn);
            return roots;

            PlayerTask Choose(Game live, int actor, List<PlayerTask> legal) =>
                actor != seat ? other.Choose(live, legal, false) :
                pending.TryDequeue(out int index) ? legal[index] : own.Choose(live, legal, false);

            void ApplyMove(Game live, List<PlayerTask> legal, PlayerTask task)
            {
                int index = legal.IndexOf(task);
                if (index < 0) throw new InvalidDataException("Selected task is not in the legal move list.");
                prefix.Add(index);
                ComboApply(live, trace, legal, task);
            }

            bool CheckTurn(Game live, List<PlayerTask> legal)
            {
                if (live.Step == Step.BEGIN_MULLIGAN || pending.Count > 0 || checkedTurn == live.Turn ||
                    legal[0].Controller.PlayerId != seat || live.CurrentPlayer.PlayerId != seat)
                    return false;
                checkedTurn = live.Turn;
                if (legal.Count < 2) return false;
                int step = prefix.Count;
                var position = new SrbPosition(live, trace, primary, opponent);
                var plansA = maxCandidates > 2 ? new List<AutoTurnCandidate>() : null;
                var plansB = maxCandidates > 2 ? new List<AutoTurnCandidate>() : null;
                var (epA, valueA, visitsA) = Follow(searchA, v63A, plansA);
                var (epB, valueB, visitsB) = Follow(searchB, v63B, plansB);
                string keyA = SrbPlanKey(epA, seat), keyB = SrbPlanKey(epB, seat);
                if (keyA == keyB || (detOnly && (epA.Stochastic || epB.Stochastic)))
                {
                    foreach (int action in epA.Actions) pending.Enqueue(action);
                    return false;
                }

                SrbCandidate[] candidates = [Candidate(0, epA, keyA, valueA, visitsA), Candidate(1, epB, keyB, valueB, visitsB)];
                if (maxCandidates > 2)
                {
                    var expanded = candidates.ToList();
                    var seen = new HashSet<string>(StringComparer.Ordinal) { keyA, keyB };
                    foreach (var plan in plansA.OrderByDescending(p => p.Q).Concat(plansB.OrderByDescending(p => p.Q)))
                    {
                        var endpoint = SrbReplayCandidate(position, seat, step, plan.Path.Length, (index, tasks) =>
                            tasks.FindIndex(t => BotAction.From(t).Equals(plan.Path[index])));
                        if (endpoint == null || (detOnly && endpoint.Stochastic)) continue;
                        string key = SrbPlanKey(endpoint, seat);
                        if (!seen.Add(key)) continue;
                        expanded.Add(Candidate(expanded.Count, endpoint, key, plan.Q, plan.Visits));
                        if (expanded.Count == maxCandidates) break;
                    }
                    candidates = expanded.ToArray();
                }
                var root = new SrbRootRecord($"{seed}:{seat}:{step}", seed, seat, live.Turn, SrbBucket(live.Turn), step,
                    primary.Label, opponent.Label, ComboStateKey(live, seat), prefix.ToArray(),
                    candidates);
                var replay = SrbReplayRoot(root, run);
                foreach (var candidate in root.Candidates) SrbReplayRecorded(replay, root, candidate);
                roots.Add(root);
                if (!stratified) return true;
                foreach (int action in epA.Actions) pending.Enqueue(action);
                return false;

                (SrbEndpoint Endpoint, double? Value, int Visits) Follow(
                    AutoSearchOptions search, AutoV63Context v63, List<AutoTurnCandidate> plans)
                {
                    AutoStoneSeatPolicy policy = null;
                    double? value = null;
                    int visits = 0;
                    var endpoint = SrbFollowTurn(position, seat, step, (sim, history, index, tasks) =>
                    {
                        policy ??= new AutoStoneSeatPolicy(model, seed, seat, primary, 0, 0, search, history, 0, 4, v63);
                        return tasks.IndexOf(policy.Choose(sim, tasks, false,
                            collect: index == 0 && plans != null ? plans.Add : null,
                            observeSelection: index == 0 ? (q, n) => { value = q; visits = n; } : null));
                    });
                    if (endpoint == null) throw new InvalidDataException("Could not follow policy through end of turn.");
                    return (endpoint, value, visits);
                }

                SrbCandidate Candidate(int id, SrbEndpoint endpoint, string key, double? q, int visits)
                {
                    bool terminal = endpoint.Game.State == State.COMPLETE;
                    double value = SrbValue(model, endpoint.Game, endpoint.Trace, seat);
                    double? reply = scoreS5
                        ? new AutoStoneSeatPolicy(model, seed, seat, primary, 0, 0, s5, endpoint.Trace, 0, 4)
                            .SrbNeuralReply(endpoint, value, Salt(seed, seat, live.Turn))
                        : null;
                    return new SrbCandidate(id, key, endpoint.Actions, endpoint.Stochastic, terminal,
                        terminal ? SrbOutcome(Winner(endpoint.Game), seat) : null, visits, value, q ?? value, reply);
                }
            }
        }
    }

    private static void SrbPlayMatch(AutoRun run, Game game, AutoMatchTrace trace, int seed,
        ImportedDeck deck1, ImportedDeck deck2, MetaPlaySettings p1, MetaPlaySettings p2, int externalSeat,
        Func<Game, int, List<PlayerTask>, PlayerTask> choose, Action<Game, List<PlayerTask>, PlayerTask> apply,
        Func<Game, List<PlayerTask>, bool> stop = null, Func<Game, bool> stopAtBoundary = null,
        bool allowSearchFallback = false) =>
        SrbPlayMatch(run.Meta, run.Brain, game, trace, seed, deck1, deck2, p1, p2, externalSeat, choose, apply,
            stop, stopAtBoundary, allowSearchFallback);

    private static void SrbPlayMatch(ExperimentMeta meta, BrainOptions brain, Game game, AutoMatchTrace trace, int seed,
        ImportedDeck deck1, ImportedDeck deck2, MetaPlaySettings p1, MetaPlaySettings p2, int externalSeat,
        Func<Game, int, List<PlayerTask>, PlayerTask> choose, Action<Game, List<PlayerTask>, PlayerTask> apply,
        Func<Game, List<PlayerTask>, bool> stop = null, Func<Game, bool> stopAtBoundary = null,
        bool allowSearchFallback = false)
    {
        if (game.State == State.COMPLETE) return;
        if (p1 != null || p2 != null)
        {
            MetaPlayMatch(deck1, deck2, seed, meta, p1, p2, 0, 0, false, false, brain,
                choose, externalSeat, beforeDecision: trace.BeforeDecision, allowSearchFallback: allowSearchFallback,
                initialGame: game, applyTask: apply, stopBeforeDecision: stopAtBoundary == null ? stop :
                    (live, legal) => stopAtBoundary(live) || stop?.Invoke(live, legal) == true);
            return;
        }
        for (int step = 0; game.State != State.COMPLETE; step++)
        {
            if (stopAtBoundary?.Invoke(game) == true)
            {
                trace.BeforeDecision(game);
                break;
            }
            var legal = Legal(game, step);
            trace.BeforeDecision(game);
            if (stop?.Invoke(game, legal) == true) break;
            apply(game, legal, choose(game, legal[0].Controller.PlayerId, legal));
        }
    }

    private static int SrbProcess(Dictionary<string, string> options, AutoRun run, Func<SrbRootRecord, object> process,
        int limit = int.MaxValue, Func<SrbRootRecord, bool> include = null)
    {
        var (shard, shards) = SrbShard(options);
        string input = Path.GetFullPath(V7Required(options, "in")), path = Path.GetFullPath(V7Required(options, "out"));
        if (string.Equals(input, path, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("SRB input and output must be separate files.");
        var rows = File.ReadLines(input).Where(line => !string.IsNullOrWhiteSpace(line));
        var roots = include == null
            ? rows.Where((_, i) => i % shards == shard).Take(limit).Select(ReadRoot).ToArray()
            : rows.Select((line, index) => (Root: ReadRoot(line), Index: index))
                .Where(row => include(row.Root)).Take(limit).Where(row => row.Index % shards == shard)
                .Select(row => row.Root).ToArray();
        foreach (var root in roots) ValidateDevSeedRange(root.Seed, 1, options);
        var output = new object[roots.Length];
        var timer = Stopwatch.StartNew();
        int errors = 0;
        Parallel.For(0, roots.Length, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, i =>
        {
            try { output[i] = process(roots[i]); }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"SRB root {roots[i].RootId}: {error.GetType().Name}: {error.Message}");
                Interlocked.Increment(ref errors);
            }
        });
        using (var writer = V7Output(path))
            foreach (var row in output.OfType<object>()) AutoWrite(writer, row);
        Console.WriteLine(JsonSerializer.Serialize(new { roots = roots.Length, errors, seconds = timer.Elapsed.TotalSeconds }));
        return errors == 0 ? 0 : 1;

        static SrbRootRecord ReadRoot(string line) => JsonSerializer.Deserialize<SrbRootRecord>(line, AutoJson)
            ?? throw new InvalidDataException("Expected an SRB root record.");
    }

    private static (Game Game, AutoMatchTrace Trace, ImportedDeck Deck1, ImportedDeck Deck2) SrbRolloutWorld(
        SrbEndpoint endpoint, SrbPosition position, int seat, int seed, BrainOptions brain, bool fairWorld)
    {
        Game game;
        AutoMatchTrace trace;
        ImportedDeck opponent;
        if (fairWorld)
        {
            (game, trace) = SrbTruncatedFairWorld(endpoint, position.Primary, seat, seed, brain);
            // GoldenPilot needs a deck profile. Build it only from the sampled world.
            opponent = SampledRolloutDeck(game, 3 - seat);
        }
        else
        {
            game = endpoint.Game.CloneExact(history: true);
            game.Reseed(seed);
            trace = endpoint.Trace.ForkReplay();
            opponent = position.Opponent;
        }
        return seat == 1 ? (game, trace, position.Primary, opponent) : (game, trace, opponent, position.Primary);
    }

    private sealed class SrbFairDecision
    {
        public BotAction Applied;
        public HashSet<BotAction> Blocked;
        public bool HasAlternative;
    }

    private static (double Outcome, int Turns, int Steps, bool Terminal, Game End) SrbPlayFullRollout(AutoRun run, Game game,
        AutoMatchTrace trace, int seed, int seat, ImportedDeck deck1, ImportedDeck deck2, MetaPlaySettings p1,
        MetaPlaySettings p2, IAutoStoneEvaluator model, AutoSearchOptions search, AutoV63Context v63, bool fairWorld,
        IAutoStoneEvaluator secondModel = null)
    {
        var checkpoint = fairWorld ? game.CloneExact(history: true) : null;
        var checkpointTrace = fairWorld ? trace.ForkReplay() : null;
        var decisions = fairWorld ? new List<SrbFairDecision>() : null;
        HashSet<int> unavailablePlays = null;
        int actingSeat = 0;
        int externalSeat = (p1 == null) == (p2 == null) ? 0 : p1 == null ? 1 : 2;
        bool allowSearchFallback = fairWorld && (p1?.UniEns != null || p2?.UniEns != null) &&
            p1?.MetaEns == null && p1?.TfEns == null && p2?.MetaEns == null && p2?.TfEns == null;

        for (int retries = 0; ; retries++)
        {
            AutoStoneSeatPolicy Policy(int actor, ImportedDeck deck) =>
                new(actor == 2 ? secondModel ?? model : model, seed, actor, deck, search.RolloutTemp, 0, search, trace,
                    0, 4, v63, sampledHand: secondModel != null && actor != seat);

            AutoStoneSeatPolicy[] policies = [null, p1 == null ? Policy(1, deck1) : null, p2 == null ? Policy(2, deck2) : null];
            int steps = 0;
            try
            {
                SrbPlayMatch(run, game, trace, seed, deck1, deck2, p1, p2, externalSeat,
                    (live, actor, legal) =>
                    {
                        actingSeat = actor;
                        if (unavailablePlays != null && actor != seat &&
                            (steps == decisions.Count || decisions[steps].Applied == null))
                            legal.RemoveAll(move => move.PlayerTaskType == PlayerTaskType.PLAY_CARD &&
                                unavailablePlays.Contains(BotAction.TaskSource(move)));
                        return policies[actor].Choose(live, legal, false);
                    },
                    (live, legal, task) =>
                    {
                        if (decisions != null)
                        {
                            if (steps == decisions.Count) decisions.Add(new SrbFairDecision());
                            var decision = decisions[steps];
                            if (decision.Applied != null) task = decision.Applied.Resolve(legal);
                            else
                            {
                                var available = legal;
                                if (decision.Blocked != null)
                                {
                                    available = legal.Where(move => !decision.Blocked.Contains(BotAction.From(move))).ToList();
                                    if (decision.Blocked.Contains(BotAction.From(task)))
                                        task = secondModel != null
                                            ? policies[task.Controller.PlayerId].Choose(live, available, false)
                                            : available.FirstOrDefault(move => move.PlayerTaskType == PlayerTaskType.END_TURN)
                                                ?? SrbFastMove(live, available);
                                }
                                decision.Applied = BotAction.From(task);
                                decision.HasAlternative = available.Count > 1;
                            }
                        }
                        ComboApply(live, trace, legal, task);
                        steps++;
                    }, allowSearchFallback: allowSearchFallback);
                return (SrbOutcome(Winner(game), seat), game.Turn, steps, game.State == State.COMPLETE, game);
            }
            catch (Exception error) when (fairWorld && FairHistory.IsPrivate(error))
            {
                // A failed action may have mutated the game. Replay from the sampled checkpoint
                // and change the latest decision with an untried option, including choice openers.
                int backtrack = Math.Min(steps, decisions.Count - 1);
                while (backtrack >= 0 && !decisions[backtrack].HasAlternative) backtrack--;
                if (backtrack < 0 || retries >= 32) throw;
                var decision = decisions[backtrack];
                // The sampled opponent never acquires private pre-root residence history.
                // Retrying other targets, positions or turns for that entity cannot recover it.
                if (secondModel != null && actingSeat != seat && backtrack == steps &&
                    decision.Applied is { Type: PlayerTaskType.PLAY_CARD, Source: > 0 } play &&
                    FairHistory.PrivateCause(error).StartsWith("Private historical residence", StringComparison.Ordinal))
                    (unavailablePlays ??= []).Add(play.Source);
                (decision.Blocked ??= []).Add(decision.Applied);
                decision.Applied = null;
                decisions.RemoveRange(backtrack + 1, decisions.Count - backtrack - 1);
                game = checkpoint.CloneExact(history: true);
                trace = checkpointTrace.ForkReplay();
            }
        }
    }

    public static int AutoStoneSrbRollout(string[] args)
    {
        var options = V7Options(args);
        bool fastPath = SrbFlag(options, "fasterstone_fastpath", false);
        if (fastPath) options["allow_locked_test_seeds"] = "0";
        options.TryAdd("workers", "16");
        options.TryAdd("rollout_temp", "1");
        var run = new AutoRun(options, seeds: 1);
        int n = SrbPositive(options, "n_rollouts", 32);
        int rStart = V7Int(options, "r_start", 0);
        if (rStart < 0) throw new ArgumentException("Expected r_start >= 0.");
        if ((long)rStart + n - 1 > int.MaxValue)
            throw new ArgumentException("r_start and n_rollouts exceed the maximum rollout index.");
        int maxCandidates = SrbPositive(options, "max_candidates", 8);
        int limit = SrbPositive(options, "limit", int.MaxValue);
        int truncPlies = V7Int(options, "trunc_plies", 0);
        if (truncPlies < 0) throw new ArgumentException("Expected trunc_plies >= 0.");
        bool truncated = truncPlies > 0;
        bool fairWorld = SrbFlag(options, "trunc_fair_world", truncated);
        string truncEval = options.GetValueOrDefault("trunc_eval", "v");
        if (truncated && truncEval is not ("v" or "v_logit" or "v63_static"))
            throw new ArgumentException("Expected trunc_eval=v, v_logit, or v63_static.");
        int maxRolloutErrors = V7Int(options, "max_rollout_errors", 5);
        if (maxRolloutErrors < 0) throw new ArgumentException("Expected max_rollout_errors >= 0.");
        string ownMode = options.GetValueOrDefault("rollout_own", "neural").ToLowerInvariant();
        string oppMode = options.GetValueOrDefault("rollout_opp", "self").ToLowerInvariant();
        if (ownMode is not ("neural" or "v5" or "v63fast"))
            throw new ArgumentException("Expected rollout_own=neural, v5, or v63fast.");
        if (oppMode is not ("self" or "v5" or "v63fast" or "v5fast"))
            throw new ArgumentException("Expected rollout_opp=self, v5, v63fast, or v5fast.");
        string truncOppBudget = ReadTruncOppBudget(options);
        bool ownV5 = ownMode == "v5";
        bool ownV63 = ownMode == "v63fast";
        bool oppSelf = oppMode == "self";
        bool usesV5 = ownV5 || oppMode is "v5" or "v5fast";
        if (fastPath && usesV5) throw new ArgumentException("Fast sampling requires a v5-free policy.");
        bool useNeural = ownMode == "neural" || (oppSelf && !ownV63);
        using var v5Guard = usesV5 ? null : V5PathGuard.Forbid();
        long v5HitsBefore = V5PathGuard.Hits;
        var search = useNeural ? AutoSearch(options) : default;
        var v63 = useNeural ? AutoV63Context.Create(search, run.Brain) : null;
        var staticSearch = truncated && truncEval == "v63_static"
            ? AutoSearch(options) with { EotEval = "v63_static" } : default;
        var staticV63 = truncated && truncEval == "v63_static" ? AutoV63Context.Create(staticSearch, run.Brain) : null;
        var v5 = ownV5 || oppMode == "v5" ? AutoOpponentSettings(options, run.Brain, v5: true) : null;
        var v63Settings = ownV63 || oppMode == "v63fast"
            ? CreateTruncOppSettings("v63fast", truncOppBudget, options, run.Brain) : null;
        var ownSettings = ownV5 ? v5 : ownV63 ? v63Settings : null;
        var oppSettings = oppMode switch
        {
            "self" => ownV63 ? v63Settings : null,
            "v5" => v5,
            "v63fast" => v63Settings,
            _ => CreateTruncOppSettings(oppMode, truncOppBudget, options, run.Brain)
        };
        if (!usesV5 && (v5 != null || ownSettings?.MetaEns != null || ownSettings?.TfEns != null ||
                        oppSettings?.MetaEns != null || oppSettings?.TfEns != null))
            throw new InvalidOperationException("A zero-v5 rollout was configured with a v5 ensemble.");
        bool fixture = SrbFlag(options, "fixture", false);
        string modelPath = options.GetValueOrDefault("model");
        string valuePath = options.GetValueOrDefault("val_model", modelPath);
        bool neuralLeaves = truncated && truncEval != "v63_static";
        using var client = fixture || !useNeural ? null : new AutoStoneGpuClient(V7Required(options, "model"));
        using var valueClient = fixture || !neuralLeaves || client != null && valuePath == modelPath
            ? null : new AutoStoneGpuClient(valuePath ?? V7Required(options, "model"));
        IAutoStoneEvaluator model = fixture ? new SrbMockEvaluator() : client;
        IAutoStoneEvaluator valueModel = valueClient ?? model;
        var rolloutSearch = truncated ? search with { ReplyMode = "none", PlanReuse = false, SiblingLog = "off", SiblingTeacher = "none" } : search;
        if (truncated && options.ContainsKey("trunc_lethal_k"))
            rolloutSearch = rolloutSearch with { LethalK = ReadTruncLethalK(options) };
        if (truncated && fairWorld && rolloutSearch.EotEval is "v63_static" or "v63_fast" or "v63_deep")
            rolloutSearch = rolloutSearch with { EotEval = "neural" };
        int rolloutErrors = 0;
        long completedRollouts = 0;
        using var process = Process.GetCurrentProcess();
        double cpuBefore = process.TotalProcessorTime.TotalSeconds;
        var wallTimer = Stopwatch.StartNew();
        int status = SrbProcess(options, run, root =>
        {
            using var pathMode = new FastPathScope(fastPath);
            var position = SrbReplayRoot(root, run);
            var p1 = root.Seat == 1 ? ownSettings : oppSettings;
            var p2 = root.Seat == 2 ? ownSettings : oppSettings;
            var timer = Stopwatch.StartNew();
            var candidates = root.Candidates.Take(maxCandidates).Select(candidate =>
                {
                    var endpoint = SrbReplayRecorded(position, root, candidate, captureBeforeEndLog: fairWorld);
                    var outcomes = new double[n];
                    var terminalWorlds = new bool[n];
                    var leaves = truncated ? new TruncatedLeaves(outcomes, truncEval) : null;
                    double failure = truncated && truncEval == "v_logit" ? -7 : -1;
                    for (int idx = 0; idx < n; idx++)
                    {
                        Interlocked.Increment(ref completedRollouts);
                        int r = rStart + idx;
                        try
                        {
                            int crnSeed = Salt(root.Seed, root.StepIndex, r);
                            if ((truncated || fairWorld) && endpoint.Game.State == State.COMPLETE)
                            {
                                if (truncated) leaves.Add(idx, endpoint.Game, endpoint.Trace, root.Seat);
                                else outcomes[idx] = SrbOutcome(Winner(endpoint.Game), root.Seat);
                                terminalWorlds[idx] = true;
                                continue;
                            }
                            var (game, trace, rolloutDeck1, rolloutDeck2) =
                                SrbRolloutWorld(endpoint, position, root.Seat, crnSeed, run.Brain, fairWorld);
                            if (truncated)
                            {
                                PlayTruncatedRollout(game, trace, crnSeed, root.Turn, truncPlies, model,
                                    rolloutSearch, search.RolloutTemp, rolloutDeck1, rolloutDeck2,
                                    run.Meta, run.Brain, p1, p2, fairWorld ? null : v63);
                                leaves.Add(idx, game, trace, root.Seat, () =>
                                {
                                    var policy = new AutoStoneSeatPolicy(null, crnSeed, root.Seat, position.Primary,
                                        0, 0, staticSearch, trace, 0, 4, staticV63);
                                    return policy.SrbTruncatedStatic(game, crnSeed);
                                });
                                terminalWorlds[idx] = game.State == State.COMPLETE;
                                continue;
                            }
                            var result = SrbPlayFullRollout(run, game, trace, crnSeed, root.Seat, rolloutDeck1,
                                rolloutDeck2, p1, p2, model, search, fairWorld ? null : v63, fairWorld);
                            outcomes[idx] = result.Outcome;
                            terminalWorlds[idx] = result.Terminal;
                        }
                        catch (Exception error) when (error is not OutOfMemoryException)
                        {
                            if (Interlocked.Increment(ref rolloutErrors) <= 10)
                                Console.Error.WriteLine($"SRB rollout {root.RootId}/{candidate.CandId}/{r}: {error.Message}");
                            outcomes[idx] = failure;
                        }
                    }
                    leaves?.Evaluate(valueModel);
                    var valid = outcomes.Where(x => double.IsFinite(x) && x != failure).ToArray();
                    double? mean = valid.Length == 0 ? null : valid.Average();
                    return new
                    {
                        candidate.CandId, Outcomes = outcomes, WinRate = mean,
                        Std = mean is double m ? Math.Sqrt(valid.Average(x => (x - m) * (x - m))) : (double?)null,
                        TerminalRate = AutoRate(terminalWorlds.Count(x => x), valid.Length)
                    };
                }).ToArray();
            int? offset = rStart == 0 ? null : rStart;
            if (!truncated) return new { root.RootId, N = n, Candidates = candidates, RStart = offset,
                FairWorld = fairWorld ? (bool?)true : null,
                ElapsedMs = fairWorld ? (double?)timer.Elapsed.TotalMilliseconds : null };
            return new { root.RootId, N = n, Candidates = candidates, RStart = offset, TruncPlies = truncPlies,
                TruncEval = truncEval, ElapsedMs = timer.Elapsed.TotalMilliseconds };
        }, limit);
        wallTimer.Stop();
        double cpuAfter = process.TotalProcessorTime.TotalSeconds;
        if (!usesV5 && V5PathGuard.Hits != v5HitsBefore)
            throw new InvalidOperationException("A zero-v5 rollout entered a v5 code path.");
        Console.WriteLine(JsonSerializer.Serialize(new { rollout_errors = rolloutErrors, rollouts = completedRollouts,
            wall_seconds = wallTimer.Elapsed.TotalSeconds, cpu_seconds = cpuAfter - cpuBefore }));
        return status == 0 && rolloutErrors <= maxRolloutErrors ? 0 : 1;
    }

    public static int AutoStoneSrbToDelta(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("workers", "8");
        int minRollouts = SrbPositive(options, "min_rollouts", 8);
        bool scoreV63 = SrbFlag(options, "score_v63", true);
        string weightMode = options.GetValueOrDefault("weight_mode", "uniform");
        if (weightMode is not ("uniform" or "inv_var"))
            throw new ArgumentException("Expected weight_mode=uniform or inv_var.");
        bool invVar = weightMode == "inv_var";
        string input = Path.GetFullPath(V7Required(options, "in"));
        string output = Path.GetFullPath(V7Required(options, "out"));
        var rolloutPaths = V7Required(options, "rollouts")
            .Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)
            .Select(Path.GetFullPath)
            .SelectMany(path => Directory.Exists(path)
                ? Directory.EnumerateFiles(path, "*.jsonl").OrderBy(file => file, StringComparer.Ordinal)
                : new[] { path }.AsEnumerable())
            .Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
        if (string.Equals(input, output, StringComparison.OrdinalIgnoreCase) ||
            rolloutPaths.Contains(output, StringComparer.OrdinalIgnoreCase))
            throw new ArgumentException("SRB inputs and output must be separate files.");

        var stats = new Dictionary<(string RootId, int CandId), SrbRolloutStats>();
        foreach (string path in rolloutPaths)
            foreach (string line in File.ReadLines(path).Where(line => !string.IsNullOrWhiteSpace(line)))
            {
                var rollout = JsonSerializer.Deserialize<SrbRolloutRecord>(line, AutoJson)
                    ?? throw new InvalidDataException($"Expected an SRB rollout record in {path}.");
                foreach (var candidate in rollout.Candidates)
                {
                    var key = (rollout.RootId, candidate.CandId);
                    if (!stats.TryGetValue(key, out var candidateStats))
                        stats.Add(key, candidateStats = new SrbRolloutStats());
                    foreach (double outcome in candidate.Outcomes) candidateStats.Add(outcome);
                }
            }

        var roots = File.ReadLines(input).Where(line => !string.IsNullOrWhiteSpace(line))
            .Select(line => JsonSerializer.Deserialize<SrbRootRecord>(line, AutoJson)
                ?? throw new InvalidDataException("Expected an SRB root record.")).ToArray();
        var run = new AutoRun(options, seeds: 1);
        foreach (var root in roots) ValidateDevSeedRange(root.Seed, 1, options);
        var search = scoreV63 ? SrbCpuOptions(options) : default;
        var v63 = scoreV63 ? AutoV63Context.Create(search, run.Brain) : null;
        var results = new (AutoGame Game, long Rollouts)[roots.Length];
        Parallel.For(0, roots.Length, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, i =>
        {
            var root = roots[i];
            var kept = root.Candidates
                .Select(c => (Candidate: c, Stats: stats.GetValueOrDefault((root.RootId, c.CandId))))
                .Where(item => item.Stats != null && item.Stats.Count >= minRollouts).ToArray();
            var nonTerminal = kept.Where(item => !item.Candidate.IsTerminal).ToArray();
            if (nonTerminal.Length < 2) return;

            var position = SrbReplayRoot(root, run);
            var rootEvents = position.Trace.Log(root.Seat).All();
            int cursor = rootEvents.Length;
            var rootState = SrbEncode(position.Game, position.Trace, root.Seat).State;
            var candidates = kept.Select(item =>
            {
                var candidate = item.Candidate;
                var endpoint = SrbReplayRecorded(position, root, candidate);
                var state = SrbEncode(endpoint.Game, endpoint.Trace, root.Seat).State;
                var deltaEvents = endpoint.Trace.Log(root.Seat).Since(cursor);
                double? v63Static = scoreV63 && !candidate.IsTerminal
                    ? SrbCpu(position, root, endpoint, search, v63, skipS4: true).S3_V63Static : null;
                return new AutoSiblingCand(state, deltaEvents, candidate.S0b_SearchQ, candidate.S0_VLogit,
                    candidate.IsTerminal, candidate.TerminalOutcome, TeacherV63Static: v63Static,
                    PlanKey: candidate.PlanKey, TeacherV5Rollout: item.Stats.Mean);
            }).ToArray();
            double? groupWeight = invVar ? 1.0 / (nonTerminal.Average(item => item.Stats.SeSquared) + 0.005) : null;
            var group = new AutoSiblingGroup(root.Seat, root.Turn, cursor, rootState, candidates, groupWeight);
            var game = new AutoGame(root.Seed, root.Seat, root.Primary, root.Opponent, 1, root.Turn, [], [], [],
                root.Seat == 1 ? rootEvents : [], root.Seat == 2 ? rootEvents : [], [group]);
            results[i] = (game, kept.Sum(item => (long)item.Stats.Count));
        });

        var exported = results.Where(result => result.Game != null).ToArray();
        double meanWeight = invVar && exported.Length > 0
            ? exported.Average(result => result.Game.SiblingGroups[0].GroupWeight.Value) : 1.0;
        long totalCandidates = 0, totalRollouts = 0;
        using (var writer = V7Output(output))
            foreach (var (game, rollouts) in exported)
            {
                var group = game.SiblingGroups[0];
                if (invVar) game.SiblingGroups[0] = group with { GroupWeight = group.GroupWeight / meanWeight };
                AutoWrite(writer, game);
                totalCandidates += group.Candidates.Length;
                totalRollouts += rollouts;
            }
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            roots_in = roots.Length, exported = exported.Length, skipped = roots.Length - exported.Length,
            total_cands = totalCandidates, mean_rollouts = AutoRate(totalRollouts, totalCandidates)
        }));
        return 0;
    }

    private static ImportedDeck SampledRolloutDeck(Game game, int seat)
    {
        var player = Seat(game, seat);
        var hero = LocalDecks.PlayerHeroes.Select(Cards.FromId).First(card => card.Class == player.BaseClass);
        var main = player.DeckZone.Concat(player.HandZone).Where(card => card is not Unknown)
            .Select(card => card.Card).ToArray();
        if (!main.Any(card => !LocalDecks.IsFabledCompanion(card.Id)))
        {
            main = player.BoardZone.Cast<IPlayable>().Concat(player.GraveyardZone.Cast<IPlayable>())
                .Where(card => card is not Unknown && card.Card != null).Select(card => card.Card).ToArray();
            if (!main.Any(card => !LocalDecks.IsFabledCompanion(card.Id))) main = [hero];
        }
        return new ImportedDeck("sampled", "sampled", FormatType.FT_STANDARD, hero, main,
            new Dictionary<string, string[]>());
    }

    private static AutoSearchOptions SrbCpuOptions(Dictionary<string, string> options)
    {
        options.TryAdd("reply_nodes", "120");
        options.TryAdd("reply_w", "6");
        return AutoSearch(options) with { EotEval = "v63_deep", ReplyMode = "v63_minimax" };
    }

    private sealed record SrbCpuScore(double S1_H, double S3_V63Static, double S3_V63Deep,
        double? S4_V63Minimax, double? S4_Ms);

    public static int AutoStoneSrbScoreCpu(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("workers", "1");
        var run = new AutoRun(options, seeds: 1);
        bool skipS4 = SrbFlag(options, "skip_s4", false);
        var search = SrbCpuOptions(options);
        var v63 = AutoV63Context.Create(search, run.Brain);
        return SrbProcess(options, run, root =>
        {
            var position = SrbReplayRoot(root, run);
            var candidates = root.Candidates.Select(candidate =>
            {
                var endpoint = SrbReplayRecorded(position, root, candidate);
                var score = SrbCpu(position, root, endpoint, search, v63, skipS4);
                return new { candidate.CandId, score.S1_H, score.S3_V63Static, score.S3_V63Deep, score.S4_V63Minimax, score.S4_Ms };
            }).ToArray();
            return new { root.RootId, Candidates = candidates };
        });
    }

    public static int AutoStoneSrbScoreDelta(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("workers", "1");
        double beta = V7Double(options, "delta_v_beta", 0.0);
        if (!double.IsFinite(beta)) throw new ArgumentException("Expected finite delta_v_beta.");
        bool fixture = SrbFlag(options, "fixture", false);
        var run = new AutoRun(options, seeds: 1);
        using var client = fixture ? null : new AutoStoneGpuClient(V7Required(options, "model"));
        IAutoStoneEvaluator model = fixture ? new SrbMockEvaluator() : client;
        return SrbProcess(options, run, root =>
        {
            var position = SrbReplayRoot(root, run);
            var (rootState, rootHistory) = SrbEncode(position.Game, position.Trace, root.Seat);
            var results = new double[root.Candidates.Length];
            var indices = new List<int>();
            var states = new List<AutoState>();
            var histories = new List<AutoEvent[]>();
            for (int i = 0; i < results.Length; i++)
            {
                var endpoint = SrbReplayRecorded(position, root, root.Candidates[i]);
                if (endpoint.Game.State == State.COMPLETE)
                    results[i] = 1_000_000 * (2 * SrbOutcome(Winner(endpoint.Game), root.Seat) - 1);
                else
                {
                    var (state, history) = SrbEncode(endpoint.Game, endpoint.Trace, root.Seat);
                    states.Add(state);
                    histories.Add(history);
                    indices.Add(i);
                }
            }
            if (indices.Count > 0)
            {
                var (adv, values) = model.EvaluateDeltaValues(rootState, rootHistory, states.ToArray(), histories.ToArray());
                for (int i = 0; i < indices.Count; i++) results[indices[i]] = AutoDeltaScore(adv[i], values[i], beta);
            }
            return new { root.RootId, Candidates = root.Candidates.Select((candidate, i) =>
                new { candidate.CandId, S6_Delta = results[i] }).ToArray() };
        });
    }

    private static SrbCpuScore SrbCpu(SrbPosition root, SrbRootRecord item, SrbEndpoint endpoint,
        AutoSearchOptions search, AutoV63Context v63, bool skipS4, bool postPassOnly = false)
    {
        var policy = new AutoStoneSeatPolicy(null, item.Seed, item.Seat, root.Primary, 0, 0, search,
            root.Trace, 0, 4, v63);
        return policy.SrbCpuScores(root, endpoint, Salt(item.Seed, item.Seat, item.Turn), skipS4, postPassOnly);
    }

    private sealed partial class AutoStoneSeatPolicy
    {
        public double SrbTruncatedStatic(Game game, int worldSeed)
        {
            var state = SrbFair(game, actor, worldSeed, trace.Ledger(actor));
            var evaluator = CreateV63Evaluator(state, AutoPublicPlays(game, Seat(game, actor)));
            return WithV63Hooks(() => state.Evaluate(evaluator) / 100.0);
        }

        public double SrbNeuralReply(SrbEndpoint ep, double value, int turnSeed)
        {
            if (ep.Game.State == State.COMPLETE) return value;
            var state = SrbFair(ep.Game, actor, turnSeed, ep.Trace.Ledger(actor));
            var pre = ep.BeforeEnd == null ? null : SrbFair(ep.BeforeEnd, actor, turnSeed, ep.BeforeDeck);
            return ReplyScore(new AutoEndpoint(state, ep.Trace.Log(actor), 0, pre, ep.ReplyLog), value, turnSeed);
        }

        public SrbCpuScore SrbCpuScores(SrbPosition root, SrbEndpoint ep, int turnSeed, bool skipS4, bool postPassOnly)
        {
            var state = SrbFair(ep.Game, actor, turnSeed, ep.Trace.Ledger(actor));
            var pre = ep.BeforeEnd == null ? null : SrbFair(ep.BeforeEnd, actor, turnSeed, ep.BeforeDeck);
            var view = SrbFair(root.Game, actor, turnSeed, root.Trace.Ledger(actor));
            var turn = CreateV63Turn(root.Game, view);
            double h = HandcraftedEot(state) / 100.0;
            var staticPolicy = new AutoStoneSeatPolicy(null, seed, actor, null, 0, 0,
                search with { EotEval = "v63_static" }, trace, 0, 4, v63);
            float staticScore = staticPolicy.ScoreV63StaticLeaf(state, postPassOnly ? null : pre, turn);
            float deep = postPassOnly ? staticScore : ScoreV63StaticLeaf(state, pre, turn);
            if (skipS4) return new SrbCpuScore(h, staticScore, deep, null, null);
            var timer = Stopwatch.StartNew();
            double minimax = WithV63Hooks(() =>
                EvaluateV63MinimaxEndpoint(new AutoEndpoint(state, ep.Trace.Log(actor), 0, pre, null), turnSeed, turn));
            return new SrbCpuScore(h, staticScore, deep, minimax, timer.Elapsed.TotalMilliseconds);
        }
    }

    private sealed record SrbPerturbation(string Name, int Sign, Func<Game, bool> Apply);

    private static IEnumerable<SrbPerturbation> SrbPerturbations(Game game, int seat)
    {
        foreach (bool own in new[] { false, true })
        {
            int player = own ? seat : 3 - seat;
            string side = own ? "own" : "enemy";
            var minion = Seat(game, player).BoardZone.Interactable.FirstOrDefault(m =>
                !m.Untouchable && m.Health > 0 && !(m[GameTag.CANT_ATTACK] != 0 && m.AttackDamage == 0));
            if (minion != null)
            {
                int id = minion.Id;
                yield return new($"remove_{side}_minion", own ? -1 : 1, branch =>
                {
                    var board = Seat(branch, player).BoardZone;
                    var target = board.FirstOrDefault(m => m.Id == id);
                    if (target == null) return false;
                    board.Remove(target);
                    return true;
                });
                yield return new($"{side}_minion_buff_1_1", own ? 1 : -1, branch =>
                {
                    var target = Seat(branch, player).BoardZone.FirstOrDefault(m => m.Id == id);
                    if (target == null) return false;
                    target.AttackDamage = target.AttackDamage - (target.AuraEffects?.ATK ?? 0) + 1;
                    target.BaseHealth = target.BaseHealth - (target.AuraEffects?.Health ?? 0) + 1;
                    return true;
                });
            }
            yield return new($"{side}_hero_minus3", own ? -1 : 1, branch =>
            {
                var hero = Seat(branch, player).Hero;
                int damage = (int)Math.Clamp((long)hero.Health + hero.Armor - 2, 0, 3);
                if (damage == 0) return false;
                int armor = Math.Min(damage, hero.Armor);
                hero.Armor -= armor;
                hero.Damage += damage - armor;
                return true;
            });
        }
    }

    public static int AutoStoneSrbMonotonicity(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("workers", "8");
        var run = new AutoRun(options, seeds: 1);
        string mode = options.GetValueOrDefault("mode", "cpu");
        if (mode is not ("cpu" or "neural")) throw new ArgumentException("Expected mode=cpu or neural.");
        int maxStates = SrbPositive(options, "max_states", 300);
        bool skipS4 = SrbFlag(options, "skip_s4", true);
        var search = SrbCpuOptions(options);
        var v63 = mode == "cpu" ? AutoV63Context.Create(search, run.Brain) : null;
        using var model = mode == "neural" ? new AutoStoneGpuClient(V7Required(options, "model")) : null;
        return SrbProcess(options, run, root =>
        {
            var candidate = root.Candidates.Where(c => !c.Stochastic && !c.IsTerminal).MaxBy(c => c.S0b_SearchQ);
            if (candidate == null) return null;
            var position = SrbReplayRoot(root, run);
            var endpoint = SrbReplayRecorded(position, root, candidate);
            var baseline = Scores(endpoint);
            var cases = new List<object>();
            foreach (var perturbation in SrbPerturbations(endpoint.Game, root.Seat))
            {
                var game = endpoint.Game.CloneExact(history: true);
                if (!perturbation.Apply(game)) continue;
                // S4 explicitly needs a matching pre-pass perturbation; S0/H/S3 use the edited EOT itself.
                var pre = skipS4 ? null : endpoint.BeforeEnd?.CloneExact(history: true);
                if (pre != null && !perturbation.Apply(pre)) pre = null;
                var trace = endpoint.Trace.ForkReplay();
                trace.BeforeDecision(game);
                var perturbed = Scores(endpoint with { Game = game, Trace = trace, BeforeEnd = pre });
                bool hVerified = perturbation.Sign * (perturbed["S1_H"] - baseline["S1_H"]) >= 0;
                foreach (var (name, value) in perturbed)
                {
                    if (!baseline.TryGetValue(name, out double original)) continue;
                    double delta = value - original;
                    cases.Add(new
                    {
                        perturbation = perturbation.Name, scorer = name, base_score = original, pert_score = value,
                        delta, expected_sign = perturbation.Sign, wrong_direction = perturbation.Sign * delta < 0,
                        abs_delta = Math.Abs(delta), h_verified = hVerified
                    });
                }
            }
            return new { root.RootId, candidate.CandId, Cases = cases };

            Dictionary<string, double> Scores(SrbEndpoint item)
            {
                var scores = new Dictionary<string, double>();
                if (model != null)
                {
                    scores["S0"] = SrbValue(model, item.Game, item.Trace, root.Seat);
                    scores["S1_H"] = AutoStoneSeatPolicy.HandcraftedEot(
                        SrbFair(item.Game, root.Seat, Salt(root.Seed, root.Seat, root.Turn), item.Trace.Ledger(root.Seat))) / 100.0;
                }
                else
                {
                    var score = SrbCpu(position, root, item, search, v63, skipS4 || item.BeforeEnd == null,
                        postPassOnly: true);
                    scores["S1_H"] = score.S1_H;
                    scores["S3_V63Static"] = score.S3_V63Static;
                    if (score.S4_V63Minimax is double minimax) scores["S4_V63Minimax"] = minimax;
                }
                return scores;
            }
        }, maxStates, root => root.Candidates.Any(c => !c.Stochastic && !c.IsTerminal));
    }
}
