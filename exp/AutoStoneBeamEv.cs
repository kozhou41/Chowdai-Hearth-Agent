using System.Linq.Expressions;
using System.Reflection;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static class BeamRandom
    {
        public static readonly Func<Game, long> DrawCount;

        static BeamRandom()
        {
            try
            {
                var random = typeof(Game).GetProperty("Random", BindingFlags.Instance | BindingFlags.NonPublic);
                if (random?.PropertyType != typeof(Util.DeepCloneableRandom) || random.GetGetMethod(true) == null)
                    throw new MissingMemberException("Game.Random is not a readable DeepCloneableRandom property.");
                var game = Expression.Parameter(typeof(Game), "game");
                var count = Expression.Property(Expression.Property(game, random), nameof(Util.DeepCloneableRandom.DrawCount));
                DrawCount = Expression.Lambda<Func<Game, long>>(count, game).Compile();
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                throw new InvalidOperationException("beam_ev could not bind the engine RNG counter Game.Random.DrawCount.", error);
            }
        }
    }

    private static long GetRngDrawCount(Game game) => BeamRandom.DrawCount(game);

    private static bool BeamStepIsRandom(Game before, Game after, int actor)
    {
        var ownBefore = Seat(before, actor);
        return BeamStepIsRandom(GetRngDrawCount(before), ownBefore.DeckZone.Count, ownBefore.NumCardsDrawnThisTurn, after, actor);
    }

    private static bool BeamStepIsRandom(long rng, int deck, int draws, Game after, int actor)
    {
        if (rng != GetRngDrawCount(after)) return true;
        // Fair roots sample deck order before play, so a draw need not consume engine RNG.
        var ownAfter = Seat(after, actor);
        return deck > 1 && (deck != ownAfter.DeckZone.Count ||
            after.CurrentPlayer.PlayerId == actor && ownAfter.NumCardsDrawnThisTurn > draws);
    }

    private sealed partial class AutoStoneSeatPolicy
    {
        private const int BeamMaxPlies = 16;
        private sealed record BeamPosition(FairBotState State, AutoEventLog Log, FairBotState BeforeEnd = null, bool EndedTurn = false)
        {
            public AutoEndpointKey EndpointKey;
        }
        private sealed record BeamPlanKey(string Value, BeamPlanKey Previous);
        private sealed class BeamPathComparer : IEqualityComparer<BotAction[]>
        {
            public bool Equals(BotAction[] left, BotAction[] right) => left.AsSpan().SequenceEqual(right);

            public int GetHashCode(BotAction[] path)
            {
                var hash = new HashCode();
                foreach (var move in path) hash.Add(move);
                return hash.ToHashCode();
            }
        }
        private static readonly BeamPathComparer beamPathComparer = new();
        private sealed record BeamLane(int RootIndex, BeamPosition Position, double Prior, BotAction[] Path,
            BeamPlanKey PreviousKey, bool Random)
        {
            public BeamPlanKey PlanKey;
        }
        private sealed class BeamReplayNode(BeamPosition position)
        {
            public BeamPosition Position = position;
            public PlayerTask[] Tasks, Filtered;
            public PolicyInput Input;
            public int RemainingEdges;
            public bool Retained;
            public Dictionary<BotAction, BeamReplayEdge> Children;
        }

        private sealed class BeamReplayEdge
        {
            public BeamReplayNode Child;
            public bool Applied;
        }

        internal sealed record PolicyInput(AutoState State, AutoEvent[] Events, AutoAction[] Actions);

        private sealed class BeamReplay(int finalist, IReadOnlyList<BotAction> path, BeamReplayNode root)
        {
            public int Finalist { get; } = finalist;
            public IReadOnlyList<BotAction> Path { get; } = path;
            public FairBotState Root { get; } = root.Position.State;
            public List<BotAction> Applied { get; } = new(BeamMaxPlies);
            public BeamReplayNode Node = root;
            public BeamPosition Position => Node.Position;
            public int Next;
            public bool Diverged;
            public bool Done, Failed;
        }

        public Action<int> ObserveBeamWorld { get; init; }

        private BeamPosition AdvanceBeamPosition(BeamPosition from, PlayerTask task, BotAction move, bool forkLog, bool consume = false)
        {
            bool delta = search.EotEval == "delta";
            var before = from.State.FingerprintGame;
            bool legal = ReferenceEquals(task.Game, before);
            if (consume && FairBotState.FastPath && move.Type == PlayerTaskType.END_TURN &&
                NeedsHandSnapshot(before.CurrentPlayer)) consume = false;
            var log = consume ? (forkLog ? from.Log.Clone() : from.Log) : null;
            var action = log?.Before(before, task);
            var next = TryV7Simulation(() => consume ? from.State.ApplyConsumable(move, legal, allowEndTurn: !delta) :
                legal ? from.State.ApplyLegal(move) : from.State.Apply(move));
            if (next == null) return null;
            if (log == null)
            {
                log = forkLog ? from.Log.Clone() : from.Log;
                action = log.Before(before, task);
            }
            log.After(next.FingerprintGame, action);
            bool ended = move.Type == PlayerTaskType.END_TURN;
            return new BeamPosition(next, log, delta && ended ? from.State : null, ended);
        }

        private double[] EvaluateBeamEndpoints(BeamPosition[] endpoints, Dictionary<AutoEndpointKey, double> cache,
            FairBotState root, AutoEventLog rootLog, ref AutoState rootSample, bool binaryTerminal = false,
            Func<int, double?> fromSearchCache = null)
        {
            bool delta = search.EotEval == "delta";
            var probabilities = new double[endpoints.Length];
            var keys = new AutoEndpointKey[endpoints.Length];
            var missing = new List<(AutoEndpointKey Key, BeamPosition Position)>();
            for (int i = 0; i < endpoints.Length; i++)
            {
                var position = endpoints[i];
                if (position.State.IsTerminal)
                    probabilities[i] = binaryTerminal ? (position.State.OwnPlayState == PlayState.WON ? 1 : 0)
                        : ScoreToProb(V7TerminalScore(position.State, 1_000_000));
                else
                {
                    if (fromSearchCache?.Invoke(i) is double known)
                    {
                        probabilities[i] = known;
                        continue;
                    }
                    var key = delta ? new AutoEndpointKey(V63EotKey(position.State, position.BeforeEnd))
                        : ObserveEndpointKey != null ? FastV7EotKey(position.State, cards: turnEvalCache?.EndpointCards)
                        : position.EndpointKey ??= FastV7EotKey(position.State, cards: turnEvalCache?.EndpointCards);
                    keys[i] = key;
                    if (cache.TryAdd(key, default)) missing.Add((key, position));
                }
            }
            if (missing.Count > 0)
            {
                var states = new AutoState[missing.Count];
                var histories = new AutoEvent[missing.Count][];
                int index = 0;
                foreach (var (_, position) in missing)
                {
                    states[index] = SimulationSample(position.State, position.Log, out _, needPointers: false);
                    histories[index++] = position.Log.Recent();
                }
                float[] scores;
                if (delta)
                {
                    rootSample ??= SimulationSample(root, rootLog, out _, needPointers: false);
                    var (advantages, values) = model.EvaluateDeltaValues(rootSample, rootLog.Recent(), states, histories);
                    scores = new float[advantages.Length];
                    for (int i = 0; i < scores.Length; i++)
                        scores[i] = AutoDeltaScore(advantages[i], values[i], search.DeltaVBeta);
                }
                else scores = model.EvaluateValues(states, histories);
                index = 0;
                foreach (var (key, _) in missing) cache[key] = ScoreToProb(scores[index++]);
            }
            for (int i = 0; i < keys.Length; i++)
                if (keys[i] != null) probabilities[i] = cache[keys[i]];
            return probabilities;
        }

        private void ReplayBeamPaths(IReadOnlyList<BeamReplay> replays)
        {
            bool delta = search.EotEval == "delta";
            for (int ply = 0; ply < BeamMaxPlies; ply++)
            {
                var pending = new List<(BeamReplay Lane, PlayerTask[] Tasks)>();
                var scheduled = new List<(BeamReplay Lane, PlayerTask Task, BotAction Move, BeamReplayEdge Edge)>();
                bool anyActive = false;
                foreach (var lane in replays)
                {
                    if (lane.Done || !BeamActive(lane.Position)) continue;
                    anyActive = true;
                    var node = lane.Node;
                    var state = node.Position.State;
                    var path = lane.Path;
                    if (!state.CanExpand)
                    {
                        Stay(lane);
                        continue;
                    }
                    if (!lane.Diverged && lane.Next < path.Count)
                    {
                        var intended = path[lane.Next];
                        if (node.Children != null && node.Children.TryGetValue(intended, out var existingEdge))
                        {
                            scheduled.Add((lane, null, intended, existingEdge));
                            lane.Next++;
                            continue;
                        }
                        var match = TryFindLegalReplayTask(state, intended)
                            ?? Array.Find(node.Tasks ??= V7SearchTasks(state), intended.Matches);
                        if (match != null)
                        {
                            Schedule(lane, match, intended);
                            lane.Next++;
                            continue;
                        }
                    }
                    var tasks = node.Tasks ??= V7SearchTasks(state);
                    if (tasks.Length == 0)
                    {
                        Stay(lane);
                        continue;
                    }
                    lane.Diverged = true;
                    tasks = node.Filtered ??= AutoFilterActions([.. tasks], state.Facts, state.FingerprintGame.CurrentPlayer.Choice != null);
                    if (tasks.Length == 1) Schedule(lane, tasks[0], BotAction.From(tasks[0]));
                    else pending.Add((lane, tasks));
                }
                if (!anyActive) break;
                if (pending.Count != 0)
                {
                    var states = new AutoState[pending.Count];
                    var histories = new AutoEvent[pending.Count][];
                    var actions = new AutoAction[pending.Count][];
                    for (int i = 0; i < pending.Count; i++)
                    {
                        var (lane, tasks) = pending[i];
                        var input = lane.Node.Input ??= SampleSimulationPolicy(lane.Position.State, lane.Position.Log, tasks);
                        states[i] = input.State;
                        histories[i] = input.Events;
                        actions[i] = input.Actions;
                    }
                    var evaluations = model.EvaluateSteps(states, histories, actions);
                    for (int i = 0; i < pending.Count; i++)
                    {
                        var (lane, tasks) = pending[i];
                        var logits = evaluations[i].PolicyLogits;
                        int j = 0;
                        for (int k = 1; k < tasks.Length; k++)
                            if (Comparer<float>.Default.Compare(logits[k], logits[j]) > 0) j = k;
                        Schedule(lane, tasks[j], BotAction.From(tasks[j]));
                    }
                }
                foreach (var (lane, task, move, edge) in scheduled) Play(lane, task, move, edge);

                void Schedule(BeamReplay lane, PlayerTask task, BotAction move)
                {
                    var node = lane.Node;
                    var children = node.Children ??= new Dictionary<BotAction, BeamReplayEdge>();
                    if (!children.TryGetValue(move, out var edge))
                    {
                        children.Add(move, edge = new BeamReplayEdge());
                        node.RemainingEdges++;
                    }
                    scheduled.Add((lane, task, move, edge));
                }
            }

            static void Stay(BeamReplay lane)
            {
                lane.Done = true;
                lane.Node.Retained = true;
            }

            void Play(BeamReplay lane, PlayerTask task, BotAction move, BeamReplayEdge edge)
            {
                var node = lane.Node;
                if (!edge.Applied)
                {
                    bool exclusive = --node.RemainingEdges == 0 && !node.Retained;
                    bool consume = exclusive && (!delta || move.Type != PlayerTaskType.END_TURN);
                    var position = AdvanceBeamPosition(node.Position, task, move, forkLog: !exclusive, consume: consume);
                    edge.Child = position == null ? null : new BeamReplayNode(position);
                    edge.Applied = true;
                    if (position?.BeforeEnd != null) node.Retained = true;
                }
                var child = edge.Child;
                if (child == null)
                {
                    lane.Done = true;
                    lane.Failed = true;
                    node.Retained = true;
                    if (node.Position.State.FingerprintGame == null)
                    {
                        // Endpoint scoring still needs the last successful state after a failed mutation.
                        var recovered = lane.Root;
                        foreach (var applied in lane.Applied) recovered = recovered.ApplyLegal(applied);
                        node.Position = node.Position with { State = recovered };
                    }
                }
                else
                {
                    lane.Applied.Add(move);
                    lane.Node = child;
                }
            }
        }

        private bool BeamActive(BeamPosition position) =>
            !position.EndedTurn && !position.State.IsTerminal && position.State.CurrentPlayerId == actor;

        public AutoSearchResult ChooseBeamEvSearch(Game game, PlayerTask[] legal, float rootValue, float[] rootLogits,
            bool lethalPlausible, bool recordPolicy, Action<AutoTurnCandidate> collect = null,
            AutoState rootSample = null, bool capturePath = false)
        {
            bool cachePlan = search.PlanReuse && !ActivePolicyRecording(recordPolicy);
            if (cachePlan) cachedPlan = null;
            bool delta = search.EotEval == "delta";
            var rootLog = trace.Log(actor);
            FairBotState.FairWorldTemplate template = null;
            var root = CreateRoot(0);
            using var taskPool = FairBotState.FastPath ? SearchTaskPool.Rent() : null;
            var visits = new int[legal.Length];
            var bestQ = Enumerable.Repeat(double.NegativeInfinity, legal.Length).ToArray();
            if (root?.CanExpand != true || legal.Length == 0) return Finish(null);
            using var evalCache = CacheTurnEvaluation(root);

            bool boost = lethalPlausible;
            if (!boost && search.AntiOptimism)
            {
                var book = string.IsNullOrEmpty(search.DeckPlans) ? null : TwoLayerPlanBook.Load(search.DeckPlans);
                var situation = TryV7Simulation(() => AnalyzeTurnSituation(game, actor, book,
                    deck?.Label ?? trace.DeckLabel(actor), search.BlunderGuards));
                boost = situation?.OppBoardLethalDanger == true;
            }
            if (boost && search.BeamBoostW > search.BeamW) LethalBoostHits++;
            int width = boost ? Math.Max(search.BeamW, search.BeamBoostW) : search.BeamW;

            var moves = Array.ConvertAll(legal, BotAction.From);
            var rootPriors = Enumerable.Range(0, legal.Length).Select(i => AutoLogProb(rootLogits, i, 1)).ToArray();
            var ranked = Enumerable.Range(0, legal.Length).OrderByDescending(i => rootPriors[i]).ToArray();
            int rootCount = Math.Min(width, ranked.Length);
            var roots = search.RootDedupePos ? TwoLayerRoots(moves, ranked, rootCount) : ranked[..rootCount];
            var completed = new List<BeamLane>();
            var frontier = new List<BeamLane>();

            foreach (int i in roots)
            {
                var start = new BeamLane(i, new BeamPosition(root, rootLog), 0, [], null, false);
                if (Expand(start, legal[i], moves[i], rootPriors[i], frontier) is { } win) return Win(win);
            }
            frontier = Prune(frontier);

            for (int ply = 1; ply < BeamMaxPlies && frontier.Count > 0; ply++)
            {
                var next = new List<BeamLane>();
                var pending = new List<(BeamLane Lane, PlayerTask[] Tasks)>();
                foreach (var lane in frontier)
                {
                    var tasks = AutoSearchTasks(lane.Position.State, taskPool);
                    if (tasks.Length == 0) completed.Add(lane);
                    else if (tasks.Length > 1) pending.Add((lane, tasks));
                    else if (Expand(lane, tasks[0], BotAction.From(tasks[0]), 0, next, lastBranch: true) is { } win) return Win(win);
                }
                var logits = EvaluatePolicies(pending.Select(item => (item.Lane.Position, item.Tasks)).ToArray());
                for (int i = 0; i < pending.Count; i++)
                {
                    var (lane, tasks) = pending[i];
                    var ordered = Enumerable.Range(0, tasks.Length).OrderByDescending(j => logits[i][j])
                        .Take(search.BeamBranch).ToList();
                    int pass = Array.FindIndex(tasks, task => task.PlayerTaskType == PlayerTaskType.END_TURN);
                    if (pass >= 0 && !ordered.Contains(pass)) ordered.Add(pass);
                    bool preservedForPass = false;
                    for (int branch = 0; branch < ordered.Count; branch++)
                    {
                        int j = ordered[branch];
                        if (Expand(lane, tasks[j], BotAction.From(tasks[j]), AutoLogProb(logits[i], j, 1), next,
                            lastBranch: branch == ordered.Count - 1 && !preservedForPass)
                            is { } win) return Win(win);
                        preservedForPass |= j == pass;
                    }
                }
                frontier = Prune(next);
            }

            foreach (var lane in frontier)
            {
                var pass = FindPass(lane.Position);
                if (pass == null) completed.Add(lane);
                else if (Expand(lane, pass, BotAction.From(pass), 0, null) is { } win) return Win(win);
            }

            var unique = completed.OrderByDescending(lane => lane.Prior)
                .DistinctBy(lane => lane.Path, beamPathComparer)
                .ToArray();
            if (unique.Length == 0) return Finish(null);

            var cache = new Dictionary<AutoEndpointKey, double>();
            var p0 = EvaluateBeamEndpoints(unique.Select(lane => lane.Position).ToArray(), cache, root, rootLog, ref rootSample);
            var top = Enumerable.Range(0, unique.Length).OrderByDescending(i => p0[i])
                .ThenByDescending(i => unique[i].Prior).Take(search.BeamTopK).ToArray();
            var finalists = top.Concat(Enumerable.Range(0, unique.Length).Where(i => unique[i].Random)
                .Except(top).OrderByDescending(i => unique[i].Prior).Take(2)).ToArray();
            var sums = finalists.Select(i => p0[i]).ToArray();
            var counts = new int[finalists.Length];
            Array.Fill(counts, 1);

            var randomFinalists = Enumerable.Range(0, finalists.Length).Where(i => unique[finalists[i]].Random).ToArray();
            if (randomFinalists.Length > 0 && search.EvWorlds > 1)
            {
                var replays = new List<BeamReplay>();
                // Every random finalist starts from the same immutable root for a given world.
                for (int world = 1; world < search.EvWorlds; world++)
                {
                    var sampled = CreateRoot(world);
                    if (sampled == null) continue;
                    var worldRoot = new BeamReplayNode(new BeamPosition(sampled, rootLog)) { Retained = true };
                    foreach (int i in randomFinalists) replays.Add(new BeamReplay(i, unique[finalists[i]].Path, worldRoot));
                }
                ReplayBeamPaths(replays);
                var values = EvaluateBeamEndpoints(replays.Select(lane => lane.Position).ToArray(), cache, root, rootLog, ref rootSample);
                for (int i = 0; i < replays.Count; i++)
                {
                    int finalist = replays[i].Finalist;
                    sums[finalist] += values[i];
                    counts[finalist]++;
                }
            }

            var ev = sums.Select((sum, i) => sum / counts[i]).ToArray();
            var bestEv = Enumerable.Repeat(double.NegativeInfinity, legal.Length).ToArray();
            for (int i = 0; i < finalists.Length; i++)
            {
                var lane = unique[finalists[i]];
                visits[lane.RootIndex] += counts[i];
                bestEv[lane.RootIndex] = Math.Max(bestEv[lane.RootIndex], ev[i]);
                collect?.Invoke(new AutoTurnCandidate(lane.Path.ToArray(), ProbToLogit(ev[i]), counts[i]));
            }
            for (int i = 0; i < bestQ.Length; i++)
                if (visits[i] > 0) bestQ[i] = ProbToLogit(bestEv[i]);
            int winner = Enumerable.Range(0, finalists.Length).OrderByDescending(i => ev[i])
                .ThenByDescending(i => unique[finalists[i]].Prior)
                .ThenByDescending(i => rootLogits[unique[finalists[i]].RootIndex]).First();
            return Finish(unique[finalists[winner]]);

            FairBotState CreateRoot(int world)
            {
                ObserveBeamWorld?.Invoke(world);
                return TryV7Simulation(() => (template ??= FairBotState.CreateTemplate(game, actor,
                    DeckStyle.Control, new FairOptions { TrackOwnDeck = true, Observations = trace.Ledger(actor),
                        RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true, ExplicitOwnDeck = explicitOwnDeck,
                        ShowOwnCarriedCards = true, ShowPublicCaptures = true })).Instantiate(Salt(seed, actor, game.Turn, world)));
            }

            PlayerTask FindPass(BeamPosition position) =>
                Array.Find(AutoSearchTasks(position.State, taskPool), task => task.PlayerTaskType == PlayerTaskType.END_TURN);

            BeamLane Expand(BeamLane lane, PlayerTask task, BotAction move, double prior, List<BeamLane> next, bool lastBranch = false)
            {
                var before = lane.Position.State.FingerprintGame;
                var own = Seat(before, actor);
                long rng = lane.Random ? 0 : GetRngDrawCount(before);
                int deck = own.DeckZone.Count, draws = own.NumCardsDrawnThisTurn;
                var position = AdvanceBeamPosition(lane.Position, task, move, forkLog: !lastBranch,
                    consume: lastBranch && next != null && (!delta || move.Type != PlayerTaskType.END_TURN));
                if (position == null)
                {
                    if (next == null) completed.Add(lane);
                    return null;
                }
                var after = position.State.FingerprintGame;
                var child = new BeamLane(lane.RootIndex, position, lane.Prior + prior, [.. lane.Path, move],
                    cachePlan ? lane.PlanKey : null,
                    lane.Random || BeamStepIsRandom(rng, deck, draws, after, actor));
                if (!child.Random && position.State.OwnPlayState == PlayState.WON) return child;
                if (next != null && BeamActive(position)) next.Add(child);
                else completed.Add(child);
                return null;
            }

            List<BeamLane> Prune(List<BeamLane> lanes)
            {
                var seen = new HashSet<string>(StringComparer.Ordinal);
                return lanes.OrderByDescending(lane => lane.Prior).Where(lane =>
                {
                    string key = TryV7Simulation(() => StrictPlanKey(lane.Position.State.FingerprintGame, actor));
                    if (key != null && !seen.Add(key)) return false;
                    if (cachePlan) lane.PlanKey = new BeamPlanKey(key, lane.PreviousKey);
                    return true;
                }).Take(width).ToList();
            }

            float[][] EvaluatePolicies((BeamPosition Position, PlayerTask[] Tasks)[] pending)
            {
                if (pending.Length == 0) return [];
                var states = new AutoState[pending.Length];
                var histories = new AutoEvent[pending.Length][];
                var actions = new AutoAction[pending.Length][];
                for (int i = 0; i < pending.Length; i++)
                {
                    var (position, tasks) = pending[i];
                    var input = SamplePolicy(position, tasks);
                    states[i] = input.State;
                    histories[i] = input.Events;
                    actions[i] = input.Actions;
                }
                return model.EvaluateSteps(states, histories, actions).Select(item => item.PolicyLogits).ToArray();
            }

            PolicyInput SamplePolicy(BeamPosition position, PlayerTask[] tasks) =>
                SampleSimulationPolicy(position.State, position.Log, tasks);

            AutoSearchResult Win(BeamLane lane)
            {
                visits[lane.RootIndex] = 1;
                bestQ[lane.RootIndex] = 1_000_000;
                collect?.Invoke(new AutoTurnCandidate(lane.Path.ToArray(), 1_000_000, 1));
                return Finish(lane, deterministicWin: true);
            }

            AutoSearchResult Finish(BeamLane lane, bool deterministicWin = false)
            {
                if (cachePlan && lane?.Path.Length > 1)
                {
                    var keys = new string[lane.Path.Length - 1];
                    var checkpoint = lane.PreviousKey;
                    for (int i = keys.Length - 1; i >= 0 && checkpoint != null; i--, checkpoint = checkpoint.Previous)
                        keys[i] = checkpoint.Value;
                    if (Array.IndexOf(keys, null) < 0)
                        cachedPlan = new TurnPlan(game.Turn, lane.Path, keys);
                }
                MaxDistinctSearchRoots = Math.Max(MaxDistinctSearchRoots, visits.Count(n => n > 0));
                var q = bestQ.Select((score, i) => Math.Clamp(visits[i] > 0 ? score : rootValue, -12, 12)).ToArray();
                return new AutoSearchResult(lane?.RootIndex ?? -1, q, visits, rootValue, bestQ,
                    capturePath ? lane?.Path : null, capturePath && lane != null ? root : null, deterministicWin);
            }
        }
    }

    private static PlayerTask TryFindLegalReplayTask(FairBotState state, BotAction move)
    {
        var game = state.FingerprintGame;
        var player = game.CurrentPlayer;
        if (player.Choice != null || game.Step != Step.MAIN_ACTION) return null;
        if (move.Type == PlayerTaskType.END_TURN)
        {
            var pass = EndTurnTask.Any(player);
            return move.Matches(pass) ? pass : null;
        }
        if (move.Type is PlayerTaskType.PLAY_CARD or PlayerTaskType.HERO_POWER or PlayerTaskType.MINION_ATTACK or PlayerTaskType.HERO_ATTACK)
            foreach (var task in player.OptionsForAction(move.Type, move.Source, move.Target, move.ChooseOne, move.Position))
                if (move.Matches(task)) return task;
        return null;
    }
}
