extern alias simulator;

using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Decisions;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using Simulation = simulator::HsSim.Simulation;

internal static partial class TurnValueExperiment
{
    private sealed record V7Step(int Seat, int Turn, MetaSample MetaSample, V7StoneNet.ActionInput[] Actions,
        int ChosenIdx, double OldLogProb, double OldValueProb);

    private sealed record V7Game(int Seed, int Seat, string Primary, string Opponent, int Winner, int Turns,
        V7Step[] Steps);

    private readonly record struct V7SearchOptions(int BeamWidth, int BeamActions, int ReplyTop, int ReplyWorlds);

    private sealed record V7BeamNode(FairBotState State, string Key, float Value, BotAction[] Path,
        BotAction[] Moves, float[] Logits);

    private sealed class V7Observation(int seed, int actor, ImportedDeck deck, ImportedDeck opponent)
    {
        private (long Records, int Secrets) historyKey = (-1, -1);
        public OwnDeckLedger OwnDeck { get; private set; }
        public string[] PublicPlays { get; private set; } = [];

        public FairFacts Observe(Game game, Controller controller, int secretCount)
        {
            OwnDeck = OwnDeckLedger.Observe(game, controller, OwnDeck);
            return new FairFacts(game, controller, secretCount,
                OwnDeck.Sample(game, controller, Salt(seed, actor, game.Turn)));
        }

        public MetaSample Sample(Game game, Controller controller, int secretCount, FairFacts facts)
        {
            var key = (game.HistoryFacts.RecordCount, secretCount);
            if (historyKey != key)
            {
                PublicPlays = game.HistoryFacts.ProjectForFairView(game, actor).Query.Plays()
                    .Where(f => f.ControllerId == controller.Opponent.Id && f.DefinitionKnown && f.OriginKnown && f.StartedInDeck)
                    .DistinctBy(f => f.EntityId).Select(f => Cards.FromAssetId(f.DbfId).Id).ToArray();
                historyKey = key;
            }

            return ExtractMetaSample(facts, PublicPlays, actor, deck.Label, opponent.Label);
        }
    }

    private sealed class V7SeatPolicy(IV7Evaluator model, int seed, int actor, ImportedDeck deck, ImportedDeck opponent,
        double temperature, int lethalMs, List<V7Step> steps = null, V7SearchOptions search = default)
    {
        private readonly Random random = new(Salt(seed, actor, 707));
        private readonly V7Observation observation = new(seed, actor, deck, opponent);
        public long DecisionTicks { get; private set; }
        public int DecisionCount { get; private set; }

        public PlayerTask Choose(Game game, List<PlayerTask> legal)
        {
            var controller = legal[0].Controller;
            if (legal.Count == 1) return legal[0];
            if (game.Step == Step.BEGIN_MULLIGAN)
            {
                var offered = controller.Choice.Choices.Select(id =>
                {
                    var card = game.IdEntityDic[id].Card;
                    return new MulliganCard(id, card.Id, card.Cost);
                }).ToArray();
                var keep = model.ChooseMulligan(offered, game.FirstPlayer != controller, deck.Main.Select(c => c.Id).ToArray(),
                    controller.BaseClass, opponent.Hero.Class, unchecked(seed * 131 + actor)).Order().ToArray();
                return legal.OfType<ChooseTask>().Single(task => task.Choices.SequenceEqual(keep));
            }

            long started = Stopwatch.GetTimestamp();
            int secretCount = controller.Opponent.SecretZone.Count(card => card.IsSecret);
            var facts = observation.Observe(game, controller, secretCount);
            var kept = search.BeamWidth > 0 ? legal.ToArray() : V7FilterActions(legal, facts, controller.Choice != null);
            if (kept.Length == 1) return kept[0];

            int chosen = lethalMs > 0 && LethalBound.Plausible(facts) ? V7Lethal(game, actor, kept, lethalMs) : -1;
            if (chosen >= 0 && steps == null)
            {
                DecisionTicks += Stopwatch.GetTimestamp() - started;
                DecisionCount++;
                return kept[chosen];
            }

            var sample = observation.Sample(game, controller, secretCount, facts);
            var actions = Array.ConvertAll(kept, DescribeV7Action);
            var (value, logits) = model.EvaluateStep(sample, actions);
            if (chosen < 0 && search.BeamWidth > 0)
                chosen = ChooseBeam(game, kept, value, logits);
            if (chosen < 0) chosen = V7Select(logits, temperature, random);
            DecisionTicks += Stopwatch.GetTimestamp() - started;
            DecisionCount++;
            steps?.Add(new V7Step(actor, game.Turn, sample, actions, chosen, V7LogProb(logits, chosen),
                1.0 / (1.0 + Math.Exp(-value))));
            return kept[chosen];
        }

        private int ChooseBeam(Game game, PlayerTask[] legal, float rootValue, float[] rootLogits)
        {
            const int maxDepth = 10;
            int remainingNodes = search.BeamWidth * 12 - 1;
            int turnSeed = Salt(seed, actor, game.Turn);
            var root = TryV7Simulation(() => FairBotState.Create(game, actor, turnSeed, DeckStyle.Control,
                new FairOptions
                {
                    TrackOwnDeck = true, Observations = observation.OwnDeck, RemoveOpponentSecrets = true,
                    MaterializeOwnDeckTriggers = true
                }));
            if (root == null || !root.CanExpand) return -1;

            var rootActions = Array.ConvertAll(legal, BotAction.From);
            var rootIndices = new Dictionary<BotAction, int>(rootActions.Length);
            for (int i = 0; i < rootActions.Length; i++) rootIndices.TryAdd(rootActions[i], i);

            string rootKey = V7EotKey(root);
            List<V7BeamNode> frontier = [new(root, rootKey, rootValue, [], rootActions, rootLogits)];
            var visited = new HashSet<string>(StringComparer.Ordinal) { rootKey };
            var endpoints = new Dictionary<string, V7BeamNode>(StringComparer.Ordinal);
            for (int depth = 0; depth <= maxDepth && frontier.Count > 0; depth++)
            {
                var nextFrontier = new List<V7BeamNode>();
                foreach (var node in frontier)
                {
                    var moves = node.Moves;
                    int pass = Array.FindIndex(moves, move => move.Type == PlayerTaskType.END_TURN);
                    if (pass >= 0)
                        AddEndpoint(depth == 0 ? node with { Path = [moves[pass]] } : node);
                    else if (moves.Length == 0 && node.Path.Length > 0)
                        AddEndpoint(node);

                    if (remainingNodes == 0 || depth == maxDepth || moves.Length == 0) continue;
                    foreach (int i in Enumerable.Range(0, moves.Length)
                        .Where(i => moves[i].Type != PlayerTaskType.END_TURN)
                        .OrderByDescending(i => node.Logits[i]).Take(search.BeamActions))
                    {
                        if (remainingNodes == 0) break;
                        remainingNodes--;
                        var next = TryV7Simulation(() => node.State.Apply(moves[i]));
                        if (next == null) continue;
                        BotAction[] path = [.. node.Path, moves[i]];
                        if (next.IsTerminal)
                        {
                            var outcome = next.OwnPlayState;
                            if (outcome == PlayState.WON) return rootIndices[path[0]];
                            if (outcome != PlayState.LOST) AddEndpoint(new V7BeamNode(next, V7EotKey(next), 0, path, [], []));
                            continue;
                        }
                        string key = V7EotKey(next);
                        if (!visited.Add(key)) continue;
                        var tasks = V7SearchTasks(next);
                        var inputs = remainingNodes > 0 && depth + 1 < maxDepth
                            ? Array.ConvertAll(tasks, DescribeV7Action) : [];
                        var (value, logits) = model.EvaluateStep(OwnSample(next), inputs);
                        var child = new V7BeamNode(next, key, value, path, Array.ConvertAll(tasks, BotAction.From), logits);
                        if (tasks.Length > 0) nextFrontier.Add(child);
                        else AddEndpoint(child);
                    }
                }
                frontier = nextFrontier.OrderByDescending(node => node.Value).Take(search.BeamWidth).ToList();
            }

            if (endpoints.Count == 0) return -1;
            var ranked = endpoints.Values.OrderByDescending(node => node.Value).ThenBy(node => node.Path.Length);
            if (search.ReplyTop == 0 || search.ReplyWorlds == 0) return rootIndices[ranked.First().Path[0]];
            var best = ranked.Take(search.ReplyTop).MaxBy(node => V7ReplyScore(node, turnSeed));
            return rootIndices[best.Path[0]];

            MetaSample OwnSample(FairBotState state) => ExtractMetaSample(state, observation.PublicPlays, actor, deck.Label, opponent.Label);

            void AddEndpoint(V7BeamNode node)
            {
                if (!endpoints.TryGetValue(node.Key, out var previous) || node.Value > previous.Value
                    || node.Value == previous.Value && node.Path.Length < previous.Path.Length)
                    endpoints[node.Key] = node;
            }
        }

        private double V7ReplyScore(V7BeamNode endpoint, int turnSeed)
        {
            if (endpoint.State.IsTerminal) return V7TerminalScore(endpoint.State, 100);
            if (endpoint.State.HasPendingChoice) return endpoint.Value;

            int replySeat = endpoint.State.Facts.Opponent.PlayerId;
            double total = 0;
            for (int world = 0; world < search.ReplyWorlds; world++)
            {
                int worldSeed = Salt(turnSeed, replySeat, world);
                var ended = TryV7Simulation(() =>
                {
                    // Sample before advancing so the turn-start draw and any triggers see the sampled card.
                    var sampled = endpoint.State.WithArtificialSeed(world + 1);
                    var simulated = sampled.FingerprintGame;
                    MaterializeFair(simulated, Seat(simulated, replySeat), new Random(worldSeed));
                    return sampled.ForReplyEndTurn();
                });
                if (ended == null)
                {
                    total += endpoint.Value;
                    continue;
                }
                if (ended.IsTerminal)
                {
                    total += V7TerminalScore(ended, 100);
                    continue;
                }
                var reply = TryV7Simulation(() => ended.ForReply(keepDeckOrder: true));
                total += reply == null ? endpoint.Value : PlayReply(reply, replySeat);
            }
            return total / search.ReplyWorlds;
        }

        private float PlayReply(FairBotState reply, int replySeat)
        {
            const int maxReplyActions = 12;
            var played = reply.FingerprintGame.HistoryFacts.ProjectForFairView(reply.FingerprintGame, replySeat).Query.Plays()
                .Where(f => f.ControllerId == actor && f.DefinitionKnown && f.OriginKnown && f.StartedInDeck)
                .DistinctBy(f => f.EntityId).Select(f => Cards.FromAssetId(f.DbfId).Id).ToArray();

            for (int i = 0; i < maxReplyActions; i++)
            {
                var tasks = V7SearchTasks(reply);
                if (tasks.Length == 0) break;
                var (value, logits) = model.EvaluateStep(ReplySample(reply), Array.ConvertAll(tasks, DescribeV7Action));
                var move = BotAction.From(tasks[V7Select(logits, 0, random)]);
                var next = TryV7Simulation(() => reply.Apply(move));
                if (next == null) return -value;
                if (next.IsTerminal) return -V7TerminalScore(next, 50);
                if (move.Type == PlayerTaskType.END_TURN || next.Facts.CurrentPlayerId != replySeat) return -value;
                reply = next;
            }
            return -V7Value(ReplySample(reply));

            MetaSample ReplySample(FairBotState state)
            {
                var sample = ExtractMetaSample(state, played, replySeat, opponent.Label, deck.Label);
                // ForReply does not populate the deck ledger. Its materialized deck is the replier's sampled belief.
                var counts = Seat(state.FingerprintGame, replySeat).DeckZone.Where(card => card is not Unknown)
                    .GroupBy(card => card.Card.Id, StringComparer.Ordinal).OrderBy(group => group.Key, StringComparer.Ordinal)
                    .Select(group => new CountAtom(group.Key, group.Count())).ToArray();
                return sample with { OwnDeck = counts };
            }
        }

        private float V7Value(MetaSample sample) => model.EvaluateStep(sample, []).ValueLogit;
    }

    private static PlayerTask[] V7SearchTasks(FairBotState state) => state.CanExpand
        ? state.FingerprintGame.CurrentPlayer.Options().ToArray() : [];

    // Same endpoint key as IsMctsPlanner.EotEvaluator; its evaluator is private to the V6 search.
    private static string V7EotKey(FairBotState state)
    {
        using var timing = SearchPhaseTiming.Measure(SearchPhaseTiming.Phase.V7EotKey);
        var builder = GoldenPublicKey.RentBuilder();
        try
        {
            AppendV7EotKey(builder, state);
            return builder.ToString();
        }
        finally
        {
            GoldenPublicKey.ReturnBuilder(builder);
        }
    }

    private static void AppendV7EotKey(System.Text.StringBuilder builder, FairBotState state)
    {
        var own = state.Facts.Own;
        var weapon = Seat(state.FingerprintGame, own.PlayerId).Hero.Weapon;
        int weaponSpell = weapon == null ? 0 : PayloadRules.WeaponSpellDbfId(weapon);
        var hand = own.Hand;
        GoldenPublicKey.AppendTo(builder, state);
        builder.Append('|').Append(weaponSpell).Append('|');
        for (int i = 0; i < hand.Count; i++)
        {
            if (i != 0) builder.Append(';');
            var card = hand[i];
            builder.Append(card.CardId).Append(':').Append(card.Cost).Append(':')
                .Append(card.Tags.GetValueOrDefault(GameTag.TAG_SCRIPT_DATA_NUM_1));
        }
    }

    // Compare the canonical bytes after the hash check.
    internal sealed class AutoEndpointKey : IEquatable<AutoEndpointKey>
    {
        private readonly byte[] bytes;
        private readonly string text;
        private readonly int world, hash;

        internal AutoEndpointKey(string text, int world = -1)
        {
            this.text = text;
            this.world = world;
            hash = HashCode.Combine(world, StringComparer.Ordinal.GetHashCode(text));
        }

        internal AutoEndpointKey(byte[] bytes, int world)
        {
            this.bytes = bytes;
            this.world = world;
            var code = new HashCode();
            code.Add(world);
            code.AddBytes(bytes);
            hash = code.ToHashCode();
        }

        public override int GetHashCode() => hash;
        public override bool Equals(object other) => Equals(other as AutoEndpointKey);
        public bool Equals(AutoEndpointKey other) => ReferenceEquals(this, other) || other != null &&
            hash == other.hash && world == other.world &&
            (bytes == null ? other.bytes == null && StringComparer.Ordinal.Equals(text, other.text)
                : other.bytes != null && bytes.AsSpan().SequenceEqual(other.bytes));
    }

    internal static Action<AutoEndpointKey, string> ObserveEndpointKey;
    internal static Action<AutoEndpointKey, string> ObserveFullEndpointKey;

    private static AutoEndpointKey FastV7EotKey(FairBotState state, int world = -1, EndpointCardInterner cards = null)
    {
        using var timing = SearchPhaseTiming.Measure(SearchPhaseTiming.Phase.V7EotKey);
        var key = EndpointKeyWriter.Encode(state, world, cards);
        fastPathAudit?.Endpoint(key, state, world);
        if (ObserveEndpointKey is { } observe)
        {
            string legacy = V7EotKey(state);
            if (world >= 0) legacy = $"{world}|{legacy}";
            observe(key, legacy);
            ObserveFullEndpointKey?.Invoke(cards == null ? key : EndpointKeyWriter.Encode(state, world), legacy);
        }
        return key;
    }

    private static T TryV7Simulation<T>(Func<T> simulate) where T : class
    {
        try { return simulate(); }
        catch (Exception error) when (error is not OutOfMemoryException) { return null; }
    }

    private static float V7TerminalScore(FairBotState state, float magnitude) => state.OwnPlayState switch
    {
        PlayState.WON => magnitude,
        PlayState.LOST => -magnitude,
        _ => 0
    };

    private static PlayerTask[] V7FilterActions(List<PlayerTask> legal, FairFacts facts, bool hasPendingChoice)
    {
        if (hasPendingChoice || legal.Count <= 1) return legal.ToArray();

        var descriptors = new BotAction[legal.Count];
        for (int i = 0; i < legal.Count; i++) descriptors[i] = BotAction.From(legal[i]);
        var filtered = TurnBeam.FilterLegalActions(facts, descriptors);
        if (ReferenceEquals(filtered, descriptors) || filtered.Length == 0) return legal.ToArray();
        var first = new Dictionary<BotAction, int>(descriptors.Length);
        for (int i = 0; i < descriptors.Length; i++) first.TryAdd(descriptors[i], i);
        var result = new PlayerTask[filtered.Length];
        for (int i = 0; i < result.Length; i++) result[i] = legal[first[filtered[i]]];
        return result;
    }

    private static V7StoneNet.ActionInput DescribeV7Action(PlayerTask task)
    {
        var controller = task.Controller;
        var source = task.Source;
        var target = task.ActionTarget;
        if (task.PlayerTaskType == PlayerTaskType.HERO_POWER) source ??= controller.Hero.HeroPower;
        if (task.PlayerTaskType == PlayerTaskType.HERO_ATTACK) source ??= controller.Hero;
        if (task is ChooseTask choice)
        {
            if (controller.Choice is { SourceId: > 0 } pending)
                controller.Game.IdEntityDic.TryGetValue(pending.SourceId, out source);
            if (choice.Choices.Count == 1)
                controller.Game.IdEntityDic.TryGetValue(choice.Choices[0], out target);
        }

        string kind = task.PlayerTaskType == PlayerTaskType.ACTIVATE_LOCATION
            ? "LOCATION" : task.PlayerTaskType.ToString();
        return new V7StoneNet.ActionInput(kind, source?.Card.Id ?? "", target?.Card.Id ?? "",
            task.ChooseOne, (task as PlayCardTask)?.ZonePosition ?? -1, target is Hero);
    }

    private static int V7Select(float[] logits, double temperature, Random random)
    {
        int best = 0;
        for (int i = 1; i < logits.Length; i++)
            if (logits[i] > logits[best]) best = i;
        if (temperature <= 0) return best;

        Span<double> weights = logits.Length <= 256 ? stackalloc double[logits.Length] : new double[logits.Length];
        double total = 0;
        for (int i = 0; i < logits.Length; i++)
            total += weights[i] = Math.Exp(((double)logits[i] - logits[best]) / temperature);
        double draw = random.NextDouble() * total;
        for (int i = 0; i < weights.Length; i++)
            if ((draw -= weights[i]) < 0) return i;
        return best;
    }

    private static double V7LogProb(float[] logits, int chosen)
    {
        double max = logits.Max();
        double sum = 0;
        foreach (float logit in logits) sum += Math.Exp(logit - max);
        return logits[chosen] - max - Math.Log(sum);
    }

    private static bool IsV7FaceAttack(PlayerTask task, int heroId) =>
        task.PlayerTaskType is PlayerTaskType.MINION_ATTACK or PlayerTaskType.HERO_ATTACK
        && task.ActionTarget?.Id == heroId;

    private static bool ResolveCthun(Game game, int actor, int source, string ability, int target)
    {
        var owner = Seat(game, actor);
        if (!OldGodRules.Activate(owner, (Minion)game.IdEntityDic[source])) return false;
        var choice = game.GetPendingDecisions().Single(d => d.ControllerId == owner.Id);
        int id = choice.Options.Single(o => game.IdEntityDic[o.EntityId].Card.Id == ability).EntityId;
        if (!game.TryAnswer(new DecisionAnswer(choice.Id, owner.Id, [id]), out _)) return false;
        if (owner.Choice == null) return true;
        if (ability is not ("BE_013t6" or "BE_013t3")) return false;
        var glare = game.GetPendingDecisions().Single(d => d.ControllerId == owner.Id);
        return glare.Options.Any(o => o.EntityId == target) &&
            game.TryAnswer(new DecisionAnswer(glare.Id, owner.Id, [target]), out _) && owner.Choice == null;
    }

    private static int V7Lethal(Game game, int actor, PlayerTask[] legal, int milliseconds, bool deterministicSearch = false)
    {
        const int attacksPerCandidate = 16;
        // A normal board has at most seven minion attackers plus the hero.
        int attemptsLeft = 8 * attacksPerCandidate;
        long started = deterministicSearch ? 0 : Stopwatch.GetTimestamp();
        var own = Seat(game, actor);
        var enemy = own.Opponent;
        if (own.Choice != null || enemy.SecretZone.Any(c => c.IsSecret)
            || enemy.Hero[GameTag.IMMUNE] != 0) return -1;

        int heroId = enemy.Hero.Id;
        int fatigueCandidate = -1;
        var candidates = Enumerable.Range(0, legal.Length)
            .Where(i => IsV7FaceAttack(legal[i], heroId))
            .OrderByDescending(i => (legal[i].Source as ICharacter ?? own.Hero).AttackDamage)
            .ToArray();
        foreach (int candidate in candidates)
        {
            if (BudgetSpent()) break;
            var first = BotAction.From(legal[candidate]);
            var copy = game.CloneExact();
            var task = Simulation.Legal(copy).FirstOrDefault(t => first.Equals(BotAction.From(t)));
            bool attacked = false;
            for (int attacks = 0; task != null && attacks < attacksPerCandidate && !BudgetSpent(); attacks++)
            {
                if (deterministicSearch) attemptsLeft--;
                attacked = Simulation.Process(copy, task);
                if (!attacked) break;
                if (copy.State == State.COMPLETE)
                {
                    if (Winner(copy) == actor) return candidate;
                    break;
                }
                if (copy.CurrentPlayer.PlayerId != actor || copy.CurrentPlayer.Choice != null) break;
                task = Simulation.Legal(copy).Where(t => IsV7FaceAttack(t, heroId))
                    .MaxBy(t => (t.Source as ICharacter ?? t.Controller.Hero).AttackDamage);
            }
            if (fatigueCandidate < 0 && attacked && WinsByFatigueEndTurn(copy, clone: false))
                fatigueCandidate = candidate;
        }
        if (fatigueCandidate >= 0) return fatigueCandidate;
        if (FatigueEndTurnPlausible(game))
        {
            int endIdx = Array.FindIndex(legal, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
            if (endIdx >= 0 && WinsByFatigueEndTurn(game, clone: true)) return endIdx;
        }
        for (int i = 0; i < legal.Length && !BudgetSpent(); i++)
        {
            if (legal[i].PlayerTaskType != PlayerTaskType.ACTIVATE_OLD_GOD ||
                legal[i].Source is not Minion body || body.Card.Id != "BE_013") continue;
            int used = OldGodRules.UsedAbilities(body);
            if ((used & 1) != 0) continue;
            if (Wins(body.Id, ["BE_013t1"], 0)) return i;
            int missing = 15 ^ CthunRules.Progress(own);
            if (body.NumAttacksThisTurn != 0 || missing is not (2 or 4 or 8) || (used & missing) != 0) continue;
            string first = missing switch { 2 => "BE_013t2", 4 => "BE_013t6", _ => "BE_013t4" };
            var targets = missing == 4 ? CthunRules.LiveGlareTargets(game, own) : [];
            foreach (int target in targets.Select(t => t.Id).DefaultIfEmpty())
                if (Wins(body.Id, [first, "BE_013t1"], target)) return i;
        }
        return -1;

        bool FatigueEndTurnPlausible(Game state)
        {
            if (state.State != State.RUNNING || state.CurrentPlayer.PlayerId != actor || state.CurrentPlayer.Choice != null)
                return false;
            var opp = state.CurrentPlayer.Opponent;
            return opp.DeckZone.Count == 0 && (long)opp.Hero.Health + opp.Hero.Armor
                <= (long)Math.Max(0, opp.Hero.Fatigue) + 1;
        }

        bool WinsByFatigueEndTurn(Game state, bool clone)
        {
            if (!FatigueEndTurnPlausible(state) || BudgetSpent()) return false;
            if (deterministicSearch) attemptsLeft--;
            var target = clone ? state.CloneExact(history: false) : state;
            var pass = Simulation.Legal(target).FirstOrDefault(t => t.PlayerTaskType == PlayerTaskType.END_TURN);
            return pass != null && Simulation.Process(target, pass) && target.State == State.COMPLETE && Winner(target) == actor;
        }

        bool Wins(int source, string[] abilities, int target)
        {
            try
            {
                int runs = enemy.BoardZone.Any(m => !m.IsDead && !m.Untouchable) ? 4 : 1;
                for (int seed = 1; seed <= runs; seed++)
                {
                    if (BudgetSpent()) return false;
                    var copy = game.CloneExact(history: false);
                    copy.SetRandomSeed(seed);
                    foreach (string ability in abilities)
                    {
                        if (BudgetSpent()) return false;
                        if (deterministicSearch) attemptsLeft--;
                        if (!ResolveCthun(copy, actor, source, ability, target)) return false;
                        if (copy.State == State.COMPLETE) break;
                    }
                    for (int n = 0; n < attacksPerCandidate && copy.State == State.RUNNING &&
                        copy.CurrentPlayer.PlayerId == actor && copy.CurrentPlayer.Choice == null && !BudgetSpent(); n++)
                    {
                        var attack = Simulation.Legal(copy).Where(t => IsV7FaceAttack(t, heroId))
                            .MaxBy(t => (t.Source as ICharacter ?? t.Controller.Hero).AttackDamage);
                        if (attack == null) break;
                        if (deterministicSearch) attemptsLeft--;
                        if (!Simulation.Process(copy, attack)) break;
                    }
                    if (copy.State != State.COMPLETE && WinsByFatigueEndTurn(copy, clone: false)) continue;
                    if (copy.State != State.COMPLETE || Winner(copy) != actor) return false;
                }
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException) { return false; }
        }

        bool BudgetSpent() => deterministicSearch ? attemptsLeft == 0
            : Stopwatch.GetElapsedTime(started).TotalMilliseconds >= milliseconds;
    }

    private static Dictionary<string, string> V7Options(string[] args) => args.Select(arg => arg.Split('=', 2))
        .ToDictionary(pair => pair[0], pair => pair.Length == 2 ? pair[1]
            : throw new ArgumentException($"Expected key=value: {pair[0]}"), StringComparer.OrdinalIgnoreCase);

    private static string V7Required(Dictionary<string, string> options, string key) =>
        options.TryGetValue(key, out string value) && !string.IsNullOrWhiteSpace(value)
            ? value : throw new ArgumentException($"Missing {key}=PATH.");

    private static int V7Int(Dictionary<string, string> options, string key, int fallback) =>
        options.TryGetValue(key, out string value) ? int.Parse(value, CultureInfo.InvariantCulture) : fallback;

    private static double V7Double(Dictionary<string, string> options, string key, double fallback) =>
        options.TryGetValue(key, out string value) ? double.Parse(value, CultureInfo.InvariantCulture) : fallback;

    private static string V7Path(string path) => File.Exists(path) ? path : Path.Combine("exp", path);

    private static string V7DeckPath(Dictionary<string, string> options, string fallback) =>
        options.GetValueOrDefault("decks") ?? V7Path(fallback);

    private static string V7Baseline(string model, string prefix) => string.Join("|", Enumerable.Range(0, 3)
        .Select(i => V7Path(Path.Combine("runs", model, $"{prefix}-s{i}.json"))));

    private static ImportedDeck[] V7ReadDecks(string path, ExperimentMeta meta)
    {
        var list = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(path))
            ?? throw new InvalidDataException($"{path}: expected a deck-name to deck-code dictionary.");
        var decks = new List<ImportedDeck>();
        const string primary = "\u9632\u6218";
        foreach (var (label, code) in list.OrderByDescending(pair => pair.Key == primary))
        {
            try { decks.Add(ImportedDeck.Parse(label, code, meta)); }
            catch (ArgumentException error) { Console.Error.WriteLine($"Skipped deck {label}: {error.Message}"); }
        }
        return decks.ToArray();
    }

    public static int AutoStoneDeckScheduleVerify(string[] args)
    {
        static void Reject(int first, int count, Dictionary<string, string> options)
        {
            try { ValidateDevSeedRange(first, count, options); }
            catch (ArgumentException) { return; }
            throw new InvalidOperationException($"Accepted invalid seed range {first}+{count}.");
        }

        Reject(-1, 1, []);
        Reject(7000000, 1, []);
        Reject(6999999, 2, []);
        Reject(7000000, 1, new() { ["allow_locked_test_seeds"] = "true" });
        ValidateDevSeedRange(6999999, 1, []);
        var unlocked = new Dictionary<string, string> { ["allow_locked_test_seeds"] = "1" };
        ValidateDevSeedRange(7000000, 1, unlocked);
        Reject(int.MaxValue, 2, unlocked);
        Reject(0, 0, unlocked);

        static int Check(int count)
        {
            int pairs = count * (count - 1);
            var decks = Enumerable.Range(0, count)
                .Select(i => new ImportedDeck(i.ToString(), "", default, null, [], null)).ToArray();
            var schedule = ReadDeckSchedule(new() { ["deck_schedule"] = "balanced" });
            if (ReadDeckSchedule([]) != DeckScheduleKind.Legacy || V7DeckPair(decks, 0) != (decks[0], decks[1]))
                throw new InvalidOperationException("Legacy deck schedule must remain the default.");
            var seen = new bool[20, pairs];
            var block = new int[pairs];
            var primary = new int[count];
            var opponent = new int[count];
            for (int seed = 0; seed < 20 * pairs; seed++)
            {
                var (p, o) = V7DeckPair(decks, seed, schedule);
                int own = Array.IndexOf(decks, p), other = Array.IndexOf(decks, o);
                int pair = own * (count - 1) + (other > own ? other - 1 : other);
                int cycle = seed / pairs + 1;
                if (own == other || other >= count || block[pair] == cycle || seen[seed % 20, pair])
                    throw new InvalidOperationException($"Duplicate or invalid pairing for N={count}, seed={seed}.");
                block[pair] = cycle;
                seen[seed % 20, pair] = true;
                if (seed < 10 * pairs && seed % 10 == 0)
                {
                    primary[own]++;
                    opponent[other]++;
                }
            }
            if (primary.Concat(opponent).Any(n => n != count - 1))
                throw new InvalidOperationException($"Unbalanced validation split for N={count}.");
            if (Enumerable.Range(6800000, pairs).Select(seed => V7DeckPair(decks, seed, schedule)).Distinct().Count() != pairs)
                throw new InvalidOperationException($"Incomplete pairing at the default development start for N={count}.");
            return pairs;
        }

        Check(2);
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            ordered_pairs_51 = Check(51), ordered_pairs_52 = Check(52), uniform_validation = true,
            split_residues = 20, seed_firewall = true, passed = true
        }));
        return 0;
    }

    private enum DeckScheduleKind { Legacy, Balanced }

    private static DeckScheduleKind ReadDeckSchedule(Dictionary<string, string> options) =>
        options.GetValueOrDefault("deck_schedule", "legacy").ToLowerInvariant() switch
        {
            "legacy" => DeckScheduleKind.Legacy,
            "balanced" => DeckScheduleKind.Balanced,
            _ => throw new ArgumentException("Expected deck_schedule=legacy or balanced.")
        };

    private static (int Primary, int Opponent) BalancedDeckPair(int seed, int count, int[] primarySubset = null)
    {
        int rows = primarySubset?.Length ?? count, cols = count - 1;
        long pairs = (long)rows * cols;
        // Block starts visit 10/gcd(P,10) residues mod 10. Rotate one slot after
        // each such orbit, covering all splits in 10P and both mod-20 halves in 20P.
        long index = (uint)seed;
        int block = (int)(index / pairs % 20);
        int gcd10 = (pairs % 2 == 0 ? 2 : 1) * (pairs % 5 == 0 ? 5 : 1);
        int gcd20 = pairs % 4 == 0 ? 2 * gcd10 : gcd10;
        int shift = block / (10 / gcd10);
        if (block >= 10 && pairs % 4 == 2) shift++; // Break the repeated parity of the second ten blocks.
        // Rotate inside groups of gcd(P,20), preserving full coverage from any group boundary.
        long slot = index % pairs - index % gcd20 + (index + shift) % gcd20;
        int row = (int)(slot / cols), col = (int)(slot % cols);
        // Mixed-radix Feistel. Each half-round adds a salted hash of the other digit
        // modulo its own radix, so the mapping remains bijective for composite sizes.
        for (uint round = 0; round < 3; round++)
        {
            row = (int)((row + Mix(col, 2 * round)) % rows);
            col = (int)((col + Mix(row, 2 * round + 1)) % cols);
        }
        int primary = primarySubset?[row] ?? row;
        return (primary, col < primary ? col : col + 1);

        static uint Mix(int digit, uint salt)
        {
            uint x = unchecked((uint)digit + 0x9e3779b9u * (salt + 1));
            x = unchecked((x ^ (x >> 16)) * 0x85ebca6bu);
            x = unchecked((x ^ (x >> 13)) * 0xc2b2ae35u);
            return x ^ (x >> 16);
        }
    }

    private static (ImportedDeck Primary, ImportedDeck Opponent) V7DeckPair(ImportedDeck[] decks, int seed,
        DeckScheduleKind schedule = DeckScheduleKind.Legacy, int[] primarySubset = null)
    {
        int count = decks.Length;
        if (schedule == DeckScheduleKind.Balanced)
        {
            var (own, other) = BalancedDeckPair(seed, count, primarySubset);
            return (decks[own], decks[other]);
        }
        int i = ((seed % count) + count) % count;
        int step = (int)(((long)(seed / count) * 7 + (long)seed * 3) % (count - 1));
        int offset = (step + count - 1) % (count - 1);
        int j = (i + 1 + offset) % count;
        if (primarySubset != null)
        {
            i = primarySubset[((seed % primarySubset.Length) + primarySubset.Length) % primarySubset.Length];
            if (decks[i].Label == decks[j].Label) j = (j + 1) % count;
        }
        return (decks[i], decks[j]);
    }

    private static StreamWriter V7Output(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        return File.CreateText(path);
    }

    public static int V7ExportCards(string[] args)
    {
        var options = V7Options(args);
        string path = V7Required(options, "out");
        var meta = ExperimentMeta.Load("black-empire");
        var decks = V7ReadDecks(V7DeckPath(options, "standard-decks-top50.json"), meta);
        var rows = Cards.All.Concat(Cards.AllStandard)
            .Concat(decks.SelectMany(deck => deck.Main.Append(deck.Hero)
                .Concat(deck.Sideboards.Values.SelectMany(ids => ids).Select(Cards.FromId))))
            .Where(card => !string.IsNullOrEmpty(card?.Id))
            .DistinctBy(card => card.Id, StringComparer.Ordinal)
            .OrderBy(card => card.Id, StringComparer.Ordinal)
            .Select(card => new
            {
                card.Id, card.Name, Text = card.Text ?? "", Type = card.Type.ToString(), Class = card.Class.ToString(),
                card.Cost, Atk = card.ATK, card.Health, Durability = card[GameTag.DURABILITY],
                Race = card.GetRawRace().ToString(), Rarity = card.Rarity.ToString(), Keywords = V7Keywords(card)
            }).ToArray();
        using var writer = V7Output(path);
        writer.WriteLine(JsonSerializer.Serialize(rows));
        Console.WriteLine(JsonSerializer.Serialize(new { cards = rows.Length, output = path }));
        return 0;
    }

    private static string[] V7Keywords(Card card)
    {
        var keywords = new List<string>();
        void Add(string name, bool has) { if (has) keywords.Add(name); }
        bool Tag(string name) => Enum.TryParse<GameTag>(name, out var tag) && card[tag] != 0;
        Add("Taunt", card.Taunt);
        Add("DivineShield", card.DivineShield);
        Add("Rush", card.Rush);
        Add("Charge", card.Charge);
        Add("Lifesteal", card.LifeSteal);
        Add("Reborn", Tag("REBORN"));
        Add("Windfury", card.Windfury);
        Add("Poisonous", card.Poisonous);
        Add("Stealth", card.Stealth);
        Add("Elusive", card.CantBeTargetedBySpells || Tag("ELUSIVE"));
        Add("Deathrattle", card.Deathrattle);
        Add("Battlecry", Tag("BATTLECRY"));
        Add("Discover", Tag("DISCOVER") || card.Text?.Contains("<b>Discover</b>", StringComparison.OrdinalIgnoreCase) == true);
        Add("Secret", card.IsSecret);
        Add("Spellpower", card.SpellPower > 0);
        Add("Freeze", card.Freeze || Tag("FREEZE"));
        Add("Tradeable", Tag("TRADEABLE"));
        Add("Location", card.Type == CardType.LOCATION);
        Add("ChooseOne", card.ChooseOne);
        Add("Combo", card.Combo);
        Add("Overload", card.HasOverload);
        Add("Quest", card.IsQuest);
        Add("Echo", card.Echo);
        return keywords.ToArray();
    }

    private static PlayerTask V7FastGolden(Game game, int actor, ImportedDeck deck, GoldenPilot pilot, List<PlayerTask> legal)
    {
        if (legal.Count == 1) return legal[0];
        if (game.Step == Step.BEGIN_MULLIGAN) return GoldenMulliganTask(game, actor, deck, pilot, legal);
        // In rollout mode Golden uses its mulligan/rewind policies and the live engine's search-free move scoring.
        return BotDriver.Forced(game, legal, out _, pilot.Options) ?? OpeningQuest(game, legal) ?? LocalBot.Choose(legal);
    }

    public static int V7PpoRollout(string[] args)
    {
        var options = V7Options(args);
        var seeds = ReadGameSeeds(options, 1);
        int games = seeds.Games;
        var schedule = ReadDeckSchedule(options);
        var model = LoadV7Evaluator(V7Required(options, "model"));
        using var modelLifetime = model as IDisposable;
        string opponentSpec = options.GetValueOrDefault("opp_model", "self");
        bool selfPlay = string.Equals(opponentSpec, "self", StringComparison.OrdinalIgnoreCase);
        bool golden = string.Equals(opponentSpec, "golden", StringComparison.OrdinalIgnoreCase);
        bool v6fast = string.Equals(opponentSpec, "v6fast", StringComparison.OrdinalIgnoreCase);
        var opponentModel = golden || v6fast ? null : selfPlay ? model : LoadV7Evaluator(opponentSpec);
        using var opponentLifetime = selfPlay ? null : opponentModel as IDisposable;
        int lethalMs = V7Int(options, "lethal_ms", 0), workers = V7Int(options, "workers", Environment.ProcessorCount);
        double temperature = V7Double(options, "temp", 1);
        if (lethalMs < 0 || workers < 1 || !double.IsFinite(temperature))
            throw new ArgumentException("Expected lethal_ms >= 0, workers >= 1 and finite temp.");

        var meta = ExperimentMeta.Load("black-empire");
        var decks = V7ReadDecks(V7DeckPath(options, "standard-decks-top50.json"), meta);
        if (decks.Length < 2) throw new ArgumentException("V7 rollouts need at least two decks.");
        var brain = v6fast ? V7SearchBrain(options) : new BrainOptions();
        MetaPlaySettings settings = null;
        if (v6fast)
        {
            V7Required(options, "opp_unistone");
            InstallPool(decks);
            settings = V7SearchOpponent(options, brain, "fast");
        }
        using var output = V7Output(V7Required(options, "out"));
        var timer = Stopwatch.StartNew();
        int valid = 0, errors = 0;
        long totalSteps = 0;
        Parallel.For(0, games, new ParallelOptions { MaxDegreeOfParallelism = workers }, index =>
        {
            int seed = seeds.At(index / 2), seat = index % 2 + 1;
            V7Game result;
            string line;
            try
            {
                var (primary, opponent) = V7DeckPair(decks, seed, schedule);
                var steps = new List<V7Step>();
                var learner = new V7SeatPolicy(model, seed, seat, primary, opponent, temperature, lethalMs, steps);
                int winner, turns;
                if (v6fast)
                {
                    var match = V7PlaySearchMatch(primary, opponent, seat, seed, meta, settings, brain, learner);
                    (winner, turns) = (match.Winner, match.Turns);
                }
                else
                {
                    var game = CreateGame(primary, opponent, seat, seed, meta);
                    var other = golden ? null : new V7SeatPolicy(opponentModel, seed, 3 - seat, opponent, primary,
                        temperature, lethalMs, selfPlay ? steps : null);
                    var pilot = golden ? BuildCleanGolden(opponent, brain) : null;
                    for (int step = 0; game.State != State.COMPLETE; step++)
                    {
                        var legal = Legal(game, step);
                        int actor = legal[0].Controller.PlayerId;
                        var task = actor == seat ? learner.Choose(game, legal)
                            : golden ? V7FastGolden(game, actor, opponent, pilot, legal) : other.Choose(game, legal);
                        Apply(game, task);
                    }
                    (winner, turns) = (Winner(game), game.Turn);
                }
                result = new V7Game(seed, seat, primary.Label, opponent.Label, winner, turns, steps.ToArray());
                line = JsonSerializer.Serialize(result);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"seed {seed} seat {seat}: {error.GetType().Name}: {error.Message}");
                Interlocked.Increment(ref errors);
                return;
            }

            lock (output)
            {
                output.WriteLine(line);
                output.Flush();
            }
            if (result.Winner < 0) Interlocked.Increment(ref errors);
            else
            {
                Interlocked.Increment(ref valid);
                Interlocked.Add(ref totalSteps, result.Steps.Length);
            }
        });
        output.Flush();
        double seconds = timer.Elapsed.TotalSeconds;
        Console.WriteLine(JsonSerializer.Serialize(new { games, valid, errors, totalSteps, seconds, gamesPerSec = games / seconds }));
        return valid > 0 ? 0 : 1;
    }

    public static int V7ExpertCollect(string[] args)
    {
        var options = V7Options(args);
        string uniSpec = V7Required(options, "unistone");
        string outPath = V7Required(options, "out");
        var seeds = ReadGameSeeds(options, 1);
        int workers = V7Int(options, "workers", Math.Min(4, Environment.ProcessorCount));
        if (workers < 1) throw new ArgumentException("Expected workers >= 1.");
        int games = seeds.Games;
        var schedule = ReadDeckSchedule(options);
        var meta = ExperimentMeta.Load("black-empire");
        var decks = V7ReadDecks(V7Path(options.GetValueOrDefault("decks", "standard-decks-top50.json")), meta);
        if (decks.Length < 2) throw new ArgumentException("V7 expert collection needs at least two decks.");
        InstallPool(decks);

        var brain = new BrainOptions(replyPrior: ReplyPrior.Inferred, inferenceFloor: 0.15,
            excludedDecks: LocalDecks.PlayerCoreStarterDecks.Select(d => d.Id));
        var uniPaths = uniSpec.Split('|', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        var settings = new MetaPlaySettings(MetaEns: null, HMix: V7Double(options, "hmix", 0.35),
            NnScale: V7Double(options, "nscale", 55), ReplyMode: options.GetValueOrDefault("sreply", "minimax"),
            UseMulligan: options.GetValueOrDefault("mull", "1") == "1", TfEns: null,
            TfBlend: V7Double(options, "tf_blend", 0.85),
            Budget: ResolveSearchBudget(options.GetValueOrDefault("budget", "medium"), brain),
            LlmBundle: null, MctsCfg: null, UniEns: UniStoneEnsemble.Load(string.Join("|", uniPaths.Select(V7Path))));

        using var output = V7Output(outPath);
        var timer = Stopwatch.StartNew();
        int valid = 0;
        long totalSteps = 0;
        Parallel.For(0, games, new ParallelOptions { MaxDegreeOfParallelism = workers }, index =>
        {
            int seed = seeds.At(index / 2), seat = index % 2 + 1;
            var steps = new List<V7Step>();
            string line;
            try
            {
                var (primary, opponent) = V7DeckPair(decks, seed, schedule);
                var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
                V7Observation[] observations = [new(seed, 1, deck1, deck2), new(seed, 2, deck2, deck1)];
                var match = MetaPlayMatch(deck1, deck2, seed, meta, settings, settings, 0, 0, false, false, brain,
                    observeDecision: (game, legal, task) =>
                    {
                        if (game.Step == Step.BEGIN_MULLIGAN || legal.Count < 2) return;
                        var controller = task.Controller;
                        int actor = controller.PlayerId;
                        int secretCount = controller.Opponent.SecretZone.Count(card => card.IsSecret);
                        var observation = observations[actor - 1];
                        var facts = observation.Observe(game, controller, secretCount);
                        var kept = V7FilterActions(legal, facts, controller.Choice != null);
                        if (kept.Length < 2) kept = legal.ToArray();

                        var chosen = BotAction.From(task);
                        int chosenIdx = Array.FindIndex(kept, candidate => chosen.Equals(BotAction.From(candidate)));
                        if (chosenIdx < 0)
                        {
                            chosenIdx = kept.Length;
                            kept = [.. kept, task];
                        }

                        var sample = observation.Sample(game, controller, secretCount, facts);
                        steps.Add(new V7Step(actor, game.Turn, sample, Array.ConvertAll(kept, DescribeV7Action),
                            chosenIdx, OldLogProb: 0, OldValueProb: 0.5));
                    });
                if (match.Winner < 0) return;
                line = JsonSerializer.Serialize(new V7Game(seed, seat, primary.Label, opponent.Label,
                    match.Winner, match.Turns, steps.ToArray()));
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"seed {seed} seat {seat}: {error.GetType().Name}: {error.Message}");
                return;
            }

            lock (output)
            {
                output.WriteLine(line);
                output.Flush();
            }
            Interlocked.Increment(ref valid);
            Interlocked.Add(ref totalSteps, steps.Count);
        });
        int errors = games - valid;
        double seconds = timer.Elapsed.TotalSeconds;
        Console.WriteLine(JsonSerializer.Serialize(new { games, valid, errors, totalSteps, seconds, gamesPerSec = games / seconds }));
        return valid > 0 ? 0 : 1;
    }

    private static void ValidateDevSeedRange(int first, int count, Dictionary<string, string> options)
    {
        long end = checked((long)first + count);
        if (count < 1 || end - 1 > int.MaxValue)
            throw new ArgumentException("Expected a nonempty seed range within Int32.");
        string allow = options.GetValueOrDefault("allow_locked_test_seeds", "0");
        if (allow is not ("0" or "1")) throw new ArgumentException("Expected allow_locked_test_seeds=0 or 1.");
        if (allow != "1" && (first < 0 || end > 7000000))
            throw new ArgumentException($"Seeds [{first}, {end}) must be in [0, 7000000) unless allow_locked_test_seeds=1.");
    }

    private sealed record GameSeeds(int First, int Games, int[] Explicit)
    {
        public int At(int index) => Explicit == null ? First + index : Explicit[index];
    }

    private static GameSeeds ReadGameSeeds(Dictionary<string, string> options, int defaultCount)
    {
        if (options.TryGetValue("seed_list", out string value))
        {
            if (options.ContainsKey("seeds")) throw new ArgumentException("Use either seed_list or seeds.");
            var list = value.Split(',', StringSplitOptions.TrimEntries).Select(token =>
            {
                if (!int.TryParse(token, NumberStyles.Integer, CultureInfo.InvariantCulture, out int seed))
                    throw new ArgumentException($"Invalid seed_list entry: {token}.");
                ValidateDevSeedRange(seed, 1, options);
                return seed;
            }).ToArray();
            return new GameSeeds(list[0], checked(2 * list.Length), list);
        }
        int first = V7Int(options, "first", 6800000), count = V7Int(options, "seeds", defaultCount);
        ValidateDevSeedRange(first, count, options);
        if (count > int.MaxValue / 2) throw new ArgumentException("Too many seeds for two games per seed.");
        return new GameSeeds(first, 2 * count, null);
    }

    private sealed record V7DuelGame(int Seed, int Seat, string Primary, string Opponent, int Winner, int Turns,
        int V7Steps, double? AvgV7StepMs, [property: System.Text.Json.Serialization.JsonIgnore] long DecisionTicks);

    private static BrainOptions V7SearchBrain(Dictionary<string, string> options)
        => new(replyPrior: ReplyPrior.Inferred, inferenceFloor: V7Double(options, "floor", 0.15),
            excludedDecks: LocalDecks.PlayerCoreStarterDecks.Select(d => d.Id));

    private static MetaPlaySettings V7SearchOpponent(Dictionary<string, string> options, BrainOptions brain,
        string defaultBudget)
    {
        options.TryAdd("opp_tf_blend", "0.85");
        options.TryAdd("opp_hmix", "0.35");
        options.TryAdd("opp_nscale", "55");
        options.TryAdd("opp_sreply", "minimax");
        options.TryAdd("opp_mull", "1");
        return ReadMetaPlaySettings(options, opponent: true, logSamples: false, brain, defaultBudget);
    }

    private static MetaGame V7PlaySearchMatch(ImportedDeck primary, ImportedDeck opponent, int seat, int seed,
        ExperimentMeta meta, MetaPlaySettings settings, BrainOptions brain, V7SeatPolicy learner)
        => MetaPlayMatch(seat == 1 ? primary : opponent, seat == 1 ? opponent : primary, seed, meta,
            seat == 1 ? null : settings, seat == 1 ? settings : null, 0, 0, false, false, brain,
            (game, _, legal) => learner.Choose(game, legal), seat);

    public static int V7Duel(string[] args)
    {
        var options = V7Options(args);
        var seeds = ReadGameSeeds(options, 50);
        int games = seeds.Games;
        var schedule = ReadDeckSchedule(options);
        var model = LoadV7Evaluator(V7Required(options, "model"));
        using var modelLifetime = model as IDisposable;
        int lethalMs = V7Int(options, "lethal_ms", 15);
        int workers = V7Int(options, "workers", Math.Min(4, Environment.ProcessorCount));
        if (lethalMs < 0 || workers < 1) throw new ArgumentException("Expected lethal_ms >= 0 and workers >= 1.");
        var search = new V7SearchOptions(V7Int(options, "beam_w", 0), V7Int(options, "beam_k", 4),
            V7Int(options, "reply_top", 4), V7Int(options, "reply_w", 2));
        if (search.BeamWidth < 0 || search.BeamWidth > int.MaxValue / 12 || search.BeamActions < 0
            || search.BeamWidth > 0 && search.BeamActions == 0 || search.ReplyTop < 0 || search.ReplyWorlds < 0)
            throw new ArgumentException("Expected beam_w >= 0 with a representable node cap, beam_k >= 1 when enabled, and nonnegative reply options.");
        var meta = ExperimentMeta.Load("black-empire");
        var decks = V7ReadDecks(V7DeckPath(options, "standard-decks-top50.json"), meta);
        if (decks.Length < 2) throw new ArgumentException("V7 duels need at least two decks.");
        InstallPool(decks);

        var brain = V7SearchBrain(options);
        options.TryAdd("opp_meta_spec", V7Baseline("p3702-net-v5-full", "meta"));
        options.TryAdd("opp_tf", V7Baseline("p3702-tf-v5-full", "tf"));
        var settings = V7SearchOpponent(options, brain, "medium");
        var timer = Stopwatch.StartNew();
        using var output = V7Output(options.GetValueOrDefault("out", "games.jsonl"));
        var results = new V7DuelGame[games];
        Parallel.For(0, games, new ParallelOptions { MaxDegreeOfParallelism = workers }, i =>
        {
            int seed = seeds.At(i / 2), seat = i % 2 + 1;
            var (primary, opponent) = V7DeckPair(decks, seed, schedule);
            var policy = new V7SeatPolicy(model, seed, seat, primary, opponent, 0, lethalMs, search: search);
            int winner = -1, turns = 0;
            try
            {
                var match = V7PlaySearchMatch(primary, opponent, seat, seed, meta, settings, brain, policy);
                winner = match.Winner;
                turns = match.Turns;
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"seed {seed} seat {seat}: {error.GetType().Name}: {error.Message}");
            }
            var result = new V7DuelGame(seed, seat, primary.Label, opponent.Label, winner, turns, policy.DecisionCount,
                Latency(policy.DecisionTicks, policy.DecisionCount), policy.DecisionTicks);
            results[i] = result;
            lock (output)
            {
                output.WriteLine(JsonSerializer.Serialize(result));
                output.Flush();
            }
        });

        int[] valid = new int[3], wins = new int[3], draws = new int[3];
        long totalTicks = 0, totalDecisions = 0;
        foreach (var result in results)
        {
            totalTicks += result.DecisionTicks;
            totalDecisions += result.V7Steps;
            if (result.Winner < 0) continue;
            valid[result.Seat]++;
            if (result.Winner == result.Seat) wins[result.Seat]++;
            if (result.Winner == 0) draws[result.Seat]++;
        }
        int validGames = valid.Sum();
        double? avgDecisionMs = Latency(totalTicks, totalDecisions);
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            games, valid = validGames, errors = games - validGames, wins = wins.Sum(), draws = draws.Sum(),
            winrate = Rate(wins.Sum(), validGames), S1 = SeatStats(1), S2 = SeatStats(2),
            avgDecisionMs, avgV7StepMs = avgDecisionMs, v7Steps = totalDecisions, seconds = timer.Elapsed.TotalSeconds
        }));
        return validGames == games ? 0 : 1;

        object SeatStats(int seat) => new
        {
            games = valid[seat], wins = wins[seat], draws = draws[seat], winrate = Rate(wins[seat], valid[seat])
        };
        static double? Rate(int wins, int total) => total == 0 ? null : (double)wins / total;
        static double? Latency(long ticks, long decisions) => decisions == 0 ? null
            : 1000.0 * ticks / Stopwatch.Frequency / decisions;
    }
}
