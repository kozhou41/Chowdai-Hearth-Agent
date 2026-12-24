using System.Text.Json;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private sealed record AutoTruncOppContext(ExperimentMeta Meta, BrainOptions Brain, MetaPlaySettings OppSettings)
    {
        public static AutoTruncOppContext Create(AutoSearchOptions search, Dictionary<string, string> options, AutoRun run) =>
            search.ReplyMode != "trunc_crn" || search.TruncOpp == "self" ? null :
                new(run.Meta, run.Brain, CreateTruncOppSettings(search.TruncOpp, search.TruncOppBudget, options, run.Brain));
    }

    private static void PlayTruncatedRollout(Game game, AutoMatchTrace trace, int seed, int rootTurn, int plies,
        IAutoStoneEvaluator model, AutoSearchOptions search, double temperature,
        ImportedDeck deck1, ImportedDeck deck2, ExperimentMeta meta = null, BrainOptions brain = null,
        MetaPlaySettings p1 = null, MetaPlaySettings p2 = null,
        AutoV63Context v63 = null)
    {
        if (game.State == State.COMPLETE) return;
        long stopTurn = (long)rootTurn + 1 + plies;
        int steps = 0;
        AutoStoneSeatPolicy Policy(int seat, ImportedDeck deck) =>
            new(model, seed, seat, deck, temperature, 0, search, trace, 0, 4, v63);
        AutoStoneSeatPolicy[] policies = [null, p1 == null ? Policy(1, deck1) : null, p2 == null ? Policy(2, deck2) : null];
        int externalSeat = (p1 == null) == (p2 == null) ? 0 : p1 == null ? 1 : 2;
        SrbPlayMatch(meta, brain, game, trace, seed, deck1, deck2, p1, p2, externalSeat,
            (live, actor, legal) => policies[actor].Choose(live, legal, false),
            (live, legal, task) => ComboApply(live, trace, legal, task),
            stopAtBoundary: live => live.Turn >= stopTurn || steps++ >= 160);
    }

    private static Game TruncatedFairWorld(FairBotState view, ImportedDeck ownDeck, int seat, int seed)
    {
        var game = World(view, ownDeck, null, seat, seed, prior: "pool");
        var opponent = Seat(game, 3 - seat);
        if (opponent.Choice?.Choices.Any(id => !game.IdEntityDic.TryGetValue(id, out _)) == true)
            throw new NotSupportedException("Private historical choice offers are unavailable in a fair view.");
        game.Reseed(Salt(seed, 9973, 1));
        return game;
    }

    private static void PlayTruncatedFairRollout(Game game, AutoMatchTrace trace, int seed, int rootTurn, int plies,
        IAutoStoneEvaluator model, AutoSearchOptions search, double temperature, int seat, ImportedDeck deck,
        AutoTruncOppContext opponent)
    {
        var sampledDeck = opponent?.OppSettings == null ? null : SampledRolloutDeck(game, 3 - seat);
        PlayTruncatedRollout(game, trace, seed, rootTurn, plies, model, search, temperature,
            seat == 1 ? deck : sampledDeck, seat == 2 ? deck : sampledDeck, opponent?.Meta, opponent?.Brain,
            seat == 1 ? null : opponent?.OppSettings, seat == 2 ? null : opponent?.OppSettings);
    }

    private sealed class TruncatedLeaves(double[] outcomes, string evaluation = "v")
    {
        private readonly List<(int Index, AutoState State, AutoEvent[] History)> pending = [];

        public void Add(int index, Game game, AutoMatchTrace trace, int seat, Func<double> staticLogit = null)
        {
            if (game.State == State.COMPLETE)
            {
                double outcome = SrbOutcome(Winner(game), seat);
                outcomes[index] = evaluation == "v_logit" ? 12 * outcome - 6 : outcome;
            }
            else if (evaluation == "v63_static")
                outcomes[index] = ScoreToProb(staticLogit());
            else
            {
                var (state, history) = SrbEncode(game, trace, seat);
                pending.Add((index, state, history));
            }
        }

        public void Evaluate(IAutoStoneEvaluator model)
        {
            if (pending.Count == 0) return;
            var values = model.EvaluateValues(pending.Select(item => item.State).ToArray(),
                pending.Select(item => item.History).ToArray());
            for (int i = 0; i < pending.Count; i++)
                outcomes[pending[i].Index] = evaluation == "v_logit"
                    ? Math.Clamp(values[i], -6, 6) : ScoreToProb(values[i]);
        }
    }

    private sealed partial class AutoStoneSeatPolicy
    {
        public static void VerifyTruncatedCrn(Game original, ImportedDeck deck1, ImportedDeck deck2, BrainOptions brain)
        {
            var budget = ResolveSearchBudget("trunc_fast", brain);
            if (budget.TurnNodes != 1200 || budget.PlanNodes != 300 || budget.LethalNodes != 60 ||
                budget.ReplyK != 2 || budget.ReplyL != 1 || budget.ReplyR != 24 || budget.OwnBeamWidth != 4 ||
                !budget.Dedupe || budget.TurnSearchSeconds != 0.6 || budget.TurnWallSeconds != 1.0 || budget.Brain != brain)
                throw new InvalidOperationException("Unexpected trunc_fast budget.");

            var game = original.CloneExact(history: true);
            var trace = new AutoMatchTrace(17, deck1, deck2, brain, false, false);
            PlayerTask[] legal;
            int power;
            do
            {
                trace.BeforeDecision(game);
                legal = Legal(game, 0).ToArray();
                power = Array.FindIndex(legal, task => task.PlayerTaskType == PlayerTaskType.HERO_POWER);
                if (power < 0) ComboApply(game, trace, legal.ToList(), legal.Single(task => task.PlayerTaskType == PlayerTaskType.END_TURN));
            } while (power < 0 && game.Turn <= 8);
            if (power < 0) throw new InvalidOperationException("Expected a legal hero power for the rollout fixture.");

            int seat = game.CurrentPlayer.PlayerId, rootTurn = game.Turn;
            var own = seat == 1 ? deck1 : deck2;
            PlayerTask[] actions = [legal.Single(task => task.PlayerTaskType == PlayerTaskType.END_TURN), legal[power]];
            var search = AutoSearch(new Dictionary<string, string>
            {
                ["reply_mode"] = "trunc_crn", ["rollout_k"] = "2", ["trunc_worlds"] = "2"
            });
            if (search.TruncLethalK != 0 || search.TruncOpp != "self" ||
                search.TruncOppBudget != "trunc_fast" || search.TruncMargin != 0)
                throw new InvalidOperationException("Unexpected trunc_crn defaults.");
            var custom = AutoSearch(new Dictionary<string, string>
            {
                ["reply_mode"] = "trunc_crn", ["trunc_lethal_k"] = "65535", ["trunc_opp"] = "V63FAST",
                ["trunc_opp_budget"] = "MEDIUM", ["trunc_margin"] = "1"
            });
            if (custom.TruncLethalK != ushort.MaxValue || custom.TruncOpp != "v63fast" ||
                custom.TruncOppBudget != "medium" || custom.TruncMargin != 1)
                throw new InvalidOperationException("Unexpected parsed trunc_crn settings.");
            (string Key, string Value)[] invalid =
            [
                ("trunc_lethal_k", "-1"), ("trunc_lethal_k", "65536"), ("trunc_opp", "v5"),
                ("trunc_opp_budget", "unknown"), ("trunc_opp_budget", ""), ("trunc_margin", "NaN"),
                ("trunc_margin", "Infinity"), ("trunc_margin", "-0.01"), ("trunc_margin", "1.01")
            ];
            foreach (var (key, value) in invalid)
            {
                try { _ = AutoSearch(new Dictionary<string, string> { ["reply_mode"] = "trunc_crn", [key] = value }); }
                catch (ArgumentException) { continue; }
                throw new InvalidOperationException($"Expected AutoSearch to reject {key}={value}.");
            }
            var model = new TruncatedVerifyEvaluator(rootTurn);
            AutoStoneSeatPolicy Policy(AutoSearchOptions settings) =>
                new(model, 17, seat, own, 0, 0, settings, trace, 0, 1);
            if (Policy(search with { ReplyMode = "none" }).ChooseGumbelSearch(game, actions, 0, [0, 0], false, false).Chosen != 0 ||
                Policy(search).ChooseGumbelSearch(game, actions, 0, [0, 0], false, false).Chosen != 1 ||
                model.TruncatedBatchSizes.Count != 1 || model.TruncatedBatchSizes[0] != 4)
                throw new InvalidOperationException("Expected one four-leaf value batch and a CRN rerank at root turn + 3.");
            if (Policy(search with { TruncMargin = 0.1 }).ChooseGumbelSearch(game, actions, 0, [0, 0], false, false).Chosen != 0 ||
                model.TruncatedBatchSizes.Count != 1)
                throw new InvalidOperationException("Expected the Q probability gap to skip truncated replies.");
            if (Policy(search with { TruncMargin = 0.9 }).ChooseGumbelSearch(game, actions, 0, [0, 0], false, false).Chosen != 1 ||
                !model.TruncatedBatchSizes.SequenceEqual(new[] { 4, 4 }))
                throw new InvalidOperationException("Expected a truncated reply batch within the Q probability margin.");

            var terminal = game.CloneExact(history: true);
            terminal.State = State.COMPLETE;
            var exact = new double[3];
            var leaves = new TruncatedLeaves(exact);
            for (int i = 0; i < exact.Length; i++)
            {
                Seat(terminal, seat).PlayState = i == 0 ? PlayState.WON : PlayState.LOST;
                Seat(terminal, 3 - seat).PlayState = i == 1 ? PlayState.WON : PlayState.LOST;
                leaves.Add(i, terminal, null, seat);
            }
            leaves.Evaluate(null);
            if (!exact.SequenceEqual(new[] { 1.0, 0.0, 0.5 }))
                throw new InvalidOperationException("Truncated terminal probabilities must be exact.");

            var changed = game.CloneExact(history: true);
            var enemy = Seat(changed, 3 - seat);
            var replacement = own.Main.First(card => card.Id != enemy.HandZone[0].Card.Id);
            ReplaceUnknown(null, changed, enemy, enemy.HandZone[0], replacement.Id);
            enemy.DeckCards.Clear();
            enemy.DeckCards.AddRange(own.Main);
            var first = SrbFair(game, seat, 17, trace.Ledger(seat));
            var second = SrbFair(changed, seat, 17, trace.Ledger(seat));
            var expected = EnemyHidden(TruncatedFairWorld(first, own, seat, 42));
            if (!expected.SequenceEqual(EnemyHidden(TruncatedFairWorld(second, own, seat, 42))) ||
                expected.SequenceEqual(EnemyHidden(TruncatedFairWorld(first, own, seat, 43))) ||
                EnemyHidden(TruncatedFairWorld(first, null, seat, 42)).Any(string.IsNullOrEmpty))
                throw new InvalidOperationException("Pool worlds must vary by seed and ignore the true opponent hand and list.");

            IEnumerable<string> EnemyHidden(Game world)
            {
                var foe = Seat(world, 3 - seat);
                return foe.HandZone.Concat(foe.DeckZone).Select(card => card.Card.Id);
            }
        }

        private sealed class TruncatedVerifyEvaluator(int rootTurn) : IAutoStoneEvaluator
        {
            public List<int> TruncatedBatchSizes { get; } = [];
            public (float, float[]) EvaluateStep(AutoState state, AutoEvent[] history, AutoAction[] actions) =>
                (0, Array.ConvertAll(actions, action => action.ActionType == AutoEnd ? 1f : 0f));
            public (float, float[])[] EvaluateSteps(AutoState[] states, AutoEvent[][] events, AutoAction[][] actions) =>
                actions.Select((set, i) => EvaluateStep(states[i], events[i], set)).ToArray();

            public float[] EvaluateValues(AutoState[] states, AutoEvent[][] histories)
            {
                bool truncated = states.Any(state => state.Turn != rootTurn + 1);
                if (truncated)
                {
                    if (states.Any(state => state.Turn != rootTurn + 3))
                        throw new InvalidOperationException("Truncation did not stop at own EOT.");
                    TruncatedBatchSizes.Add(states.Length);
                }
                return Array.ConvertAll(histories, history =>
                    history.Any(ev => ev.IsOwn && ev.Turn == rootTurn && ev.EventType == AutoHeroPower + 1) == truncated ? 2f : -2f);
            }

            public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
                CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask) =>
                throw new InvalidOperationException("A truncated rollout must start after mulligan.");
        }

        public static void VerifyEvReplyCrn(Game original, ImportedDeck deck1, ImportedDeck deck2, BrainOptions brain)
        {
            foreach (string mode in new[] { "ev_reply_crn", "ev_reply_own_sot" })
                VerifyBatchedReplySearch(original, deck1, deck2, brain, mode);
            VerifyEvReplyBoundaries(brain);
        }

        private static void VerifyBatchedReplySearch(Game original, ImportedDeck deck1, ImportedDeck deck2, BrainOptions brain, string mode)
        {
            bool ownStart = mode == "ev_reply_own_sot";
            var options = new Dictionary<string, string>
            {
                ["rollout_k"] = "2", ["ev_rerank_top"] = "6", ["reply_mode"] = mode, ["include_privileged"] = "0"
            };
            var defaults = AutoSearch(options);
            if (defaults is not { TruncPlies: 1, TruncWorlds: 8, TruncRolloutK: 1, TruncTemp: 0,
                TruncLethalK: 64, TruncOpp: "self" } || defaults.TruncMargin != (ownStart ? 0.12 : 0.10) ||
                AutoV63Context.Create(defaults, brain) != null)
                throw new InvalidOperationException($"Unexpected {mode} defaults.");
            options["trunc_plies"] = "1";
            options["trunc_worlds"] = "2";
            options["trunc_margin"] = "0.5";
            options["reply_w"] = "0"; // Batched modes must gate on trunc_worlds instead.
            var settings = AutoSearch(options);
            if (settings is not { EvRerankTop: 6, TruncPlies: 1, TruncWorlds: 2, TruncMargin: 0.5 } || settings.ReplyMode != mode)
                throw new InvalidOperationException($"Unexpected parsed {mode} settings.");
            foreach (var (key, value) in new[] { ("trunc_plies", "0"), ("trunc_worlds", "0"), ("trunc_margin", "1.01"),
                ("trunc_margin", "NaN"), ("reply_blend", "-0.01"), ("reply_beta", "1.01") })
            {
                try { _ = AutoSearch(new Dictionary<string, string>(options) { [key] = value }); }
                catch (ArgumentException) { continue; }
                throw new InvalidOperationException($"Expected {mode} to reject {key}={value}.");
            }

            var game = original.CloneExact(history: true);
            var trace = new AutoMatchTrace(17, deck1, deck2, brain, false, false);
            List<PlayerTask> legal;
            PlayerTask power;
            do
            {
                trace.BeforeDecision(game);
                legal = Legal(game, 0);
                power = legal.FirstOrDefault(task => task.PlayerTaskType == PlayerTaskType.HERO_POWER);
                if (power == null) ComboApply(game, trace, legal, legal.Single(task => task.PlayerTaskType == PlayerTaskType.END_TURN));
            } while (power == null && game.Turn <= 8);
            if (power == null) throw new InvalidOperationException("Expected a hero power for EV reply verification.");

            int seat = game.CurrentPlayer.PlayerId, rootTurn = game.Turn;
            var own = seat == 1 ? deck1 : deck2;
            PlayerTask[] actions = [legal.Single(task => task.PlayerTaskType == PlayerTaskType.END_TURN), power];
            var model = new EvReplyVerifyEvaluator(rootTurn, ownStart);
            AutoStoneSeatPolicy Policy(AutoSearchOptions config, AutoMatchTrace input = null) =>
                new(model, 17, seat, own, 0, 0, config, input ?? trace, 0, 1)
                { TrackLastRerank = true };
            var baseline = Policy(settings with { ReplyMode = "none" });
            if (baseline.ChooseGumbelSearch(game, actions, 0, [0, 0], false, false).Chosen != 0 || baseline.LastRerank == null)
                throw new InvalidOperationException("Expected the one-ply EV reranker to prefer pass.");
            var policy = Policy(settings with { PlanReuse = true, EndTurnCompletion = true });
            var result = policy.ChooseGumbelSearch(game, actions, 0, [0, 0], false, false, capturePath: true);
            if (result.Chosen != 1 || policy.LastRerank is not { ChosenIdx: 1, EvTopIdx: 1 } ||
                Math.Abs(policy.LastRerank.ChosenEvProb - ScoreToProb(2)) > 1e-9 ||
                !model.ReplyStepBatches.SequenceEqual(new[] { 4 }) || !model.ReplyLeafBatches.SequenceEqual(new[] { 4 }) ||
                result.Path is not { Length: 2 } || result.Path[0].Type != PlayerTaskType.HERO_POWER ||
                result.Path[1].Type != PlayerTaskType.END_TURN ||
                policy.cachedPlan == null || !policy.cachedPlan.Moves.SequenceEqual(result.Path))
                throw new InvalidOperationException($"Expected batched EV replies to flip the EV choice and preserve its selected path: " +
                    $"chosen={result.Chosen}, rerank={policy.LastRerank}, steps={string.Join(',', model.ReplyStepBatches)}, " +
                    $"leaves={string.Join(',', model.ReplyLeafBatches)}.");

            var skipped = Policy(settings with { TruncMargin = 0.1 });
            if (skipped.ChooseGumbelSearch(game, actions, 0, [0, 0], false, false).Chosen != 0 || skipped.LastRerank == null ||
                model.ReplyLeafBatches.Count != 1 || model.ReplyStepBatches.Count != 1)
                throw new InvalidOperationException("Expected the EV gap to skip batched replies.");

            var (changed, changedTrace) = MutateReplyOpponent(game, trace, seat);
            VerifyPairedReplyWorlds(game, trace, changed, changedTrace, own, seat, 17, settings);
            var changedLegal = Legal(changed, 0);
            var changedActions = actions.Select(task => changedLegal.Single(candidate => BotAction.From(candidate).Equals(BotAction.From(task)))).ToArray();
            var changedPolicy = Policy(settings with { PlanReuse = true, EndTurnCompletion = true }, changedTrace);
            var changedResult = changedPolicy.ChooseGumbelSearch(changed, changedActions, 0, [0, 0], false, false, capturePath: true);
            if (!result.Path.SequenceEqual(changedResult.Path) ||
                !VerifyBytes(result with { PathRoot = null }).AsSpan().SequenceEqual(VerifyBytes(changedResult with { PathRoot = null })) ||
                !VerifyBytes(policy.LastRerank).AsSpan().SequenceEqual(VerifyBytes(changedPolicy.LastRerank)) ||
                !model.ReplyStepBatches.SequenceEqual(new[] { 4, 4 }) || !model.ReplyLeafBatches.SequenceEqual(new[] { 4, 4 }) ||
                !model.ReplyInputs[0].AsSpan().SequenceEqual(model.ReplyInputs[2]) ||
                !model.ReplyInputs[1].AsSpan().SequenceEqual(model.ReplyInputs[3]))
                throw new InvalidOperationException($"{mode} evaluation depended on the true opponent hand or deck.");
        }

        private static (Game, AutoMatchTrace) MutateReplyOpponent(Game game, AutoMatchTrace trace, int seat)
        {
            var changed = game.CloneExact(history: true);
            var enemy = Seat(changed, 3 - seat);
            foreach (var card in enemy.HandZone.Concat(enemy.DeckZone).ToArray())
                ReplaceUnknown(null, changed, enemy, card, Replacement(card.Card.Id));
            var list = enemy.DeckCards.Select(card => Cards.FromId(Replacement(card.Id))).ToArray();
            enemy.DeckCards.Clear();
            enemy.DeckCards.AddRange(list);
            var changedTrace = trace.ForkReplay();
            changedTrace.BeforeDecision(changed);
            return (changed, changedTrace);

            static string Replacement(string id) => id == "CS2_182" ? "CS2_179" : "CS2_182";
        }

        private static void VerifyPairedReplyWorlds(Game game, AutoMatchTrace trace, Game changed, AutoMatchTrace changedTrace,
            ImportedDeck own, int seat, int seed, AutoSearchOptions settings)
        {
            var first = SrbFair(game, seat, seed, trace.Ledger(seat)).ForReplyEndTurn();
            var second = SrbFair(changed, seat, seed, changedTrace.Ledger(seat)).ForReplyEndTurn();
            for (int w = 0; w < settings.TruncWorlds; w++)
            {
                int worldSeed = Salt(seed, w, 9001);
                var expected = WorldBytes(TruncatedFairWorld(first, own, seat, worldSeed));
                var actual = WorldBytes(TruncatedFairWorld(second, own, seat, worldSeed));
                if (!expected.AsSpan().SequenceEqual(actual))
                    throw new InvalidOperationException($"{settings.ReplyMode} plies={settings.TruncPlies} world {w} depended on the true opponent hand or deck.");
            }

            // Fair placeholders are not serializable engine cards. Compare both live perspectives and the ordered sampled zones.
            static byte[] WorldBytes(Game world) => VerifyBytes(new
            {
                First = StrictPlanKey(world, 1), Second = StrictPlanKey(world, 2),
                RngDraws = GetRngDrawCount(world),
                Seats = new[] { world.Player1, world.Player2 }.Select(player => new
                {
                    Hand = player.HandZone.Select(CardData), Deck = player.DeckZone.Select(CardData),
                    List = player.DeckCards.Select(card => card.Id)
                })
            });

            static object CardData(IPlayable card) => new { card.Id, Card = card.Card.Id, card.Cost };
        }

        private static byte[] VerifyBytes<T>(T value) => JsonSerializer.SerializeToUtf8Bytes(value, AutoJson);

        private static void VerifyEvReplyBoundaries(BrainOptions brain)
        {
            const int seed = 31, seat = 1;
            const string keptId = "CS2_101t", insertedId = "CS2_179";
            var mage = Cards.FromId("HERO_08");
            var fillers = Enumerable.Repeat(Cards.FromId("CS2_182"), 12).ToArray();
            var deck = new ImportedDeck("reply-test", "Reply test", FormatType.FT_WILD, mage, fillers, new Dictionary<string, string[]>());
            var game = new Game(new GameConfig
            {
                Player1HeroClass = CardClass.MAGE, Player2HeroClass = CardClass.MAGE,
                Player1HeroCard = mage, Player2HeroCard = mage, Player1Deck = [.. fillers], Player2Deck = [.. fillers],
                FormatType = FormatType.FT_WILD, RandomSeed = seed, StartPlayer = seat, Shuffle = false,
                DrawWithRandom = false, SkipMulligan = true, History = true, Logging = false
            });
            game.StartGame();
            var own = game.Player1;
            var foe = game.Player2;
            own.HeroPowerDisabled = foe.HeroPowerDisabled = true;
            Entity.FromCard(own, Cards.FromId(keptId), zone: own.HandZone);
            var inserted = Entity.FromCard(own, Cards.FromId(insertedId), zone: own.HandZone);
            var trace = new AutoMatchTrace(seed, deck, deck, brain, false, false);
            trace.BeforeDecision(game);
            own.DeckZone.Add(own.HandZone.Remove(inserted), 1);
            for (int i = 0; i < 2; i++)
            {
                trace.BeforeDecision(game);
                var legal = Legal(game, 0);
                ComboApply(game, trace, legal, legal.Single(task => task.PlayerTaskType == PlayerTaskType.END_TURN));
            }
            trace.BeforeDecision(game);
            if (game.CurrentPlayer != own || !trace.Facts(game, own).OwnDeckKnowledge.ContainsKey(insertedId))
                throw new InvalidOperationException("Expected the owner to remember the known insertion before the reply.");
            own.Hero.Damage += 6;
            int rootTurn = game.Turn;
            int rootHandCount = own.HandZone.Count;
            var settings = AutoSearch(new() { ["reply_mode"] = "ev_reply_own_sot", ["trunc_worlds"] = "2", ["include_privileged"] = "0" });

            var fair = SrbFair(game, seat, seed, trace.Ledger(seat)).ForReplyEndTurn();
            var world = TruncatedFairWorld(fair, deck, seat, seed);
            var rolloutTrace = AutoMatchTrace.ForFairTruncatedRollout(trace, world, seed, seat, trace.Log(seat), null,
                fair.Facts.OwnDeckKnowledge);
            if (rolloutTrace.DeckLabel(seat) != deck.Label || rolloutTrace.DeckLabel(3 - seat) != null ||
                rolloutTrace.Ledger(3 - seat) != null || ReferenceEquals(rolloutTrace.Ledger(seat), trace.Ledger(seat)) ||
                !rolloutTrace.Ledger(seat).Observed(inserted.Id))
                throw new InvalidOperationException("The fair rollout trace must clone only the owner's deck knowledge.");
            for (int i = 0; i < 2; i++)
            {
                rolloutTrace.BeforeDecision(world);
                if (!rolloutTrace.Ledger(seat).Observed(inserted.Id))
                    throw new InvalidOperationException("The owner's prior deck observation was lost at a reply boundary.");
                var legal = Legal(world, 0);
                ComboApply(world, rolloutTrace, legal, legal.Single(task => task.PlayerTaskType == PlayerTaskType.END_TURN));
            }

            foreach (var (mode, plies, ownLeaf) in new[]
            {
                ("ev_reply_crn", 1, false), ("ev_reply_own_sot", 1, true), ("ev_reply_crn", 2, true)
            })
            {
                EvReplyVerifyEvaluator Evaluator() => new(rootTurn, ownLeaf, plies,
                    inspectStep: state =>
                    {
                        if (state.Turn == rootTurn + 1) RequireReplyState(state);
                        else RequireOwnState(state);
                    },
                    inspectLeaf: ownLeaf ? RequireOwnState : RequireReplyState);
                var config = settings with { ReplyMode = mode, TruncPlies = plies, TruncLethalK = 0 };
                var verify = Evaluator();
                double prob = Evaluate(game, trace, config, verify);
                if (!Near(prob, ScoreToProb(-2)) || !verify.ReplyLeafBatches.SequenceEqual(new[] { 2 }) ||
                    verify.ReplyStepBatches.Count != plies)
                    throw new InvalidOperationException($"Wrong value polarity or rollout horizon for {mode}, plies={plies}.");
                if (plies == 2)
                {
                    var (changed, changedTrace) = MutateReplyOpponent(game, trace, seat);
                    VerifyPairedReplyWorlds(game, trace, changed, changedTrace, deck, seat, seed, config);
                    var changedVerify = Evaluator();
                    double changedProb = Evaluate(changed, changedTrace, config, changedVerify);
                    if (!VerifyBytes(prob).AsSpan().SequenceEqual(VerifyBytes(changedProb)) ||
                        verify.ReplyInputs.Count != changedVerify.ReplyInputs.Count ||
                        !verify.ReplyInputs.Zip(changedVerify.ReplyInputs, (a, b) => a.AsSpan().SequenceEqual(b)).All(equal => equal))
                        throw new InvalidOperationException("Two-ply CRN evaluation depended on the true opponent hand or deck.");
                }
            }

            foreach (bool ownWins in new[] { false, true })
            {
                var lethal = game.CloneExact(history: true);
                var attacker = Seat(lethal, ownWins ? seat : 3 - seat);
                attacker.Opponent.Hero.Damage += attacker.Opponent.Hero.Health - 1;
                ((Minion)Entity.FromCard(attacker, Cards.FromId("CS2_182"), zone: attacker.BoardZone)).IsExhausted = true;
                var lethalTrace = trace.ForkReplay();
                lethalTrace.BeforeDecision(lethal);
                var verify = new EvReplyVerifyEvaluator(rootTurn, ownLeaf: true);
                double prob = Evaluate(lethal, lethalTrace, settings with { ReplyBlend = 0.5 }, verify);
                if (prob != (ownWins ? 0.75 : 0.25) || verify.ReplyLeafBatches.Count != 0)
                    throw new InvalidOperationException($"Expected a lethal outcome before value evaluation (own wins={ownWins}, prob={prob}).");
                if (ownWins)
                {
                    prob = Evaluate(lethal, lethalTrace, settings with { TruncLethalK = 0 }, verify);
                    if (!Near(prob, ScoreToProb(-2)) || !verify.ReplyLeafBatches.SequenceEqual(new[] { 2 }))
                        throw new InvalidOperationException("Disabling own lethal probing must restore own start-of-turn value evaluation.");
                }
            }

            double Evaluate(Game input, AutoMatchTrace inputTrace, AutoSearchOptions config, EvReplyVerifyEvaluator verify)
            {
                var root = SrbFair(input, seat, seed, inputTrace.Ledger(seat));
                var ownLog = inputTrace.Log(seat);
                var endpoint = new AutoEndpoint(root, ownLog, 0, root, inputTrace.Log(3 - seat).CloneForSampledReply(ownLog));
                var policy = new AutoStoneSeatPolicy(verify, seed, seat, deck, 0, 0, config, inputTrace, 0, 1);
                return policy.EvaluateBatchedEvReplyCrn([endpoint], [0.5], seed, rootTurn).Single();
            }

            static bool HasKept(AutoState state) => state.Tokens.Any(token => token.Zone == 3 && token.CardId == keptId);
            static bool Near(double actual, double expected) => Math.Abs(actual - expected) < 1e-6;
            static void RequireReplyState(AutoState state)
            {
                if (HasKept(state) || !state.Tokens.Any(token => token.Zone == 3) ||
                    state.Dense128[86] <= 0 || !Near(state.Dense128[90], -0.4))
                    throw new InvalidOperationException($"Invalid opponent state: kept={HasKept(state)}, " +
                        $"mull={state.Dense128[86]}, hp={state.Dense128[90]}.");
            }

            void RequireOwnState(AutoState state)
            {
                if (!HasKept(state) || state.OwnDeck.Length == 0 ||
                    state.Tokens.Count(token => token.Zone == 3) != rootHandCount + 1 ||
                    state.Dense128[86] != 0 || !Near(state.Dense128[89], -0.4))
                    throw new InvalidOperationException($"Invalid own leaf/step: turn={state.Turn}, kept={HasKept(state)}, " +
                        $"deck={string.Join(',', state.OwnDeck)}, mull={state.Dense128[86]}, hp={state.Dense128[89]}, step={state.Dense128[107]}.");
            }
        }

        private sealed class EvReplyVerifyEvaluator(int rootTurn, bool ownLeaf, int plies = 1,
            Action<AutoState> inspectStep = null, Action<AutoState> inspectLeaf = null) : IAutoStoneEvaluator
        {
            public List<int> ReplyStepBatches { get; } = [];
            public List<int> ReplyLeafBatches { get; } = [];
            public List<byte[]> ReplyInputs { get; } = [];
            public (float, float[]) EvaluateStep(AutoState state, AutoEvent[] history, AutoAction[] actions) =>
                (0, Array.ConvertAll(actions, action => action.ActionType == AutoEnd ? 1f : 0f));

            public (float, float[])[] EvaluateSteps(AutoState[] states, AutoEvent[][] histories, AutoAction[][] actions)
            {
                if (states.Any(state => state.Turn > rootTurn))
                {
                    for (int i = 0; i < states.Length; i++)
                    {
                        int turn = states[i].Turn;
                        if (turn < rootTurn + 1 || turn > rootTurn + plies ||
                            !HasPass(histories[i], rootTurn, turn == rootTurn + 2))
                            throw new InvalidOperationException("Expected reply policy steps with the root pass in history.");
                        inspectStep?.Invoke(states[i]);
                    }
                    ReplyStepBatches.Add(states.Length);
                    ReplyInputs.Add(VerifyBytes(new { states, histories, actions }));
                }
                return actions.Select((set, i) => EvaluateStep(states[i], histories[i], set)).ToArray();
            }

            public float[] EvaluateValues(AutoState[] states, AutoEvent[][] histories)
            {
                bool reply = states.Any(state => state.Turn > rootTurn + 1);
                if (reply)
                {
                    if (states.Any(state => state.Turn != rootTurn + 1 + plies) || histories.Any(history =>
                        !HasPass(history, rootTurn, ownLeaf) || !HasPass(history, rootTurn + 1, !ownLeaf) ||
                        plies == 2 && !HasPass(history, rootTurn + 2, true)))
                        throw new InvalidOperationException("Expected reply leaves at the configured boundary and perspective.");
                    foreach (var state in states) inspectLeaf?.Invoke(state);
                    ReplyLeafBatches.Add(states.Length);
                    ReplyInputs.Add(VerifyBytes(new { states, histories }));
                }
                bool negate = reply && !ownLeaf;
                float powerValue = !reply ? -0.6f : negate ? -2f : 2f;
                return histories.Select(history => history.Any(ev => ev.IsOwn != negate && ev.Turn == rootTurn && ev.EventType == AutoHeroPower + 1)
                    ? powerValue : -powerValue).ToArray();
            }

            private static bool HasPass(AutoEvent[] history, int turn, bool own) =>
                history.Any(ev => ev.IsOwn == own && ev.Turn == turn && ev.EventType == AutoEnd + 1);

            public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
                CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask) =>
                throw new InvalidOperationException("EV reply verification starts after mulligan.");
        }

        private sealed class EvReplyBranch(int index, Game branch, AutoMatchTrace trace, Random rng)
        {
            public int Index { get; } = index;
            public Game Branch { get; } = branch;
            public AutoMatchTrace Trace { get; } = trace;
            public Random Rng { get; } = rng;
            public int Steps { get; set; }
        }

        private double[] EvaluateBatchedEvReplyCrn(AutoEndpoint[] endpoints, double[] eotProbs, int turnSeed, int rootTurn)
        {
            int worlds = search.TruncWorlds;
            var outcomes = new double[checked(endpoints.Length * worlds)];
            Array.Fill(outcomes, double.NaN);
            var finalProbs = new double[endpoints.Length];
            var terminal = new bool[endpoints.Length];
            var active = new List<EvReplyBranch>();
            var finished = new List<EvReplyBranch>();
            for (int i = 0; i < endpoints.Length; i++)
            {
                try
                {
                    var endpoint = endpoints[i];
                    var settled = endpoint.State;
                    if (!settled.IsTerminal && settled.Facts.CurrentPlayerId == actor)
                        settled = SettleEot(settled, endpoint.BeforeEnd);
                    if (settled.IsTerminal)
                    {
                        terminal[i] = true;
                        finalProbs[i] = settled.OwnPlayState == PlayState.WON ? 1.0 : settled.OwnPlayState == PlayState.LOST ? 0.0 : 0.5;
                        continue;
                    }
                    if (settled.Facts.CurrentPlayerId == actor || settled.Facts.Turn != rootTurn + 1) continue;

                    var ownLog = endpoint.Log;
                    var oppLog = endpoint.ReplyLog;
                    if (settled != endpoint.State)
                    {
                        var before = (endpoint.BeforeEnd ?? endpoint.State).FingerprintGame;
                        var pass = EndTurnTask.Any(Seat(before, actor));
                        ownLog = ownLog.Clone();
                        ownLog.After(settled.FingerprintGame, ownLog.Before(before, pass));
                        if (oppLog != null)
                        {
                            oppLog = oppLog.Clone();
                            oppLog.After(settled.FingerprintGame, oppLog.Before(before, pass));
                        }
                    }

                    for (int w = 0; w < worlds; w++)
                    {
                        int worldSeed = Salt(turnSeed, w, 9001);
                        try
                        {
                            var branch = TruncatedFairWorld(settled, deck, actor, worldSeed);
                            var rolloutTrace = AutoMatchTrace.ForFairTruncatedRollout(trace, branch, worldSeed, actor, ownLog, oppLog, settled.Facts.OwnDeckKnowledge);
                            active.Add(new EvReplyBranch(i * worlds + w, branch, rolloutTrace, new Random(worldSeed)));
                        }
                        catch (Exception error) when (FairHistory.IsPrivate(error) || error is SimulationFailureException) { }
                    }
                }
                catch (Exception error) when (FairHistory.IsPrivate(error) || error is SimulationFailureException) { }
            }

            // Own SOT has a fixed horizon: play the reply, but no actions on the owner's next turn.
            bool ownStart = search.ReplyMode == "ev_reply_own_sot";
            int plies = ownStart ? 1 : search.TruncPlies;
            long stopTurn = (long)rootTurn + 1 + plies;
            int maxSteps = Math.Max(20, 24 * plies);
            while (active.Count > 0)
            {
                var nextActive = new List<EvReplyBranch>(active.Count);
                var pending = new List<(EvReplyBranch Branch, List<PlayerTask> Legal, PlayerTask[] Tasks,
                    AutoState State, AutoEvent[] History, AutoAction[] Actions)>();
                foreach (var b in active)
                {
                    try
                    {
                        var branch = b.Branch;
                        if (branch.State == State.COMPLETE || branch.Turn >= stopTurn || b.Steps >= maxSteps)
                        {
                            finished.Add(b);
                            continue;
                        }
                        b.Trace.BeforeDecision(branch);
                        var legal = Legal(branch, 0);
                        if (legal.Count == 0)
                        {
                            finished.Add(b);
                            continue;
                        }
                        var ctrl = branch.CurrentPlayer;
                        int activeSeat = ctrl.PlayerId;
                        var facts = b.Trace.Facts(branch, ctrl);
                        var tasks = AutoFilterActions(legal, facts, ctrl.Choice != null);
                        int chosenIdx = tasks.Length == 1 ? 0 :
                            search.TruncLethalK > 0 && LethalBound.Plausible(facts)
                                ? V7Lethal(branch, activeSeat, tasks, 4, deterministicSearch: true) : -1;
                        if (chosenIdx >= 0)
                        {
                            ComboApply(branch, b.Trace, legal, tasks[chosenIdx]);
                            b.Steps++;
                            nextActive.Add(b);
                            continue;
                        }

                        var played = AutoPublicPlays(branch, ctrl);
                        var log = b.Trace.Log(activeSeat);
                        var state = EncodeAutoState(branch, ctrl, facts, played, b.Trace.Temporal(branch, ctrl, facts, played),
                            log.TurnStep, out var pointers);
                        pending.Add((b, legal, tasks, state, log.Recent(), Array.ConvertAll(tasks, task => DescribeAutoAction(task, pointers))));
                    }
                    catch (Exception error) when (FairHistory.IsPrivate(error) || error is SimulationFailureException) { }
                }

                // A rollout advances each surviving branch by at most one action per batch.
                if (pending.Count > 0)
                {
                    var evaluations = model.EvaluateSteps(pending.Select(item => item.State).ToArray(),
                        pending.Select(item => item.History).ToArray(), pending.Select(item => item.Actions).ToArray());
                    for (int j = 0; j < pending.Count; j++)
                    {
                        var item = pending[j];
                        var b = item.Branch;
                        try
                        {
                            int chosenIdx = V7Select(evaluations[j].Item2, search.TruncTemp, b.Rng);
                            ComboApply(b.Branch, b.Trace, item.Legal, item.Tasks[chosenIdx]);
                            b.Steps++;
                            nextActive.Add(b);
                        }
                        catch (Exception error) when (FairHistory.IsPrivate(error) || error is SimulationFailureException) { }
                    }
                }
                active = nextActive;
            }

            var leaves = new List<(int Index, AutoState State, AutoEvent[] History, bool Negate)>();
            foreach (var b in finished)
            {
                try
                {
                    var branch = b.Branch;
                    if (branch.State == State.COMPLETE)
                        outcomes[b.Index] = SrbOutcome(Winner(branch), actor);
                    else if (ownStart)
                    {
                        if (branch.Turn != stopTurn || branch.CurrentPlayer.PlayerId != actor) continue;
                        b.Trace.BeforeDecision(branch);
                        if (search.TruncLethalK > 0)
                        {
                            var legal = Legal(branch, 0);
                            var ctrl = branch.CurrentPlayer;
                            var facts = b.Trace.Facts(branch, ctrl);
                            if (LethalBound.Plausible(facts) &&
                                V7Lethal(branch, actor, AutoFilterActions(legal, facts, ctrl.Choice != null), 4,
                                    deterministicSearch: true) >= 0)
                            {
                                outcomes[b.Index] = 1;
                                continue;
                            }
                        }
                        var (state, history) = SrbEncode(branch, b.Trace, actor);
                        leaves.Add((b.Index, state, history, false));
                    }
                    else if (branch.Turn == stopTurn)
                    {
                        // Two-ply CRN returns an own-perspective leaf. Keep legacy one-ply polarity.
                        bool negate = plies == 1 && branch.CurrentPlayer.PlayerId == actor;
                        var (state, history) = SrbEncode(branch, b.Trace, negate ? 3 - actor : actor);
                        leaves.Add((b.Index, state, history, negate));
                    }
                }
                catch (Exception error) when (FairHistory.IsPrivate(error) || error is SimulationFailureException) { }
            }
            if (leaves.Count > 0)
            {
                var values = model.EvaluateValues(leaves.Select(leaf => leaf.State).ToArray(),
                    leaves.Select(leaf => leaf.History).ToArray());
                for (int j = 0; j < leaves.Count; j++)
                    outcomes[leaves[j].Index] = ScoreToProb(leaves[j].Negate ? -values[j] : values[j]);
            }

            for (int i = 0; i < finalProbs.Length; i++)
            {
                if (terminal[i]) continue;
                var valid = outcomes.Skip(i * worlds).Take(worlds).Where(double.IsFinite).ToArray();
                double agg = valid.Length == 0 ? eotProbs[i] : valid.Average();
                if (search.ReplyBeta > 0 && valid.Length >= 2)
                {
                    Array.Sort(valid);
                    double tailMean = valid.Take(Math.Max(1, valid.Length / 4)).Average();
                    agg = (1 - search.ReplyBeta) * agg + search.ReplyBeta * tailMean;
                }
                finalProbs[i] = (1 - search.ReplyBlend) * eotProbs[i] + search.ReplyBlend * agg;
            }
            return finalProbs;
        }

        private double[] EvaluateTruncatedCrnReplies(AutoEndpoint[] endpoints, double[] eotProbs, int turnSeed, int rootTurn)
        {
            int worlds = search.TruncWorlds;
            var outcomes = new double[checked(endpoints.Length * worlds)];
            Array.Fill(outcomes, double.NaN);
            var leaves = new TruncatedLeaves(outcomes);
            var scores = new double[endpoints.Length];
            var terminal = new bool[endpoints.Length];
            var innerSearch = search with
            {
                RolloutK = Math.Max(1, search.TruncRolloutK), RolloutTemp = search.TruncTemp, LethalK = search.TruncLethalK,
                GumbelM = Math.Min(search.GumbelM, Math.Max(1, search.TruncRolloutK)),
                ReplyMode = "none", PlanReuse = false, SiblingLog = "off", SiblingTeacher = "none",
                EotEval = search.EotEval is "neural" or "neural_h" or "delta" ? search.EotEval : "neural"
            };
            for (int i = 0; i < endpoints.Length; i++)
            {
                var endpoint = endpoints[i];
                var settled = endpoint.State;
                if (!settled.IsTerminal && settled.Facts.CurrentPlayerId == actor)
                    settled = SettleEot(settled, endpoint.BeforeEnd);
                if (settled.IsTerminal)
                {
                    terminal[i] = true;
                    scores[i] = V7TerminalScore(settled, 1_000_000);
                    continue;
                }
                if (settled.Facts.CurrentPlayerId == actor || settled.Facts.Turn != rootTurn + 1) continue;

                var ownLog = endpoint.Log;
                var oppLog = endpoint.ReplyLog;
                if (settled != endpoint.State)
                {
                    var before = (endpoint.BeforeEnd ?? endpoint.State).FingerprintGame;
                    var pass = EndTurnTask.Any(Seat(before, actor));
                    ownLog = ownLog.Clone();
                    ownLog.After(settled.FingerprintGame, ownLog.Before(before, pass));
                    if (oppLog != null)
                    {
                        oppLog = oppLog.Clone();
                        oppLog.After(settled.FingerprintGame, oppLog.Before(before, pass));
                    }
                }

                for (int w = 0; w < worlds; w++)
                {
                    int worldSeed = Salt(turnSeed, w, 9001);
                    var branch = TryV7Simulation(() => TruncatedFairWorld(settled, deck, actor, worldSeed));
                    if (branch == null) continue;
                    try
                    {
                        var rolloutTrace = AutoMatchTrace.ForTruncatedRollout(branch, worldSeed, actor, ownLog, oppLog, trace.Brain);
                        PlayTruncatedFairRollout(branch, rolloutTrace, worldSeed, rootTurn, search.TruncPlies,
                            model, innerSearch, search.TruncTemp, actor, deck, truncOpp);
                        leaves.Add(i * worlds + w, branch, rolloutTrace, actor);
                    }
                    catch (Exception error) when (FairHistory.IsPrivate(error) || error is SimulationFailureException)
                    {
                        // This world requires information the fair projection deliberately discarded.
                    }
                }
            }
            leaves.Evaluate(model);
            for (int i = 0; i < scores.Length; i++)
            {
                if (terminal[i]) continue;
                double sum = 0;
                int count = 0;
                foreach (double prob in outcomes.AsSpan(i * worlds, worlds))
                {
                    if (!double.IsFinite(prob)) continue;
                    sum += prob;
                    count++;
                }
                double mean = count > 0 ? sum / count : eotProbs[i];
                double blended = (1 - search.ReplyBlend) * eotProbs[i] + search.ReplyBlend * mean;
                scores[i] = ProbToLogit(Math.Clamp(blended, 1e-6, 1 - 1e-6));
            }
            return scores;
        }
    }
}
