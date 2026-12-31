extern alias simulator;

using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;
using GameRecord = simulator::HsSim.GameRecord;
using Simulation = simulator::HsSim.Simulation;

internal static class Experiment
{
    private const string Revision = "8f586547d7b5050a39c3f19c9685c47c98913b07";
    private const string FeatureSchema = "visible-action-v1";
    private const string Mage = "mage", Warrior = "warrior";
    private static readonly BotBudget TeacherBudget = BotBudget.ForStars(0).WithoutClock();
    private static readonly JsonSerializerOptions Json = new() { WriteIndented = true };
    private static readonly Dictionary<string, ImportedDeck> Imported = new(StringComparer.Ordinal);
    private static readonly List<string> RejectedDecks = new();
    private static ExperimentMeta meta;

    private sealed record Decision(int Turn, int Seat, Dictionary<string, double>[] Features, int Chosen, int Heuristic);
    private sealed record Match(int Seed, string First, string Second, int Winner, int Turns,
        int Steps, int Fallbacks, Decision[] Decisions);
    private sealed record Model(string FeatureSchema, Dictionary<string, double> Weights);
    private sealed record Duel(int Seed, string ModelDeck, string OpponentDeck, int Seat, int Winner, int Turns, string Opponent);

    private static int Main(string[] args)
    {
        if (args.FirstOrDefault() == "lab-info")
            return TurnValueExperiment.LabInfo(args[1..]);
        if (args.FirstOrDefault() == "lab-play")
            return TurnValueExperiment.LabPlay(args[1..]);
        if (args.FirstOrDefault() == "rerank-play")
            return TurnValueExperiment.RerankPlay(args[1..]);
        if (args.FirstOrDefault() == "rerank-verify")
            return TurnValueExperiment.RerankVerify(args[1..]);
        if (args.FirstOrDefault() == "search-verify")
            return TurnValueExperiment.SearchVerify(args[1..]);
        if (args.FirstOrDefault() == "meta-play")
            return TurnValueExperiment.MetaPlay(args[1..]);
        if (args.FirstOrDefault() == "v7-export-cards")
            return TurnValueExperiment.V7ExportCards(args[1..]);
        if (args.FirstOrDefault() == "v7-verify")
            return TurnValueExperiment.V7Verify(args[1..]);
        if (args.FirstOrDefault() == "v7-ppo-rollout")
            return TurnValueExperiment.V7PpoRollout(args[1..]);
        if (args.FirstOrDefault() == "v7-expert-collect")
            return TurnValueExperiment.V7ExpertCollect(args[1..]);
        if (args.FirstOrDefault() == "v7-duel")
            return TurnValueExperiment.V7Duel(args[1..]);
        if (args.FirstOrDefault() == "autostone-expert-collect")
            return TurnValueExperiment.AutoStoneExpertCollect(args[1..]);
        if (args.FirstOrDefault() == "autostone-rollout")
            return TurnValueExperiment.AutoStoneRollout(args[1..]);
        if (args.FirstOrDefault() == "autostone-duel")
            return TurnValueExperiment.AutoStoneDuel(args[1..]);
        if (args.FirstOrDefault() == "autostone-cf-eval") return TurnValueExperiment.AutoStoneCfEval(args[1..]);
        if (args.FirstOrDefault() == "autostone-multiworld-train") return TurnValueExperiment.AutoStoneMultiWorldTrain(args[1..]);
        if (args.FirstOrDefault() == "autostone-hp-probe-mine")
            return TurnValueExperiment.AutoStoneHpProbeMine(args[1..]);
        if (args.FirstOrDefault() == "autostone-candidate-dump")
            return TurnValueExperiment.AutoStoneCandidateDump(args[1..]);
        if (args.FirstOrDefault() == "autostone-candidate-dump-verify")
            return TurnValueExperiment.AutoStoneCandidateDumpVerify(args[1..]);
        if (args.FirstOrDefault() == "autostone-aoe-telemetry")
            return TurnValueExperiment.AutoStoneAoeTelemetry(args[1..]);
        if (args.FirstOrDefault() == "autostone-aoe-mine")
            return TurnValueExperiment.AutoStoneAoeMine(args[1..]);
        if (args.FirstOrDefault() == "autostone-aoe-eval")
            return TurnValueExperiment.AutoStoneAoeEval(args[1..]);
        if (args.FirstOrDefault() == "autostone-combo-probe")
            return TurnValueExperiment.AutoStoneComboProbe(args[1..]);
        if (args.FirstOrDefault() == "autostone-combo-eval")
            return TurnValueExperiment.AutoStoneComboEval(args[1..]);
        if (args.FirstOrDefault() == "autostone-combo-eval-v63")
            return TurnValueExperiment.AutoStoneComboEvalV63(args[1..]);
        if (args.FirstOrDefault() == "autostone-combo-verify")
            return TurnValueExperiment.AutoStoneComboVerify(args[1..]);
        if (args.FirstOrDefault() == "autostone-setup-gap")
            return TurnValueExperiment.AutoStoneSetupGap(args[1..]);
        if (args.FirstOrDefault() == "autostone-plan-verify")
            return TurnValueExperiment.AutoStonePlanVerify();
        if (args.FirstOrDefault() == "autostone-beam-ev-verify")
            return TurnValueExperiment.AutoStoneBeamEvVerify();
        if (args.FirstOrDefault() == "autostone-wire-verify")
            return TurnValueExperiment.AutoStoneWireVerify(args[1], args.ElementAtOrDefault(2) == "tensor");
        if (args.FirstOrDefault() == "autostone-nn-dedup-verify")
            return TurnValueExperiment.AutoStoneNnDedupVerify(args[1..]);
        if (args.FirstOrDefault() == "autostone-async-batch-verify")
            return TurnValueExperiment.AutoStoneAsyncBatchVerify();
        if (args.FirstOrDefault() == "autostone-two-layer-verify")
            return TurnValueExperiment.AutoStoneTwoLayerVerify(args[1..]);
        if (args.FirstOrDefault() == "autostone-clock-verify")
            return TurnValueExperiment.AutoStoneClockVerify(args[1..]);
        if (args.FirstOrDefault() == "autostone-clock-b1")
            return TurnValueExperiment.AutoStoneClockB1(args[1..]);
        if (args.FirstOrDefault() == "autostone-clock-label")
            return TurnValueExperiment.AutoStoneClockLabel(args[1..]);
        if (args.FirstOrDefault() == "autostone-autopsy-verify")
            return TurnValueExperiment.AutoStoneAutopsyVerify(args[1..]);
        if (args.FirstOrDefault() == "autostone-crn-verify")
            return TurnValueExperiment.AutoStoneCrnVerify(args[1..]);
        if (args.FirstOrDefault() == "autostone-simlabel-verify")
            return TurnValueExperiment.AutoStoneSimLabelVerify(args[1..]);
        if (args.FirstOrDefault() == "autostone-deck-schedule-verify")
            return TurnValueExperiment.AutoStoneDeckScheduleVerify(args[1..]);
        if (args.FirstOrDefault() == "own-deck-ledger-verify")
            return TurnValueExperiment.OwnDeckLedgerVerify();
        if (args.FirstOrDefault() == "fasterstone-fastpath-verify")
            return TurnValueExperiment.FasterStoneFastPathVerify();
        if (args.FirstOrDefault() == "autostone-fair-label")
            return TurnValueExperiment.AutoStoneFairLabel(args[1..]);
        if (args.FirstOrDefault() == "autostone-fair-label-verify")
            return TurnValueExperiment.AutoStoneFairLabelVerify(args[1..]);
        if (args.FirstOrDefault() == "autostone-srb-sample")
            return TurnValueExperiment.AutoStoneSrbSample(args[1..]);
        if (args.FirstOrDefault() == "autostone-srb-rollout")
            return TurnValueExperiment.AutoStoneSrbRollout(args[1..]);
        if (args.FirstOrDefault() == "autostone-srb-render")
            return TurnValueExperiment.AutoStoneSrbRender(args[1..]);
        if (args.FirstOrDefault() == "autostone-srb-render-verify")
            return TurnValueExperiment.AutoStoneSrbRenderVerify(args[1..]);
        if (args.FirstOrDefault() == "autostone-srb-to-delta")
            return TurnValueExperiment.AutoStoneSrbToDelta(args[1..]);
        if (args.FirstOrDefault() == "autostone-srb-disagree")
            return TurnValueExperiment.AutoStoneSrbDisagree(args[1..]);
        if (args.FirstOrDefault() == "autostone-srb-score-cpu")
            return TurnValueExperiment.AutoStoneSrbScoreCpu(args[1..]);
        if (args.FirstOrDefault() == "autostone-srb-score-delta")
            return TurnValueExperiment.AutoStoneSrbScoreDelta(args[1..]);
        if (args.FirstOrDefault() == "autostone-srb-monotonicity")
            return TurnValueExperiment.AutoStoneSrbMonotonicity(args[1..]);
        if (args.FirstOrDefault() == "autostone-audit")
            return TurnValueExperiment.AutoStoneAudit(args[1..]);
        if (args.FirstOrDefault() == "meta-verify")
            return TurnValueExperiment.MetaVerify(args[1..]);
        if (args.FirstOrDefault() == "delta-verify")
            return TurnValueExperiment.DeltaVerify(args.Skip(1).ToArray());
        if (args.FirstOrDefault() == "unistone-verify")
            return TurnValueExperiment.UniStoneVerify(args[1..]);
        if (args.FirstOrDefault() == "transformer-verify")
            return TurnValueExperiment.TransformerVerify(args[1..]);
        if (args.FirstOrDefault() == "mull-test")
            return TurnValueExperiment.MullTest(args[1..]);
        if (args.FirstOrDefault() == "mulligan-sampling-verify")
            return TurnValueExperiment.MulliganSamplingVerify();
        if (args.FirstOrDefault() == "live-shadow-audit")
            return TurnValueExperiment.LiveShadowAudit();
        if (args.FirstOrDefault() == "advisor-serve")
            return TurnValueExperiment.AdvisorServe(args[1..]);
        if (args.FirstOrDefault() == "autostone-advisor-serve")
            return TurnValueExperiment.AutoStoneAdvisorServe(args[1..]);
        if (args.FirstOrDefault() == "advisor-test")
            return TurnValueExperiment.AdvisorTest(args[1..]);
        if (args.FirstOrDefault() == "advisor-live-smoke")
            return TurnValueExperiment.AdvisorLiveSmoke(args[1..]);
        if (args.FirstOrDefault() == "deck-dossier")
            return TurnValueExperiment.DeckDossier(args[1..]);
        if (args.FirstOrDefault() == "validate-decks")
            return TurnValueExperiment.ValidateDecks(args[1..]);
        if (args.FirstOrDefault() == "turn-value")
            return TurnValueExperiment.Run(args[1..]);
        if (args.FirstOrDefault() == "turn-value-compare")
            return TurnValueExperiment.Compare(args[1..]);
        if (args.FirstOrDefault() == "turn-value-card-impact")
            return TurnValueExperiment.MeasureCardImpact(args[1..]);
        if (args.FirstOrDefault() == "turn-value-sample")
            return TurnValueExperiment.SampleShard(args[1..]);
        if (args.FirstOrDefault() == "turn-value-lightgbm-eval")
            return TurnValueExperiment.EvaluateLightGbm(args[1..]);
        if (args.FirstOrDefault() == "turn-value-control-audit")
            return TurnValueExperiment.AuditControlWarrior(args[1..]);
        if (args.Length < 3 || !int.TryParse(args[0], out int trainSeeds) || trainSeeds < 1
            || !int.TryParse(args[1], out int testSeeds) || testSeeds < 1 || trainSeeds > 100_000 || testSeeds > 100_000)
        {
            Console.Error.WriteLine("Usage: Experiment <train-seeds> <test-seeds> <output-directory> [--meta ID] [--deck CODE_OR_@FILE [--opponent CODE_OR_@FILE] | --deck-list JSON]");
            return 2;
        }
        try
        {
            ReadDecks(args[3..]);
        }
        catch (Exception error) when (error is ArgumentException or IOException or UnauthorizedAccessException or JsonException)
        {
            Console.Error.WriteLine(error.Message);
            return 2;
        }
        if (Imported.Count != 0)
            foreach (var deck in Imported.Values)
                Console.WriteLine($"{deck.Label}: {deck.Hero.Class}, {deck.Format}, {deck.Main.Length} main cards");

        var elapsed = Stopwatch.StartNew();
        var train = Collect(0, trainSeeds, "train");
        var test = Collect(1_000_000, testSeeds, "test");
        var trainDecisions = train.SelectMany(match => match.Decisions).ToArray();
        var testDecisions = test.SelectMany(match => match.Decisions).ToArray();
        var model = Fit(trainDecisions);
        Directory.CreateDirectory(args[2]);
        string modelPath = Path.Combine(args[2], "model.json");
        File.WriteAllText(modelPath, JsonSerializer.Serialize(model, Json));
        model = JsonSerializer.Deserialize<Model>(File.ReadAllText(modelPath));
        if (model.FeatureSchema != FeatureSchema)
            throw new InvalidDataException("Unexpected feature schema.");

        var ranking = Evaluate(testDecisions, model);
        Console.WriteLine(JsonSerializer.Serialize(ranking, Json));

        var duels = new List<Duel>();
        foreach (string opponent in new[] { "search", "random" })
        {
            int wins = 0, losses = 0;
            for (int offset = 0; offset < testSeeds; offset++)
            {
                int seed = 2_000_000 + offset;
                foreach (var (first, second) in DeckOrders(offset))
                {
                    for (int seat = 1; seat <= 2; seat++)
                    {
                        var match = Play(seed, first, second, model, seat, opponent);
                        duels.Add(new Duel(seed, seat == 1 ? first : second, seat == 1 ? second : first,
                            seat, match.Winner, match.Turns, opponent));
                        if (match.Winner == seat) wins++;
                        else if (match.Winner != 0) losses++;
                    }
                }
            }
            Console.WriteLine($"{opponent}: {wins} wins, {losses} losses, {2 * DeckOrders(0).Length * testSeeds - wins - losses} draws");
        }

        var report = new
        {
            SoloStoneRevision = Revision, FeatureSchema, Teacher = "SoloStone BotSearch, depth 2, branch 6, nodes 24",
            Format = (Imported.Count == 0 ? FormatType.FT_WILD : Imported.Values.First().Format).ToString(),
            Meta = meta.Id,
            PoolManifest = meta.Manifest.Hash,
            Decks = Imported.Count == 0 ? new[] { Mage, Warrior } : Imported.Keys.ToArray(),
            RejectedDecks,
            ImportedDecks = Imported.Values.Select(deck => new
            {
                deck.Label, deck.Name, Hero = deck.Hero.Id, Main = deck.Main.Select(card => card.Id).ToArray(), deck.Sideboards
            }).ToArray(),
            Train = Describe(train), Test = Describe(test), Ranking = ranking,
            Duels = duels.GroupBy(duel => duel.Opponent).Select(group => new
            {
                Opponent = group.Key,
                Games = group.Count(),
                Wins = group.Count(duel => duel.Winner == duel.Seat),
                Losses = group.Count(duel => duel.Winner != 0 && duel.Winner != duel.Seat),
                Draws = group.Count(duel => duel.Winner == 0),
                ByDeck = group.GroupBy(duel => duel.ModelDeck).Select(deck => new
                {
                    Deck = deck.Key, Games = deck.Count(), Wins = deck.Count(duel => duel.Winner == duel.Seat)
                }).ToArray()
            }).ToArray(),
            DuelGames = duels,
            ElapsedSeconds = elapsed.Elapsed.TotalSeconds
        };
        File.WriteAllText(Path.Combine(args[2], "report.json"), JsonSerializer.Serialize(report, Json));
        using var traces = File.CreateText(Path.Combine(args[2], "decisions.jsonl"));
        foreach (var match in train.Concat(test))
            traces.WriteLine(JsonSerializer.Serialize(match));
        return 0;
    }

    private static object Describe(Match[] games) => new
    {
        Games = games.Length, Seeds = games.Select(match => match.Seed).Distinct().Count(),
        FirstSeed = games.Min(match => match.Seed), LastSeed = games.Max(match => match.Seed),
        Decisions = games.Sum(match => match.Decisions.Length),
        Candidates = games.Sum(match => match.Decisions.Sum(decision => decision.Features.Length)),
        TeacherFallbacks = games.Sum(match => match.Fallbacks)
    };

    private static void ReadDecks(string[] options)
    {
        string metaId = OfflinePoolPolicy.Load().ActiveMetaId;
        bool explicitMeta = options.Length >= 2 && options[0] == "--meta";
        if (explicitMeta)
        {
            metaId = options[1];
            options = options[2..];
        }
        if (explicitMeta && options.Length == 0)
            throw new ArgumentException("--meta requires imported decks.");
        meta = ExperimentMeta.Load(metaId);
        if (options.Length == 0) return;
        if (options.Length == 2 && options[0] == "--deck-list")
        {
            ReadDeckList(options[1]);
            return;
        }
        if (options.Length is not (2 or 4) || options[0] != "--deck"
            || (options.Length == 4 && options[2] != "--opponent"))
            throw new ArgumentException("Expected --deck CODE_OR_@FILE [--opponent CODE_OR_@FILE].");
        var main = ImportedDeck.Parse("imported", options[1], meta);
        Imported.Add(main.Label, main);
        if (options.Length == 2) return;
        var opponent = ImportedDeck.Parse("opponent", options[3], meta);
        if (main.Format != opponent.Format)
            throw new ArgumentException("Both deck codes must use the same format.");
        Imported.Add(opponent.Label, opponent);
    }

    private static void ReadDeckList(string path)
    {
        var list = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(path))
            ?? throw new ArgumentException("Deck list is empty.");
        foreach (var (name, code) in list)
        {
            try
            {
                var deck = ImportedDeck.Parse(name, code ?? "", meta);
                if (Imported.Count != 0 && deck.Format != Imported.Values.First().Format)
                    throw new ArgumentException($"{name}: deck format differs from the first accepted deck.");
                Imported.Add(name, deck);
            }
            catch (ArgumentException error)
            {
                RejectedDecks.Add(error.Message);
                Console.Error.WriteLine(error.Message);
            }
        }
        if (Imported.Count == 0)
            throw new ArgumentException("No playable decks in the list.");
    }

    private static (string First, string Second)[] DeckOrders(int offset)
    {
        if (Imported.Count == 0) return [(Mage, Warrior), (Warrior, Mage)];
        var decks = Imported.Keys.ToArray();
        if (decks.Length == 1) return [(decks[0], decks[0])];
        int shift = 1 + offset % (decks.Length - 1);
        return decks.Select((deck, index) => (deck, decks[(index + shift) % decks.Length])).ToArray();
    }

    private static Match[] Collect(int firstSeed, int count, string split)
    {
        var matches = new List<Match>();
        int matchesPerSeed = DeckOrders(0).Length;
        for (int offset = 0; offset < count; offset++)
        {
            foreach (var (first, second) in DeckOrders(offset))
                matches.Add(Play(firstSeed + offset, first, second));
            if ((offset + 1) % 5 == 0 || offset + 1 == count)
                Console.WriteLine($"{split}: {matches.Count}/{matchesPerSeed * count} games");
        }
        return matches.ToArray();
    }

    private static Match Play(int seed, string first, string second, Model model = null, int modelSeat = 0,
        string opponent = "search")
    {
        var game = Imported.Count == 0
            ? Simulation.Create(new GameRecord { Suite = "classic", Player = first, Opponent = second, Seed = seed })
            : ImportedDeck.CreateGame(Imported[first], Imported[second], seed, meta);
        var rows = new List<Decision>();
        var random = new Random(seed);
        int step = 0, fallbacks = 0;
        int[] decisionCounters = new int[3];
        while (game.State != State.COMPLETE)
        {
            if (++step > 20000 || game.Turn > 200)
                throw new InvalidOperationException($"Unfinished game {seed}, {first} vs {second}.");
            var legal = Simulation.Legal(game);
            if (legal.Count == 0)
                throw new InvalidOperationException($"No legal action at seed {seed}, step {step}.");
            var actor = legal[0].Controller;
            int seat = actor.PlayerId;
            bool mulligan = game.Step == Step.BEGIN_MULLIGAN;
            bool trainable = legal.Count > 1 && !mulligan && !legal.Any(task => task is ChooseTask);
            PlayerTask action;
            if (mulligan)
            {
                action = legal.OfType<ChooseTask>().Single(task => task.Choices.Count == 0);
            }
            else if (legal.Count == 1)
            {
                action = legal[0];
            }
            else if (model != null && seat != modelSeat && opponent == "random")
            {
                action = legal[random.Next(legal.Count)];
            }
            else if (model != null && seat == modelSeat && trainable)
            {
                action = legal[Rank(Encode(legal), model)[0]];
            }
            else
            {
                var features = trainable && model == null ? Encode(legal) : null;
                var style = (seat == 1 ? first : second) == Warrior ? DeckStyle.Value : DeckStyle.Tempo;
                var (task, trace) = BotDriver.Decide(game, seat, style,
                    state => PilotDecision.From(BotSearch.Choose(state, TeacherBudget)),
                    ref decisionCounters[seat], tasks: legal);
                fallbacks += trace.Kind == "fallback" ? 1 : 0;
                string key = Simulation.TaskKey(task);
                int pick = legal.FindIndex(candidate => Simulation.TaskKey(candidate) == key);
                if (pick < 0)
                    throw new InvalidOperationException($"Teacher returned an illegal action at seed {seed}, step {step}.");
                action = legal[pick];
                if (features != null)
                {
                    int heuristic = Enumerable.Range(0, legal.Count).MaxBy(index => LocalBot.Score(legal[index]));
                    rows.Add(new Decision(game.Turn, seat, features, pick, heuristic));
                }
            }
            if (!Simulation.Process(game, action))
                throw new InvalidOperationException($"Rejected action at seed {seed}, step {step}.");
        }
        int winner = game.Player1.PlayState == PlayState.WON ? 1 : game.Player2.PlayState == PlayState.WON ? 2 : 0;
        return new Match(seed, first, second, winner, game.Turn, step, fallbacks, rows.ToArray());
    }

    private static Dictionary<string, double>[] Encode(List<PlayerTask> legal)
    {
        var actor = legal[0].Controller;
        var own = new FairPlayer(actor, true);
        var enemyHero = new FairCard(actor.Opponent.Hero);
        var enemyBoard = actor.Opponent.BoardZone.Select(card => new FairCard(card)).ToArray();
        // Resolve entities only through the acting player's hand and the two public boards.
        var visible = own.Hand.Concat(own.Board).Concat(enemyBoard).Concat(own.Locations)
            .Concat(new[] { own.Hero, own.HeroPower, enemyHero }).Where(card => card != null)
            .ToDictionary(card => card.EntityId);
        long enemyLife = (long)enemyHero.Health + enemyHero.Armor;
        long ownLife = (long)own.Hero.Health + own.Hero.Armor;
        long ownBoardAttack = own.Board.Sum(card => (long)card.Attack);
        long enemyBoardAttack = enemyBoard.Sum(card => (long)card.Attack);
        return legal.Select(task =>
        {
            var action = BotAction.From(task);
            visible.TryGetValue(action.Source, out var source);
            visible.TryGetValue(action.Target, out var target);
            string type = action.Type.ToString();
            var values = new Dictionary<string, double>(StringComparer.Ordinal)
            {
                ["type:" + type] = 1,
                ["class:" + own.Class + ":" + type] = 1,
                ["mana:" + type] = Scale(own.Mana, 10),
                ["ownHand:" + type] = Scale(own.Hand.Count, 10),
                ["enemyHandCount:" + type] = Scale(actor.Opponent.HandZone.Count, 10),
                ["ownBoard:" + type] = Scale(own.Board.Count, 7),
                ["enemyBoard:" + type] = Scale(enemyBoard.Length, 7),
                ["ownLife:" + type] = Scale(ownLife, 30),
                ["enemyLife:" + type] = Scale(enemyLife, 30),
                ["ownBoardAttack:" + type] = Scale(ownBoardAttack, 24),
                ["enemyBoardAttack:" + type] = Scale(enemyBoardAttack, 24)
            };
            if (source != null)
            {
                values["source:" + type + ":" + source.CardId] = 1;
                values["cost:" + type] = Scale(source.Cost, 10);
                values["attack:" + type] = Scale(source.Attack, 12);
                values["leftoverMana:" + type] = Scale((long)own.Mana - source.Cost, 10);
            }
            if (target != null)
            {
                string side = target.EntityId == enemyHero.EntityId ? "enemyHero"
                    : target.EntityId == own.Hero.EntityId ? "ownHero"
                    : enemyBoard.Any(card => card.EntityId == target.EntityId) ? "enemyMinion" : "ownMinion";
                string targetType = type + ":" + side;
                values["target:" + targetType] = 1;
                long health = (long)target.Health + target.Armor;
                values["targetAttack:" + targetType] = Scale(target.Attack, 12);
                values["targetHealth:" + targetType] = Scale(health, 30);
                values["targetDamaged:" + targetType] = target.Damage > 0 ? 1 : 0;
                values["targetTaunt:" + targetType] = target.Taunt ? 1 : 0;
                values["targetShield:" + targetType] = target.DivineShield ? 1 : 0;
                if (source != null)
                {
                    values["sourceTarget:" + source.CardId + ":" + side] = 1;
                    if (action.Type is PlayerTaskType.HERO_ATTACK or PlayerTaskType.MINION_ATTACK)
                        values["attackKills:" + targetType] = source.Attack >= health && !target.DivineShield ? 1 : 0;
                }
            }
            if (action.Position >= 0)
                values["position:" + type + ":" + action.Position.ToString(CultureInfo.InvariantCulture)] = 1;
            return values;
        }).ToArray();
    }

    private static double Scale(long value, int scale) => Math.Clamp((double)value / scale, -1, 2);

    private static Model Fit(Decision[] decisions)
    {
        if (decisions.Length == 0)
            throw new InvalidOperationException("No non-forced decisions for training.");
        var model = new Model(FeatureSchema, new Dictionary<string, double>(StringComparer.Ordinal));
        var order = Enumerable.Range(0, decisions.Length).ToArray();
        var random = new Random(42);
        // Each position contributes one softmax loss, independent of its legal action count.
        for (int epoch = 0; epoch < 20; epoch++)
        {
            random.Shuffle(order.AsSpan());
            double rate = 0.12 / (1 + 0.18 * epoch);
            foreach (int index in order)
            {
                var decision = decisions[index];
                var scores = decision.Features.Select(features => Score(features, model)).ToArray();
                double max = scores.Max();
                var exp = scores.Select(score => Math.Exp(score - max)).ToArray();
                double total = exp.Sum();
                for (int action = 0; action < exp.Length; action++)
                {
                    double delta = rate * ((action == decision.Chosen ? 1 : 0) - exp[action] / total);
                    foreach (var (feature, value) in decision.Features[action])
                        model.Weights[feature] = model.Weights.GetValueOrDefault(feature) + delta * value;
                }
            }
        }
        return model;
    }

    private static double Score(Dictionary<string, double> features, Model model)
    {
        double score = 0;
        foreach (var (key, value) in features)
            score += model.Weights.GetValueOrDefault(key) * value;
        return score;
    }

    private static int[] Rank(Dictionary<string, double>[] features, Model model) =>
        Enumerable.Range(0, features.Length).OrderByDescending(index => Score(features[index], model)).ToArray();

    private static object Evaluate(Decision[] decisions, Model model)
    {
        if (decisions.Length == 0)
            throw new InvalidOperationException("No non-forced decisions for testing.");
        var timer = Stopwatch.StartNew();
        var orders = decisions.Select(decision => Rank(decision.Features, model)).ToArray();
        timer.Stop();
        int top1 = 0, top3 = 0, heuristic = 0;
        for (int i = 0; i < decisions.Length; i++)
        {
            int expected = decisions[i].Chosen;
            if (orders[i][0] == expected) top1++;
            if (orders[i].Take(3).Contains(expected)) top3++;
            if (decisions[i].Heuristic == expected) heuristic++;
        }
        return new
        {
            Count = decisions.Length,
            Top1 = top1 / (double)decisions.Length, Top3 = top3 / (double)decisions.Length,
            RandomTop1 = decisions.Average(decision => 1.0 / decision.Features.Length),
            RandomTop3 = decisions.Average(decision => Math.Min(3, decision.Features.Length) / (double)decision.Features.Length),
            HeuristicTop1 = heuristic / (double)decisions.Length,
            RankOnlyMicrosecondsPerDecision = timer.Elapsed.TotalMicroseconds / decisions.Length
        };
    }
}
