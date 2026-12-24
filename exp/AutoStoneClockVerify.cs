using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    [Flags]
    private enum ClockHidden { Hand = 1, Deck = 2, EnemyOrder = 4, OwnOrder = 8, Secret = 16 }

    public static int AutoStoneClockVerify(string[] args)
    {
        using var guard = V5PathGuard.Forbid();
        long initialHits = V5PathGuard.Hits;
        var options = V7Options(args);
        int cases = V7Int(options, "cases", 8), worlds = V7Int(options, "worlds", 16);
        int horizon = V7Int(options, "max_turns", 8), lethalCap = V7Int(options, "lethal_cap", 1500);
        options.TryAdd("first", "6859000");
        bool determinism = false, antiLeakage = false, ownDeckOrder = false, oppSecret = false, alias = false;
        bool fallbacks = false, labelSchema = false;
        int errors = 0;
        var baseline = new List<ClockEvalResult>();
        try
        {
            if (cases < 1 || worlds < 1 || horizon is < 1 or > 8 || lethalCap < 1)
                throw new ArgumentException("Expected positive cases, worlds and lethal_cap, and max_turns in 1..8.");
            var run = new AutoRun(options, seeds: 1);
            ValidateDevSeedRange(run.First, cases, options);
            alias = ClockVerifyAlias(options, run.First);
            using var gpu = options.TryGetValue("model", out string spec) && spec != "mock" ? new AutoStoneGpuClient(spec) : null;
            IAutoStoneEvaluator model = (IAutoStoneEvaluator)gpu ?? new SrbMockEvaluator();
            var survival = CreateTruncOppSettings("v63fast", "trunc_fast", options, PoolBrain);
            ClockVerifyArithmetic();
            ClockVerifyTerminal(run, model, survival);
            ClockVerifyFallbacks(run);
            fallbacks = true;
            ClockVerifyLabelSchema(run, survival);
            labelSchema = true;

            var results = new (ClockEvalResult Result, bool Determinism, bool AntiLeakage, bool OwnOrder, bool Secret, int Errors)[cases];
            Parallel.For(0, cases, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, i =>
            {
                int seed = run.First + i, seat = i % 2 + 1;
                int caseErrors = 0;
                void Fail(string message)
                {
                    caseErrors++;
                    Console.Error.WriteLine($"Clock verify seed {seed} seat {seat}: {message}");
                }

                try
                {
                    var primary = run.Decks.Single(deck => deck.Label == ClockEgg);
                    var opponent = i == 0
                        ? run.Decks.First(deck => deck.Hero.Class == CardClass.MAGE)
                        : run.DeckPair(seed).Opponent;
                    if (opponent == primary) opponent = run.Decks.First(deck => deck != primary);
                    var eot = ClockFixture(run, primary, opponent, seed, seat, i == 0, 3 + i % 3);
                    if (i == 0) ClockVerifyDeckComposition(eot, seat, primary, seed);
                    bool hasSecret = Seat(eot, 3 - seat).SecretZone.Any(c => c.IsSecret);
                    ClockEvalResult Eval(Game game) =>
                        EvaluateClocks(game, seat, primary, seed, model, run.Meta, survival, worlds, horizon, lethalCap, Fail);

                    var expected = Eval(eot);
                    byte[] json = ClockDistributionBytes(expected);
                    bool Same(ClockEvalResult other) => json.AsSpan().SequenceEqual(ClockDistributionBytes(other));
                    bool Check(ClockHidden fields)
                    {
                        var mutated = ClockMutateHidden(eot, seat, primary, fields);
                        bool same = Same(Eval(mutated));
                        if (!same) Fail($"Distribution changed after mutating {fields}.");
                        return same;
                    }

                    bool deterministic = Same(Eval(eot));
                    if (!deterministic) Fail("Repeated distribution JSON differed.");
                    bool hand = Check(ClockHidden.Hand), deck = Check(ClockHidden.Deck), enemyOrder = Check(ClockHidden.EnemyOrder);
                    bool ownOrder = Check(ClockHidden.OwnOrder);
                    bool secret = !hasSecret || Check(ClockHidden.Secret);
                    var full = ClockHidden.Hand | ClockHidden.Deck | ClockHidden.EnemyOrder | ClockHidden.OwnOrder;
                    bool combined = Check(hasSecret ? full | ClockHidden.Secret : full);
                    results[i] = (expected, deterministic, hand && deck && enemyOrder && combined, ownOrder, secret, caseErrors);
                }
                catch (Exception error) when (error is not OutOfMemoryException)
                {
                    Fail($"{error.GetType().Name}: {error.Message}");
                    results[i].Errors = caseErrors;
                }
            });
            baseline.AddRange(results.Where(result => result.Result != null).Select(result => result.Result));
            determinism = results.All(result => result.Determinism);
            antiLeakage = results.All(result => result.AntiLeakage);
            ownDeckOrder = results.All(result => result.OwnOrder);
            oppSecret = results.All(result => result.Secret);
            errors = results.Sum(result => result.Errors);
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"Clock verify: {error.GetType().Name}: {error.Message}");
            errors++;
        }

        long hits = V5PathGuard.Hits - initialHits;
        bool passed = errors == 0 && determinism && antiLeakage && ownDeckOrder && oppSecret && alias &&
            fallbacks && labelSchema && hits == 0;
        string json = JsonSerializer.Serialize(new
        {
            passed, cases, worlds, determinism_ok = determinism, anti_leakage_ok = antiLeakage,
            own_deck_order_ok = ownDeckOrder, opp_secret_ok = oppSecret, v5_hits = hits, primary_deck_alias_ok = alias,
            goldfish_fallbacks_ok = fallbacks, label_schema_ok = labelSchema,
            mean_goldfish_ms = ClockMean(baseline, r => r.Goldfish.ElapsedMs),
            mean_survival_ms = ClockMean(baseline, r => r.Survival.ElapsedMs),
            mean_total_ms = ClockMean(baseline, r => r.TotalElapsedMs), errors
        });
        if (options.TryGetValue("out", out string output))
        {
            ClockCheckPaths(output);
            using var writer = V7Output(output);
            writer.WriteLine(json);
        }
        Console.WriteLine(json);
        return passed ? 0 : 1;
    }

    private static double? ClockMean(IReadOnlyCollection<ClockEvalResult> values, Func<ClockEvalResult, double> select) =>
        values.Count == 0 ? null : values.Average(select);

    private static byte[] ClockDistributionBytes(ClockEvalResult result) => JsonSerializer.SerializeToUtf8Bytes(
        result with
        {
            Goldfish = result.Goldfish with { ElapsedMs = 0 },
            Survival = result.Survival with { ElapsedMs = 0 },
            TotalElapsedMs = 0
        });

    private static void ClockVerifyArithmetic()
    {
        int[] histogram = [1, 1, 0, 0, 0, 0, 0, 0, 0, 1];
        var dist = ClockDistribution(histogram, 4, 0);
        if (dist.Cdf.Length != 8 || dist.Cdf.Any(p => p != 2.0 / 3) ||
            dist.Expected != 10.0 / 3 || dist.ValidWorlds != 3 || dist.ErrorWorlds != 1 ||
            ClockRace(histogram, histogram) != 1.0 / 3 ||
            ClockSpearman([1, 1, 3], [3, 3, 1]) != -1)
            throw new InvalidOperationException("Clock arithmetic or tie handling failed.");
    }

    private static void ClockVerifyFallbacks(AutoRun run)
    {
        var (primary, opponent) = run.DeckPair(run.First);
        var game = CreateGame(primary, opponent, 1, run.First, run.Meta);
        var choices = Legal(game, 0);
        if (choices.Any(task => task.PlayerTaskType == PlayerTaskType.END_TURN) || ClockPass(choices) != choices[0])
            throw new InvalidOperationException("Clock must take the first forced option when a pass is unavailable.");
        while (game.Step == Step.BEGIN_MULLIGAN) Apply(game, ClockPass(Legal(game, 0)));
        var legal = Legal(game, 0);
        var end = legal.Single(task => task.PlayerTaskType == PlayerTaskType.END_TURN);
        var error = new InvalidOperationException("Wrapped simulation refusal",
            new NotSupportedException("Private historical regression fixture"));
        if (ClockTryGoldfish<int?>(() => throw error, () => null) != null ||
            ClockTryGoldfish<PlayerTask>(() => throw error, () => ClockPass(legal)) != end ||
            ClockTryGoldfish<PlayerTask>(() => throw error, () => ClockPass(choices)) != choices[0])
            throw new InvalidOperationException("Goldfish private-history fallbacks must skip the probe and pass deterministically.");
        var unrelated = new NotSupportedException("Unrelated regression fixture");
        try { ClockTryGoldfish<int?>(() => throw unrelated, () => null); }
        catch (NotSupportedException exception) when (exception == unrelated) { return; }
        throw new InvalidOperationException("Clock fallback swallowed an unrelated exception.");
    }

    private static void ClockVerifyLabelSchema(AutoRun run, MetaPlaySettings survival)
    {
        const int seat = 1;
        int seed = run.First;
        var primary = run.Decks.Single(deck => deck.Label == ClockEgg);
        var opponent = run.Decks.First(deck => deck.Hero.Class == CardClass.MAGE);
        var game = CreateGame(primary, opponent, seat, seed, run.Meta);
        var trace = ComboTrace(run, seed, seat, primary, opponent);
        var capture = new ClockLabelCapture(seat, trace, includeTraj: true);
        var model = new SrbMockEvaluator();
        var search = AutoSearch(new()
        {
            ["search_mode"] = "gumbel", ["rollout_k"] = "8", ["gumbel_m"] = "8"
        }, duel: true);
        const int maxCandidates = 4;
        var policy = new AutoStoneSeatPolicy(model, seed, seat, primary, 0, 0, search, trace, 0, 4);
        policy.ObserveGumbel = snapshot =>
        {
            capture.ObserveSearch(snapshot, policy, 0, maxCandidates);
            var ranked = snapshot.AllRollouts.OrderByDescending(item => item.Score).Select(item => item.Lane)
                .Prepend(snapshot.ChosenBestLane);
            var expected = ranked.Where(lane => lane != null && (lane.State.IsTerminal || lane.BeforeEnd != null))
                .DistinctBy(lane => (V7EotKey(lane.State),
                    !lane.State.IsTerminal && lane.BeforeEnd != null &&
                    Seat(lane.State.FingerprintGame, 3 - seat).Choice != null ? V7EotKey(lane.BeforeEnd) : null))
                .Take(maxCandidates)
                .Select(lane => (State: JsonSerializer.Serialize(policy.EncodeClockCandidate(lane).State),
                    IsChosen: lane == snapshot.ChosenBestLane));
            var actual = capture.Roots.Single().Candidates
                .Select(position => (State: JsonSerializer.Serialize(position.State), position.IsChosen));
            if (!expected.SequenceEqual(actual))
                throw new InvalidOperationException("Clock candidates did not match the distinct v32 Gumbel endpoints.");
        };

        while (game.Step == Step.BEGIN_MULLIGAN) Play(legal => legal[0]);
        while (game.Turn < 3 || game.CurrentPlayer.PlayerId != seat) End();
        capture.Trajectory.Clear();
        VerifyTerminalEndTurns();
        var own = Seat(game, seat);
        var enemy = own.Opponent;
        Entity.FromCard(own, Cards.FromId("CS2_231"), zone: own.HandZone);
        own.UsedMana = 0;
        var attacker = (Minion)Entity.FromCard(enemy, Cards.FromId("CS2_120"), zone: enemy.BoardZone);
        trace.BeforeDecision(game);
        var rootLegal = Legal(game, 0);
        var chosen = policy.Choose(game, rootLegal, false);
        if (chosen.PlayerTaskType != PlayerTaskType.END_TURN) Play(_ => chosen);
        End();
        if (capture.Trajectory.Single().Outcome != null)
            throw new InvalidOperationException("Clock label filled next-turn outcome at the trajectory EOT.");
        Attack();
        End();
        var first = capture.Trajectory.Single();
        if (first.Outcome != Survived(own))
            throw new InvalidOperationException("Clock label missed the actual next-start state.");

        Entity.FromCard(own, Cards.FromId("CS2_120"), zone: own.BoardZone);
        End();
        own.Hero.Armor = 0;
        own.Hero.Damage = own.Hero.BaseHealth - 1;
        Attack();
        if (game.State != State.COMPLETE || Winner(game) != 3 - seat ||
            capture.Trajectory.Last().Outcome != new ClockLabelOutcome(false, 0, 0, 0))
            throw new InvalidOperationException("Clock label missed lethal during the opponent's turn.");
        var replay = new ClockLabelGame(seed, seat, primary, opponent.Label, Winner(game), capture.Trajectory, capture.Roots);
        if (replay.Roots.Count != 1 || replay.Roots[0].Candidates.Length < 2)
            throw new InvalidOperationException("Mock game failed to capture a distinct Gumbel candidate group.");

        var expectedRows = replay.Trajectory.Select(eot => ClockLabelTrajectory(replay, eot, model, run.Meta, survival,
                1, 1, 20, Fail)).Concat(ClockLabelCandidates(replay, replay.Roots[0], model, run.Meta, survival, 1, 1, 20, Fail))
            .ToArray();
        using var writer = new StringWriter();
        ClockWriteLabels(writer, expectedRows);
        using var reader = new StringReader(writer.ToString());
        var schema = "Seed Seat Primary Opponent Turn OwnTurnIndex Kind RootId CandIndex IsChosen Won EotState History " +
            "Goldfish Survival PWinRace HasNextTurnOutcome NextSurvived NextOwnHp NextOwnBoardCount NextOwnBoardAtk";
        for (int i = 0; i < expectedRows.Length; i++)
        {
            string line = reader.ReadLine() ?? throw new InvalidOperationException("Missing mock clock label.");
            using var document = JsonDocument.Parse(line);
            var decoded = JsonSerializer.Deserialize<ClockLabelRow>(line);
            bool trajectory = i < replay.Trajectory.Count;
            string kind = trajectory ? "trajectory" : "candidate";
            if (!document.RootElement.EnumerateObject().Select(property => property.Name).ToHashSet()
                    .SetEquals(schema.Split(' ')) ||
                document.RootElement.GetProperty("Kind").GetString() != kind ||
                JsonSerializer.Serialize(decoded) != line || decoded.EotState.Dense128.Length != AutoDenseDim ||
                decoded.History.Length == 0 || decoded.History.Last().Turn > decoded.EotState.Turn ||
                decoded.Goldfish.Cdf.Length != 8 || decoded.Survival.Cdf.Length != 8 ||
                decoded.Goldfish.ValidWorlds != 1 || decoded.Survival.ValidWorlds != 1 ||
                (trajectory && (!decoded.HasNextTurnOutcome || decoded.RootId != null || decoded.CandIndex != null)) ||
                (!trajectory && (decoded.RootId == null || decoded.CandIndex == null ||
                    decoded.HasNextTurnOutcome || decoded.NextSurvived != null || decoded.NextOwnHp != null ||
                    decoded.NextOwnBoardCount != null || decoded.NextOwnBoardAtk != null)))
                throw new InvalidOperationException("Mock clock label JSONL schema or roundtrip mismatch.");
        }
        if (reader.ReadLine() != null || expectedRows.Count(row => row.Kind == "candidate" && row.IsChosen) != 1)
            throw new InvalidOperationException("Unexpected mock clock labels or missing chosen candidate.");

        void VerifyTerminalEndTurns()
        {
            var endLethal = game.CloneExact(history: true);
            var ending = Seat(endLethal, seat);
            var target = ending.Opponent;
            foreach (var minion in target.BoardZone.ToArray())
            {
                target.BoardZone.Remove(minion);
                target.SetasideZone.Add(minion);
            }
            var cannon = (Minion)Entity.FromCard(ending, Cards.FromId("CAP_107t"), zone: ending.BoardZone);
            if (cannon.ActivatedTrigger == null) cannon.Card.Power.Trigger.Activate(cannon);
            cannon.IsExhausted = true;
            Weaken(target.Hero);
            var endRows = Pass(endLethal);
            var endFatal = endLethal.HistoryFacts.Query.HeroFatals().FirstOrDefault();
            if (Winner(endLethal) != seat || endFatal == null || endFatal.Turn != game.Turn ||
                endFatal.ActiveControllerId != ending.Id || endFatal.SourceId != cannon.Id)
                throw new InvalidOperationException("Clock label fixture needs cannon lethal during our end-turn effects.");
            if (endRows.Count != 0)
                throw new InvalidOperationException("Lethal during our end-turn effects must not produce a trajectory row.");

            var fatigue = game.CloneExact(history: true);
            var surviving = Seat(fatigue, seat);
            var drawing = surviving.Opponent;
            Entity.FromCard(surviving, Cards.FromId("CS2_120"), zone: surviving.BoardZone);
            surviving.Hero.Armor = 3;
            Weaken(drawing.Hero);
            foreach (var card in drawing.DeckZone.ToArray())
            {
                drawing.DeckZone.Remove(card);
                drawing.SetasideZone.Add(card);
            }
            var rows = Pass(fatigue);
            var startupFatal = fatigue.HistoryFacts.Query.HeroFatals().FirstOrDefault();
            if (Winner(fatigue) != seat || drawing.Hero.Fatigue != 1 || startupFatal == null ||
                startupFatal.Turn != game.Turn + 1 || startupFatal.ActiveControllerId != drawing.Id)
                throw new InvalidOperationException("Clock label fixture needs lethal fatigue during opponent startup.");
            if (rows.Count != 1 || rows[0].Outcome != Survived(surviving))
                throw new InvalidOperationException("Fatal opponent startup must produce an actual trajectory outcome.");

            List<ClockLabelEot> Pass(Game fixture)
            {
                var fixtureTrace = ComboTrace(run, seed, seat, primary, opponent);
                var fixtureCapture = new ClockLabelCapture(seat, fixtureTrace, includeTraj: true);
                var legal = Legal(fixture, 0);
                var task = legal.Single(candidate => candidate.PlayerTaskType == PlayerTaskType.END_TURN);
                fixtureTrace.BeforeDecision(fixture);
                fixtureCapture.BeforeTask(fixture, legal, task);
                ComboApply(fixture, fixtureTrace, legal, task);
                fixtureCapture.AfterTask(fixture);
                return fixtureCapture.Trajectory;
            }
        }

        static ClockLabelOutcome Survived(Controller player) =>
            new(true, AutopsyHp(player), player.BoardZone.Count(ActiveMinion),
                player.BoardZone.Where(ActiveMinion).Sum(minion => (long)Math.Max(0, minion.AttackDamage)));
        static void Weaken(Hero hero)
        {
            hero.Armor = 0;
            hero.Damage = hero.BaseHealth - 1;
        }

        void Play(Func<List<PlayerTask>, PlayerTask> select)
        {
            var legal = Legal(game, 0);
            trace.BeforeDecision(game);
            var task = select(legal);
            capture.BeforeTask(game, legal, task);
            ComboApply(game, trace, legal, task);
            capture.AfterTask(game);
        }
        void End() => Play(legal => legal.Single(task => task.PlayerTaskType == PlayerTaskType.END_TURN));
        void Attack()
        {
            attacker.IsExhausted = false;
            Play(legal => legal.Single(task => task.PlayerTaskType == PlayerTaskType.MINION_ATTACK &&
                task.Source?.Id == attacker.Id && task.Target?.Id == own.Hero.Id));
        }
        static void Fail(string message) => throw new InvalidOperationException(message);
    }

    private static void ClockVerifyDeckComposition(Game eot, int seat, ImportedDeck primary, int seed)
    {
        var fixture = eot.CloneExact(history: true);
        var own = Seat(fixture, seat);
        string generated = new[] { "CS2_231", "CS2_120", "CS2_121" }
            .First(id => primary.Main.All(card => card.Id != id));
        foreach (var old in own.DeckZone.Take(2).ToArray())
        {
            own.DeckZone.Remove(old);
            own.SetasideZone.Add(old);
            Entity.FromCard(own, Cards.FromId(generated), zone: own.DeckZone, creator: own.Hero);
        }
        var expected = own.DeckZone.Select(card => card.Card.Id).Order(StringComparer.Ordinal).ToArray();
        var reordered = ClockMutateHidden(fixture, seat, primary, ClockHidden.OwnOrder);
        if (expected.Count(id => id == generated) != 2)
            throw new InvalidOperationException("Clock fixture needs exactly two generated copies absent from the imported deck.");

        for (int sample = 0; sample < 3; sample++)
        {
            int worldSeed = Salt(seed, 0, sample);
            var sampled = Sample(fixture, worldSeed);
            if (!sampled.Order(StringComparer.Ordinal).SequenceEqual(expected))
                throw new InvalidOperationException("Clock sampling changed the live remaining deck multiset.");
            if (!sampled.SequenceEqual(Sample(reordered, worldSeed)))
                throw new InvalidOperationException("Clock sampled order depended on the source deck order.");
        }

        string[] Sample(Game source, int worldSeed) => Seat(ClockWorld(source, seat, primary, worldSeed), seat)
            .DeckZone.Select(card => card.Card.Id).ToArray();
    }

    private static void ClockVerifyTerminal(AutoRun run, IAutoStoneEvaluator model, MetaPlaySettings survival)
    {
        const int seat = 1;
        int seed = run.First;
        var ownDeck = run.Decks.Single(deck => deck.Label == ClockEgg);
        var enemyDeck = run.Decks.First(deck => deck.Hero.Class == CardClass.MAGE);
        var eot = CreateGame(ownDeck, enemyDeck, seat, seed, run.Meta);
        while (eot.Step == Step.BEGIN_MULLIGAN) Apply(eot, Legal(eot, 0)[0]);
        End(eot);
        if (eot.State == State.COMPLETE || eot.CurrentPlayer.PlayerId == seat)
            throw new InvalidOperationException("Clock terminal fixture needs the opponent's first turn.");

        var gold = eot.CloneExact(history: true);
        var active = Seat(gold, seat);
        var demolisher = Entity.FromCard(active, Cards.FromId("EX1_102"), zone: active.BoardZone);
        if (demolisher.ActivatedTrigger == null) demolisher.Card.Power.Trigger.Activate(demolisher);
        Weaken(active.Opponent.Hero);
        if (Rollout(gold, goldfish: true, horizon: 1) != 1 || Winner(gold) != seat)
            throw new InvalidOperationException("Lethal at the start of the first goldfish turn must count as turn one.");

        var fatigue = eot.CloneExact(history: true);
        var passive = Seat(fatigue, seat);
        foreach (var card in passive.DeckZone.ToArray())
        {
            passive.DeckZone.Remove(card);
            passive.SetasideZone.Add(card);
        }
        var enemy = passive.Opponent;
        foreach (var card in enemy.HandZone.ToArray())
        {
            enemy.HandZone.Remove(card);
            enemy.SetasideZone.Add(card);
        }
        enemy.UsedMana = enemy.BaseMana + enemy.TemporaryMana;
        Weaken(passive.Hero);
        var fatigueCheck = fatigue.CloneExact(history: true);
        End(fatigueCheck);
        if (fatigueCheck.Turn != fatigue.Turn + 1 || Seat(fatigueCheck, seat).Hero.Fatigue != 1 ||
            Winner(fatigueCheck) != 3 - seat)
            throw new InvalidOperationException("Clock survival fixture needs a fatal first fatigue draw on the passive turn.");
        if (Rollout(fatigue.CloneExact(history: true), goldfish: false, horizon: 1) != ClockCensored ||
            Rollout(fatigue.CloneExact(history: true), goldfish: false, horizon: 2) != 2)
            throw new InvalidOperationException("Fatigue on the passive turn must count as the next opponent turn, subject to the horizon.");

        var endLethal = fatigue.CloneExact(history: true);
        var endingPlayer = endLethal.CurrentPlayer;
        var cannon = (Minion)Entity.FromCard(endingPlayer, Cards.FromId("CAP_107t"), zone: endingPlayer.BoardZone);
        if (cannon.ActivatedTrigger == null) cannon.Card.Power.Trigger.Activate(cannon);
        cannon.IsExhausted = true;
        if (Rollout(endLethal, goldfish: false, horizon: 1) != 1)
            throw new InvalidOperationException("Lethal from an end-of-turn trigger must count as the ending turn.");

        var terminal = EvaluateClocks(gold, seat, ownDeck, seed, model, run.Meta, survival, worlds: 1);
        if (terminal.Goldfish.Counts[0] != 1 || terminal.Survival.Counts[ClockCensored] != 1)
            throw new InvalidOperationException("An already terminal winning EOT must have a zero goldfish clock.");

        int Rollout(Game game, bool goldfish, int horizon) =>
            ClockRollout(game, seat, ownDeck, seed, goldfish, model, run.Meta, survival, horizon, lethalCap: 10);
        static void End(Game game) => Apply(game, Legal(game, 0).First(task => task.PlayerTaskType == PlayerTaskType.END_TURN));
        static void Weaken(Hero hero)
        {
            hero.Armor = 0;
            hero.Damage = hero.BaseHealth - 1;
        }
    }

    private static bool ClockVerifyAlias(Dictionary<string, string> options, int first)
    {
        var clean = new Dictionary<string, string>(options, options.Comparer);
        clean.Remove("primary_deck");
        clean.Remove("primary_decks");
        clean.Remove("deck_schedule"); // This fixture compares against the legacy pairing formula.
        var legacy = new AutoRun(clean, 1);
        var plural = new AutoRun(new(clean) { ["primary_decks"] = ClockEgg }, 1);
        var alias = new AutoRun(new(clean) { ["primary_deck"] = ClockEgg }, 1);
        var repaired = new AutoRun(new(clean) { ["primary_deck"] = ClockMojibakeEgg }, 1);
        var repairedPlural = new AutoRun(new(clean) { ["primary_decks"] = ClockMojibakeEgg }, 1);
        string repairedLabel = legacy.Decks.Any(deck => deck.Label == ClockMojibakeEgg) ? ClockMojibakeEgg : ClockEgg;
        bool bothRejected = false;
        try { _ = new AutoRun(new(clean) { ["primary_deck"] = ClockEgg, ["primary_decks"] = ClockEgg }, 1); }
        catch (ArgumentException error) when (error.Message.Contains("not both", StringComparison.Ordinal))
        { bothRejected = true; }
        (string, string) Labels(AutoRun run, int seed)
        {
            var (own, opponent) = run.DeckPair(seed);
            return (own.Label, opponent.Label);
        }
        return bothRejected && Enumerable.Range(first, 200).All(seed =>
        {
            var baseline = V7DeckPair(legacy.Decks, seed);
            var fixedOpponent = baseline.Opponent.Label == ClockEgg
                ? legacy.Decks[(Array.IndexOf(legacy.Decks, baseline.Opponent) + 1) % legacy.Decks.Length]
                : baseline.Opponent;
            return Labels(legacy, seed) == (baseline.Primary.Label, baseline.Opponent.Label) &&
                Labels(alias, seed) == (ClockEgg, fixedOpponent.Label) && Labels(alias, seed) == Labels(plural, seed) &&
                Labels(repaired, seed) == Labels(repairedPlural, seed) && Labels(repaired, seed).Item1 == repairedLabel &&
                (repairedLabel != ClockEgg || Labels(repairedPlural, seed) == Labels(plural, seed));
        });
    }

    private static Game ClockFixture(AutoRun run, ImportedDeck primary, ImportedDeck opponent, int seed, int seat,
        bool requireSecret, int targetTurn)
    {
        var game = CreateGame(primary, opponent, seat, seed, run.Meta);
        for (int step = 0; game.State != State.COMPLETE; step++)
        {
            var legal = Legal(game, step);
            var task = SrbFastMove(game, legal);
            int turn = game.Turn;
            Apply(game, task);
            if (task.PlayerTaskType != PlayerTaskType.END_TURN || task.Controller.PlayerId != seat ||
                turn < targetTurn || game.State == State.COMPLETE) continue;
            var foe = Seat(game, 3 - seat);
            if (foe.HandZone.Count == 0 || foe.DeckZone.Select(card => card.Card.Id).Distinct().Take(2).Count() < 2 ||
                Seat(game, seat).DeckZone.Select(card => card.Card.Id).Distinct().Take(2).Count() < 2) continue;
            if (requireSecret && !foe.SecretZone.Any(card => card.IsSecret))
            {
                // Add a live trigger to the real Mage matchup so this check cannot pass on an empty secret zone.
                var secret = Entity.FromCard(foe, Cards.FromId("EX1_287"), zone: foe.SecretZone);
                secret.Card.Power.Trigger.Activate(secret);
                if (!foe.SecretZone.Any(card => card.IsSecret))
                    throw new InvalidOperationException("Could not construct a secret-bearing Egg Warrior EOT.");
            }
            return game;
        }
        throw new InvalidOperationException("No nonterminal Egg Warrior EOT found.");
    }

    private static Game ClockMutateHidden(Game original, int seat, ImportedDeck primary, ClockHidden fields)
    {
        var game = original.CloneExact(history: true);
        var own = Seat(game, seat);
        var foe = own.Opponent;
        if (fields.HasFlag(ClockHidden.EnemyOrder)) MoveTop(foe);
        if (fields.HasFlag(ClockHidden.OwnOrder)) MoveTop(own);
        foreach (var (field, slots) in new[]
        {
            (ClockHidden.Hand, foe.HandZone.ToArray()),
            (ClockHidden.Deck, foe.DeckZone.ToArray())
        })
        {
            if (!fields.HasFlag(field)) continue;
            if (slots.Length == 0) throw new InvalidOperationException($"No {field} to mutate.");
            foreach (var slot in slots)
            {
                string replacement = primary.Main.First(card => card.Id != slot.Card.Id && !card.ChooseOne).Id;
                ReplaceUnknown(null, game, foe, slot, replacement);
            }
            if (field == ClockHidden.Deck)
            {
                foe.DeckCards.Clear();
                foe.DeckCards.AddRange(primary.Main);
            }
        }

        if (fields.HasFlag(ClockHidden.Secret))
        {
            var secrets = foe.SecretZone.Where(card => card.IsSecret).ToArray();
            if (secrets.Length == 0) throw new InvalidOperationException("No secret to mutate.");
            foreach (var secret in secrets)
            {
                secret.ActivatedTrigger?.Remove();
                secret.Card = Cards.FromId(secret.Card.Id == "EX1_295" ? "EX1_287" : "EX1_295");
                secret.Card.Power.Trigger.Activate(secret);
            }
        }
        if (fields.HasFlag(ClockHidden.Hand | ClockHidden.Deck))
            game.Reseed(unchecked((int)original.Seed + 829));
        game.PowerHistory.Full.Clear();
        game.PowerHistory.Full.AddRange(original.PowerHistory.Full);
        return game;

        static void MoveTop(Controller player)
        {
            string prior = player.DeckZone.TopCard.Card.Id;
            var replacement = player.DeckZone.FirstOrDefault(card => card.Card.Id != prior)
                ?? throw new InvalidOperationException("No different draw available for order mutation.");
            player.DeckZone.PutOnTop(replacement);
            if (player.DeckZone.TopCard.Card.Id == prior)
                throw new InvalidOperationException("Deck order mutation did not change the next draw.");
        }
    }
}
