using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    public static int AutoStoneTwoLayerVerify(string[] args)
    {
        const int seed = 6975000;
        const string planDeck = ZeeShaman;
        var checks = new Dictionary<string, bool>();
        var errors = new Dictionary<string, string>();
        var options = V7Options(args);
        var run = new AutoRun(options, seeds: 1);
        var (primary, opponent) = V7DeckPair(run.Decks, seed);
        string temporary = Path.Combine(Path.GetTempPath(), $"autostone-two-layer-{Guid.NewGuid():N}");
        Directory.CreateDirectory(temporary);
        try
        {
            Verify("zero_perturbation", () =>
            {
                var config = new Dictionary<string, string>
                {
                    ["rollout_k"] = "16", ["q_agg"] = "world2max_lethal", ["gumbel_scale"] = "1"
                };
                var defaults = AutoSearch(config, duel: true);
                foreach (string flag in new[] { "two_layer", "root_dedupe_pos", "anti_optimism", "intent_search",
                    "plan_eval", "threat_eval", "defense_fallback", "exact_lethal", "trailing_hp", "blunder_guards" })
                    config[flag] = "0";
                var disabled = AutoSearch(config, duel: true);
                Require(defaults == disabled && !defaults.AnalyzeIntent && !defaults.RootDedupePos,
                    "Explicit off settings differ from defaults.");
                config["two_layer"] = "1";
                var masterDisabled = AutoSearch(config, duel: true);
                Require(masterDisabled.TwoLayer && (masterDisabled with { TwoLayer = false }) == defaults,
                    "Explicit sub-flags did not override the master default.");
                var game = Fixture();
                var own = game.CurrentPlayer;
                own.BaseMana = 5;
                Add(own, "CS2_182", Zone.PLAY);
                Add(own, "CS2_179", Zone.HAND);
                Add(own, "CS2_231", Zone.HAND);
                var logits = new float[LegalTasks(game).Length];
                foreach (bool boost in new[] { false, true })
                foreach (var off in new[] { disabled, masterDisabled })
                {
                    var a = Search(game, defaults, logits, boost);
                    var b = Search(game, off, logits, boost);
                    Require(a.Result.Chosen == b.Result.Chosen && a.Result.Visits.SequenceEqual(b.Result.Visits) &&
                        a.Result.Path.SequenceEqual(b.Result.Path) &&
                        a.Result.BestQ.Select(BitConverter.DoubleToInt64Bits).SequenceEqual(
                            b.Result.BestQ.Select(BitConverter.DoubleToInt64Bits)) &&
                        a.Snapshot.InitialActive.SequenceEqual(b.Snapshot.InitialActive) &&
                        a.Snapshot.AllRollouts.Select(r => string.Join(",", r.Lane.Path))
                            .SequenceEqual(b.Snapshot.AllRollouts.Select(r => string.Join(",", r.Lane.Path))),
                        "Disabled features changed the search trace.");
                }
                var master = AutoSearch(new Dictionary<string, string> { ["two_layer"] = "1" });
                Require(master.RootDedupePos && master.AntiOptimism && master.IntentSearch && master.PlanEval &&
                    master.ThreatEval && master.DefenseFallback && master.ExactLethal && master.TrailingHp &&
                    master.BlunderGuards, "Master flag did not enable all modules.");
                foreach (string flag in new[] { "exact_lethal", "trailing_hp", "blunder_guards" })
                {
                    var alone = AutoSearch(new Dictionary<string, string> { ["two_layer"] = "0", [flag] = "1" });
                    var overridden = AutoSearch(new Dictionary<string, string> { ["two_layer"] = "1", [flag] = "0" });
                    Require(!alone.TwoLayer && alone.ExactLethal == (flag == "exact_lethal") &&
                        alone.TrailingHp == (flag == "trailing_hp") && alone.BlunderGuards == (flag == "blunder_guards") &&
                        overridden.ExactLethal == (flag != "exact_lethal") && overridden.TrailingHp == (flag != "trailing_hp") &&
                        overridden.BlunderGuards == (flag != "blunder_guards"),
                        $"The {flag} override did not work independently.");
                }
                config["two_layer"] = "0";
                config["intent_search"] = "1";
                Require(AutoSearch(config, duel: true) == (defaults with { IntentSearch = true }),
                    "Legacy individual flags enabled a v31 module.");
            });

            Verify("exact_lethal_v31", () =>
            {
                var search = new AutoSearchOptions(1, 0, 0, 0, "legacy", 1, 0, 10, 0.5, true, 0, ExactLethal: true);
                var game = Fixture();
                var own = game.CurrentPlayer;
                int actor = own.PlayerId;
                own.Opponent.Hero.Health = 5;
                var wisp = (Minion)Add(own, "CS2_231", Zone.PLAY);
                var yeti = (Minion)Add(own, "CS2_182", Zone.PLAY);
                wisp.IsExhausted = false;
                yeti.IsExhausted = false;
                var tasks = LegalTasks(game);
                var exact = new LethalJob(Fair(game), cap: 800);
                while (!exact.IsDone) exact.StepNode();
                int v7 = V7Lethal(game, actor, tasks, 3000);
                Require(own.Opponent.SecretZone.Count == 0 && v7 >= 0 && tasks[v7].Source == yeti &&
                    exact.Result.Outcome == LethalOutcome.Found && exact.Result.Line.Count == 2 &&
                    exact.Result.Line[0].Source == wisp.Id, "The priority fixture did not distinguish V7 from Exact.");
                var trace = Trace(actor);
                trace.BeforeDecision(game);
                var policy = new AutoStoneSeatPolicy(new SrbMockEvaluator(), seed, actor, primary, 0, 3000, search, trace, 0, 1);
                var first = policy.Choose(game, tasks.ToList(), false);
                Require(policy.LethalHits == 1 && BotAction.From(first).Equals(BotAction.From(tasks[v7])),
                    "Choose did not select the V7 lethal ahead of the distinct exact line.");

                foreach (bool withTaunt in new[] { false, true })
                {
                    game = Fixture();
                    own = game.CurrentPlayer;
                    actor = own.PlayerId;
                    own.BaseMana = 2;
                    own.Opponent.Hero.Health = withTaunt ? 4 : 7;
                    yeti = (Minion)Add(own, "CS2_182", Zone.PLAY);
                    yeti.IsExhausted = false;
                    var frostbolt = Add(own, "CS2_024", Zone.HAND);
                    var taunt = withTaunt ? Add(own.Opponent, "CS2_125", Zone.PLAY) : null;
                    tasks = LegalTasks(game);
                    Require(V7Lethal(game, actor, tasks, 3000) == -1, "The face-attack probe found the fallback lethal.");
                    trace = Trace(actor);
                    trace.BeforeDecision(game);
                    policy = new AutoStoneSeatPolicy(new SrbMockEvaluator(), seed, actor, primary, 0, 3000, search, trace, 0, 1);
                    first = policy.Choose(game, tasks.ToList(), false);
                    Require(policy.LethalHits == 1 && (withTaunt
                        ? first.Source == frostbolt && first.ActionTarget == taunt
                        : first.ActionTarget == own.Opponent.Hero), "Choose missed the exact fair lethal.");
                    Apply(game, first);
                    trace.BeforeDecision(game);
                    var second = policy.Choose(game, LegalTasks(game).ToList(), false);
                    var sources = new[] { BotAction.From(first).Source, BotAction.From(second).Source };
                    Require(policy.PlanReuseHits == 1 && policy.LethalHits == 1 && sources.ToHashSet().SetEquals([frostbolt.Id, yeti.Id]),
                        "Choose did not reuse the multi-step exact line.");
                    Apply(game, second);
                    Require(game.State == State.COMPLETE && Winner(game) == actor, "The cached fair line did not win in the simulator.");
                }
            });

            Verify("deterministic_lethal_budget", () =>
            {
                var opts = V7Options(["rollout_k=16", "gumbel_m=12", "exact_lethal=1", "ev_rerank_top=6",
                    "ev_worlds=12", "ev_rerank_rollout=1"]);
                var baseline = AutoSearch(opts);
                opts["deterministic_search"] = "1";
                var search = AutoSearch(opts);
                Require(!baseline.DeterministicSearch && search == (baseline with { DeterministicSearch = true }),
                    "The deterministic flag changed other search options.");

                var faceGame = Fixture();
                var faceOwn = faceGame.CurrentPlayer;
                faceOwn.Opponent.Hero.Health = 4;
                var faceYeti = (Minion)Add(faceOwn, "CS2_182", Zone.PLAY);
                faceYeti.IsExhausted = false;
                var faceTasks = LegalTasks(faceGame);
                int timed = V7Lethal(faceGame, faceOwn.PlayerId, faceTasks, 0);
                int fixedBudget = V7Lethal(faceGame, faceOwn.PlayerId, faceTasks, 0, deterministicSearch: true);
                Require(timed == -1 && fixedBudget >= 0 && faceTasks[fixedBudget].Source == faceYeti,
                    "The face probe did not switch from the wall clock to the attack budget.");

                foreach (int lethalMs in new[] { 1, 15 })
                {
                    var game = Fixture();
                    var own = game.CurrentPlayer;
                    int actor = own.PlayerId;
                    own.BaseMana = 2;
                    own.Opponent.Hero.Health = 4;
                    var yeti = (Minion)Add(own, "CS2_182", Zone.PLAY);
                    yeti.IsExhausted = false;
                    var frostbolt = Add(own, "CS2_024", Zone.HAND);
                    var taunt = Add(own.Opponent, "CS2_125", Zone.PLAY);
                    var trace = Trace(actor);
                    trace.BeforeDecision(game);
                    var policy = new AutoStoneSeatPolicy(new SrbMockEvaluator(), seed, actor, primary, 0, lethalMs,
                        search, trace, 0, 1);
                    var chosen = policy.Choose(game, LegalTasks(game).ToList(), false);
                    Require(policy.LethalHits == 1 && chosen.Source == frostbolt && chosen.ActionTarget == taunt,
                        "The deterministic exact fallback missed the verified lethal.");
                }
            });

            Verify("trailing_hp_v31", () =>
            {
                var game = Fixture();
                var own = game.CurrentPlayer;
                Power(own, "CS2_102");
                var minion = Add(own, "CS2_231", Zone.HAND);
                own.BaseMana = minion.Cost + 2;
                var tasks = LegalTasks(game);
                int root = Array.FindIndex(tasks, t => t.Source == minion);
                foreach (string mode in new[] { "max", "mean", "world2max" })
                {
                    var config = new AutoSearchOptions(8, 0, 0, 0, "gumbel", 2, 0, 10, 0.5, false, 0,
                        QAgg: mode, TrailingHp: true);
                    var evaluator = new TrailingPowerVerifyEvaluator();
                    var snapshot = Search(game, config, new float[tasks.Length], evaluator: evaluator, requiredRoot: root).Snapshot;
                    var synthetic = snapshot.AllRollouts.Where(r => r.Lane.OriginalLane != null).ToArray();
                    Require(synthetic.Length == (mode == "world2max" ? 2 : 1) && evaluator.SharedBatch &&
                        snapshot.Visits.Sum(v => (long)v) == snapshot.TotalK &&
                        snapshot.QStats.WorldVisits(root, 0) + (mode == "world2max" ? snapshot.QStats.WorldVisits(root, 1) : 0) ==
                            snapshot.TotalK && snapshot.ChosenBestLane.OriginalLane != null &&
                        synthetic.All(r => r.Score == 2 && r.Lane.Path.Select(p => p.Type).SequenceEqual(
                            new[] { PlayerTaskType.PLAY_CARD, PlayerTaskType.HERO_POWER, PlayerTaskType.END_TURN }) &&
                            r.Lane.Log.Count == r.Lane.OriginalLane.Log.Count + 1),
                        $"Trailing hero power did not share the endpoint batch or changed visit accounting for {mode}.");
                }

                var passGame = Fixture();
                Power(passGame.CurrentPlayer, "CS2_102");
                passGame.CurrentPlayer.BaseMana = 2;
                var passTasks = LegalTasks(passGame);
                int passRoot = Array.FindIndex(passTasks, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
                int powerRoot = Array.FindIndex(passTasks, t => t.PlayerTaskType == PlayerTaskType.HERO_POWER);
                Require(passTasks.Length == 2 && passRoot >= 0 && powerRoot >= 0,
                    "Direct-pass fixture needs only a legal Warrior power and END_TURN.");
                var passLogits = new float[passTasks.Length];
                passLogits[powerRoot] = -2;
                foreach (string mode in new[] { "max", "mean", "world2max" })
                {
                    foreach (double scale in new[] { 0, 0.01 })
                    {
                        var config = new AutoSearchOptions(4, 0, 0, 0, "gumbel", 1, scale, 10, 0.5, false, 0,
                            QAgg: mode, TrailingHp: true);
                        var (result, snapshot) = Search(passGame, config, passLogits, evaluator: new TrailingPowerVerifyEvaluator());
                        var chosen = snapshot.ChosenBestLane;
                        Require(snapshot.InitialActive.SequenceEqual(new[] { passRoot }) &&
                            chosen?.OriginalLane?.RootIndex == passRoot && chosen.RootIndex == powerRoot &&
                            result.Chosen == powerRoot && result.Path.SequenceEqual(
                                new[] { BotAction.From(passTasks[powerRoot]), BotAction.From(passTasks[passRoot]) }) &&
                            Math.Abs(result.BestQ[powerRoot] - 2) < 1e-9 && Math.Abs(result.BestQ[passRoot] + 0.25) < 1e-9 &&
                            result.Visits[powerRoot] == 0 && result.Visits.Sum(v => (long)v) == snapshot.TotalK &&
                            snapshot.QStats.WorldVisits(powerRoot, 0) == 0 &&
                            (mode != "world2max" || snapshot.QStats.WorldVisits(powerRoot, 1) == 0),
                            $"Direct-pass sibling did not select the legal zero-visit power root for {mode} at scale {scale}.");
                    }
                }
                var forced = Search(passGame, new AutoSearchOptions(4, 0, 0, 0, "gumbel", 1, 0, 10, 0.5, false, 0,
                    TrailingHp: true), passLogits, evaluator: new TrailingPowerVerifyEvaluator(), requiredRoot: passRoot);
                Require(forced.Result.Chosen == passRoot && double.IsNegativeInfinity(forced.Result.BestQ[powerRoot]) &&
                    forced.Snapshot.AllRollouts.All(r => r.Lane.OriginalLane == null),
                    "A forced END_TURN admitted a sibling from the hero-power root.");

                Power(passGame.CurrentPlayer, "HERO_10bp");
                passGame.CurrentPlayer.BaseMana = 1;
                passTasks = LegalTasks(passGame);
                passRoot = Array.FindIndex(passTasks, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
                powerRoot = Array.FindIndex(passTasks, t => t.PlayerTaskType == PlayerTaskType.HERO_POWER);
                Require(passGame.CurrentPlayer.RemainingMana == 1 && passTasks.Length == 2 && passRoot >= 0 && powerRoot >= 0,
                    "The one-mana fixture needs only a legal Demon Hunter power and END_TURN.");
                passLogits = new float[passTasks.Length];
                passLogits[powerRoot] = -2;
                string plans = options.GetValueOrDefault("deck_plans", "runs/v97-two-layer/deck_plans_top10.json");
                var plan = TwoLayerPlanBook.Load(plans).Plan(planDeck);
                Require(plan is { HeroPowerFloatPenalty: > 0 }, "The fixture needs a nonzero legacy hero-power penalty.");
                var passConfig = new AutoSearchOptions(4, 0, 0, 0, "gumbel", 1, 0, 10, 0.5, false, 0,
                    DeckPlans: plans, TrailingHp: true);
                var legacyPass = Search(passGame, passConfig with { PlanEval = true, TrailingHp = false }, passLogits,
                    label: planDeck, evaluator: new TrailingPowerVerifyEvaluator());
                Require(Math.Abs(legacyPass.Result.BestQ[passRoot] + plan.HeroPowerFloatPenalty * passConfig.PlanScale) < 1e-12,
                    "The legacy penalty did not apply to an affordable one-mana hero power.");
                foreach (bool planEval in new[] { false, true })
                {
                    var (result, snapshot) = Search(passGame, passConfig with { PlanEval = planEval }, passLogits,
                        label: planDeck, evaluator: new TrailingPowerVerifyEvaluator());
                    var bare = snapshot.AllRollouts.First(r => r.Lane.OriginalLane == null && r.Lane.RootIndex == passRoot);
                    var sibling = snapshot.ChosenBestLane;
                    Require(bare.Lane.Path.Count == 1 && bare.Lane.TwoLayerScore.PlanBonus == -0.25 &&
                        result.BestQ[passRoot] == -0.25 && result.Chosen == powerRoot &&
                        sibling?.OriginalLane?.RootIndex == passRoot && sibling.TwoLayerScore.PlanBonus == 0 &&
                        sibling.Path.Select(p => p.Type).SequenceEqual(
                            new[] { PlayerTaskType.HERO_POWER, PlayerTaskType.HERO_ATTACK, PlayerTaskType.END_TURN }) &&
                        result.BestQ[powerRoot] == 2,
                        $"One-mana pass and synthesized power scores disagreed with plan evaluation set to {planEval}.");
                }

                Power(own, "HERO_10bp");
                own.Hero.AddWeapon((Weapon)Entity.FromCard(own, Cards.FromId("CS2_106")));
                tasks = LegalTasks(game);
                int hp = Array.FindIndex(tasks, t => t.PlayerTaskType == PlayerTaskType.HERO_POWER);
                int attack = Array.FindIndex(tasks, t => t.PlayerTaskType == PlayerTaskType.HERO_ATTACK);
                Require(hp >= 0 && attack >= 0, "Demon Hunter fixture needs a legal power and weapon attack.");
                var logits = new float[tasks.Length];
                var bias = TwoLayerRolloutLogits(logits, tasks, null, 1, trailingHp: true);
                Require(bias[hp] == 1.8f && bias[attack] == -1.4f && logits.All(x => x == 0) &&
                    ReferenceEquals(logits, TwoLayerRolloutLogits(logits, tasks, null, 2, trailingHp: true)),
                    "Demon Hunter rollout ordering did not favor powering before attacking on odd lanes.");
                logits[hp] = -10;
                var protect = new AutoSearchOptions(4, 0, 0, 0, "gumbel", 2, 0, 10, 0.5, false, 0, TrailingHp: true);
                Require(Search(game, protect, logits).Snapshot.InitialActive.Contains(hp),
                    "Trailing hero power did not protect the legal attack power at the root.");

                own.Opponent.Hero.Health = 4;
                tasks = LegalTasks(game);
                root = Array.FindIndex(tasks, t => t.Source == minion);
                var lethal = Search(game, protect with { QAgg = "world2max", AntiOptimism = true }, new float[tasks.Length],
                    evaluator: new TrailingPowerVerifyEvaluator(), requiredRoot: root).Snapshot;
                Require(lethal.ChosenBestLane.VerifiedSiblingWin && lethal.Visits.Sum(v => (long)v) == lethal.TotalK &&
                    lethal.ChosenBestLane.Path.Select(p => p.Type).SequenceEqual(
                        new[] { PlayerTaskType.PLAY_CARD, PlayerTaskType.HERO_POWER, PlayerTaskType.HERO_ATTACK }),
                    "The trailing face attack did not verify in both worlds or counted as another visit.");
            });

            Verify("blunder_guards_and_race_v31", () =>
            {
                var game = Fixture();
                var own = game.CurrentPlayer;
                own.BaseMana = 6;
                own.Hero.AddWeapon((Weapon)Entity.FromCard(own, Cards.FromId("CS2_106")));
                var weapon = Add(own, "CS2_106", Zone.HAND);
                var coin = Add(own, "GAME_005", Zone.HAND);
                Power(own, "CS1h_001");
                own.Opponent.Hero.Health = 29;
                var config = new AutoSearchOptions(4, 0, 0, 0, "gumbel", 1, 0, 10, 0.5, false, 0, BlunderGuards: true);
                Require(Penalty(t => t.Source == weapon) == -0.75, "An unswung weapon overwrite was not penalized.");
                Require(Penalty(t => t.Source == coin) == -0.80, "Coin as the last action with mana left was not penalized.");
                Require(Penalty(t => t.PlayerTaskType == PlayerTaskType.HERO_POWER && t.ActionTarget == own.Opponent.Hero) == -0.90,
                    "An enemy hero heal was not penalized.");
                Power(own, "CS2_083b");
                Require(Penalty(t => t.PlayerTaskType == PlayerTaskType.HERO_POWER) == -0.75,
                    "A weapon-replacing hero power was not penalized.");

                var unable = (Minion)Add(own, "CS2_182", Zone.PLAY);
                unable[GameTag.CANT_ATTACK] = 1;
                own.Hero.IsFrozen = true;
                Require(TwoLayerBoardDamage(own) == 0 && TwoLayerBoardDamage(own, blunderGuards: false) == 7,
                    "Board damage did not gate the CantAttack minion and frozen weapon correction.");

                string plans = options.GetValueOrDefault("deck_plans", "runs/v97-two-layer/deck_plans_top10.json");
                var book = TwoLayerPlanBook.Load(plans);
                const string beatdown = "\u6d77\u76d7\u6218";
                Add(own, "CS2_182", Zone.PLAY);
                Add(own.Opponent, "CS2_182", Zone.PLAY);
                own.Hero.Health = 7;
                own.Opponent.Hero.Health = 4;
                int actor = own.PlayerId;
                var legacy = AnalyzeTurnSituation(game, actor, book, beatdown);
                var ahead = AnalyzeTurnSituation(game, actor, book, beatdown, blunderGuards: true);
                Require(legacy.PrimaryIntent == TurnIntent.Stabilize && ahead.PrimaryIntent == TurnIntent.PushFace &&
                    ahead.MyClock == 1 && ahead.OppClock == 2 && ahead.IntentReasonZh == "\u5feb\u653b\u7ade\u901f\u9886\u5148, 敌2回合/我1回合",
                    "A favorable beatdown race did not override the role switches.");
                own.Hero.Health = 4;
                Require(AnalyzeTurnSituation(game, actor, book, beatdown, blunderGuards: true).PrimaryIntent == TurnIntent.Stabilize,
                    "The race rule overrode immediate board lethal danger.");

                double Penalty(Predicate<PlayerTask> select)
                {
                    var legal = LegalTasks(game);
                    int index = Array.FindIndex(legal, select);
                    Require(index >= 0, "The blunder action was not legal in the fixture.");
                    return Search(game, config, new float[legal.Length], evaluator: new TrailingPowerVerifyEvaluator(),
                        requiredRoot: index).Snapshot.ChosenBestLane.TwoLayerScore.PlanBonus;
                }
            });

            Verify("root_dedupe_pos", () =>
            {
                var game = Fixture();
                var own = game.CurrentPlayer;
                own.BaseMana = 5;
                own.Hero.Health = 10;
                Add(own, "CS2_182", Zone.PLAY);
                Add(own, "CS2_182", Zone.PLAY);
                var vanilla = Add(own, "CS2_231", Zone.HAND);
                var taunt = Add(own, "CS2_179", Zone.HAND);
                var legal = LegalTasks(game);
                var logits = legal.Select(t => t.Source?.Id == vanilla.Id ? 5f :
                    t.PlayerTaskType == PlayerTaskType.END_TURN ? 1f : -5f).ToArray();
                var config = new AutoSearchOptions(6, 0, 0, 0, "gumbel", 2, 0, 10, 0.5, false, 0);
                var a = Search(game, config, logits).Snapshot;
                var b = Search(game, config with { RootDedupePos = true }, logits).Snapshot;
                var c = Search(game, config with { RootDedupePos = true, IntentSearch = true }, logits).Snapshot;
                Require(a.InitialActive.All(i => a.Moves[i].Source == vanilla.Id) &&
                    b.InitialActive.Count(i => b.Moves[i].Source == vanilla.Id) == 1 &&
                    c.InitialActive.Any(i => c.Moves[i].Source == taunt.Id), "Placement dedupe or defense protection failed.");
                var ranked = a.InitialActive;
                Require(TwoLayerRoots(a.Moves, ranked, ranked.Length).SequenceEqual(ranked),
                    "Dedupe did not backfill alternate positions.");
            });

            Verify("anti_optimism_safe_lethal", () =>
            {
                foreach (var mode in new[] { "world2max", "world2max_lethal" })
                {
                    foreach (bool boost in new[] { false, true })
                        Require(EffectiveQAgg(mode, boost, cautiousTurn: true) == "world2cautious",
                            "A cautious turn did not use cautious aggregation.");
                    Require(EffectiveQAgg(mode, false, cautiousTurn: false) == "world2max",
                        "A safe turn did not use normal two-world aggregation.");
                    Require(EffectiveQAgg(mode, true, antiOptimism: true) == "world2max",
                        "An offensive boost with anti-optimism did not use normal two-world aggregation.");
                }
                Require(EffectiveQAgg("world2max_lethal", true) == "max",
                    "An offensive boost without anti-optimism changed legacy aggregation.");
                var q = new AutoQAggregation("world2cautious", 2, 2, 0);
                q.Record(0, 0, 1_000_000);
                q.Record(0, 1, -1_000_000);
                q.Record(1, 0, 0);
                q.Record(1, 1, 0);
                Require(Math.Abs(q.AggProb(0) - 0.175) < 1e-12 && q.AggProb(1) == 0.5,
                    "Cautious aggregation did not downweight the high roll.");
                Require(CautiousRootCount(20, 8, 16, false) == 6, "K=16 must leave budget after dual coverage.");
                var game = Fixture();
                var own = game.CurrentPlayer;
                own.BaseMana = 8;
                own.Hero.Health = 4;
                ((Minion)Add(own.Opponent, "CS2_182", Zone.PLAY)).IsExhausted = true;
                Add(own, "CS2_231", Zone.PLAY);
                Add(own, "CS2_231", Zone.PLAY);
                Add(own, "CS2_179", Zone.HAND);
                Add(own, "CS2_182", Zone.HAND);
                Add(own, "CS2_231", Zone.HAND);
                var config = new AutoSearchOptions(16, 0, 0, 0, "gumbel", 8, 0, 10, 0.5, false, 64,
                    "world2max_lethal", AntiOptimism: true);
                var snapshot = Search(game, config, new float[LegalTasks(game).Length]).Snapshot;
                Require(snapshot.SecondRoot != null && snapshot.LethalBoostTriggered && snapshot.TotalK == 32 &&
                    snapshot.Visits.Sum() <= snapshot.TotalK && snapshot.InitialActive.All(i =>
                        snapshot.QStats.WorldVisits(i, 0) > 0 && snapshot.QStats.WorldVisits(i, 1) > 0),
                    "Danger boost exceeded budget or dropped phase-zero world coverage.");
                var fixedBudget = config with { LethalK = 16, RootDedupePos = true };
                var logits = new float[LegalTasks(game).Length];
                var danger = Search(game, fixedBudget, logits).Snapshot;
                Require(!danger.LethalBoostTriggered && danger.InitialActive.Length == 6 &&
                    danger.InitialActive.All(i => danger.QStats.WorldVisits(i, 0) > 0 && danger.QStats.WorldVisits(i, 1) > 0),
                    "Board danger without a boost did not use six dual-covered roots.");

                own.Hero.Health = 30;
                var safe = Search(game, fixedBudget, logits).Snapshot;
                Require(!safe.LethalBoostTriggered && safe.SecondRoot != null && safe.InitialActive.Length == 8,
                    "Safe turn did not retain eight roots and two worlds.");
                var offensive = Search(game, config, logits, boost: true).Snapshot;
                Require(offensive.LethalBoostTriggered && offensive.TotalK == config.LethalK && offensive.SecondRoot != null &&
                    offensive.InitialActive.Length == Math.Min(12, logits.Length),
                    "Offensive boost used defensive root limits or dropped the second world.");

                own.Opponent.Hero.Health = 6;
                own.Opponent.Hero.Armor = 0;
                var fireball = Add(own, "CS2_029", Zone.HAND);
                var other = game.CloneExact(history: true);
                var otherOwn = other.CurrentPlayer;
                otherOwn.SetasideZone.Add(otherOwn.HandZone.Remove(otherOwn.HandZone.Single(x => x.Id == fireball.Id)));
                var from = Fair(game);
                var to = Fair(other);
                var line = from.Actions.Single(a => a.Source == fireball.Id && a.Target == own.Opponent.Hero.Id);
                var pass = from.Actions.Single(a => a.Type == PlayerTaskType.END_TURN);
                Require(ReplayWinsInOtherWorld(from, [line]) && !ReplayWinsInOtherWorld(to, [line]) &&
                    !ReplayWinsInOtherWorld(from, [pass, line]), "Cross-world replay accepted an illegal or nonlethal line.");
            });

            Verify("board_lethal_and_defense_fallback", () =>
            {
                var game = Fixture();
                var own = game.CurrentPlayer;
                own.BaseMana = 4;
                own.Hero.Health = 4;
                ((Minion)Add(own.Opponent, "CS2_182", Zone.PLAY)).IsExhausted = true;
                var taunt = Add(own, "CS2_179", Zone.HAND);
                var logits = LegalTasks(game).Select(t => t.PlayerTaskType == PlayerTaskType.END_TURN ? 8f : -8f).ToArray();
                var config = new AutoSearchOptions(4, 0, 0, 0, "gumbel", 1, 0, 10, 0.5, false, 0, "world2max",
                    ThreatEval: true);
                var danger = Search(game, config, logits).Snapshot;
                Require(danger.ChosenBestLane.TwoLayerScore.ThreatPenalty == 8, "Bare pass did not receive exact lethal penalty.");
                var defended = Search(game, config with { DefenseFallback = true }, logits).Snapshot;
                Require(defended.Moves[defended.Chosen].Source == taunt.Id &&
                    defended.ChosenBestLane.Path.Last().Type == PlayerTaskType.END_TURN &&
                    defended.ChosenBestLane.SurvivesBoard && defended.ChosenBestLane.TwoLayerScore.ThreatPenalty < 8 &&
                    defended.QStats.WorldVisits(defended.Chosen, 0) == 1 && defended.QStats.WorldVisits(defended.Chosen, 1) == 1,
                    "Defense fallback failed to replay, score, or select the omitted taunt in both worlds.");
                var alreadySafe = Search(game, config with { GumbelM = 2, DefenseFallback = true }, logits).Snapshot;
                Require(alreadySafe.Visits.Sum() == alreadySafe.TotalK, "Rescue ran despite an existing surviving line.");

                var clock = config with { EotEval = "delta", QNorm = "minmax", ClockMode = "only", ClockDisableDeckSetup = true };
                var model = new ClockVerifyEvaluator(flat: true);
                var clockDanger = Search(game, clock, logits, evaluator: model).Snapshot.ChosenBestLane;
                var clockRescue = Search(game, clock with { DefenseFallback = true }, logits, evaluator: model).Snapshot.ChosenBestLane;
                Require(clockDanger.TwoLayerScore.TotalScore == .5 - 8 && clockRescue is { SurvivesBoard: true, Clock.PWin: .5f } &&
                    clockRescue.Path[0].Source == taunt.Id && model.ClockCalls > 0 && model.DeltaCalls == 0,
                    "Clock scoring dropped the threat penalty or defense fallback.");
            });

            Verify("plan_eval_and_explain", () =>
            {
                string plans = options.GetValueOrDefault("deck_plans", "runs/v97-two-layer/deck_plans_top10.json");
                var book = TwoLayerPlanBook.Load(plans);
                var plan = book.Plan(planDeck);
                Require(ReferenceEquals(book, TwoLayerPlanBook.Load(plans)) && plan != null &&
                    book.Plan("unlisted") == null && plan.MustKillBonus.ContainsKey("JAIL_880") &&
                    plan.MustKillBonus.ContainsKey("BE_055"), "Plan book was not cached or threats were not merged.");
                var game = Fixture();
                var own = game.CurrentPlayer;
                var setup = Add(own, "CATA_565", Zone.HAND);
                own.BaseMana = setup.Cost;
                var sit = AnalyzeTurnSituation(game, own.PlayerId, book, planDeck);
                Require(sit.PrimaryIntent == TurnIntent.SetupValue && sit.AffordableSetupIds.Contains("CATA_565"),
                    "Affordable setup did not classify as SetupValue.");
                var setupOnly = plan with { AvoidBlunderCards = [], BoardControlBias = 0, FacePushBias = 0 };
                double SetupBonus(TurnSituation situation, bool exact = false) =>
                    TwoLayerPlanBonus(setupOnly, situation, own.Opponent, null,
                        [new TwoLayerPlay("CATA_565", false, false, true)], false, exact, 1);
                Require(Math.Abs(SetupBonus(sit) - 0.85) < 1e-12 &&
                    Math.Abs(SetupBonus(sit with { PrimaryIntent = TurnIntent.Stabilize }) - 0.34) < 1e-12 &&
                    SetupBonus(sit with { OppBoardLethalDanger = true }) == 0 && SetupBonus(sit, exact: true) == 0,
                    "Safe setup bonus did not respect Stabilize intent, root danger, or exact lethal.");
                var otherPlay = new TwoLayerPlay("CS2_231", false, false, true);
                var setupRule = setupOnly.SetupCards.Single(s => s.CardId == "CATA_565");
                foreach (var (id, expected) in new[] { ("BE_146", 0.12), ("TLC_817", 0.12), ("DINO_410", 0d), ("CATA_565", 0d) })
                {
                    var orderPlan = setupOnly with { SetupCards = [setupRule with { CardId = id }] };
                    var setupPlay = new TwoLayerPlay(id, false, false, true);
                    double OrderBonus(List<TwoLayerPlay> plays, bool guards) =>
                        TwoLayerPlanBonus(orderPlan, sit, own.Opponent, null, plays, false, false, 1, guards);
                    Require(Math.Abs(OrderBonus([setupPlay, otherPlay], true) - OrderBonus([otherPlay, setupPlay], true) - expected) < 1e-12 &&
                        OrderBonus([setupPlay, otherPlay], false) == OrderBonus([otherPlay, setupPlay], false),
                        $"Setup-first scoring awarded the wrong order bonus for {id}.");
                }
                string path = Path.Combine(temporary, "explain.jsonl");
                var config = new AutoSearchOptions(4, 0, 0, 0, "gumbel", 2, 0, 10, 0.5, false, 0,
                    PlanEval: true, ThreatEval: true, DeckPlans: plans, ExplainLog: path);
                var logits = LegalTasks(game).Select(t => t.PlayerTaskType == PlayerTaskType.END_TURN ? 1f : 0f).ToArray();
                var result = Search(game, config, logits, label: planDeck, evaluator: new TwoLayerVerifyEvaluator());
                Require(result.Snapshot.Moves[result.Result.Chosen].Source == setup.Id, "Plan bonus did not flip the raw ranking.");
                var entry = JsonSerializer.Deserialize<TwoLayerExplanation>(File.ReadLines(path).Single());
                Require(entry is { FlippedFromRawA: true, Intent: "SetupValue" } &&
                    Math.Abs(entry.PlanBonus - (0.85 + 0.20) * config.PlanScale) < 1e-12 &&
                    entry.Deck == planDeck && entry.Turn == game.Turn && entry.Seat == own.PlayerId &&
                    entry.ScoreA < entry.RawTop1ScoreA && entry.TotalScore == entry.ScoreA + entry.PlanBonus - entry.ThreatPenalty &&
                    entry.ChosenActions.Length == 2 && entry.RawTop1Actions.Length == 1 &&
                    entry.RationaleZh.Contains("改判原A#1", StringComparison.Ordinal), "Explanation fields disagree with the rollout scores.");
                Parallel.For(0, 16, i => WriteTwoLayerExplanation(path, entry with { Seed = i }));
                Require(File.ReadLines(path).Select(line => JsonSerializer.Deserialize<TwoLayerExplanation>(line))
                    .Select(row => row.Seed).Distinct().Count() == 17, "Concurrent explanation records were corrupted.");
            });

            Verify("clock_default_parity_and_scoring", () =>
            {
                var settings = new Dictionary<string, string>
                {
                    ["eot_eval"] = "delta", ["rollout_k"] = "4", ["gumbel_m"] = "2", ["gumbel_scale"] = "0",
                    ["explain_log"] = Path.Combine(temporary, "clock-default.jsonl")
                };
                var defaults = AutoSearch(settings);
                settings["clock_mode"] = "off";
                settings["clock_disable_deck_setup"] = "0";
                settings["clock_lambda"] = "0";
                settings["explain_log"] = Path.Combine(temporary, "clock-off.jsonl");
                var off = AutoSearch(settings);
                Require((off with { ExplainLog = defaults.ExplainLog }) == defaults, "Explicit clock defaults changed the options.");
                var game = Fixture();
                var own = game.CurrentPlayer;
                var setup = Add(own, "CATA_565", Zone.HAND);
                own.BaseMana = setup.Cost;
                var logits = LegalTasks(game).Select(t => t.PlayerTaskType == PlayerTaskType.END_TURN ? 1f : 0f).ToArray();
                var model = new ClockVerifyEvaluator();
                var baseline = Search(game, defaults, logits, evaluator: model).Result;
                var disabled = Search(game, off, logits, evaluator: model).Result;
                Require(model.ClockCalls == 0 && model.DeltaCalls > 0 &&
                    JsonSerializer.SerializeToUtf8Bytes(baseline with { PathRoot = null }).AsSpan().SequenceEqual(
                        JsonSerializer.SerializeToUtf8Bytes(disabled with { PathRoot = null })) &&
                    File.ReadAllBytes(defaults.ExplainLog).AsSpan().SequenceEqual(File.ReadAllBytes(off.ExplainLog)),
                    "Default and explicit off paths differed or used clock inference.");
                using (var json = JsonDocument.Parse(File.ReadLines(off.ExplainLog).Single()))
                    Require(!json.RootElement.TryGetProperty("RootGoldfishExp", out _) &&
                        !json.RootElement.TryGetProperty("ChosenPWinRace", out _), "Off mode serialized clock fields.");

                foreach (string mode in new[] { "add", "only" })
                {
                    string path = Path.Combine(temporary, $"clock-{mode}.jsonl");
                    var config = off with { ClockMode = mode, ClockLambda = 1, ExplainLog = path };
                    int deltaCalls = model.DeltaCalls;
                    var result = Search(game, config, logits, evaluator: model);
                    Require(result.Result.Chosen != baseline.Chosen && result.Snapshot.Moves[result.Result.Chosen].Source == setup.Id &&
                        model.ClockCalls > 0 && model.DeltaCalls == deltaCalls, $"{mode} failed to rank by the clock batch.");
                    var entry = JsonSerializer.Deserialize<TwoLayerExplanation>(File.ReadLines(path).Single());
                    Require(entry is { RootGoldfishExp: 9, ChosenGoldfishExp: 7.5f, RootSurvivalExp: 5,
                            ChosenSurvivalExp: 4, ChosenPWinRace: 0.75f, FlippedFromRawA: true } &&
                        entry.TotalScore == (mode == "add" ? 0.875 : 0.75) &&
                        entry.RationaleZh.Contains("空过时钟 9→7.5，生存时钟 5→4，P(先斩) = 0.75", StringComparison.Ordinal),
                        $"{mode} explanation used the wrong root or chosen candidate values.");
                }

                var active = off with { ClockMode = "add" };
                ExpectClockError<InvalidOperationException>(() => active.RequireClockHead(new TwoLayerVerifyEvaluator()), "clock head");
                settings["clock_mode"] = "only";
                settings["eot_eval"] = "neural";
                ExpectClockError<ArgumentException>(() => AutoSearch(settings), "eot_eval=delta");
                settings["eot_eval"] = "delta";
                settings["clock_lambda"] = "NaN";
                ExpectClockError<ArgumentException>(() => AutoSearch(settings), "clock_lambda");
                settings["clock_lambda"] = "0";
                foreach (string mode in new[] { "add", "only" })
                {
                    settings["clock_mode"] = mode;
                    settings["rollout_k"] = "4";
                    Require(AutoSearch(settings).SearchMode == "gumbel", "Active clock mode did not use the Gumbel default.");
                    settings["search_mode"] = "legacy";
                    ExpectClockError<ArgumentException>(() => AutoSearch(settings), "search_mode=gumbel");
                    settings["search_mode"] = "gumbel";
                    settings["rollout_k"] = "1";
                    ExpectClockError<ArgumentException>(() => AutoSearch(settings, duel: true), "rollout_k > 1");
                    settings.Remove("search_mode");
                    ExpectClockError<ArgumentException>(() => AutoSearch(settings), "search_mode=gumbel");
                }
            });

            Verify("clock_disable_deck_setup", () =>
            {
                string plans = options.GetValueOrDefault("deck_plans", "runs/v97-two-layer/deck_plans_top10.json");
                var book = TwoLayerPlanBook.Load(plans);
                var game = Fixture();
                var own = game.CurrentPlayer;
                var setup = Add(own, "CATA_565", Zone.HAND);
                own.BaseMana = setup.Cost;
                var logits = LegalTasks(game).Select(t => t.PlayerTaskType == PlayerTaskType.END_TURN ? 1f : 0f).ToArray();
                var config = AutoSearch(new Dictionary<string, string>
                {
                    ["eot_eval"] = "delta", ["rollout_k"] = "4", ["gumbel_m"] = "2", ["gumbel_scale"] = "0",
                    ["clock_mode"] = "only", ["plan_eval"] = "1", ["threat_eval"] = "1", ["deck_plans"] = plans
                });
                var off = config with { ClockDisableDeckSetup = true };
                var model = new ClockVerifyEvaluator(flat: true);
                var enabled = Search(game, config, logits, label: planDeck, evaluator: model);
                var disabled = Search(game, off, logits, label: planDeck, evaluator: model);
                Require(enabled.Snapshot.Moves[enabled.Result.Chosen].Source == setup.Id &&
                    disabled.Snapshot.Moves[disabled.Result.Chosen].Type == PlayerTaskType.END_TURN &&
                    disabled.Snapshot.AllRollouts.All(r => r.Lane.TwoLayerScore.PlanBonus == 0),
                    "Disabling deck setup did not remove its candidate bonus.");
                var ordered = Enumerable.Range(0, logits.Length).OrderByDescending(i => logits[i]).ToArray();
                var tasks = LegalTasks(game);
                var moves = Array.ConvertAll(tasks, BotAction.From);
                int[] protectedRoots = [ordered[0]], neutralRoots = [ordered[0]];
                var neutral = AnalyzeTurnSituation(game, own.PlayerId, book, planDeck, disableDeckSetup: true);
                ProtectTwoLayerRoots(tasks, moves, ordered, protectedRoots, AnalyzeTurnSituation(game, own.PlayerId, book, planDeck),
                    book.Plan(planDeck));
                ProtectTwoLayerRoots(tasks, moves, ordered, neutralRoots, neutral, book.Plan(planDeck));
                Require(moves[protectedRoots[0]].Source == setup.Id && neutralRoots[0] == ordered[0],
                    "Setup root protection was not disabled.");
                own.Hero.Health = 1;
                Require(AnalyzeTurnSituation(game, own.PlayerId, book, planDeck).PrimaryIntent == TurnIntent.Stabilize &&
                    AnalyzeTurnSituation(game, own.PlayerId, book, planDeck, disableDeckSetup: true).PrimaryIntent == TurnIntent.ControlBoard,
                    "Deck role thresholds still apply in neutral mode.");
                Add(own.Opponent, "CS2_182", Zone.PLAY);
                var danger = AnalyzeTurnSituation(game, own.PlayerId, book, planDeck, disableDeckSetup: true);
                Require(neutral.AffordableSetupIds.Count == 0 && danger is { PrimaryIntent: TurnIntent.Stabilize, OppBoardLethalDanger: true } &&
                    ReferenceEquals(neutral.MustKillBonus, danger.MustKillBonus) && danger.MustKillBonus.ContainsKey("JAIL_880"),
                    "Disabling setup changed board danger or must-kill checks.");
            });

            Verify("clock_wire", VerifyClockWire);

            Verify("clock_terminal_endpoints", () =>
            {
                string path = Path.Combine(temporary, "clock-terminal.jsonl");
                var config = new AutoSearchOptions(4, 0, 0, 0, "gumbel", 4, 0, 10, .5, false, 0,
                    QNorm: "minmax", EotEval: "delta", ExplainLog: path, ClockMode: "only");
                var model = new ClockVerifyEvaluator();
                var game = Fixture();
                var own = game.CurrentPlayer;
                own.Hero.AddWeapon((Weapon)Entity.FromCard(own, Cards.FromId("CS2_106")));
                own.Hero.IsExhausted = false;
                own.Hero.Health = 1;
                Add(own.Opponent, "CS2_182", Zone.PLAY);
                var tasks = LegalTasks(game);
                var logits = tasks.Select(t => t.PlayerTaskType == PlayerTaskType.END_TURN ? 1f : 0f).ToArray();
                var search = Search(game, config with { ExplainLog = "" }, logits, evaluator: model).Snapshot;
                Require(search.AllRollouts.Any(r => r.Score == -1_000_000 &&
                    r.Lane.Clock is { Goldfish: 9, Survival: 0, PWin: 0 }), "Terminal loss did not retain its score and clocks.");

                own.Opponent.Hero.Health = 1;
                logits = LegalTasks(game).Select(t => t.PlayerTaskType == PlayerTaskType.HERO_ATTACK &&
                    t.ActionTarget == own.Opponent.Hero ? 10f : 0f).ToArray();
                var win = Search(game, config, logits, evaluator: model).Snapshot.ChosenBestLane;
                var entry = JsonSerializer.Deserialize<TwoLayerExplanation>(File.ReadLines(path).Single());
                Require(win.RecordedScore == 1_000_000 && entry is
                    { RootGoldfishExp: 9, ChosenGoldfishExp: 0, RootSurvivalExp: 5, ChosenSurvivalExp: 9, ChosenPWinRace: 1 },
                    "Immediate win did not retain its score or provide terminal clocks in explain.");
            });

            Verify("primary_decks_filter", () =>
            {
                var labels = run.Decks.Take(10).Select(d => d.Label).ToArray();
                string path = Path.Combine(temporary, "decks.txt");
                File.WriteAllLines(path, labels);
                var settings = new Dictionary<string, string>(options)
                {
                    ["first"] = seed.ToString(), ["seeds"] = "200", ["primary_decks"] = "@" + path
                };
                var games = Capture(new AutoRun(settings, 1));
                settings["two_layer"] = "1";
                settings["primary_decks"] = string.Join(",", labels);
                Require(games.SequenceEqual(Capture(new AutoRun(settings, 1))) && games.Length == 400 &&
                    games.GroupBy(g => g.Primary).Count() == 10 &&
                    games.GroupBy(g => g.Primary).All(g => g.Count() == 40) &&
                    games.All(g => g.Primary == labels[g.Seed % labels.Length] && g.Primary != g.Opponent &&
                        g.Opponent == ExpectedOpponent(g.Seed, g.Primary)) &&
                    games.GroupBy(g => g.Seed).All(g => g.Select(x => x.Seat).Order().SequenceEqual(new[] { 1, 2 })),
                    "Primary deck coverage, seat pairing, or deterministic opponent selection broke.");

                var splitGames = new[] { (Offset: 0, Count: 7), (Offset: 7, Count: 6), (Offset: 13, Count: 6),
                    (Offset: 19, Count: 6) }.SelectMany(shard => Capture(new AutoRun(new(settings)
                    {
                        ["first"] = (seed + shard.Offset).ToString(), ["seeds"] = shard.Count.ToString()
                    }, 1)));
                settings["seeds"] = "25";
                Require(Capture(new AutoRun(settings, 1)).SequenceEqual(splitGames),
                    "Splitting a 25-seed shard changed the primary/opponent pairing.");

                settings.Remove("primary_decks");
                Require(Capture(new AutoRun(settings, 1)).All(g =>
                {
                    var pair = V7DeckPair(run.Decks, g.Seed);
                    return g.Primary == pair.Primary.Label && g.Opponent == pair.Opponent.Label;
                }), "Omitted primary_decks changed the legacy pairing.");
                settings["primary_decks"] = "unknown-deck-for-verification";
                try { _ = new AutoRun(settings, 1); }
                catch (ArgumentException e) when (e.Message.Contains(settings["primary_decks"], StringComparison.Ordinal)) { return; }
                throw new InvalidOperationException("Unknown primary deck was accepted.");
            });
        }
        finally
        {
            foreach (string file in Directory.EnumerateFiles(temporary)) File.Delete(file);
            Directory.Delete(temporary);
        }
        Console.WriteLine(JsonSerializer.Serialize(new { passed = errors.Count == 0, checks, errors }, AutoJson));
        return errors.Count == 0 ? 0 : 1;

        void Verify(string name, Action check)
        {
            try { check(); checks[name] = true; }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                checks[name] = false;
                errors[name] = error.ToString();
            }
        }

        Game Fixture()
        {
            var game = CreateGame(primary, opponent, 1, seed, run.Meta);
            for (int step = 0; game.Step == Step.BEGIN_MULLIGAN; step++)
                Apply(game, FastMove(game, Legal(game, step)));
            foreach (var player in new[] { game.Player1, game.Player2 })
            {
                foreach (var card in player.HandZone.ToArray()) player.SetasideZone.Add(player.HandZone.Remove(card));
                player.HeroPowerDisabled = true;
                player.Hero.Health = 30;
                player.Hero.Armor = 0;
            }
            return game;
        }

        FairBotState Fair(Game game) => SrbFair(game, game.CurrentPlayer.PlayerId, seed,
            OwnDeckLedger.Observe(game, game.CurrentPlayer, null));

        AutoMatchTrace Trace(int actor, ImportedDeck deck = null)
        {
            deck ??= primary;
            return new AutoMatchTrace(seed, actor == 1 ? deck : opponent, actor == 2 ? deck : opponent, run.Brain, false, false);
        }

        (AutoSearchResult Result, GumbelSearchSnapshot Snapshot) Search(Game game, AutoSearchOptions search,
            float[] logits, bool boost = false, string label = null, IAutoStoneEvaluator evaluator = null, int requiredRoot = -1)
        {
            var deck = label != null ? primary with { Label = label } : primary;
            int actor = game.CurrentPlayer.PlayerId;
            var trace = Trace(actor, deck);
            trace.BeforeDecision(game);
            GumbelSearchSnapshot snapshot = null;
            var policy = new AutoStoneSeatPolicy(evaluator ?? new SrbMockEvaluator(), seed, actor, deck, 0, 0, search, trace, 0, 1)
                { ObserveGumbel = value => snapshot = value };
            var legal = LegalTasks(game);
            var result = policy.ChooseGumbelSearch(game, legal, 0, logits, boost, false, requiredRoot, capturePath: true);
            if (!string.IsNullOrEmpty(search.ExplainLog))
                policy.ChooseGumbelSearch(game, legal, 0, logits, boost, false);
            return (result, snapshot);
        }

        string ExpectedOpponent(int gameSeed, string primaryLabel)
        {
            var expected = V7DeckPair(run.Decks, gameSeed).Opponent;
            return expected.Label != primaryLabel ? expected.Label :
                run.Decks[(Array.IndexOf(run.Decks, expected) + 1) % run.Decks.Length].Label;
        }
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }

    private static void ExpectClockError<T>(Action action, string message) where T : Exception
    {
        try { action(); }
        catch (T error) when (error.Message.Contains(message, StringComparison.Ordinal)) { return; }
        throw new InvalidOperationException($"Expected {typeof(T).Name} mentioning {message}.");
    }

    private static void VerifyClockWire()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(15));
        string spec = $"gpu:127.0.0.1:{((IPEndPoint)listener.LocalEndpoint).Port}/7";
        var requests = new List<byte[]>();
        var server = Task.Run(async () =>
        {
            foreach (bool clock in new[] { false, true })
            {
                using var connection = await listener.AcceptTcpClientAsync(timeout.Token);
                using var stream = connection.GetStream();
                await Exchange(stream, clock
                    ? "\0{\"vocab\":{},\"has_delta_head\":true,\"has_clock_head\":true}"u8.ToArray()
                    : "\0{\"vocab\":{},\"has_delta_head\":true}"u8.ToArray());
                await Exchange(stream, WireResult(4, [1, 2, 3, 4]));
                if (clock) await Exchange(stream, WireResult(5, [1, 2, 3, 4, 9, 7, 6, 5, 4, 3, .5f, .75f, .875f]));
            }
        });
        try
        {
            var root = new AutoState(1, new float[AutoDenseDim], [], [], []);
            var end = root with { Dense128 = Enumerable.Repeat(1f, AutoDenseDim).ToArray() };
            using (var old = new AutoStoneGpuClient(spec))
            {
                Require(!old.HasClockHead && old.HasDeltaHead, "A vocab response without has_clock_head was not accepted.");
                var legacy = old.EvaluateDeltaValues(root, [], [root, end], [[], []]);
                Require(legacy.AdvLogits.SequenceEqual(new float[] { 1, 2 }) &&
                    legacy.ValueLogits.SequenceEqual(new float[] { 3, 4 }), "Legacy opcode 4 decode changed.");
                ExpectClockError<InvalidOperationException>(() => old.EvaluateDeltaWithClock(root, [], [root, end], [[], []]), "clock head");
            }
            using var client = new AutoStoneGpuClient(spec);
            Require(client.HasClockHead, "Clock vocab capability was not read.");
            var delta = client.EvaluateDeltaValues(root, [], [root, end], [[], []]);
            var batch = client.EvaluateDeltaWithClock(root, [], [root, end], [[], []]);
            Require(batch.Adv.SequenceEqual(delta.AdvLogits) && batch.Values.SequenceEqual(delta.ValueLogits) &&
                (batch.RootGf, batch.RootSv, batch.RootPWin) == (9f, 5f, .5f) &&
                batch.EotGf.SequenceEqual(new float[] { 7, 6 }) && batch.EotSv.SequenceEqual(new float[] { 4, 3 }) &&
                batch.EotPWin.SequenceEqual(new float[] { .75f, .875f }), "Opcode 5 response fields are out of order.");
            server.GetAwaiter().GetResult();
            Require(requests[1][0] == 4 && requests[3][0] == 4 && requests[4][0] == 5 &&
                requests[4][1] == 7 && BinaryPrimitives.ReadUInt16LittleEndian(requests[4].AsSpan(2)) == 2 &&
                requests[1].AsSpan().SequenceEqual(requests[3]) &&
                requests[3].AsSpan(1).SequenceEqual(requests[4].AsSpan(1)), "Opcode 5 request differs from opcode 4 beyond its tag.");
        }
        finally
        {
            timeout.Cancel();
            try { server.GetAwaiter().GetResult(); }
            catch (OperationCanceledException) when (timeout.IsCancellationRequested) { }
        }

        async Task Exchange(NetworkStream stream, byte[] response)
        {
            var header = new byte[4];
            await stream.ReadExactlyAsync(header, timeout.Token);
            var request = new byte[BinaryPrimitives.ReadInt32BigEndian(header)];
            await stream.ReadExactlyAsync(request, timeout.Token);
            requests.Add(request);
            BinaryPrimitives.WriteInt32BigEndian(header, response.Length);
            await stream.WriteAsync(header, timeout.Token);
            await stream.WriteAsync(response, timeout.Token);
        }

        static byte[] WireResult(byte opcode, float[] values)
        {
            var payload = new byte[1 + values.Length * sizeof(float)];
            payload[0] = opcode;
            for (int i = 0; i < values.Length; i++)
                BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(1 + i * sizeof(float)), values[i]);
            return payload;
        }
    }

    private static PlayerTask[] LegalTasks(Game game) => game.CurrentPlayer.Options().ToArray();

    private static IPlayable Add(Controller player, string id, Zone zone) =>
        Entity.FromCard(player, Cards.FromId(id), zone: zone == Zone.PLAY ? player.BoardZone : player.HandZone);

    private static void Power(Controller player, string id)
    {
        player.Hero.HeroPower = (HeroPower)Entity.FromCard(player, Cards.FromId(id));
        player.HeroPowerDisabled = false;
    }

    private sealed class TrailingPowerVerifyEvaluator : IAutoStoneEvaluator
    {
        public bool SharedBatch { get; private set; }

        public float[] EvaluateValues(AutoState[] states, AutoEvent[][] histories)
        {
            var scores = histories.Select(h => h.Any(e => e.IsOwn && e.EventType == AutoHeroPower + 1) ? 2f : 0f).ToArray();
            SharedBatch |= scores.Contains(0f) && scores.Contains(2f);
            return scores;
        }

        public (float, float[]) EvaluateStep(AutoState state, AutoEvent[] events, AutoAction[] actions) =>
            (0, actions.Select(a => a.ActionType == AutoEnd ? 10f : -10f).ToArray());
        public (float, float[])[] EvaluateSteps(AutoState[] states, AutoEvent[][] histories, AutoAction[][] sets) =>
            sets.Select((actions, i) => EvaluateStep(states[i], histories[i], actions)).ToArray();
        public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask) => throw new NotSupportedException();
    }

    private static (int Seed, int Seat, string Primary, string Opponent)[] Capture(AutoRun run)
    {
        var pairs = new ConcurrentDictionary<int, (int, int, string, string)>();
        run.Play(1, (i, seed, seat, _, primary, opponent) => pairs[i] = (seed, seat, primary.Label, opponent.Label));
        return pairs.OrderBy(pair => pair.Key).Select(pair => pair.Value).ToArray();
    }

    private sealed class TwoLayerVerifyEvaluator : IAutoStoneEvaluator
    {
        public float[] EvaluateValues(AutoState[] states, AutoEvent[][] histories) =>
            histories.Select(h => h.Any(e => e.IsOwn && e.SourceCardId == "CATA_565") ? 0f : 0.2f).ToArray();
        public (float, float[]) EvaluateStep(AutoState state, AutoEvent[] events, AutoAction[] actions) =>
            (0, new float[actions.Length]);
        public (float, float[])[] EvaluateSteps(AutoState[] states, AutoEvent[][] histories, AutoAction[][] sets) =>
            sets.Select(actions => (0f, new float[actions.Length])).ToArray();
        public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask) => throw new NotSupportedException();
    }

    private sealed class ClockVerifyEvaluator(bool flat = false) : IAutoStoneEvaluator
    {
        public bool HasClockHead => true;
        public int ClockCalls { get; private set; }
        public int DeltaCalls { get; private set; }

        private static bool Setup(AutoEvent[] events) => events.Any(e => e.IsOwn && e.SourceCardId == "CATA_565");
        private static float[] Advantages(AutoEvent[][] histories) => histories.Select(h => Setup(h) ? .125f : .5f).ToArray();

        public (float[], float[]) EvaluateDeltaValues(AutoState root, AutoEvent[] rootEvents,
            AutoState[] samples, AutoEvent[][] histories)
        {
            DeltaCalls++;
            return (Advantages(histories), new float[samples.Length]);
        }

        public (float[] Adv, float[] Values, float RootGf, float RootSv, float RootPWin, float[] EotGf, float[] EotSv, float[] EotPWin)
            EvaluateDeltaWithClock(AutoState root, AutoEvent[] rootEvents, AutoState[] samples, AutoEvent[][] histories)
        {
            ClockCalls++;
            return (Advantages(histories), new float[samples.Length], 9, 5, .375f,
                histories.Select(h => Setup(h) ? 7.5f : 8f).ToArray(),
                histories.Select(h => Setup(h) ? 4f : 6f).ToArray(),
                histories.Select(h => flat ? .5f : Setup(h) ? .75f : .125f).ToArray());
        }

        public float[] EvaluateValues(AutoState[] states, AutoEvent[][] histories) => new float[states.Length];
        public (float, float[]) EvaluateStep(AutoState state, AutoEvent[] events, AutoAction[] actions) =>
            (0, new float[actions.Length]);
        public (float, float[])[] EvaluateSteps(AutoState[] states, AutoEvent[][] histories, AutoAction[][] sets) =>
            sets.Select(actions => (0f, new float[actions.Length])).ToArray();
        public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask) => throw new NotSupportedException();
    }
}
