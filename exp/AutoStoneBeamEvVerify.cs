using System.Text.Json;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    public static int AutoStoneBeamEvVerify()
    {
        var checks = new Dictionary<string, bool>();
        var errors = new Dictionary<string, string>();
        var defaults = AutoSearch(new Dictionary<string, string> { ["search_mode"] = "beam_ev" });
        var gumbel = AutoSearch(new Dictionary<string, string> { ["search_mode"] = "gumbel", ["rollout_k"] = "8" });
        var mage = Cards.FromId("HERO_08");
        var minionCard = Cards.FromId("CS2_182");
        var deck = new ImportedDeck("beam-test", "Beam test", FormatType.FT_WILD, mage,
            Enumerable.Repeat(minionCard, 12).ToArray(), new Dictionary<string, string[]>());

        Verify("options", () =>
        {
            Require(defaults is { UseBeamEv: true, RolloutK: 1, BeamW: 8, BeamBoostW: 12, BeamBranch: 4,
                BeamTopK: 8, EvWorlds: 12, SiblingLog: "off", ClockMode: "off", EotEval: "neural" },
                "Unexpected beam defaults.");
            foreach (var (name, max) in new[] { ("beam_w", 64), ("beam_boost_w", 64), ("beam_branch", 32),
                ("beam_top_k", 64), ("ev_worlds", 64) })
            {
                _ = Parse(name, "1");
                _ = Parse(name, max.ToString());
                Reject(name, "0");
                Reject(name, (max + 1).ToString());
            }
            Reject("sibling_log", "first");
            Reject("sibling_log", "all");
            Reject("passive_capture", "2");
            Reject("clock_mode", "add");
            Reject("clock_mode", "only");
            Reject("reply_mode", "trunc_crn");
            Reject("eot_eval", "neural_h");
            foreach (int k in new[] { 1, 8 })
            {
                var delta = AutoSearch(new Dictionary<string, string>
                {
                    ["search_mode"] = "beam_ev", ["eot_eval"] = "delta", ["q_norm"] = "minmax", ["rollout_k"] = k.ToString()
                });
                Require(delta is { EotEval: "delta", QNorm: "minmax" } && delta.RolloutK == k,
                    "Beam delta/minmax failed to parse.");
            }
            Require(AutoSearch([]).SearchMode == "legacy" &&
                AutoSearch(new Dictionary<string, string> { ["rollout_k"] = "2" }).SearchMode == "gumbel",
                "A legacy search default changed.");

            static AutoSearchOptions Parse(string name, string value) =>
                AutoSearch(new Dictionary<string, string> { ["search_mode"] = "beam_ev", [name] = value,
                    ["eot_eval"] = name == "eot_eval" ? value : "delta" });

            static void Reject(string name, string value)
            {
                try { _ = Parse(name, value); }
                catch (ArgumentException error) when (error.Message.Contains(name, StringComparison.Ordinal)) { return; }
                throw new InvalidOperationException($"Expected beam to reject {name}={value}.");
            }
        });

        Verify("gumbel_ev_options", () =>
        {
            Require(gumbel is { EvRerankTop: 0, EvWorlds: 12 } &&
                Parse(("ev_rerank_top", "0"), ("ev_worlds", "ignored")) == gumbel &&
                Parse(("ev_rerank_top", "1")) is { EvRerankTop: 1, EvWorlds: 12 } &&
                Parse(("ev_rerank_top", "32"), ("ev_worlds", "64")) is { EvRerankTop: 32, EvWorlds: 64 } &&
                Parse(("ev_rerank_top", "6"), ("ev_worlds", "1"), ("eot_eval", "delta")) is
                    { EvRerankTop: 6, EvWorlds: 1, EotEval: "delta" },
                "Unexpected Gumbel EV defaults or bounds.");
            Require(!gumbel.PassiveCapture && Parse(("passive_capture", "0")) == gumbel &&
                Parse(("passive_capture", "1")).PassiveCapture, "Unexpected passive capture defaults.");
            Require(!gumbel.EndTurnCompletion && Parse(("end_turn_completion", "1"), ("ev_rerank_top", "4"),
                ("ev_rerank_rollout", "1"), ("ev_pick", "softmax"), ("two_layer", "0"),
                ("eot_eval", "neural"), ("record_policy", "1")).EndTurnCompletion,
                "end_turn_completion default or compatible option parsing changed.");
            Require(gumbel.ChoiceCoverMax == 4 && Parse(("choice_cover_max", "4")) == gumbel &&
                Parse(("choice_cover_max", "0")).ChoiceCoverMax == 0 &&
                Parse(("choice_cover_max", "-1")).ChoiceCoverMax == 0,
                "Unexpected choice_cover_max defaults or bounds.");
            Reject("ev_rerank_top", "-1");
            Reject("ev_rerank_top", "33");
            Reject("ev_max_per_root", "-1");
            Reject("ev_max_per_root", "33");
            Reject("ev_keep_policy_top", "2");
            Reject("ev_keep_policy_top", "1", ("ev_rerank_top", "0"));
            Reject("ev_worlds", "0");
            Reject("ev_worlds", "65");
            Reject("search_mode", "legacy");
            Reject("search_mode", "beam_ev");
            Reject("sibling_log", "first");
            Reject("sibling_log", "all");
            Reject("clock_mode", "add", ("eot_eval", "delta"));
            Reject("clock_mode", "only", ("eot_eval", "delta"));
            Reject("reply_mode", "trunc_crn");
            Reject("eot_eval", "neural_h");
            Reject("eot_eval", "v63_static");

            static AutoSearchOptions Parse(params (string Name, string Value)[] overrides)
            {
                var options = new Dictionary<string, string> { ["search_mode"] = "gumbel", ["rollout_k"] = "8" };
                foreach (var (name, value) in overrides) options[name] = value;
                return AutoSearch(options);
            }

            static void Reject(string name, string value, params (string Name, string Value)[] extra)
            {
                try { _ = Parse([("ev_rerank_top", "6"), (name, value), .. extra]); }
                catch (ArgumentException error) when (error.Message.Contains(name, StringComparison.Ordinal)) { return; }
                throw new InvalidOperationException($"Expected Gumbel EV to reject {name}={value}.");
            }
        });

        Verify("gumbel_ev_prior_cli", () =>
        {
            Require(AutoSearch(V7Options([])) is { EvPriorLambda: 0.0, EvDiagLog: "" },
                "Unexpected EV prior or diagnostic defaults.");
            string diagPath = Path.Combine("results", "ev=diag.jsonl");
            Require(AutoSearch(V7Options(["ev_prior_lambda=.002", $"ev_diag_log={diagPath}"])) is
                { EvPriorLambda: 0.002 } custom && custom.EvDiagLog == diagPath,
                "EV prior or diagnostic path did not parse.");
            foreach (string invalid in new[] { "-0.002", "NaN", "Infinity", "-Infinity", "Inf" })
            {
                Reject(() => AutoSearch(V7Options([$"ev_prior_lambda={invalid}"])), "ev_prior_lambda");
                Reject(() => AutoStoneRollout([$"opp_ev_prior_lambda={invalid}"]), "opp_ev_prior_lambda");
            }

            Reject(() => AutoStoneRollout(["out=games.jsonl", "ev_diag_log=./games.jsonl"]), "distinct files");
            Reject(() => AutoStoneDuel(["ev_diag_log=./games.jsonl"]), "distinct files");
            Reject(() => AutoStoneDuel(["turn_log=turns.jsonl", "ev_diag_log=./turns.jsonl"]), "distinct files");
            Reject(() => AutoStoneDuel(["explain_log=explain.jsonl", "ev_diag_log=./explain.jsonl"]), "distinct files");

            static void Reject(Action parse, string message)
            {
                try { parse(); }
                catch (ArgumentException error) when (error.Message.Contains(message, StringComparison.Ordinal)) { return; }
                throw new InvalidOperationException($"Expected an argument error containing {message}.");
            }
        });

        Verify("gumbel_pending_choice_coverage", () =>
        {
            const string preferredOffer = "AT_132_SHAMANb";
            const string bestTotem = "CS2_052";
            var game = Fixture();
            var own = game.CurrentPlayer;
            var hermit = Add(own, "LOOT_062", Zone.HAND);
            var crocolisk = Add(own, "CS2_120", Zone.HAND);
            own.BaseMana = 2;
            var tasks = LegalTasks(game);
            int root = Array.FindIndex(tasks, task => task.Source == hermit);
            int pass = Array.FindIndex(tasks, task => task.PlayerTaskType == PlayerTaskType.END_TURN);
            Require(tasks.Length == 3 && root >= 0 && pass >= 0 && tasks.Any(task => task.Source == crocolisk),
                "Expected three roots for two halving rounds.");

            var model = new BeamVerifyEvaluator
            {
                Prior = (_, _, action) => action.ActionType == AutoChoose
                    ? action.TargetCardId == preferredOffer ? 1000 : 0
                    : 0,
                Value = (state, _) => HasBoard(state, bestTotem) ? 4 : HasBoard(state, "LOOT_062") ? 0
                    : HasBoard(state, "CS2_120") ? -4 : 1
            };
            var config = gumbel with { RolloutK = 9, ReplyMode = "none", GumbelScale = 0 };
            var covered = Run(4);
            var disabled = Run(0);
            var pending = covered.Root.Apply(covered.Moves[root]);
            var options = AutoSearchTasks(pending);
            Require(pending.HasPendingChoice && options.Length == 4 &&
                options.All(task => task.PlayerTaskType == PlayerTaskType.CHOOSE), "Expected four pending choices.");
            var expected = options.OrderByDescending(task => model.Prior(null, [], DescribeAutoAction(task, [])))
                .Select(BotAction.From).ToArray();
            Require(Choices(covered).SequenceEqual(expected) &&
                Choices(disabled).SequenceEqual(Enumerable.Repeat(expected[0], 4)),
                "Coverage must start with the greedy choice and visit every option in policy order across halving rounds.");
            Require(covered.Chosen == root && covered.ChosenBestLane.RecordedScore == 4 &&
                disabled.Chosen == pass && disabled.QStats.AggScore(root) == 0,
                "Coverage must find the best option missed by the skewed rollout policy.");

            GumbelSearchSnapshot Run(int limit)
            {
                var (policy, _) = Policy(game, config with { ChoiceCoverMax = limit }, model, []);
                GumbelSearchSnapshot snapshot = null;
                policy.ObserveGumbel = run => snapshot = run;
                _ = policy.ChooseGumbelSearch(game, tasks, 0, new float[tasks.Length], false, false);
                return snapshot ?? throw new InvalidOperationException("Missing Gumbel search snapshot.");
            }

            IEnumerable<BotAction> Choices(GumbelSearchSnapshot snapshot) => snapshot.AllRollouts
                .Where(rollout => rollout.Lane.RootIndex == root)
                .OrderBy(rollout => rollout.Lane.RolloutNumber)
                .Select(rollout => rollout.Lane.Path[1]);
        });

        Verify("gumbel_ev_end_turn_completion_free_attack", () =>
        {
            var game = Fixture();
            var own = game.CurrentPlayer;
            own.Hero.AttackDamage = 1;
            own.Hero.IsExhausted = false;
            own.Opponent.Hero.Health = 20;
            var tasks = LegalTasks(game);
            int heroAttack = Array.FindIndex(tasks, task => task.PlayerTaskType == PlayerTaskType.HERO_ATTACK);
            int endTurn = Array.FindIndex(tasks, task => task.PlayerTaskType == PlayerTaskType.END_TURN);
            Require(heroAttack >= 0 && endTurn >= 0, "Free hero attack fixture was not legal.");
            var model = new BeamVerifyEvaluator
            {
                Prior = (_, _, action) => action.ActionType == AutoEnd ? 20 : 0,
                Value = (_, history) => history.Any(e => e.SourceCardId == own.Hero.Card.Id) ? -0.5f : 0.5f
            };
            var config = gumbel with { EndTurnCompletion = true, EvWorlds = 1, PlanReuse = true };
            var result = SearchGumbel(game, config, model, tasks).Result;
            Require(result.Chosen == heroAttack && result.Visits[heroAttack] >= 1 &&
                result.Q[heroAttack] > result.Q[endTurn],
                $"End-turn completion did not promote a free hero attack over a rigged END_TURN value (chosen={result.Chosen}, hero={heroAttack}, end={endTurn}, qh={result.Q[heroAttack]}, qe={result.Q[endTurn]}, path={string.Join(',', result.Path.Select(p => p.Type))}).");
        });

        Verify("gumbel_ev_end_turn_completion_failure_fallback", () =>
        {
            var game = Fixture();
            game.CurrentPlayer.Hero.AttackDamage = 1;
            game.CurrentPlayer.Hero.IsExhausted = false;
            game.CurrentPlayer.Opponent.Hero.Health = 20;
            var pass = Pass(game);
            var config = gumbel with { PlanReuse = true, EvWorlds = 1, RolloutK = 1, GumbelM = 1 };
            var baseline = SearchGumbel(game, config, new BeamVerifyEvaluator(), [pass]).Result;
            bool injected = false;
            var model = new BeamVerifyEvaluator
            {
                Value = (_, history) =>
                {
                    if (history.Any(e => e.EventType == AutoHeroAttack + 1 && e.IsOwn))
                    {
                        injected = true;
                        throw new SimulationFailureException(BotAction.From(pass), new InvalidOperationException("fixture fault"));
                    }
                    return 0;
                }
            };
            var result = SearchGumbel(game, config with { EndTurnCompletion = true }, model, [pass]).Result;
            Require(injected && result.Chosen == baseline.Chosen && result.Path.SequenceEqual(baseline.Path) &&
                result.Visits.SequenceEqual(baseline.Visits) && result.BestQ.SequenceEqual(baseline.BestQ),
                "A failed optional completion did not preserve the original search result.");
        });

        Verify("gumbel_ev_end_turn_completion_guards", () =>
        {
            AutoSearchResult RunGuarded(Game game)
            {
                var tasks = LegalTasks(game);
                var model = new BeamVerifyEvaluator { Prior = (_, _, action) => action.ActionType == AutoEnd ? 20 : 0 };
                return SearchGumbel(game, gumbel with { EndTurnCompletion = true, EvWorlds = 1 }, model, tasks).Result;
            }

            var weaponGame = Fixture();
            weaponGame.CurrentPlayer.Hero.AttackDamage = 1;
            weaponGame.CurrentPlayer.Hero.Weapon = (Weapon)Entity.FromCard(weaponGame.CurrentPlayer,
                Cards.FromId("CS2_106"), zone: weaponGame.CurrentPlayer.SetasideZone);
            var weaponResult = RunGuarded(weaponGame);
            Require(weaponResult.Chosen == Array.FindIndex(LegalTasks(weaponGame), task => task.PlayerTaskType == PlayerTaskType.END_TURN),
                "Weapon durability loss incorrectly passed strict dominance.");

            var stealthGame = Fixture();
            var stealth = Ready(stealthGame.CurrentPlayer);
            stealth.HasStealth = true;
            var stealthResult = RunGuarded(stealthGame);
            Require(stealthResult.Chosen == Array.FindIndex(LegalTasks(stealthGame), task => task.PlayerTaskType == PlayerTaskType.END_TURN),
                "Breaking stealth incorrectly passed strict dominance.");

            var secretGame = Fixture();
            secretGame.CurrentPlayer.Hero.AttackDamage = 1;
            Entity.FromCard(secretGame.CurrentPlayer.Opponent, Cards.FromId("EX1_287"), zone: secretGame.CurrentPlayer.Opponent.SecretZone);
            var secretResult = RunGuarded(secretGame);
            Require(secretResult.Chosen == Array.FindIndex(LegalTasks(secretGame), task => task.PlayerTaskType == PlayerTaskType.END_TURN),
                "A real-root enemy secret did not disable strict dominance.");
        });

        Verify("gumbel_ev_end_turn_completion_chained_plan_reuse", () =>
        {
            var game = Fixture();
            var own = game.CurrentPlayer;
            Power(own, "CS2_017");
            own.HeroPowerDisabled = false;
            own.BaseMana = 2;
            own.Hero.AttackDamage = 1;
            var tasks = LegalTasks(game);
            var model = new BeamVerifyEvaluator { Prior = (_, _, action) => action.ActionType == AutoEnd ? 20 : 0 };
            var config = gumbel with { EndTurnCompletion = true, PlanReuse = true, EvWorlds = 1 };
            var result = SearchGumbel(game, config, model, tasks).Result;
            Require(result.Path != null && result.Path.Length >= 1 &&
                result.Path[^1].Type == PlayerTaskType.END_TURN,
                "Chained hero power completion did not return a reusable completed line.");
        });

        Verify("gumbel_ev_zero_bit_identical", () =>
        {
            var game = TigerFixture(7);
            var tasks = new[] { Pass(game) };
            var implicitOff = new BeamVerifyEvaluator { Value = (_, _) => .12345f };
            var explicitOff = new BeamVerifyEvaluator { Value = implicitOff.Value };
            var explicitConfig = AutoSearch(new Dictionary<string, string>
            {
                ["search_mode"] = "gumbel", ["rollout_k"] = "8", ["ev_rerank_top"] = "0", ["ev_worlds"] = "64"
            });
            var a = SearchGumbel(game, gumbel, implicitOff, tasks);
            var b = SearchGumbel(game, explicitConfig, explicitOff, tasks);
            Require(a.Result.Chosen == b.Result.Chosen && a.Result.DeterministicWin == b.Result.DeterministicWin &&
                Bits(a.Result.Q).SequenceEqual(Bits(b.Result.Q)) && Bits(a.Result.BestQ).SequenceEqual(Bits(b.Result.BestQ)) &&
                a.Result.Visits.SequenceEqual(b.Result.Visits) && a.Result.Path.SequenceEqual(b.Result.Path) &&
                a.Worlds.Count == 0 && b.Worlds.Count == 0 && implicitOff.ValueBatches.SequenceEqual([1]) &&
                explicitOff.ValueBatches.SequenceEqual(implicitOff.ValueBatches) &&
                implicitOff.PolicyBatches.Count == 0 && explicitOff.PolicyBatches.Count == 0,
                "Explicit EV disable changed the Gumbel search result or work.");

            static IEnumerable<long> Bits(IEnumerable<double> scores) => scores.Select(BitConverter.DoubleToInt64Bits);
        });

        Verify("gumbel_ev_deterministic_inference", () =>
        {
            foreach (string mode in new[] { "neural", "delta" })
            {
                var game = Fixture();
                Ready(game.CurrentPlayer);
                var before = new BeamVerifyEvaluator { Value = (_, history) => Had(history, "CS2_182") ? 1.25f : .25f };
                var after = new BeamVerifyEvaluator { Value = before.Value };
                var config = GumbelValueConfig(mode);
                var baseline = SearchGumbel(game, config, before);
                var run = SearchGumbel(game, config with { EvRerankTop = 6, EvWorlds = 12 }, after);
                Require(run.Worlds.Count == 0 && run.Result.Chosen == baseline.Result.Chosen &&
                    run.Result.Visits.SequenceEqual(baseline.Result.Visits) && run.Result.Path.SequenceEqual(baseline.Result.Path) &&
                    Near(run.Result.BestQ[run.Result.Chosen], 1.25) && before.ValueBatches.SequenceEqual([2]) &&
                    after.ValueBatches.SequenceEqual(before.ValueBatches) && after.DeltaBatches == before.DeltaBatches &&
                    after.DeltaBatches == (mode == "delta" ? 1 : 0) &&
                    before.PolicyBatches.Count == 0 && after.PolicyBatches.Count == 0,
                    $"Deterministic Gumbel EV used extra inference or worlds in {mode} mode.");
            }
        });

        Verify("gumbel_ev_tiger_one_in_eight", () =>
        {
            var (game, tasks, seed) = GumbelTigerFixture();
            foreach (string mode in new[] { "neural", "delta" })
            {
                var model = new BeamVerifyEvaluator
                {
                    Value = (state, _) => !HasBoard(state, "BE_999") ? 1.1f : !HasBoard(state, "FP1_007") ? 2.7f : .2f
                };
                var config = GumbelValueConfig(mode);
                var baseline = SearchGumbel(game, config, model, tasks, seed);
                var one = SearchGumbel(game, config with { EvRerankTop = 6, EvWorlds = 1 }, model, tasks, seed);
                var two = SearchGumbel(game, config with { EvRerankTop = 6, EvWorlds = 16, QAgg = "world2max" }, model, tasks, seed);
                var run = SearchGumbel(game, config with { EvRerankTop = 6, EvWorlds = 16 }, model, tasks, seed);
                Require(baseline.Result.Chosen == 0 && Near(baseline.Result.BestQ[0], 2.7) &&
                    one.Result.Chosen == 0 && Near(one.Result.BestQ[0], 2.7) && one.Worlds.Count == 0 &&
                    run.Result.Chosen == 1 && Near(run.Result.BestQ[1], 1.1) &&
                    run.Result.Visits.SequenceEqual(baseline.Result.Visits) && run.Worlds.SequenceEqual(Enumerable.Range(1, 15)) &&
                    two.Result.Chosen == 1 && Near(two.Result.BestQ[1], 1.1) && two.Worlds.SequenceEqual(Enumerable.Range(2, 14)),
                    $"The 2/16 Tiger fixture failed to reverse lucky world 0 in {mode} (seed={seed}, " +
                    $"choices={baseline.Result.Chosen}/{one.Result.Chosen}/{run.Result.Chosen}/{two.Result.Chosen}).");
            }
        });

        Verify("gumbel_ev_rollout_updates_search_q", () =>
        {
            var (game, tasks, seed) = GumbelTigerFixture();
            const int tigerGambleRoot = 0, killTigerRoot = 1;
            foreach (string mode in new[] { "neural", "delta" })
            {
                var config = AutoSearch(new() { ["rollout_k"] = "8", ["eot_eval"] = mode,
                    ["ev_rerank_top"] = "4", ["ev_worlds"] = "16", ["ev_rerank_rollout"] = "1" });
                var model = new BeamVerifyEvaluator
                {
                    Value = (state, _) => !HasBoard(state, "BE_999") ? 1.1f : !HasBoard(state, "FP1_007") ? 2.7f : .2f
                };
                var baseline = SearchGumbel(game, config with { EvRerankRollout = false }, model, tasks, seed,
                    recordPolicy: true, temperature: 0.7);
                var run = SearchGumbel(game, config, model, tasks, seed, recordPolicy: true, temperature: 0.7);
                Require(run.Worlds.SequenceEqual(Enumerable.Range(1, 15)) &&
                    baseline.Result.Q[tigerGambleRoot] > baseline.Result.Q[killTigerRoot] &&
                    run.Result.Q[tigerGambleRoot] < run.Result.Q[killTigerRoot] &&
                    run.Result.Q[tigerGambleRoot] < baseline.Result.Q[tigerGambleRoot] &&
                    Near(run.Result.Q[killTigerRoot], baseline.Result.Q[killTigerRoot]),
                    $"Expected rollout EV to reverse the Tiger SearchQ ranking in {mode}.");
            }
        });

        Verify("gumbel_ev_rollout_default_off", () =>
        {
            var options = new Dictionary<string, string> { ["rollout_k"] = "8", ["ev_rerank_rollout"] = "1" };
            bool rejected = false;
            try { _ = AutoSearch(options); }
            catch (ArgumentException error) when (error.Message == "ev_rerank_rollout=1 requires ev_rerank_top > 0.")
            { rejected = true; }
            Require(rejected, "Expected ev_rerank_rollout=1 without a positive ev_rerank_top to be rejected.");

            options["ev_rerank_top"] = "4";
            options["ev_rerank_rollout"] = "0";
            var explicitOff = AutoSearch(options);
            options.Remove("ev_rerank_rollout");
            var defaultOff = AutoSearch(options);
            Require(!defaultOff.EvRerankRollout && defaultOff == explicitOff, "Expected rollout EV to default to off.");

            var (game, tasks, seed) = GumbelTigerFixture();
            foreach (double temperature in new[] { 0.0, 0.7 })
            {
                var run = SearchGumbel(game, defaultOff, new BeamVerifyEvaluator(), tasks, seed,
                    recordPolicy: true, temperature: temperature);
                Require(run.Worlds.Count == 0, $"Rollout EV ran by default at temperature {temperature}.");
            }
        });

        Verify("gumbel_ev_pick_options", () =>
        {
            var options = new Dictionary<string, string> { ["rollout_k"] = "8", ["ev_rerank_top"] = "4" };
            Require(AutoSearch(options) is { EvPick: "argmax", EvPickTemp: 0.02 }, "Unexpected EV pick defaults.");
            options["ev_pick"] = "ArGmAx";
            Require(AutoSearch(options).EvPick == "argmax", "Expected case-insensitive argmax.");
            options["ev_pick"] = "SoFtMaX";
            Require(AutoSearch(options) is { EvPick: "softmax", EvPickTemp: 0.02 }, "Expected default softmax temperature.");
            options["ev_pick_temp"] = "0.05";
            Require(AutoSearch(options) is { EvPick: "softmax", EvPickTemp: 0.05 }, "Expected custom softmax temperature.");
            foreach (string value in new[] { "0", "-0.02", "NaN", "Infinity", "-Infinity", "bad" })
                Reject(new(options) { ["ev_pick_temp"] = value });
            Reject(new(options) { ["ev_pick"] = "other" });
            Reject(new(options) { ["ev_rerank_top"] = "0" }, "ev_pick=softmax requires ev_rerank_top > 0.");
            options["ev_pick"] = "argmax";
            options["ev_pick_temp"] = "0";
            Require(AutoSearch(options).EvPickTemp == 0, "Argmax does not require a positive temperature.");

            static void Reject(Dictionary<string, string> values, string message = null)
            {
                try { _ = AutoSearch(values); }
                catch (ArgumentException e) when (message == null || e.Message == message) { return; }
                throw new InvalidOperationException("Invalid EV pick options were accepted.");
            }
        });

        Verify("gumbel_ev_pick_sampling_and_targets", () =>
        {
            var game = Fixture();
            Ready(game.CurrentPlayer);
            var tasks = LegalTasks(game);
            Require(tasks.Length == 2, "Expected an attack and pass.");
            int worse = Array.FindIndex(tasks, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
            var config = gumbel with { EvRerankTop = 2, EvRerankRollout = true, EvWorlds = 1, RolloutTemp = 0 };
            var softmax = config with { EvPick = "softmax" };
            const int seeds = 512;
            foreach (double gap in new[] { 0.02, 0.10 })
            {
                var model = new BeamVerifyEvaluator
                {
                    Value = (_, events) => Had(events, "CS2_182") ? (float)ProbToLogit(0.5 + gap) : 0
                };
                int worseCount = 0;
                for (int seed = 1; seed <= seeds; seed++)
                {
                    var a = SearchGumbel(game, config, model, tasks, seed, recordPolicy: true, temperature: 0.7).Result;
                    var b = SearchGumbel(game, softmax, model, tasks, seed, recordPolicy: true, temperature: 0.7).Result;
                    Require(a.Q.Select(BitConverter.DoubleToInt64Bits).SequenceEqual(b.Q.Select(BitConverter.DoubleToInt64Bits)) &&
                        a.Visits.SequenceEqual(b.Visits) && b.Visits.All(v => v > 0), $"EV pick changed targets at seed {seed}.");
                    if (seed == 1)
                    {
                        var repeat = SearchGumbel(game, softmax, model, tasks, seed, recordPolicy: true, temperature: 0.7).Result;
                        Require(repeat.Chosen == b.Chosen && repeat.Path.SequenceEqual(b.Path), "Softmax was not seed-reproducible.");
                    }
                    if (b.Chosen == worse) worseCount++;
                }
                double rate = worseCount / (double)seeds;
                Require(gap == 0.02 ? rate is > 0.22 and < 0.32 : rate < 0.02,
                    $"Unexpected worse-root rate {rate:P2} for EV gap {gap}.");
            }
        });

        Verify("gumbel_ev_pick_softmax_prior_consistency", () =>
        {
            const double temperature = 0.02, lambda = 0.002;
            const double highPriorEv = 0.720, lowPriorEv = 0.724;
            int[] roots = [0, 1];
            var probabilities = new Dictionary<int, double> { [0] = highPriorEv, [1] = lowPriorEv };
            float[] logits = [0, -5], clippedLogits = [0, -8], absentTopLogits = [0, -5, 2];
            double rawWeight = Math.Exp((highPriorEv - lowPriorEv) / temperature);
            double penalizedEv = lowPriorEv - 5 * lambda;
            double priorThreshold = 1 / (1 + Math.Exp((penalizedEv - highPriorEv) / temperature));
            double absentTopThreshold = 1 / (1 + Math.Exp((penalizedEv - (highPriorEv - 2 * lambda)) / temperature));
            int rawHighPriorPicks = 0, adjustedHighPriorPicks = 0;
            for (int seed = 1; seed <= 256; seed++)
            {
                double draw = new Random(seed).NextDouble();
                int raw = draw * (rawWeight + 1) < rawWeight ? 0 : 1;
                Require(PickSoftmaxEvRoot(roots, probabilities, logits, temperature, new Random(seed)) == raw &&
                    PickSoftmaxEvRoot(roots, probabilities, logits, temperature, new Random(seed), priorLambda: 0) == raw,
                    $"Zero EV prior changed the raw-EV sample at seed {seed}.");

                int adjusted = PickSoftmaxEvRoot(roots, probabilities, logits, temperature, new Random(seed), lambda);
                Require(adjusted == (draw < priorThreshold ? 0 : 1),
                    $"EV prior disagreed with the softmax threshold at seed {seed}.");
                Require(PickSoftmaxEvRoot(roots, probabilities, clippedLogits, temperature, new Random(seed), lambda) == adjusted,
                    $"EV prior failed to clip a policy gap below -5 at seed {seed}.");
                Require(PickSoftmaxEvRoot(roots, probabilities, absentTopLogits, temperature, new Random(seed), lambda) ==
                    (draw < absentTopThreshold ? 0 : 1), $"EV prior ignored the policy top outside the finalists at seed {seed}.");
                if (raw == 0) rawHighPriorPicks++;
                if (adjusted == 0) adjustedHighPriorPicks++;
            }
            Require(adjustedHighPriorPicks > rawHighPriorPicks, "EV prior did not favor the higher-policy root.");

            // A five-logit penalty at this lambda outweighs the raw EV gaps in both terminal cases.
            const double terminalLambda = 0.2;
            var terminalRandom = new Random(1);
            var win = new Dictionary<int, double> { [0] = 0.99, [1] = 1 - 1e-9 };
            Require(PickSoftmaxEvRoot(roots, win, logits, temperature, terminalRandom, terminalLambda) == 1,
                "EV prior overrode a terminal win at the epsilon boundary.");
            Require(terminalRandom.NextDouble() == new Random(1).NextDouble(), "Terminal win consumed RNG with EV prior.");
            var loss = new Dictionary<int, double> { [0] = 1e-9, [1] = 0.01, [2] = 0.02 };
            Require(PickSoftmaxEvRoot([0, 1, 2], loss, [0, -5, -5], temperature, new Random(1), terminalLambda) is 1 or 2,
                "EV prior retained a terminal loss at the epsilon boundary.");
        });

        Verify("gumbel_ev_pick_terminal_guards", () =>
        {
            var probabilities = new Dictionary<int, double> { [0] = 0.99, [1] = 1, [2] = 1 };
            float[] logits = [100, 0, 1];
            for (int seed = 1; seed <= 128; seed++)
            {
                var random = new Random(seed);
                Require(PickSoftmaxEvRoot([0, 1, 2], probabilities, logits, 0.02, random) == 2,
                    "Softmax skipped lethal or ignored the tie-break.");
                Require(random.NextDouble() == new Random(seed).NextDouble(), "Lethal selection consumed RNG.");
            }
            probabilities[0] = 0;
            probabilities[1] = 1e-10;
            probabilities[2] = 0.01;
            Require(PickSoftmaxEvRoot([0, 1, 2], probabilities, logits, 1, new Random(1)) == 2,
                "Softmax retained a terminal loss despite a viable root.");
            probabilities[2] = 0;
            Require(PickSoftmaxEvRoot([0, 1, 2], probabilities, logits, 1, new Random(1)) is >= 0 and <= 2,
                "Softmax had no fallback when all roots lose.");
        });

        Verify("gumbel_ev_pick_eval_argmax", () =>
        {
            var game = Fixture();
            Ready(game.CurrentPlayer);
            var tasks = LegalTasks(game);
            var config = gumbel with { EvRerankTop = 2, EvRerankRollout = true, EvWorlds = 1, EvPick = "softmax", EvPickTemp = 1 };
            var model = new BeamVerifyEvaluator
            {
                Prior = (_, _, a) => a.ActionType == AutoEnd ? 10 : 0,
                Value = (_, events) => Had(events, "CS2_182") ? 0.01f : 0
            };
            for (int seed = 1; seed <= 64; seed++)
            {
                var result = SearchGumbel(game, config, model, tasks, seed, temperature: 0).Result;
                Require(tasks[result.Chosen].PlayerTaskType == PlayerTaskType.MINION_ATTACK && result.Visits.All(v => v > 0),
                    $"Eval did not choose the higher EV root at seed {seed}.");
            }
        });

        Verify("gumbel_ev_prior_rerank_and_diagnostics", () =>
        {
            var game = Fixture();
            Ready(game.CurrentPlayer);
            var tasks = LegalTasks(game);
            Require(tasks.Length == 2, "Expected an attack and pass.");
            int pass = Array.FindIndex(tasks, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
            int attack = Array.FindIndex(tasks, t => t.PlayerTaskType == PlayerTaskType.MINION_ATTACK);
            Require(pass >= 0 && attack >= 0, "Expected an attack and pass.");
            string dir = Path.Combine(Path.GetTempPath(), $"autostone-ev-{Guid.NewGuid():N}");
            string path = Path.Combine(dir, "diagnostics", "ev.jsonl");
            var config = gumbel with { EvRerankTop = 2, EvWorlds = 1, GumbelScale = 0, RolloutTemp = 0, EvDiagLog = path };
            int rows = 0;
            try
            {
                Check(config, -6, 0.505, attack, 0.505);
                var penalized = config with { EvPriorLambda = 0.002 };
                Check(penalized, -10, 0.505, pass, 0.500);
                Check(penalized, -10, 0.515, attack, 0.505);
                Check(penalized with { EvRerankTop = 1 }, -10, 0.505, attack, 0.495, policyInFinalists: false);

                var softmax = penalized with { GumbelScale = 1, EvPick = "softmax", EvRerankRollout = true };
                int attackSeed = SeedChoosing(softmax, attack);
                int passSeed = SeedChoosing(softmax, pass);
                Check(softmax, -10, 0.505, attack, 0.495, seed: attackSeed);
                Check(softmax, -10, 0.505, pass, 0.500, seed: passSeed);

                var narrow = softmax with { GumbelM = 1, GumbelScale = 16, EvPick = "argmax" };
                Check(narrow, -10, 0.505, attack, 0.495, seed: SeedChoosing(narrow, attack),
                    policyInActive: false, policyInFinalists: false);
            }
            finally
            {
                if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
            }

            int SeedChoosing(AutoSearchOptions settings, int expected) => Enumerable.Range(1, 64).First(seed =>
                SearchGumbel(game, settings with { EvDiagLog = "" }, Model(-10, 0.505), tasks, seed)
                    .Result.Chosen == expected);

            void Check(AutoSearchOptions settings, float attackLogit, double attackEv, int expected, double combined,
                int seed = 1, bool policyInActive = true, bool policyInFinalists = true)
            {
                string scenario = $"lambda={settings.EvPriorLambda}, noise={settings.GumbelScale}, logit={attackLogit}, EV={attackEv}, seed={seed}";
                var result = SearchGumbel(game, settings, Model(attackLogit, attackEv), tasks, seed).Result;
                double chosenEv = expected == attack ? attackEv : 0.5;
                Require(result.Chosen == expected && Near(ScoreToProb(result.BestQ[expected]), chosenEv),
                    $"Unexpected rerank choice or reported EV for {scenario}.");
                var lines = File.ReadAllLines(path);
                Require(lines.Length == ++rows, $"Expected one diagnostic row for {scenario}.");
                using var document = JsonDocument.Parse(lines[^1]);
                var row = document.RootElement;
                Require(Int("Seed") == seed && Int("Seat") == 1 && Int("Turn") == game.Turn &&
                    row.GetProperty("Primary").GetString() == deck.Label && row.GetProperty("Opponent").GetString() == deck.Label &&
                    Int("LegalCount") == tasks.Length && Int("ActiveCount") == (policyInActive ? 2 : 1) &&
                    Int("FinalistRoots") == (policyInFinalists ? 2 : 1) && Int("PolicyTopIdx") == pass &&
                    Int("EvTopIdx") == attack && Int("ChosenIdx") == expected &&
                    Number("GumbelScale") == settings.GumbelScale && Number("EvPriorLambda") == settings.EvPriorLambda,
                    $"Incorrect diagnostic metadata for {scenario}.");
                Require(Flag("PolicyTopInActive") == policyInActive && Flag("PolicyTopInFinalists") == policyInFinalists &&
                    Flag("PolicyEvDiverged") && Flag("PriorFlippedChoice") == (expected != attack),
                    $"Incorrect diagnostic flags for {scenario}.");
                Require(Near(Number("EvTopEvProb"), attackEv) && Near(Number("ChosenEvProb"), chosenEv) &&
                    Near(Number("ChosenCombinedScore"), combined) && Number("EvTopPolicyGap") == attackLogit &&
                    Number("ChosenPolicyGap") == (expected == attack ? attackLogit : 0),
                    $"Incorrect diagnostic EV or policy gaps for {scenario}.");
                Require(policyInFinalists
                    ? Near(Number("PolicyTopEvProb"), 0.5) && Near(Number("EvGap"), attackEv - 0.5)
                    : row.GetProperty("PolicyTopEvProb").ValueKind == JsonValueKind.Null &&
                        row.GetProperty("EvGap").ValueKind == JsonValueKind.Null,
                    $"Incorrect policy EV or gap for {scenario}.");

                int Int(string field) => row.GetProperty(field).GetInt32();
                double Number(string field) => row.GetProperty(field).GetDouble();
                bool Flag(string field) => row.GetProperty(field).GetBoolean();
            }

            static BeamVerifyEvaluator Model(float attackLogit, double attackEv) => new()
            {
                Prior = (_, _, action) => action.ActionType == AutoEnd ? 0 : attackLogit,
                Value = (_, events) => Had(events, "CS2_182") ? (float)ProbToLogit(attackEv) : 0
            };
        });

        Verify("gumbel_cf_eval_exact_branching_and_paired_reseed", () =>
        {
            const int seed = 1, ordinal = 1;
            var game = Fixture();
            var own = game.CurrentPlayer;
            Ready(own);
            var wisp = (Minion)Add(own, "CS2_231", Zone.PLAY);
            wisp.IsExhausted = false;
            var handWisp = Add(own, "CS2_231", Zone.HAND);
            own.Opponent.Hero.Health = 9;
            int seat = own.PlayerId, turn = game.Turn;
            var brain = new BrainOptions();
            var config = gumbel with
            {
                EvRerankTop = 4, EvRerankRollout = true, EvWorlds = 1, GumbelScale = 0, RolloutTemp = 0, PlanReuse = true
            };
            var model = new BeamVerifyEvaluator
            {
                Prior = (_, _, action) => action.SourceCardId == "CS2_182" ? 10
                    : action.SourceCardId == "CS2_231" && action.ActionType != AutoPlay ? 5 : 0
            };
            var policies = new CfPolicies(model, model, config, config, 0, 0, 1, Self: true);
            AutoMatchTrace NewTrace() => new(seed, deck, deck, brain, captureOpening: false, privileged: false);

            var (probe, probeTrace, policy, firstMove) = AdvanceOpening(recordPolicy: true);

            var legal = Legal(probe, 1);
            probeTrace.BeforeDecision(probe);
            var tasks = CfRerankLegal(probe, probeTrace, legal);
            int attack = Array.FindIndex(tasks, t => t.PlayerTaskType == PlayerTaskType.MINION_ATTACK);
            int play = Array.FindIndex(tasks, t => t.PlayerTaskType == PlayerTaskType.PLAY_CARD && t.Source.Id == handWisp.Id);
            Require(probe.Turn == turn && attack >= 0 && play >= 0, "Expected attack and Wisp play at ordinal 1.");
            Require(tasks.Length < legal.Count && !BotAction.From(tasks[play]).Equals(BotAction.From(legal[play])),
                "Expected redundant Wisp placements to be filtered and the retained placement to differ at the raw index.");
            _ = policy.Choose(probe, legal, recordPolicy: true);
            var expected = policy.LastRerank ?? throw new InvalidOperationException("Expected a second rerank on the fixture turn.");
            Require(expected.LegalCount == tasks.Length, "Expected rerank diagnostics to use the filtered legal count.");

            var (reuseProbe, reuseTrace, reusePolicy, reuseFirstMove) = AdvanceOpening(recordPolicy: false);
            Require(reuseFirstMove.Equals(firstMove), "Expected the same first attack with policy recording disabled.");
            var reuseLegal = Legal(reuseProbe, 1);
            reuseTrace.BeforeDecision(reuseProbe);
            _ = reusePolicy.Choose(reuseProbe, reuseLegal, recordPolicy: false);
            Require(reusePolicy.PlanReuseHits == 1 && reusePolicy.LastRerank == null,
                "Expected a cached plan to replace the second rerank with policy recording disabled.");

            var a = DescribeAutoRerankAction(tasks[attack]);
            var b = DescribeAutoRerankAction(tasks[play]);
            var same = new CfCase("same", seed, seat, deck.Label, deck.Label, turn, ordinal, expected.LegalCount,
                expected.PolicyTopIdx, expected.EvTopIdx, expected.ChosenIdx,
                attack, a.Type, a.Src, a.Tgt, attack, a.Type, a.Src, a.Tgt);
            var different = same with { CaseId = "different", ActionBIdx = play, ActionBType = b.Type, ActionBSrc = b.Src, ActionBTgt = b.Tgt };
            var captures = CaptureCfTargets([same, different], game, NewTrace(), deck, deck, null, brain, policies);
            Require(captures.All(result => result.Capture is { ExactReplayMatch: true, Step: 1 } capture &&
                capture.Game.Turn == turn && capture.Case.TurnRerankOrdinal == ordinal),
                "Expected the second rerank on the fixture turn to be captured with an exact replay match.");

            byte[] original = null;
            for (int r = 0; r <= 1; r++)
            {
                var identical = PlayCfPair(captures[0].Capture, r, deck, deck, null, brain, policies);
                Require(identical.A.Winner == identical.B.Winner && identical.A.Turns == identical.B.Turns &&
                    identical.A.Steps == identical.B.Steps && identical.Delta == 0, $"A=B diverged at replicate {r}.");

                var forced = new List<(int Step, BotAction Action, byte[] Game, string Trace)>();
                _ = PlayCfPair(captures[1].Capture, r, deck, deck, null, brain, policies,
                    (g, trace, step, task) => forced.Add((step, BotAction.From(task), g.SaveSnapshot(),
                        JsonSerializer.Serialize(new[] { trace.Log(1).All(), trace.Log(2).All() }))));
                Require(forced.Count == 2 && forced.All(item => item.Step == captures[1].Capture.Step) &&
                    forced[0].Action.Equals(BotAction.From(tasks[attack])) &&
                    forced[1].Action.Equals(BotAction.From(tasks[play])) &&
                    forced[0].Game.AsSpan().SequenceEqual(forced[1].Game) && forced[0].Trace == forced[1].Trace,
                    $"A!=B did not force the exact tasks from identical branch states at replicate {r}.");
                var expectedGame = captures[1].Capture.Game.CloneExact(history: true);
                if (r > 0) expectedGame.Reseed(Salt(seed, seat, turn, ordinal * 31 + r));
                _ = Legal(expectedGame, captures[1].Capture.Step);
                Require(forced[0].Game.AsSpan().SequenceEqual(expectedGame.SaveSnapshot()),
                    $"Unexpected starting RNG state at replicate {r}.");
                if (r == 0) original = forced[0].Game;
                else Require(!forced[0].Game.AsSpan().SequenceEqual(original), "Replicate 1 did not change the RNG state.");
            }

            (Game Game, AutoMatchTrace Trace, AutoStoneSeatPolicy Policy, BotAction First) AdvanceOpening(bool recordPolicy)
            {
                var g = game.CloneExact(history: true);
                var trace = NewTrace();
                var seatPolicy = policies.Create(seed, seat, deck, trace, learner: true);
                seatPolicy.TrackLastRerank = true;
                var opening = Legal(g, 0);
                trace.BeforeDecision(g);
                var first = seatPolicy.Choose(g, opening, recordPolicy);
                Require(seatPolicy.LastRerank != null && first.PlayerTaskType == PlayerTaskType.MINION_ATTACK,
                    "Expected an attack from the first rerank on the fixture turn.");
                var move = BotAction.From(first);
                trace.BeforeEndTurn(g, opening, first);
                trace.BeforeTask(g, opening, first, record: false);
                Apply(g, first);
                trace.AfterTask(g);
                return (g, trace, seatPolicy, move);
            }
        });

        Verify("gumbel_ev_deterministic_immediate_lethal", () =>
        {
            var game = Fixture();
            Ready(game.CurrentPlayer);
            game.CurrentPlayer.Opponent.Hero.Health = 4;
            var tasks = LegalTasks(game);
            var model = new BeamVerifyEvaluator { Prior = (_, _, a) => a.ActionType == AutoEnd ? 10 : 0 };
            var run = SearchGumbel(game, gumbel with { EvRerankTop = 6, EvWorlds = 16 }, model, tasks);
            Require(run.Result is { DeterministicWin: true, Path.Length: 1 } &&
                tasks[run.Result.Chosen].ActionTarget == game.CurrentPlayer.Opponent.Hero &&
                run.Result.BestQ[run.Result.Chosen] == 1_000_000 && run.Result.Visits.Sum() == 1 &&
                run.Worlds.Count == 0 && model.ValueBatches.Count == 0 && model.PolicyBatches.Count == 0,
                "Deterministic Gumbel lethal did not return immediately.");
            var rollout = SearchGumbel(game, gumbel with { EvRerankTop = 6, EvRerankRollout = true, EvPick = "softmax" },
                model, tasks, recordPolicy: true, temperature: 0.7).Result;
            Require(rollout.DeterministicWin && rollout.Chosen == run.Result.Chosen, "Softmax rollout skipped immediate lethal.");
        });

        Verify("gumbel_ev_stochastic_partial_lethal", () =>
        {
            var game = Fixture();
            var own = game.CurrentPlayer;
            ((Minion)Add(own, "BE_999", Zone.PLAY)).IsExhausted = true;
            Add(own.Opponent, "CS2_182", Zone.PLAY);
            own.Opponent.Hero.Health = 1;
            var task = Pass(game);
            var move = BotAction.From(task);
            bool Wins(int seed, int world) =>
                GumbelFair(game, seed, world).Apply(move).Facts.Own.PlayState == PlayState.WON;
            int seed = Enumerable.Range(1, 128).First(s => Wins(s, 0));
            int wins = Enumerable.Range(0, 16).Count(w => Wins(seed, w));
            foreach (string mode in new[] { "neural", "delta" })
            {
                var model = new BeamVerifyEvaluator { Value = (_, _) => -1_000_000 };
                var config = GumbelValueConfig(mode) with { EvRerankTop = 6 };
                var one = SearchGumbel(game, config with { EvWorlds = 1 }, model, [task], seed);
                var run = SearchGumbel(game, config with { EvWorlds = 16 }, model, [task], seed);
                Require(wins is > 0 and < 16 && one.Result is { Chosen: 0, DeterministicWin: false } &&
                    one.Result.BestQ[0] == 1_000_000 && one.Worlds.Count == 0 &&
                    run.Result is { Chosen: 0, DeterministicWin: false } && run.Result.Visits[0] == gumbel.RolloutK &&
                    Near(ScoreToProb(run.Result.BestQ[0]), wins / 16.0) &&
                    run.Worlds.SequenceEqual(Enumerable.Range(1, 15)) && model.ValueBatches.Count == 1 &&
                    model.ValueBatches.Sum() <= 16 - wins && model.DeltaBatches == (mode == "delta" ? 1 : 0),
                    $"Stochastic lethal did not return its sampled kill probability in {mode} (seed={seed}, wins={wins}, Q={run.Result.BestQ[0]}).");
            }
        });

        Verify("gumbel_ev_verified_synthetic_lethal", () =>
        {
            var game = Fixture();
            var own = game.CurrentPlayer;
            Power(own, "DS1h_292");
            own.BaseMana = 2;
            own.Opponent.Hero.Health = 2;
            var wisp = Add(own, "CS2_231", Zone.HAND);
            var task = LegalTasks(game).Single(t => t.Source == wisp);
            var model = new BeamVerifyEvaluator { Prior = (_, _, a) => a.ActionType == AutoEnd ? 20 : 0 };
            var config = gumbel with { QAgg = "mean", RolloutTemp = 0, TwoLayer = true, TrailingHp = true, ThreatEval = true };
            var baseline = SearchGumbel(game, config, model, [task]);
            var run = SearchGumbel(game, config with { EvRerankTop = 6 }, model, [task]);
            Require(!baseline.Result.DeterministicWin && baseline.Result.BestQ[0] < 1_000_000 &&
                run.Result is { Chosen: 0, DeterministicWin: true } && run.Result.BestQ[0] == 1_000_000 &&
                run.Result.Visits[0] == config.RolloutK && run.Worlds.Count == 0 &&
                run.Result.Path.Select(move => move.Type).SequenceEqual([PlayerTaskType.PLAY_CARD, PlayerTaskType.HERO_POWER]),
                "The verified synthetic lethal lost its exact path or score under mean aggregation.");
        });

        Verify("gumbel_ev_keeps_synthetic_baseline", () =>
        {
            var game = Fixture();
            Power(game.CurrentPlayer, "CS2_102");
            game.CurrentPlayer.BaseMana = 2;
            var model = new BeamVerifyEvaluator
            {
                Prior = (_, _, a) => a.ActionType == AutoEnd ? 2 : 0,
                Value = (_, history) => Had(history, "CS2_102") ? 2 : 0
            };
            var config = gumbel with { GumbelM = 1, TrailingHp = true, EvRerankTop = 1 };
            var run = SearchGumbel(game, config, model);
            Require(run.Result.Path.Select(move => move.Type).SequenceEqual([PlayerTaskType.HERO_POWER, PlayerTaskType.END_TURN]) &&
                run.Result.Visits[run.Result.Chosen] == 0 && Near(run.Result.BestQ[run.Result.Chosen], 2) &&
                run.Worlds.Count == 0 && model.ValueBatches.SequenceEqual([2]),
                "Reranking dropped the synthetic baseline line outside the original rollout pool.");
        });

        Verify("gumbel_ev_ranks_rescue_against_pre_rescue_baseline", () =>
        {
            var game = Fixture();
            var own = game.CurrentPlayer;
            Power(own, "CS2_102");
            own.BaseMana = 4;
            own.Hero.Health = 1;
            ((Minion)Add(own.Opponent, "CS2_182", Zone.PLAY)).IsExhausted = true;
            var taunt = Add(own, "CS2_179", Zone.HAND);
            var tasks = LegalTasks(game);
            int armor = Array.FindIndex(tasks, task => task.PlayerTaskType == PlayerTaskType.HERO_POWER);
            int defend = Array.FindIndex(tasks, task => task.Source == taunt);
            var config = gumbel with { GumbelM = 1, TrailingHp = true, ThreatEval = true, DefenseFallback = true };

            var weakerRescue = Model(1);
            var baseline = SearchGumbel(game, config, weakerRescue, tasks);
            var rerank = config with { EvRerankTop = 1 };
            var keep = SearchGumbel(game, rerank, weakerRescue, tasks);
            var replace = SearchGumbel(game, rerank, Model(4), tasks);
            Require(baseline.Result.Chosen == defend && keep.Result.Chosen == armor &&
                keep.Result.Visits[armor] == 0 && keep.Result.Visits[defend] == 1 && Near(keep.Result.BestQ[armor], 3) &&
                replace.Result.Chosen == defend && replace.Result.Visits[defend] == 1 && Near(replace.Result.BestQ[defend], 4),
                "Rescue scoring displaced the pre-rescue baseline or the rescue line was ineligible for reranking.");

            static BeamVerifyEvaluator Model(float rescueScore) => new()
            {
                Prior = (_, _, a) => a.ActionType == AutoEnd ? 20 : 0,
                Value = (_, h) => Had(h, "CS2_179") ? rescueScore : Had(h, "CS2_102") ? 3 : 2
            };
        });

        Verify("gumbel_ev_world1_plan_reuse", () =>
        {
            var game = Fixture();
            var own = game.CurrentPlayer;
            own.BaseMana = 3;
            var spell = Add(own, "CS2_023", Zone.HAND);
            var task = LegalTasks(game).Single(t => t.Source == spell);
            var draw = BotAction.From(task);
            var explicitDeck = new Dictionary<string, int> { ["CS2_231"] = 1, ["CS2_029"] = own.DeckZone.Count - 1 };
            bool WasWispDrawn(int seed, int world) => AutoSearchTasks(
                GumbelFair(game, seed, world, explicitDeck).Apply(draw)).Any(t => t.Source?.Card.Id == "CS2_231");
            int seed = Enumerable.Range(1, 128).First(s => !WasWispDrawn(s, 0) && WasWispDrawn(s, 1));
            var model = new BeamVerifyEvaluator
            {
                Prior = (_, _, a) => a.SourceCardId == "CS2_231" ? 50 : 0,
                Value = (_, h) => Had(h, "CS2_231") ? 2 : 0
            };
            var config = gumbel with { QAgg = "world2max", PlanReuse = true, EvRerankTop = 6 };
            var worlds = new List<int>();
            var (policy, trace) = Policy(game, config, model, worlds, seed, explicitDeck);
            var result = policy.ChooseGumbelSearch(game, [task], 0, [0], false, false, capturePath: true);
            var live = Fair(game, seed, 1, explicitDeck).Apply(draw).FingerprintGame.CloneExact(history: true);
            trace.BeforeDecision(live);
            var next = policy.Choose(live, [.. LegalTasks(live)], recordPolicy: false);
            Require(result.Path is { Length: 3 } && result.Path[1].Equals(BotAction.From(next)) && next.Source?.Card.Id == "CS2_231" &&
                StrictPlanKey(result.PathRoot.Apply(draw).FingerprintGame, 1) == StrictPlanKey(live, 1) &&
                policy.PlanReuseHits == 1 && policy.PlanReuseMisses == 0 &&
                worlds.SequenceEqual(Enumerable.Range(2, 10)),
                "The winning world-one path or its strict plan keys were replaced by world zero.");
        });

        Verify("gumbel_ev_worker_runtime_gate", () =>
        {
            var game = TigerFixture(7);
            var own = game.CurrentPlayer;
            Add(own, "CS2_029", Zone.HAND);
            own.BaseMana = 4;
            var model = new BeamVerifyEvaluator { Prior = (_, _, a) => a.ActionType == AutoEnd ? 20 : 0 };
            var config = gumbel with { EvRerankTop = 6, EvWorlds = 4 };
            var worlds = new List<int>();
            var (policy, _) = Policy(game, config, model, worlds);
            var tasks = LegalTasks(game);
            Require(policy.Choose(game, [.. tasks], false).PlayerTaskType == PlayerTaskType.END_TURN &&
                worlds.SequenceEqual([1, 2, 3]), "The worker did not run EV for an eligible Gumbel search.");
            foreach (var (gated, recording) in new[] { (config with { GumbelScale = 1 }, false),
                (config with { ReplyWorlds = 1 }, false), (config with { RolloutK = 1 }, false), (config, true) })
            {
                worlds.Clear();
                (policy, _) = Policy(game, gated, model, worlds);
                _ = policy.Choose(game, [.. tasks], recording);
                Require(worlds.Count == 0, "The worker dispatched Gumbel EV despite a runtime gate.");
            }
            worlds.Clear();
            (policy, _) = Policy(game, config, model, worlds);
            int pass = Array.FindIndex(tasks, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
            _ = policy.ChooseGumbelSearch(game, tasks, 0, new float[tasks.Length], false, false, requiredRoot: pass);
            Require(worlds.Count == 0, "A forced root ran the EV reranker.");
        });

        Verify("rng_getter_and_tiger", () =>
        {
            var game = TigerFixture(6);
            var root = Fair(game, 1, 0);
            var after = root.Apply(BotAction.From(Pass(game)));
            long beforeCount = BeamRandom.DrawCount(root.FingerprintGame);
            long afterCount = BeamRandom.DrawCount(after.FingerprintGame);
            Require(afterCount == beforeCount + 1 && BeamStepIsRandom(root.FingerprintGame, after.FingerprintGame, 1),
                $"The real BE_999 trigger did not increment the compiled RNG counter by one ({beforeCount} -> {afterCount}).");
            var reset = after.FingerprintGame.CloneExact();
            reset.SetRandomSeed(89);
            Require(BeamRandom.DrawCount(reset) == 0 && BeamStepIsRandom(after.FingerprintGame, reset, 1),
                "A decrease in the RNG counter was missed.");
        });

        Verify("deterministic_lethal_and_worker_dispatch", () =>
        {
            var game = Fixture();
            var own = game.CurrentPlayer;
            Ready(own);
            own.Opponent.Hero.Health = 4;
            var tasks = LegalTasks(game);
            var model = new BeamVerifyEvaluator { Prior = (_, _, action) => action.ActionType == AutoEnd ? 10 : 0 };
            var config = defaults with { BeamW = 1, BeamBoostW = 2, EvWorlds = 64 };
            var run = Search(game, config, model, tasks, plausible: true);
            Require(run.Result is { DeterministicWin: true, Path.Length: 1 } &&
                tasks[run.Result.Chosen].ActionTarget == own.Opponent.Hero &&
                run.Result.BestQ[run.Result.Chosen] == 1_000_000 && run.Result.Q[run.Result.Chosen] == 12 &&
                run.Result.Visits.Sum() == 1 && run.Worlds.SequenceEqual([0]) && model.ValueBatches.Count == 0,
                "Deterministic lethal used extra worlds, missed its sentinel, or failed to capture the path.");
            var worlds = new List<int>();
            var (policy, _) = Policy(game, config, model, worlds);
            var chosen = policy.Choose(game, [.. tasks], false);
            Require(chosen.ActionTarget == own.Opponent.Hero && worlds.SequenceEqual([0]) && policy.LethalBoostHits == 1,
                "Worker failed to dispatch or boost beam at rollout_k=1.");
        });

        Verify("deterministic_endpoint_batch", () =>
        {
            foreach (int worlds in new[] { 1, 64 })
            foreach (string mode in new[] { "neural", "delta" })
            {
                var game = Fixture();
                Ready(game.CurrentPlayer);
                var model = new BeamVerifyEvaluator { Value = (_, h) => Had(h, "CS2_182") ? 1.25f : .25f };
                var run = Search(game, defaults with { EvWorlds = worlds, EotEval = mode, QNorm = "minmax", DeltaVBeta = 1 }, model);
                Require(run.Worlds.SequenceEqual([0]) && run.Result.Visits.SequenceEqual([1, 1]) &&
                    run.Result.Path.Length == 2 && Near(run.Result.BestQ[run.Result.Chosen], 1.25) &&
                    model.ValueBatches.SequenceEqual([2]) && model.DeltaBatches == (mode == "delta" ? 1 : 0) &&
                    model.PolicyBatches.Count == 0, "Deterministic endpoints were not evaluated in one batch.");
            }
        });

        Verify("tiger_ev_reverses_lucky_world0", () =>
        {
            foreach (int boardSize in new[] { 6, 7 })
            {
                var game = TigerFixture(boardSize);
                var own = game.CurrentPlayer;
                var fireball = Add(own, "CS2_029", Zone.HAND);
                var tiger = own.Opponent.BoardZone.Single();
                own.BaseMana = 4;
                var tasks = LegalTasks(game);
                var pass = Array.FindIndex(tasks, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
                var kill = Array.FindIndex(tasks, t => t.Source == fireball && t.ActionTarget == tiger);
                var passMove = BotAction.From(tasks[pass]);
                int seed = Enumerable.Range(1, 128).First(s => Lucky(Fair(game, s, 0).Apply(passMove)));
                int lucky = Enumerable.Range(0, 16).Count(w => Lucky(Fair(game, seed, w).Apply(passMove)));
                var model = new BeamVerifyEvaluator
                {
                    Prior = (_, _, a) => a.ActionType == AutoEnd ? 5f : a.TargetCardId == "BE_999" ? 4f : -10f,
                    Value = (state, _) => !HasBoard(state, "BE_999") ? 1.1f : !HasBoard(state, "FP1_007") ? 2.7f : .2f
                };
                var config = defaults with { BeamW = 2, BeamTopK = 2, EvWorlds = 1 };
                var single = Search(game, config, model, tasks, seed);
                var many = Search(game, config with { EvWorlds = 16 }, model, tasks, seed);
                double expected = (lucky * ScoreToProb(2.7f) + (16 - lucky) * ScoreToProb(.2f)) / 16;
                Require(lucky is > 0 and < 8 && single.Result.Chosen == pass && Near(single.Result.BestQ[pass], 2.7f) &&
                    single.Worlds.SequenceEqual([0]) && many.Result.Chosen == kill && many.Result.Visits[pass] == 16 &&
                    many.Result.Visits[kill] == 1 && Near(many.Result.BestQ[kill], 1.1f) &&
                    Near(ScoreToProb(many.Result.BestQ[pass]), expected) && many.Worlds.SequenceEqual(Enumerable.Range(0, 16)),
                    $"Tiger board {boardSize} did not reverse its World0 ranking across 16 worlds (lucky={lucky}, pass={pass}, kill={kill}, choices={single.Result.Chosen}/{many.Result.Chosen}, pass Q={many.Result.BestQ[pass]}).");
            }
        });

        Verify("terminal_losses_count_in_ev", () =>
        {
            var game = TigerFixture(6);
            game.CurrentPlayer.Hero.Health = 1;
            var pass = Pass(game);
            var move = BotAction.From(pass);
            int losses = Enumerable.Range(0, 16).Count(w => Fair(game, 2, w).Apply(move).Facts.Own.PlayState == PlayState.LOST);
            var model = new BeamVerifyEvaluator { Value = (_, _) => .2f };
            var run = Search(game, defaults with { EvWorlds = 16 }, model, [pass], seed: 2);
            Require(losses is > 0 and < 16 && run.Result.Visits[0] == 16 &&
                Near(ScoreToProb(run.Result.BestQ[0]), (16 - losses) * ScoreToProb(.2f) / 16) &&
                model.ValueBatches.Sum() <= 16 - losses,
                $"Random terminal losses were omitted or evaluated by the model (losses={losses}, visits={run.Result.Visits[0]}, " +
                $"Q={run.Result.BestQ[0]}, batches={string.Join(",", model.ValueBatches)}).");
        });

        Verify("own_deck_draw_and_divergence", () =>
        {
            var game = Fixture();
            var own = game.CurrentPlayer;
            own.BaseMana = 5;
            Power(own, "CS2_102");
            var spell = Add(own, "CS2_023", Zone.HAND);
            var explicitDeck = new Dictionary<string, int> { ["CS2_231"] = 1, ["CS2_029"] = own.DeckZone.Count - 1 };
            var tasks = LegalTasks(game);
            var draw = BotAction.From(tasks.Single(t => t.Source == spell));
            int seed = Enumerable.Range(1, 128).First(s => AutoSearchTasks(Fair(game, s, 0, explicitDeck).Apply(draw))
                .Any(t => t.Source?.Card.Id == "CS2_231"));
            var root = Fair(game, seed, 0, explicitDeck);
            var drawn = root.Apply(draw);
            var wisp = BotAction.From(AutoSearchTasks(drawn).Single(t => t.Source?.Card.Id == "CS2_231"));
            var afterDraw = Enumerable.Range(0, 16).Select(w => AutoSearchTasks(Fair(game, seed, w, explicitDeck).Apply(draw))).ToArray();
            int matches = afterDraw.Count(tasks => tasks.Any(t => BotAction.From(t).Equals(wisp)));
            int wispWorlds = afterDraw.Count(tasks => tasks.Any(t => t.Source?.Card.Id == "CS2_231"));
            Require(BeamRandom.DrawCount(root.FingerprintGame) == BeamRandom.DrawCount(drawn.FingerprintGame) &&
                BeamStepIsRandom(root.FingerprintGame, drawn.FingerprintGame, 1),
                "Own-deck uncertainty was missed when the engine RNG counter stayed unchanged.");
            var model = new BeamVerifyEvaluator
            {
                Prior = (_, h, a) => a.SourceCardId switch
                {
                    "CS2_023" => 20f,
                    "CS2_231" when !Had(h, "CS2_102") => 10f,
                    "CS2_102" when !Had(h, "CS2_231") => 5f,
                    _ => a.ActionType == AutoEnd ? 0f : -10f
                },
                Value = (_, h) => Had(h, "CS2_231") ? 2f : Had(h, "CS2_102") ? .2f : -2f
            };
            var run = Search(game, defaults with { BeamW = 1, BeamBranch = 1, BeamTopK = 1, EvWorlds = 16 },
                model, tasks, seed, explicitDeck: explicitDeck);
            Require(matches > 0 && wispWorlds < 16 && run.Result.Path is { Length: 3 } && run.Result.Path[1].Equals(wisp) &&
                run.Worlds.SequenceEqual(Enumerable.Range(0, 16)) &&
                run.Candidates.Length == 2 && run.Candidates.All(c => c.Visits == 16) &&
                model.PolicyBatches.Skip(2).Any(batch => batch.Any(h => Had(h, "CS2_023"))) &&
                model.ValueBatches.Count == 2 &&
                Near(ScoreToProb(run.Result.BestQ[run.Result.Chosen]),
                    (wispWorlds * ScoreToProb(2) + (16 - wispWorlds) * ScoreToProb(.2f)) / 16),
                $"Shuffled draw replay mismatch (matches={matches}, wisp worlds={wispWorlds}, " +
                $"candidates={run.Candidates.Length}, path={string.Join(",", run.Result.Path ?? [])}, " +
                $"policy batches={string.Join(",", model.PolicyBatches.Select(b => b.Length))}, " +
                $"value batches={string.Join(",", model.ValueBatches)}, Q={run.Result.BestQ[run.Result.Chosen]}).");
        });

        Verify("exhausted_replay_path_and_zero_tasks", () =>
        {
            var game = Fixture();
            var own = game.CurrentPlayer;
            own.BaseMana = 5;
            Power(own, "CS2_102");
            var spell = Add(own, "CS2_023", Zone.HAND);
            var explicitDeck = new Dictionary<string, int> { ["CS2_029"] = own.DeckZone.Count - 1 };
            var task = LegalTasks(game).Single(t => t.Source == spell);
            var draw = BotAction.From(task);
            int seed = Enumerable.Range(1, 128).First(s => !Fair(game, s, 0, explicitDeck).Apply(draw).CanExpand);
            int opaque = Enumerable.Range(0, 16).Count(w => !Fair(game, seed, w, explicitDeck).Apply(draw).CanExpand);
            var model = new BeamVerifyEvaluator
            {
                Prior = (_, _, action) => action.ActionType == AutoHeroPower ? 5 : 0,
                Value = (_, history) => Had(history, "CS2_102") ? 2 : -2
            };
            var run = Search(game, defaults with { EvWorlds = 16 }, model, [task], seed, explicitDeck: explicitDeck);
            Require(opaque is > 0 and < 16 && run.Result.Path is { Length: 1 } && run.Result.Path[0].Equals(draw) &&
                run.Result.Visits[0] == 16 && model.PolicyBatches.Count == 1 && model.PolicyBatches[0].Length == 16 - opaque &&
                model.ValueBatches.Count == 2 &&
                Near(ScoreToProb(run.Result.BestQ[0]), (opaque * ScoreToProb(-2) + (16 - opaque) * ScoreToProb(2)) / 16),
                $"Replay did not score the zero-task states and greedily finish the exhausted paths (opaque worlds={opaque}).");
        });

        Verify("transpositions_and_positional_roots", () =>
        {
            var game = Fixture();
            for (int i = 0; i < 3; i++) Ready(game.CurrentPlayer)[GameTag.ATK] = i + 1;
            var model = new BeamVerifyEvaluator
            {
                Prior = (_, _, a) => a.ActionType == AutoEnd ? -5f : 0f
            };
            var run = Search(game, defaults, model);
            Require(model.PolicyBatches.Select(batch => batch.Length).SequenceEqual([3, 3]) &&
                run.Result.Visits.Sum() == 8 && run.Worlds.SequenceEqual([0]),
                $"Mid-turn transposition mismatch (policy batches={string.Join(",", model.PolicyBatches.Select(b => b.Length))}, " +
                $"visits={string.Join(",", run.Result.Visits)}, worlds={run.Worlds.Count}).");

            game = Fixture();
            var own = game.CurrentPlayer;
            own.BaseMana = 3;
            Add(own, "CS2_182", Zone.PLAY);
            var inHand = Add(own, "CS2_125", Zone.HAND);
            model = new BeamVerifyEvaluator { Prior = (_, _, a) => a.ActionType == AutoPlay ? 5 : 0 };
            var tasks = AutoSearchTasks(Fair(game, 1, 0));
            var config = defaults with { BeamW = 2 };
            var positional = Search(game, config, model, tasks);
            var deduped = Search(game, config with { RootDedupePos = true }, model, tasks);
            int pass = Array.FindIndex(tasks, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
            Require(tasks.Count(t => t.Source?.Id == inHand.Id) == 2 && positional.Result.Visits[pass] == 0 &&
                deduped.Result.Visits[pass] == 1 && deduped.Result.Visits.Count(v => v != 0) == 2,
                "Positional root deduplication did not admit the distinct pass.");

            own.Hero.Health = 1;
            Ready(own.Opponent);
            var danger = Search(game, config with { BeamW = 1, BeamBoostW = 2, AntiOptimism = true, RootDedupePos = true },
                model, LegalTasks(game));
            Require(danger.Result.Visits.Count(v => v != 0) == 2, "An empty deck plan path disabled the danger boost.");
        });

        Verify("projected_history_cache", () =>
        {
            var root = Fair(Fixture(), 1, 0);
            var game = root.FingerprintGame;
            var own = game.CurrentPlayer;
            var enemy = own.Opponent;
            var fireball = Entity.FromCard(enemy, Cards.FromId("CS2_029"), zone: enemy.GraveyardZone);
            var secret = Entity.FromCard(enemy, Cards.FromId("EX1_287"), zone: enemy.GraveyardZone);
            var history = game.HistoryFacts;
            RecordPlay(history, fireball, enemy, game.Turn);
            RecordPlay(history, secret, enemy, game.Turn);
            history.Append(new SpellCastFact(history.Sequence, game.Turn, enemy.Id, own.Id, secret.Id,
                history.Definition(secret.Card), secret.Card, true, 1, HistoryCastKind.Player, HistoryCastOutcome.Completed));

            var brain = new BrainOptions();
            var cache = new TurnEvalCache(root, own, null, brain);
            Require(cache.TryRead(game, own, out var played, out _, out _, out _) && played.Length == 2,
                "The projected root should cache both visible opponent plays.");
            var ended = root.Apply(BotAction.From(Pass(game))).FingerprintGame;
            var endedOwn = Seat(ended, own.PlayerId);
            Require(ended.Turn == game.Turn + 1 &&
                cache.TryRead(ended, endedOwn, out _, out _, out var temporal, out _) &&
                temporal is { OppPlays: 2 }, "The next turn's recent plays must include the root turn.");

            var hiddenGame = game.CloneExact();
            var hiddenOwn = Seat(hiddenGame, own.PlayerId);
            var hiddenEnemy = hiddenOwn.Opponent;
            hiddenEnemy.HandZone.Add(hiddenEnemy.GraveyardZone.Remove(hiddenGame.IdEntityDic[fireball.Id]));
            hiddenEnemy.SecretZone.Add((Spell)hiddenEnemy.GraveyardZone.Remove(hiddenGame.IdEntityDic[secret.Id]));
            Require(!cache.TryRead(hiddenGame, hiddenOwn, out _, out _, out _, out _),
                "A previously public play becoming hidden must invalidate the cached prefix.");
            var oracle = hiddenGame.HistoryFacts.ProjectForFairView(hiddenGame, hiddenOwn.PlayerId);
            Require(AutoPublicPlays(hiddenGame, hiddenOwn).Length == 0 &&
                !oracle.Query.Casts().Last().DefinitionKnown, "The returned card and active secret must drop out of play evidence.");
            var (raw, hidden) = ReadableAutoHistory(hiddenGame, hiddenOwn);
            AutoHistoryProgress fastOwn = default, fastEnemy = default, oracleOwn = default, oracleEnemy = default;
            ReadHistoryProgress(raw, hiddenOwn, hidden, 0, ref fastOwn, ref fastEnemy);
            ReadHistoryProgress(oracle, hiddenOwn, null, 0, ref oracleOwn, ref oracleEnemy);
            Require(fastOwn.Equals(oracleOwn) && fastEnemy.Equals(oracleEnemy),
                "Feature counts must match full projection when an old cast becomes private.");

            static void RecordPlay(HistoryFacts history, IPlayable card, Controller player, int turn)
            {
                long payment = history.Sequence;
                history.Append(new ManaSpentFact(payment, turn, player.Id, player.Opponent.Id, card.Id,
                    card.Cost, 0, HistoryPaymentKind.Play, payment));
                history.Append(new CardPlayedFact(history.Sequence, turn, player.Id, player.Opponent.Id, card.Id,
                    history.Definition(card.Card), card.Card, true, payment, card.Cost));
            }
        });

        Verify("fair_proposal_sampling", () =>
        {
            var game = Fixture();
            for (int i = 0; i < 5; i++) Ready(game.CurrentPlayer);
            var known = new Dictionary<string, int> { ["CS2_182"] = game.CurrentPlayer.DeckZone.Count };
            var view = Fair(game, 1, 0, known);
            var sampled = view.FingerprintGame.CloneExact(history: true);
            Add(sampled.CurrentPlayer.Opponent, "CS2_029", Zone.HAND);
            var root = view.WithSampledWorld(sampled);
            var tasks = LegalTasks(sampled);
            Require(tasks.Length == 6 && root.Facts.Opponent.Hand.Single() == null &&
                root.Facts.OwnDeckKnowledge["CS2_182"] == known["CS2_182"], "Bad projected proposal root.");
            var (policy, _) = Policy(sampled, gumbel with { RolloutTemp = 0 }, new BeamVerifyEvaluator(), []);
            GumbelSearchSnapshot snapshot = null;
            policy.ObserveGumbel = captured => snapshot = captured;
            var result = policy.ChooseGumbelSearch(sampled, tasks, 0, new float[tasks.Length], false, false,
                proposalRoot: root);
            var siblings = FairSiblingPlans(snapshot, result, 4, new Random(1));
            Require(snapshot.Root == root && siblings.Length == 4 && siblings[0].RootIndex == result.Chosen &&
                siblings.Select(s => s.Lane.Path[0]).Distinct().Count() == 4 &&
                siblings.All(s => Near(s.ProposalProb, 1.0 / 6) && s.Lane.State.Facts.Opponent.Hand.All(c => c == null)) &&
                siblings.Take(3).All(s => s.InclusionProb == 1) && siblings[3].Rank is >= 4 and <= 6 &&
                Near(siblings[3].InclusionProb, 1.0 / 3), "Invalid incumbent, finalists or active-root sample.");
            var pair = FairFirstActions(snapshot, result, 2, new Random(1));
            Require(pair.Length == 2 && pair[0].RootIndex == result.Chosen && pair[1].RootIndex != result.Chosen &&
                pair[1].Rank is 2 or 3 && pair[1].InclusionProb == 0.5, "Invalid challenger or inclusion probability.");
        });

        Verify("passive_capture_observer_neutrality", () =>
        {
            var game = Fixture();
            Ready(game.CurrentPlayer);
            Ready(game.CurrentPlayer);
            var model = new BeamVerifyEvaluator
            {
                Prior = (_, _, a) => a.ActionType == AutoEnd ? -5 : 0,
                Value = (_, history) => history.Count(e => e.SourceCardId == "CS2_182")
            };
            foreach (string mode in new[] { "gumbel", "beam_ev" })
            {
                var baseline = Run(mode, false);
                var captured = Run(mode, true);
                Require(baseline.Equals(captured) && baseline.Reused == 1 &&
                    (mode == "beam_ev" || baseline.Rerank != null),
                    $"Passive {mode} logging changed a decision, rerank or plan reuse. Baseline {baseline}, captured {captured}.");
            }

            (BotAction First, BotAction Second, double Q, int Visits, AutoRerankSummary Rerank, int Reused)
                Run(string mode, bool capture)
            {
                var options = new Dictionary<string, string>
                {
                    ["search_mode"] = mode, ["rollout_k"] = "8", ["plan_reuse"] = "1",
                    ["rollout_temp"] = "0", ["ev_rerank_top"] = mode == "gumbel" ? "4" : "0"
                };
                if (capture) options["passive_capture"] = "1";
                var live = game.CloneExact(history: true);
                var (policy, trace) = Policy(live, AutoSearch(options), model, []);
                policy.TrackLastRerank = true;
                var candidates = new List<AutoTurnCandidate>();
                Action<AutoTurnCandidate> collect = capture ? candidates.Add : null;
                double q = double.NaN;
                int visits = 0;
                var legal = Legal(live, 0);
                var first = policy.Choose(live, legal, capture, collect, (score, n) => (q, visits) = (score, n));
                var move = BotAction.From(first);
                var rerank = policy.LastRerank;
                trace.BeforeTask(live, legal, first, record: capture);
                Apply(live, first);
                trace.AfterTask(live);
                if (capture)
                    Require(candidates.Count > 0 && trace.Steps.Single().SearchVisits?.Sum() > 0,
                        $"Missing passive {mode} candidate or search statistics.");
                trace.BeforeDecision(live);
                var second = policy.Choose(live, Legal(live, 1), capture, collect);
                return (move, BotAction.From(second), q, visits, rerank, policy.PlanReuseHits);
            }
        });

        Verify("plan_reuse_and_invalidation", () =>
        {
            foreach (bool diverge in new[] { false, true })
            {
                var game = Fixture();
                Ready(game.CurrentPlayer);
                Ready(game.CurrentPlayer);
                var worlds = new List<int>();
                var model = new BeamVerifyEvaluator
                {
                    Prior = (_, _, a) => a.ActionType == AutoEnd ? -5 : 0,
                    Value = (_, history) => history.Count(e => e.SourceCardId == "CS2_182"),
                };
                var config = defaults with { PlanReuse = true };
                var (policy, trace) = Policy(game, config, model, worlds);
                var tasks = LegalTasks(game);
                var result = policy.ChooseBeamEvSearch(game, tasks, 0, tasks.Select(t =>
                    t.PlayerTaskType == PlayerTaskType.END_TURN ? -5f : 0f).ToArray(), false, false, capturePath: true);
                Apply(game, tasks[result.Chosen]);
                if (diverge) game.CurrentPlayer.Hero.Armor++;
                trace.BeforeDecision(game);
                var next = policy.Choose(game, [.. LegalTasks(game)], recordPolicy: false);
                Require(result.Path.Length == 3 && BotAction.From(next).Equals(result.Path[1]) &&
                    policy.PlanReuseHits == (diverge ? 0 : 1) && policy.PlanReuseMisses == (diverge ? 1 : 0) &&
                    worlds.Count == (diverge ? 2 : 1), "Plan reuse failed to replay or invalidate a saved beam line.");
            }
        });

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
            var game = new Game(new GameConfig
            {
                Player1HeroClass = CardClass.MAGE, Player2HeroClass = CardClass.MAGE,
                Player1HeroCard = mage, Player2HeroCard = mage, Player1Deck = [.. deck.Main], Player2Deck = [.. deck.Main],
                FormatType = FormatType.FT_WILD, RandomSeed = 1, StartPlayer = 1, Shuffle = false, DrawWithRandom = false,
                SkipMulligan = true, History = true, Logging = false
            });
            game.StartGame();
            foreach (var player in new[] { game.Player1, game.Player2 })
            {
                foreach (var card in player.HandZone.ToArray()) player.SetasideZone.Add(player.HandZone.Remove(card));
                player.HeroPowerDisabled = true;
            }
            return game;
        }

        Game TigerFixture(int count)
        {
            var game = Fixture();
            var own = game.CurrentPlayer;
            var egg = (Minion)Add(own, "FP1_007", Zone.PLAY);
            egg[GameTag.HEALTH] = 3;
            egg.IsExhausted = true;
            for (int i = 1; i < count; i++) ((Minion)Add(own, "CS2_231", Zone.PLAY)).IsExhausted = true;
            var tiger = (Minion)Add(own.Opponent, "BE_999", Zone.PLAY);
            tiger[GameTag.ATK] = 4;
            tiger[GameTag.HEALTH] = 5;
            Require(egg.AttackDamage == 0 && egg.Health == 3 && own.BoardZone.Count == count,
                "Tiger fixture is missing its 0/3 Egg or friendly minions.");
            return game;
        }

        (Game Game, PlayerTask[] Tasks, int Seed) GumbelTigerFixture()
        {
            var game = TigerFixture(7);
            var own = game.CurrentPlayer;
            var fireball = Add(own, "CS2_029", Zone.HAND);
            var tiger = own.Opponent.BoardZone.Single();
            own.BaseMana = 4;
            var tasks = new[] { Pass(game), LegalTasks(game).Single(t => t.Source == fireball && t.ActionTarget == tiger) };
            var pass = BotAction.From(tasks[0]);
            bool HitsEgg(int seed, int world) => Lucky(GumbelFair(game, seed, world).Apply(pass));
            int seed = Enumerable.Range(1, 128).First(s => HitsEgg(s, 0) &&
                Enumerable.Range(0, 16).Count(w => HitsEgg(s, w)) == 2);
            return (game, tasks, seed);
        }

        (AutoStoneSeatPolicy Policy, AutoMatchTrace Trace) Policy(Game game, AutoSearchOptions config,
            BeamVerifyEvaluator model, List<int> worlds, int seed = 1, IReadOnlyDictionary<string, int> explicitDeck = null,
            double temperature = 0)
        {
            var trace = new AutoMatchTrace(seed, deck, deck, new BrainOptions(), false, false);
            trace.BeforeDecision(game);
            return (new AutoStoneSeatPolicy(model, seed, 1, deck, temperature, 0, config, trace, 0, 1, explicitOwnDeck: explicitDeck)
                { ObserveBeamWorld = worlds.Add }, trace);
        }

        (AutoSearchResult Result, List<int> Worlds, AutoTurnCandidate[] Candidates) Search(Game game, AutoSearchOptions config,
            BeamVerifyEvaluator model, PlayerTask[] tasks = null, int seed = 1, bool plausible = false,
            IReadOnlyDictionary<string, int> explicitDeck = null)
        {
            var worlds = new List<int>();
            var collected = new List<AutoTurnCandidate>();
            var (policy, _) = Policy(game, config, model, worlds, seed, explicitDeck);
            tasks ??= LegalTasks(game);
            var logits = tasks.Select(task => model.Prior(null, [], DescribeAutoAction(task, new Dictionary<int, int>()))).ToArray();
            var result = policy.ChooseBeamEvSearch(game, tasks, 0, logits, plausible, false, collected.Add, capturePath: true);
            return (result, worlds, collected.ToArray());
        }

        FairBotState Fair(Game game, int seed, int world, IReadOnlyDictionary<string, int> explicitDeck = null,
            bool gumbelWorld0 = false)
        {
            var (_, trace) = Policy(game, defaults, null, [], seed, explicitDeck);
            int worldSeed = gumbelWorld0 && world == 0 ? Salt(seed, 1, game.Turn) : Salt(seed, 1, game.Turn, world);
            return FairBotState.Create(game, 1, worldSeed, DeckStyle.Control,
                new FairOptions { TrackOwnDeck = true, Observations = trace.Ledger(1), RemoveOpponentSecrets = true,
                    MaterializeOwnDeckTriggers = true, ExplicitOwnDeck = explicitDeck, ShowOwnCarriedCards = true, ShowPublicCaptures = true });
        }

        FairBotState GumbelFair(Game game, int seed, int world, IReadOnlyDictionary<string, int> explicitDeck = null) =>
            Fair(game, seed, world, explicitDeck, gumbelWorld0: true);

        AutoSearchOptions GumbelValueConfig(string mode) =>
            gumbel with { EotEval = mode, QNorm = mode == "delta" ? "minmax" : "none", DeltaVBeta = 1 };

        (AutoSearchResult Result, List<int> Worlds) SearchGumbel(Game game, AutoSearchOptions config,
            BeamVerifyEvaluator model, PlayerTask[] tasks = null, int seed = 1, bool recordPolicy = false, double temperature = 0)
        {
            var worlds = new List<int>();
            var (policy, _) = Policy(game, config, model, worlds, seed, temperature: temperature);
            tasks ??= LegalTasks(game);
            var logits = tasks.Select(task => model.Prior(null, [], DescribeAutoAction(task, new Dictionary<int, int>()))).ToArray();
            return (policy.ChooseGumbelSearch(game, tasks, 0, logits, false, recordPolicy, capturePath: true), worlds);
        }

        static PlayerTask Pass(Game game) => LegalTasks(game).Single(t => t.PlayerTaskType == PlayerTaskType.END_TURN);
        static Minion Ready(Controller player)
        {
            var minion = (Minion)Add(player, "CS2_182", Zone.PLAY);
            minion.IsExhausted = false;
            return minion;
        }
        static bool Lucky(FairBotState state) => !Seat(state.FingerprintGame, 1).BoardZone.Any(m => m.Card.Id == "FP1_007");
        static bool HasBoard(AutoState state, string id) => state.Tokens.Any(t => t.CardId == id && t.Zone is 4 or 5);
        static bool Had(AutoEvent[] history, string id) => history.Any(e => e.IsOwn && e.SourceCardId == id);
        static bool Near(double actual, double expected) => Math.Abs(actual - expected) < 1e-7;
    }

    private sealed class BeamVerifyEvaluator : IAutoStoneEvaluator
    {
        public Func<AutoState, AutoEvent[], AutoAction, float> Prior { get; init; } = (_, _, _) => 0;
        public Func<AutoState, AutoEvent[], float> Value { get; init; } = (_, _) => 0;
        public List<int> ValueBatches { get; } = [];
        public List<AutoEvent[][]> PolicyBatches { get; } = [];
        public int DeltaBatches { get; private set; }

        public float[] EvaluateValues(AutoState[] states, AutoEvent[][] histories)
        {
            ValueBatches.Add(states.Length);
            return states.Select((state, i) => Value(state, histories[i])).ToArray();
        }

        public (float[], float[]) EvaluateDeltaValues(AutoState root, AutoEvent[] rootEvents,
            AutoState[] states, AutoEvent[][] histories)
        {
            DeltaBatches++;
            return (EvaluateValues(states, histories), new float[states.Length]);
        }

        public (float, float[]) EvaluateStep(AutoState state, AutoEvent[] history, AutoAction[] actions) =>
            (0, actions.Select(a => Prior(state, history, a)).ToArray());

        public (float, float[])[] EvaluateSteps(AutoState[] states, AutoEvent[][] histories, AutoAction[][] sets)
        {
            PolicyBatches.Add(histories);
            return sets.Select((actions, i) => EvaluateStep(states[i], histories[i], actions)).ToArray();
        }

        public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask) => throw new NotSupportedException();
    }
}
