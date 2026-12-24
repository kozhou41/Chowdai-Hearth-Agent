using System.Diagnostics;
using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Decisions;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static bool ResolveAdvisorCthun(Game game, int source, string ability, int target)
    {
        var owner = game.Player1;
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

    public static int AutoStoneAdvisorServe(string[] args)
    {
        Console.InputEncoding = Console.OutputEncoding = new System.Text.UTF8Encoding(false);
        var options = args.Select(a => a.Split('=', 2)).Where(p => p.Length == 2).ToDictionary(p => p[0], p => p[1]);
        string modelSpec = V7Required(options, "model");
        if (!modelSpec.StartsWith("gpu:127.0.0.1:", StringComparison.OrdinalIgnoreCase) ||
            !modelSpec.EndsWith("/0", StringComparison.Ordinal))
            throw new ArgumentException("Expected model=gpu:127.0.0.1:PORT/0.");
        using var model = new AutoStoneGpuClient(modelSpec);
        string label = options.GetValueOrDefault("label", "Stage5-R1");
        int lethalMs = V7Int(options, "lethal_ms", 15);
        int mullDraws = V7Int(options, "mull_draws", 16);
        options.TryAdd("search_mode", "gumbel");
        options.TryAdd("q_agg", "world2max");
        options.TryAdd("rollout_k", "16");
        options.TryAdd("gumbel_m", "8");
        options.TryAdd("lethal_k", "64");
        options.TryAdd("rollout_temp", "0.7");
        options.TryAdd("plan_reuse", "1");
        options.TryAdd("eot_eval", "delta");
        options.TryAdd("q_norm", "minmax");
        options.TryAdd("delta_v_beta", "0.0");
        var search = AutoSearch(options, duel: true);
        var meta = ExperimentMeta.Load("black-empire");
        var decks = LabReadDecks("all", meta, V7Path(options.GetValueOrDefault("decks", "standard-decks-top50.json")));
        if (decks.Length == 0) throw new InvalidDataException("AutoStone advisor requires a deck.");
        InstallPool(decks);
        var deckByName = decks.ToDictionary(d => d.Label, StringComparer.Ordinal);
        var brain = V7SearchBrain(options);
        var v63 = AutoV63Context.Create(search, brain);
        LiveTurnPlan plan = null;

        Write(new { status = "ready", model = label, backend = "autostone", eotEval = search.EotEval,
            rolloutK = search.RolloutK, supportsWinrate = true, decks = decks.Select(d => d.Label).ToArray() });
        string line;
        while ((line = Console.ReadLine()) != null)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            try { Write(Respond(JsonSerializer.Deserialize<AdvisorRequest>(line, AdvisorJsonOpts))); }
            catch (Exception ex)
            {
                plan = null;
                Write(new { ok = false, error = ex.Message });
            }
        }
        return 0;

        static void Write(object response)
        {
            Console.WriteLine(JsonSerializer.Serialize(response));
            Console.Out.Flush();
        }

        object Respond(AdvisorRequest req)
        {
            string type = req?.Type?.ToLowerInvariant();
            if (req == null || type == "ping") return new { ok = true, type = "pong" };
            bool choiceRequest = req.PendingChoice || type == "choose";
            if (plan != null && !KeepLivePlan(plan, req, type, choiceRequest))
                plan = null;
            var primary = !string.IsNullOrEmpty(req.DeckCode)
                ? ImportedDeck.Parse(req.DeckName ?? "Custom", req.DeckCode, meta)
                : deckByName.GetValueOrDefault(req.DeckName ?? "", decks[0]);
            if (type == "mulligan")
            {
                var offered = req.Offered.Select(c => new MulliganCard(c.EntityId, c.CardId, c.Cost)).ToArray();
                int mullSeed = unchecked(131 * offered.Length + (req.HasCoin ? 7 : 3));
                var keeps = model.ChooseMulligan(offered, req.HasCoin, primary.Main.Select(c => c.Id).ToArray(),
                    primary.Hero.Class, ParseCardClass(req.OpponentClass), mullSeed, drawsPerMask: mullDraws).ToHashSet();
                return new
                {
                    ok = true, type = "mulligan",
                    keep = req.Offered.Where(c => keeps.Contains(c.EntityId)).Select(c => new { c.EntityId, c.CardId, c.Cost }).ToArray(),
                    replace = req.Offered.Where(c => !keeps.Contains(c.EntityId)).Select(c => new { c.EntityId, c.CardId, c.Cost }).ToArray()
                };
            }

            var sw = Stopwatch.StartNew();
            var played = req.OppPlayed ?? [];
            var enemyClass = ParseCardClass(req.EnemyHero.Class);
            var opponent = decks.FirstOrDefault(d => d.Hero.Class == enemyClass) ?? decks[0];
            if (type == "choose")
                return AutoAdvisorChoose(req, meta, primary, opponent, brain, model.EvaluateValues, label, lethalMs, sw);

            var posterior = DeckInference.Posterior(enemyClass, played, brain.ExcludedDecks)
                .OrderByDescending(p => p.Value).Take(3)
                .Select(p => new { deck = p.Key.StartsWith("lab:") ? p.Key[4..] : p.Key, prob = Math.Round(p.Value, 3) })
                .ToArray();
            var warnings = new List<string>();
            var liveIds = new Dictionary<int, int>();
            bool valueOnly = type is "winrate" or "evaluate";
            bool ownTurn = !valueOnly || (req.IsOwnTurn ?? (((req.Turn & 1) == 1) == req.WeWentFirst));
            var game = BuildLiveSnapshot(req, meta, warnings, out var labels, liveIds, ownTurn);
            if (plan != null && !choiceRequest && (!ownTurn || warnings.Count > 0 || req.EnemySecretCount > 0 ||
                plan.Signature != LivePlanSignature(game)))
                plan = null;
            var own = game.Player1;
            int seed = unchecked(9173 * game.Turn + req.OwnHand.Length * 37 + 17);
            var trace = new AutoMatchTrace(seed, primary, opponent, brain, captureOpening: false, privileged: false);
            SeedAdvisorHistory(trace, own.PlayerId, req);
            trace.Log(own.PlayerId).MarkHistorySynchronized(game);
            trace.Log(3 - own.PlayerId).MarkHistorySynchronized(game);
            trace.BeforeDecision(game);
            var facts = trace.Facts(game, own);
            var deck = AutoAdvisorDeck(req);
            if (valueOnly)
            {
                if (plan != null && !choiceRequest && !BindLivePlan(plan, game, liveIds, out _)) plan = null;
                var log = trace.Log(own.PlayerId);
                var state = EncodeAutoState(game, own, facts, played,
                    req.Temporal12 is { Length: >= 12 } ? req.Temporal12 : trace.Temporal(game, own, facts, played),
                    log.TurnStep, out _, deck);
                double logit = model.EvaluateValues([state], [log.Recent()])[0];
                double prob = ScoreToProb(logit);
                return new { ok = true, type = "winrate", model = label, elapsedMs = sw.ElapsedMilliseconds,
                    winProb = prob, neuralWinProb = prob, logit, source = "autostone_value",
                    posterior, warnings = warnings.Distinct().ToArray() };
            }

            var tasks = AutoFilterActions(Legal(game, 0), facts, own.Choice != null);
            if (tasks.Length == 0) throw new InvalidOperationException("No legal AutoStone actions.");
            bool plausible = LethalBound.Plausible(facts);
            int chosen = lethalMs > 0 && plausible && tasks.Length > 1 ? V7Lethal(game, own.PlayerId, tasks, lethalMs) : -1;
            bool lethal = chosen >= 0;
            if (lethal) plan = null;
            if (plan != null && !choiceRequest && BindLivePlan(plan, game, liveIds, out var bound) &&
                ResolveLivePlanStep(plan.Actions[0], tasks, liveIds, bound) is { } reused)
            {
                var cached = plan;
                var cachedLabels = bound.Where(p => liveIds.ContainsValue(p.Value))
                    .ToDictionary(p => p.Key, p => labels[liveIds.First(id => id.Value == p.Value).Key]);
                var renderedPlan = DescribeLine(cached.NextRoot, cached.Actions, cachedLabels, bound, 12);
                var step = DescribeStep(game, reused, labels, liveIds);
                if (renderedPlan.Length == 0) renderedPlan = [step];
                else if (reused.Type != PlayerTaskType.ACTIVATE_OLD_GOD) renderedPlan[0] = step;
                plan = AdvanceLivePlan(cached.NextRoot, cached.Actions, bound, req.MatchId, req.Turn,
                    cached.Score, cached.RootValue, cached.WinProb);
                return new
                {
                    ok = true, type = "advise", lethal = false, rerankerChanged = false, drawFirstReordered = false,
                    model = label, elapsedMs = sw.ElapsedMilliseconds, nodes = 0, planReused = true,
                    line = renderedPlan,
                    candidates = new[] { new { step = renderedPlan[0], score = Math.Round(cached.Score, 4),
                        delta = 0d, winProb = Math.Round(cached.WinProb, 4), winrateDelta = 0d } },
                    winProb = cached.WinProb, neuralWinProb = ScoreToProb(cached.RootValue), neuralLogit = cached.RootValue,
                    posterior, warnings = warnings.Distinct().ToArray()
                };
            }
            plan = null;
            var policy = new AutoStoneSeatPolicy(model, seed, own.PlayerId, primary, 0, lethalMs, search, trace, 0,
                mullDraws, v63, deck?.ToDictionary(c => c.Id, c => c.Count, StringComparer.Ordinal), played,
                req.Temporal12 is { Length: >= 12 } ? req.Temporal12 : null);
            var (rootValue, logits) = policy.EvaluateRoot(game, own, facts, tasks, out var rootSample);
            double neuralWinProb = ScoreToProb(rootValue);
            AutoSearchResult result = null;
            double? legacyScore = null;
            if (chosen < 0 && tasks.Length > 1)
            {
                if (search.UseBeamEv)
                {
                    result = policy.ChooseBeamEvSearch(game, tasks, rootValue, logits, plausible, recordPolicy: false,
                        rootSample: rootSample, capturePath: true);
                    chosen = result.Chosen;
                    lethal = result.DeterministicWin;
                }
                else if (search.SearchMode == "gumbel")
                {
                    result = policy.ChooseGumbelSearch(game, tasks, rootValue, logits, plausible, recordPolicy: false,
                        rootSample: rootSample, capturePath: true);
                    chosen = result.Chosen;
                    lethal = chosen >= 0 && result.BestQ[chosen] >= 1e5;
                }
                else if (search.RolloutK > 1)
                    chosen = policy.ChooseSearch(game, tasks, logits, out lethal, rootValue, q => legacyScore = q);
            }
            if (chosen < 0) chosen = Enumerable.Range(0, tasks.Length).MaxBy(i => logits[i]);
            var rootAction = BotAction.From(tasks[chosen]);
            var firstStep = DescribeStep(game, rootAction, labels, liveIds);
            object[] rendered = [firstStep];
            if (rootAction.Type == PlayerTaskType.ACTIVATE_OLD_GOD)
                rendered = DescribeLine(game, [rootAction], labels, liveIds, 1);
            if (rendered.Length == 0) rendered = [firstStep];
            if (result?.Path is { Length: > 1 } path && rootAction.Equals(path[0]))
            {
                rendered = DescribeLine(result.PathRoot, path, labels, liveIds, 12);
                // Old God actions can fold the following ability/target choice into the first step.
                if (rendered.Length == 0) rendered = [firstStep];
                else if (rootAction.Type != PlayerTaskType.ACTIVATE_OLD_GOD) rendered[0] = firstStep;
            }
            double Score(int i) => result?.Visits[i] > 0 ? result.BestQ[i] :
                lethal ? 1_000_000 : legacyScore ?? rootValue;
            double top = Score(chosen);
            bool deltaMode = !search.UseBeamEv && search.EotEval == "delta";
            double winProb = lethal ? 1 : deltaMode ? neuralWinProb : ScoreToProb(top);
            if (search.PlanReuse && !lethal && !req.PendingChoice && own.Choice == null &&
                req.IsOwnTurn != false && req.MatchId > 0 && warnings.Count == 0 && req.EnemySecretCount == 0 &&
                result?.Path is { Length: > 1 } selected && rootAction.Equals(selected[0]))
                plan = AdvanceLivePlan(result.PathRoot, selected, liveIds, req.MatchId, req.Turn, top, rootValue, winProb);
            var ranked = Enumerable.Range(0, tasks.Length).Where(i => result?.Visits[i] > 0)
                .OrderByDescending(i => result.BestQ[i]).Take(3).DefaultIfEmpty(chosen);
            var candidates = ranked.Select(i =>
            {
                double score = Score(i);
                double prob = deltaMode ? ScoreToProb(rootValue + score - top) : ScoreToProb(score);
                return new { step = DescribeStep(game, BotAction.From(tasks[i]), labels, liveIds),
                    score = Math.Round(score, 4), delta = Math.Round(score - top, 4),
                    winProb = Math.Round(prob, 4), winrateDelta = Math.Round(prob - winProb, 4) };
            }).ToArray();
            return new
            {
                ok = true, type = "advise", lethal, rerankerChanged = false, drawFirstReordered = false,
                model = label, elapsedMs = sw.ElapsedMilliseconds, nodes = result?.Visits.Sum() ?? 0, planReused = false,
                line = rendered, candidates, winProb, neuralWinProb, neuralLogit = rootValue,
                posterior, warnings = warnings.Distinct().ToArray()
            };
        }
    }

    private sealed record LiveTurnPlan(FairBotState NextRoot, BotAction[] Actions, int MatchId, int Turn,
        string Signature, Dictionary<int, int> LiveIds, double Score, double RootValue, double WinProb,
        bool FoldedActivation);

    private static bool KeepLivePlan(LiveTurnPlan plan, AdvisorRequest req, string type, bool choiceRequest) =>
        req.MatchId == plan.MatchId && req.Turn == plan.Turn && req.IsOwnTurn != false && type != "mulligan"
        // The next plan state represents the end of the activation. Compare signatures when play resumes.
        && (!choiceRequest || plan.FoldedActivation);

    private static LiveTurnPlan AdvanceLivePlan(FairBotState root, BotAction[] actions, Dictionary<int, int> liveIds,
        int matchId, int turn, double score, double rootValue, double winProb)
    {
        if (root == null || actions.Length < 2 || actions[0].Type == PlayerTaskType.END_TURN) return null;
        bool activation = actions[0].Type == PlayerTaskType.ACTIVATE_OLD_GOD;
        int consumed = 1;
        var next = activation
            ? FoldOldGodActivation(root, actions, 0, liveIds, out consumed, out _, out _, out _)
            : TryV7Simulation(() => root.Apply(actions[0]));
        if (next == null || consumed >= actions.Length || actions[consumed].Type == PlayerTaskType.CHOOSE ||
            next.IsTerminal || next.Facts.CurrentPlayerId != 1 ||
            next.FingerprintGame.Turn != turn || next.HasPendingChoice)
            return null;
        return new LiveTurnPlan(next, actions[consumed..], matchId, turn, LivePlanSignature(next.FingerprintGame),
            liveIds, score, rootValue, winProb, activation);
    }

    private static BotAction ResolveLivePlanStep(BotAction queued, PlayerTask[] legal,
        Dictionary<int, int> currentIds, Dictionary<int, int> bound)
    {
        if (queued.Type == PlayerTaskType.CHOOSE) return null;
        var simByLive = currentIds.Where(p => p.Value > 0).ToDictionary(p => p.Value, p => p.Key);
        int Resolve(int id) => id == 0 ? 0 : simByLive.GetValueOrDefault(bound.GetValueOrDefault(id), -1);
        int source = Resolve(queued.Source), target = Resolve(queued.Target);
        if (source < 0 || target < 0) return null;
        var matches = legal.Select(BotAction.From).Where(a => a.Type == queued.Type && a.Source == source &&
            a.Target == target && a.ChooseOne == queued.ChooseOne && a.Position == queued.Position).Take(2).ToArray();
        return matches.Length == 1 ? matches[0] : null;
    }

    private static bool BindLivePlan(LiveTurnPlan plan, Game current, Dictionary<int, int> liveIds,
        out Dictionary<int, int> bound)
    {
        bound = new Dictionary<int, int>(plan.LiveIds);
        var used = bound.Values.Where(id => id > 0).ToHashSet();
        var expected = LivePlanZones(plan.NextRoot.FingerprintGame);
        var actual = LivePlanZones(current);
        for (int zone = 0; zone < expected.Length; zone++)
        {
            var remaining = actual[zone].Select((entity, slot) => (entity, slot, id: liveIds.GetValueOrDefault(entity.Id))).ToList();
            if (remaining.Any(e => e.id <= 0) || remaining.Select(e => e.id).Distinct().Count() != remaining.Count)
                return false;
            foreach (var (entity, slot) in expected[zone].Select((entity, slot) => (entity, slot))
                .OrderByDescending(item => plan.LiveIds.GetValueOrDefault(item.entity.Id) > 0))
            {
                int known = plan.LiveIds.GetValueOrDefault(entity.Id);
                string key = LivePlanEntityKey(entity);
                var matches = remaining.Where(e => LivePlanEntityKey(e.entity) == key &&
                    (zone == 0 || e.slot == slot) && (known > 0 ? e.id == known : !used.Contains(e.id)))
                    .Take(2).ToArray();
                if (matches.Length != 1) return false;
                bound[entity.Id] = matches[0].id;
                used.Add(matches[0].id);
                remaining.Remove(matches[0]);
            }
            if (remaining.Count > 0) return false;
        }
        return true;
    }

    private static IPlayable[][] LivePlanZones(Game game) =>
        [game.Player1.HandZone.ToArray(), game.Player1.BoardZone.Cast<IPlayable>().ToArray(),
            game.Player2.BoardZone.Cast<IPlayable>().ToArray(),
            [game.Player1.Hero, game.Player1.Hero.HeroPower, game.Player2.Hero]];

    private static string LivePlanEntityKey(IPlayable entity)
    {
        // The Hammer's displayed entity reference is snapshot-local. Its spell dbfId is keyed below.
        int scriptData1 = (entity is Weapon && entity.Card.Id == "BE_055t") || entity.Card.Id == "MEND_046t"
            ? 0 : entity[GameTag.TAG_SCRIPT_DATA_NUM_1];
        string storedSpell = entity.Card.Id == "MEND_046t"
            ? SabberStoneCore.Actions.PayloadRules.Entries(entity, 1).FirstOrDefault()?.Card?.Id ?? "" : "";
        // Live N'Zoth mirrors the first activation in script data 2; the engine tracks it separately.
        int scriptData2 = entity is Minion && entity.Card.Id == "BE_017" ? 0 : entity[GameTag.TAG_SCRIPT_DATA_NUM_2];
        string common = string.Join(",", entity.Card.Id, entity.Cost, scriptData1, scriptData2,
            PlayLockRules.BlocksPlay(entity), entity[GameTag.PREPARE], entity[GameTag.PREPARING],
            entity[GameTag.PREPARED], entity.Card[GameTag.TRADEABLE], entity[GameTag.CANT_ATTACK]);
        if (entity.Card.Id == "MEND_046t") common = string.Join(",", common, storedSpell);
        if (entity is Minion m)
        {
            var attachments = (m.AppliedEnchantments?.AsEnumerable() ?? Enumerable.Empty<Enchantment>())
                .Where(e => IsBehavioralEnchantment(e.Card)).Select(e => e.Card.Id).Order(StringComparer.Ordinal);
            var usedAbilities = OldGodRules.HasAbilities(m) ? OldGodRules.UsedAbilities(m) : 0;
            common = string.Join(",", common, usedAbilities, m.AttackableByRush, string.Join(":", attachments));
        }
        if (entity is Character c)
        {
            // An Old God with unused abilities is gated by its activation count, not EXHAUSTED.
            bool exhausted = c.IsExhausted && (c is not Minion god || !OldGodRules.BlocksAttack(god));
            // Live counts the free activation as an attack, even after the attack limit is reached.
            int attacks = c is Minion oldGod && OldGodRules.HasAbilities(oldGod)
                ? Math.Min(c.NumAttacksThisTurn, CombatRules.AttackLimit(c)) : c.NumAttacksThisTurn;
            return string.Join(",", common, c.AttackDamage, c.Health, c.Damage, exhausted, attacks,
                c.HasTaunt, c.HasDivineShield, c.IsFrozen, c.HasStealth, c.IsImmune, c.IsSilenced,
                c[GameTag.DORMANT], c[GameTag.REBORN], c[GameTag.RUSH], c[GameTag.CHARGE], c[GameTag.WINDFURY],
                c[GameTag.CANT_BE_TARGETED_BY_SPELLS], c[GameTag.CANT_BE_TARGETED_BY_HERO_POWERS],
                c[GameTag.LIFESTEAL], c[GameTag.POISONOUS], c[GameTag.SPELLPOWER],
                c[GameTag.DURABILITY], c[GameTag.LOCATION_ACTION_COOLDOWN]);
        }
        if (entity is Weapon w)
            return string.Join(",", common, w.AttackDamage, w.Durability, w.Damage,
                SabberStoneCore.Actions.PayloadRules.WeaponSpellDbfId(w));
        return entity is HeroPower power ? string.Join(",", common, power.IsExhausted) : common;
    }

    private static string LivePlanSignature(Game game)
    {
        var own = game.Player1;
        var enemy = game.Player2;
        var zones = LivePlanZones(game);
        var fields = zones.Select((zone, i) => string.Join(";", i == 0
            ? zone.Select(LivePlanEntityKey).Order(StringComparer.Ordinal)
            : zone.Select(LivePlanEntityKey)));
        return string.Join("|", game.Turn, game.CurrentPlayer.PlayerId, own.Choice != null,
            own.RemainingMana, own.BaseMana, own.OverloadOwed, own.OverloadLocked, own.NumCardsPlayedThisTurn,
            own.Hero.Armor, enemy.Hero.Armor, own.HeroPowerDisabled, own.DeckZone.Count, enemy.DeckZone.Count,
            enemy.HandZone.Count, own[GameTag.FATIGUE], enemy[GameTag.FATIGUE], own[GameTag.CORPSES],
            own.Hero.Weapon == null ? "" : LivePlanEntityKey(own.Hero.Weapon),
            enemy.Hero.Weapon == null ? "" : LivePlanEntityKey(enemy.Hero.Weapon),
            string.Join(";", own.HeroPowers.Select(LivePlanEntityKey)),
            string.Join(";", own.SecretZone.Select(SecretKey)), string.Join(";", enemy.SecretZone.Select(SecretKey)),
            string.Join("|", fields));

        static string SecretKey(IPlayable c) =>
            string.Join(",", c.Card.Id, c[GameTag.QUEST_PROGRESS], c[GameTag.QUEST_PROGRESS_TOTAL]);
    }

    private static void SeedAdvisorHistory(AutoMatchTrace trace, int ownPlayerId, AdvisorRequest req,
        int? currentTurn = null)
    {
        if (req.HistoryEvents == null) return;
        int turn = currentTurn ?? Math.Max(1, req.Turn);
        var ownLog = trace.Log(ownPlayerId);
        ownLog.SeedHistory(req.HistoryEvents.Select(ev => ev == null ? null : new AutoEvent(
            ev.Turn, ev.TurnStep, ev.EventType, ev.IsOwn, ev.SourceCardId, ev.TargetCardId, ev.TargetSide, ev.Delta6)), turn);
        var otherLog = trace.Log(3 - ownPlayerId);
        otherLog.SeedHistory(ownLog.FromOtherSeat(), turn);
    }

    private static CountAtom[] AutoAdvisorDeck(AdvisorRequest req) => req?.OwnDeckRemaining == null ? null :
        AutoCounts(req.OwnDeckRemaining.Select(id => id?.Trim()));

    private static object AutoAdvisorChoose(AdvisorRequest req, ExperimentMeta meta, ImportedDeck primary,
        ImportedDeck opponent, BrainOptions brain, Func<AutoState[], AutoEvent[][], float[]> evaluateValues,
        string label, int lethalMs, Stopwatch sw)
    {
        var options = req.ChoiceOptions ?? [];
        if (options.Length == 0) return new { ok = true, type = "choose", options = Array.Empty<object>() };
        bool darkGift = string.Equals(req.ChoiceSource, "EDR_102t", StringComparison.OrdinalIgnoreCase);
        bool archaedas = string.Equals(req.ChoiceSource, "BE_055", StringComparison.OrdinalIgnoreCase);
        bool isTargetChoice = string.Equals(req.ChoiceType, "TARGET", StringComparison.OrdinalIgnoreCase);
        bool assemble = !isTargetChoice && options.Length > 1 && req.AssembleTarget != null &&
            string.Equals(req.ChoiceLayout, "ASSEMBLE", StringComparison.OrdinalIgnoreCase);
        bool bashana = !isTargetChoice && options.Length > 1 &&
            string.Equals(req.ChoiceSource, "MEND_046", StringComparison.OrdinalIgnoreCase);
        bool composedChoice = assemble || bashana;
        var warnings = new List<string>();
        bool isRewind = !isTargetChoice && options.Length >= 2 &&
            options.Any(o => o.CardId == "TIME_000ta") && options.Any(o => o.CardId == "TIME_000tb");
        var played = req.OppPlayed ?? [];
        var lethal = new bool[options.Length];
        var playable = new bool[options.Length];
        var samples = new List<(AutoState State, AutoEvent[] History, float? Terminal)>();

        int AddSample(Game game, AdvisorRequest snapshot, bool checkLethal, int option, out bool canWin)
        {
            var own = game.Player1;
            int seed = unchecked(9173 * game.Turn + own.HandZone.Count * 37 + option * 13 + 17);
            var trace = new AutoMatchTrace(seed, primary, opponent, brain, false, false);
            SeedAdvisorHistory(trace, own.PlayerId, isRewind ? snapshot : req, game.Turn);
            trace.Log(own.PlayerId).MarkHistorySynchronized(game);
            trace.Log(3 - own.PlayerId).MarkHistorySynchronized(game);
            trace.BeforeDecision(game);
            var facts = trace.Facts(game, own);
            canWin = own.PlayState == PlayState.WON;
            if (checkLethal && !canWin && game.State != State.COMPLETE && lethalMs > 0 && LethalBound.Plausible(facts))
            {
                var tasks = AutoFilterActions(Legal(game, 0), facts, own.Choice != null);
                canWin = tasks.Length > 0 && V7Lethal(game, own.PlayerId, tasks, lethalMs) >= 0;
            }
            var log = trace.Log(own.PlayerId);
            var state = EncodeAutoState(game, own, facts, played, trace.Temporal(game, own, facts, played),
                log.TurnStep, out _, AutoAdvisorDeck(snapshot));
            float? terminal = game.State == State.COMPLETE ? own.PlayState switch
            {
                PlayState.WON => 12,
                PlayState.LOST => -12,
                _ => 0
            } : null;
            samples.Add((state, log.Recent(), terminal));
            return samples.Count - 1;
        }

        float[] Evaluate()
        {
            if (samples.Count == 0) return [];
            float[] values;
            try
            {
                values = evaluateValues(samples.Select(x => x.State).ToArray(), samples.Select(x => x.History).ToArray());
                if (values == null || values.Length != samples.Count) values = new float[samples.Count];
            }
            catch (Exception ex) when (ex is not OutOfMemoryException) { values = new float[samples.Count]; }
            for (int i = 0; i < values.Length; i++)
                values[i] = samples[i].Terminal ?? (float.IsFinite(values[i]) ? values[i] : 0);
            samples.Clear();
            return values;
        }

        int Fallback(int i)
        {
            lethal[i] = false;
            try
            {
                return AddSample(BuildLiveSnapshot(req, meta, [], out _), req, false, i, out _);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException) { return -1; }
        }

        var slots = Enumerable.Repeat(-1, options.Length).ToArray();
        float[] OptionValues()
        {
            var values = Evaluate();
            return slots.Select(slot => slot < 0 ? 0f : values[slot]).ToArray();
        }

        double[] scores = new double[options.Length];

        if (isTargetChoice)
        {
            for (int i = 0; i < options.Length; i++)
            {
                try
                {
                    var ids = new Dictionary<int, int>();
                    var game = BuildLiveSnapshot(req, meta, [], out _, ids);
                    if (TrySimulateTargetChoice(game, ids, options[i].EntityId, req.ChoiceSource, req.ChoiceEffect))
                    {
                        slots[i] = AddSample(game, req, true, i, out lethal[i]);
                        continue;
                    }
                }
                catch (Exception ex) when (ex is not OutOfMemoryException) { }
                slots[i] = Fallback(i);
            }
            scores = Array.ConvertAll(OptionValues(), v => (double)v);
        }

        if (!isTargetChoice && options.Length > 1 && archaedas)
        {
            var trials = new List<(int Option, int Plain, int Spell)>();
            for (int i = 0; i < options.Length; i++)
            {
                var opt = options[i];
                var card = TryCard(opt.CardId);
                if (card == null) { scores[i] = -12; continue; }
                try
                {
                    var current = BuildArchaedasCurrent(req, opt, meta, card, requirePlayable: false);
                    if (current != null) slots[i] = AddSample(current, req, true, i, out lethal[i]);
                }
                catch (Exception ex) when (ex is not OutOfMemoryException) { }
                if (slots[i] < 0) slots[i] = Fallback(i);
                for (int probe = 0; probe < 6; probe++)
                {
                    try
                    {
                        var (plain, spell, _) = BuildArchaedasProbe(req, meta, card, probe);
                        if (RunArchaedasProbe(plain, req, opt.CardId, probe) && RunArchaedasProbe(spell, req, opt.CardId, probe))
                            trials.Add((i, AddSample(plain, null, false, i, out _), AddSample(spell, null, false, i, out _)));
                    }
                    catch (Exception ex) when (ex is not OutOfMemoryException) { continue; }
                }
            }
            var values = Evaluate();
            for (int i = 0; i < scores.Length; i++)
            {
                var opt = options[i];
                if (slots[i] < 0 || req.OwnHero == null) continue;
                double delta = trials.Where(t => t.Option == i).Select(t => (double)values[t.Spell] - values[t.Plain]).DefaultIfEmpty().Average();
                int mana = req.OwnHero.BaseMana - req.OwnHero.UsedMana + req.OwnHero.TempMana;
                bool canAttack = mana >= opt.Cost && !req.OwnHero.Exhausted && !req.OwnHero.Frozen;
                double costPenalty = 1.8 * opt.Cost + 2.0 * Math.Max(0, opt.Cost - (req.OwnHero.BaseMana + 1));
                scores[i] = values[slots[i]] + 2.35 * delta - costPenalty / 100.0
                    + (canAttack ? 0.02 : 0);
            }
        }
        else if (!isTargetChoice && options.Length > 1 && options.All(o => CthunRules.IsAbility(o.CardId)))
        {
            const int worlds = 8;
            Game baseGame;
            try
            {
                baseGame = BuildLiveSnapshot(req, meta, [], out _);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException) { baseGame = null; }
            int seed = unchecked(9173 * (baseGame?.Turn ?? 0) + (req.OwnHand?.Length ?? 0) * 37 + 17);
            var worldGroups = options.Select(_ => new List<(int Start, int Count)>()).ToArray();
            for (int i = 0; i < options.Length; i++)
            {
                string cardId = options[i].CardId == "BE_013t6" ? "BE_013t3" : options[i].CardId;
                bool random = cardId is "BE_013t1" or "BE_013t2";
                if (random)
                {
                    lethal[i] = true;
                    for (int w = 0; w < worlds; w++)
                        lethal[i] &= QueueAbility(i, randomSeed: unchecked(seed + i * 977 + w * 131));
                }
                else
                {
                    try
                    {
                        var targets = cardId == "BE_013t3" ? CthunRules.LiveGlareTargets(baseGame, baseGame.Player1) : [];
                        if (targets.Length == 0) lethal[i] = QueueAbility(i);
                        else foreach (var target in targets)
                            lethal[i] |= QueueAbility(i, target.Id);
                    }
                    catch (Exception ex) when (ex is not OutOfMemoryException) { lethal[i] = false; }
                }
            }

            var values = Evaluate();
            for (int i = 0; i < scores.Length; i++)
            {
                // Optimize within each world before averaging over random outcomes.
                var best = worldGroups[i].Select(g => (double)values.Skip(g.Start).Take(g.Count).Max());
                scores[i] = worldGroups[i].Count == 0 ? 0 :
                    options[i].CardId is "BE_013t1" or "BE_013t2" ? best.Average() : best.Max();
            }

            bool QueueAbility(int option, int targetId = 0, int? randomSeed = null)
            {
                if (baseGame == null) return false;
                try
                {
                    var clone = baseGame.CloneExact(history: false);
                    if (randomSeed is int worldSeed) clone.SetRandomSeed(worldSeed);
                    var target = targetId == 0 ? null : clone.IdEntityDic[targetId];
                    if (!CthunRules.TrySimulateLiveAbility(clone, clone.Player1, options[option].CardId, target))
                        return false;
                    int groupStart = samples.Count;
                    AddSample(clone, req, true, option, out bool canWin);
                    if (!canWin) canWin = Expand(clone, 1);
                    worldGroups[option].Add((groupStart, samples.Count - groupStart));
                    return canWin;

                    bool Expand(Game parent, int depth)
                    {
                        bool won = false;
                        if (parent.State != State.RUNNING) return false;
                        try
                        {
                            var player = parent.Player1;
                            foreach (var body in player.BoardZone.Where(m => m.Card.Id == "BE_013" && OldGodRules.CanActivate(player, m)))
                            {
                                var catalog = OldGodRules.Catalog(body.Card.Id);
                                for (int idx = 0; idx < catalog.Length; idx++)
                                {
                                    if ((OldGodRules.UsedAbilities(body) & (1 << idx)) != 0) continue;
                                    string ability = catalog[idx];
                                    var targets = ability is "BE_013t6" or "BE_013t3"
                                        ? CthunRules.LiveGlareTargets(parent, player) : [];
                                    foreach (int id in targets.Select(t => t.Id).DefaultIfEmpty())
                                    {
                                        try
                                        {
                                            int paired = unchecked((randomSeed ?? seed) ^ 0x517cc1b7 ^ (idx * 131));
                                            var follow = Run(paired);
                                            if (follow == null) continue;
                                            AddSample(follow, req, true, option, out bool win);
                                            if (win && randomSeed == null && ability == "BE_013t1" &&
                                                player.Opponent.BoardZone.Any(m => !m.IsDead && !m.Untouchable))
                                            {
                                                for (int s = 1; s <= 4 && win; s++)
                                                {
                                                    var probe = Run(s);
                                                    win = probe != null && (probe.Player1.PlayState == PlayState.WON ||
                                                        (probe.State == State.RUNNING && lethalMs > 0 &&
                                                         V7Lethal(probe, 1, Legal(probe, 0).ToArray(), lethalMs) >= 0));
                                                }
                                            }
                                            if (!win && depth == 1 && follow.State == State.RUNNING &&
                                                CthunRules.Progress(follow.Player1) == 15)
                                                win = Expand(follow, 2);
                                            won |= win;

                                            Game Run(int roll)
                                            {
                                                var copy = parent.CloneExact(history: false);
                                                if (ability is "BE_013t1" or "BE_013t2") copy.SetRandomSeed(roll);
                                                return ResolveAdvisorCthun(copy, body.Id, ability, id) ? copy : null;
                                            }
                                        }
                                        catch (Exception ex) when (ex is not OutOfMemoryException) { }
                                    }
                                }
                            }
                        }
                        catch (Exception ex) when (ex is not OutOfMemoryException) { }
                        return won;
                    }
                }
                catch (Exception ex) when (ex is not OutOfMemoryException) { return false; }
            }
        }
        else if (isRewind)
        {
            int keep = Array.FindIndex(options, o => o.CardId == "TIME_000ta");
            int reroll = Array.FindIndex(options, o => o.CardId == "TIME_000tb");
            try
            {
                var now = BuildLiveSnapshot(req, meta, [], out _);
                slots[keep] = AddSample(now, req, true, keep, out lethal[keep]);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException) { slots[keep] = Fallback(keep); }

            const int rewindWorlds = 8;
            var rolls = new List<int>(rewindWorlds);
            bool allWins = true;
            var ctx = req.RewindContext;
            if (ctx?.Before != null)
            {
                try
                {
                    var ids = new Dictionary<int, int>();
                    var before = BuildLiveSnapshot(ctx.Before, meta, [], out _, ids);
                    int seed = unchecked(before.Turn * 9173 + before.Player1.HandZone.Count * 37);
                    int ResolveSimId(int liveId)
                    {
                        if (liveId == 0) return 0;
                        foreach (var pair in ids)
                            if (pair.Value == liveId) return pair.Key;
                        if (ctx.Before.OwnHero?.EntityId == liveId) return before.Player1.Hero.Id;
                        if (ctx.Before.EnemyHero?.EntityId == liveId) return before.Player2.Hero.Id;
                        if (ctx.Before.OwnHero?.HeroPowerEntityId == liveId)
                            return before.Player1.Hero.HeroPower?.Id ?? 0;
                        return 0;
                    }
                    int source = ResolveSimId(ctx.SourceEntityId);
                    int target = ResolveSimId(ctx.TargetEntityId);
                    for (int w = 0; w < rewindWorlds; w++)
                    {
                        if (ctx.TargetEntityId != 0 && target == 0) break;
                        try
                        {
                            // Simulation clones disable nested Rewind offers.
                            var clone = before.CloneForSimulation(unchecked(seed + w * 131 + 17));
                            var task = clone.Player1.Options()
                                .Where(t => target == 0 || t.Target?.Id == target)
                                .Where(t => ctx.ActionType == "HERO_POWER"
                                    ? t.PlayerTaskType == PlayerTaskType.HERO_POWER
                                    : t.PlayerTaskType == PlayerTaskType.PLAY_CARD &&
                                      (source == 0 ? t.Source?.Card?.Id == ctx.SourceCardId : t.Source?.Id == source))
                                .OrderByDescending(t => ctx.Position >= 0 && t is PlayCardTask p && p.ZonePosition == ctx.Position)
                                .FirstOrDefault();
                            if (task == null) continue;
                            clone.Process(task);
                            if (clone.Player1.Choice != null) continue;
                            rolls.Add(AddSample(clone, ctx.Before, true, reroll, out bool win));
                            allWins &= win;
                        }
                        catch (Exception ex) when (ex is not OutOfMemoryException) { }
                    }
                }
                catch (Exception ex) when (ex is not OutOfMemoryException) { }
            }
            var values = Evaluate();
            scores[keep] = slots[keep] < 0 ? 0 : values[slots[keep]];
            scores[reroll] = rolls.Count == 0 ? scores[keep] - 0.1 : rolls.Average(i => (double)values[i]) - 0.005;
            lethal[reroll] = rolls.Count > 0 && allWins;
        }
        else if (!isTargetChoice && options.Length > 1)
        {
            var results = new LiveHandCardDto[options.Length];
            for (int i = 0; i < options.Length; i++)
            {
                try
                {
                    var result = results[i] = assemble ? BuildAssembleChoiceCard(req.AssembleTarget, options[i]) :
                        bashana ? BuildBashanaChoiceCard(options[i]) : options[i];
                    var snapshot = BuildPostChoiceRequest(req, result, isDarkGiftDiscover: !composedChoice && darkGift,
                        assembleTargetEntityId: assemble ? req.AssembleTarget.EntityId : null);
                    var ids = new Dictionary<int, int>();
                    var game = BuildLiveSnapshot(snapshot, meta, composedChoice ? warnings : [], out _, ids);
                    playable[i] = game.Player1.Options().Any(t => t.PlayerTaskType == PlayerTaskType.PLAY_CARD &&
                        t.Source != null && ids.TryGetValue(t.Source.Id, out int liveId) && liveId == result.EntityId);
                    slots[i] = AddSample(game, snapshot, true, i, out lethal[i]);
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    if (composedChoice) warnings.Add($"Choice {options[i].EntityId}: {ex.Message}");
                    playable[i] = false;
                    slots[i] = Fallback(i);
                }
            }
            var values = OptionValues();
            bool allTied = values.Max() - values.Min() < 0.05;
            bool alwaysProbe = darkGift || composedChoice;
            if (allTied || alwaysProbe || playable.Any(p => !p))
            {
                var probes = new List<(int Option, int Sample)>();
                for (int i = 0; i < options.Length; i++)
                {
                    if (results[i] == null || (!allTied && !alwaysProbe && playable[i])) continue;
                    try
                    {
                        var snapshot = BuildChoiceProbeRequest(req, results[i], darkGiftAlreadyApplied: assemble);
                        var game = BuildLiveSnapshot(snapshot, meta, composedChoice ? warnings : [], out _);
                        int sourceId = game.Player1.HandZone.FirstOrDefault()?.Id ?? 0;
                        var plays = game.Player1.Options().Where(t => t.PlayerTaskType == PlayerTaskType.PLAY_CARD &&
                            t.Source?.Id == sourceId).Select(BotAction.From).ToArray();
                        foreach (var play in plays)
                        {
                            try
                            {
                                var after = TryV7Simulation<Game>(() =>
                                {
                                    var clone = game.CloneExact(history: false);
                                    var task = play.Resolve(clone.Player1.Options());
                                    return task != null && clone.Process(task) ? clone : null;
                                });
                                if (after != null) probes.Add((i, AddSample(after, snapshot, false, i, out _)));
                            }
                            catch (Exception ex) when (ex is not OutOfMemoryException)
                            {
                                if (composedChoice) warnings.Add($"Choice {options[i].EntityId} play probe: {ex.Message}");
                            }
                        }
                        if (!probes.Any(p => p.Option == i)) probes.Add((i, AddSample(game, snapshot, false, i, out _)));
                    }
                    catch (Exception ex) when (ex is not OutOfMemoryException)
                    {
                        if (composedChoice) warnings.Add($"Choice {options[i].EntityId} probe: {ex.Message}");
                    }
                }
                var probeValues = Evaluate();
                for (int i = 0; i < options.Length; i++)
                {
                    double bonus = probes.Where(p => p.Option == i).Select(p => (double)probeValues[p.Sample])
                        .DefaultIfEmpty(values[i]).Max();
                    if (darkGift && string.Equals(options[i].DarkGiftCardId, "EDR_100t8", StringComparison.OrdinalIgnoreCase))
                        bonus -= 0.055;
                    scores[i] = allTied ? bonus : alwaysProbe || !playable[i] ? 0.35 * values[i] + 0.65 * bonus : values[i];
                }
            }
            else scores = Array.ConvertAll(values, v => (double)v);
        }

        var ordered = Enumerable.Range(0, options.Length).OrderByDescending(i => lethal[i]).ThenByDescending(i => scores[i]).ToArray();
        double top = scores[ordered[0]];
        double Prob(int i) => lethal[i] ? 1 : ScoreToProb(scores[i]);
        double topProb = Prob(ordered[0]);
        return new
        {
            ok = true, type = "choose", model = label, source = req.ChoiceSource ?? "", elapsedMs = sw.ElapsedMilliseconds,
            warnings = warnings.Distinct().ToArray(),
            winProb = Math.Round(topProb, 4),
            options = ordered.Select((i, rank) => new
            {
                entityId = options[i].EntityId, cardId = options[i].CardId, cost = options[i].Cost,
                score = Math.Round(scores[i], 4), delta = Math.Round(scores[i] - top, 4),
                winProb = Math.Round(Prob(i), 4), winrateDelta = Math.Round(Prob(i) - topProb, 4),
                lethal = lethal[i], recommended = rank == 0
            }).ToArray()
        };
    }

    private static LiveHandCardDto BuildAssembleChoiceCard(LiveHandCardDto target, LiveHandCardDto option)
    {
        var donor = TryCard(option.CardId);
        if (donor == null || donor.AssetId <= 0)
            throw new ArgumentException($"Unknown Assemble donor {option.CardId}.");
        int slot = option.AssembleSlot?.Trim().ToLowerInvariant() switch
        {
            "first" => 1,
            "second" => 2,
            _ => throw new ArgumentException($"Invalid Assemble slot '{option.AssembleSlot}'.")
        };
        var result = target.Copy();
        result.EntityId = option.EntityId;
        // The retail parser omits CardType on the Assemble target.
        result.CardType = "MINION";
        result.AssembleFirstHalfDbfId = slot == 1 ? donor.AssetId : 0;
        result.AssembleSecondHalfDbfId = slot == 2 ? donor.AssetId : 0;
        return result;
    }

    private static LiveHandCardDto BuildBashanaChoiceCard(LiveHandCardDto option)
    {
        if (TryCard(option.CardId) is not { Implemented: true, Type: CardType.SPELL } spell)
            throw new ArgumentException($"Unknown Bashana spell {option.CardId}.");
        return new LiveHandCardDto
        {
            EntityId = option.EntityId, CardId = "MEND_046t", CardType = "MINION",
            Cost = 1, Attack = 2, Health = 2, StoredSpellCardId = spell.Id
        };
    }
}
