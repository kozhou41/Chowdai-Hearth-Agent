using System.Diagnostics;
using System.IO.Compression;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Nodes;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private sealed record MultiWorldCase(string CaseId, int Seed, int Seat, int Step);
    private sealed record MultiWorldRoot(Game Game, AutoMatchTrace Trace);
    private sealed record MultiWorldEndpoint(Game Game, AutoMatchTrace Trace, string Hash, int Step,
        Game BeforeEnd, OwnDeckLedger BeforeDeck, AutoEventLog BeforeOwnLog, AutoEventLog BeforeOppLog);
    private sealed record MultiWorldOutcome(double? OwnWin, int? Winner, int? Turns, int? Steps,
        string OppHiddenHash, string OwnDeckHash, string OwnDeckMultisetHash, string Error)
    {
        [JsonIgnore] public AutoState HindsightState2 { get; init; }
        [JsonIgnore] public AutoEvent[] HindsightEvents2 { get; init; }
        [JsonIgnore] public AutoState HindsightState3 { get; init; }
        [JsonIgnore] public AutoEvent[] HindsightEvents3 { get; init; }
    }
    private sealed record MultiWorldReplicate(int W, int WorldSeed, string ContPolicy, bool ExecSwapped,
        double? OwnWinA, double? OwnWinB, int? WinnerA, int? WinnerB, int? TurnsA, int? TurnsB,
        int? StepsA, int? StepsB, string OppHiddenHashA, string OppHiddenHashB,
        string OwnDeckHashA, string OwnDeckHashB, string OwnDeckMultisetHashA, string OwnDeckMultisetHashB,
        string ErrorA, string ErrorB, bool AaMismatch)
    {
        [JsonIgnore] public MultiWorldOutcome OutcomeA { get; init; }
        [JsonIgnore] public MultiWorldOutcome OutcomeB { get; init; }
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public double? HindsightV2A { get; init; }
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public double? HindsightV2B { get; init; }
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public double? HindsightV3A { get; init; }
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public double? HindsightV3B { get; init; }
    }

    private static string MultiWorldHash(object value) =>
        Convert.ToHexStringLower(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(value)).AsSpan(0, 16));

    // Reuse the engine's masking cleanup, not its projected game or history.
    private static readonly MethodInfo MultiWorldMask = typeof(FairBotState).GetMethod("Mask",
        BindingFlags.Static | BindingFlags.NonPublic);

    private static Game MultiWorldRedeterminize(Game source, ImportedDeck opponent, int seat, int worldSeed, string prior)
    {
        var sourceEnemy = Seat(source, 3 - seat);
        var publicOppHand = PublicHandKnowledge.Read(source, sourceEnemy,
            source.HistoryFacts.ProjectForFairView(source, seat), captures: true);
        // The opening Coin is public by the initial deal rule, even without a reveal packet.
        foreach (var card in sourceEnemy.HandZone)
            if (card[GameTag.CREATOR] == sourceEnemy.PlayerId && card.Card.Id == "GAME_005")
                publicOppHand.TryAdd(card.Id, new PublicHandKnowledge.Card { Id = "GAME_005" });

        var game = source.CloneExact(history: true);
        if (game.HistoryFacts.IsProjected)
            throw new InvalidOperationException("Multiworld continuation requires exact history.");
        var own = Seat(game, seat);
        var enemy = Seat(game, 3 - seat);
        var ownRandom = new Random(Salt(worldSeed, seat, 1));
        var ordered = own.DeckZone.OrderBy(c => c.Card.Id, StringComparer.Ordinal).ThenBy(c => c.Id).ToArray();
        for (int i = ordered.Length - 1; i > 0; i--)
        {
            int j = ownRandom.Next(i + 1);
            (ordered[i], ordered[j]) = (ordered[j], ordered[i]);
        }
        own.DeckZone.SetSimulationOrder(ordered);

        var offered = new HashSet<int>();
        foreach (var player in new[] { own, enemy })
            for (var choice = player.Choice; choice != null; choice = choice.NextChoice)
                offered.UnionWith(choice.Choices);
        var slots = enemy.DeckZone.Concat(enemy.HandZone.Where(c => !publicOppHand.ContainsKey(c.Id)))
            .Where(c => !offered.Contains(c.Id)).ToArray();
        var observed = publicOppHand.Values.Select(c => c.Id)
            .Concat(enemy.BoardZone.Select(c => c.Card.Id)).Concat(enemy.GraveyardZone.Select(c => c.Card.Id))
            .Concat(enemy.Hero.Weapon == null ? Array.Empty<string>() : new[] { enemy.Hero.Weapon.Card.Id }).ToArray();
        var random = new Random(Salt(worldSeed, 3 - seat, 1));
        var table = prior == "pool"
            ? DeckInference.Table(enemy.BaseClass, PublicPlayed(enemy), PoolBrain).Select(f => (f.CardId, f.Weight)).ToArray()
            : null;
        List<string> Sample() => prior == "pool" ? SampleList(table, random) : opponent.Main.Select(c => c.Id).ToList();
        var sampledList = Sample();
        List<string> Remaining(List<string> list)
        {
            var remaining = list.ToList();
            foreach (string id in observed) remaining.Remove(id);
            return remaining;
        }
        var pool = Remaining(sampledList);
        var sampled = new string[slots.Length];
        for (int i = 0; i < slots.Length; i++)
        {
            if (pool.Count == 0 && prior == "pool")
            {
                var extra = Sample();
                pool = Remaining(extra);
            }
            if (pool.Count == 0) throw new InvalidOperationException("Insufficient cards in multiworld prior.");
            int j = random.Next(pool.Count);
            sampled[i] = pool[j];
            pool.RemoveAt(j);
        }

        // Silence all hidden actors before any hand replacement can refresh adjacency auras.
        foreach (var slot in slots)
        {
            slot.ActivatedTrigger?.Remove();
            slot.OngoingEffect?.Remove();
        }
        for (int i = 0; i < slots.Length; i++)
        {
            var slot = slots[i];
            MultiWorldMask.Invoke(null, new object[] { game, enemy, slot, null });
            var masked = game.IdEntityDic[slot.Id];
            ReplaceUnknown(null, game, enemy, masked, sampled[i]);
            // Retired references can still name the mask. Exact-game rewind snapshots
            // cannot serialize UnknownCard's empty catalogue id.
            masked.Card = Card.CardGame;
        }
        foreach (var placeholder in game.IdEntityDic.Values.OfType<Unknown>())
            placeholder.Card = Card.CardGame;
        // Check every private slot against the independently sampled plan, not the live source IDs.
        for (int i = 0; i < slots.Length; i++)
            if (game.IdEntityDic[slots[i].Id] is Unknown || game.IdEntityDic[slots[i].Id].Card.Id != sampled[i])
                throw new InvalidOperationException("Multiworld hidden slot was not resampled.");
        // DeckCards is the starting definition list, not the live ordered DeckZone.
        // Never retain the actual opposing submitted list in a pool world.
        var remainingDefinitions = Remaining(sampledList);
        foreach (string id in sampled)
            if (!remainingDefinitions.Remove(id)) sampledList.Add(id);
        enemy.DeckCards.Clear();
        enemy.DeckCards.AddRange(sampledList.Select(Cards.FromId));
        return game;
    }

    private static MultiWorldOutcome MultiWorldContinue(MultiWorldEndpoint endpoint, MultiWorldCase item,
        ImportedDeck primary, ImportedDeck opponent, AutoRun run, CfPolicies pure, int worldSeed, string prior,
        bool isolateEndpoint = false, bool captureHindsight = false)
    {
        int seat = item.Seat;
        string oppHash = null, ownHash = null, ownMultisetHash = null;
        try
        {
            Game game = null;
            AutoMatchTrace trace = null;
            // CloneExact forks copy-on-write history and can mutate the source's lazy caches.
            void Prepare()
            {
                if (prior == "none")
                {
                    game = endpoint.Game.CloneExact(history: true);
                    game.Reseed(worldSeed);
                    trace = AutoMatchTrace.ForTruncatedRollout(game, worldSeed, seat,
                        endpoint.Trace.Log(seat), endpoint.Trace.Log(3 - seat), run.Brain);
                }
                else
                {
                    // A pass may create private opponent offers; regenerate that pass from the pre-END_TURN view.
                    bool replayPass = Seat(endpoint.Game, 3 - seat).Choice != null;
                    var source = replayPass ? endpoint.BeforeEnd : endpoint.Game;
                    var ownLog = replayPass ? endpoint.BeforeOwnLog : endpoint.Trace.Log(seat);
                    var oppLog = replayPass ? endpoint.BeforeOppLog : endpoint.Trace.Log(3 - seat);
                    game = MultiWorldRedeterminize(source, opponent, seat, worldSeed, prior);
                    if (Seat(source, 3 - seat).SecretZone.Count(c => c.IsSecret) != Seat(game, 3 - seat).SecretZone.Count(c => c.IsSecret))
                        throw new InvalidOperationException("Multiworld redeterminization did not retain opponent secrets.");
                    if (Seat(game, 3 - seat).Choice?.Choices.Any(id => !game.IdEntityDic.TryGetValue(id, out _)) == true)
                        throw new InvalidOperationException("Multiworld continuation lost choice offers.");
                    game.Reseed(Salt(worldSeed, 9973, 1));
                    trace = AutoMatchTrace.ForTruncatedRollout(game, worldSeed, seat, ownLog, oppLog, run.Brain);
                    if (replayPass)
                    {
                        var legal = Legal(game, 0);
                        ComboApply(game, trace, legal, legal.Single(task => task.PlayerTaskType == PlayerTaskType.END_TURN));
                    }
                }
            }
            if (isolateEndpoint)
            {
                lock (endpoint) Prepare();
            }
            else Prepare();

            var enemy = Seat(game, 3 - seat);
            oppHash = MultiWorldHash(new { Hand = enemy.HandZone.Select(c => c.Card.Id).ToArray(),
                Deck = enemy.DeckZone.Select(c => c.Card.Id).ToArray() });
            var ownDeckIds = Seat(game, seat).DeckZone.Select(c => c.Card.Id).ToArray();
            ownHash = MultiWorldHash(ownDeckIds);
            ownMultisetHash = MultiWorldHash(ownDeckIds.OrderBy(id => id, StringComparer.Ordinal).ToArray());
            var learner = pure.Create(worldSeed, seat, primary, trace, learner: true);
            int ownEotsAfterBranch = 0;
            AutoState hs2 = null, hs3 = null;
            AutoEvent[] he2 = null, he3 = null;
            void CaptureHindsight(Game g, AutoMatchTrace history, List<PlayerTask> legal, PlayerTask task)
            {
                if (!captureHindsight || legal.Count == 0 || legal[0].Controller.PlayerId != seat ||
                    task.PlayerTaskType != PlayerTaskType.END_TURN) return;
                ownEotsAfterBranch++;
                if (ownEotsAfterBranch == 2 && g.State != State.COMPLETE)
                {
                    hs2 = MultiWorldState(g, history, seat);
                    he2 = history.Log(seat).Recent();
                }
                else if (ownEotsAfterBranch == 3 && g.State != State.COMPLETE)
                {
                    hs3 = MultiWorldState(g, history, seat);
                    he3 = history.Log(seat).Recent();
                }
            }
            int steps = PlayCfGame(game, trace, worldSeed, seat, primary, opponent, run.Meta, run.Brain, pure,
                endpoint.Step, (g, legal, _) => learner.Choose(g, legal, recordPolicy: false), otherRecordPolicy: false,
                onAfterApply: CaptureHindsight);
            if (game.State != State.COMPLETE) throw new InvalidOperationException("Incomplete multiworld continuation.");
            int winner = Winner(game);
            return new(winner == 0 ? .5 : winner == seat ? 1 : 0, winner, game.Turn,
                endpoint.Step + steps, oppHash, ownHash, ownMultisetHash, null)
            {
                HindsightState2 = hs2, HindsightEvents2 = he2,
                HindsightState3 = hs3, HindsightEvents3 = he3
            };
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"Multiworld {item.CaseId} seed {worldSeed}: {ex}");
            return new(null, null, null, null, oppHash, ownHash, ownMultisetHash, $"{ex.GetType().Name}: {ex.Message}");
        }
    }

    private static AutoState MultiWorldState(Game game, AutoMatchTrace trace, int seat) =>
        SrbEncode(game, trace, seat).State;

    private sealed record TrainMacro(long OwnHp, long OppHp, long OwnAtk, long OppAtk,
        int OwnHand, int OppHand, int OwnMana)
    {
        public static TrainMacro Read(FairBotState state, int seat) => ReadGame(state.FingerprintGame, seat);

        public static TrainMacro ReadGame(Game game, int seat)
        {
            var own = Seat(game, seat);
            var stats = AutoStats.Read(own);
            return new(stats.OwnHp, stats.EnemyHp, stats.OwnAttack, stats.EnemyAttack,
                stats.Hand, own.Opponent.HandZone.Count, stats.Mana);
        }

        public long Distance(TrainMacro b) => Math.Abs(OwnHp - b.OwnHp) + Math.Abs(OppHp - b.OppHp) +
            2 * (Math.Abs(OwnAtk - b.OwnAtk) + Math.Abs(OppAtk - b.OppAtk)) +
            3L * (Math.Abs(OwnHand - b.OwnHand) + Math.Abs(OppHand - b.OppHand));
    }

    private sealed record TrainStepDesc(string Move, PlayerTaskType Type,
        string SourceCardId, Zone SourceZone, int SourceSlot,
        string TargetCardId, Zone TargetZone, int TargetSlot, int TargetOwnerRel,
        int ChooseOne, int Position, string[] ChoiceCardIds);

    private static TrainStepDesc DescribeTrainStep(Game game, PlayerTask task, int seat) => new(
        BotAction.From(task).ToString(), task.PlayerTaskType,
        task.Source?.Card?.Id ?? "", task.Source?.Zone?.Type ?? Zone.INVALID, task.Source?.ZonePosition ?? -1,
        task.ActionTarget?.Card?.Id ?? "", task.ActionTarget?.Zone?.Type ?? Zone.INVALID, task.ActionTarget?.ZonePosition ?? -1,
        task.ActionTarget?.Controller == null ? 0 : (task.ActionTarget.Controller.PlayerId == seat ? 1 : 2),
        task.ChooseOne, (task as PlayCardTask)?.ZonePosition ?? -1,
        task is ChooseTask pick ? pick.Choices.Select(id => game.IdEntityDic.TryGetValue(id, out var e) ? e.Card?.Id ?? "" : "").ToArray() : []);

    private sealed record TrainCandidate(FairBotState State, AutoEventLog Log, string Path, TrainStepDesc[] Steps,
        TrainMacro Macro, float Val = 0, bool IsGreedy = false);

    private sealed record TrainForceResult(MultiWorldEndpoint Endpoint, string Status, string Error,
        string ActualPath, int SemanticMatches, bool Replanned);

    private static TrainForceResult MultiWorldForceTrain(MultiWorldCase item, MultiWorldRoot root, TrainStepDesc[] steps,
        ImportedDeck primary, ImportedDeck opponent, CfPolicies outer, bool allowReplan)
    {
        int semanticMatches = 0;
        bool replanned = false;
        TrainForceResult Fail(string error) => new(null, "force_error", error, "", semanticMatches, replanned);
        try
        {
            var game = root.Game.CloneExact(history: true);
            var trace = root.Trace.ForkReplay();
            int seat = item.Seat, step = item.Step;
            var actualMoves = new List<string>();
            MultiWorldEndpoint endpoint = null;
            void Perform(List<PlayerTask> legal, PlayerTask task)
            {
                Game beforeEnd = null;
                OwnDeckLedger beforeDeck = null;
                AutoEventLog beforeOwn = null, beforeOpp = null;
                bool pass = task.PlayerTaskType == PlayerTaskType.END_TURN && legal[0].Controller.PlayerId == seat;
                if (pass)
                {
                    beforeEnd = game.CloneExact(history: true);
                    beforeDeck = trace.Ledger(seat);
                    beforeOwn = trace.Log(seat).Clone();
                    beforeOpp = trace.Log(3 - seat).Clone();
                }
                string move = BotAction.From(task).ToString();
                ComboApply(game, trace, legal, task);
                step++;
                actualMoves.Add(move);
                if (!pass || game.State == State.COMPLETE) return;
                var log = trace.Log(seat);
                var events = log.Recent();
                var state = MultiWorldState(game, trace, seat);
                endpoint = new(game, trace, MultiWorldHash(new { seat, log.Count, events, state }), step,
                    beforeEnd, beforeDeck, beforeOwn, beforeOpp);
            }

            for (int idx = 0; idx < steps.Length; idx++)
            {
                var desc = steps[idx];
                var legal = Legal(game, step);
                bool mine = legal.Count > 0 && legal[0].Controller.PlayerId == seat;
                if (!mine) return Fail("actor_changed");
                var task = legal.FirstOrDefault(t => BotAction.From(t).ToString() == desc.Move);
                if (task == null && allowReplan)
                {
                    // LINQ's stable sort preserves legal-action order for equal slot scores.
                    task = legal.Select(t => (Task: t, Step: DescribeTrainStep(game, t, seat)))
                        .Where(x => x.Step.Type == desc.Type && x.Step.ChooseOne == desc.ChooseOne && x.Step.Position == desc.Position &&
                            x.Step.SourceCardId == desc.SourceCardId && x.Step.SourceZone == desc.SourceZone &&
                            x.Step.TargetCardId == desc.TargetCardId && x.Step.TargetZone == desc.TargetZone &&
                            x.Step.TargetOwnerRel == desc.TargetOwnerRel &&
                            (x.Task is not ChooseTask || x.Step.ChoiceCardIds.SequenceEqual(desc.ChoiceCardIds)))
                        .OrderByDescending(x => (x.Step.SourceSlot == desc.SourceSlot ? 2 : 0) +
                            (x.Step.TargetSlot == desc.TargetSlot ? 1 : 0))
                        .Select(x => x.Task).FirstOrDefault();
                    if (task != null) semanticMatches++;
                }
                if (task == null)
                {
                    // Never replace the distinguishing root move with a policy-selected action.
                    if (allowReplan && idx >= 1) { replanned = true; break; }
                    return Fail($"action_unavailable:{desc.Move}");
                }
                if (step != item.Step) trace.BeforeDecision(game);
                Perform(legal, task);
                if (game.State == State.COMPLETE || endpoint != null) break;
            }
            if (endpoint == null && game.State != State.COMPLETE)
            {
                if (!allowReplan) return Fail("path_ended_without_end_turn");
                replanned = true;
                var learner = outer.Create(item.Seed, seat, primary, trace, learner: true);
                for (int i = 0; i < 32 && endpoint == null && game.State != State.COMPLETE; i++)
                {
                    var legal = Legal(game, step);
                    if (legal.Count == 0 || legal[0].Controller.PlayerId != seat) return Fail("actor_changed");
                    if (step != item.Step) trace.BeforeDecision(game);
                    var task = learner.Choose(game, legal, recordPolicy: false);
                    Perform(legal, task);
                }
                if (endpoint == null && game.State != State.COMPLETE) return Fail("path_ended_without_end_turn");
            }
            string actualPath = string.Join('|', actualMoves);
            return endpoint == null ? new(null, "terminal_before_eot", "terminal_before_eot", actualPath, semanticMatches, replanned)
                : new(endpoint, "ok", null, actualPath, semanticMatches, replanned);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            return Fail($"{ex.GetType().Name}: {ex.Message}");
        }
    }

    private sealed record TrainDivergence(int DivStepIndex, int DivGameStep, string DivActionA, string DivActionB,
        int ActionIdxA, int ActionIdxB, int DivNumActions, float DivValueLogit, float PolicyLogitA,
        float PolicyLogitB, int PolicyTop1Idx, AutoState DivState, AutoEvent[] DivEvents, AutoAction[] DivActions);

    private enum TrainSlotState { Pending, RetryNext, Done }

    private sealed record TrainSampleSlot(int Seat, int TargetOwnTurn)
    {
        public TrainSlotState State { get; set; } = TrainSlotState.Pending;
    }

    private static TrainSampleSlot[] TrainSchedule(int seed, int gameSeat, int roots,
        int minOwnTurn, int maxOwnTurn, int gap, double turnLateBias)
    {
        var schedRng = new Random(Salt(seed, gameSeat, 7919));
        int firstSeat = ((Salt(seed, 0, 31337) + gameSeat) & 1) + 1;
        int[] slotSeats = Enumerable.Range(0, roots).Select(r => (r & 1) == 0 ? firstSeat : 3 - firstSeat).ToArray();
        schedRng.Shuffle(slotSeats);
        int spacing = Math.Max(1, gap);
        int width = maxOwnTurn - minOwnTurn + 1;
        var turns = Enumerable.Range(minOwnTurn, width).ToArray();
        var schedule = new List<TrainSampleSlot>(roots);
        var remaining = new[] { 0, slotSeats.Count(s => s == 1), slotSeats.Count(s => s == 2) };
        foreach (int seat in slotSeats)
        {
            remaining[seat]--;
            var ownTargets = schedule.Where(s => s.Seat == seat).Select(s => s.TargetOwnTurn).ToArray();
            var spaced = turns.Where(t => ownTargets.All(u => Math.Abs(t - u) >= spacing)).ToArray();
            // Keep enough space for the remaining same-seat slots, when the requested spacing is feasible.
            bool CanFitRemaining(int target)
            {
                if (remaining[seat] == 0) return true;
                int count = 0;
                long next = minOwnTurn;
                foreach (int t in spaced)
                {
                    if (t < next || Math.Abs(t - target) < spacing) continue;
                    if (++count == remaining[seat]) return true;
                    next = (long)t + spacing;
                }
                return false;
            }
            var candidates = spaced.Where(CanFitRemaining).ToArray();
            if (candidates.Length == 0) candidates = spaced;
            if (candidates.Length == 0) candidates = turns.Where(t => !ownTargets.Contains(t)).ToArray();
            // Only reuse a (seat, turn) if there are more slots for that seat than available turns.
            if (candidates.Length == 0) candidates = turns;
            var distinct = candidates.Where(t => !schedule.Any(s => s.TargetOwnTurn == t)).ToArray();
            if (distinct.Length > 0) candidates = distinct;

            // Normalize the weights to avoid overflow even for very large finite biases.
            double Weight(int t) => (1.0 + turnLateBias * ((t - minOwnTurn) / (double)Math.Max(1, width - 1))) /
                (1.0 + turnLateBias);
            double draw = schedRng.NextDouble() * candidates.Sum(Weight);
            int target = candidates[^1];
            foreach (int t in candidates)
            {
                draw -= Weight(t);
                if (draw < 0) { target = t; break; }
            }
            schedule.Add(new(seat, target));
        }
        return schedule.ToArray();
    }

    private static TrainDivergence CaptureDivergence(MultiWorldRoot root, int seat, int rootStep,
        string pathA, string pathB, bool aa, AutoStoneGpuClient model)
    {
        var stepsA = pathA.Split('|');
        var stepsB = pathB.Split('|');
        int divIdx = aa ? 0 : -1;
        if (!aa)
        {
            for (int i = 0; i < Math.Min(stepsA.Length, stepsB.Length); i++)
                if (stepsA[i] != stepsB[i]) { divIdx = i; break; }
            if (divIdx < 0) return null;
        }
        Game divGame;
        AutoMatchTrace divTrace;
        Controller ctrl;
        FairFacts facts;
        PlayerTask[] tasks;
        int idxA, idxB;
        int curStep = rootStep;
        try
        {
            divGame = root.Game.CloneExact(history: true);
            divTrace = root.Trace.ForkReplay();
            for (int i = 0; i < divIdx; i++)
            {
                var legal = Legal(divGame, curStep);
                if (legal.Count == 0 || legal[0].Controller.PlayerId != seat) return null;
                var task = legal.FirstOrDefault(t => BotAction.From(t).ToString() == stepsA[i]);
                if (task == null) return null;
                if (i > 0) divTrace.BeforeDecision(divGame);
                ComboApply(divGame, divTrace, legal, task);
                curStep++;
                if (divGame.State == State.COMPLETE) return null;
            }
            if (divIdx > 0) divTrace.BeforeDecision(divGame);
            var divLegal = Legal(divGame, curStep);
            if (divLegal.Count < 2 || divLegal[0].Controller.PlayerId != seat) return null;
            ctrl = divLegal[0].Controller;
            facts = divTrace.Facts(divGame, ctrl);
            tasks = AutoFilterActions(divLegal, facts, ctrl.Choice != null);
            // A/A diagnostics must score the exact forced legal action, even if policy pruning removed it.
            if (aa && (tasks.Length < 2 || !tasks.Any(t => BotAction.From(t).ToString() == stepsA[divIdx])))
                tasks = divLegal.ToArray();
            if (tasks.Length < 2) return null;
            idxA = Array.FindIndex(tasks, t => BotAction.From(t).ToString() == stepsA[divIdx]);
            idxB = Array.FindIndex(tasks, t => BotAction.From(t).ToString() == stepsB[divIdx]);
            if (idxA < 0 || idxB < 0 || !aa && idxA == idxB) return null;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"CaptureDivergence seat {seat} rootStep {rootStep} step {curStep}: {ex.ToString().ReplaceLineEndings(" ")}");
            return null;
        }
        var played = AutoPublicPlays(divGame, ctrl);
        var log = divTrace.Log(seat);
        var divState = EncodeAutoState(divGame, ctrl, facts, played,
            divTrace.Temporal(divGame, ctrl, facts, played), log.TurnStep, out var pointers);
        var divEvents = log.Recent();
        var divActions = Array.ConvertAll(tasks, t => DescribeAutoAction(t, pointers));
        var (divVal, polLogits) = model.EvaluateStep(divState, divEvents, divActions);
        if (polLogits.Length != divActions.Length || !float.IsFinite(divVal) || !polLogits.All(float.IsFinite)) return null;
        int top1Idx = 0;
        for (int i = 1; i < polLogits.Length; i++)
            if (polLogits[i] > polLogits[top1Idx]) top1Idx = i;
        return new(divIdx, curStep, stepsA[divIdx], stepsB[divIdx], idxA, idxB, divActions.Length,
            divVal, polLogits[idxA], polLogits[idxB], top1Idx, divState, divEvents, divActions);
    }

    private sealed partial class AutoStoneSeatPolicy
    {
        // Use the same fair expansion, policy encoding and EOT evaluation as ChooseSearch.
        public TrainCandidate[] MultiWorldTrainCandidates(Game game, int kCount, double rolloutTemp)
        {
            int turnSeed = Salt(seed, actor, game.Turn);
            var root = TryV7Simulation(() => FairBotState.Create(game, actor, turnSeed, DeckStyle.Control,
                new FairOptions { TrackOwnDeck = true, Observations = trace.Ledger(actor), RemoveOpponentSecrets = true,
                    MaterializeOwnDeckTriggers = true, ExplicitOwnDeck = explicitOwnDeck,
                    ShowOwnCarriedCards = true, ShowPublicCaptures = true }));
            if (root == null || !root.CanExpand) return [];
            var tasks = AutoSearchTasks(root);
            if (tasks.Length < 2) return [];
            var input = SampleSimulationPolicy(root, trace.Log(actor), tasks);
            var (_, logits) = model.EvaluateStep(input.State, input.Events, input.Actions);
            var sorted = Enumerable.Range(0, tasks.Length).OrderByDescending(i => logits[i]).ToArray();
            int distinct = Math.Min(tasks.Length, Math.Max(2, kCount / 2 + kCount % 2));
            var unique = new Dictionary<string, TrainCandidate>(StringComparer.Ordinal);
            var rng = new Random(turnSeed);
            for (int k = 0; k < kCount; k++)
            {
                double temp = k == 0 ? 0 : rolloutTemp;
                var state = root;
                var log = trace.Log(actor).Clone();
                var path = new List<string>();
                var steps = new List<TrainStepDesc>();
                for (int step = 0; step < 16; step++)
                {
                    var legal = step == 0 ? tasks : AutoSearchTasks(state);
                    if (legal.Length == 0) break;
                    var task = legal[step == 0 ? (k < distinct ? sorted[k] : V7Select(logits, temp, rng)) :
                        (legal.Length == 1 ? 0 : PickSimulation(state, log, legal, temp))];
                    var move = BotAction.From(task);
                    var desc = DescribeTrainStep(state.FingerprintGame, task, actor);
                    var actionEvent = log.Before(state.FingerprintGame, task);
                    var next = TryV7Simulation(() => state.Apply(move));
                    if (next == null) break;
                    path.Add(move.ToString());
                    steps.Add(desc);
                    log.After(next.FingerprintGame, actionEvent);
                    if (next.IsTerminal) break;
                    if (move.Type == PlayerTaskType.END_TURN)
                    {
                        unique.TryAdd(V7EotKey(next), new(next, log, string.Join('|', path), steps.ToArray(), TrainMacro.Read(next, actor), IsGreedy: k == 0));
                        break;
                    }
                    if (next.CurrentPlayerId != actor) break;
                    state = next;
                }
            }
            var candidates = unique.Values.ToArray();
            if (candidates.Length < 2) return [];
            var values = model.EvaluateValues(Array.ConvertAll(candidates, e => SimulationSample(e.State, e.Log, out _, needPointers: false)),
                Array.ConvertAll(candidates, e => e.Log.Recent()));
            return candidates.Select((e, i) => e with { Val = values[i] }).Where(e => float.IsFinite(e.Val))
                .OrderByDescending(e => e.Val).ToArray();
        }
    }

    public static int AutoStoneMultiWorldTrain(string[] args)
    {
        var timer = Stopwatch.StartNew();
        var options = V7Options(args);
        options.TryAdd("workers", "12");
        options.TryAdd("decks", "standard-decks-legend18.json");
        if (options.GetValueOrDefault("primary_decks", "all") == "all") options.Remove("primary_decks");
        string outPath = Path.GetFullPath(V7Required(options, "out"));
        string prior = options.GetValueOrDefault("world_prior", "pool");
        string pairPolicy = options.GetValueOrDefault("pair_policy", "mixed");
        bool captureDiv = SrbFlag(options, "capture_div", pairPolicy == "dual");
        bool aa = SrbFlag(options, "aa_check", false);
        bool hindsightEval = SrbFlag(options, "hindsight_eval", false);
        int reps = V7Int(options, "replicates", 16), k = V7Int(options, "rollout_k", 16);
        int roots = V7Int(options, "roots_per_game", 3), minTurn = V7Int(options, "min_turn", 2);
        int gap = V7Int(options, "min_turn_gap", 2), maxPairs = V7Int(options, "max_pairs", 0);
        string sampleMode = options.GetValueOrDefault("sample_mode", "scheduled");
        string replayMode = options.GetValueOrDefault("replay_mode", "replan");
        int minOwnTurn = V7Int(options, "min_own_turn", 2), maxOwnTurn = V7Int(options, "max_own_turn", 11);
        double turnLateBias = V7Double(options, "turn_late_bias", 2.0);
        double rolloutTemp = V7Double(options, "rollout_temp", 1), contTemp = V7Double(options, "cont_temp", 0);
        if (prior is not ("pool" or "list" or "none") || pairPolicy is not ("mixed" or "top2" or "macro_close" or "dual") ||
            reps < 1 || k < 2 || roots < 1 || minTurn < 1 || gap < 0 || maxPairs < 0 ||
            sampleMode is not ("scheduled" or "legacy") || replayMode is not ("replan" or "strict") ||
            minOwnTurn < 1 || maxOwnTurn < minOwnTurn ||
            !double.IsFinite(turnLateBias) || turnLateBias < 0 ||
            !double.IsFinite(rolloutTemp) || rolloutTemp < 0 || !double.IsFinite(contTemp) || contTemp < 0)
            throw new ArgumentException("Invalid multiworld training collection options.");
        var run = new AutoRun(options, seeds: 100);
        SetMetaPopulation(run.Decks);
        var pure = AutoSearch(V7Options(("search_mode=legacy rollout_k=1 two_layer=0 plan_reuse=0 ev_rerank_top=0 " +
            "ev_rerank_rollout=0 reply_mode=none exact_lethal=0 lethal_k=0 end_turn_completion=0 deterministic_search=1").Split(' ')));
        // Multiple local servers are optional; each game uses a single model for both seats.
        var models = V7Required(options, "model").Split('|').Select(url => new AutoStoneGpuClient(url)).ToArray();
        int laneCount = MultiWorldBatch.Setting("LANES", 0, 0, 2048);
        MultiWorldBatch batch = null;
        int pairs = 0, errors = 0, aaMismatches = 0, replaySkips = 0, noValidWorlds = 0, attempts = 0;
        int outerGameErrors = 0;
        int candidateLt2Skips = 0, forceErrorSkips = 0, aaEndpointMismatchSkips = 0, sameEotSkips = 0;
        int forceErrActionUnavailable = 0, forceErrActorChanged = 0, forceErrNoEndTurn = 0, forceErrTerminalBeforeEot = 0, forceErrOther = 0;
        int semanticMatchSteps = 0, semanticMatchPairs = 0, replanPairs = 0, valueRefreshSkips = 0;
        int divCaptured = 0, divSkips = 0;
        var gate = new object();
        bool Full() => maxPairs > 0 && Volatile.Read(ref pairs) >= maxPairs;
        Directory.CreateDirectory(Path.GetDirectoryName(outPath)!);
        string partial = outPath + "." + Guid.NewGuid().ToString("N") + ".partial";
        try
        {
            if (laneCount > 0)
            {
                if (models.Length != 1) throw new ArgumentException("MW_LANES requires a single model server.");
                batch = new MultiWorldBatch(models[0], laneCount, run.Workers);
            }
            using (var file = File.Create(partial))
            using (var output = new StreamWriter(outPath.EndsWith(".gz", StringComparison.OrdinalIgnoreCase)
                ? new GZipStream(file, CompressionLevel.Fastest) : file))
            {
                run.Play(1, (index, seed, gameSeat, _, primary, opponent) =>
                {
                    if (Full()) return;
                    var model = models[index % models.Length];
                    var outer = new CfPolicies(model, model, pure, pure, 0, 0, 16, true);
                    IAutoStoneEvaluator contModel = batch == null ? model : batch;
                    var continuation = new CfPolicies(contModel, contModel, pure, pure, contTemp, 0, 16, true);
                    Game game;
                    try
                    {
                        game = CreateGame(primary, opponent, gameSeat, seed, run.Meta);
                    }
                    catch (Exception ex) when (ex is not OutOfMemoryException)
                    {
                        Console.Error.WriteLine($"Outer game seed {seed} gameSeat {gameSeat} step 0: {ex.ToString().ReplaceLineEndings(" ")}");
                        Interlocked.Increment(ref outerGameErrors);
                        return;
                    }
                    var (deck1, deck2) = gameSeat == 1 ? (primary, opponent) : (opponent, primary);
                    var trace = new AutoMatchTrace(seed, deck1, deck2, run.Brain, captureOpening: false, privileged: false);
                    var player1 = outer.Create(seed, 1, deck1, trace, learner: true);
                    var player2 = outer.Create(seed, 2, deck2, trace, learner: false);
                    var search1 = outer.Create(seed, 1, deck1, trace, learner: true);
                    var search2 = outer.Create(seed, 2, deck2, trace, learner: false);
                    int collected = 0, lastCollected = -gap, lastTurn = -1;
                    int[] ownTurns = new int[3];
                    var schedule = sampleMode == "scheduled"
                        ? TrainSchedule(seed, gameSeat, roots, minOwnTurn, maxOwnTurn, gap, turnLateBias) : [];
                    for (int step = 0; game.State != State.COMPLETE && !Full(); step++)
                    {
                        List<PlayerTask> legal;
                        try
                        {
                            legal = Legal(game, step);
                            trace.BeforeDecision(game);
                        }
                        catch (Exception ex) when (ex is not OutOfMemoryException)
                        {
                            Console.Error.WriteLine($"Outer game seed {seed} gameSeat {gameSeat} step {step}: {ex.ToString().ReplaceLineEndings(" ")}");
                            Interlocked.Increment(ref outerGameErrors);
                            return;
                        }
                        int seat = legal[0].Controller.PlayerId, turn = game.Turn;
                        bool start = turn != lastTurn;
                        lastTurn = turn;
                        TrainSampleSlot slot = null;
                        if (start && game.Step != Step.BEGIN_MULLIGAN)
                        {
                            int curOwnTurn = ++ownTurns[seat];
                            foreach (var s in schedule)
                                if (ownTurns[s.Seat] > (long)s.TargetOwnTurn + 1) s.State = TrainSlotState.Done;
                            slot = Array.Find(schedule, s => s.Seat == seat && s.State == TrainSlotState.Pending && s.TargetOwnTurn == curOwnTurn)
                                ?? Array.Find(schedule, s => s.Seat == seat && s.State == TrainSlotState.RetryNext && (long)s.TargetOwnTurn + 1 == curOwnTurn);
                        }
                        int collectedBefore = collected;
                        bool sample = sampleMode == "legacy" ? start && turn >= minTurn && turn - lastCollected >= gap : slot != null;
                        if (sample && collected < roots &&
                            legal.Count >= 2 && legal.Any(t => t.PlayerTaskType != PlayerTaskType.END_TURN))
                        {
                            Interlocked.Increment(ref attempts);
                            var ranked = (seat == 1 ? search1 : search2).MultiWorldTrainCandidates(game, k, rolloutTemp);
                            if (ranked.Length >= 2)
                            {
                                int h = Salt(seed, seat, turn);
                                bool purePair = pairPolicy == "dual" && (h & 1) == 0;
                                bool top2 = pairPolicy == "top2" || pairPolicy == "mixed" && (h & 1) == 0 ||
                                    pairPolicy == "dual" && (purePair || ((h >> 1) & 1) == 0);
                                var (a, b) = top2 ? (ranked[0], ranked[1]) :
                                    (from i in Enumerable.Range(0, Math.Min(6, ranked.Length))
                                     from j in Enumerable.Range(i + 1, Math.Min(6, ranked.Length) - i - 1)
                                     orderby ranked[i].Macro.Distance(ranked[j].Macro), Math.Abs(ranked[i].Val - ranked[j].Val) descending
                                     select (ranked[i], ranked[j])).First();
                                string stratum = top2 ? "top2" : "macro_close";
                                if (purePair && Array.Find(ranked, c => c.IsGreedy) is { } greedy)
                                {
                                    if (!ReferenceEquals(greedy, ranked[0])) { b = greedy; stratum = "pure_vs_best_alt"; }
                                    else stratum = "pure_top1_vs_alt";
                                }
                                if (aa) b = a;
                                string id = $"{seed}:{gameSeat}:{seat}:{turn}:{step}";
                                var ownDeck = seat == 1 ? deck1 : deck2;
                                var oppDeck = seat == 1 ? deck2 : deck1;
                                var item = new MultiWorldCase(id, seed, seat, step);
                                var root = new MultiWorldRoot(game, trace);
                                var branchA = MultiWorldForceTrain(item, root, a.Steps, ownDeck, oppDeck, outer, replayMode == "replan");
                                var branchB = MultiWorldForceTrain(item, root, b.Steps, ownDeck, oppDeck, outer, replayMode == "replan");
                                var epA = branchA.Endpoint;
                                var epB = branchB.Endpoint;
                                bool endpointMismatch = aa && (branchA.Status != branchB.Status || branchA.Error != branchB.Error ||
                                    branchA.ActualPath != branchB.ActualPath || epA?.Hash != epB?.Hash || epA?.Step != epB?.Step);
                                TrainDivergence div = null;
                                if (captureDiv && branchA.Status == "ok" && branchB.Status == "ok")
                                {
                                    div = CaptureDivergence(root, seat, step, branchA.ActualPath, branchB.ActualPath, aa, model);
                                    if (div == null) Interlocked.Increment(ref divSkips);
                                    else Interlocked.Increment(ref divCaptured);
                                    if (aa && (div == null || div.ActionIdxA != div.ActionIdxB || div.PolicyLogitA != div.PolicyLogitB))
                                        endpointMismatch = true;
                                }
                                if (endpointMismatch) Interlocked.Increment(ref aaMismatches);
                                bool replayFailed = branchA.Status != "ok" || branchB.Status != "ok" || endpointMismatch || !aa && epA.Hash == epB.Hash;
                                float valA = a.Val, valB = b.Val;
                                var macroA = a.Macro;
                                var macroB = b.Macro;
                                AutoState eotStateA = null, eotStateB = null;
                                AutoEvent[] eotEventsA = null, eotEventsB = null;
                                int semanticSteps = branchA.SemanticMatches + branchB.SemanticMatches;
                                bool replanned = branchA.Replanned || branchB.Replanned;
                                if (!replayFailed)
                                {
                                    eotStateA = MultiWorldState(epA.Game, epA.Trace, seat);
                                    eotEventsA = epA.Trace.Log(seat).Recent();
                                    eotStateB = MultiWorldState(epB.Game, epB.Trace, seat);
                                    eotEventsB = epB.Trace.Log(seat).Recent();
                                    if (replanned || semanticSteps > 0)
                                    {
                                        var values = model.EvaluateValues([eotStateA, eotStateB], [eotEventsA, eotEventsB]);
                                        valA = values[0];
                                        valB = values[1];
                                        macroA = TrainMacro.ReadGame(epA.Game, seat);
                                        macroB = TrainMacro.ReadGame(epB.Game, seat);
                                    }
                                }
                                if (replayFailed)
                                {
                                    Interlocked.Increment(ref replaySkips);
                                    if (endpointMismatch) Interlocked.Increment(ref aaEndpointMismatchSkips);
                                    else if (branchA.Status != "ok" || branchB.Status != "ok")
                                    {
                                        Interlocked.Increment(ref forceErrorSkips);
                                        string error = (branchA.Status != "ok" ? branchA.Error : null)
                                            ?? (branchB.Status != "ok" ? branchB.Error : null);
                                        if (error?.StartsWith("action_unavailable:", StringComparison.Ordinal) == true)
                                            Interlocked.Increment(ref forceErrActionUnavailable);
                                        else if (error == "actor_changed") Interlocked.Increment(ref forceErrActorChanged);
                                        else if (error == "path_ended_without_end_turn") Interlocked.Increment(ref forceErrNoEndTurn);
                                        else if (error == "terminal_before_eot") Interlocked.Increment(ref forceErrTerminalBeforeEot);
                                        else Interlocked.Increment(ref forceErrOther);
                                    }
                                    else Interlocked.Increment(ref sameEotSkips);
                                }
                                else if (!float.IsFinite(valA) || !float.IsFinite(valB)) Interlocked.Increment(ref valueRefreshSkips);
                                else
                                {
                                    MultiWorldReplicate PlayWorld(int w)
                                    {
                                        int worldSeed = Salt(seed, Salt(seat, turn, 0), w + 1);
                                        bool swapped = (w & 1) != 0;
                                        MultiWorldOutcome Continue(MultiWorldEndpoint ep) => MultiWorldContinue(ep, item,
                                            ownDeck, oppDeck, run, continuation, worldSeed, prior, isolateEndpoint: batch != null, captureHindsight: hindsightEval);
                                        var x = Continue(swapped ? epB : epA);
                                        var y = Continue(swapped ? epA : epB);
                                        var (ra, rb) = swapped ? (y, x) : (x, y);
                                        Interlocked.Add(ref errors, (ra.Error != null ? 1 : 0) + (rb.Error != null ? 1 : 0));
                                        return new MultiWorldReplicate(w, worldSeed, "r1_pure", swapped, ra.OwnWin, rb.OwnWin,
                                            ra.Winner, rb.Winner, ra.Turns, rb.Turns, ra.Steps, rb.Steps,
                                            ra.OppHiddenHash, rb.OppHiddenHash, ra.OwnDeckHash, rb.OwnDeckHash,
                                            ra.OwnDeckMultisetHash, rb.OwnDeckMultisetHash, ra.Error, rb.Error, aa && ra with { HindsightState2 = null, HindsightState3 = null, HindsightEvents2 = null, HindsightEvents3 = null }
                                                != rb with { HindsightState2 = null, HindsightState3 = null, HindsightEvents2 = null, HindsightEvents3 = null })
                                        {
                                            OutcomeA = ra, OutcomeB = rb,
                                            HindsightV2A = hindsightEval ? ra.OwnWin : null, HindsightV2B = hindsightEval ? rb.OwnWin : null,
                                            HindsightV3A = hindsightEval ? ra.OwnWin : null, HindsightV3B = hindsightEval ? rb.OwnWin : null
                                        };
                                    }
                                    MultiWorldReplicate[] worlds;
                                    bool mismatch = false;
                                    if (batch == null)
                                    {
                                        worlds = new MultiWorldReplicate[reps];
                                        for (int w = 0; w < reps; w++)
                                        {
                                            if (Full()) return;
                                            worlds[w] = PlayWorld(w);
                                            if (worlds[w].AaMismatch && !mismatch)
                                            {
                                                mismatch = true;
                                                Interlocked.Increment(ref aaMismatches);
                                            }
                                        }
                                    }
                                    else
                                    {
                                        if (Full()) return;
                                        worlds = batch.Collect(reps, PlayWorld);
                                        mismatch = worlds.Any(w => w.AaMismatch);
                                        if (mismatch) Interlocked.Increment(ref aaMismatches);
                                    }
                                    var valid = worlds.Where(w => w.ErrorA == null && w.ErrorB == null).ToArray();
                                    bool haveFiniteHindsight = false;
                                    if (hindsightEval && valid.Length > 0)
                                    {
                                        var pending = new List<(int World, bool ArmA, int Horizon, AutoState State, AutoEvent[] Events)>();
                                        foreach (var world in valid)
                                        {
                                            if (world.OutcomeA?.HindsightState2 != null)
                                                pending.Add((world.W, true, 2, world.OutcomeA.HindsightState2, world.OutcomeA.HindsightEvents2));
                                            if (world.OutcomeB?.HindsightState2 != null)
                                                pending.Add((world.W, false, 2, world.OutcomeB.HindsightState2, world.OutcomeB.HindsightEvents2));
                                            if (world.OutcomeA?.HindsightState3 != null)
                                                pending.Add((world.W, true, 3, world.OutcomeA.HindsightState3, world.OutcomeA.HindsightEvents3));
                                            if (world.OutcomeB?.HindsightState3 != null)
                                                pending.Add((world.W, false, 3, world.OutcomeB.HindsightState3, world.OutcomeB.HindsightEvents3));
                                        }
                                        if (pending.Count > 0)
                                        {
                                            var logits = model.EvaluateValues(pending.Select(p => p.State).ToArray(),
                                                pending.Select(p => p.Events).ToArray());
                                            foreach (var item2 in pending.Select((p, i) => (p, i)))
                                            {
                                                var world = worlds[item2.p.World];
                                                if (!float.IsFinite(logits[item2.i]))
                                                {
                                                    world = item2.p.Horizon == 2
                                                        ? (item2.p.ArmA ? world with { HindsightV2A = null } : world with { HindsightV2B = null })
                                                        : (item2.p.ArmA ? world with { HindsightV3A = null } : world with { HindsightV3B = null });
                                                    worlds[item2.p.World] = world;
                                                    continue;
                                                }
                                                double probability = 1.0 / (1.0 + Math.Exp(-logits[item2.i]));
                                                world = item2.p.Horizon == 2
                                                    ? (item2.p.ArmA ? world with { HindsightV2A = probability } : world with { HindsightV2B = probability })
                                                    : (item2.p.ArmA ? world with { HindsightV3A = probability } : world with { HindsightV3B = probability });
                                                worlds[item2.p.World] = world;
                                            }
                                        }
                                        valid = worlds.Where(w => w.ErrorA == null && w.ErrorB == null).ToArray();
                                        haveFiniteHindsight = valid.Any(w => w.HindsightV2A is double v2a && double.IsFinite(v2a) ||
                                            w.HindsightV2B is double v2b && double.IsFinite(v2b) ||
                                            w.HindsightV3A is double v3a && double.IsFinite(v3a) ||
                                            w.HindsightV3B is double v3b && double.IsFinite(v3b));
                                        bool hadMismatch = mismatch;
                                        if (aa)
                                            for (int wi = 0; wi < worlds.Length; wi++)
                                                if (worlds[wi].HindsightV2A != worlds[wi].HindsightV2B ||
                                                    worlds[wi].HindsightV3A != worlds[wi].HindsightV3B)
                                                    worlds[wi] = worlds[wi] with { AaMismatch = true };
                                        mismatch = worlds.Any(w => w.AaMismatch);
                                        if (!hadMismatch && mismatch) Interlocked.Increment(ref aaMismatches);
                                    }
                                    if (valid.Length == 0) Interlocked.Increment(ref noValidWorlds);
                                    else
                                    {
                                        double meanA = valid.Average(w => w.OwnWinA.Value), meanB = valid.Average(w => w.OwnWinB.Value);
                                        var row = new { PairId = id, Seed = seed, GameSeat = gameSeat, Seat = seat, Turn = turn,
                                            OwnTurn = ownTurns[seat], Step = step, Primary = ownDeck.Label, Opponent = oppDeck.Label, Stratum = stratum,
                                            PathA = branchA.ActualPath, PathB = branchB.ActualPath, PlannedPathA = a.Path, PlannedPathB = b.Path,
                                            ReplannedA = branchA.Replanned, ReplannedB = branchB.Replanned,
                                            SemanticMatchesA = branchA.SemanticMatches, SemanticMatchesB = branchB.SemanticMatches,
                                            ValA = valA, ValB = valB, MacroA = macroA, MacroB = macroB,
                                            IsGreedyA = a.IsGreedy, IsGreedyB = b.IsGreedy,
                                            EotHashA = epA.Hash, EotHashB = epB.Hash, EotStateA = eotStateA,
                                            EotEventsA = eotEventsA, EotStateB = eotStateB,
                                            EotEventsB = eotEventsB, WorldPrior = prior, AaCheck = aa,
                                            ValidWorlds = valid.Length, MeanWinA = meanA, MeanWinB = meanB,
                                            DeltaWin = meanA - meanB, AaMismatch = mismatch, Replicates = worlds };
                                        lock (gate)
                                        {
                                            if (!Full())
                                            {
                                                if (captureDiv || hindsightEval)
                                                {
                                                    var json = JsonSerializer.SerializeToNode(row).AsObject();
                                                    if (hindsightEval && haveFiniteHindsight)
                                                    {
                                                        double Mean(IEnumerable<double?> values) => values.Where(v => v.HasValue && double.IsFinite(v.Value)).Select(v => v.Value).DefaultIfEmpty(double.NaN).Average();
                                                        double meanH2A = Mean(valid.Select(w => w.HindsightV2A));
                                                        double meanH2B = Mean(valid.Select(w => w.HindsightV2B));
                                                        double meanH3A = Mean(valid.Select(w => w.HindsightV3A));
                                                        double meanH3B = Mean(valid.Select(w => w.HindsightV3B));
                                                        if (double.IsFinite(meanH2A) && double.IsFinite(meanH2B))
                                                        {
                                                            json["MeanHindsight2A"] = meanH2A;
                                                            json["MeanHindsight2B"] = meanH2B;
                                                            json["DeltaHindsight2"] = meanH2A - meanH2B;
                                                        }
                                                        if (double.IsFinite(meanH3A) && double.IsFinite(meanH3B))
                                                        {
                                                            json["MeanHindsight3A"] = meanH3A;
                                                            json["MeanHindsight3B"] = meanH3B;
                                                            json["DeltaHindsight3"] = meanH3A - meanH3B;
                                                        }
                                                    }
                                                    if (captureDiv)
                                                    {
                                                        json["DivValid"] = div != null;
                                                        if (div != null)
                                                            foreach (var field in JsonSerializer.SerializeToNode(div).AsObject())
                                                                json[field.Key] = field.Value?.DeepClone();
                                                    }
                                                    output.WriteLine(json.ToJsonString());
                                                }
                                                semanticMatchSteps += semanticSteps;
                                                if (semanticSteps > 0) semanticMatchPairs++;
                                                if (replanned) replanPairs++;
                                                pairs++;
                                                collected++;
                                                lastCollected = turn;
                                            }
                                        }
                                    }
                                }
                            }
                            else Interlocked.Increment(ref candidateLt2Skips);
                        }
                        if (slot != null)
                            slot.State = collected > collectedBefore || ownTurns[seat] != slot.TargetOwnTurn
                                ? TrainSlotState.Done : TrainSlotState.RetryNext;
                        if (Full()) break;
                        var chosen = (seat == 1 ? player1 : player2).Choose(game, legal, recordPolicy: false);
                        try
                        {
                            ComboApply(game, trace, legal, chosen);
                        }
                        catch (Exception ex) when (ex is not OutOfMemoryException)
                        {
                            Console.Error.WriteLine($"Outer game seed {seed} gameSeat {gameSeat} step {step}: {ex.ToString().ReplaceLineEndings(" ")}");
                            Interlocked.Increment(ref outerGameErrors);
                            return;
                        }
                    }
                });
            }
            File.Move(partial, outPath, overwrite: true);
        }
        finally
        {
            batch?.Dispose();
            foreach (var model in models) model.Dispose();
            if (File.Exists(partial)) File.Delete(partial);
        }
        Console.WriteLine(JsonSerializer.Serialize(new { pairs, attempts, replay_skips = replaySkips, no_valid_worlds = noValidWorlds,
            candidate_lt2_skips = candidateLt2Skips, force_error_skips = forceErrorSkips,
            force_err_action_unavailable = forceErrActionUnavailable, force_err_actor_changed = forceErrActorChanged,
            force_err_no_end_turn = forceErrNoEndTurn, force_err_terminal_before_eot = forceErrTerminalBeforeEot, force_err_other = forceErrOther,
            aa_endpoint_mismatch_skips = aaEndpointMismatchSkips, same_eot_skips = sameEotSkips,
            sample_mode = sampleMode, min_own_turn = minOwnTurn, max_own_turn = maxOwnTurn, turn_late_bias = turnLateBias,
            replay_mode = replayMode, semantic_match_steps = semanticMatchSteps, semantic_match_pairs = semanticMatchPairs,
            replan_pairs = replanPairs, value_refresh_skips = valueRefreshSkips,
            replicate_errors = errors, outer_game_errors = outerGameErrors, aa_mismatches = aaMismatches, aa_check = aa, div_captured = divCaptured,
            div_skips = divSkips, elapsed_s = timer.Elapsed.TotalSeconds }));
        return aa && (errors != 0 || aaMismatches != 0 || outerGameErrors != 0) ? 1 : 0;
    }
}
