using System.Diagnostics;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private const string ClockEgg = "\u86cb\u6218";
    private const string ClockMojibakeEgg = "\u94d4\u5b2b\u57ac";
    private const int ClockCensored = 9;
    private static readonly Lazy<AutoSearchOptions> ClockPriorSearch = new(() => AutoSearch(new()));
    private static readonly IReadOnlyDictionary<string, int> EmptyClockDeck = new Dictionary<string, int>();

    internal sealed record ClockDist(double[] Cdf, double Expected, int[] Counts, int ValidWorlds,
        int ErrorWorlds, double ElapsedMs);
    internal sealed record ClockEvalResult(ClockDist Goldfish, ClockDist Survival, double PWinRace, double TotalElapsedMs);

    private static ClockEvalResult EvaluateClocks(Game eot, int seat, ImportedDeck ownDeck, int baseSeed,
        IAutoStoneEvaluator model, ExperimentMeta meta, MetaPlaySettings survivalPolicy, int worlds = 16,
        int horizon = 8, int lethalCap = 1500, Action<string> reportError = null, Game beforeEnd = null,
        int hiddenSecrets = 0)
    {
        using var guard = V5PathGuard.Forbid();
        if (worlds < 1 || horizon is < 1 or > 8 || lethalCap < 1 || seat is < 1 or > 2)
            throw new ArgumentException("Expected positive worlds and lethal_cap, max_turns in 1..8 and seat in 1..2.");
        var total = Stopwatch.StartNew();
        var goldfish = Evaluate(gold: true, 10007);
        var survival = Evaluate(gold: false, 20011);
        return new(goldfish, survival, ClockRace(goldfish.Counts, survival.Counts), total.Elapsed.TotalMilliseconds);

        ClockDist Evaluate(bool gold, int salt)
        {
            var timer = Stopwatch.StartNew();
            var counts = new int[10];
            int active = gold ? seat : 3 - seat;
            for (int w = 0; w < worlds; w++)
            {
                try
                {
                    int seed = Salt(baseSeed, salt, w);
                    int time = eot.State == State.COMPLETE
                        ? Winner(eot) == active ? 0 : ClockCensored
                        : ClockRollout(ClockWorld(eot, seat, ownDeck, seed, beforeEnd, hiddenSecrets), seat, ownDeck, seed, gold,
                            model, meta, survivalPolicy, horizon, lethalCap);
                    counts[time]++;
                }
                catch (Exception error) when (error is not OutOfMemoryException)
                {
                    reportError?.Invoke($"{(gold ? "goldfish" : "survival")} world {w}: {error.GetType().Name}: {error.Message}");
                }
            }
            return ClockDistribution(counts, worlds, timer.Elapsed.TotalMilliseconds);
        }
    }

    private static ClockDist ClockDistribution(int[] counts, int worlds, double elapsed)
    {
        int valid = counts.Sum();
        int cumulative = counts[0];
        var cdf = new double[8];
        for (int i = 0; i < cdf.Length; i++)
        {
            cumulative += counts[i + 1];
            cdf[i] = valid == 0 ? 0 : (double)cumulative / valid;
        }
        double expected = valid == 0 ? ClockCensored : counts.Select((n, i) => (double)n * i).Sum() / valid;
        return new(cdf, expected, counts, valid, worlds - valid, elapsed);
    }

    private static double ClockRace(int[] goldfish, int[] survival)
    {
        double denominator = (double)goldfish.Sum() * survival.Sum();
        if (denominator == 0) return 0;
        double wins = 0;
        int later = 0;
        for (int k = ClockCensored; k >= 0; k--)
        {
            wins += (double)goldfish[k] * later;
            later += survival[k];
        }
        return wins / denominator;
    }

    private static FairBotState ClockFairView(Game source, int seat, int seed, int hiddenSecrets) =>
        FairBotState.Create(source, seat, seed, DeckStyle.Control, new FairOptions
        {
            TrackOwnDeck = true,
            ExplicitOwnDeck = EmptyClockDeck,
            RemoveOpponentSecrets = true,
            MaskOpponentHand = true,
            AdditionalOpponentSecretSlots = hiddenSecrets
        });

    private static Game ClockWorld(Game source, int seat, ImportedDeck ownDeck, int seed, Game beforeEnd = null,
        int hiddenSecrets = 0)
    {
        var view = ClockFairView(source, seat, seed, hiddenSecrets);
        var opponent = Seat(view.FingerprintGame, 3 - seat);
        if (ClockOffersUnavailable(opponent))
        {
            // Look only at projected offers. A fresh pass generates startup choices in the sampled world.
            if (beforeEnd != null)
            {
                var replay = ClockMaterializeWorld(beforeEnd, ClockFairView(beforeEnd, seat, seed, hiddenSecrets), seat, ownDeck, seed);
                var pass = ClockPass(Legal(replay, 0));
                Apply(replay, pass);
                return replay;
            }
            view.FingerprintGame.CancelChoicesForSimulationPass();
        }
        return ClockMaterializeWorld(source, view, seat, ownDeck, seed);
    }

    private static bool ClockOffersUnavailable(Controller chooser)
    {
        bool Missing(int id) => !chooser.Game.IdEntityDic.TryGetValue(id, out var card) || card is Unknown;
        for (var choice = chooser.Choice; choice != null; choice = choice.NextChoice)
            if (choice.Choices == null || choice.Choices.Count == 0 || choice.Choices.Any(Missing)
                || (choice.SourceId > 0 && Missing(choice.SourceId))) return true;
        return false;
    }

    private static Game ClockMaterializeWorld(Game source, FairBotState view, int seat, ImportedDeck ownDeck, int seed)
    {
        var random = new Random(seed);
        var secrets = FairBotState.SecretPool(Seat(view.FingerprintGame, 3 - seat).BaseClass).ToList();
        var samples = new string[view.Facts.OpponentSecretCount];
        for (int i = 0; i < samples.Length && secrets.Count != 0; i++)
        {
            int index = random.Next(secrets.Count);
            samples[i] = secrets[index];
            secrets.RemoveAt(index);
        }
        var game = samples.Length == 0 ? view.FingerprintGame : view.WithOpponentSecrets(samples, 0).FingerprintGame;
        var own = Seat(game, seat);
        ClockMaterializeOwnDeck(Seat(source, seat), own, ownDeck, seed);
        MaterializeFair(game, own.Opponent, random, prior: "pool");
        game.Reseed(seed);
        game.PowerHistory.Full.Clear();
        game.PowerHistory.Last.Clear();
        return game;
    }

    private static void ClockMaterializeOwnDeck(Controller source, Controller own, ImportedDeck ownDeck, int seed)
    {
        if (source.DeckZone.Count != own.DeckZone.Count)
            throw new InvalidOperationException("Clock deck slot count changed during projection.");
        var cards = source.DeckZone.Where(card => card is not Unknown).Select(card => card.Card.Id).ToList();
        own.DeckZone.MaskOrderForFairView();
        var slots = own.DeckZone.Where(card => card is Unknown).OrderBy(card => card.Id).ToArray();
        // Fair projection retains deck actors that are part of an already visible offer.
        foreach (var fixedCard in own.DeckZone.Where(card => card is not Unknown))
            if (!cards.Remove(fixedCard.Card.Id))
                throw new InvalidOperationException("A fixed deck offer is missing from the source deck.");

        var random = new Random(seed);
        if (cards.Count < slots.Length)
        {
            // Candidate worlds can already contain UNKNOWN slots. Fill only those copies from the imported list.
            var fallback = ownDeck.Main.Select(card => card.Id).Order(StringComparer.Ordinal).ToArray();
            if (fallback.Length == 0) throw new InvalidOperationException("No cards in the clock deck prior.");
            var remaining = fallback.ToList();
            var observed = own.HandZone.Where(card => card is not Unknown).Concat(own.BoardZone.Cast<IPlayable>())
                .Concat(own.GraveyardZone).Concat(own.SecretZone).Select(card => card.Card.Id)
                .Concat(own.DeckZone.Where(card => card is not Unknown).Select(card => card.Card.Id)).Concat(cards);
            foreach (string id in observed) remaining.Remove(id);
            while (cards.Count < slots.Length)
            {
                int index = random.Next(remaining.Count == 0 ? fallback.Length : remaining.Count);
                cards.Add(remaining.Count == 0 ? fallback[index] : remaining[index]);
                if (remaining.Count != 0) remaining.RemoveAt(index);
            }
        }
        if (cards.Count != slots.Length) throw new InvalidOperationException("Clock deck slot count changed during projection.");

        cards.Sort(StringComparer.Ordinal);
        for (int i = cards.Count - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (cards[i], cards[j]) = (cards[j], cards[i]);
        }
        for (int i = 0; i < slots.Length; i++)
            ReplaceUnknown(null, own.Game, own, slots[i], cards[i]);
    }

    private static int ClockRollout(Game game, int seat, ImportedDeck ownDeck, int seed, bool gold,
        IAutoStoneEvaluator model, ExperimentMeta meta, MetaPlaySettings survivalPolicy, int horizon, int lethalCap)
    {
        int active = gold ? seat : 3 - seat;
        // A replayed pass can finish at startup before the first decision. Terminal input EOTs are handled above.
        if (game.State == State.COMPLETE) return Winner(game) == active ? 1 : ClockCensored;
        var enemyDeck = gold ? null : SampledRolloutDeck(game, 3 - seat);
        var (deck1, deck2) = seat == 1 ? (ownDeck, enemyDeck) : (enemyDeck, ownDeck);
        var trace = gold ? new AutoMatchTrace(seed, deck1, deck2, PoolBrain, captureOpening: false, privileged: false) : null;
        var prior = gold ? new AutoStoneSeatPolicy(model, seed, seat, ownDeck, 0, 0, ClockPriorSearch.Value,
            trace, 0, 16) : null;
        const int activeCap = 32, forcedCap = 16;
        int activeTurns = 0, lastTurn = -1, turnActions = 0, forcedActions = 0;
        int? lethalTime = null;
        bool isActiveTurn = false, tryLethal = false;

        void ObserveTurn(Game live)
        {
            if (lastTurn == live.Turn) return;
            lastTurn = live.Turn;
            isActiveTurn = live.CurrentPlayer.PlayerId == active;
            turnActions = forcedActions = 0;
            tryLethal = isActiveTurn;
            if (isActiveTurn) activeTurns++;
        }

        int TerminalTime(Game terminal)
        {
            int turn = terminal.Turn;
            int controllerId = terminal.CurrentPlayer.Id;
            if (turn != lastTurn)
            {
                // The engine can advance the turn before settling fatal end-of-turn damage.
                int loserId = Seat(terminal, 3 - active).Id;
                var fatal = terminal.HistoryFacts.Query.HeroFatals()
                    .LastOrDefault(fact => fact.ControllerId == loserId && fact.Turn >= lastTurn);
                if (fatal != null)
                {
                    turn = fatal.Turn;
                    controllerId = fatal.ActiveControllerId;
                }
            }
            bool activeAtEnd = controllerId == Seat(terminal, active).Id;
            int time = activeTurns;
            // A fatal startup can occur before a decision hook observes the new turn.
            if (activeAtEnd && turn != lastTurn) time++;
            if (!activeAtEnd && !gold) time++;
            return time <= horizon ? Math.Max(1, time) : ClockCensored;
        }

        int? ProbeLethal(Game live)
        {
            // Lazy search branches freeze their parent. Keep the rollout game writable.
            var result = LethalSolver.Find(FairBotState.FromSampledWorld(live.CloneExact(history: true), active, DeckStyle.Control), lethalCap);
            if (result.Outcome != LethalOutcome.Found) return null;
            if (result.Line.LastOrDefault()?.Type != PlayerTaskType.END_TURN) return activeTurns;

            // END_TURN can win during either the ending turn or the next turn's startup.
            var replay = live.CloneExact(history: true);
            foreach (var action in result.Line)
            {
                var task = Legal(replay, 0).FirstOrDefault(candidate => action.Equals(BotAction.From(candidate)));
                if (task == null) break;
                Apply(replay, task);
                if (replay.State == State.COMPLETE) break;
            }
            return replay.State == State.COMPLETE && Winner(replay) == active ? TerminalTime(replay) : null;
        }

        bool Stop(Game live, List<PlayerTask> legal)
        {
            ObserveTurn(live);
            if (activeTurns > horizon || (!gold && !isActiveTurn && activeTurns >= horizon)) return true;
            if (!tryLethal || legal[0] is ChooseTask) return false;
            tryLethal = false;
            // An unavailable probe leaves the rest of this turn to the prior.
            lethalTime = gold ? ClockTryGoldfish(() => ProbeLethal(live), () => null) : ProbeLethal(live);
            return lethalTime.HasValue;
        }

        PlayerTask Select(Game live, List<PlayerTask> legal)
        {
            bool pass = !isActiveTurn || turnActions >= activeCap;
            if (pass || (legal[0] is ChooseTask && legal[0].Controller.PlayerId != active))
            {
                var task = ClockPass(legal);
                if (task.PlayerTaskType != PlayerTaskType.END_TURN && ++forcedActions > forcedCap)
                    throw new InvalidOperationException("Clock forced-action limit exceeded for one turn.");
                return task;
            }
            turnActions++;
            return prior == null ? null : ClockTryGoldfish(() => prior.Choose(live, legal, false), () => ClockPass(legal));
        }

        if (gold)
        {
            while (game.State != State.COMPLETE)
            {
                var legal = Legal(game, 0);
                if (Stop(game, legal)) break;
                trace.BeforeDecision(game);
                ComboApply(game, trace, legal, Select(game, legal));
            }
        }
        else
        {
            var checkpoint = game.CloneExact(history: true);
            var decisions = new List<SrbFairDecision>();
            for (int retries = 0; ; retries++)
            {
                int steps = 0;
                bool applying = false, forcedPass = false;
                try
                {
                    MetaPlayMatch(deck1, deck2, seed, meta, active == 1 ? survivalPolicy : null,
                        active == 2 ? survivalPolicy : null, 0, 0, false, false, PoolBrain,
                        initialGame: game, stopBeforeDecision: Stop, allowSearchFallback: true,
                        overrideTask: (live, legal) =>
                        {
                            var task = Select(live, legal);
                            forcedPass = task?.PlayerTaskType == PlayerTaskType.END_TURN;
                            return task;
                        },
                        applyTask: (live, legal, task) =>
                        {
                            if (steps == decisions.Count) decisions.Add(new SrbFairDecision());
                            var decision = decisions[steps];
                            if (decision.Applied != null) task = decision.Applied.Resolve(legal);
                            else
                            {
                                var available = decision.Blocked == null ? legal
                                    : legal.Where(move => !decision.Blocked.Contains(BotAction.From(move))).ToList();
                                if (decision.Blocked?.Contains(BotAction.From(task)) == true)
                                    task = available.FirstOrDefault(move => move.PlayerTaskType == PlayerTaskType.END_TURN)
                                        ?? SrbFastMove(live, available);
                                decision.Applied = BotAction.From(task);
                                decision.HasAlternative = !forcedPass &&
                                    available.Any(move => !decision.Applied.Equals(BotAction.From(move)));
                            }
                            applying = true;
                            Apply(live, task);
                            applying = false;
                            steps++;
                        });
                    break;
                }
                catch (Exception error) when (applying && FairHistory.IsPrivate(error))
                {
                    // The failed task can mutate the game. Replay its prefix and retry the latest
                    // decision with an alternative, which can be the action that opened the choice.
                    int backtrack = steps;
                    while (backtrack >= 0 && !decisions[backtrack].HasAlternative) backtrack--;
                    if (backtrack < 0 || retries >= 32) throw;
                    var decision = decisions[backtrack];
                    (decision.Blocked ??= []).Add(decision.Applied);
                    decision.Applied = null;
                    decisions.RemoveRange(backtrack + 1, decisions.Count - backtrack - 1);
                    game = checkpoint.CloneExact(history: true);
                    activeTurns = turnActions = forcedActions = 0;
                    lastTurn = -1;
                    lethalTime = null;
                    isActiveTurn = tryLethal = false;
                }
            }
        }
        if (lethalTime is int certified) return certified;
        if (game.State != State.COMPLETE || Winner(game) != active) return ClockCensored;
        return TerminalTime(game);
    }

    private static PlayerTask ClockPass(List<PlayerTask> legal) =>
        legal.FirstOrDefault(task => task.PlayerTaskType == PlayerTaskType.END_TURN) ?? legal[0];

    private static T ClockTryGoldfish<T>(Func<T> attempt, Func<T> fallback)
    {
        try { return attempt(); }
        catch (Exception error) when (FairHistory.IsPrivate(error)) { return fallback(); }
    }
}
