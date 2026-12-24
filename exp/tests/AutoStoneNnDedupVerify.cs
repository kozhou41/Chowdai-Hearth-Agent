using System.Text.Json;
using SabberStoneCore.Model;

internal static partial class TurnValueExperiment
{
    // The paired Python server returns a new serial number for each submitted row.
    // This makes both an unexpected miss and an incorrect hit observable.
    internal static int AutoStoneNnDedupVerify(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("first", "6880000");
        var run = new AutoRun(options, 1);
        const int seat = 1;
        var mock = new SrbMockEvaluator();
        var cfg = FairParameters(options, run, mock, mock, mock);
        var (own, opponent) = run.DeckPair(run.First);
        var (game, trace, step) = FairBoundaries(cfg, own, opponent, run.First, seat, 4)
            .First(p => Seat(p.Game, seat).Opponent.HandZone.Count >= 2);
        bool slim = SrbFlag(options, "slim_wire", false);
        using var client = new AutoStoneGpuClient(V7Required(options, "model"), slim);
        using var other = new AutoStoneGpuClient(V7Required(options, "opp_model"), slim);
        var policy = new AutoStoneSeatPolicy(client, run.First, seat, own, 0, 0, cfg.Search, trace, 0, 1);
        var history = trace.Log(seat).Recent();
        int turn = game.Turn;

        (float Value, float[] Logits) Root(Game source, out AutoState state, out AutoAction[] actions)
        {
            var ctrl = Seat(source, seat);
            var facts = trace.Facts(source, ctrl);
            var tasks = AutoFilterActions(Legal(source, step), facts, ctrl.Choice != null);
            return policy.EvaluateRoot(source, ctrl, facts, tasks, out state, out actions);
        }

        AutoState state;
        AutoAction[] actions;
        float value;
        using (trace.BeginTurnCache(client, turn, seat))
        {
            var root = Root(game, out state, out actions);
            value = client.EvaluateValues([state], [history])[0];
            float original = root.Logits[0];
            root.Logits[0] = -1;
            var changed = FairAdversary(game, seat, own);
            var second = Root(changed, out var hidden, out var legal);
            Require(JsonSerializer.Serialize(state) == JsonSerializer.Serialize(hidden) &&
                actions.SequenceEqual(legal), "Hidden mutation changed the fair observation.");
            Require(root.Value == second.Value && second.Logits[0] == original &&
                client.EvaluateValues([hidden], [history])[0] == value, "Hidden mutation missed the warm cache.");

            var modified = actions.ToArray();
            modified[0] = modified[0] with { HasTarget = !modified[0].HasTarget };
            var batch = client.EvaluateSteps([state, hidden, state], [history, history, history], [actions, legal, modified]);
            Require(batch[0].ValueLogit != root.Value && batch[0].ValueLogit == batch[1].ValueLogit &&
                batch[2].ValueLogit != batch[0].ValueLogit, "Incorrect opcode or action match.");
            batch[0].PolicyLogits[0] = -1;
            Require(batch[1].PolicyLogits[0] != -1 &&
                client.EvaluateSteps([state], [history], [actions])[0].PolicyLogits[0] == batch[1].PolicyLogits[0],
                "A caller mutated a cached or scattered policy.");
        }

        var tasks = Legal(game, step);
        var player = Seat(game, seat);
        var optionsAtRoot = AutoFilterActions(tasks, trace.Facts(game, player), player.Choice != null);
        var recorded = trace.ForkReplay();
        recorded.PolicyStats(optionsAtRoot, 0, 0, null, state, actions);
        recorded.BeforeTask(game, tasks, optionsAtRoot[^1], true);
        var saved = recorded.Steps.Single();
        Require(ReferenceEquals(saved.State, state) && ReferenceEquals(saved.Actions, actions),
            "An unchanged action set was re-encoded.");
        var fallback = trace.ForkReplay();
        fallback.PolicyStats(optionsAtRoot[..^1], 0, 0, null, state, actions[..^1]);
        fallback.BeforeTask(game, tasks, optionsAtRoot[^1], true);
        Require(JsonSerializer.Serialize(fallback.Steps.Single()) == JsonSerializer.Serialize(saved),
            "An appended action reused an outdated root snapshot.");

        bool historyDistinct;
        using (trace.BeginTurnCache(client, turn, seat))
        {
            Require(client.EvaluateValues([state], [history])[0] == value, "Lost a same-turn hit.");
            var pass = new AutoEvent(turn, 0, 6, true, "", "", 0, new float[6]);
            AutoEvent[][] events = [[pass], [pass with { IsOwn = false }], [pass], [pass with { TurnStep = 1 }]];
            var values = client.EvaluateValues([state, state, state, state], events);
            var steps = client.EvaluateSteps([state, state, state, state], events, [actions, actions, actions, actions]);
            Require(values[0] == values[2] && values[0] != values[1] &&
                steps[0].ValueLogit == steps[2].ValueLogit && steps[0].ValueLogit != steps[1].ValueLogit,
                "Incorrect own-EOT match.");
            historyDistinct = values[0] != values[3];
            Require(historyDistinct == (steps[0].ValueLogit != steps[3].ValueLogit), "Inconsistent history match.");
        }

        var ids = new HashSet<float> { value };
        foreach (var (clientSlot, t, actor) in new[] { (client, turn + 1, seat), (client, turn + 1, 2),
            (other, turn + 1, 2), (client, turn + 1, 2), (client, turn, seat) })
        {
            using var scope = trace.BeginTurnCache(clientSlot, t, actor);
            Require(ids.Add(clientSlot.EvaluateValues([state], [history])[0]), "Turn, actor or slot retained a stale row.");
        }
        Console.WriteLine(JsonSerializer.Serialize(new { passed = true, historyDistinct }));
        return 0;

        static void Require(bool ok, string message)
        {
            if (!ok) throw new InvalidOperationException(message);
        }
    }
}
