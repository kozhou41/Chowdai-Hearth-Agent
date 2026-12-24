using System.Text.Json;

internal static partial class TurnValueExperiment
{
    // Exercise the production encoder and response reader against a paired test server.
    internal static int AutoStoneWireVerify(string spec, bool tensor = false)
    {
        using var guard = V5PathGuard.Forbid();
        const int count = 36;
        var states = new AutoState[count];
        var histories = new AutoEvent[count][];
        var actions = new AutoAction[count][];
        for (int i = 0; i < count; i++)
        {
            AutoToken Token(string id, int zone, int slot, float active = 1, float kind = 0)
            {
                var attrs = new float[AutoTokAttrDim];
                attrs[0] = active;
                attrs[3] = kind;
                attrs[2] = attrs[9] = attrs[11] = (i + 1) / 32f;
                if (zone == 3 && i % 2 == 0) attrs[9] = -0f;
                return new(id, zone, slot, attrs, ["TAG_406", "Unknown", "TAG_418"], [7, 3, 1]);
            }

            var dense = new float[AutoDenseDim];
            dense[0] = i / 36f;
            dense[76] = 1;
            dense[107] = 2;
            states[i] = new(1, dense, [new("Unknown", 1), new("TAG_418", 2)], [new("TAG_406", 1)],
            [
                Token("TAG_394", 6, 3), Token("TAG_418", 7, 1), Token("Unknown", 3, 7),
                Token("TAG_406", 6, 1), Token("TAG_406", 7, 3), Token("TAG_394", 1, 255),
                Token("GLOBAL_SPELLS_PLAYED", 6, 0), Token("GLOBAL_SPELL_SCHOOLS", 7, 2),
                Token("Unknown", 6, 5), Token("Unknown", 6, 4, kind: 1), Token("Unknown", 6, 2, .5f),
                Token("Unknown", 7, 4), Token("TAG_417", 7, 0), Token("TAG_406", 3, 2)
            ]);
            var own = new AutoEvent(1, 0, 6, true, "TAG_406", "Unknown", 1, new float[6]);
            histories[i] = (i % 4) switch
            {
                0 => [],
                1 => [own, own with { IsOwn = false }],
                2 => [own, own with { EventType = 2 }],
                _ => Enumerable.Repeat(own, 257).ToArray()
            };
            actions[i] =
            [
                new(0, 1, 2, "TAG_394", "TAG_418", 0, 0, true, false, false, false),
                new(11, 14, 3, "TAG_406", "Unknown", 1, 2, true, false, true, true),
                new(5, 0, -1, "", "", -1, 0, false, false, false, false),
                new(3, -7, 8, "Unknown", "TAG_417", 0, 1, false, true, false, false)
            ];
        }
        using var reference = new AutoStoneGpuClient(spec, slimWire: tensor);
        using var actualClient = new AutoStoneGpuClient(spec, slimWire: true,
            ipc: tensor ? new AutoIpc(true, true, 0) : default);
        static void Equal(float a, float b)
        {
            if (BitConverter.SingleToInt32Bits(a) != BitConverter.SingleToInt32Bits(b))
                throw new InvalidDataException($"Wire logit mismatch {a:R} vs {b:R}");
        }
        static void Step((float Value, float[] Policy) a, (float Value, float[] Policy) b)
        {
            Equal(a.Value, b.Value);
            for (int j = 0; j < a.Policy.Length; j++) Equal(a.Policy[j], b.Policy[j]);
        }
        Step(reference.EvaluateStep(states[3], histories[3], actions[3]),
             actualClient.EvaluateStep(states[3], histories[3], actions[3]));
        if (tensor && !actualClient.CanTensor(13)) throw new InvalidOperationException("Tensor SHM was not negotiated.");
        var expected = reference.EvaluateSteps(states, histories, actions);
        var actual = actualClient.EvaluateSteps(states, histories, actions);
        var values = reference.EvaluateValues(states, histories);
        var masked = actualClient.EvaluateValues(states, histories);
        for (int i = 0; i < count; i++)
        {
            Step(expected[i], actual[i]);
            Equal(values[i], masked[i]);
        }
        Console.WriteLine(JsonSerializer.Serialize(new { states = count, passed = true }));
        return 0;
    }
}
