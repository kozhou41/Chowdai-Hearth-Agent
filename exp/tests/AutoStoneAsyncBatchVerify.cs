using System.Buffers.Binary;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Text.Json;

internal static partial class TurnValueExperiment
{
    internal static int AutoStoneAsyncBatchVerify()
    {
        foreach (var invalid in new[] { "async_batch=2", "async_games=0", "async_games=2049", "ipc=file",
                                       "coalesce_us=-1", "target_batch=0", "target_batch=1025", "idle_batch=-1", "idle_batch=257",
                                       "shm_slots=1", "shm_slots=5", "wire_layout=file", "wire_layout=tensor" })
        {
            try { using var unexpected = AutoBatch(V7Options([invalid]), 1, out _); }
            catch (ArgumentException) { continue; }
            throw new InvalidOperationException($"Accepted {invalid}.");
        }
        using var large = AutoBatch(V7Options(["async_batch=1", "async_games=2048", "target_batch=1024",
            "coalesce_us=1000000", "ipc=shm", "slim_wire=1", "wire_layout=tensor", "shm_slots=4"]),
            2, out var transport);
        Require(transport == new AutoIpc(true, true, 4), "Invalid tensor IPC settings.");

        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(30));
        string spec = $"gpu:127.0.0.1:{((IPEndPoint)listener.LocalEndpoint).Port}/0";
        var counts = new List<int>();
        var server = Echo();
        using var client = new AutoStoneGpuClient(spec);
        using var batcher = new AutoStoneAsyncBatcher(128, 128, 512, 1_000_000, 1);
        int published = 0, rejected = 0;
        using var start = new CountdownEvent(128);
        batcher.Run(128, i =>
        {
            start.Signal();
            start.Wait(timeout.Token);
            Check(i, 12, 0, 4);
        }, index => Require(index == published++, "Out-of-order game publication."));
        Require(counts.SequenceEqual([512]) && published == 128, "128 games did not form one 512-row batch.");

        // One CPU permit, mixed slots, legacy/slim layouts and heterogeneous row counts.
        using var serial = new AutoStoneAsyncBatcher(32, 1, 16, 1500, 1);
        using var serialClient = new AutoStoneGpuClient(spec);
        var mixed = Echo();
        serial.Run(257, i => Check(i, (byte)(2 + (i & 1) + 10 * ((i >> 1) & 1)),
            (byte)((i >> 2) & 1), 1 + i % 5, serial, serialClient));
        serialClient.Dispose();
        mixed.GetAwaiter().GetResult();

        using var bad = new CountdownEvent(16);
        batcher.Run(16, i =>
        {
            bad.Signal();
            bad.Wait(timeout.Token);
            try { Check(i, 3, 7, 1); }
            catch (InvalidDataException) { Interlocked.Increment(ref rejected); }
        });
        Require(rejected == 16, "A bad merged response did not fault every waiting game.");
        var timer = Stopwatch.StartNew();
        batcher.Run(1, i =>
        {
            for (int n = 0; n < 4; n++) Check(i, 13, 0, 1);
        });
        Require(timer.ElapsedMilliseconds < 2000, "Last game paid the one-second coalescing timeout.");
        client.Dispose();
        server.GetAwaiter().GetResult();

        // Keep a second active game outside Submit. Neither the all-waiting
        // rule nor the normal target can flush this first four-row request.
        using var prime = new AutoStoneAsyncBatcher(2, 2, 512, 5_000_000, 1, idleTarget: 4);
        using var primeClient = new AutoStoneGpuClient(spec);
        var primeServer = Echo(4);
        using var active = new CountdownEvent(2);
        using var primed = new ManualResetEventSlim();
        prime.Run(2, i =>
        {
            active.Signal();
            active.Wait(timeout.Token);
            if (i == 0)
            {
                Check(i, 12, 0, 4, prime, primeClient);
                primed.Set();
            }
            else Require(primed.Wait(2000, timeout.Token), "Idle GPU waited for the full target or deadline.");
        });
        primeClient.Dispose();
        primeServer.GetAwaiter().GetResult();

        // Verify the opt-in limit separately from the default-size regression.
        using var wideClient = new AutoStoneGpuClient(spec);
        var wide = Echo(1024);
        using var together = new CountdownEvent(2);
        large.Run(2, i =>
        {
            together.Signal();
            together.Wait(timeout.Token);
            Check(i, 2, 0, 512, large, wideClient);
        });
        wideClient.Dispose();
        wide.GetAwaiter().GetResult();
        Console.WriteLine(JsonSerializer.Serialize(new { passed = true, max_rows = counts.Max(), rejected }));
        return 0;

        // One synthetic four-byte row includes its route, so accidental cross-slot,
        // cross-opcode or cross-config merging is visible to the echo server.
        void Check(int i, byte opcode, byte slot, int rows, AutoStoneAsyncBatcher scheduler = null,
            AutoStoneGpuClient model = null)
        {
            int header = opcode >= 12 ? 18 : 8;
            byte config = scheduler != null && opcode >= 12 ? (byte)((i >> 3) & 1) : (byte)0;
            var frame = new byte[header + 4 * rows];
            BinaryPrimitives.WriteInt32BigEndian(frame, frame.Length - 4);
            frame[4] = opcode;
            frame[5] = slot;
            BinaryPrimitives.WriteUInt16LittleEndian(frame.AsSpan(6), (ushort)rows);
            if (opcode >= 12) frame[10] = config;
            for (int offset = header; offset < frame.Length; offset += 4)
            {
                frame[offset] = opcode;
                frame[offset + 1] = slot;
                frame[offset + 2] = config;
                frame[offset + 3] = (byte)i;
            }
            var payload = (scheduler ?? batcher).Submit(model ?? client, frame, 5 + 4 * rows);
            Require(payload[0] == 0 && BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(1)) == rows &&
                payload.AsSpan(5).SequenceEqual(frame.AsSpan(header)), "Misdirected AutoStone response.");
        }

        async Task Echo(int expectedRows = 0)
        {
            using var connection = await listener.AcceptTcpClientAsync(timeout.Token);
            using var stream = connection.GetStream();
            var length = new byte[4];
            while (await stream.ReadAsync(length.AsMemory(0, 1), timeout.Token) != 0)
            {
                await stream.ReadExactlyAsync(length.AsMemory(1), timeout.Token);
                var data = new byte[BinaryPrimitives.ReadInt32BigEndian(length)];
                await stream.ReadExactlyAsync(data, timeout.Token);
                int rows = BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(2));
                int header = data[0] >= 12 ? 14 : 4;
                Require((expectedRows == 0 ? rows <= 512 : rows == expectedRows) &&
                    data.Length == header + 4 * rows, "Incorrect merged request length.");
                for (int offset = header; offset < data.Length; offset += 4)
                    Require(data[offset] == data[0] && data[offset + 1] == data[1] &&
                        data[offset + 2] == (header == 14 ? data[6] : 0), "Merged incompatible routes.");
                if (expectedRows == 0) counts.Add(rows);
                var result = new byte[9 + rows * 4];
                BinaryPrimitives.WriteInt32BigEndian(result, result.Length - 4);
                BinaryPrimitives.WriteInt32LittleEndian(result.AsSpan(5), data[1] == 7 ? rows + 1 : rows);
                data.AsSpan(header).CopyTo(result.AsSpan(9));
                await stream.WriteAsync(result, timeout.Token);
            }
        }
    }
}
