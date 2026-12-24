using System.Collections.Concurrent;
using SabberStoneCore.Enums;

internal static partial class TurnValueExperiment
{
    // Fixed world lanes keep the synchronous continuation stack intact. CPU permits
    // are returned while a lane waits for inference, as in PR9.
    private sealed class MultiWorldBatch : IAutoStoneEvaluator, IDisposable
    {
        private sealed record Row(AutoState State, AutoEvent[] Events, AutoAction[] Actions)
        {
            public readonly TaskCompletionSource<(float, float[])> Result = new(TaskCreationOptions.RunContinuationsAsynchronously);
        }

        private readonly AutoStoneGpuClient client;
        private readonly BlockingCollection<Action> jobs;
        private readonly BlockingCollection<Row> requests;
        private readonly SemaphoreSlim cpu;
        private readonly Thread[] lanes, dispatchers;
        private readonly int target;
        private long batches, rows, failedBatches;
        private int peak;

        public static int Setting(string key, int fallback, int min, int max)
        {
            string raw = Environment.GetEnvironmentVariable("MW_" + key);
            if (raw == null) return fallback;
            if (int.TryParse(raw, out int n) && n >= min && n <= max) return n;
            throw new ArgumentException($"MW_{key} must be in {min}..{max}.");
        }

        public MultiWorldBatch(AutoStoneGpuClient client, int laneCount, int workers)
        {
            if (Environment.GetEnvironmentVariable("AUTOSTONE_BENCH_CLIENT_CACHE") == "1")
                throw new ArgumentException("Disable AUTOSTONE_BENCH_CLIENT_CACHE for multiworld batching.");
            this.client = client;
            target = Setting("BATCH", 64, 1, 1024);
            int dispatcherCount = Setting("DISPATCHERS", 2, 1, 8);
            int cpuCount = Setting("CPU", workers, 1, 2048);
            jobs = new(laneCount * 2);
            requests = new(laneCount);
            cpu = new(cpuCount, cpuCount);
            lanes = new Thread[laneCount];
            dispatchers = new Thread[dispatcherCount];
            for (int i = 0; i < dispatchers.Length; i++)
                dispatchers[i] = Start(Dispatch, $"MW inference {i}");
            for (int i = 0; i < lanes.Length; i++)
                lanes[i] = Start(Work, $"MW world {i}");
            Console.Error.WriteLine($"MW enabled lanes={laneCount} batch={target} dispatchers={dispatcherCount} cpu={cpuCount} opcode=3 wait_ms=0");
        }

        private static Thread Start(ThreadStart action, string name)
        {
            var thread = new Thread(action) { IsBackground = true, Name = name };
            thread.Start();
            return thread;
        }

        private void Work()
        {
            foreach (var job in jobs.GetConsumingEnumerable())
            {
                cpu.Wait();
                try { job(); }
                finally { cpu.Release(); }
            }
        }

        public MultiWorldReplicate[] Collect(int count, Func<int, MultiWorldReplicate> play)
        {
            var results = new Task<MultiWorldReplicate>[count];
            for (int w = 0; w < count; w++)
            {
                int index = w;
                var result = new TaskCompletionSource<MultiWorldReplicate>(TaskCreationOptions.RunContinuationsAsynchronously);
                results[w] = result.Task;
                jobs.Add(() =>
                {
                    try { result.SetResult(play(index)); }
                    catch (Exception ex) { result.SetException(ex); }
                });
            }
            // WhenAll waits for every submitted world and returns them in submission order.
            return Task.WhenAll(results).GetAwaiter().GetResult();
        }

        public (float, float[]) EvaluateStep(AutoState state, AutoEvent[] events, AutoAction[] actions)
        {
            var row = new Row(state, events, actions);
            requests.Add(row);
            cpu.Release();
            try { return row.Result.Task.GetAwaiter().GetResult(); }
            finally { cpu.Wait(); }
        }

        private void Dispatch()
        {
            var group = new List<Row>(target);
            foreach (var first in requests.GetConsumingEnumerable())
            {
                group.Clear();
                group.Add(first);
                while (group.Count < target && requests.TryTake(out var row)) group.Add(row);
                Interlocked.Increment(ref batches);
                Interlocked.Add(ref rows, group.Count);
                int old;
                do { old = Volatile.Read(ref peak); }
                while (old < group.Count && Interlocked.CompareExchange(ref peak, group.Count, old) != old);
                try
                {
                    var values = client.EvaluateSteps(group.Select(r => r.State).ToArray(),
                        group.Select(r => r.Events).ToArray(), group.Select(r => r.Actions).ToArray());
                    for (int i = 0; i < group.Count; i++) group[i].Result.SetResult(values[i]);
                }
                catch (Exception ex)
                {
                    Interlocked.Increment(ref failedBatches);
                    // Do not leave a world blocked if the server rejects a batch.
                    foreach (var row in group) row.Result.TrySetException(ex);
                }
            }
        }

        public bool HasClockHead => client.HasClockHead;
        public (float, float[])[] EvaluateSteps(AutoState[] states, AutoEvent[][] events, AutoAction[][] actions) =>
            client.EvaluateSteps(states, events, actions);
        public float[] EvaluateValues(AutoState[] states, AutoEvent[][] events) => client.EvaluateValues(states, events);
        public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask) =>
            client.ChooseMulligan(offered, hasCoin, deckCardIds, ownClass, oppClass, seed, drawsPerMask);

        public void Dispose()
        {
            jobs.CompleteAdding();
            foreach (var lane in lanes) lane.Join();
            requests.CompleteAdding();
            foreach (var dispatcher in dispatchers) dispatcher.Join();
            jobs.Dispose();
            requests.Dispose();
            cpu.Dispose();
            Console.Error.WriteLine($"MW opcode=3 batches={batches} rows={rows} mean={(double)rows / Math.Max(1, batches):F2} max={peak} target={target} failed_batches={failedBatches}");
        }
    }
}
