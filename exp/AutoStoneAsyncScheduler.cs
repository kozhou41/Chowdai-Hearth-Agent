using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.ExceptionServices;

internal static partial class TurnValueExperiment
{
    internal readonly record struct AutoIpc(bool Shm, bool Tensor, int Slots);

    private static AutoStoneAsyncBatcher AutoBatch(Dictionary<string, string> options, int workers, out AutoIpc ipc)
    {
        bool enabled = SrbFlag(options, "async_batch", false);
        int games = V7Int(options, "async_games", 128);
        int target = V7Int(options, "target_batch", 256);
        int idleTarget = V7Int(options, "idle_batch", 0);
        int delay = V7Int(options, "coalesce_us", 1500);
        string transport = options.GetValueOrDefault("ipc", "tcp").ToLowerInvariant();
        string layout = options.GetValueOrDefault("wire_layout", "slim").ToLowerInvariant();
        int slots = V7Int(options, "shm_slots", 2);
        if (games is < 1 or > 2048) throw new ArgumentException("Expected async_games in 1..2048.");
        if (target is < 1 or > 1024) throw new ArgumentException("Expected target_batch in 1..1024.");
        if (idleTarget < 0 || idleTarget > target) throw new ArgumentException("Expected idle_batch in 0..target_batch.");
        if (delay is < 0 or > 1_000_000) throw new ArgumentException("Expected coalesce_us in 0..1000000.");
        if (transport is not ("tcp" or "shm")) throw new ArgumentException("Expected ipc=tcp or shm.");
        if (layout is not ("slim" or "tensor")) throw new ArgumentException("Expected wire_layout=slim or tensor.");
        if (layout == "tensor" && (transport != "shm" || !SrbFlag(options, "slim_wire", false)))
            throw new ArgumentException("wire_layout=tensor requires ipc=shm and slim_wire=1.");
        if (slots is < 2 or > 4) throw new ArgumentException("Expected shm_slots in 2..4.");
        ipc = new(transport == "shm", layout == "tensor", options.ContainsKey("shm_slots") ? slots : 0);
        return enabled ? new AutoStoneAsyncBatcher(games, workers, target, delay, ipc.Shm ? slots : 1, idleTarget) : null;
    }

    // Each game or continuation keeps its synchronous stack, thread-local timing
    // and turn cache. Each runner owns at most one pending request.
    internal sealed class AutoStoneAsyncBatcher : IDisposable
    {
        private readonly record struct Route(string Endpoint, byte Slot, byte Opcode, ushort Mask, ulong Config);

        private sealed class Pending(AutoStoneGpuClient client, ArraySegment<byte> frame, int responseBytes, int rows)
        {
            public readonly AutoStoneGpuClient Client = client;
            public readonly ArraySegment<byte> Frame = frame;
            public readonly int ResponseBytes = responseBytes, Rows = rows;
            public readonly long Queued = Stopwatch.GetTimestamp();
            public readonly TaskCompletionSource<byte[]> Result = new(TaskCreationOptions.RunContinuationsAsynchronously);
        }

        private sealed class Bucket
        {
            public readonly Queue<Pending> Requests = new();
            public int Rows;
        }

        private readonly object gate = new();
        private readonly Dictionary<Route, Bucket> buckets = new();
        private readonly int games, target, idleTarget;
        private readonly long delayTicks;
        private readonly SemaphoreSlim cpu;
        private readonly List<Thread> dispatchers = [];
        private BlockingCollection<(Action<int> Play, int Index)> continuations;
        [ThreadStatic] private static AutoStoneAsyncBatcher running;
        private int active, waiting, inFlight;
        private bool stopping;

        internal AutoStoneAsyncBatcher(int games, int workers, int target, int delayUs, int streams, int idleTarget = 0)
        {
            this.games = games;
            this.target = target;
            this.idleTarget = idleTarget == 0 ? target : idleTarget;
            cpu = new SemaphoreSlim(workers, workers);
            delayTicks = delayUs * Stopwatch.Frequency / 1_000_000;
            try { EnsureStreams(streams); }
            catch { Dispose(); throw; }
        }

        // The server may negotiate a larger ring after the first SHM connection.
        internal void EnsureStreams(int streams)
        {
            lock (gate)
            {
                ObjectDisposedException.ThrowIf(stopping, this);
                for (int i = dispatchers.Count; i < streams; ++i)
                {
                    var thread = new Thread(Dispatch) { IsBackground = true, Name = $"AutoStone IPC {i}" };
                    thread.Start();
                    dispatchers.Add(thread);
                }
            }
        }

        // Keep a rolling window of game indices. A single long match cannot force
        // the rest of the run's serialized records to accumulate in memory.
        internal void Run(int count, Action<int> play, Action<int> publish = null, int maxContinuations = 0)
        {
            var schedule = new object();
            int next = 0, written = 0, runners = Math.Min(count, games);
            var done = publish == null ? null : new bool[count];
            ExceptionDispatchInfo error = null;
            var threads = new List<Thread>(runners);
            var branches = new List<Thread>();
            try
            {
                if (maxContinuations > 0)
                {
                    // A single bounded pool across all roots. Even one root can
                    // fill a batch, without launching a thread for every pair.
                    int size = (int)Math.Min((long)runners * maxContinuations, Math.Min(1024, Math.Max(games, target)));
                    continuations = new(Math.Max(1, size));
                    for (int i = 0; i < size; ++i)
                    {
                        var thread = new Thread(Continue, 512 * 1024) { IsBackground = true, Name = $"AutoStone branch {i}" };
                        thread.Start();
                        branches.Add(thread);
                    }
                }
                for (int i = 0; i < runners; ++i)
                {
                    var thread = new Thread(Work, 512 * 1024) { IsBackground = true, Name = $"AutoStone game {i}" };
                    thread.Start();
                    threads.Add(thread);
                }
            }
            catch (Exception ex) { Fail(ex); }
            foreach (var thread in threads) thread.Join();
            continuations?.CompleteAdding();
            foreach (var thread in branches) thread.Join();
            continuations?.Dispose();
            continuations = null;
            error?.Throw();

            void Fail(Exception ex)
            {
                lock (schedule)
                {
                    error ??= ExceptionDispatchInfo.Capture(ex);
                    Monitor.PulseAll(schedule);
                }
            }

            void Continue()
            {
                running = this;
                foreach (var (execute, index) in continuations.GetConsumingEnumerable())
                {
                    Enter();
                    try { execute(index); }
                    finally { Leave(); }
                }
                running = null;
            }

            void Work()
            {
                running = this;
                try
                {
                    while (true)
                    {
                        int index;
                        lock (schedule)
                        {
                            while (error == null && next < count && publish != null && next - written >= 2 * runners)
                                Monitor.Wait(schedule);
                            if (error != null || next == count) return;
                            index = next++;
                        }
                        Enter();
                        try { play(index); }
                        finally { Leave(); }
                        if (publish == null) continue;
                        lock (schedule)
                        {
                            done[index] = true;
                            while (error == null && written < next && done[written]) publish(written++);
                            Monitor.PulseAll(schedule);
                        }
                    }
                }
                catch (Exception ex) { Fail(ex); }
                finally { running = null; }
            }
        }

        private void Enter()
        {
            lock (gate) active++;
            cpu.Wait();
        }

        private void Leave()
        {
            cpu.Release();
            lock (gate)
            {
                active--;
                if (waiting >= active) Monitor.PulseAll(gate);
            }
        }

        internal void RunContinuations(int count, Action<int> play)
        {
            if (running != this || continuations == null) throw new InvalidOperationException("Missing continuation pool.");
            var join = new object();
            int remaining = count, failed = int.MaxValue;
            ExceptionDispatchInfo error = null;
            Action<int> execute = index =>
            {
                Exception failure = null;
                try { play(index); }
                catch (Exception ex) { failure = ex; }
                lock (join)
                {
                    // Preserve serial refusal/error classification, irrespective of completion order.
                    if (failure != null && index < failed)
                    {
                        failed = index;
                        error = ExceptionDispatchInfo.Capture(failure);
                    }
                    if (--remaining == 0) Monitor.Pulse(join);
                }
            };
            // Both enqueue and join can block. A parent must give up its permit
            // before either, including when async_games >= workers or workers == 1.
            Leave();
            try
            {
                for (int i = 0; i < count; ++i) continuations.Add((execute, i));
                lock (join) while (remaining != 0) Monitor.Wait(join);
            }
            finally { Enter(); }
            error?.Throw();
        }

        // The caller retains its frame until this synchronous wait finishes.
        // The IPC threads own no CPU permits, including when all runners block.
        internal byte[] Submit(AutoStoneGpuClient client, ArraySegment<byte> frame, int responseBytes)
        {
            if (running != this) return client.Exchange(frame);
            var data = frame.AsSpan();
            byte op = data[4];
            var route = new Route(client.Endpoint, data[5], op,
                op >= 12 ? BinaryPrimitives.ReadUInt16LittleEndian(data[8..]) : (ushort)0,
                op >= 12 ? BinaryPrimitives.ReadUInt64LittleEndian(data[10..]) : 0);
            var item = new Pending(client, frame, responseBytes, BinaryPrimitives.ReadUInt16LittleEndian(data[6..]));
            lock (gate)
            {
                ObjectDisposedException.ThrowIf(stopping, this);
                if (!buckets.TryGetValue(route, out var bucket)) buckets.Add(route, bucket = new());
                bucket.Requests.Enqueue(item);
                bucket.Rows += item.Rows;
                waiting++;
                if (bucket.Requests.Count == 1 || op is 4 or 5 || bucket.Rows >= FlushRows || waiting >= active)
                    Monitor.PulseAll(gate);
            }
            cpu.Release();
            try { return item.Result.Task.GetAwaiter().GetResult(); }
            finally
            {
                lock (gate) waiting--;
                if (RolloutProfile.GameTiming.Current is { } timing)
                {
                    long start = Stopwatch.GetTimestamp();
                    cpu.Wait();
                    timing.CpuQueueTicks += Stopwatch.GetTimestamp() - start;
                }
                else cpu.Wait();
            }
        }

        // A longer coalescing window is useful while IPC is busy. Once the
        // GPU drains, prime it with the smaller idle batch. Tail and deadline
        // checks take priority over both thresholds.
        private int FlushRows => inFlight == 0 ? idleTarget : target;

        private List<Pending> Take(List<Pending> batch)
        {
            lock (gate)
            {
                while (true)
                {
                    long now = Stopwatch.GetTimestamp(), deadline = long.MaxValue, oldest = long.MaxValue;
                    Bucket ready = null;
                    foreach (var bucket in buckets.Values)
                    {
                        if (!bucket.Requests.TryPeek(out var first)) continue;
                        long due = first.Queued + delayTicks;
                        deadline = Math.Min(deadline, due);
                        // Oldest eligible queue wins, even under a sustained policy flood.
                        if (first.Queued < oldest && (stopping || waiting >= active || first.Frame[4] is 4 or 5 ||
                            bucket.Rows >= FlushRows || now >= due))
                        {
                            oldest = first.Queued;
                            ready = bucket;
                        }
                    }
                    if (ready != null)
                    {
                        batch.Clear();
                        int rows = 0, bytes = 0, response = 0;
                        while (ready.Requests.TryPeek(out var item))
                        {
                            if (batch.Count > 0 && (rows + item.Rows > Math.Max(512, target) ||
                                bytes + item.Frame.Count > item.Client.FrameLimit ||
                                response + item.ResponseBytes > item.Client.FrameLimit)) break;
                            rows += item.Rows;
                            bytes += item.Frame.Count;
                            response += item.ResponseBytes;
                            batch.Add(ready.Requests.Dequeue());
                            // Delta and clock frames each carry one root for the entire request.
                            if (item.Frame[4] is 4 or 5) break;
                        }
                        ready.Rows -= rows;
                        ++inFlight;
                        return batch;
                    }
                    if (stopping) return null;
                    int ms = deadline == long.MaxValue ? Timeout.Infinite :
                        (int)Math.Ceiling((deadline - now) * 1000.0 / Stopwatch.Frequency);
                    Monitor.Wait(gate, ms);
                }
            }
        }

        private void Dispatch()
        {
            var batch = new List<Pending>();
            while (Take(batch) != null)
            {
                try { Exchange(batch); }
                catch (Exception ex)
                {
                    foreach (var item in batch) item.Result.TrySetException(ex);
                }
                finally
                {
                    batch.Clear();
                    lock (gate)
                        if (--inFlight == 0 && idleTarget < target) Monitor.PulseAll(gate);
                }
            }
        }

        private static void Exchange(List<Pending> batch)
        {
            var first = batch[0];
            if (batch.Count == 1)
            {
                first.Result.SetResult(first.Client.Exchange(first.Frame));
                return;
            }
            int header = first.Frame[4] >= 12 ? 18 : 8; // length, opcode, slot, count, optional slim config
            int rows = 0, bytes = header, expected = 5;
            foreach (var item in batch)
            {
                rows += item.Rows;
                bytes += item.Frame.Count - header;
                expected += item.ResponseBytes - 5;
            }
            byte[] response = null;
            if (first.Client.CanTensor(first.Frame[4]))
            {
                var frames = ArrayPool<ArraySegment<byte>>.Shared.Rent(batch.Count);
                try
                {
                    for (int i = 0; i < batch.Count; ++i) frames[i] = batch[i].Frame;
                    response = first.Client.ExchangeTensor(frames.AsMemory(0, batch.Count), rows);
                }
                finally { ArrayPool<ArraySegment<byte>>.Shared.Return(frames, clearArray: true); }
            }
            if (response == null)
            {
                var buffer = ArrayPool<byte>.Shared.Rent(bytes);
                try
                {
                    first.Frame.AsSpan(0, header).CopyTo(buffer);
                    BinaryPrimitives.WriteInt32BigEndian(buffer, bytes - 4);
                    BinaryPrimitives.WriteUInt16LittleEndian(buffer.AsSpan(6), (ushort)rows);
                    int offset = header;
                    foreach (var item in batch)
                    {
                        item.Frame.AsSpan(header).CopyTo(buffer.AsSpan(offset));
                        offset += item.Frame.Count - header;
                    }
                    response = first.Client.Exchange(new ArraySegment<byte>(buffer, 0, bytes));
                }
                finally { ArrayPool<byte>.Shared.Return(buffer); }
            }

            if (response.Length > 0 && response[0] == 1)
                throw new InvalidDataException($"AutoStone GPU inference failed: {System.Text.Encoding.UTF8.GetString(response.AsSpan(1))}");
            if (response.Length != expected || response[0] != 0 ||
                BinaryPrimitives.ReadInt32LittleEndian(response.AsSpan(1)) != rows)
                throw new InvalidDataException("Invalid AutoStone merged inference response.");
            int start = 5;
            foreach (var item in batch)
            {
                var part = new byte[item.ResponseBytes];
                BinaryPrimitives.WriteInt32LittleEndian(part.AsSpan(1), item.Rows);
                response.AsSpan(start, part.Length - 5).CopyTo(part.AsSpan(5));
                start += part.Length - 5;
                item.Result.SetResult(part);
            }
        }

        public void Dispose()
        {
            lock (gate)
            {
                if (stopping) return;
                stopping = true;
                Monitor.PulseAll(gate);
            }
            foreach (var thread in dispatchers) thread.Join();
            cpu.Dispose();
        }
    }
}
