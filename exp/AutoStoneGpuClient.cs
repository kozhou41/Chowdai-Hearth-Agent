using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Frozen;
using System.IO.MemoryMappedFiles;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using SabberStoneCore.Enums;

internal static partial class TurnValueExperiment
{
    internal interface IAutoStoneEvaluator
    {
        bool HasClockHead => false;
        (float ValueLogit, float[] PolicyLogits) EvaluateStep(AutoState state, AutoEvent[] events, AutoAction[] actions);
        (float ValueLogit, float[] PolicyLogits)[] EvaluateSteps(AutoState[] states, AutoEvent[][] eventHistories, AutoAction[][] actionSets);
        float[] EvaluateValues(AutoState[] states, AutoEvent[][] eventHistories);
        (float[] AdvLogits, float[] ValueLogits) EvaluateDeltaValues(AutoState rootState, AutoEvent[] rootEvents,
            AutoState[] eotStates, AutoEvent[][] eotHistories) =>
            (new float[eotStates.Length], EvaluateValues(eotStates, eotHistories));
        (float[] Adv, float[] Values, float RootGf, float RootSv, float RootPWin, float[] EotGf, float[] EotSv, float[] EotPWin)
            EvaluateDeltaWithClock(AutoState rootState, AutoEvent[] rootEvents, AutoState[] eotStates, AutoEvent[][] eotHistories) =>
            throw new InvalidOperationException("This AutoStone evaluator has no clock head.");
        IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask);
    }

    internal sealed class AutoStoneGpuClient : IAutoStoneEvaluator, IDisposable
    {
        internal const int MaxFrame = 64 * 1024 * 1024;
        private const int MaxShmFrame = 16 * 1024 * 1024;
        private const int MaxTensorFrame = 18 * 1024 * 1024;
        internal int FrameLimit => shm == null ? MaxFrame :
            shm.IsValueCreated && shm.Value.Tensor ? MaxTensorFrame : MaxShmFrame;
        private const int MaxWireEvents = 256, WireEventBytes = 37, WireEventTypeCount = 16;
        private readonly string host;
        private readonly int port;
        private readonly byte slot;
        private readonly ThreadLocal<TcpClient> clients = new(trackAllValues: true);
        private readonly object vocabLock = new();
        private FrozenDictionary<string, int> vocab;
        internal IReadOnlyDictionary<string, int> ShardVocabulary => Vocabulary();
        internal string CheckpointSha256 { get; private set; }
        private readonly bool slimWire;
        private readonly AutoStoneAsyncBatcher batcher;
        private readonly AutoIpc ipc;
        private readonly Lazy<ShmChannel> shm;
        internal string Endpoint { get; }
        private SlimConfig slim;
        internal bool UsesSlimWire => slim != null;
        private ThreadLocal<MemoryStream> frames;
        private bool hasDeltaHead;
        private bool hasClockHead;
        private ThreadLocal<StepCache> stepCaches;
        private int disposed;

        // Each match trace owns one table. A nested synchronous rollout has its own
        // trace and restores the caller's cache when its decision ends.
        internal sealed class TurnCache
        {
            [ThreadStatic] private static TurnCache current;
            private (AutoStoneGpuClient Client, int Turn, int Actor) owner;
            internal readonly Dictionary<WireRowKey, (float, float[])> Rows = new();
            internal readonly MemoryStream Scratch = new();
            internal readonly Dictionary<WireRowKey, int> Pending = new();
            internal readonly List<(WireRowKey Key, int Index, int ActionCount)> Misses = new();
            internal int[] Repeats = [];
            private readonly List<byte[]> pages = new();
            private int page, used;

            // Cache keys must remain byte-exact until this actor's turn ends.
            // Keep small pages for subsequent turns, allowing outliers to expire.
            internal WireRowKey Store(WireRowKey key)
            {
                const int pageSize = 64 * 1024;
                int size = key.Bytes.Length;
                if (size > pageSize) return key.Copy();
                if (used + size > pageSize) { page++; used = 0; }
                if (page >= 8) return key.Copy();
                if (page == pages.Count) pages.Add(new byte[pageSize]);
                var target = pages[page].AsMemory(used, size);
                used += size;
                return key.CopyTo(target);
            }

            internal static TurnCache For(AutoStoneGpuClient client) =>
                current?.owner.Client == client ? current : null;

            internal Scope Enter(AutoStoneGpuClient client, int turn, int actor)
            {
                // Each client has one immutable checkpoint slot and wire configuration.
                if (owner != (client, turn, actor))
                {
                    Rows.Clear();
                    Pending.Clear();
                    Misses.Clear();
                    page = used = 0;
                    owner = (client, turn, actor);
                }
                return new Scope(this);
            }

            internal readonly struct Scope : IDisposable
            {
                private readonly TurnCache previous;
                private readonly bool active;
                internal Scope(TurnCache cache)
                {
                    previous = current;
                    current = cache;
                    active = true;
                }
                public void Dispose()
                {
                    if (active) current = previous;
                }
            }
        }

        public bool HasDeltaHead
        {
            get
            {
                _ = Vocabulary();
                return hasDeltaHead;
            }
        }

        public bool HasClockHead
        {
            get
            {
                _ = Vocabulary();
                return hasClockHead;
            }
        }

        public AutoStoneGpuClient(string spec, bool slimWire = false, AutoStoneAsyncBatcher batcher = null,
            AutoIpc ipc = default)
        {
            if (spec == null || !spec.StartsWith("gpu:", StringComparison.OrdinalIgnoreCase)
                || !Uri.TryCreate("tcp://" + spec[4..], UriKind.Absolute, out var endpoint)
                || string.IsNullOrEmpty(endpoint.Host) || endpoint.Port <= 0
                || endpoint.UserInfo.Length != 0 || endpoint.Query.Length != 0 || endpoint.Fragment.Length != 0
                || !byte.TryParse(endpoint.AbsolutePath.AsSpan(1), out slot))
                throw new ArgumentException("Expected gpu:HOST:PORT/SLOT with SLOT in 0..255.", nameof(spec));
            host = endpoint.DnsSafeHost;
            port = endpoint.Port;
            Endpoint = endpoint.Authority;
            this.slimWire = slimWire;
            this.batcher = batcher;
            this.ipc = ipc;
            if (ipc.Shm)
            {
                if (!OperatingSystem.IsWindows() || !endpoint.IsLoopback)
                    throw new ArgumentException("ipc=shm requires a local Windows GPU server.");
                shm = new(() => new ShmChannel(this));
            }
        }

        private TcpClient Connect()
        {
            var client = new TcpClient { NoDelay = true, SendTimeout = 120_000, ReceiveTimeout = 120_000 };
            try
            {
                using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(120));
                client.ConnectAsync(host, port, timeout.Token).AsTask().GetAwaiter().GetResult();
                return client;
            }
            catch
            {
                client.Dispose();
                throw;
            }
        }

        private byte[] Request(Action<BinaryWriter> encode, long responseFloats = 0)
        {
            ObjectDisposedException.ThrowIf(disposed != 0, this);
            using var singleUse = frames == null ? new MemoryStream() : null;
            var frame = singleUse ?? frames.Value;
            frame.SetLength(0);
            frame.Position = sizeof(uint);
            using (var writer = new BinaryWriter(frame, Encoding.UTF8, leaveOpen: true)) encode(writer);
            long length = frame.Length - sizeof(uint);
            if (length > MaxFrame) throw new InvalidDataException("AutoStone GPU request exceeds the frame limit.");
            var bytes = frame.GetBuffer();
            BinaryPrimitives.WriteUInt32BigEndian(bytes, (uint)length);
            byte opcode = bytes[sizeof(uint)];
            using var timing = opcode == 0 ? default : MeasureGpuRpc();
            var encoded = new ArraySegment<byte>(bytes, 0, (int)frame.Length);
            if (opcode != 0)
                RolloutProfile.GameTiming.Current?.AddSubmittedRows(opcode,
                    BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(sizeof(uint) + 2)));
            if (opcode == 0 || (batcher == null && (opcode != 11 || !CanTensor(13))))
                return Exchange(encoded);

            // Single and batched policy frames have identical rows. Keep the original turn cache key.
            bool single = opcode is 1 or 11;
            if (single)
            {
                bytes[4] += 2;
                BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(6), 1);
            }
            var response = batcher == null ? Exchange(encoded) :
                batcher.Submit(this, encoded, checked((int)(5 + responseFloats * sizeof(float))));
            if (!single || response[0] != 0) return response;
            if (response.Length < 5 || BinaryPrimitives.ReadInt32LittleEndian(response.AsSpan(1)) != 1)
                throw new InvalidDataException("AutoStone GPU returned the wrong number of steps.");
            response[4] = 0; // Replace the batch count with the single-step status byte.
            return response[4..];
        }

        private static byte[] TcpExchange(TcpClient client, ArraySegment<byte> frame)
        {
            var stream = client.GetStream();
            stream.Write(frame.AsSpan());
            Span<byte> header = stackalloc byte[sizeof(uint)];
            stream.ReadExactly(header);
            uint size = BinaryPrimitives.ReadUInt32BigEndian(header);
            if (size is 0 or > MaxFrame)
                throw new InvalidDataException("Invalid AutoStone GPU response frame length.");
            var payload = new byte[size];
            stream.ReadExactly(payload);
            return payload;
        }

        internal byte[] Exchange(ArraySegment<byte> frame)
        {
            ObjectDisposedException.ThrowIf(disposed != 0, this);
            if (shm != null && frame[4] != 0)
            {
                if (CanTensor(frame[4]))
                {
                    var result = ExchangeTensor(new[] { frame }, BinaryPrimitives.ReadUInt16LittleEndian(frame.AsSpan(6)));
                    if (result != null) return result;
                }
                return shm.Value.Exchange(frame.Slice(4));
            }
            for (int attempt = 0; ; attempt++)
            {
                try
                {
                    return TcpExchange(clients.Value ??= Connect(), frame);
                }
                catch (Exception error) when (error is IOException or SocketException or OperationCanceledException)
                {
                    ResetConnection();
                    if (attempt == 1) throw;
                }
                catch (InvalidDataException)
                {
                    ResetConnection();
                    throw;
                }
            }
        }

        private void ResetConnection()
        {
            clients.Value?.Dispose();
            clients.Value = null;
        }

        internal bool CanTensor(byte opcode) => ipc.Tensor && (opcode is 12 or 13) && shm.Value.Tensor;

        internal byte[] ExchangeTensor(ReadOnlyMemory<ArraySegment<byte>> frames, int rows)
        {
            var request = new TensorRequest(frames, rows);
            return request.Fits() ? shm.Value.Exchange(default, request) : null;
        }

        // HPT1 transposes the already masked slim cache keys into a pooled
        // column buffer for one write to the mapped cell.
        private sealed class TensorRequest(ReadOnlyMemory<ArraySegment<byte>> frames, int rows)
        {
            private const int Header = 24, SlimHeader = 18, Dense = AutoDenseDim * 4;
            private const int CardBytes = 8, TokenBytes = 6 + AutoTokAttrDim * 4 + AutoMaxComp * 5;
            private const int ActionBytes = 5 * 2 + 2 * 4 + 4 * 4;
            private static readonly byte[] Ones = Enumerable.Repeat((byte)1, 64).ToArray();
            private readonly bool policy = frames.Span[0][4] == 13;
            private int cards, tokens, actions;

            internal int Bytes => Header + rows * (5 + Dense + 2 * CardBytes * cards +
                (TokenBytes + 1) * tokens + (ActionBytes + 1) * actions);

            // Measure only the four variable-length columns. The original frames
            // remain owned by blocked submitters until their response arrives.
            internal bool Fits()
            {
                if (rows is < 1 or > 1024) return false;
                foreach (var frame in frames.Span)
                {
                    ReadOnlySpan<byte> body = frame.AsSpan(SlimHeader);
                    int count = BinaryPrimitives.ReadUInt16LittleEndian(frame.AsSpan(6));
                    for (int i = 0; i < count; i++)
                    {
                        body = body[(1 + Dense)..];
                        if (!Measure(ref body, CardBytes, ref cards) || !Measure(ref body, CardBytes, ref cards) ||
                            !Measure(ref body, TokenBytes, ref tokens) ||
                            (policy && !Measure(ref body, ActionBytes, ref actions))) return false;
                    }
                    if (!body.IsEmpty) throw new InvalidDataException("Invalid AutoStone slim row length.");
                }
                return true;

                static bool Measure(ref ReadOnlySpan<byte> body, int bytes, ref int width)
                {
                    int length = BinaryPrimitives.ReadInt32LittleEndian(body);
                    if ((uint)length > 64) return false;
                    width = Math.Max(width, length);
                    body = body[(4 + length * bytes)..];
                    return true;
                }
            }

            internal void Write(MemoryMappedViewAccessor view, long start)
            {
                int bytes = Bytes;
                var rented = ArrayPool<byte>.Shared.Rent(bytes);
                try
                {
                    Transpose(rented);
                    view.WriteArray(start, rented, 0, bytes);
                }
                finally { ArrayPool<byte>.Shared.Return(rented); }
            }

            private void Transpose(byte[] buffer)
            {
                var header = buffer.AsSpan(0, Header);
                frames.Span[0].AsSpan(4, 14).CopyTo(header);
                header[0] += 10; // 22 value, 23 policy
                BinaryPrimitives.WriteUInt16LittleEndian(header[2..], (ushort)rows);
                BinaryPrimitives.WriteUInt16LittleEndian(header[14..], (ushort)cards);
                BinaryPrimitives.WriteUInt16LittleEndian(header[16..], (ushort)tokens);
                BinaryPrimitives.WriteUInt16LittleEndian(header[18..], (ushort)actions);
                "HPT1"u8.CopyTo(header[20..]);

                int row = 0, column = 0;
                foreach (var frame in frames.Span)
                {
                    ReadOnlySpan<byte> body = frame.AsSpan(SlimHeader);
                    while (!body.IsEmpty)
                    {
                        var lengths = buffer.AsSpan(Header + row * 4, 4);
                        column = Header + 4 * rows;
                        Copy(ref body, 1, 1, 1); // dense_meta
                        Copy(ref body, 1, 1, Dense);
                        for (int i = 0; i < 2; i++)
                        {
                            int count = lengths[i] = Length(ref body);
                            Copy(ref body, count, cards, 4); // IDs
                            Copy(ref body, count, cards, 4); // counts
                        }
                        int t = lengths[2] = Length(ref body);
                        Copy(ref body, t, tokens, 4);
                        Copy(ref body, t, tokens, 1); // zone
                        Copy(ref body, t, tokens, 1); // slot
                        Copy(ref body, t, tokens, AutoTokAttrDim * 4);
                        Copy(ref body, t, tokens, AutoMaxComp * 4);
                        Copy(ref body, t, tokens, AutoMaxComp);
                        Column(Ones.AsSpan(0, t), tokens);
                        lengths[3] = 0;
                        if (policy)
                        {
                            int a = lengths[3] = Length(ref body);
                            Copy(ref body, a, actions, 5 * 2);
                            Copy(ref body, a, actions, 2 * 4);
                            Copy(ref body, a, actions, 4 * 4);
                            Column(Ones.AsSpan(0, a), actions);
                        }
                        row++;
                    }
                }
                if (row != rows || column != Bytes) throw new InvalidDataException("Invalid AutoStone tensor dimensions.");

                static byte Length(ref ReadOnlySpan<byte> body)
                {
                    int n = BinaryPrimitives.ReadInt32LittleEndian(body);
                    body = body[4..];
                    return checked((byte)n);
                }

                void Copy(ref ReadOnlySpan<byte> source, int n, int width, int size)
                {
                    Column(source[..(n * size)], width * size);
                    source = source[(n * size)..];
                }

                void Column(ReadOnlySpan<byte> source, int stride)
                {
                    var destination = buffer.AsSpan(column + row * stride, stride);
                    source.CopyTo(destination);
                    destination[source.Length..].Clear();
                    column += rows * stride;
                }
            }
        }

        // One process-local channel per client. Publish one request per cell, consume in sequence.
        // Events can coalesce, so the cell header is the authority, even before WaitOne.
        private sealed class ShmChannel : IDisposable
        {
            private const int Header = 16, TimeoutMs = 120_000;
            private static readonly uint RequestMagic = BinaryPrimitives.ReadUInt32LittleEndian("HPRQ"u8);
            private static readonly uint ResponseMagic = BinaryPrimitives.ReadUInt32LittleEndian("HPRS"u8);
            private readonly TcpClient lease;
            private readonly MemoryMappedViewAccessor view;
            private readonly EventWaitHandle request, response;
            private readonly int capacity, slots;
            private readonly SemaphoreSlim cells;
            internal readonly bool Tensor;
            private readonly object reserve = new(), publish = new(), consume = new();
            private long writing = 1, published = 1, reading = 1;
            private volatile bool failed;

            public ShmChannel(AutoStoneGpuClient owner)
            {
                if (!OperatingSystem.IsWindows()) throw new PlatformNotSupportedException();
                try
                {
                    lease = owner.Connect();
                    var options = new Dictionary<string, object> { ["op"] = "shm_open", ["slot"] = owner.slot, ["version"] = 1 };
                    if (owner.ipc.Tensor && owner.slim != null) options.Add("tensor", true);
                    if (owner.ipc.Slots != 0) options.Add("slots", owner.ipc.Slots);
                    var json = JsonSerializer.SerializeToUtf8Bytes(options);
                    var frame = new byte[5 + json.Length];
                    BinaryPrimitives.WriteInt32BigEndian(frame, 1 + json.Length);
                    json.CopyTo(frame, 5);
                    var payload = TcpExchange(lease, frame);
                    if (payload[0] != 0) throw new InvalidDataException("Invalid AutoStone SHM handshake.");
                    using var reply = JsonDocument.Parse(payload.AsMemory(1));
                    var info = reply.RootElement;
                    if (info.TryGetProperty("error", out var error))
                        throw new InvalidDataException($"AutoStone SHM open failed: {error.GetString()}");
                    string name = info.GetProperty("name").GetString();
                    capacity = info.GetProperty("capacity").GetInt32();
                    slots = info.TryGetProperty("slots", out var size) ? size.GetInt32() : 2;
                    Tensor = info.TryGetProperty("tensor", out var tensor) && tensor.GetBoolean();
                    if (info.GetProperty("version").GetInt32() != 1 || slots is < 2 or > 4 ||
                        (Tensor && !options.ContainsKey("tensor")) || capacity != (Tensor ? MaxTensorFrame : MaxShmFrame) ||
                        name == null || !System.Text.RegularExpressions.Regex.IsMatch(name,
                            @"\ALocal\\HearthPilot_[0-9]{1,10}_[0-9a-fA-F]{32}\z"))
                        throw new InvalidDataException("Invalid AutoStone SHM channel parameters.");
                    using var mapping = MemoryMappedFile.OpenExisting(name, MemoryMappedFileRights.ReadWrite);
                    cells = new SemaphoreSlim(slots, slots);
                    view = mapping.CreateViewAccessor(0, (long)slots * (Header + capacity));
                    request = EventWaitHandle.OpenExisting(name + "_req");
                    response = EventWaitHandle.OpenExisting(name + "_resp");
                    owner.batcher?.EnsureStreams(slots);
                }
                catch
                {
                    Dispose();
                    throw;
                }
            }

            public byte[] Exchange(ArraySegment<byte> payload, TensorRequest tensor = null)
            {
                int bytes = tensor?.Bytes ?? payload.Count;
                if (bytes > capacity) throw new InvalidDataException("AutoStone SHM frame too large.");
                if (!cells.Wait(TimeoutMs)) throw new TimeoutException("AutoStone SHM queue timeout.");
                try
                {
                    long seq, offset;
                    lock (reserve)
                    {
                        if (failed) throw new IOException("AutoStone SHM channel closed.");
                        seq = writing++;
                        offset = ((seq - 1) % slots) * (Header + capacity);
                        if (view.ReadUInt32(offset) != 0) throw new InvalidDataException("Busy AutoStone SHM cell.");
                    }
                    // Writers own disjoint cells. Only the magic word exposes a
                    // request to the listener, which requires contiguous sequences.
                    if (tensor == null) view.WriteArray(offset + Header, payload.Array, payload.Offset, bytes);
                    else tensor.Write(view, offset + Header);
                    view.Write(offset + 4, seq);
                    view.Write(offset + 12, bytes);
                    lock (publish)
                    {
                        while (!failed && published != seq)
                            if (!Monitor.Wait(publish, TimeoutMs))
                                throw new TimeoutException("AutoStone SHM request order timeout.");
                        if (failed) throw new IOException("AutoStone SHM channel closed.");
                        Thread.MemoryBarrier();
                        view.Write(offset, RequestMagic);
                        request.Set();
                        published++;
                        Monitor.PulseAll(publish);
                    }
                    lock (consume)
                    {
                        while (!failed && reading != seq)
                            if (!Monitor.Wait(consume, TimeoutMs))
                                throw new TimeoutException("AutoStone SHM response order timeout.");
                        if (failed) throw new IOException("AutoStone SHM channel closed.");
                        long deadline = Environment.TickCount64 + TimeoutMs;
                        while (view.ReadUInt32(offset) != ResponseMagic)
                        {
                            if (Environment.TickCount64 >= deadline)
                                throw new TimeoutException("AutoStone SHM response timeout.");
                            if (!response.WaitOne(500) && (failed || lease.Client.Poll(0, SelectMode.SelectRead)))
                                throw new EndOfStreamException("AutoStone SHM server disconnected.");
                        }
                        Thread.MemoryBarrier();
                        int size = view.ReadInt32(offset + 12);
                        if (view.ReadInt64(offset + 4) != seq || size < 1 || size > capacity)
                            throw new InvalidDataException("Invalid AutoStone SHM response sequence or size.");
                        var result = new byte[size];
                        view.ReadArray(offset + Header, result, 0, size);
                        view.Write(offset, 0);
                        reading++;
                        Monitor.PulseAll(consume);
                        return result;
                    }
                }
                catch
                {
                    failed = true;
                    try { lease.Close(); }
                    finally
                    {
                        lock (publish) Monitor.PulseAll(publish);
                        lock (consume) Monitor.PulseAll(consume);
                    }
                    throw;
                }
                finally { cells.Release(); }
            }

            public void Dispose()
            {
                lease?.Dispose();
                request?.Dispose();
                response?.Dispose();
                view?.Dispose();
                cells?.Dispose();
            }
        }

        private sealed record SlimConfig(byte Version, bool MaskEot, ulong ConfigId, FrozenSet<int> Global, FrozenSet<int> Eot)
        {
            public static SlimConfig Read(JsonElement root)
            {
                if (!root.TryGetProperty("history_mode", out var history) || history.ValueKind != JsonValueKind.String ||
                    !history.ValueEquals("none") || !root.TryGetProperty("slim_config_id", out var configId) ||
                    !root.TryGetProperty("eot_mask_version", out var version) ||
                    !root.TryGetProperty("mask_eot_dead_features", out var mask) ||
                    !root.TryGetProperty("tag406_id", out var tag) ||
                    !root.TryGetProperty("global_strip_ids", out var globalIds) ||
                    !root.TryGetProperty("eot_strip_ids", out var eotIds))
                    return null;
                int v = version.GetInt32();
                if (v is < 1 or > 3) return null;
                var global = globalIds.EnumerateArray().Select(id => id.GetInt32()).ToFrozenSet();
                var eot = eotIds.EnumerateArray().Select(id => id.GetInt32()).ToHashSet();
                int tag406 = tag.GetInt32();
                if (tag406 > 0) eot.Add(tag406);
                if (v >= 2) eot.UnionWith(global);
                return new((byte)v, mask.GetBoolean(), configId.GetUInt64(), global, eot.ToFrozenSet());
            }
        }

        private FrozenDictionary<string, int> LoadVocab()
        {
            var payload = Request(w =>
            {
                w.Write((byte)0);
                w.Write(JsonSerializer.SerializeToUtf8Bytes(new { op = "vocab", slot }));
            });
            if (payload[0] != 0) throw new InvalidDataException("Invalid AutoStone GPU control response.");
            using var json = JsonDocument.Parse(payload.AsMemory(1));
            if (json.RootElement.TryGetProperty("error", out var error))
                throw new InvalidDataException($"AutoStone GPU vocabulary failed: {error.GetString()}");
            if (json.RootElement.TryGetProperty("dense_dim", out _) &&
                (!Matches("dense_dim", AutoDenseDim) || !Matches("tok_attr_dim", AutoTokAttrDim) ||
                 !Matches("max_comp", AutoMaxComp)))
                throw new InvalidDataException($"AutoStone GPU slot {slot} has an incompatible wire format. " +
                    $"V8.2 requires dense_dim={AutoDenseDim}, tok_attr_dim={AutoTokAttrDim}, max_comp={AutoMaxComp}.");
            if (json.RootElement.TryGetProperty("checkpoint_sha256", out var digest))
                CheckpointSha256 = digest.GetString();
            hasDeltaHead = json.RootElement.TryGetProperty("has_delta_head", out var delta) && delta.ValueKind == JsonValueKind.True;
            hasClockHead = json.RootElement.TryGetProperty("has_clock_head", out var clock) && clock.ValueKind == JsonValueKind.True;
            var ids = json.RootElement.GetProperty("vocab").Deserialize<Dictionary<string, int>>()
                ?? throw new InvalidDataException("Missing AutoStone GPU vocabulary.");
            if (slimWire && BitConverter.IsLittleEndian) slim = SlimConfig.Read(json.RootElement);
            if (slim != null || batcher != null)
                frames = new ThreadLocal<MemoryStream>(() => new MemoryStream());
            if (Environment.GetEnvironmentVariable("AUTOSTONE_BENCH_CLIENT_CACHE") == "1"
                && json.RootElement.TryGetProperty("static_weights", out var fixedWeights) && fixedWeights.ValueKind == JsonValueKind.True
                && json.RootElement.TryGetProperty("history_mode", out var history)
                && history.ValueKind == JsonValueKind.String && history.ValueEquals("none"))
                stepCaches = new ThreadLocal<StepCache>(() => new StepCache(), trackAllValues: true);
            return ids.ToFrozenDictionary(StringComparer.Ordinal);

            bool Matches(string name, int expected) => json.RootElement.TryGetProperty(name, out var field) &&
                field.ValueKind == JsonValueKind.Number && field.TryGetInt32(out int actual) && actual == expected;
        }

        private FrozenDictionary<string, int> Vocabulary()
        {
            ObjectDisposedException.ThrowIf(disposed != 0, this);
            var cached = Volatile.Read(ref vocab);
            if (cached != null) return cached;
            lock (vocabLock)
            {
                if (vocab == null) Volatile.Write(ref vocab, LoadVocab());
                return vocab;
            }
        }

        private static int VocabId(FrozenDictionary<string, int> ids, string cardId) =>
            !string.IsNullOrEmpty(cardId) && ids.TryGetValue(cardId, out int id) ? id : 0;

        private static void WriteFloats(BinaryWriter writer, float[] values, int count, bool bulk = false)
        {
            if (values.Length != count) throw new InvalidDataException($"Expected {count} floats.");
            if (bulk && BitConverter.IsLittleEndian) writer.Write(MemoryMarshal.AsBytes(values.AsSpan()));
            else foreach (float value in values) writer.Write(value);
        }

        private static void WriteCounts(BinaryWriter w, CountAtom[] items, FrozenDictionary<string, int> ids)
        {
            w.Write(items.Length);
            foreach (var item in items) w.Write(VocabId(ids, item.Id));
            foreach (var item in items) w.Write((float)item.Count);
        }

        private static void WriteStateFields(BinaryWriter w, AutoState state, FrozenDictionary<string, int> ids, bool bulk = false)
        {
            WriteFloats(w, state.Dense128, AutoDenseDim, bulk);
            WriteCounts(w, state.OwnDeck, ids);
            WriteCounts(w, state.OppPlayed, ids);
            w.Write(state.Tokens.Length);
            foreach (var token in state.Tokens) w.Write(VocabId(ids, token.CardId));
            foreach (var token in state.Tokens) w.Write((byte)token.Zone);
            foreach (var token in state.Tokens) w.Write((byte)token.Slot);
            foreach (var token in state.Tokens) WriteFloats(w, token.Attrs, AutoTokAttrDim, bulk);
            foreach (var token in state.Tokens)
                for (int i = 0; i < AutoMaxComp; i++)
                    w.Write(token.CompIds is { } components && i < components.Length ? VocabId(ids, components[i]) : 0);
            foreach (var token in state.Tokens)
                for (int i = 0; i < AutoMaxComp; i++)
                    w.Write((byte)(token.CompRoles is { } roles && i < roles.Length ? roles[i] : 0));
        }

        private static void WriteState(BinaryWriter w, AutoState state, AutoEvent[] events, FrozenDictionary<string, int> ids)
        {
            WriteStateFields(w, state, ids);
            var recent = events.AsSpan(Math.Max(0, events.Length - MaxWireEvents));
            w.Write(recent.Length);
            foreach (var ev in recent) w.Write(VocabId(ids, ev.SourceCardId));
            foreach (var ev in recent) w.Write(VocabId(ids, ev.TargetCardId));
            foreach (var ev in recent)
            {
                w.Write((byte)ev.EventType);
                w.Write((byte)(ev.IsOwn ? 1 : 0));
                w.Write((byte)ev.TargetSide);
                w.Write((byte)Math.Clamp(ev.TurnStep, 0, 15));
                w.Write((byte)Math.Clamp(ev.Turn, 0, 63));
            }
            foreach (var ev in recent) WriteFloats(w, ev.Delta6, 6);
        }

        private static int ValidateOmittedHistory(AutoEvent[] events, FrozenDictionary<string, int> ids)
        {
            if (events == null) throw new InvalidDataException("Missing AutoStone event history.");
            var recent = events.AsSpan(Math.Max(0, events.Length - MaxWireEvents));
            foreach (var ev in recent)
            {
                if (ev == null || (uint)ev.EventType >= WireEventTypeCount || (uint)ev.TargetSide >= 7
                    || ev.Delta6 is not { Length: 6 }
                    || (uint)VocabId(ids, ev.SourceCardId) > (uint)ids.Count
                    || (uint)VocabId(ids, ev.TargetCardId) > (uint)ids.Count)
                    throw new InvalidDataException("Invalid AutoStone event history.");
                foreach (float delta in ev.Delta6)
                    if (!float.IsFinite(delta)) throw new InvalidDataException("Nonfinite AutoStone event delta.");
            }
            return recent.Length;
        }

        private static BinaryReader ReadResponse(byte[] payload, int headerSize, long expectedCount)
        {
            if (payload[0] == 1)
                throw new InvalidDataException($"AutoStone GPU inference failed: {Encoding.UTF8.GetString(payload.AsSpan(1))}");
            if (payload[0] != 0 || payload.Length != headerSize + (long)expectedCount * sizeof(float))
                throw new InvalidDataException("Invalid AutoStone GPU inference response.");
            return new BinaryReader(new MemoryStream(payload, 1, payload.Length - 1, writable: false));
        }

        private static float[] ReadLogits(BinaryReader reader, int expectedCount)
        {
            if (reader.ReadInt32() != expectedCount)
                throw new InvalidDataException("AutoStone GPU returned the wrong number of logits.");
            return ReadRawLogits(reader, expectedCount);
        }

        private static float[] ReadRawLogits(BinaryReader reader, int expectedCount)
        {
            var logits = new float[expectedCount];
            for (int i = 0; i < logits.Length; i++) logits[i] = ReadLogit(reader);
            return logits;
        }

        private static float ReadLogit(BinaryReader reader)
        {
            float value = reader.ReadSingle();
            if (!float.IsFinite(value)) throw new InvalidDataException("AutoStone GPU returned a nonfinite logit.");
            return value;
        }

        private byte WireOpcode(byte opcode) => slim == null ? opcode : (byte)(opcode + 10);

        private static bool IsOwnEot(AutoEvent[] events) =>
            events is { Length: > 0 } && events[^1].EventType == 6 && events[^1].IsOwn;

        private void WriteHeader(BinaryWriter w, byte opcode, int count)
        {
            w.Write(WireOpcode(opcode));
            w.Write(slot);
            w.Write((ushort)count);
            if (slim == null) return;
            w.Write(slim.Version);
            w.Write(slim.MaskEot);
            w.Write(slim.ConfigId);
        }

        private void WriteRow(BinaryWriter w, AutoState state, AutoEvent[] events, AutoAction[] actions = null)
        {
            if (slim == null)
            {
                WriteState(w, state, events, vocab);
                if (actions != null) WriteActions(w, actions, vocab);
                return;
            }

            var tokens = state.Tokens;
            if (tokens.Length > short.MaxValue || state.OwnDeck.Length > ushort.MaxValue ||
                state.OppPlayed.Length > ushort.MaxValue || actions?.Length > ushort.MaxValue ||
                state.Dense128.Length != AutoDenseDim)
                throw new InvalidDataException("Invalid slim AutoStone state dimensions.");
            bool ownEot = IsOwnEot(events);
            bool mask = actions == null && slim.MaskEot && ownEot;
            w.Write((byte)(ownEot ? 3 : 1)); // premasked, is_own_eot
            if (mask)
            {
                Span<float> dense = stackalloc float[AutoDenseDim];
                state.Dense128.CopyTo(dense);
                dense[76] = 0;
                if (slim.Version >= 2) dense[107] = 0;
                w.Write(MemoryMarshal.AsBytes(dense));
            }
            else WriteFloats(w, state.Dense128, AutoDenseDim, bulk: true);
            WriteCounts(w, state.OwnDeck, vocab);
            WriteCounts(w, state.OppPlayed, vocab);

            // Keep one-based action pointers, including the distinction between 0 and -1.
            Span<short> remap = tokens.Length <= 128 ? stackalloc short[tokens.Length + 1] : new short[tokens.Length + 1];
            WriteSlimTokens(w, tokens, mask, remap);
            if (actions != null) WriteActions(w, actions, vocab, remap);
        }

        private void WriteSlimTokens(BinaryWriter w, AutoToken[] tokens, bool mask, Span<short> remap)
        {
            Span<int> ids = tokens.Length <= 128 ? stackalloc int[tokens.Length] : new int[tokens.Length];
            Span<int> removed = stackalloc int[slim.Version < 3 ? 512 : 0];
            removed.Clear();
            var strip = mask ? slim.Eot : slim.Global;
            bool stripOpponent = !mask || slim.Version >= 2;
            int kept = 0;
            for (int i = 0; i < tokens.Length; i++)
            {
                var t = tokens[i];
                if ((uint)t.Zone >= 9 || (uint)t.Slot >= 256 || t.Attrs.Length != AutoTokAttrDim)
                    throw new InvalidDataException("Invalid slim AutoStone token.");
                int id = VocabId(vocab, t.CardId);
                if ((t.Zone == 6 || (t.Zone == 7 && stripOpponent)) && strip.Contains(id))
                {
                    remap[i + 1] = -1;
                    if (!removed.IsEmpty) removed[(t.Zone - 6) * 256 + t.Slot]++;
                    continue;
                }
                ids[kept++] = id;
                remap[i + 1] = (short)kept;
            }
            // v1/v2 compact each zone by the number of removed slots strictly below this slot.
            if (kept != tokens.Length)
                for (int i = 0, sum = 0; i < removed.Length; i++)
                {
                    if (i == 256) sum = 0;
                    (removed[i], sum) = (sum, sum + removed[i]);
                }
            w.Write(kept);
            w.Write(MemoryMarshal.AsBytes(ids[..kept]));

            // Fill the columnar fields directly in the thread's frame. Never mutate shared token arrays.
            var frame = (MemoryStream)w.BaseStream;
            int start = (int)frame.Position;
            int attrsBytes = kept * AutoTokAttrDim * sizeof(float), comps = kept * AutoMaxComp;
            int length = 2 * kept + attrsBytes + comps * (sizeof(int) + 1);
            if (start + length > MaxFrame + sizeof(uint))
                throw new InvalidDataException("AutoStone GPU request exceeds the frame limit.");
            frame.SetLength(start + length);
            frame.Position = frame.Length;
            var fields = frame.GetBuffer().AsSpan(start, length);
            var zones = fields[..kept];
            var slots = fields.Slice(kept, kept);
            var attrs = MemoryMarshal.Cast<byte, float>(fields.Slice(2 * kept, attrsBytes));
            var compIds = MemoryMarshal.Cast<byte, int>(fields.Slice(2 * kept + attrsBytes, comps * sizeof(int)));
            var roles = fields[(length - comps)..];
            for (int i = 0; i < tokens.Length; i++)
            {
                int j = remap[i + 1] - 1;
                if (j < 0) continue;
                var t = tokens[i];
                zones[j] = (byte)t.Zone;
                int slot = t.Slot;
                if (slim.Version == 3 && t.Zone is 3 or 6 or 7) slot = 0;
                else if (t.Zone is 6 or 7) slot -= removed[(t.Zone - 6) * 256 + slot];
                if (slot < 0) throw new InvalidDataException("Invalid AutoStone slot after tag stripping.");
                slots[j] = (byte)slot;
                var a = attrs.Slice(j * AutoTokAttrDim, AutoTokAttrDim);
                t.Attrs.CopyTo(a);
                if (slim.Version == 3 && t.Zone == 3) a[9] = 0;
                if (mask)
                {
                    if (t.Zone == 1) a[11] = 0;
                    if (t.Zone == 3 && slim.Version >= 2) a[2] = 0;
                    if (t.Zone == 6 && a[0] > .5f && (slim.Version == 1 || a[3] != 1f)) a[9] = 0;
                }
                // MemoryStream.SetLength zero-fills missing components.
                if (t.CompIds != null)
                    for (int k = 0; k < Math.Min(AutoMaxComp, t.CompIds.Length); k++)
                        compIds[j * AutoMaxComp + k] = VocabId(vocab, t.CompIds[k]);
                if (t.CompRoles != null)
                    for (int k = 0; k < Math.Min(AutoMaxComp, t.CompRoles.Length); k++)
                    {
                        int role = t.CompRoles[k];
                        if ((uint)role > CompAssembleSecondHalf)
                            throw new InvalidDataException("Invalid AutoStone component role.");
                        roles[j * AutoMaxComp + k] = (byte)role;
                    }
            }
        }

        public (float ValueLogit, float[] PolicyLogits) EvaluateStep(AutoState state, AutoEvent[] events, AutoAction[] actions)
        {
            _ = Vocabulary();
            if (TurnCache.For(this) is { } turn)
                return EvaluateCachedRows(1, [state], [events], [actions], turn)[0];
            var payload = Request(w =>
            {
                WriteHeader(w, 1, 0);
                WriteRow(w, state, events, actions);
            }, 2L + actions.Length);
            using var reader = ReadResponse(payload, 9, actions.Length);
            return (ReadLogit(reader), ReadLogits(reader, actions.Length));
        }

        private static short Pointer(int index, ReadOnlySpan<short> remap)
        {
            if (remap.IsEmpty) return (short)index;
            if (index < short.MinValue || index >= remap.Length)
                throw new InvalidDataException("Invalid AutoStone entity pointer.");
            return index <= 0 ? (short)index : remap[index];
        }

        private static void WriteActions(BinaryWriter w, AutoAction[] actions, FrozenDictionary<string, int> ids,
            ReadOnlySpan<short> remap = default)
        {
            w.Write(actions.Length);
            foreach (var action in actions)
            {
                if (!remap.IsEmpty && (uint)action.ActionType >= 12)
                    throw new InvalidDataException("Invalid AutoStone action type.");
                w.Write((short)action.ActionType);
                w.Write(Pointer(action.SourceTokenIdx, remap));
                w.Write(Pointer(action.TargetTokenIdx, remap));
                w.Write((short)action.Position);
                w.Write((short)action.ChooseOne);
            }
            foreach (var action in actions)
            {
                w.Write(VocabId(ids, action.SourceCardId));
                w.Write(VocabId(ids, action.TargetCardId));
            }
            foreach (var action in actions)
            {
                w.Write(action.HasTarget ? 1f : 0f);
                w.Write(action.TargetIsOwnHero ? 1f : 0f);
                w.Write(action.TargetIsEnemyHero ? 1f : 0f);
                w.Write(action.IsMinionPlayWithBoard ? 1f : 0f);
            }
        }

        public (float ValueLogit, float[] PolicyLogits)[] EvaluateSteps(AutoState[] states, AutoEvent[][] eventHistories, AutoAction[][] actionSets)
        {
            if (states.Length != eventHistories.Length || states.Length != actionSets.Length || states.Length > ushort.MaxValue)
                throw new ArgumentException("Expected matching state, event and action batches of up to 65535 entries.");
            if (states.Length == 0) return [];
            _ = Vocabulary();
            var turn = TurnCache.For(this);
            if (turn != null || stepCaches != null)
                return EvaluateCachedRows(3, states, eventHistories, actionSets, turn);
            long expectedFloats = actionSets.Sum(actions => 2L + actions.Length);
            var payload = Request(w =>
            {
                WriteHeader(w, 3, states.Length);
                for (int i = 0; i < states.Length; i++)
                    WriteRow(w, states[i], eventHistories[i], actionSets[i]);
            }, expectedFloats);
            using var reader = ReadResponse(payload, 5, expectedFloats);
            if (reader.ReadInt32() != states.Length)
                throw new InvalidDataException("AutoStone GPU returned the wrong number of steps.");
            var results = new (float, float[])[states.Length];
            for (int i = 0; i < results.Length; i++)
                results[i] = (ReadLogit(reader), ReadLogits(reader, actionSets[i].Length));
            return results;
        }

        private (float ValueLogit, float[] PolicyLogits)[] EvaluateCachedRows(byte opcode,
            AutoState[] states, AutoEvent[][] eventHistories, AutoAction[][] actionSets, TurnCache turn)
        {
            // Only the benchmark LRU may omit history on a legacy history-free slot.
            var bench = turn == null ? stepCaches.Value : null;
            bool valueOnly = opcode == 2;
            var results = new (float, float[])[states.Length];
            var repeats = turn?.Repeats;
            if (repeats == null || repeats.Length < states.Length)
            {
                repeats = new int[states.Length];
                if (turn != null) turn.Repeats = repeats;
            }
            else Array.Clear(repeats, 0, states.Length);
            var pending = turn?.Pending ?? new Dictionary<WireRowKey, int>();
            var misses = turn?.Misses ?? new List<(WireRowKey Key, int Index, int ActionCount)>();
            pending.Clear();
            misses.Clear();
            int cacheHits = 0, batchHits = 0;
            long originalLength = slim == null ? 4 : 14, expectedFloats = 0;
            var scratch = turn?.Scratch ?? new MemoryStream();
            using var writer = new BinaryWriter(scratch, Encoding.UTF8, leaveOpen: turn != null);
            for (int i = 0; i < states.Length; i++)
            {
                scratch.SetLength(0);
                if (bench != null && slim == null)
                {
                    originalLength += ValidateOmittedHistory(eventHistories[i], vocab) * WireEventBytes;
                    WriteStateFields(writer, states[i], vocab, bulk: true);
                    writer.Write(0);
                    WriteActions(writer, actionSets[i], vocab);
                }
                else WriteRow(writer, states[i], eventHistories[i], actionSets?[i]);
                originalLength += scratch.Length;
                if (originalLength > MaxFrame)
                    throw new InvalidDataException("AutoStone GPU request exceeds the frame limit.");

                // Probe with the scratch bytes. Only a unique miss needs an owned row.
                var key = new WireRowKey(scratch.GetBuffer().AsMemory(0, (int)scratch.Length),
                    WireOpcode(opcode), turn != null && IsOwnEot(eventHistories[i]));
                if (turn != null ? turn.Rows.TryGetValue(key, out results[i]) : bench.TryGet(key, out results[i]))
                    cacheHits++;
                else if (pending.TryGetValue(key, out int first))
                {
                    repeats[i] = first + 1;
                    batchHits++;
                }
                else
                {
                    key = turn == null ? key.Copy() : turn.Store(key);
                    pending.Add(key, i);
                    int actions = actionSets?[i].Length ?? 0;
                    misses.Add((key, i, actions));
                    expectedFloats += valueOnly ? 1 : 2L + actions;
                }
            }

            if (misses.Count != 0)
            {
                var payload = Request(w =>
                {
                    WriteHeader(w, opcode, opcode == 1 ? 0 : misses.Count);
                    foreach (var miss in misses) w.Write(miss.Key.Bytes.Span);
                }, expectedFloats);
                using var reader = ReadResponse(payload, opcode == 1 ? 1 : 5, expectedFloats);
                if (opcode != 1 && reader.ReadInt32() != misses.Count)
                    throw new InvalidDataException("AutoStone GPU returned the wrong number of rows.");
                foreach (var miss in misses)
                    results[miss.Index] = (ReadLogit(reader), valueOnly ? null : ReadLogits(reader, miss.ActionCount));
                // Publish only after the entire response passes validation.
                foreach (var miss in misses)
                    if (turn != null) turn.Rows.Add(miss.Key, results[miss.Index]);
                    else bench.Remember(miss.Key, results[miss.Index]);
            }

            if (turn != null)
            {
                RolloutProfile.GameTiming.Current?.AddTurnHits(valueOnly, cacheHits);
                RolloutProfile.GameTiming.Current?.AddNnBatchDedupHits(batchHits);
            }
            else
            {
                bench.Batches++;
                bench.Rows += states.Length;
                bench.CacheHits += cacheHits;
                bench.BatchHits += batchHits;
                bench.ServerRows += misses.Count;
            }
            for (int i = 0; i < results.Length; i++)
            {
                if (repeats[i] != 0) results[i] = results[repeats[i] - 1];
                if (!valueOnly) results[i].Item2 = (float[])results[i].Item2.Clone();
            }
            return results;
        }

        internal readonly struct WireRowKey : IEquatable<WireRowKey>
        {
            private readonly int hash, kind;
            public readonly ReadOnlyMemory<byte> Bytes;

            public WireRowKey(ReadOnlyMemory<byte> bytes, byte opcode, bool ownEot)
            {
                Bytes = bytes;
                kind = opcode * 2 + (ownEot ? 1 : 0);
                var code = new HashCode();
                code.Add(kind);
                code.AddBytes(bytes.Span);
                hash = code.ToHashCode();
            }

            private WireRowKey(ReadOnlyMemory<byte> bytes, int hash, int kind) => (Bytes, this.hash, this.kind) = (bytes, hash, kind);
            public WireRowKey Copy() => new(Bytes.ToArray(), hash, kind);
            public WireRowKey CopyTo(Memory<byte> target)
            {
                Bytes.CopyTo(target);
                return new WireRowKey(target, hash, kind);
            }
            public bool Equals(WireRowKey other) => hash == other.hash && kind == other.kind && Bytes.Span.SequenceEqual(other.Bytes.Span);
            public override bool Equals(object obj) => obj is WireRowKey other && Equals(other);
            public override int GetHashCode() => hash;
        }

        private sealed class StepCache
        {
            private const int MaxRows = 512, MaxPayloadBytes = 4 * 1024 * 1024;
            private sealed record Entry(WireRowKey Key, (float, float[]) Result, int PayloadBytes);
            private readonly Dictionary<WireRowKey, LinkedListNode<Entry>> entries = new();
            private readonly LinkedList<Entry> recent = new();
            private int payloadBytes;
            public long Batches, Rows, CacheHits, BatchHits, ServerRows;

            public bool TryGet(WireRowKey key, out (float, float[]) result)
            {
                if (entries.TryGetValue(key, out var node))
                {
                    recent.Remove(node);
                    recent.AddFirst(node);
                    result = node.Value.Result;
                    return true;
                }
                result = default;
                return false;
            }

            public void Remember(WireRowKey key, (float, float[]) result)
            {
                int size = key.Bytes.Length + sizeof(float) * (1 + result.Item2.Length);
                if (size > MaxPayloadBytes) return;
                while (entries.Count >= MaxRows || payloadBytes + size > MaxPayloadBytes)
                {
                    var oldest = recent.Last.Value;
                    recent.RemoveLast();
                    entries.Remove(oldest.Key);
                    payloadBytes -= oldest.PayloadBytes;
                }
                entries.Add(key, recent.AddFirst(new Entry(key, result, size)));
                payloadBytes += size;
            }
        }

        public (float[] AdvLogits, float[] ValueLogits) EvaluateDeltaValues(AutoState rootState, AutoEvent[] rootEvents,
            AutoState[] eotStates, AutoEvent[][] eotHistories)
        {
            using var reader = RequestDelta(4, rootState, rootEvents, eotStates, eotHistories);
            return (ReadRawLogits(reader, eotStates.Length), ReadRawLogits(reader, eotStates.Length));
        }

        public (float[] Adv, float[] Values, float RootGf, float RootSv, float RootPWin, float[] EotGf, float[] EotSv, float[] EotPWin)
            EvaluateDeltaWithClock(AutoState rootState, AutoEvent[] rootEvents, AutoState[] eotStates, AutoEvent[][] eotHistories)
        {
            using var reader = RequestDelta(5, rootState, rootEvents, eotStates, eotHistories);
            int count = eotStates.Length;
            var adv = ReadRawLogits(reader, count);
            var values = ReadRawLogits(reader, count);
            float rootGf = ReadLogit(reader);
            var eotGf = ReadRawLogits(reader, count);
            float rootSv = ReadLogit(reader);
            var eotSv = ReadRawLogits(reader, count);
            float rootPWin = ReadLogit(reader);
            var eotPWin = ReadRawLogits(reader, count);
            return (adv, values, rootGf, rootSv, rootPWin, eotGf, eotSv, eotPWin);
        }

        private BinaryReader RequestDelta(byte opcode, AutoState rootState, AutoEvent[] rootEvents,
            AutoState[] eotStates, AutoEvent[][] eotHistories)
        {
            int count = eotStates.Length;
            if (count != eotHistories.Length || count is < 1 or > ushort.MaxValue)
                throw new ArgumentException("Expected matching delta state and event batches of 1 to 65535 entries.");
            var ids = Vocabulary();
            bool clock = opcode == 5;
            if (clock && !hasClockHead)
                throw new InvalidOperationException($"AutoStone slot {slot} checkpoint has no clock head.");
            if (!clock && !hasDeltaHead)
                throw new InvalidDataException($"AutoStone slot {slot} checkpoint has no delta advantage head.");
            var payload = Request(w =>
            {
                w.Write(opcode);
                w.Write(slot);
                w.Write((ushort)count);
                WriteState(w, rootState, rootEvents, ids);
                for (int i = 0; i < count; i++) WriteState(w, eotStates[i], eotHistories[i], ids);
            });
            if (payload[0] == 1)
                throw new InvalidDataException($"AutoStone GPU inference failed: {Encoding.UTF8.GetString(payload.AsSpan(1))}");
            int floats = 2 * count + (clock ? 3 * (count + 1) : 0);
            if (payload[0] != opcode || payload.Length != 1 + floats * sizeof(float))
                throw new InvalidDataException($"Invalid AutoStone {(clock ? "clock" : "delta")} inference response.");
            return new BinaryReader(new MemoryStream(payload, 1, payload.Length - 1, writable: false));
        }

        public float[] EvaluateValues(AutoState[] states, AutoEvent[][] eventHistories)
        {
            if (states.Length != eventHistories.Length || states.Length > ushort.MaxValue)
                throw new ArgumentException("Expected matching state and event batches of up to 65535 entries.");
            if (states.Length == 0) return [];
            _ = Vocabulary();
            if (TurnCache.For(this) is { } turn)
                return Array.ConvertAll(EvaluateCachedRows(2, states, eventHistories, null, turn), row => row.ValueLogit);
            var payload = Request(w =>
            {
                WriteHeader(w, 2, states.Length);
                for (int i = 0; i < states.Length; i++) WriteRow(w, states[i], eventHistories[i]);
            }, states.Length);
            using var reader = ReadResponse(payload, 5, states.Length);
            return ReadLogits(reader, states.Length);
        }

        public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask = 16)
        {
            if (drawsPerMask < 1) throw new ArgumentOutOfRangeException(nameof(drawsPerMask));
            return MetaSearchEnsemble.ChooseMulliganWith(null, offered, hasCoin, deckCardIds, ownClass, oppClass, seed,
                drawsPerMask, mullBonus: null, predictBatch: samples =>
                    EvaluateValues(Array.ConvertAll(samples, sample => AutoTurn0State(sample, ownClass, oppClass)),
                        Array.ConvertAll(samples, _ => Array.Empty<AutoEvent>())));
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref disposed, 1) != 0) return;
            if (shm?.IsValueCreated == true) shm.Value.Dispose();
            foreach (var client in clients.Values) client?.Dispose();
            clients.Dispose();
            frames?.Dispose();
            if (stepCaches != null)
            {
                var stats = stepCaches.Values;
                stepCaches.Dispose();
                if (stats.Count != 0)
                    Console.Error.WriteLine($"AutoStone bench client cache slot={slot} batches={stats.Sum(s => s.Batches)} " +
                        $"rows={stats.Sum(s => s.Rows)} cache_hits={stats.Sum(s => s.CacheHits)} " +
                        $"batch_hits={stats.Sum(s => s.BatchHits)} server_rows={stats.Sum(s => s.ServerRows)}");
            }
        }
    }
}
