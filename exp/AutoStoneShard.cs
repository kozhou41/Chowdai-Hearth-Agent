using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

internal static partial class TurnValueExperiment
{
    // HPSH v1: 160-byte header followed by a 96-byte directory entry per
    // little-endian column. Ranges are (first row, length), -1 length means null.
    private sealed class AutoShard : IDisposable
    {
        private const string Schema = "HPSH/1:AutoState:128f:44f:6f:AutoAction11:SearchQ64";
        private readonly string path, temp;
        private readonly ushort kind;
        private readonly byte[] vocabHash, checkpointHash, configHash;
        private readonly Dictionary<string, Table> tables = new();
        private readonly Dictionary<string, int> text = new(StringComparer.Ordinal), privateText = new(StringComparer.Ordinal);
        private int seedMin = int.MaxValue, seedMax = -1, samples;

        public AutoShard(string destination, ushort kind, Dictionary<string, string> options,
            AutoSearchOptions search, params AutoStoneGpuClient[] models)
        {
            if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("HPSH requires little endian.");
            path = Path.GetFullPath(destination);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
            this.kind = kind;
            // Slot vocabulary is separate from the lossless raw card IDs.
            // A zero model digest denotes a fixture or an unversioned server.
            var vocab = models[0]?.ShardVocabulary;
            using var data = new MemoryStream();
            using (var writer = new BinaryWriter(data, Encoding.UTF8, true))
                if (vocab != null)
                    foreach (var (id, index) in vocab.OrderBy(p => p.Key, StringComparer.Ordinal))
                    {
                        var bytes = Encoding.UTF8.GetBytes(id);
                        writer.Write(index);
                        writer.Write(bytes.Length);
                        writer.Write(bytes);
                    }
            var packed = data.GetBuffer().AsSpan(0, (int)data.Length);
            vocabHash = SHA256.HashData(packed);
            var digests = models.Where(m => m != null).Select(m =>
            {
                _ = m.ShardVocabulary;
                return m.CheckpointSha256 == null ? new byte[32] : Convert.FromHexString(m.CheckpointSha256);
            }).ToArray();
            if (digests.Any(d => d.Length != 32)) throw new InvalidDataException("Bad checkpoint SHA256.");
            checkpointHash = digests.FirstOrDefault() ?? new byte[32];
            var settings = options.Where(p => p.Key.ToLowerInvariant() is not ("out" or "first" or "seeds" or
                "seed_list" or "workers" or "async_games" or "ipc" or "coalesce_us" or "target_batch" or
                "wire_layout" or "shm_slots" or
                "model" or "propose_model" or "cont_model0" or "cont_model1"))
                .OrderBy(p => p.Key, StringComparer.Ordinal);
            configHash = SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(new { search, settings, digests }));
            try
            {
                Get("Vocabulary").Bytes(packed);
                foreach (var digest in digests) Get("Checkpoints").Bytes(digest);
            }
            catch { Dispose(); throw; }
        }

        // Small columns stay in memory. Long shards spill each large column
        // sequentially, keeping live staging bounded independently of game count.
        private sealed class Column(string name, char type, int width) : IDisposable
        {
            public readonly string Name = name;
            public readonly char Type = type;
            public readonly int Width = width;
            public Stream Data = new MemoryStream();
            public void Write(ReadOnlySpan<byte> bytes)
            {
                if (Data is MemoryStream memory && memory.Length + bytes.Length > 256 * 1024)
                {
                    Data = new FileStream(Path.Combine(Path.GetTempPath(), Path.GetRandomFileName()),
                        FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, 65536,
                        FileOptions.DeleteOnClose | FileOptions.SequentialScan);
                    memory.WriteTo(Data);
                    memory.Dispose();
                }
                Data.Write(bytes);
            }
            public void Dispose() => Data.Dispose();
        }

        private Table Get(string name)
        {
            if (!tables.TryGetValue(name, out var t)) tables.Add(name, t = new Table(this, name));
            return t;
        }

        private int Intern(string value, bool privileged, bool cache)
        {
            if (value == null) return -1;
            var dictionary = privileged ? privateText : text;
            if (cache && dictionary.TryGetValue(value, out int existing)) return existing;
            var strings = Get(privileged ? "PrivilegedStrings" : "Strings");
            int index = strings.Count;
            if (cache) dictionary.Add(value, index);
            var bytes = Encoding.UTF8.GetBytes(value);
            var pool = Get(privileged ? "PrivilegedUtf8" : "Utf8");
            strings.Row().Range("Bytes", pool.Count, bytes.Length);
            pool.Bytes(bytes);
            return index;
        }

        private sealed class Table(AutoShard shard, string name)
        {
            public readonly Dictionary<string, Column> Columns = new();
            public readonly bool Privileged = name.StartsWith("Privileged", StringComparison.Ordinal);
            public int Count { get; private set; }
            public Table Row() { Count = checked(Count + 1); return this; }
            private Column Field(string field, char type, int width = 1)
            {
                if (!Columns.TryGetValue(field, out var c))
                    Columns.Add(field, c = new Column(name + "." + field, type, width));
                if (c.Type != type || c.Width != width) throw new InvalidDataException(c.Name);
                return c;
            }
            public void Bytes(ReadOnlySpan<byte> bytes)
            {
                Field("Data", 'u').Write(bytes);
                Count = checked(Count + bytes.Length);
            }
            public void Int(string k, int v) => Field(k, 'i').Write(MemoryMarshal.AsBytes(new ReadOnlySpan<int>(in v)));
            public void Bit(string k, bool v) => Field(k, 'b').Write([(byte)(v ? 1 : 0)]);
            public void Double(string k, double v) => Field(k, 'd').Write(MemoryMarshal.AsBytes(new ReadOnlySpan<double>(in v)));
            public void Maybe(string k, double? v)
            {
                Bit(k + "Valid", v.HasValue);
                Double(k, v.GetValueOrDefault());
            }
            public void Str(string k, string value)
            {
                int id = shard.Intern(value, Privileged, k is not ("PlanKey" or "WorldDigest" or "ProposalDigest"));
                Field(k, 's').Write(MemoryMarshal.AsBytes(new ReadOnlySpan<int>(in id)));
            }
            public void Floats(string k, float[] values, int n)
            {
                if (values.Length != n) throw new InvalidDataException($"Wrong {k} width.");
                Field(k, 'f', n).Write(MemoryMarshal.AsBytes(values.AsSpan()));
            }
            public void Range(string k, int start, int length)
            {
                ReadOnlySpan<int> pair = [start, length];
                Field(k, 'r', 2).Write(MemoryMarshal.AsBytes(pair));
            }
            public void Slice<T>(string k, Table child, T[] values) => Range(k, child.Count, values?.Length ?? -1);
            public void Numbers<T>(string k, T[] values) where T : unmanaged
            {
                var col = shard.Get(k);
                Slice(k, col, values);
                if (values == null) return;
                col.Field("Value", typeof(T) == typeof(double) ? 'd' : 'i').Write(MemoryMarshal.AsBytes(values.AsSpan()));
                col.Count = checked(col.Count + values.Length);
            }
            public void Strings(string k, string[] values)
            {
                var col = shard.Get(Privileged ? "PrivilegedHand" : k);
                Slice(k, col, values);
                if (values != null) foreach (var v in values) col.Row().Str("Value", v);
            }
            public void Counts(string k, CountAtom[] items)
            {
                var col = shard.Get(Privileged ? "PrivilegedDeck" : "DeckCounts");
                Slice(k, col, items);
                if (items == null) return;
                foreach (var item in items) { col.Row().Str("Id", item.Id); col.Int("Count", item.Count); }
            }
        }

        private int StateIndex(AutoState state)
        {
            if (state == null) return -1;
            var states = Get("ObservableStates").Row();
            states.Int("Turn", state.Turn);
            states.Floats("Dense128", state.Dense128, AutoDenseDim);
            states.Counts("OwnDeck", state.OwnDeck);
            states.Counts("OppPlayed", state.OppPlayed);
            var t = Get("Tokens");
            states.Slice("Tokens", t, state.Tokens);
            foreach (var token in state.Tokens)
            {
                t.Row().Str("CardId", token.CardId);
                t.Int("Zone", token.Zone);
                t.Int("Slot", token.Slot);
                t.Floats("Attrs", token.Attrs, AutoTokAttrDim);
                t.Bit("CompIdsValid", token.CompIds != null);
                t.Bit("CompRolesValid", token.CompRoles != null);
                t.Strings("CompIds", token.CompIds);
                t.Numbers("CompRoles", token.CompRoles);
            }
            return states.Count - 1;
        }

        private int ActionIndex(AutoAction a)
        {
            var t = Get("Actions").Row();
            t.Int("ActionType", a.ActionType);
            t.Int("SourceTokenIdx", a.SourceTokenIdx);
            t.Int("TargetTokenIdx", a.TargetTokenIdx);
            t.Str("SourceCardId", a.SourceCardId);
            t.Str("TargetCardId", a.TargetCardId);
            t.Int("Position", a.Position);
            t.Int("ChooseOne", a.ChooseOne);
            t.Bit("HasTarget", a.HasTarget);
            t.Bit("TargetIsOwnHero", a.TargetIsOwnHero);
            t.Bit("TargetIsEnemyHero", a.TargetIsEnemyHero);
            t.Bit("IsMinionPlayWithBoard", a.IsMinionPlayWithBoard);
            return t.Count - 1;
        }

        private void Events(Table parent, string field, AutoEvent[] items)
        {
            var t = Get(field);
            parent.Slice(field, t, items);
            if (items == null) return;
            foreach (var e in items)
            {
                t.Row().Int("Turn", e.Turn);
                t.Int("TurnStep", e.TurnStep);
                t.Int("EventType", e.EventType);
                t.Bit("IsOwn", e.IsOwn);
                t.Str("SourceCardId", e.SourceCardId);
                t.Str("TargetCardId", e.TargetCardId);
                t.Int("TargetSide", e.TargetSide);
                t.Floats("Delta6", e.Delta6, 6);
            }
        }

        private Table Begin(string table, int seed, int seat)
        {
            if ((uint)seed >= 7_000_000) throw new InvalidDataException("Invalid shard seed.");
            seedMin = Math.Min(seedMin, seed);
            seedMax = Math.Max(seedMax, seed);
            var row = Get(table).Row();
            row.Int("NestedRank", samples++);
            row.Int("Seed", seed);
            row.Int("Seat", seat);
            return row;
        }

        public void Add(AutoRolloutGame game)
        {
            var g = Begin("Games", game.Seed, game.Seat);
            int start = Get("ObservableStates").Count;
            g.Int("GroupId", game.GroupId);
            g.Str("Primary", game.Primary);
            g.Str("Opponent", game.Opponent);
            g.Int("Winner", game.Winner);
            g.Int("Turns", game.Turns);
            g.Int("TurnsSeat1", game.TurnsSeat1);
            g.Int("TurnsSeat2", game.TurnsSeat2);
            g.Int("MissedFreeDamageSeat1", game.MissedFreeDamageSeat1);
            g.Int("MissedFreeDamageSeat2", game.MissedFreeDamageSeat2);
            g.Bit("Turn0SampleFlag", game.Turn0Samples.Length > 0);
            Events(g, "EventsSeat1", game.EventsSeat1);
            Events(g, "EventsSeat2", game.EventsSeat2);
            var openings = Get("Turn0Samples");
            g.Slice("Turn0Samples", openings, game.Turn0Samples);
            foreach (var o in game.Turn0Samples)
            {
                openings.Row().Int("Seat", o.Seat);
                openings.Int("StateIdx", StateIndex(o.State));
            }
            var s = Get("Steps");
            g.Slice("Steps", s, game.Steps);
            foreach (var step in game.Steps)
            {
                s.Row().Int("Seat", step.Seat);
                s.Int("Turn", step.Turn);
                s.Int("EventCursor", step.EventCursor);
                s.Int("StateIdx", StateIndex(step.State));
                s.Slice("Actions", Get("Actions"), step.Actions);
                foreach (var a in step.Actions) ActionIndex(a);
                s.Int("ChosenIdx", step.ChosenIdx);
                s.Numbers("SoftProbs", step.SoftProbs);
                s.Int("OwnHp", step.OwnHp);
                s.Int("OppHp", step.OppHp);
                s.Maybe("OldLogProb", step.OldLogProb);
                s.Maybe("OldValueProb", step.OldValueProb);
                s.Maybe("PbrsEotValue", step.PbrsEotValue);
                s.Numbers("SearchQ", step.SearchQ);
                s.Numbers("SearchVisits", step.SearchVisits);
                s.Maybe("RootValueLogit", step.RootValueLogit);
                int index = -1;
                if (step.OppHandIds != null || step.OppDeckCounts != null)
                {
                    var p = Get("Privileged").Row();
                    index = p.Count - 1;
                    p.Strings("OppHandIds", step.OppHandIds);
                    p.Counts("OppDeckCounts", step.OppDeckCounts);
                }
                s.Int("PrivilegedIdx", index);
            }
            var e = Get("EotSamples");
            g.Slice("EotSamples", e, game.EotSamples);
            foreach (var sample in game.EotSamples)
            {
                e.Row().Int("Seat", sample.Seat);
                e.Int("Turn", sample.Turn);
                e.Int("EventCursor", sample.EventCursor);
                e.Int("StateIdx", StateIndex(sample.State));
                e.Int("OwnHp", sample.OwnHp);
                e.Int("OppHp", sample.OppHp);
                e.Double("Outcome", game.Winner == 0 ? .5 : game.Winner == sample.Seat ? 1 : 0);
            }
            var groups = Get("SiblingGroups");
            g.Slice("SiblingGroups", groups, game.SiblingGroups);
            if (game.SiblingGroups != null)
                foreach (var group in game.SiblingGroups)
                {
                    groups.Row().Int("Seat", group.Seat);
                    groups.Int("Turn", group.Turn);
                    groups.Int("RootEventCursor", group.RootEventCursor);
                    groups.Int("RootStateIdx", StateIndex(group.RootState));
                    groups.Maybe("GroupWeight", group.GroupWeight);
                    var c = Get("SiblingCandidates");
                    groups.Slice("Candidates", c, group.Candidates);
                    foreach (var cand in group.Candidates)
                    {
                        c.Row().Int("EotStateIdx", StateIndex(cand.EotState));
                        Events(c, "DeltaEvents", cand.DeltaEvents);
                        c.Double("SearchQ", cand.SearchQ);
                        c.Double("VLogit", cand.VLogit);
                        c.Bit("IsTerminal", cand.IsTerminal);
                        c.Maybe("TerminalOutcome", cand.TerminalOutcome);
                        c.Maybe("TeacherH", cand.TeacherH);
                        c.Maybe("TeacherV63Static", cand.TeacherV63Static);
                        c.Maybe("TeacherV63Deep", cand.TeacherV63Deep);
                        c.Str("PlanKey", cand.PlanKey);
                        c.Maybe("TeacherV63Minimax", cand.TeacherV63Minimax);
                        c.Maybe("TeacherV63ReplyRaw", cand.TeacherV63ReplyRaw);
                        c.Maybe("TeacherNeuralReply", cand.TeacherNeuralReply);
                        c.Maybe("TeacherV5Rollout", cand.TeacherV5Rollout);
                    }
                }
            g.Range("States", start, Get("ObservableStates").Count - start);
        }

        public void Add(FairLabel label)
        {
            var m = label.Metadata ?? throw new InvalidDataException("Fair outcome metadata missing.");
            var root = Begin("FairRoots", label.Seed, label.Seat);
            root.Int("StepIndex", label.StepIndex);
            root.Int("Turn", m.Turn);
            root.Str("ActiveHero", m.ActiveHero);
            root.Str("OppHero", m.OppHero);
            root.Str("LabelMode", label.LabelMode);
            root.Int("RootStateIdx", StateIndex(label.RootState));
            Events(root, "RootEvents", label.RootEvents);
            root.Int("ProposalSeed", label.ProposalSeed);
            root.Str("ProposalDigest", label.ProposalDigest);
            root.Maybe("A1Prob", label.A1Prob);
            root.Maybe("InclusionProb", label.InclusionProb);
            root.Bit("SkippedFairView", false); // Refused views have no published root, counted in the header.
            var c = Get("FairCandidates");
            var worlds = Get("FairWorlds");
            var outcomes = Get("FairOutcomes");
            root.Slice("Candidates", c, m.Candidates);
            root.Slice("Worlds", worlds, label.WorldSeeds);
            root.Slice("Outcomes", outcomes, m.Outcomes);
            for (int i = 0; i < m.Candidates.Length; i++)
            {
                var cand = m.Candidates[i];
                c.Row().Int("CandIdx", i);
                c.Int("ProposalRank", cand.ProposalRank);
                c.Double("ProposalProb", cand.ProposalProb);
                c.Double("InclusionProb", cand.InclusionProb);
                c.Int("FirstActionIdx", ActionIndex(cand.FirstAction));
                c.Numbers("ActionSteps", cand.ActionSteps);
                c.Int("EndpointStateIdx", StateIndex(cand.EndpointState));
                Events(c, "DeltaEvents", cand.DeltaEvents);
                c.Bit("Stochastic", cand.Stochastic);
                c.Double("RootPi", m.RootPi[i]);
                c.Double("RootV", m.RootV);
                c.Double("RootLogit", m.RootLogits[i]);
            }
            for (int w = 0; w < label.WorldSeeds.Length; w++)
            {
                worlds.Row().Int("WorldIdx", w);
                worlds.Int("WorldSeed", label.WorldSeeds[w]);
                worlds.Str("WorldDigest", label.WorldDigests[w]);
                worlds.Bit("Valid", true);
                for (int i = 0; i < m.Candidates.Length; i++)
                {
                    var terminal = m.Outcomes[w * m.Candidates.Length + i];
                    outcomes.Row().Int("WorldIdx", w);
                    outcomes.Int("CandIdx", i);
                    outcomes.Double("OutcomeY", m.Candidates[i].Outcomes[w]);
                    outcomes.Int("TurnsToEnd", terminal.TurnsToEnd);
                    outcomes.Int("HeroHp", terminal.HeroHp);
                    outcomes.Int("OppHp", terminal.OppHp);
                    outcomes.Bit("Terminal", terminal.Terminal);
                }
            }
        }

        private static readonly uint[] CrcTable = Enumerable.Range(0, 256).Select(i =>
        {
            uint v = (uint)i;
            for (int b = 0; b < 8; b++) v = (v >> 1) ^ (0xedb88320U * (v & 1));
            return v;
        }).ToArray();

        private static uint Crc32(ReadOnlySpan<byte> bytes, uint crc = 0)
        {
            crc = ~crc;
            foreach (byte b in bytes) crc = CrcTable[(byte)(crc ^ b)] ^ (crc >> 8);
            return ~crc;
        }

        public void Finish(int skipped = 0)
        {
            int count = tables.Values.Sum(t => t.Columns.Count);
            byte[] header = new byte[160 + 96 * count], buffer = new byte[128 * 1024];
            using var h = new BinaryWriter(new MemoryStream(header));
            h.Write("HPSH"u8);
            h.Write((ushort)1);
            h.Write(kind);
            h.Write(samples);
            h.Write(count);
            h.Write(seedMin);
            h.Write(seedMax);
            h.Write(skipped);
            h.Write(SHA256.HashData(Encoding.UTF8.GetBytes(Schema)));
            h.Write(vocabHash);
            h.Write(checkpointHash);
            h.Write(configHash);
            h.Write(0); // CRC covers header and directory, including this zero placeholder.
            using (var file = new FileStream(temp, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                file.Position = header.Length;
                foreach (var table in tables.Values)
                    foreach (var c in table.Columns.Values)
                    {
                        int size = c.Type switch { 'd' => 8, 'b' or 'u' => 1, _ => 4 };
                        if (c.Name.Length >= 64 || c.Data.Length != (long)table.Count * size * c.Width)
                            throw new InvalidDataException($"Column mismatch: {c.Name}");
                        h.Write(Encoding.ASCII.GetBytes(c.Name.PadRight(64, '\0')));
                        h.Write((byte)c.Type);
                        h.Write(table.Privileged);
                        h.Write((ushort)c.Width);
                        h.Write(file.Position);
                        h.Write(c.Data.Length);
                        h.Write((long)table.Count);
                        c.Data.Position = 0;
                        uint crc = 0;
                        int read;
                        while ((read = c.Data.Read(buffer)) != 0)
                        {
                            crc = Crc32(buffer.AsSpan(0, read), crc);
                            file.Write(buffer, 0, read);
                        }
                        h.Write(crc);
                    }
                BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(156), Crc32(header));
                file.Position = 0;
                file.Write(header);
                file.Flush(flushToDisk: true);
            }
            File.Move(temp, path, overwrite: true);
        }

        public void Dispose()
        {
            foreach (var t in tables.Values)
                foreach (var c in t.Columns.Values) c.Dispose();
            File.Delete(temp);
        }
    }
}
