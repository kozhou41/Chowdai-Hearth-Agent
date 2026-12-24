using System;
using System.Diagnostics;

internal sealed class SearchPhaseTiming : IDisposable
{
    internal enum Phase { CreateTemplate, Instantiate, Apply, AutoSearchTasks, SimulationSample, V7EotKey, StrictPlanKey }
    [ThreadStatic] private static SearchPhaseTiming active;
    private readonly SearchPhaseTiming previous;
    private readonly long[] ticks = new long[7];
    private readonly long[] bytes = new long[7];
    private readonly int[] calls = new int[7];
    private int current = -1;
    private long started, startBytes;

    internal SearchPhaseTiming()
    {
        previous = active;
        active = this;
    }

    internal static Scope Measure(Phase phase)
    {
        var timing = active;
        return timing == null ? default : new Scope(timing, (int)phase);
    }

    internal double Milliseconds(Phase phase) => ticks[(int)phase] * 1000.0 / Stopwatch.Frequency;
    internal int Calls(Phase phase) => calls[(int)phase];
    internal long Bytes(Phase phase) => bytes[(int)phase];
    public void Dispose() => active = previous;

    internal readonly struct Scope : IDisposable
    {
        private readonly SearchPhaseTiming timing;
        private readonly int parent;

        internal Scope(SearchPhaseTiming timing, int phase)
        {
            this.timing = timing;
            parent = timing.current;
            long now = Stopwatch.GetTimestamp();
            long allocated = GC.GetAllocatedBytesForCurrentThread();
            if (parent >= 0)
            {
                timing.ticks[parent] += now - timing.started;
                timing.bytes[parent] += allocated - timing.startBytes;
            }
            timing.startBytes = allocated;
            timing.current = phase;
            timing.started = now;
            timing.calls[phase]++;
        }

        public void Dispose()
        {
            if (timing == null) return;
            long now = Stopwatch.GetTimestamp();
            long allocated = GC.GetAllocatedBytesForCurrentThread();
            timing.bytes[timing.current] += allocated - timing.startBytes;
            timing.startBytes = allocated;
            timing.ticks[timing.current] += now - timing.started;
            timing.current = parent;
            timing.started = now;
        }
    }
}
