using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using SabberStoneCore.Actions;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    // Per-game counters follow the synchronous worker thread. Process-wide counters
    // are sampled once around the run so concurrent games don't double count them.
    private sealed class RolloutProfile
    {
        private static readonly SearchPhaseTiming.Phase[] Phases = Enum.GetValues<SearchPhaseTiming.Phase>();
        private readonly long[] calls = new long[Phases.Length];
        private readonly double[] milliseconds = new double[Phases.Length];
        private readonly long[] bytesByPhase = new long[Phases.Length];
        private readonly long allocatedStart = GC.GetTotalAllocatedBytes(precise: true);
        private readonly TimeSpan cpuStart = ProcessCpu();
        private readonly int gen0 = GC.CollectionCount(0), gen1 = GC.CollectionCount(1), gen2 = GC.CollectionCount(2);
        private readonly TimeSpan pauseStart = GC.GetTotalPauseDuration();
        private readonly long started = Stopwatch.GetTimestamp();
        private long workerTicks, allocatedBytes, evaluationCalls, rpcTicks, cpuQueueTicks;
        private long nnTrieHits, nnBatchDedupHits, nnTurnPolicyHits, nnTurnValueHits;
        private long nnSubmittedPolicyRows, nnSubmittedValueRows;

        private static TimeSpan ProcessCpu()
        {
            using var process = Process.GetCurrentProcess();
            return process.TotalProcessorTime;
        }

        public GameTiming StartGame() => new(this);

        public sealed class GameTiming : IDisposable
        {
            [ThreadStatic] public static GameTiming Current;
            private readonly GameTiming previous = Current;
            private readonly RolloutProfile profile;
            private readonly SearchPhaseTiming timing = new();
            private readonly long startBytes = GC.GetAllocatedBytesForCurrentThread();
            private readonly long startTicks = Stopwatch.GetTimestamp();
            public long EvaluationCalls, RpcTicks, CpuQueueTicks;
            private long trieHits, batchHits, policyHits, valueHits, policyRows, valueRows;

            public void AddNnTrieHits(int count) => trieHits += count;
            public void AddNnBatchDedupHits(int count) => batchHits += count;

            public void AddTurnHits(bool valueOnly, int count)
            {
                if (valueOnly) valueHits += count;
                else policyHits += count;
            }

            public void AddSubmittedRows(byte opcode, int count)
            {
                // Single-step frames have count zero. Delta and clock frames include a root.
                if (opcode is 1 or 11) policyRows++;
                else if (opcode is 3 or 13) policyRows += count;
                else if (opcode is 2 or 12) valueRows += count;
                else if (opcode is 4 or 5) valueRows += count + 1;
            }

            public GameTiming(RolloutProfile profile)
            {
                this.profile = profile;
                Current = this;
            }

            public void Dispose()
            {
                Current = previous;
                timing.Dispose();
                long elapsed = Stopwatch.GetTimestamp() - startTicks;
                long bytes = GC.GetAllocatedBytesForCurrentThread() - startBytes;
                lock (profile)
                {
                    profile.workerTicks += elapsed;
                    profile.allocatedBytes += bytes;
                    profile.evaluationCalls += EvaluationCalls;
                    profile.rpcTicks += RpcTicks;
                    profile.cpuQueueTicks += CpuQueueTicks;
                    profile.nnTrieHits += trieHits;
                    profile.nnBatchDedupHits += batchHits;
                    profile.nnTurnPolicyHits += policyHits;
                    profile.nnTurnValueHits += valueHits;
                    profile.nnSubmittedPolicyRows += policyRows;
                    profile.nnSubmittedValueRows += valueRows;
                    foreach (var phase in Phases)
                    {
                        profile.calls[(int)phase] += timing.Calls(phase);
                        profile.milliseconds[(int)phase] += timing.Milliseconds(phase);
                        profile.bytesByPhase[(int)phase] += timing.Bytes(phase);
                    }
                }
            }
        }

        public void Report()
        {
            var summary = new
            {
                WallMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds,
                WorkerMs = workerTicks * 1000.0 / Stopwatch.Frequency,
                EvaluationCalls = evaluationCalls, RpcWaitMs = rpcTicks * 1000.0 / Stopwatch.Frequency,
                CpuQueueMs = cpuQueueTicks == 0 ? (double?)null : cpuQueueTicks * 1000.0 / Stopwatch.Frequency,
                NnTrieHits = nnTrieHits, NnBatchDedupHits = nnBatchDedupHits,
                NnTurnPolicyHits = nnTurnPolicyHits, NnTurnValueHits = nnTurnValueHits,
                NnSubmittedPolicyRows = nnSubmittedPolicyRows, NnSubmittedValueRows = nnSubmittedValueRows,
                AllocatedBytes = allocatedBytes,
                ProcessAllocatedBytes = GC.GetTotalAllocatedBytes(precise: true) - allocatedStart,
                Gen0 = GC.CollectionCount(0) - gen0, Gen1 = GC.CollectionCount(1) - gen1, Gen2 = GC.CollectionCount(2) - gen2,
                GcPauseMs = (GC.GetTotalPauseDuration() - pauseStart).TotalMilliseconds,
                CpuMs = (ProcessCpu() - cpuStart).TotalMilliseconds,
                Phases = Phases.ToDictionary(p => p.ToString(), p => new { Calls = calls[(int)p], Ms = milliseconds[(int)p],
                    AllocatedBytes = bytesByPhase[(int)p] })
            };
            Console.Error.WriteLine("PHASE_TIMING " + JsonSerializer.Serialize(summary, AutoJson));
        }
    }

    private static GpuRpcScope MeasureGpuRpc() =>
        RolloutProfile.GameTiming.Current is { } game ? new GpuRpcScope(game) : default;

    private readonly struct GpuRpcScope(RolloutProfile.GameTiming game) : IDisposable
    {
        private readonly long started = Stopwatch.GetTimestamp();
        private readonly long queueAtStart = game.CpuQueueTicks;
        public void Dispose()
        {
            if (game == null) return;
            game.RpcTicks += Stopwatch.GetTimestamp() - started - (game.CpuQueueTicks - queueAtStart);
            game.EvaluationCalls++;
        }
    }

    private static readonly object EvDiagLogLock = new();
    private static readonly JsonSerializerOptions EvDiagJson = new()
    {
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals
    };

    internal sealed record AutoRerankSummary(int LegalCount, int PolicyTopIdx, int EvTopIdx, int ChosenIdx,
        bool PolicyTopInFinalists, double? PolicyTopEvProb, double EvTopEvProb, double ChosenEvProb);

    internal sealed record AutoRerankCandidate(int RootIndex, BotAction[] Path, bool Random, double Probability,
        float RootLogit, double QScore, int Visits, bool InFinalists, bool IsBaseline, bool IsChosen,
        bool IsEvTop, bool IsPolicyTop, string EndpointKey);
    internal sealed record AutoRerankDetail(int LegalCount, int PolicyTopIdx, int EvTopIdx, int ChosenIdx,
        bool PolicyTopInFinalists, AutoRerankCandidate[] Finalists, AutoRerankCandidate[] AllCompleted,
        AutoRerankCandidate Chosen, BotAction[] LegalRootActions)
    {
        internal (int Index, float Logit)[] Unvisited { get; init; } = [];
    }

    private static (string Type, string Src, string Tgt) DescribeAutoRerankAction(PlayerTask task)
    {
        var (source, target) = AutoEntities(task, AutoActionType(task.PlayerTaskType));
        return (task.PlayerTaskType.ToString(), AutoCardId(source), AutoCardId(target));
    }

    private static int PickSoftmaxEvRoot(int[] roots, Dictionary<int, double> probabilities,
        float[] rootLogits, double temperature, Random random, double priorLambda = 0)
    {
        const double terminalEpsilon = 1e-9;
        var winning = roots.Where(r => probabilities[r] >= 1 - terminalEpsilon).ToArray();
        if (winning.Length > 0)
            return winning.OrderByDescending(r => probabilities[r]).ThenByDescending(r => rootLogits[r]).First();

        var pool = roots.Where(r => probabilities[r] > terminalEpsilon).ToArray();
        if (pool.Length == 0) pool = roots;
        if (pool.Length == 1) return pool[0];

        double maxLogit = priorLambda > 0 ? rootLogits.Max() : 0;
        double Score(int r) => priorLambda > 0
            ? probabilities[r] + priorLambda * Math.Clamp(rootLogits[r] - maxLogit, -5.0, 0.0)
            : probabilities[r];
        double maxScore = pool.Max(Score);
        var weights = Array.ConvertAll(pool, r => Math.Exp((Score(r) - maxScore) / temperature));
        double draw = random.NextDouble() * weights.Sum();
        for (int i = 0; i < weights.Length - 1; i++)
        {
            draw -= weights[i];
            if (draw < 0) return pool[i];
        }
        return pool[^1];
    }

    internal static string StrictPlanKey(Game game, int actor, bool includeWeaponSpell = true)
    {
        using var timing = SearchPhaseTiming.Measure(SearchPhaseTiming.Phase.StrictPlanKey);
        var own = Seat(game, actor);
        var enemy = own.Opponent;
        var key = GoldenPublicKey.RentBuilder();
        try
        {
            var hero = own.Hero;
            var weapon = hero.Weapon;
            key.Append(game.Turn).Append('|').Append(game.CurrentPlayer.PlayerId).Append('|')
                .Append(own.Choice != null).Append('|').Append(own.RemainingMana).Append('|').Append(own.BaseMana).Append('|');
            key.Append(hero.Health).Append('|').Append(hero.Armor).Append('|').Append(hero.AttackDamage).Append('|')
                .Append(hero.IsFrozen).Append('|').Append(hero.NumAttacksThisTurn).Append('|');
            if (weapon == null) key.Append("|||");
            else key.Append(weapon.Card.Id).Append('|').Append(weapon.AttackDamage).Append('|').Append(weapon.Durability).Append('|');
            if (includeWeaponSpell)
                key.Append(weapon == null ? 0 : PayloadRules.WeaponSpellDbfId(weapon)).Append('|');
            key.Append(own.HeroPowerDisabled).Append('|').Append(own.DeckZone.Count).Append('|')
                .Append(own.SecretZone.Count).Append('|').Append(own.HandZone.Count).Append('|');
            int powers = 0;
            foreach (var power in own.HeroPowers) powers++;
            key.Append(powers).Append('|');
            foreach (var power in own.HeroPowers)
                key.Append(power.Card.Id).Append('|').Append(power.Cost).Append('|').Append(power.IsExhausted).Append('|')
                    .Append(power[GameTag.TAG_SCRIPT_DATA_NUM_1]).Append('|').Append(power[(GameTag)31293]).Append('|');
            for (int i = 0; i < own.HandZone.Count; i++)
            {
                var card = own.HandZone.ReadObservationSlot(i);
                int attack = (card as Character)?.AttackDamage ?? (card as Weapon)?.AttackDamage ?? 0;
                int health = (card as Character)?.Health ?? (card as Weapon)?.Durability ?? 0;
                key.Append(card.Id).Append('|').Append(card.Card.Id).Append('|').Append(card.Cost).Append('|')
                    .Append(attack).Append('|').Append(health).Append('|');
            }
            Board(own);
            key.Append(enemy.Hero.Health).Append('|').Append(enemy.Hero.Armor).Append('|').Append(enemy.Hero.AttackDamage)
                .Append('|').Append(enemy.HandZone.Count).Append('|').Append(enemy.DeckZone.Count).Append('|')
                .Append(enemy.SecretZone.Count).Append('|');
            Board(enemy);
            return key.ToString();
        }
        finally { GoldenPublicKey.ReturnBuilder(key); }

        void Board(Controller ctrl)
        {
            key.Append(ctrl.BoardZone.Count).Append('|');
            foreach (var minion in ctrl.BoardZone)
            {
                key.Append(minion.Id).Append('|').Append(minion.Card.Id).Append('|').Append(minion.AttackDamage).Append('|')
                    .Append(minion.Health).Append('|').Append(minion.Damage).Append('|').Append(minion.HasTaunt).Append('|')
                    .Append(minion.HasDivineShield).Append('|').Append(minion.IsFrozen).Append('|').Append(minion.IsExhausted)
                    .Append('|').Append(minion.NumAttacksThisTurn).Append('|').Append(minion[GameTag.DURABILITY]).Append('|');
            }
        }
    }

    private sealed record AutoSearchResult(int Chosen, double[] Q, int[] Visits, double RootValue, double[] BestQ,
        BotAction[] Path = null, FairBotState PathRoot = null, bool DeterministicWin = false);

    // ProposalProb is the model prior on the first action. InclusionProb is conditional on the
    // observed finalist set. Sampling uses a separate RNG so it never consumes search or CRN draws.
    private sealed record FairProposal(int RootIndex, int Rank, double ProposalProb, double InclusionProb,
        AutoStoneSeatPolicy.SearchLane Lane);

    private static FairProposal[] FairSiblingPlans(GumbelSearchSnapshot snapshot, AutoSearchResult result,
        int maxCandidates, Random rng)
    {
        if (snapshot.ChosenBestLane is not { } winner || maxCandidates < 1) return [];
        // Always keep the actual incumbent, including synthetic plans selected after rollouts.
        var active = snapshot.InitialActive.ToHashSet();
        var ranked = snapshot.AllRollouts.Where(r => active.Contains(r.Lane.RootIndex))
            .OrderByDescending(r => result.BestQ[r.Lane.RootIndex])
            .ThenByDescending(r => snapshot.RootLogits[r.Lane.RootIndex])
            .ThenByDescending(r => r.Score)
            .Select(r => r.Lane).Prepend(winner)
            .DistinctBy(lane => snapshot.Moves[lane.RootIndex]).ToArray();
        var selected = new List<FairProposal>();
        for (int i = 0; i < Math.Min(3, Math.Min(maxCandidates, ranked.Length)); i++) Add(i, 1);
        if (maxCandidates >= 4 && ranked.Length > 3) Add(rng.Next(3, ranked.Length), 1.0 / (ranked.Length - 3));
        return selected.ToArray();

        void Add(int index, double inclusion)
        {
            var lane = ranked[index];
            selected.Add(new FairProposal(lane.RootIndex, index + 1,
                Math.Exp(AutoLogProb(snapshot.RootLogits, lane.RootIndex, 1)), inclusion, lane));
        }
    }

    private static FairProposal[] FairFirstActions(GumbelSearchSnapshot snapshot, AutoSearchResult result,
        int challengerPool, Random rng)
    {
        int incumbent = result.Chosen >= 0 ? result.Chosen : Array.IndexOf(snapshot.RootLogits, snapshot.RootLogits.Max());
        var pool = Enumerable.Range(0, snapshot.Moves.Length)
            .Where(i => !snapshot.Moves[i].Equals(snapshot.Moves[incumbent]))
            .OrderByDescending(i => snapshot.RootLogits[i]).DistinctBy(i => snapshot.Moves[i])
            .Take(challengerPool).ToArray();
        if (pool.Length == 0) return [];
        int index = rng.Next(pool.Length);
        return [Proposal(incumbent, 1, 1), Proposal(pool[index], index + 2, 1.0 / pool.Length)];

        FairProposal Proposal(int root, int rank, double inclusion) =>
            new(root, rank, Math.Exp(AutoLogProb(snapshot.RootLogits, root, 1)), inclusion, null);
    }

    internal static double ScoreToProb(double score) => score >= 1e5 ? 1.0 : score <= -1e5 ? 0.0
        : 1.0 / (1.0 + Math.Exp(-score));

    internal static double ProbToLogit(double p) => p >= 1.0 - 1e-9 ? 1_000_000 : p <= 1e-9 ? -1_000_000
        : Math.Log(p / (1.0 - p));

    internal static bool IsStrictlyDominatingEnemyDamage(Game before, Game after, int actor,
        PlayerTaskType actionType, out int damageDealt) =>
        IsStrictlyDominatingEnemyDamage(before, after, actor, actionType, false, out damageDealt);

    internal static bool IsStrictlyDominatingEnemyDamage(Game before, Game after, int actor,
        PlayerTaskType actionType, bool realRootHasEnemySecrets, out int damageDealt) =>
        StrictDamage(before, after, actor, actionType, realRootHasEnemySecrets, false, out damageDealt);

    internal static bool IsStrictlyDominatingHeroPowerAttack(Game before, Game after, int actor,
        bool realRootHasEnemySecrets, out int damageDealt) =>
        StrictDamage(before, after, actor, PlayerTaskType.HERO_POWER, realRootHasEnemySecrets, true, out damageDealt);

    private static bool StrictDamage(Game before, Game after, int actor, PlayerTaskType actionType,
        bool realRootHasEnemySecrets, bool powerAttack, out int damageDealt, bool astraCompletion = false)
    {
        damageDealt = 0;
        if (before == null || after == null || before.CurrentPlayer?.Opponent?.SecretZone.Count > 0 || realRootHasEnemySecrets)
            return false;
        if (after.State == State.COMPLETE)
        {
            if (Seat(after, actor).PlayState != PlayState.WON) return false;
            if (!powerAttack)
            {
            damageDealt = 999;
            return true;
        }
        }
        var beforeOwn = Seat(before, actor);
        var afterOwn = Seat(after, actor);
        if ((after.State != State.COMPLETE && after.CurrentPlayer?.PlayerId != actor) || afterOwn.Choice != null) return false;
        var beforeEnemy = beforeOwn.Opponent;
        var afterEnemy = afterOwn.Opponent;
        bool heroPower = actionType == PlayerTaskType.HERO_POWER;
        int beforeLife = beforeEnemy.Hero.Health + beforeEnemy.Hero.Armor;
        int afterLife = afterEnemy.Hero.Health + afterEnemy.Hero.Armor;
        damageDealt = beforeLife - afterLife;
        if (damageDealt <= 0 || afterEnemy.Hero.BaseHealth != beforeEnemy.Hero.BaseHealth ||
            afterEnemy.Hero.Health > beforeEnemy.Hero.Health || afterEnemy.Hero.Armor > beforeEnemy.Hero.Armor)
            return false;

        if (!SameHeroNonHp(beforeEnemy.Hero, afterEnemy.Hero) ||
            !SameWeapon(beforeEnemy.Hero.Weapon, afterEnemy.Hero.Weapon) ||
            !SameCount(beforeEnemy.AppliedEnchantments, afterEnemy.AppliedEnchantments) ||
            beforeEnemy.Hero.HeroPower.Card.Id != afterEnemy.Hero.HeroPower.Card.Id ||
            beforeEnemy.Hero.HeroPower.Cost != afterEnemy.Hero.HeroPower.Cost ||
            !SameControllerZones(beforeEnemy, afterEnemy, compareHand: powerAttack, allowRemainingManaChange: false) ||
            !SameBoard(beforeEnemy.BoardZone, afterEnemy.BoardZone, ignoreAttackState: false)) return false;

        if (beforeOwn.Hero.Health != afterOwn.Hero.Health || beforeOwn.Hero.BaseHealth != afterOwn.Hero.BaseHealth ||
            (powerAttack ? afterOwn.Hero.Armor < beforeOwn.Hero.Armor : afterOwn.Hero.Armor != beforeOwn.Hero.Armor) ||
            !SameHeroNonHp(beforeOwn.Hero, afterOwn.Hero, powerAttack) ||
            (!astraCompletion && (beforeOwn.Hero.HeroPower.Card.Id != afterOwn.Hero.HeroPower.Card.Id ||
                beforeOwn.Hero.HeroPower.Cost != afterOwn.Hero.HeroPower.Cost)) ||
            !SameWeapon(beforeOwn.Hero.Weapon, afterOwn.Hero.Weapon) ||
            !SameCount(beforeOwn.AppliedEnchantments, afterOwn.AppliedEnchantments) ||
            beforeOwn.HandZone.Count != afterOwn.HandZone.Count ||
            !beforeOwn.HandZone.Zip(afterOwn.HandZone, SameHandCard).All(x => x) ||
            !SameControllerZones(beforeOwn, afterOwn, compareHand: true, allowRemainingManaChange: heroPower) ||
            !SameBoard(beforeOwn.BoardZone, afterOwn.BoardZone, ignoreAttackState: !powerAttack)) return false;

        if (!heroPower && (afterOwn.RemainingMana != beforeOwn.RemainingMana || afterOwn.BaseMana != beforeOwn.BaseMana))
            return false;
        if (heroPower && (afterOwn.BaseMana != beforeOwn.BaseMana ||
            (afterOwn.RemainingMana > beforeOwn.RemainingMana) ||
            ((powerAttack || afterOwn.RemainingMana != beforeOwn.RemainingMana) && QuestCount(beforeOwn) != 0)))
            return false;
        return true;

        static bool SameCount<T>(ICollection<T> left, ICollection<T> right) =>
            (left?.Count ?? 0) == (right?.Count ?? 0);

        static int QuestCount(Controller controller) => controller.SecretZone.ModernQuests.Count +
            (controller.SecretZone.Quest == null ? 0 : 1);

        static bool SameHeroNonHp(Hero left, Hero right, bool allowBuff = false)
        {
            if (left.Id != right.Id || left.Card.Id != right.Card.Id || left.IsFrozen != right.IsFrozen ||
                left.IsImmune != right.IsImmune || left.HasStealth != right.HasStealth) return false;
            if (!allowBuff) return left.AttackDamage == right.AttackDamage &&
                left.AppliedEnchantments?.Count == right.AppliedEnchantments?.Count;
            // With history off, Demon Claws and Shapeshift register only the inverse ATK effect.
            static int TemporaryAttack(Hero hero) => hero.Game.OneTurnEffects
                .Where(x => x.entityId == hero.Id && x.effect.Tag == GameTag.ATK && x.effect.Operator == EffectOperator.ADD)
                .Sum(x => x.effect.Value);
            int gain = right.AttackDamage - left.AttackDamage;
            if (gain < 0 || gain != TemporaryAttack(right) - TemporaryAttack(left)) return false;
            // Clones preserve entity IDs, not enchantment references. Only new temporary buffs may appear.
            var existing = (left.AppliedEnchantments ?? []).ToDictionary(e => e.Id, e => e.Card.Id);
            foreach (var e in right.AppliedEnchantments ?? [])
            {
                if (existing.Remove(e.Id, out var id))
                {
                    if (id != e.Card.Id) return false;
                }
                else if (e.Card.Power?.Enchant?.IsOneTurnEffect != true &&
                    !right.Game.OneTurnEffectEnchantments.Contains(e)) return false;
            }
            return existing.Count == 0;
        }

        static bool SameWeapon(Weapon left, Weapon right) => left == null || right == null
            ? left == null && right == null
            : left.Id == right.Id && left.Card.Id == right.Card.Id && left.AttackDamage == right.AttackDamage &&
              left.Durability == right.Durability && PayloadRules.WeaponSpellDbfId(left) == PayloadRules.WeaponSpellDbfId(right);

        bool SameHandCard(IPlayable left, IPlayable right) => left.Id == right.Id && left.Card.Id == right.Card.Id &&
            (astraCompletion ? right.Cost == left.Cost : right.Cost <= left.Cost) &&
            (left as Character)?.AttackDamage == (right as Character)?.AttackDamage &&
            (left as Character)?.Health == (right as Character)?.Health && (left as Weapon)?.Durability == (right as Weapon)?.Durability;

        static bool SameControllerZones(Controller left, Controller right, bool compareHand, bool allowRemainingManaChange)
        {
            if (compareHand && left.HandZone.Count != right.HandZone.Count) return false;
            if (left.DeckZone.Count != right.DeckZone.Count || left.SecretZone.Count != right.SecretZone.Count ||
                left.GraveyardZone.Count != right.GraveyardZone.Count || left.SecretZone.Quest?.Id != right.SecretZone.Quest?.Id ||
                left.SecretZone.ModernQuests.Count != right.SecretZone.ModernQuests.Count ||
                !left.SecretZone.ModernQuests.Zip(right.SecretZone.ModernQuests, (a, b) => a.Id == b.Id && a[GameTag.QUEST_PROGRESS] == b[GameTag.QUEST_PROGRESS]).All(x => x) ||
                left.BaseMana != right.BaseMana || !allowRemainingManaChange && left.RemainingMana != right.RemainingMana ||
                left.OverloadOwed != right.OverloadOwed || left.OverloadLocked != right.OverloadLocked ||
                left.NumCardsPlayedThisTurn != right.NumCardsPlayedThisTurn ||
                left.NumSpellsPlayedThisGame != right.NumSpellsPlayedThisGame || left[GameTag.CORPSES] != right[GameTag.CORPSES] ||
                left.AppliedEnchantments?.Count != right.AppliedEnchantments?.Count) return false;
            return true;
        }

        static bool SameBoard(IEnumerable<Minion> left, IEnumerable<Minion> right, bool ignoreAttackState)
        {
            if (left.Count() != right.Count()) return false;
            foreach (var pair in left.Zip(right, (a, b) => (a, b)))
            {
                var a = pair.a;
                var b = pair.b;
                if (a.Id != b.Id || a.Card.Id != b.Card.Id || a.AttackDamage != b.AttackDamage || a.Health != b.Health ||
                    a.BaseHealth != b.BaseHealth || a.Damage != b.Damage || a.HasTaunt != b.HasTaunt ||
                    a.HasDivineShield != b.HasDivineShield || a.HasStealth != b.HasStealth || a.IsFrozen != b.IsFrozen ||
                    a[GameTag.REBORN] != b[GameTag.REBORN] || a.HasWindfury != b.HasWindfury || a.HasLifeSteal != b.HasLifeSteal ||
                    a.Poisonous != b.Poisonous || a.IsDormant != b.IsDormant || a.IsSilenced != b.IsSilenced ||
                    a.Untouchable != b.Untouchable || a[GameTag.DURABILITY] != b[GameTag.DURABILITY] ||
                    a[GameTag.TAG_SCRIPT_DATA_NUM_1] != b[GameTag.TAG_SCRIPT_DATA_NUM_1] ||
                    a[GameTag.TAG_SCRIPT_DATA_NUM_2] != b[GameTag.TAG_SCRIPT_DATA_NUM_2] ||
                    a.AppliedEnchantments?.Count != b.AppliedEnchantments?.Count ||
                    a[GameTag.LOCATION_ACTION_COOLDOWN] != b[GameTag.LOCATION_ACTION_COOLDOWN] ||
                    !ignoreAttackState && (a.NumAttacksThisTurn != b.NumAttacksThisTurn || a.IsExhausted != b.IsExhausted)) return false;
            }
            return true;
        }
    }

    private static int Salt(int seed, int actor, int turn, int world) => Salt(Salt(seed, actor, turn), 0, world);

    private sealed class AutoQAggregation
    {
        public readonly int[] Visits;
        private readonly double[] bestQ, sumProb;
        private readonly int[,] worldVisits;
        private readonly double[,] worldBestQ;
        private readonly int worldCount;
        private readonly double rootValue;
        private readonly bool cautious;

        public AutoQAggregation(string mode, int actionCount, int worldCount, double rootValue)
        {
            this.worldCount = worldCount;
            this.rootValue = rootValue;
            Visits = new int[actionCount];
            bestQ = Enumerable.Repeat(double.NegativeInfinity, actionCount).ToArray();
            if (mode == "mean") sumProb = new double[actionCount];
            cautious = mode == "world2cautious";
            if (mode == "world2max" || cautious)
            {
                worldVisits = new int[actionCount, worldCount];
                worldBestQ = new double[actionCount, worldCount];
                for (int i = 0; i < actionCount; i++)
                    for (int w = 0; w < worldCount; w++)
                        worldBestQ[i, w] = double.NegativeInfinity;
            }
        }

        public int WorldVisits(int i, int w) => worldVisits == null ? Visits[i] : worldVisits[i, w];

        public bool IsScored(int i) => Visits[i] > 0 || double.IsFinite(bestQ[i]);

        public bool Record(int i, int w, double score, bool countVisit = true, double? originalScore = null)
        {
            if (countVisit) Visits[i]++;
            if (sumProb != null)
            {
                if (countVisit) sumProb[i] += ScoreToProb(score);
                // A sibling can improve its original rollout's sample without adding a sample.
                else if (originalScore is { } original && score > original)
                    sumProb[i] += ScoreToProb(score) - ScoreToProb(original);
            }
            if (worldVisits != null)
            {
                if (countVisit) worldVisits[i, w]++;
                worldBestQ[i, w] = Math.Max(worldBestQ[i, w], score);
            }
            if (score <= bestQ[i]) return false;
            bestQ[i] = score;
            return true;
        }

        public double AggProb(int i)
        {
            if (!IsScored(i)) return ScoreToProb(rootValue);
            if (sumProb != null && Visits[i] > 0) return sumProb[i] / Visits[i];
            if (worldVisits == null) return ScoreToProb(bestQ[i]);

            double sum = 0;
            double min = 1;
            int visitedWorlds = 0;
            for (int w = 0; w < worldCount; w++)
            {
                if (worldVisits[i, w] == 0 && !double.IsFinite(worldBestQ[i, w])) continue;
                double p = ScoreToProb(worldBestQ[i, w]);
                sum += p;
                if (cautious) min = Math.Min(min, p);
                visitedWorlds++;
            }
            double mean = sum / visitedWorlds;
            return cautious && visitedWorlds >= 2 && min != mean ? 0.65 * min + 0.35 * mean : mean;
        }

        public double AggScore(int i)
        {
            if (!IsScored(i)) return rootValue;
            return worldVisits == null && (sumProb == null || Visits[i] == 0)
                ? bestQ[i] : ProbToLogit(AggProb(i));
        }
    }

    private static string EffectiveQAgg(string mode, bool boost, bool cautiousTurn = false, bool antiOptimism = false) =>
        cautiousTurn ? "world2cautious"
        : mode == "world2max_lethal" ? (boost && !antiOptimism ? "max" : "world2max") : mode;

    private static int CautiousRootCount(int legalCount, int gumbelM, int totalK, bool boost)
    {
        if (totalK == 16 && gumbelM == 8) return Math.Min(legalCount, 6);
        return Math.Min(legalCount, Math.Max(1, boost ? Math.Min(Math.Max(gumbelM, 10), totalK / 2)
            : Math.Min(gumbelM, Math.Max(2, totalK / 2))));
    }

    private static double MinMaxQRank(double prior, double scale, AutoQAggregation stats, int action,
        int[] active, double eps)
    {
        double qMin = double.PositiveInfinity, qMax = double.NegativeInfinity;
        foreach (int i in active)
        {
            double q = stats.AggProb(i);
            qMin = Math.Min(qMin, q);
            qMax = Math.Max(qMax, q);
        }
        double normProb = (stats.AggProb(action) - qMin) / Math.Max(qMax - qMin, eps);
        return prior + scale * normProb;
    }

    private static void VerifyQAggregation()
    {
        const double win = 1_000_000, loss = -1_000_000, rootValue = -0.25;
        Equal(ScoreToProb(win), 1, "win probability");
        Equal(ScoreToProb(loss), 0, "loss probability");
        Equal(ProbToLogit(1), win, "win logit");
        Equal(ProbToLogit(0), loss, "loss logit");
        foreach (double score in new[] { -12.0, -1, 0, 2, 12 })
            Equal(ProbToLogit(ScoreToProb(score)), score, "score round-trip");

        var max = new AutoQAggregation("max", 1, 1, rootValue);
        var mean = new AutoQAggregation("mean", 1, 1, rootValue);
        var singleWorld = new AutoQAggregation("world2max", 1, 1, rootValue);
        var twoWorlds = new AutoQAggregation("world2max", 1, 2, rootValue);
        foreach (var stats in new[] { max, mean, singleWorld, twoWorlds })
        {
            Equal(stats.AggScore(0), rootValue, "unvisited action score");
            Equal(stats.AggProb(0), ScoreToProb(rootValue), "unvisited action probability");
            stats.Record(0, 0, loss);
            Equal(stats.AggScore(0), loss, "terminal loss");
            stats.Record(0, 0, win);
        }
        Equal(max.AggScore(0), win, "max of a win and loss");
        Equal(mean.AggScore(0), 0, "mean of a win and loss");
        mean.Record(0, 0, win);
        Equal(mean.AggProb(0), 2.0 / 3, "mean weights each visit");
        Equal(mean.AggScore(0), Math.Log(2), "mean logit");
        Equal(singleWorld.AggScore(0), win, "one-world lethal");
        Equal(twoWorlds.AggScore(0), win, "unvisited world is ignored");
        twoWorlds.Record(0, 1, loss);
        Equal(twoWorlds.AggProb(0), 0.5, "two worlds with one lethal");
        Equal(twoWorlds.AggScore(0), 0, "one-world lethal logit in two worlds");
        twoWorlds.Record(0, 1, win);
        Equal(twoWorlds.AggProb(0), 1, "lethal in both worlds");
        Equal(twoWorlds.AggScore(0), win, "two-world lethal logit");

        if (EffectiveQAgg("world2max_lethal", true) != "max" ||
            EffectiveQAgg("world2max_lethal", false) != "world2max" ||
            EffectiveQAgg("world2max", true) != "world2max")
            throw new InvalidOperationException("Incorrect lethal-aware Q aggregation mode.");
        var statsForRank = new AutoQAggregation("max", 4, 1, ProbToLogit(0.52));
        statsForRank.Record(0, 0, ProbToLogit(0.51));
        statsForRank.Record(1, 0, ProbToLogit(0.53));
        statsForRank.Record(3, 0, win);
        int[] active = [0, 1, 2];
        Equal(MinMaxQRank(-1, 3, statsForRank, 0, active, 0.01), -1, "normalized minimum");
        Equal(MinMaxQRank(-1, 3, statsForRank, 1, active, 0.01), 2, "normalized maximum");
        Equal(MinMaxQRank(-1, 3, statsForRank, 2, active, 0.01), 0.5, "normalized unvisited action");
        Equal(MinMaxQRank(-1, 3, statsForRank, 1, active, 0.04), 0.5, "normalization epsilon floor");
        Equal(MinMaxQRank(-1, 3, statsForRank, 1, [1], 0.01), -1, "normalization with zero spread");

        static void Equal(double actual, double expected, string scenario)
        {
            if (!(Math.Abs(actual - expected) <= 1e-9))
                throw new InvalidOperationException($"Q aggregation {scenario}: expected {expected}, got {actual}.");
        }
    }

    public static int AutoStonePlanVerify()
    {
        var run = new AutoRun(new Dictionary<string, string>(), seeds: 1);
        var (primary, opponent) = V7DeckPair(run.Decks, run.First);
        var game = CreateGame(primary, opponent, 1, run.First, run.Meta);
        for (int step = 0; game.Step == Step.BEGIN_MULLIGAN; step++)
            Apply(game, FastMove(game, Legal(game, step)));
        AutoStoneSeatPolicy.VerifyPlan(game);
        VerifyQAggregation();
        VerifyReplyGate();
        var (deck1, deck2) = run.First == 1 ? (primary, opponent) : (opponent, primary);
        AutoStoneSeatPolicy.VerifyStrictDamage(game, deck1, deck2, run.Brain);
        var trace = new AutoMatchTrace(1, deck1, deck2, run.Brain, false, false);
        AutoStoneSeatPolicy.VerifyReplyBeam(game, trace);
        AutoStoneSeatPolicy.VerifyV63SwapParts(game, trace, game.CurrentPlayer.PlayerId == 1 ? deck1 : deck2, run.Brain);
        AutoStoneSeatPolicy.VerifyTruncatedCrn(game, deck1, deck2, run.Brain);
        AutoStoneSeatPolicy.VerifyEvReplyCrn(game, deck1, deck2, run.Brain);
        VerifyIsolatedOpponentSearch();
        Console.WriteLine("{\"strict_plan_key\":true,\"cache_indexing\":true,\"q_agg_verify\":true,\"q_norm_verify\":true,\"reply_beam_verify\":true,\"reply_gate_verify\":true,\"v63_swap_parts_verify\":true,\"neural_h_verify\":true,\"trunc_crn_verify\":true,\"ev_reply_crn_verify\":true,\"ev_reply_own_sot_verify\":true,\"isolated_opponent_verify\":true}");
        return 0;
    }

    private static void VerifyIsolatedOpponentSearch()
    {
        var defaults = V7Options(["rollout_k=8", "ev_rerank_top=6", "ev_rerank_rollout=1", "reply_mode=none"]);
        var expected = AutoSearch(defaults);
        foreach (string mode in new[] { "ev_reply_own_sot", "ev_reply_crn" })
        {
            var args = new Dictionary<string, string>(defaults, defaults.Comparer)
            {
                ["reply_mode"] = mode, ["trunc_plies"] = "2", ["trunc_worlds"] = "5",
                ["trunc_margin"] = "0.4", ["reply_top"] = "2", ["reply_w"] = "3", ["reply_blend"] = "0.5",
                ["ev_max_per_root"] = "2", ["ev_keep_policy_top"] = "1", ["end_turn_completion"] = "1",
                ["mull_draws"] = "23"
            };
            var own = AutoSearch(args);
            if (ResolveOpponentSearch(args, own, self: false) != expected ||
                ResolveOpponentSearch(args, own, self: true) != own ||
                ResolveOpponentMullDraws(args, self: false, 23, 4) != 4)
                throw new InvalidOperationException($"Learner settings leaked into the default opponent for {mode}.");
            args["opp_ev_worlds"] = "7";
            args["opp_ev_max_per_root"] = "1";
            args["opp_ev_keep_policy_top"] = "1";
            args["opp_end_turn_completion"] = "1";
            args["opp_mull_draws"] = "3";
            var opponent = ResolveOpponentSearch(args, own, self: false);
            var config = AutoRolloutOpponentConfig(opponent, 15, full: true);
            if (opponent != (expected with { EvWorlds = 7, EvMaxPerRoot = 1, EvKeepPolicyTop = true, EndTurnCompletion = true }) ||
                ResolveOpponentMullDraws(args, self: false, 23, 4) != 3 ||
                ResolveOpponentMullDraws(args, self: true, 23, 4) != 23 ||
                config["ReplyMode"]?.GetValue<string>() != "none" || config["EvWorlds"]?.GetValue<int>() != 7 ||
                config["EvMaxPerRoot"]?.GetValue<int>() != 1 ||
                config["EndTurnCompletion"]?.GetValue<bool>() != true || config["LethalMs"]?.GetValue<int>() != 15)
                throw new InvalidOperationException($"Explicit opponent overrides or their report were not exact for {mode}.");

            args["opp_reply_mode"] = "ev_reply_crn";
            args["opp_trunc_worlds"] = "3";
            if (ResolveOpponentSearch(args, own, self: false) is not
                { ReplyMode: "ev_reply_crn", TruncPlies: 1, TruncWorlds: 3, ReplyBlend: 1 })
                throw new InvalidOperationException("The opponent's one-ply CRN inherited learner reply settings.");
            args["opp_reply_mode"] = mode;
            args["opp_trunc_plies"] = "2";
            try { _ = ResolveOpponentSearch(args, own, self: false); }
            catch (ArgumentException) { continue; }
            throw new InvalidOperationException($"The opponent accepted learner-only {mode} with trunc_plies=2.");
        }
        var legacy = V7Options(["rollout_k=4", "ev_rerank_top=2", "reply_mode=ev_reply_crn", "trunc_plies=1", "reply_w=3"]);
        var legacySearch = AutoSearch(legacy);
        if (ResolveOpponentSearch(legacy, legacySearch, self: false) != legacySearch)
            throw new InvalidOperationException("One-ply CRN no longer inherits its legacy reply settings.");
    }

    private static void VerifyReplyGate()
    {
        if (!ShouldRunReply("always", 0.5, 28, 0, 0, 5))
            throw new InvalidOperationException("The always gate must run reply on an empty board.");
        if (ShouldRunReply("threat", 0.5, 28, 2, 1, 5))
            throw new InvalidOperationException("The threat gate must skip reply when ahead without pressure.");
        if (!ShouldRunReply("threat", -0.1, 28, 2, 1, 5))
            throw new InvalidOperationException("Negative root value must trigger reply.");
        if (!ShouldRunReply("threat", 0.5, 28, 5, 1, 5))
            throw new InvalidOperationException("Five board attack must trigger reply.");
        if (!ShouldRunReply("threat", 0.5, 28, 2, 2, 5))
            throw new InvalidOperationException("Two board minions must trigger reply.");
        if (!ShouldRunReply("threat", 0.5, 12, 2, 1, 5) || !ShouldRunReply("threat", 0.5, 13, 2, 1, 5))
            throw new InvalidOperationException("Lethal pressure must trigger reply at or below the HP threshold.");
    }

    private sealed partial class AutoStoneSeatPolicy
    {
        internal bool TrackLastRerank { get; set; }
        internal bool TrackLastRerankFinalists { get; set; }
        internal AutoRerankDetail LastRerankDetail { get; private set; }
        internal bool TrackLastSearchRoot { get; set; }
        internal AutoSearchResult LastSearchResult { get; private set; }
        internal float[] LastRootLogits { get; private set; }
        internal AutoRerankSummary LastRerank { get; private set; }

        private sealed record TurnPlan(int Turn, BotAction[] Moves, string[] Keys)
        {
            public int Next { get; set; } = 1;
        }

        private TurnPlan cachedPlan;
        public int PlanReuseHits { get; private set; }
        public int PlanReuseMisses { get; private set; }
        public int LethalBoostHits { get; private set; }

        // Passive observers receive the original search statistics and never force a fresh decision.
        private bool ActivePolicyRecording(bool recordPolicy) => recordPolicy && !search.PassiveCapture;

        private PlayerTask TryReusePlan(Game game, Controller ctrl, PlayerTask[] tasks, bool recordPolicy)
        {
            if (cachedPlan is not { } plan) return null;
            bool guard = search.UseBeamEv || search.ExactLethal || search.TrailingHp;
            if (search.PlanReuse && !ActivePolicyRecording(recordPolicy) && plan.Turn == game.Turn && ctrl.Choice == null
                && (guard ? TryV7Simulation(() => StrictPlanKey(game, actor)) : StrictPlanKey(game, actor)) == plan.Keys[plan.Next - 1])
            {
                PlayerTask Match() => Array.Find(tasks, t => BotAction.From(t).Equals(plan.Moves[plan.Next]));
                var task = guard ? TryV7Simulation(Match) : Match();
                if (task != null)
                {
                    PlanReuseHits++;
                    if (++plan.Next == plan.Moves.Length) cachedPlan = null;
                    return task;
                }
            }
            cachedPlan = null;
            PlanReuseMisses++;
            return null;
        }

        public static void VerifyStrictDamage(Game original, ImportedDeck deck1, ImportedDeck deck2, BrainOptions brain)
        {
            Game Fixture(string power = "HERO_10bp")
            {
                var game = original.CloneExact(history: true);
                var own = game.CurrentPlayer;
                foreach (var card in own.HandZone.ToArray()) own.SetasideZone.Add(own.HandZone.Remove(card));
                Power(own, power);
                own.BaseMana = power == "CS2_017" ? 2 : 1;
                own.Hero.IsExhausted = false;
                own.Opponent.Hero.Health = 20;
                if (power == "HERO_10bp") Add(own, "TIME_047", Zone.HAND);
                return game;
            }

            static PlayerTask Face(Game game) => LegalTasks(game).Single(t =>
                t.PlayerTaskType == PlayerTaskType.HERO_ATTACK && t.Target == game.CurrentPlayer.Opponent.Hero);

            static Game Swing(Game before, bool usePower)
            {
                var after = before.CloneExact(history: true);
                if (usePower) Apply(after, LegalTasks(after).Single(t => t.PlayerTaskType == PlayerTaskType.HERO_POWER));
                Apply(after, Face(after));
                return after;
            }

            var ready = Fixture();
            ready.CurrentPlayer.HeroPowerDisabled = true;
            ready.CurrentPlayer.Hero.AttackDamage = 1;
            var swung = Swing(ready, false);
            Require(ready.CurrentPlayer.HandZone.Single().Cost == 5 && swung.CurrentPlayer.HandZone.Single().Cost == 4 &&
                IsStrictlyDominatingEnemyDamage(ready, swung, ready.CurrentPlayer.PlayerId, PlayerTaskType.HERO_ATTACK,
                    out int hit) && hit == 1, "Coyote discount blocked a free swing.");
            Require(!StrictDamage(ready, swung, ready.CurrentPlayer.PlayerId, PlayerTaskType.HERO_ATTACK,
                false, false, out _, astraCompletion: true), "Strict completion accepted a changed hand cost.");
            CostRules.SetCostThisTurn((Playable)swung.CurrentPlayer.HandZone.Single(), 7);
            Require(swung.CurrentPlayer.HandZone.Single().Cost > 5 &&
                !IsStrictlyDominatingEnemyDamage(ready, swung, ready.CurrentPlayer.PlayerId,
                PlayerTaskType.HERO_ATTACK, out _), "Strict damage allowed a hand cost increase.");
            VerifyCompletion(ready, false);

            var dh = Fixture();
            int actor = dh.CurrentPlayer.PlayerId;
            var attacked = Swing(dh, true);
            Require(attacked.CurrentPlayer.HandZone.Single().Cost == 4 &&
                IsStrictlyDominatingHeroPowerAttack(dh, attacked, actor, false, out int damage) && damage == 1,
                "Demon Claws into face damage failed strict dominance.");
            Require(!IsStrictlyDominatingHeroPowerAttack(dh, attacked, actor, true, out _),
                "A hidden real-root secret was ignored.");
            attacked.CurrentPlayer.Hero.AttackDamage++;
            Require(!IsStrictlyDominatingHeroPowerAttack(dh, attacked, actor, false, out _),
                "Strict power attack accepted an untracked permanent attack buff.");
            VerifyCompletion(dh, true);

            var druid = Fixture("CS2_017");
            var shifted = Swing(druid, true);
            Require(shifted.CurrentPlayer.Hero.Armor == druid.CurrentPlayer.Hero.Armor + 1 &&
                IsStrictlyDominatingHeroPowerAttack(druid, shifted, actor, false, out int druidDamage) && druidDamage == 1,
                "Shapeshift armor blocked strict face damage.");
            VerifyCompletion(druid, true);

            var armed = Fixture();
            var own = armed.CurrentPlayer;
            own.Hero.Weapon = (Weapon)Entity.FromCard(own, Cards.FromId("CS2_106"), zone: own.SetasideZone);
            var spent = Swing(armed, true);
            Require(spent.CurrentPlayer.Hero.Weapon.Durability == own.Hero.Weapon.Durability - 1 &&
                !IsStrictlyDominatingHeroPowerAttack(armed, spent, actor, false, out _),
                "Strict power attack spent weapon durability.");
            var secret = Fixture();
            var enemy = secret.CurrentPlayer.Opponent;
            Entity.FromCard(enemy, Cards.FromId("EX1_287"), zone: enemy.SecretZone);
            Require(enemy.SecretZone.Count == 1 &&
                !IsStrictlyDominatingHeroPowerAttack(secret, Swing(secret, true), actor, false, out _),
                "Strict power attack ignored an enemy secret.");
            VerifyCompletion(secret, true, blocked: true);

            void VerifyCompletion(Game game, bool usePower, bool blocked = false)
            {
                var tasks = LegalTasks(game);
                int pass = Array.FindIndex(tasks, t => t.PlayerTaskType == PlayerTaskType.END_TURN);
                var model = new BeamVerifyEvaluator
                {
                    Prior = (_, _, a) => a.ActionType == AutoEnd ? 30 : 0,
                    Value = (_, history) => history.Any(e => e.IsOwn &&
                        e.EventType is AutoHeroAttack + 1 or AutoHeroPower + 1) ? -1 : 1
                };
                var config = AutoSearch(new Dictionary<string, string> { ["search_mode"] = "gumbel", ["rollout_k"] = "4",
                    ["ev_rerank_top"] = "2", ["reply_mode"] = "ev_reply_crn" }) with
                {
                    RolloutK = tasks.Length, GumbelM = tasks.Length, GumbelScale = 0, RolloutTemp = 0,
                    PlanReuse = true, EvWorlds = 2, ReplyTop = 2, ReplyGate = "always", ReplyBlend = 0.5,
                    TruncPlies = 1, TruncWorlds = 2, TruncMargin = 1
                };
                var trace = new AutoMatchTrace(1, deck1, deck2, brain, false, false);
                trace.BeforeDecision(game);
                int seat = game.CurrentPlayer.PlayerId;
                AutoStoneSeatPolicy Policy(bool completion) => new(model, 1, seat, seat == 1 ? deck1 : deck2,
                    0, 0, config with { EndTurnCompletion = completion }, trace, 0, 1);
                var logits = tasks.Select(t => t.PlayerTaskType == PlayerTaskType.END_TURN ? 30f : 0f).ToArray();
                var baseline = Policy(false).ChooseGumbelSearch(game, tasks, 0, logits, false, false, capturePath: true);
                Require(baseline.Chosen == pass && baseline.Path.Length == 1, "Expected a rigged pass before completion.");
                var policy = Policy(true);
                var result = policy.ChooseGumbelSearch(game, tasks, 0, logits, false, false, capturePath: true);
                PlayerTaskType[] expected = blocked ? [PlayerTaskType.END_TURN] : usePower
                    ? [PlayerTaskType.HERO_POWER, PlayerTaskType.HERO_ATTACK, PlayerTaskType.END_TURN]
                    : [PlayerTaskType.HERO_ATTACK, PlayerTaskType.END_TURN];
                Require(BotAction.From(tasks[result.Chosen]).Equals(result.Path[0]) &&
                    result.Path.Select(a => a.Type).SequenceEqual(expected),
                    $"Strict completion expected {string.Join(',', expected)}, got {string.Join(',', result.Path)}.");
                for (int i = 0; i < expected.Length; i++)
                {
                    var next = i == 0 ? tasks[result.Chosen] : policy.TryReusePlan(game, game.CurrentPlayer, LegalTasks(game), false);
                    Require(next != null && BotAction.From(next).Equals(result.Path[i]) &&
                        (expected[i] != PlayerTaskType.HERO_ATTACK || next.Target == game.CurrentPlayer.Opponent.Hero),
                        $"Incorrect strict plan step {i}.");
                    if (expected[i] != PlayerTaskType.END_TURN) Apply(game, next);
                }
            }
        }

        public static void VerifyPlan(Game game)
        {
            var ctrl = game.CurrentPlayer;
            var policy = new AutoStoneSeatPolicy(null, 0, ctrl.PlayerId, null, 0, 0,
                AutoSearch(new Dictionary<string, string> { ["rollout_k"] = "8" }, duel: true), null, 0, 1);
            var tasks = Legal(game, 2).ToArray();
            var task = tasks.First(t => t.PlayerTaskType == PlayerTaskType.END_TURN);
            var move = BotAction.From(task);
            string beforeStep1 = StrictPlanKey(game, ctrl.PlayerId);
            var divergent = game.CloneExact();
            divergent.CurrentPlayer.BaseMana++;
            string beforeStep2 = StrictPlanKey(divergent, ctrl.PlayerId);
            if (beforeStep1 == beforeStep2)
                throw new InvalidOperationException("Plan key did not detect mana divergence.");
            policy.cachedPlan = new TurnPlan(game.Turn, [move, move, move], [beforeStep1, beforeStep2]);
            if (policy.TryReusePlan(game, ctrl, tasks, false) != task || policy.cachedPlan?.Next != 2)
                throw new InvalidOperationException("Plan step 1 did not use the fingerprint at index 0.");
            if (policy.TryReusePlan(game, ctrl, tasks, false) != null || policy.cachedPlan != null || policy.PlanReuseMisses != 1)
                throw new InvalidOperationException("Plan step 2 accepted a divergent fingerprint.");
            policy.cachedPlan = new TurnPlan(game.Turn, [move, move, move], [beforeStep1, beforeStep2]) { Next = 2 };
            var nextTasks = Legal(divergent, 2).ToArray();
            if (policy.TryReusePlan(divergent, divergent.CurrentPlayer, nextTasks, false) == null
                || policy.cachedPlan != null || policy.PlanReuseHits != 2)
                throw new InvalidOperationException("Plan step 2 did not use the fingerprint at index 1.");
        }

        public static void VerifyReplyBeam(Game game, AutoMatchTrace trace)
        {
            double[] probs = [0.0, 0.8];
            Check(BlendReplyProbs(probs, 0), 0.4, "mean");
            Check(BlendReplyProbs(probs, 0.25), 0.3, "worst-world blend");
            Check(BlendReplyProbs([0.8], 0.25), 0.8, "single world");

            int seat = game.CurrentPlayer.PlayerId;
            var state = FairBotState.Create(game, seat, 1, DeckStyle.Control,
                new FairOptions { TrackOwnDeck = true, RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
                    ShowOwnCarriedCards = true, ShowPublicCaptures = true });
            var evaluator = new ReplyVerifyEvaluator();
            var search = AutoSearch(new Dictionary<string, string>
            {
                ["reply_mode"] = "beam", ["reply_w"] = "2", ["reply_blend"] = "0.5"
            });
            var policy = new AutoStoneSeatPolicy(evaluator, 1, seat, null, 0, 0, search, trace, 0, 1);
            var replyLog = trace.Log(3 - seat);
            var beforePass = new AutoEndpoint(state, trace.Log(seat), 0, state, replyLog);
            var ended = policy.SampleReplyEnd(beforePass, replyLog.Clone(), 1, 0);
            var endpoint = beforePass with { State = ended };
            // Four samples require a settled non-terminal leaf for every endpoint and world.
            var finalProbs = policy.EvaluateBeamReplies([endpoint, endpoint with { FirstAction = 1 }], [0.2, 0.8], 1);
            if (evaluator.ValueCalls != 1)
                throw new InvalidOperationException("Expected exactly one reply value batch.");
            Check(finalProbs[0], 0.1 + 0.5 * (0.375 * 0.5 + 0.625 * ScoreToProb(-2)), "first endpoint");
            Check(finalProbs[1], 0.4 + 0.5 * (0.375 * ScoreToProb(2) + 0.625 * 0.5), "second endpoint");

            static void Check(double actual, double expected, string scenario)
            {
                if (!(Math.Abs(actual - expected) <= 1e-9))
                    throw new InvalidOperationException($"Reply probability {scenario}: expected {expected}, got {actual}.");
            }
        }

        public static void VerifyV63SwapParts(Game game, AutoMatchTrace trace, ImportedDeck primary, BrainOptions brain)
        {
            int seat = game.CurrentPlayer.PlayerId;
            int turnSeed = Salt(1, seat, game.Turn);
            var root = FairBotState.Create(game, seat, turnSeed, DeckStyle.Control,
                new FairOptions { TrackOwnDeck = true, Observations = trace.Ledger(seat), RemoveOpponentSecrets = true,
                    MaterializeOwnDeckTriggers = true, ShowOwnCarriedCards = true, ShowPublicCaptures = true });
            var ended = root.ForReplyEndTurn();
            if (ended.IsTerminal || ended.CurrentPlayerId == seat)
                throw new InvalidOperationException("Expected a live post-pass v63 verification state.");
            var legal = Legal(game, 2).ToArray();
            int passIndex = Array.FindIndex(legal, task => task.PlayerTaskType == PlayerTaskType.END_TURN);
            PlayerTask[] pass = [legal[passIndex]];
            var search = AutoSearch(new Dictionary<string, string>
            {
                ["reply_mode"] = "v63_minimax", ["reply_w"] = "6", ["reply_nodes"] = "120"
            });
            // The public checkout does not ship the trained v63 checkpoint.
            bool hasWeights = AutoModelPaths(search.V63UniStone).Split('|').All(File.Exists);
            var context = hasWeights ? AutoV63Context.Create(search, brain) :
                new AutoV63Context(search, brain, UniStoneEnsemble.ForPlanVerification());
            AutoStoneSeatPolicy Policy(AutoSearchOptions options) =>
                new(null, 1, seat, primary, 0, 0, options, trace, 0, 1, context);

            var prevSearch = DeckPlanEvaluator.NeuralSearchOverride;
            var prevReply = ReplyModel.NeuralReplyPolicyEval;
            var prevDiscover = DeckPlanEvaluator.LlmDiscoverOverride;
            try
            {
                DeckPlanEvaluator.NeuralSearchOverride = null;
                double h = root.ForReplyEndTurn().Evaluate();
                DeckPlanEvaluator.NeuralSearchOverride = (_, _, _, _, _, _, _, _) => -41;
                ReplyModel.NeuralReplyPolicyEval = (_, _, _, _, _) => -42;
                DeckPlanEvaluator.LlmDiscoverOverride = (_, _) => -43;
                var sentinelSearch = DeckPlanEvaluator.NeuralSearchOverride;
                var sentinelReply = ReplyModel.NeuralReplyPolicyEval;
                var sentinelDiscover = DeckPlanEvaluator.LlmDiscoverOverride;
                var hybrid = AutoSearch(new Dictionary<string, string>
                {
                    ["eot_eval"] = "neural_h", ["eot_h_lambda"] = "0.25", ["v63_unistone"] = "unused"
                });
                if (AutoV63Context.Create(hybrid, brain) != null ||
                    Policy(hybrid).NeuralHScore(ended, root, 0.75f) != 0.75f + (float)(0.25 * h / 100.0))
                    throw new InvalidOperationException("neural_h did not match V + lambda * H / 100.");
                CheckRestored();

                foreach (string mode in new[] { "v63_static", "v63_fast", "v63_deep" })
                {
                    var policy = Policy(search with { EotEval = mode, ReplyMode = "neural", ReplyWorlds = 0, RolloutK = 2 });
                    var turn = policy.CreateV63Turn(game, root);
                    float actual = policy.ScoreV63StaticLeaf(ended, root, turn);
                    CheckRestored();
                    if (!float.IsFinite(actual))
                        throw new InvalidOperationException($"{mode} returned a nonfinite logit.");
                    if (mode == "v63_static")
                    {
                        double expected = policy.WithV63Hooks(() => ended.Evaluate(turn.Evaluator) / 100.0);
                        if (Math.Abs(actual - expected) > 1e-6 || !double.IsFinite(expected))
                            throw new InvalidOperationException($"{mode}: expected {expected}, got {actual}.");
                        CheckRestored();
                    }
                    // The policy has no neural model and no reply log on this forced-pass line.
                    var result = policy.ChooseGumbelSearch(game, legal, 123f, new float[legal.Length], false, false, passIndex);
                    if (result.Chosen != passIndex || result.Visits[passIndex] != 2 || result.BestQ[passIndex] != actual)
                        throw new InvalidOperationException($"{mode} did not score the Gumbel pre-pass endpoint.");
                    if (result.Q.Where((_, i) => i != passIndex).Any(q => q != Math.Clamp((double)actual, -12, 12)))
                        throw new InvalidOperationException($"{mode} did not use the v63 root fallback.");
                    if (policy.ChooseSearch(game, pass, [0f], out _, 123f) != 0)
                        throw new InvalidOperationException($"{mode} did not score the legacy endpoint.");
                    CheckRestored();
                }

                var minimax = Policy(search);
                var replyTurn = minimax.CreateV63Turn(game, root);
                var ep = new AutoEndpoint(ended, trace.Log(seat), 0, root, null);
                double score = minimax.EvaluateV63MinimaxReplies(game, root, [ep], [0.5], turnSeed, replyTurn)[0];
                CheckRestored();
                double expectedScore = minimax.WithV63Hooks(() =>
                {
                    var job = ReplyModel.Job(root, minimax.v63Pilot.Profile, turnSeed, replyTurn.Evaluator,
                        replyTurn.Played, replyNodes: 120, samples: 6);
                    while (!job.IsDone) job.StepNode();
                    if (job.Samples.Count == 0 || job.Survival.HasValue || !double.IsFinite(job.Value) || Math.Abs(job.Value) >= 999000)
                        throw new InvalidOperationException("Expected a sampled v63 reply that reaches the finalist transformer.");
                    var sample = ExtractMetaSample(root, replyTurn.Played, seat, "", "", job.Value, job.Value,
                        temporal12: replyTurn.Temporal12);
                    return 100.0 * context.UniEns.ScoreFinalist(sample, context.TfBlend);
                });
                CheckRestored();
                if (!double.IsFinite(score) || !double.IsFinite(expectedScore) || Math.Abs(score - expectedScore) > 1e-9)
                    throw new InvalidOperationException($"v63_minimax: expected {expectedScore}, got {score}.");

                var fault = new InvalidOperationException("v63 hook verification");
                try
                {
                    minimax.WithV63Hooks<int>(() => throw fault);
                }
                catch (InvalidOperationException caught) when (ReferenceEquals(caught, fault)) { }
                CheckRestored();

                void CheckRestored()
                {
                    if (!ReferenceEquals(DeckPlanEvaluator.NeuralSearchOverride, sentinelSearch)
                        || !ReferenceEquals(ReplyModel.NeuralReplyPolicyEval, sentinelReply)
                        || !ReferenceEquals(DeckPlanEvaluator.LlmDiscoverOverride, sentinelDiscover))
                        throw new InvalidOperationException("v63 hooks leaked into the calling thread.");
                }
            }
            finally
            {
                DeckPlanEvaluator.NeuralSearchOverride = prevSearch;
                ReplyModel.NeuralReplyPolicyEval = prevReply;
                DeckPlanEvaluator.LlmDiscoverOverride = prevDiscover;
            }
        }

        private sealed class ReplyVerifyEvaluator : IAutoStoneEvaluator
        {
            public int ValueCalls { get; private set; }
            public float[] EvaluateValues(AutoState[] states, AutoEvent[][] eventHistories)
            {
                ValueCalls++;
                if (states.Length != 4 || eventHistories.Length != 4
                    || eventHistories.Any(log => !log.Any(e => e.IsOwn && e.EventType == AutoEnd + 1)))
                    throw new InvalidOperationException("Expected four settled reply samples with logged passes.");
                return [0, 2, -2, 0];
            }

            public (float, float[]) EvaluateStep(AutoState state, AutoEvent[] events, AutoAction[] actions) =>
                throw new InvalidOperationException("The reply beam must use tactical action scores.");
            public (float, float[])[] EvaluateSteps(AutoState[] states, AutoEvent[][] eventHistories, AutoAction[][] actionSets) =>
                throw new InvalidOperationException("The reply beam must use tactical action scores.");
            public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
                CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask) => throw new NotSupportedException();
        }

        internal sealed class GumbelTrieNode(FairBotState state, AutoEventLog log, AutoEventLog replyLog, int phase)
        {
            internal FairBotState State = state;
            internal readonly AutoEventLog Log = log, ReplyLog = replyLog;
            internal readonly int Phase = phase;
            // Most rollout prefixes have just one continuation. Only allocate a
            // hash table on a genuine fork, never share a node between worlds.
            private BotAction firstMove;
            private GumbelTrieNode firstChild;
            private Dictionary<BotAction, GumbelTrieNode> other;

            internal GumbelTrieNode Find(BotAction move) =>
                move.Equals(firstMove) ? firstChild : other?.GetValueOrDefault(move);

            internal void Remember(BotAction move, GumbelTrieNode child)
            {
                if (firstChild == null) (firstMove, firstChild) = (move, child);
                else (other ??= new()).Add(move, child);
            }

            internal bool IsLeaf => firstChild == null;
            internal PlayerTask[] Tasks;
            internal PolicyInput Input;
            internal (float ValueLogit, float[] PolicyLogits)? StepEvaluation;
            internal PlanCheckpoint Checkpoint;
            internal AutoEndpointKey EndpointKey;
            internal TwoLayerPlay Play;
            internal uint ChoiceCoverageMask;
            internal int RemainingLanes;
            internal bool Retained, RandomStep;
        }

        internal sealed class PlanCheckpoint(Game game)
        {
            private Game game = game;
            private string key;

            internal string Key(int actor)
            {
                if (game != null)
                {
                    key = StrictPlanKey(game, actor);
                    game = null;
                }
                return key;
            }
        }

        public sealed class SearchLane(int rootIndex, int worldIndex, int rolloutNumber, FairBotState state,
            AutoEventLog log, AutoEventLog replyLog)
        {
            public readonly int RootIndex = rootIndex;
            public readonly int WorldIndex = worldIndex;
            public readonly int RolloutNumber = rolloutNumber;
            public AutoEventLog Log = log, ReplyLog = replyLog;
            internal GumbelTrieNode Node;
            public readonly List<BotAction> Path = [];
            internal List<string> ProposalAfter;
            internal readonly List<PlanCheckpoint> Keys = [];
            public FairBotState State = state;
            public FairBotState BeforeEnd;
            public AutoEventLog PreEndLog, PreEndReplyLog;
            public SearchLane OriginalLane;
            public double RecordedScore;
            public bool Random, BeforeEndRandom;
            public double EvProbability;
            public bool VerifiedSiblingWin;
            public float? EvaluatedVLogit;
            public AutoClockEstimate? Clock;
            public AutoState EotSample;
            public List<TwoLayerPlay> TwoLayerPlays;
            public TwoLayerScores TwoLayerScore;
            public bool SurvivesBoard;
        }

        private sealed record EvFinalist(SearchLane Representative, bool Random, Dictionary<int, double> Probabilities);

        public readonly record struct AutoClockEstimate(float Goldfish, float Survival, float PWin);

        private int explainedTurn = -1;
        private int twoLayerBoardCacheTurn = -1;
        private Dictionary<string, LethalOutcome> twoLayerBoardCache;
        public Action<GumbelSearchSnapshot> ObserveGumbel { get; set; }
        public Func<int, bool> ShouldObserveGumbelTurn { get; set; }

        private int siblingSearchTurn = -1;

        private double EffectiveGumbelScale => search.GumbelScale ?? (temperature > 0 ? 1 : 0);

        private bool EvRerankRequested(double gumbelScale, bool recordPolicy) =>
            search.EvRerankTop > 0 && (search.EvRerankRollout || (gumbelScale == 0 && !ActivePolicyRecording(recordPolicy)));

        private bool CanRunReply(Game game, PlayerTask[] legal, float? rootValue)
        {
            if (search.ReplyMode == "none" || search.ReplyTop <= 0 ||
                (search.ReplyMode == "trunc_crn" || search.UseBatchedEvReply ? search.TruncWorlds : search.ReplyWorlds) <= 0) return false;
            if (search.ReplyGate == "always") return true;

            var own = Seat(game, actor);
            var enemy = own.Opponent;
            int ownEffHp = (int)Math.Min(int.MaxValue, (long)own.Hero.Health + own.Hero.Armor);
            int enemyBoardAtk = (int)Math.Min(int.MaxValue, enemy.BoardZone.Where(m => !m.IsDead && !m.Untouchable)
                .Sum(m => (long)Math.Max(0, m.AttackDamage)));
            int enemyBoardCount = enemy.BoardZone.Count(m => !m.IsDead && !m.Untouchable);
            int enemyMana = Math.Min(10, enemy.BaseMana + 1);
            // Legacy combo callers only pass policy logits.
            return ShouldRunReply(search.ReplyGate, rootValue ?? 0, ownEffHp, enemyBoardAtk, enemyBoardCount, enemyMana)
                || (rootValue == null && EvaluateRoot(game, own, trace.Facts(game, own), legal).ValueLogit < 0);
        }

        private sealed record V63Turn(DeckPlanEvaluator Evaluator, string[] Played, double[] Temporal12,
            double OwnHp, double OppHp, double OwnAttack, double OppAttack);

        private T WithV63Hooks<T>(Func<T> action)
        {
            var prevSearch = DeckPlanEvaluator.NeuralSearchOverride;
            var prevReply = ReplyModel.NeuralReplyPolicyEval;
            var prevDiscover = DeckPlanEvaluator.LlmDiscoverOverride;
            try
            {
                DeckPlanEvaluator.NeuralSearchOverride = v63.Hooks.SearchHook;
                ReplyModel.NeuralReplyPolicyEval = v63.Hooks.ReplyHook;
                DeckPlanEvaluator.LlmDiscoverOverride = null;
                return action();
            }
            finally
            {
                DeckPlanEvaluator.NeuralSearchOverride = prevSearch;
                ReplyModel.NeuralReplyPolicyEval = prevReply;
                DeckPlanEvaluator.LlmDiscoverOverride = prevDiscover;
            }
        }

        private DeckPlanEvaluator CreateV63Evaluator(FairBotState root, string[] played)
        {
            var profile = v63Pilot.Profile;
            var evaluator = new DeckPlanEvaluator(v63Pilot.Plan, profile.Budget.Brain)
            {
                RecurringValue = profile.Fixes.On("recurring-value"),
                ZeroDoomed = profile.Fixes.On("doomed-minions"),
                DeathFixes = profile.Fixes,
                TriggerFixes = profile.Fixes,
                OwnDeckValue = profile.Fixes.On("own-deck-value")
            };
            evaluator.SetOpponentEvidence(root.ReplyClass, played);
            if (evaluator.TriggerValue) evaluator.SetTriggerEvidence(root.OwnEvidence, root.OpponentEvidence);
            return evaluator;
        }

        private V63Turn CreateV63Turn(Game game, FairBotState root, bool finalistTeacher = false)
        {
            var ctrl = Seat(game, actor);
            var played = AutoPublicPlays(game, ctrl);
            var evaluator = CreateV63Evaluator(root, played);
            if (!finalistTeacher && search.EotEval != "v63_deep" && search.ReplyMode != "v63_minimax")
                return new V63Turn(evaluator, played, null, 0, 0, 0, 0);
            var facts = root.Facts;
            return new V63Turn(evaluator, played, trace.TemporalBase(game, ctrl, played),
                facts.Own.Hero.Health + (double)facts.Own.Hero.Armor,
                facts.Opponent.Hero.Health + (double)facts.Opponent.Hero.Armor,
                facts.Own.Board.Sum(m => (double)Math.Max(0, m.Attack)),
                facts.Opponent.Board.Sum(m => (double)Math.Max(0, m.Attack)));
        }

        private double ScoreV63Finalist(FairBotState preEnd, V63Turn turn, double raw)
        {
            var t12 = WithActionTemporal(turn.Temporal12, preEnd, turn.OwnHp, turn.OppHp, turn.OwnAttack, turn.OppAttack);
            var sample = ExtractMetaSample(preEnd, turn.Played, actor, "", "", raw, raw, temporal12: t12);
            return v63.UniEns.ScoreFinalist(sample, v63.TfBlend);
        }

        public static double HandcraftedEot(FairBotState state)
        {
            var previous = DeckPlanEvaluator.NeuralSearchOverride;
            try
            {
                DeckPlanEvaluator.NeuralSearchOverride = null;
                return state.IsTerminal ? V7TerminalScore(state, 1_000_000) : state.Evaluate();
            }
            finally { DeckPlanEvaluator.NeuralSearchOverride = previous; }
        }

        private float NeuralHScore(FairBotState state, FairBotState beforeEnd, float logit)
        {
            if (state.IsTerminal) return V7TerminalScore(state, 1_000_000);
            var settled = SettleEot(state, beforeEnd);
            if (settled.IsTerminal) return V7TerminalScore(settled, 1_000_000);
            double h = HandcraftedEot(settled);
            if (Math.Abs(h) >= 999000) return h > 0 ? 1_000_000f : -1_000_000f;
            return logit + (float)(search.EotHLambda * h / 100.0);
        }

        private FairBotState SettleEot(FairBotState state, FairBotState beforeEnd)
        {
            var passState = beforeEnd ?? (state.CurrentPlayerId == actor && state.CanExpand ? state : null);
            if (passState != null && !passState.HasPendingChoice)
            {
                try { return passState.ForReplyEndTurn(); }
                catch (Exception error) when (FairHistory.IsPrivate(error) || error is SimulationFailureException) { }
            }
            return state;
        }

        private float ScoreV63StaticLeaf(FairBotState state, FairBotState beforeEnd, V63Turn turn, string mode = null)
        {
            mode ??= search.EotEval;
            if (state.IsTerminal) return V7TerminalScore(state, 1_000_000);
            var eotState = SettleEot(state, beforeEnd);
            if (eotState.IsTerminal) return V7TerminalScore(eotState, 1_000_000);
            return WithV63Hooks(() =>
            {
                if (mode == "v63_fast")
                {
                    var facts = eotState.Facts;
                    double logit = v63.UniEns.FastPredict(facts.Own, facts.Opponent, facts.Turn,
                        facts.OwnDeckKnowledge, facts.Own.Hand, turn.Played);
                    return (float)(double.IsFinite(logit) ? logit : 0.0);
                }

                double raw = eotState.Evaluate(turn.Evaluator);
                if (Math.Abs(raw) >= 999000) return raw > 0 ? 1_000_000f : -1_000_000f;
                if (mode == "v63_deep")
                {
                    double logit = ScoreV63Finalist(beforeEnd ?? state, turn, raw);
                    return (float)(double.IsFinite(logit) ? logit : raw / 100.0);
                }
                return (float)(double.IsFinite(raw) ? raw / 100.0 : 0.0);
            });
        }

        private double[] EvaluateV63MinimaxReplies(Game game, FairBotState root, AutoEndpoint[] endpoints,
            double[] eotProbs, int turnSeed, V63Turn turn = null)
        {
            turn ??= CreateV63Turn(game, root);
            return WithV63Hooks(() => endpoints.Select((ep, i) =>
            {
                double raw = EvaluateV63MinimaxEndpoint(ep, turnSeed, turn);
                return search.ReplyBlend >= 1.0 ? raw
                    : (1.0 - search.ReplyBlend) * eotProbs[i] + search.ReplyBlend * IsMctsPlanner.ScoreToWinProb(raw);
            }).ToArray());
        }

        private double EvaluateV63MinimaxEndpoint(AutoEndpoint ep, int turnSeed, V63Turn turn) =>
            EvaluateV63MinimaxScores(ep, turnSeed, turn, Math.Max(0, search.ReplyNodes), Math.Max(1, search.ReplyWorlds)).BlendedScore;

        private (double BlendedScore, double RawReplyScore) EvaluateV63MinimaxScores(
            AutoEndpoint ep, int turnSeed, V63Turn turn, int replyNodes, int replyWorlds)
        {
            if (ep.State.IsTerminal) return Both(V7TerminalScore(ep.State, 1_000_000));
            var preEnd = ep.BeforeEnd ?? ep.State;
            if (preEnd.CurrentPlayerId != actor) return Both(preEnd.Evaluate(turn.Evaluator));

            ReplyJob reply;
            try
            {
                reply = ReplyModel.Job(preEnd, v63Pilot.Profile, turnSeed, turn.Evaluator, turn.Played,
                    replyNodes: replyNodes, samples: replyWorlds);
                while (!reply.IsDone) reply.StepNode();
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                if (error is SimulationFailureException fault) preEnd.ReportFault(fault);
                return Both(preEnd.Evaluate(turn.Evaluator));
            }

            double raw = reply.Value;
            if (!double.IsFinite(raw)) raw = preEnd.Evaluate(turn.Evaluator);
            if (reply.Survival is double survival) return Both(raw - (1.0 - survival) * 400.0);
            if (Math.Abs(raw) >= 999000) return Both(raw);
            double blended = 100.0 * ScoreV63Finalist(preEnd, turn, raw);
            return (double.IsFinite(blended) ? blended : raw, raw);

            static (double, double) Both(double score) => (score, score);
        }

        private double V63ReplyQ(double score) => search.ReplyBlend < 1.0 ? ProbToLogit(score)
            : Math.Abs(score) >= 999000 ? score : score / 100.0;

        private static string V63EotKey(FairBotState state, FairBotState beforeEnd) =>
            beforeEnd == null ? V7EotKey(state) : V7EotKey(state) + "|pre:" + V7EotKey(beforeEnd);

        // At a pass the reference encoder can still read borrowed hand
        // conditions in the pre-pass world. Keep that world for those cards.
        private static bool NeedsHandSnapshot(Controller player)
        {
            var hand = player.HandZone;
            for (int i = 0; i < hand.Count; ++i)
                if (hand.ReadSlot(i) is { Card: { } card } and not Unknown && PoweredUp.HasCondition(card)) return true;
            return false;
        }

        private (float ValueLogit, float[] PolicyLogits)[] EvaluateGumbelSteps(
            List<(SearchLane Lane, PlayerTask[] Tasks)> decisions, bool cacheNodes,
            List<(SearchLane Lane, PlayerTask[] Tasks)> pendingScratch)
        {
            bool transient = cacheNodes && model is AutoStoneGpuClient;
            var pending = decisions;
            if (cacheNodes)
            {
                pending = pendingScratch;
                pending.Clear();
                int trieHits = 0;
                foreach (var (lane, tasks) in decisions)
                {
                    var node = lane.Node;
                    if (node.StepEvaluation.HasValue) trieHits++;
                    // Input without an evaluation marks the first lane queued in this batch.
                    else if (node.Input == null)
                    {
                        node.Input = SampleSimulationPolicy(lane.State, lane.Log, tasks, transient: transient);
                        pending.Add((lane, tasks));
                    }
                }
                RolloutProfile.GameTiming.Current?.AddNnTrieHits(trieHits);
                RolloutProfile.GameTiming.Current?.AddNnBatchDedupHits(decisions.Count - pending.Count - trieHits);
            }
            if (pending.Count == 0) return [];
            var states = transient ? EvalBuffers<AutoState>.Rent(pending.Count) : new AutoState[pending.Count];
            var events = transient ? EvalBuffers<AutoEvent[]>.Rent(pending.Count) : new AutoEvent[pending.Count][];
            var actions = transient ? EvalBuffers<AutoAction[]>.Rent(pending.Count) : new AutoAction[pending.Count][];
            for (int i = 0; i < pending.Count; i++)
            {
                var (lane, tasks) = pending[i];
                var input = lane.Node is { } node ? node.Input ??= Sample() : Sample();
                states[i] = input.State;
                events[i] = input.Events;
                actions[i] = input.Actions;

                PolicyInput Sample() => SampleSimulationPolicy(lane.State, lane.Log, tasks);
            }
            try
            {
                var evaluations = model.EvaluateSteps(states, events, actions);
                if (cacheNodes)
                    for (int i = 0; i < pending.Count; i++)
                        pending[i].Lane.Node.StepEvaluation = evaluations[i];
                return evaluations;
            }
            finally
            {
                if (cacheNodes)
                {
                    foreach (var item in pending) item.Lane.Node.Input = null;
                    pending.Clear();
                }
                if (transient)
                {
                    for (int i = 0; i < states.Length; i++)
                    {
                        ReturnTransientState(states[i]);
                        EvalBuffers<AutoAction>.Return(actions[i]);
                    }
                    EvalBuffers<AutoState>.Return(states);
                    EvalBuffers<AutoEvent[]>.Return(events);
                    EvalBuffers<AutoAction[]>.Return(actions);
                }
            }
        }

        public AutoSearchResult ChooseGumbelSearch(Game game, PlayerTask[] legal, float rootValue, float[] rootLogits,
            bool lethalPlausible, bool recordPolicy, int requiredRoot = -1, Action<AutoTurnCandidate> collect = null,
            AutoState rootSample = null, bool capturePath = false, FairBotState proposalRoot = null)
        {
            search.RequireClockHead(model);
            bool useClock = search.UseClock;
            AutoClockEstimate? rootClock = null;
            var rootLog = trace.Log(actor);
            bool logSiblings = search.SiblingLog != "off" && search.RolloutK > 1 && legal.Length > 1
                && game.Step != Step.BEGIN_MULLIGAN && game.CurrentPlayer.PlayerId == actor
                && (search.SiblingLog == "all" || siblingSearchTurn != game.Turn);
            if (logSiblings) siblingSearchTurn = game.Turn;
            bool deltaEot = search.EotEval == "delta";
            int rootEventCursor = logSiblings ? rootLog.Count : 0;
            var rootEvents = deltaEot ? rootLog.Recent() : null;
            if ((logSiblings || deltaEot) && rootSample == null)
            {
                var ctrl = Seat(game, actor);
                var facts = trace.Facts(game, ctrl);
                var played = AutoPublicPlays(game, ctrl);
                rootSample = EncodeAutoState(game, ctrl, facts, played, trace.Temporal(game, ctrl, facts, played),
                    rootLog.TurnStep, out _);
            }
            int turnSeed = Salt(seed, actor, game.Turn);
            FairBotState.FairWorldTemplate template = null;
            // Labeling has already sampled a fair world. Its draws must agree with proposal replay.
            var root = proposalRoot ?? CreateRoot(turnSeed);
            using var evalCache = CacheTurnEvaluation(root);
            using var taskPool = FairBotState.FastPath ? SearchTaskPool.Rent() : null;
            var book = search.AnalyzeIntent && !string.IsNullOrEmpty(search.DeckPlans)
                ? TwoLayerPlanBook.Load(search.DeckPlans) : null;
            string deckLabel = search.AnalyzeIntent ? deck?.Label ?? trace.DeckLabel(actor) : null;
            var sit = !search.AnalyzeIntent ? null : search.BlunderGuards
                ? TryV7Simulation(() => AnalyzeTurnSituation(game, actor, book, deckLabel, blunderGuards: true,
                    disableDeckSetup: search.ClockDisableDeckSetup))
                : AnalyzeTurnSituation(game, actor, book, deckLabel, disableDeckSetup: search.ClockDisableDeckSetup);
            var deckPlan = book?.Plan(deckLabel);
            if (search.ClockDisableDeckSetup && deckPlan != null) deckPlan = deckPlan with { SetupCards = [] };
            bool boost = lethalPlausible && search.LethalK > search.RolloutK;
            bool danger = sit?.OppBoardLethalDanger == true;
            bool dangerBoost = search.AntiOptimism && !boost && danger && search.LethalK > search.RolloutK;
            boost |= dangerBoost;
            bool cautiousTurn = search.AntiOptimism && danger;
            string effectiveQAgg = EffectiveQAgg(search.QAgg, boost, cautiousTurn, search.AntiOptimism);
            bool world2max = effectiveQAgg == "world2max";
            var secondRoot = (world2max || effectiveQAgg == "world2cautious") && root?.CanExpand == true
                ? CreateRoot(Salt(seed, actor, game.Turn, 1)) : null;
            int worldCount = secondRoot?.CanExpand == true ? 2 : 1;
            bool planEval = search.PlanEval && deckPlan != null && sit != null;
            bool threatEval = search.ThreatEval && sit != null;
            bool blunderGuards = search.BlunderGuards && sit != null;
            bool rescue = requiredRoot < 0 && search.DefenseFallback && danger;
            bool explain = requiredRoot < 0 && sit != null && !string.IsNullOrEmpty(search.ExplainLog) && explainedTurn != game.Turn &&
                game.CurrentPlayer.PlayerId == actor && legal.Length > 1;
            Dictionary<string, LethalOutcome> boardLethalCache = null;
            if (threatEval || planEval || rescue || search.TrailingHp)
            {
                if (twoLayerBoardCacheTurn != game.Turn)
                {
                    twoLayerBoardCacheTurn = game.Turn;
                    twoLayerBoardCache = new(StringComparer.Ordinal);
                }
                boardLethalCache = twoLayerBoardCache;
            }
            bool hasSurvivor = false, hasWin = false;
            SearchLane rawBest = null;
            bool neuralEot = deltaEot || search.EotEval is "neural" or "neural_h";
            bool staticTeacher = logSiblings && search.SiblingTeacher is ("v63_static" or "all" or "all_minimax" or "all_neural_reply");
            bool deepTeacher = logSiblings && search.SiblingTeacher is ("v63_deep" or "all" or "all_minimax");
            bool minimaxTeacher = logSiblings && search.SiblingTeacher is ("v63_minimax" or "all_minimax");
            bool neuralReplyTeacher = logSiblings && search.SiblingTeacher is ("neural_reply" or "all_neural_reply");
            bool neuralDeltaReply = search.ReplyMode == "neural_delta";
            bool truncCrnReply = search.ReplyMode == "trunc_crn";
            bool batchedEvReply = search.UseBatchedEvReply;
            var v63Turn = (!neuralEot || staticTeacher || deepTeacher || minimaxTeacher) && root?.CanExpand == true
                ? CreateV63Turn(game, root, deepTeacher || minimaxTeacher) : null;
            float effectiveRootValue = neuralEot || v63Turn == null ? rootValue : ScoreV63StaticLeaf(root, beforeEnd: root, v63Turn);
            var qStats = new AutoQAggregation(effectiveQAgg, legal.Length, worldCount, effectiveRootValue);
            var visits = qStats.Visits;
            Dictionary<int, double> replyAdjustedScores = null;
            Dictionary<int, double> evAdjustedScores = null;
            double? chosenEv = null;
            bool blendedReply = false;
            int[] replyTopRoots = null;
            var collected = collect == null ? null : new Dictionary<string, SearchLane>(StringComparer.Ordinal);
            var siblingLanes = logSiblings ? new Dictionary<string, (SearchLane Lane, double Score)>(StringComparer.Ordinal) : null;
            var bestLanes = new SearchLane[legal.Length];
            var observer = ObserveGumbel;
            var allRollouts = observer != null && ShouldObserveGumbelTurn?.Invoke(game.Turn) != false
                ? new List<(SearchLane Lane, double Score)>() : null;
            BotAction[] moves = null;
            int[] initialActive = null;
            int totalK = dangerBoost ? Math.Min(search.LethalK, 32) : boost ? search.LethalK : search.RolloutK;
            if (root == null || !root.CanExpand) return Finish(-1);

            double simTemp = boost ? Math.Max(search.RolloutTemp, 0.9) : search.RolloutTemp;
            int choiceCoverMax = Math.Min(search.ChoiceCoverMax, 32);
            if (boost) LethalBoostHits++;
            double gumbelScale = EffectiveGumbelScale;
            moves = Array.ConvertAll(legal, BotAction.From);
            var prior = Enumerable.Range(0, legal.Length).Select(i => AutoLogProb(rootLogits, i, 1)).ToArray();
            if (gumbelScale > 0)
                for (int i = 0; i < prior.Length; i++)
                    prior[i] -= gumbelScale * Math.Log(-Math.Log(Math.Clamp(random.NextDouble(), 1e-12, 1 - 1e-12)));
            int m = Math.Min(legal.Length, Math.Min(totalK, boost ? Math.Max(search.GumbelM, 12) : search.GumbelM));
            if (cautiousTurn)
                m = CautiousRootCount(legal.Length, search.GumbelM, totalK, boost);
            int[] active;
            if (requiredRoot >= 0) active = [requiredRoot];
            else if (legal.Length > m && (search.RootDedupePos || search.IntentSearch || search.TrailingHp))
            {
                var ranked = Enumerable.Range(0, legal.Length).OrderByDescending(i => prior[i]).ToArray();
                active = search.RootDedupePos ? TwoLayerRoots(moves, ranked, m) : ranked[..m];
                if (search.IntentSearch || search.TrailingHp)
                    ProtectTwoLayerRoots(legal, moves, ranked, active, search.IntentSearch ? sit : null, deckPlan, search.TrailingHp);
            }
            else active = Enumerable.Range(0, legal.Length).OrderByDescending(i => prior[i]).Take(m).ToArray();
            if (allRollouts != null) initialActive = active;
            int phases = Math.Max(1, (int)Math.Ceiling(Math.Log2(active.Length)));
            var eotCache = new Dictionary<AutoEndpointKey, (float Score, float? VLogit, AutoClockEstimate? Clock)>();
            bool runReply = CanRunReply(game, legal, rootValue);
            bool rerankEv = requiredRoot < 0 && (!runReply || batchedEvReply) && EvRerankRequested(gumbelScale, recordPolicy);
            var evCompleted = rerankEv ? new List<SearchLane>() : null;
            bool v63Reply = search.ReplyMode == "v63_minimax";
            var replyRoot = neuralReplyTeacher || (runReply && !v63Reply)
                ? trace.Log(3 - actor).CloneForSampledReply(rootLog) : null;
            bool cachePlan = search.PlanReuse && !ActivePolicyRecording(recordPolicy);
            bool keepBeforeEnd = deltaEot || search.EotEval != "neural" || search.TrailingHp || planEval ||
                blunderGuards || runReply || logSiblings || explain || search.EndTurnCompletion ||
                (!search.PassiveCapture && (collected != null || allRollouts != null));
            var trie = blunderGuards ? null : new[]
            {
                new GumbelTrieNode(root, rootLog, replyRoot, -1),
                new GumbelTrieNode(secondRoot, rootLog, replyRoot, -1)
            };
            int currentPhase = -1;
            int budgetLeft = totalK;
            Span<int> rolloutNumbers = stackalloc int[2];
            var rootActiveSnapshot = string.IsNullOrEmpty(search.EvDiagLog) ? null : active;
            var running = new List<SearchLane>();
            var nextLanes = new List<SearchLane>();
            var phaseCompleted = new List<SearchLane>();
            var decisions = new List<(SearchLane Lane, PlayerTask[] Tasks)>();
            var toEvaluate = search.NnDedup && trie != null ? new List<(SearchLane, PlayerTask[])>() : null;
            for (int phase = 0; phase < phases && budgetLeft > 0; phase++)
            {
                currentPhase = phase;
                bool spendRemaining = phase == phases - 1 || active.Length == 1;
                int perAction = spendRemaining ? budgetLeft / active.Length
                    : Math.Min(budgetLeft / active.Length, Math.Max(1, totalK / (phases * active.Length)));
                if (cautiousTurn && phase == 0 && budgetLeft / active.Length >= 2)
                    perAction = Math.Max(2, perAction);
                int extra = spendRemaining || perAction == 0 ? budgetLeft % active.Length : 0;
                running.Clear();
                var completed = phaseCompleted;
                completed.Clear();
                for (int i = 0; i < active.Length; i++)
                {
                    int action = active[i];
                    int count = perAction + (i < extra ? 1 : 0);
                    budgetLeft -= count;
                    // Root wins can be recorded during spawning, so snapshot the visit counts first.
                    int previousVisits = visits[action];
                    for (int w = 0; w < worldCount; w++) rolloutNumbers[w] = qStats.WorldVisits(action, w);
                    for (int k = 0; k < count; k++)
                    {
                        int w = (previousVisits + k) % worldCount;
                        var lane = new SearchLane(action, w, rolloutNumbers[w]++, w == 0 ? root : secondRoot,
                            trie == null ? rootLog.Clone() : rootLog, trie == null ? replyRoot?.Clone() : replyRoot);
                        lane.Node = trie?[w];
                        if (Advance(lane, legal[action], moves[action], 0, running, completed)) return Win(lane);
                    }
                }

                for (int step = 1; step < 16 && running.Count > 0; step++)
                {
                    var next = nextLanes;
                    next.Clear();
                    decisions.Clear();
                    foreach (var lane in running)
                        if (lane.Node != null) lane.Node.RemainingLanes++;
                    foreach (var lane in running)
                    {
                        var tasks = lane.Node is { } node ? node.Tasks ??= AutoSearchTasks(lane.State, taskPool) : AutoSearchTasks(lane.State, taskPool);
                        fastPathAudit?.Legal(tasks);
                        if (tasks.Length == 0)
                        {
                            if (lane.Node != null) lane.Node.RemainingLanes--;
                            completed.Add(lane);
                        }
                        else if (tasks.Length > 1) decisions.Add((lane, tasks));
                        else if (Advance(lane, tasks[0], BotAction.From(tasks[0]), step, next, completed)) return Win(lane);
                    }
                    if (decisions.Count > 0)
                    {
                        bool cacheNodes = search.NnDedup && trie != null;
                        var evaluations = EvaluateGumbelSteps(decisions, cacheNodes, toEvaluate);

                        // Only raw logits are shared. Preserve lane order for coverage, RNG and Advance.
                        for (int i = 0; i < decisions.Count; i++)
                        {
                            var (lane, tasks) = decisions[i];
                            var logits = cacheNodes ? lane.Node.StepEvaluation.Value.PolicyLogits : evaluations[i].PolicyLogits;
                            if ((search.IntentSearch || search.TrailingHp) && lane.RolloutNumber > 0)
                                logits = TwoLayerRolloutLogits(logits, tasks, search.IntentSearch ? sit : null,
                                    lane.RolloutNumber, search.TrailingHp);
                            int choiceIndex = -1;
                            if (choiceCoverMax > 0 && lane.Node is { } node && lane.State.HasPendingChoice &&
                                tasks.Length > 1 && tasks.Length <= choiceCoverMax && tasks[0].PlayerTaskType == PlayerTaskType.CHOOSE)
                            {
                                for (int j = 0; j < tasks.Length; j++)
                                {
                                    if ((node.ChoiceCoverageMask & (1u << j)) == 0 &&
                                        (choiceIndex < 0 || logits[j] > logits[choiceIndex]))
                                        choiceIndex = j;
                                }
                                if (choiceIndex >= 0) node.ChoiceCoverageMask |= 1u << choiceIndex;
                            }
                            if (choiceIndex < 0) choiceIndex = V7Select(logits, lane.RolloutNumber == 0 ? 0 : simTemp, random);
                            var task = tasks[choiceIndex];
                            if (Advance(lane, task, BotAction.From(task), step, next, completed)) return Win(lane);
                        }
                    }
                    nextLanes = running;
                    running = next;
                }

                if (search.TrailingHp) AddTrailingHeroPowerSiblings(completed);
                var keys = completed.Select(lane =>
                {
                    if (lane.State.IsTerminal) return null;
                    return lane.OriginalLane == null ? EndpointKey(lane) : TryV7Simulation(() => EndpointKey(lane));
                }).ToArray();
                var uncached = new Dictionary<AutoEndpointKey, SearchLane>(completed.Count);
                for (int i = 0; i < completed.Count; i++)
                    if (keys[i] is { } key && !eotCache.ContainsKey(key))
                        uncached.TryAdd(key, completed[i]);
                if (!neuralEot)
                {
                    foreach (var (key, lane) in uncached)
                    {
                        try { eotCache.Add(key, (ScoreV63StaticLeaf(lane.State, lane.BeforeEnd, v63Turn), null, null)); }
                        catch (Exception error) when (lane.OriginalLane != null && error is not OutOfMemoryException) { }
                    }
                }
                else if (uncached.Count > 0)
                {
                    var batch = uncached.ToArray();
                    bool transient = !logSiblings && search.NnDedup && model is AutoStoneGpuClient;
                    var samples = transient ? EvalBuffers<AutoState>.Rent(batch.Length) : new AutoState[batch.Length];
                    var histories = transient ? EvalBuffers<AutoEvent[]>.Rent(batch.Length) : new AutoEvent[batch.Length][];
                    int count = 0;
                    foreach (var item in batch)
                    {
                        var lane = item.Value;
                        try
                        {
                            samples[count] = SimulationSample(lane.State, lane.Log, out _, needPointers: false, transient: transient);
                            histories[count] = deltaEot ? lane.Log.Recent() : lane.Log.ForInference(model);
                            batch[count++] = item;
                        }
                        catch (Exception error) when (lane.OriginalLane != null && error is not OutOfMemoryException) { }
                    }
                    if (count != batch.Length)
                    {
                        Array.Resize(ref samples, count);
                        Array.Resize(ref histories, count);
                    }
                    if (count > 0)
                    {
                        var (adv, values, clocks) = EvaluateNeuralEndpoints(samples, histories);
                        for (int i = 0; i < count; i++)
                        {
                            var (key, lane) = batch[i];
                            try
                            {
                                if (logSiblings) lane.EotSample = samples[i];
                                float score = deltaEot ? AutoDeltaScore(adv[i], values[i], search.DeltaVBeta)
                                    : search.EotEval == "neural_h" ? NeuralHScore(lane.State, lane.BeforeEnd, values[i]) : values[i];
                                eotCache.Add(key, (score, values[i], clocks?[i]));
                            }
                            catch (Exception error) when (lane.OriginalLane != null && error is not OutOfMemoryException) { }
                        }
                    }
                    if (transient)
                    {
                        foreach (var sample in samples) ReturnTransientState(sample);
                        EvalBuffers<AutoState>.Return(samples);
                        EvalBuffers<AutoEvent[]>.Return(histories);
                    }
                }
                SearchLane verifiedSibling = null;
                for (int i = 0; i < completed.Count; i++)
                {
                    var lane = completed[i];
                    try
                    {
                        if (keys[i] is { } key && eotCache.TryGetValue(key, out var evaluated))
                        {
                            lane.EvaluatedVLogit = evaluated.VLogit;
                            lane.Clock = evaluated.Clock;
                            Record(lane, evaluated.Score);
                        }
                        else if (lane.State.IsTerminal) Record(lane, V7TerminalScore(lane.State, 1_000_000));
                        if (lane.VerifiedSiblingWin) verifiedSibling ??= lane;
                    }
                    catch (Exception error) when (lane.OriginalLane != null && error is not OutOfMemoryException)
                    {
                        // A failed synthetic endpoint contributes neither a visit nor a score.
                    }
                }
                if (verifiedSibling != null)
                    return FinishWin(verifiedSibling);

                if (active.Length > 1 && phase < phases - 1)
                {
                    int maxVisits = visits.Max();
                    active = active.OrderByDescending(i => Rank(i, maxVisits)).Take((active.Length + 1) / 2).ToArray();
                }
            }

            bool tryRescue = rescue && !hasSurvivor && !hasWin;
            // Rescue scoring can change the Q-ranked winner or its recorded path.
            var evBaseline = rerankEv && tryRescue
                ? RankByQ(Enumerable.Range(0, legal.Length).Where(qStats.IsScored)).Select(i => bestLanes[i]).FirstOrDefault()
                : null;
            var rescueLane = tryRescue ? TryRescue() : null;
            if (rescueLane != null && !active.Contains(rescueLane.RootIndex))
                active = [.. active, rescueLane.RootIndex];

            int[] scored = Enumerable.Range(0, legal.Length).Where(qStats.IsScored).ToArray();
            if (scored.Length == 0) return Finish(-1);
            int chosen;
            if (runReply && !(batchedEvReply && rerankEv))
            {
                var ranked = RankByQ(scored);
                if (!neuralDeltaReply && scored.Any(i => qStats.AggScore(i) >= 1e5))
                    chosen = ranked.First();
                else if ((v63Reply || truncCrnReply || batchedEvReply) && Math.Min(scored.Length, search.ReplyTop) == 1)
                    chosen = ranked.First();
                else
                {
                    var top = ranked.Take(search.ReplyTop).ToArray();
                    if ((truncCrnReply || batchedEvReply) && search.TruncMargin > 0 && top.Length >= 2 &&
                        qStats.AggProb(top[0]) - qStats.AggProb(top[1]) > search.TruncMargin)
                        chosen = top[0];
                    else
                    {
                        var endpoints = top.Select(i =>
                        {
                            var lane = bestLanes[i];
                            return new AutoEndpoint(lane.State, lane.Log, i, lane.BeforeEnd, lane.ReplyLog);
                        }).ToArray();
                        bool beam = search.ReplyMode == "beam";
                        var replyScores = neuralDeltaReply
                            ? EvaluateNeuralReplyDeltas(endpoints, top.Select(qStats.AggScore).ToArray(),
                                top.Select(i => bestLanes[i].EvaluatedVLogit).ToArray(), turnSeed,
                                search.ReplyNodes, search.ReplyWorlds, search.ReplyBlend, search.ReplyBeta).FinalScores
                            : truncCrnReply
                            ? EvaluateTruncatedCrnReplies(endpoints, top.Select(qStats.AggProb).ToArray(), turnSeed, game.Turn)
                            : batchedEvReply
                            ? EvaluateBatchedEvReplyCrn(endpoints, top.Select(qStats.AggProb).ToArray(), turnSeed, game.Turn)
                                .Select(ProbToLogit).ToArray()
                            : v63Reply
                            ? EvaluateV63MinimaxReplies(game, root, endpoints, top.Select(qStats.AggProb).ToArray(), turnSeed, v63Turn)
                            : beam
                            ? EvaluateBeamReplies(endpoints, top.Select(qStats.AggProb).ToArray(), turnSeed)
                            : endpoints.Select(ep => ReplyScore(ep, qStats.AggScore(ep.FirstAction), turnSeed)).ToArray();
                        // MaxBy keeps the first tie, which is already ranked by search score and root logit.
                        int bestIdx = Enumerable.Range(0, top.Length).MaxBy(i => replyScores[i]);
                        chosen = top[bestIdx];
                        if (search.ReplyUpdateQ)
                        {
                            replyAdjustedScores = new Dictionary<int, double>(top.Length);
                            for (int i = 0; i < top.Length; i++)
                                replyAdjustedScores[top[i]] = v63Reply ? V63ReplyQ(replyScores[i])
                                    : beam ? ProbToLogit(replyScores[i]) : replyScores[i];
                        }
                    }
                }
            }
            else if (gumbelScale == 0)
                chosen = RankByQ(scored).First();
            else
            {
                // A trailing power can score outside the rollout pool. Include it in the final rank and its Q normalization.
                if (search.TrailingHp)
                {
                    var syntheticOnly = scored.Where(i => visits[i] == 0 && !active.Contains(i)).ToArray();
                    if (syntheticOnly.Length > 0) active = [.. active, .. syntheticOnly];
                }
                int maxVisits = visits.Max();
                chosen = active.Where(qStats.IsScored).DefaultIfEmpty(scored.MaxBy(i => Rank(i, maxVisits)))
                    .MaxBy(i => Rank(i, maxVisits));
            }
            if (evCompleted is { Count: > 0 })
                chosen = RerankEv(evBaseline ?? bestLanes[chosen]);
            else if (rescueLane != null && !bestLanes[chosen].SurvivesBoard)
            {
                chosen = rescueLane.RootIndex;
                bestLanes[chosen] = rescueLane;
            }
            if (search.EndTurnCompletion && chosen >= 0 && bestLanes[chosen] is { } winnerLane)
            {
                (SearchLane Lane, int RootIndex)? completed = null;
                try { completed = CompleteEndTurn(winnerLane, chosen, strictOnly: blendedReply); }
                catch (Exception error) when (error is not OutOfMemoryException)
                {
                    // Completion is optional; retain the already valid winner on a failed simulation.
                }
                if (completed != null)
                {
                    chosen = completed.Value.RootIndex;
                    bestLanes[chosen] = completed.Value.Lane;
                }
            }
            SavePlan(bestLanes[chosen]);
            return Finish(chosen);

            (SearchLane Lane, int RootIndex)? CompleteEndTurn(SearchLane winnerLane, int oldChosen, bool strictOnly)
            {
                if (winnerLane.State.IsTerminal || winnerLane.Path.Count == 0 ||
                    winnerLane.Path[^1].Type != PlayerTaskType.END_TURN || winnerLane.BeforeEnd == null ||
                    winnerLane.PreEndLog == null) return null;
                bool realRootHasEnemySecrets = game.CurrentPlayer.Opponent.SecretZone.Count > 0;
                int prefixLength = winnerLane.Path.Count - 1;
                double origEndProb = strictOnly && chosenEv.HasValue ? chosenEv.Value
                    : winnerLane.EvProbability > 0 && double.IsFinite(winnerLane.EvProbability)
                    ? winnerLane.EvProbability : ScoreToProb(qStats.AggScore(oldChosen));
                if (!double.IsFinite(origEndProb)) origEndProb = ScoreToProb(rootValue);
                var prefix = winnerLane.Path.Take(prefixLength).ToArray();
                int worldCount = Math.Max(1, Math.Min(search.EvWorlds > 0 ? search.EvWorlds : 4, 8));
                var worlds = new (FairBotState State, AutoEventLog Log)[worldCount];
                var rootWorld = CreateRoot(turnSeed);
                var rootWorldLog = rootLog.Clone();
                if (ReplayPrefix(ref rootWorld, rootWorldLog, prefix)) worlds[0] = (rootWorld, rootWorldLog);
                else worlds[0] = (winnerLane.BeforeEnd, winnerLane.PreEndLog.Clone());
                for (int w = 1; w < worldCount; w++)
                {
                    var state = CreateRoot(Salt(seed, actor, game.Turn, w));
                    var log = rootLog.Clone();
                    if (!ReplayPrefix(ref state, log, prefix))
                    {
                        worldCount = 1;
                        Array.Resize(ref worlds, 1);
                        break;
                    }
                    worlds[w] = (state, log);
                }

                var forced = new List<BotAction>();
                bool terminalWin = false;
                for (int step = 0; step < 8; step++)
                {
                    var action = StrictAction(worlds, out _);
                    if (action != null)
                    {
                        if (!ApplyAll(worlds, action, out worlds)) break;
                        forced.Add(action);
                    }
                    else if (StrictHeroPowerAttack(worlds, out var power, out var attack, out var attacked))
                    {
                        worlds = attacked;
                        forced.Add(power);
                        forced.Add(attack);
                    }
                    else break;
                    if (worlds[0].State.IsTerminal)
                    {
                        terminalWin = worlds.All(world => world.State.OwnPlayState == PlayState.WON);
                        break;
                    }
                }

                if (strictOnly && forced.Count == 0) return null;
                var baselineWorlds = FinishAll(worlds);
                if (baselineWorlds == null) return null;
                // One-ply EV cannot replace the reply blend, even for the forced endpoint.
                double baselineProb = strictOnly ? origEndProb : double.NaN;
                var chosenActions = forced.ToArray();
                var chosenWorlds = baselineWorlds;
                double completedProb = baselineProb;
                bool addedByV = false;
                if (!strictOnly && !terminalWin)
                {
                    var candidates = V7SearchTasks(worlds[0].State)
                        .Where(task => task.PlayerTaskType != PlayerTaskType.END_TURN)
                        .GroupBy(BotAction.From).Select(group => group.First())
                        .OrderBy(task => task.PlayerTaskType switch
                        {
                            PlayerTaskType.HERO_ATTACK => 0,
                            PlayerTaskType.MINION_ATTACK => 1,
                            PlayerTaskType.HERO_POWER => 2,
                            _ => 3
                        }).ThenBy(task => BotAction.From(task).ToString(), StringComparer.Ordinal)
                        .Take(12).ToArray();
                    var endpoints = new List<(BotAction[] Actions, (FairBotState State, AutoEventLog Log)[] Worlds)>();
                    foreach (var task in candidates)
                    {
                        var trial = CloneWorlds(worlds);
                        var move = BotAction.From(task);
                        if (!ApplyAll(trial, move, out trial) || trial.Any(world => world.State.FingerprintGame.CurrentPlayer.PlayerId != actor ||
                            Seat(world.State.FingerprintGame, actor).Choice != null)) continue;
                        var followUps = new List<BotAction>();
                        for (int step = 0; step < 8; step++)
                        {
                            var follow = StrictAction(trial, out _);
                            if (follow == null || !ApplyAll(trial, follow, out trial)) break;
                            followUps.Add(follow);
                        }
                        var finished = FinishAll(trial);
                        if (finished != null) endpoints.Add((followUps.Prepend(move).ToArray(), finished));
                    }
                    if (endpoints.Count > 0)
                    {
                        var scores = EvaluateEndpoints([ (Array.Empty<BotAction>(), baselineWorlds), .. endpoints ]);
                        baselineProb = scores[0];
                        int best = Enumerable.Range(1, endpoints.Count).MaxBy(i => scores[i]);
                        if (scores[best] > baselineProb + 1e-6)
                        {
                            completedProb = scores[best];
                            chosenActions = [.. forced, .. endpoints[best - 1].Actions];
                            chosenWorlds = endpoints[best - 1].Worlds;
                            addedByV = true;
                        }
                    }
                    else baselineProb = EvaluateEndpoints([(Array.Empty<BotAction>(), baselineWorlds)])[0];
                }
                else if (!strictOnly) baselineProb = EvaluateEndpoints([(Array.Empty<BotAction>(), baselineWorlds)])[0];
                if (!double.IsFinite(baselineProb)) baselineProb = origEndProb;
                if (!double.IsFinite(completedProb)) completedProb = baselineProb;
                if (forced.Count == 0 && !addedByV) return null;

                int newRoot = prefixLength == 0 && chosenActions.Length > 0 ? Array.IndexOf(moves, chosenActions[0]) : -1;
                int laneRoot = newRoot >= 0 && (requiredRoot < 0 || requiredRoot == newRoot) ? newRoot : oldChosen;
                var lane = new SearchLane(laneRoot >= 0 ? laneRoot : oldChosen, winnerLane.WorldIndex, winnerLane.RolloutNumber,
                    chosenWorlds[0].State, chosenWorlds[0].Log, winnerLane.PreEndReplyLog?.Clone());
                lane.Path.AddRange(prefix);
                lane.Path.AddRange(chosenActions);
                if (!chosenWorlds[0].State.IsTerminal)
                    lane.Path.Add(BotAction.From(EndTurnTask.Any(Seat(chosenWorlds[0].State.FingerprintGame, actor))));
                lane.State = chosenWorlds[0].State;
                lane.BeforeEnd = worlds[0].State;
                lane.PreEndLog = worlds[0].Log;
                if (cachePlan)
                {
                    var replayState = prefixLength == 0 ? root : winnerLane.BeforeEnd;
                    lane.Keys.AddRange(winnerLane.Keys.Take(prefixLength));
                    foreach (var action in chosenActions)
                    {
                        var task = V7SearchTasks(replayState).FirstOrDefault(candidate => BotAction.From(candidate).Equals(action));
                        if (task == null) break;
                        replayState = action.Type == PlayerTaskType.END_TURN ? replayState.ForReplyEndTurn() : replayState.ApplyLegal(action);
                        lane.Keys.Add(new PlanCheckpoint(replayState.FingerprintGame));
                    }
                }
                if (prefixLength == 0)
                {
                    newRoot = Array.IndexOf(moves, chosenActions[0]);
                    if (newRoot >= 0 && (requiredRoot < 0 || requiredRoot == newRoot))
                    {
                        if (cachePlan && lane.Path.Count > 1 && lane.Keys.Count < lane.Path.Count - 1)
                            lane.Keys.Clear();
                        chosen = newRoot;
                        visits[newRoot] = Math.Max(visits[newRoot], 1);
                        evAdjustedScores ??= new Dictionary<int, double>();
                        evAdjustedScores[oldChosen] = ProbToLogit(origEndProb);
                        double score = forced.Count > 0 || terminalWin
                            ? terminalWin ? 1_000_000 : ProbToLogit(Math.Min(0.9999, Math.Max(completedProb, origEndProb + 0.02)))
                            : ProbToLogit(completedProb);
                        evAdjustedScores[newRoot] = score;
                        chosenEv = ScoreToProb(score);
                        qStats.Record(newRoot, 0, score, countVisit: false);
                        return (lane, newRoot);
                    }
                }
                else if (completedProb > baselineProb + 1e-6)
                {
                    evAdjustedScores ??= new Dictionary<int, double>();
                    evAdjustedScores[oldChosen] = ProbToLogit(completedProb);
                    chosenEv = completedProb;
                }
                return (lane, oldChosen);

                bool ReplayPrefix(ref FairBotState state, AutoEventLog log, IReadOnlyList<BotAction> actions)
                {
                    foreach (var action in actions)
                    {
                        var task = V7SearchTasks(state).FirstOrDefault(candidate => BotAction.From(candidate).Equals(action));
                        if (task == null) return false;
                        var before = state.FingerprintGame;
                        var eventData = log.Before(before, task);
                        state = state.ApplyLegal(action);
                        log.After(state.FingerprintGame, eventData);
                    }
                    return true;
                }

                (FairBotState State, AutoEventLog Log)[] CloneWorlds((FairBotState State, AutoEventLog Log)[] source) =>
                    source.Select(world => (world.State, world.Log.Clone())).ToArray();

                bool ApplyAll((FairBotState State, AutoEventLog Log)[] source, BotAction move,
                    out (FairBotState State, AutoEventLog Log)[] result)
                {
                    var next = new (FairBotState State, AutoEventLog Log)[source.Length];
                    for (int i = 0; i < source.Length; i++)
                    {
                        var task = V7SearchTasks(source[i].State).FirstOrDefault(candidate => BotAction.From(candidate).Equals(move));
                        if (task == null) { result = source; return false; }
                        try
                        {
                            var before = source[i].State.FingerprintGame;
                            var log = source[i].Log.Clone();
                            var eventData = log.Before(before, task);
                            var state = source[i].State.ApplyLegal(move);
                            log.After(state.FingerprintGame, eventData);
                            next[i] = (state, log);
                        }
                        catch (Exception error) when (error is not OutOfMemoryException) { result = source; return false; }
                    }
                    result = next;
                    return true;
                }

                bool StrictHeroPowerAttack((FairBotState State, AutoEventLog Log)[] source,
                    out BotAction hpMove, out BotAction atkMove, out (FairBotState State, AutoEventLog Log)[] result)
                {
                    hpMove = atkMove = null;
                    result = source;
                    if (realRootHasEnemySecrets || source.Any(w =>
                        w.State.FingerprintGame.CurrentPlayer?.Opponent?.SecretZone.Count != 0)) return false;

                    var indices = Enumerable.Range(0, source.Length);
                    foreach (var power in V7SearchTasks(source[0].State).Where(t => t.PlayerTaskType == PlayerTaskType.HERO_POWER))
                    {
                        var hp = BotAction.From(power);
                        if (!ApplyAll(source, hp, out var powered) || !indices.All(i =>
                            !powered[i].State.IsTerminal && powered[i].State.CurrentPlayerId == actor &&
                            powered[i].State.FingerprintGame.CurrentPlayer.Choice == null &&
                            powered[i].State.FingerprintGame.CurrentPlayer.Hero.AttackDamage >
                                source[i].State.FingerprintGame.CurrentPlayer.Hero.AttackDamage)) continue;

                        var face = powered[0].State.FingerprintGame.CurrentPlayer.Opponent.Hero;
                        foreach (var swing in V7SearchTasks(powered[0].State).Where(t =>
                            t.PlayerTaskType == PlayerTaskType.HERO_ATTACK && t.Target == face))
                        {
                            var attack = BotAction.From(swing);
                            if (!ApplyAll(powered, attack, out var attacked) || !indices.All(i =>
                                IsStrictlyDominatingHeroPowerAttack(source[i].State.FingerprintGame,
                                    attacked[i].State.FingerprintGame, actor, realRootHasEnemySecrets, out int dealt) && dealt > 0))
                                continue;
                            // Commit the validated simulations, including both event log entries.
                            hpMove = hp;
                            atkMove = attack;
                            result = attacked;
                            return true;
                        }
                    }
                    return false;
                }

                BotAction StrictAction((FairBotState State, AutoEventLog Log)[] source, out int damage)
                {
                    damage = 0;
                    var tasks = V7SearchTasks(source[0].State).Where(task => task.PlayerTaskType != PlayerTaskType.END_TURN)
                        .GroupBy(BotAction.From).Select(group => group.First());
                    BotAction best = null;
                    double bestDamage = double.NegativeInfinity;
                    foreach (var task in tasks)
                    {
                        var move = BotAction.From(task);
                        int total = 0;
                        bool valid = true;
                        foreach (var world in source)
                        {
                            var worldTask = V7SearchTasks(world.State).FirstOrDefault(candidate => BotAction.From(candidate).Equals(move));
                            if (worldTask == null) { valid = false; break; }
                            FairBotState after;
                            try { after = world.State.ApplyLegal(move); }
                            catch (Exception error) when (error is not OutOfMemoryException) { valid = false; break; }
                            if (!StrictDamage(world.State.FingerprintGame, after.FingerprintGame, actor,
                                task.PlayerTaskType, realRootHasEnemySecrets, false, out int dealt))
                            { valid = false; break; }
                            total += dealt;
                        }
                        if (!valid) continue;
                        double average = (double)total / source.Length;
                        int rank = move.Type switch
                        {
                            PlayerTaskType.HERO_ATTACK => 0,
                            PlayerTaskType.MINION_ATTACK => 1,
                            PlayerTaskType.HERO_POWER => 2,
                            _ => 3
                        };
                        if (average > bestDamage || average == bestDamage && (best == null || rank < best.Type switch
                        {
                            PlayerTaskType.HERO_ATTACK => 0,
                            PlayerTaskType.MINION_ATTACK => 1,
                            PlayerTaskType.HERO_POWER => 2,
                            _ => 3
                        }))
                        {
                            best = move;
                            bestDamage = average;
                            damage = total / source.Length;
                        }
                    }
                    return best;
                }

                (FairBotState State, AutoEventLog Log)[] FinishAll((FairBotState State, AutoEventLog Log)[] source)
                {
                    var result = new (FairBotState State, AutoEventLog Log)[source.Length];
                    for (int i = 0; i < source.Length; i++)
                    {
                        if (source[i].State.IsTerminal) { result[i] = source[i]; continue; }
                        var task = V7SearchTasks(source[i].State).FirstOrDefault(candidate => candidate.PlayerTaskType == PlayerTaskType.END_TURN);
                        if (task == null || source[i].State.FingerprintGame.CurrentPlayer.PlayerId != actor) return null;
                        var log = source[i].Log.Clone();
                        var eventData = log.Before(source[i].State.FingerprintGame, task);
                        var state = source[i].State.ForReplyEndTurn();
                        log.After(state.FingerprintGame, eventData);
                        result[i] = (state, log);
                    }
                    return result;
                }

                double[] EvaluateEndpoints((BotAction[] Actions, (FairBotState State, AutoEventLog Log)[] Worlds)[] endpoints)
                {
                    var samples = new List<AutoState>();
                    var histories = new List<AutoEvent[]>();
                    var terminal = new List<double>();
                    foreach (var endpoint in endpoints)
                        foreach (var world in endpoint.Worlds)
                        {
                            terminal.Add(world.State.IsTerminal ? world.State.OwnPlayState == PlayState.WON ? 1 : 0 : double.NaN);
                            if (!world.State.IsTerminal)
                            {
                                samples.Add(SimulationSample(world.State, world.Log, out _, needPointers: false));
                                histories.Add(world.Log.Recent());
                            }
                        }
                    var values = samples.Count == 0 ? Array.Empty<float>() : EvaluateNeuralEndpoints(samples.ToArray(), histories.ToArray()).Values;
                    var scores = new double[endpoints.Length];
                    int valueIndex = 0;
                    for (int i = 0; i < endpoints.Length; i++)
                    {
                        double total = 0;
                        foreach (var item in endpoints[i].Worlds)
                        {
                            if (item.State.IsTerminal) total += item.State.OwnPlayState == PlayState.WON ? 1 : 0;
                            else total += ScoreToProb(values[valueIndex++]);
                        }
                        scores[i] = total / endpoints[i].Worlds.Length;
                    }
                    return scores;
                }
            }

            IOrderedEnumerable<int> RankByQ(IEnumerable<int> scoredRoots) =>
                scoredRoots.OrderByDescending(qStats.AggScore).ThenByDescending(i => rootLogits[i]);

            int RerankEv(SearchLane baseline)
            {
                var groups = evCompleted.GroupBy(PathKey, StringComparer.Ordinal)
                    .ToDictionary(group => group.Key, group => Finalist(group), StringComparer.Ordinal);
                var ordered = groups.Values.OrderByDescending(line => line.Probabilities.Values.Average())
                    .ThenByDescending(line => qStats.AggScore(line.Representative.RootIndex))
                    .ThenByDescending(line => rootLogits[line.Representative.RootIndex]).ToList();
                var finalists = new List<EvFinalist>();
                int policyRoot = search.EvKeepPolicyTop ? Array.IndexOf(rootLogits, rootLogits.Max()) : -1;
                var policyLine = ordered.FirstOrDefault(line => line.Representative.RootIndex == policyRoot);
                if (policyLine != null) finalists.Add(policyLine);
                var counts = new int[legal.Length];
                if (policyLine != null) counts[policyRoot]++;
                foreach (var line in ordered)
                {
                    if (finalists.Count == search.EvRerankTop) break;
                    int r = line.Representative.RootIndex;
                    if (line == policyLine || search.EvMaxPerRoot > 0 && counts[r] >= search.EvMaxPerRoot) continue;
                    finalists.Add(line);
                    counts[r]++;
                }
                // A synthetic winning line can be absent from the original rollouts.
                var baselineLine = groups.GetValueOrDefault(PathKey(baseline)) ?? Finalist([baseline]);
                if (!finalists.Contains(baselineLine)) finalists.Add(baselineLine);

                int evalWorldOffset = search.EvFreshWorlds ? worldCount : 0;
                if (search.EvWorlds > (search.EvFreshWorlds ? 0 : 1) && finalists.Any(line => line.Random))
                {
                    var crnWorlds = new FairBotState[search.EvWorlds];
                    if (!search.EvFreshWorlds)
                    {
                        crnWorlds[0] = root;
                        crnWorlds[1] = secondRoot;
                    }
                    for (int w = search.EvFreshWorlds ? 0 : 1; w < crnWorlds.Length; w++)
                    {
                        if (crnWorlds[w] != null) continue;
                        int world = evalWorldOffset + w;
                        ObserveBeamWorld?.Invoke(world);
                        crnWorlds[w] = CreateRoot(Salt(seed, actor, game.Turn, world));
                    }

                    var replays = new List<(int World, BeamReplay Lane)>();
                    for (int world = 0; world < crnWorlds.Length; world++)
                    {
                        var sampled = crnWorlds[world];
                        if (sampled?.CanExpand != true) continue;
                        var worldRoot = new BeamReplayNode(new BeamPosition(sampled, rootLog)) { Retained = true };
                        for (int i = 0; i < finalists.Count; i++)
                        {
                            var line = finalists[i];
                            if (!line.Random || line.Probabilities.ContainsKey(evalWorldOffset + world)) continue;
                            replays.Add((evalWorldOffset + world, new BeamReplay(i, line.Representative.Path, worldRoot)));
                        }
                    }
                    ReplayBeamPaths(replays.Select(item => item.Lane).ToArray());
                    var valid = replays.Where(item => !item.Lane.Failed).ToArray();
                    var probabilities = EvaluateBeamEndpoints(valid.Select(item => item.Lane.Position).ToArray(),
                        new Dictionary<AutoEndpointKey, double>(), root, rootLog, ref rootSample,
                        binaryTerminal: true, fromSearchCache: i =>
                        {
                            int world = valid[i].World;
                            if (world >= worldCount) return null;
                            var position = valid[i].Lane.Position;
                            int keyWorld = worldCount > 1 ? world : -1;
                            var key = deltaEot ? new AutoEndpointKey(V63EotKey(position.State, position.BeforeEnd), keyWorld)
                                : FastV7EotKey(position.State, keyWorld, turnEvalCache?.EndpointCards);
                            return eotCache.TryGetValue(key, out var entry) ? ScoreToProb(entry.Score) : null;
                        });
                    for (int i = 0; i < valid.Length; i++)
                        finalists[valid[i].Lane.Finalist].Probabilities.Add(valid[i].World, probabilities[i]);
                }

                var evaluated = finalists.Select(line => (Lane: line.Representative, Probability: ExpectedProbability(line))).ToArray();
                var bestLaneByRoot = new Dictionary<int, SearchLane>();
                var bestProbByRoot = new Dictionary<int, double>();
                evAdjustedScores = new Dictionary<int, double>();
                foreach (var (lane, prob) in evaluated)
                {
                    int r = lane.RootIndex;
                    if (bestProbByRoot.TryGetValue(r, out var bestProb) && prob.CompareTo(bestProb) <= 0) continue;
                    bestLaneByRoot[r] = lane;
                    bestProbByRoot[r] = prob;
                    evAdjustedScores[r] = ProbToLogit(prob);
                }

                bool noisy = gumbelScale > 0;
                double maxRootLogit = rootActiveSnapshot != null || search.EvPriorLambda > 0 || TrackLastRerank
                    ? rootLogits.Max() : 0;

                if (!noisy && runReply && batchedEvReply && !bestProbByRoot.Values.Any(prob => prob >= 1 - 1e-9))
                {
                    var topRoots = RankEvRoots(combined: true).Take(search.ReplyTop).ToArray();
                    if (topRoots.Length >= 2 && (search.TruncMargin <= 0 ||
                        bestProbByRoot[topRoots[0]] - bestProbByRoot[topRoots[1]] <= search.TruncMargin))
                    {
                        var endpoints = topRoots.Select(r =>
                        {
                            var lane = bestLaneByRoot[r];
                            return new AutoEndpoint(lane.State, lane.Log, r, lane.BeforeEnd, lane.ReplyLog);
                        }).ToArray();
                        var blendedProbs = EvaluateBatchedEvReplyCrn(endpoints, topRoots.Select(r => bestProbByRoot[r]).ToArray(),
                            turnSeed, game.Turn);
                        for (int i = 0; i < topRoots.Length; i++)
                        {
                            int r = topRoots[i];
                            bestProbByRoot[r] = blendedProbs[i];
                            evAdjustedScores[r] = ProbToLogit(Math.Clamp(blendedProbs[i], 1e-6, 1 - 1e-6));
                        }
                        // Only the selected representative of each root was rolled out.
                        for (int i = 0; i < evaluated.Length; i++)
                        {
                            var lane = evaluated[i].Lane;
                            if (ReferenceEquals(lane, bestLaneByRoot[lane.RootIndex]))
                                evaluated[i].Probability = bestProbByRoot[lane.RootIndex];
                        }
                        replyTopRoots = topRoots;
                        blendedReply = true;
                    }
                }

                int winRoot;
                if (noisy)
                {
                    var evRoots = bestProbByRoot.Keys.ToArray();
                    if (search.EvPick == "softmax")
                    {
                        winRoot = PickSoftmaxEvRoot(evRoots, bestProbByRoot, rootLogits, search.EvPickTemp, random,
                            search.EvPriorLambda);
                    }
                    else
                    {
                        double scale = (search.GumbelCVisit + visits.Max()) * search.GumbelCScale;
                        bool minmax = search.QNorm == "minmax";
                        double qMin = minmax ? evRoots.Min(r => bestProbByRoot[r]) : 0;
                        double qMax = minmax ? evRoots.Max(r => bestProbByRoot[r]) : 0;
                        double EvRank(int r) => prior[r] + (minmax
                            ? scale * (bestProbByRoot[r] - qMin) / Math.Max(qMax - qMin, search.QNormEps)
                            : scale * bestProbByRoot[r]);
                        winRoot = evRoots.OrderByDescending(EvRank).ThenByDescending(r => bestProbByRoot[r])
                            .ThenByDescending(r => rootLogits[r]).First();
                    }
                    chosenEv = bestProbByRoot[winRoot];
                    bestLanes[winRoot] = bestLaneByRoot[winRoot];
                }
                else if (blendedReply)
                {
                    winRoot = RankEvRoots(combined: true, subset: replyTopRoots).First();
                    chosenEv = bestProbByRoot[winRoot];
                    bestLanes[winRoot] = bestLaneByRoot[winRoot];
                }
                else
                {
                    var ranked = search.EvPriorLambda > 0
                        ? evaluated.OrderByDescending(line => CombinedScore(line.Probability, line.Lane.RootIndex))
                            .ThenByDescending(line => line.Probability)
                        : evaluated.OrderByDescending(line => line.Probability);
                    var winner = ranked.ThenByDescending(line => qStats.AggScore(line.Lane.RootIndex))
                        .ThenByDescending(line => rootLogits[line.Lane.RootIndex]).First();
                    winRoot = winner.Lane.RootIndex;
                    chosenEv = winner.Probability;
                    bestLanes[winRoot] = winner.Lane;
                }

                if (rootActiveSnapshot != null || TrackLastRerank)
                {
                    int policyTopIdx = Array.IndexOf(rootLogits, (float)maxRootLogit);
                    int blendedEvTop = blendedReply ? RankEvRoots(combined: false, subset: replyTopRoots).First() : -1;
                    var evTop = blendedReply
                        ? (Lane: bestLaneByRoot[blendedEvTop], Probability: bestProbByRoot[blendedEvTop])
                        : evaluated.OrderByDescending(line => line.Probability)
                        .ThenByDescending(line => qStats.AggScore(line.Lane.RootIndex))
                        .ThenByDescending(line => rootLogits[line.Lane.RootIndex]).First();
                    int evTopIdx = evTop.Lane.RootIndex;
                    bool policyTopInFinalists = bestProbByRoot.TryGetValue(policyTopIdx, out double policyTopEvProb);
                    double chosenEvProb = bestProbByRoot[winRoot];
                    if (rootActiveSnapshot != null)
                    {
                        var policyTop = DescribeAutoRerankAction(legal[policyTopIdx]);
                        var ev = DescribeAutoRerankAction(legal[evTopIdx]);
                        var chosenRoot = DescribeAutoRerankAction(legal[winRoot]);
                        string json = JsonSerializer.Serialize(new
                        {
                            Seed = seed,
                            Seat = actor,
                            Turn = game.Turn,
                            Primary = deckLabel ?? deck?.Label ?? trace.DeckLabel(actor),
                            Opponent = trace.DeckLabel(3 - actor),
                            LegalCount = legal.Length,
                            ActiveCount = rootActiveSnapshot.Length,
                            FinalistPaths = evaluated.Length,
                            FinalistRoots = bestProbByRoot.Count,
                            search.EvPriorLambda,
                            GumbelScale = gumbelScale,
                            PolicyTopIdx = policyTopIdx,
                            PolicyTopType = policyTop.Type,
                            PolicyTopSrc = policyTop.Src,
                            PolicyTopTgt = policyTop.Tgt,
                            PolicyTopLogit = maxRootLogit,
                            PolicyTopProb = Math.Exp(AutoLogProb(rootLogits, policyTopIdx, 1)),
                            PolicyTopInActive = rootActiveSnapshot.Contains(policyTopIdx),
                            PolicyTopInFinalists = policyTopInFinalists,
                            PolicyTopEvProb = policyTopInFinalists ? (double?)policyTopEvProb : null,
                            EvTopIdx = evTopIdx,
                            EvTopType = ev.Type,
                            EvTopSrc = ev.Src,
                            EvTopTgt = ev.Tgt,
                            EvTopEvProb = evTop.Probability,
                            EvTopLogit = rootLogits[evTopIdx],
                            EvTopPolicyGap = PolicyGap(evTopIdx),
                            ChosenIdx = winRoot,
                            ChosenType = chosenRoot.Type,
                            ChosenSrc = chosenRoot.Src,
                            ChosenTgt = chosenRoot.Tgt,
                            ChosenEvProb = chosenEvProb,
                            ChosenCombinedScore = CombinedScore(chosenEvProb, winRoot),
                            ChosenPolicyGap = PolicyGap(winRoot),
                            EvGap = policyTopInFinalists ? (double?)(evTop.Probability - policyTopEvProb) : null,
                            PolicyEvDiverged = policyTopIdx != evTopIdx,
                            PriorFlippedChoice = winRoot != evTopIdx
                        }, EvDiagJson);
                        lock (EvDiagLogLock)
                        {
                            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(search.EvDiagLog))!);
                            File.AppendAllText(search.EvDiagLog, json + Environment.NewLine);
                        }
                    }
                    if (TrackLastRerank)
                        LastRerank = new(legal.Length, policyTopIdx, evTopIdx, winRoot, policyTopInFinalists,
                            policyTopInFinalists ? policyTopEvProb : null, evTop.Probability, chosenEvProb);
                    if (TrackLastRerankFinalists)
                    {
                        // groups is keyed by PathKey; include a synthetic baseline exactly once.
                        groups.TryAdd(PathKey(baseline), baselineLine);
                        var completed = groups.Values.Select(line =>
                        {
                            var lane = line.Representative;
                            int r = lane.RootIndex;
                            double probability = blendedReply && bestLaneByRoot.TryGetValue(r, out var bestLane) && ReferenceEquals(lane, bestLane)
                                ? bestProbByRoot[r] : ExpectedProbability(line);
                            return new AutoRerankCandidate(r, lane.Path.ToArray(), line.Random, probability,
                                rootLogits[r], qStats.AggScore(r), visits[r], finalists.Contains(line),
                                line == baselineLine, lane == bestLanes[winRoot], lane == evTop.Lane, r == policyTopIdx,
                                lane.State == null ? "" : V7EotKey(lane.State));
                        }).ToArray();
                        LastRerankDetail = new(legal.Length, policyTopIdx, evTopIdx, winRoot, policyTopInFinalists,
                            completed.Where(c => c.InFinalists).ToArray(), completed, completed.Single(c => c.IsChosen),
                            Array.ConvertAll(legal, BotAction.From))
                        {
                            Unvisited = Enumerable.Range(0, legal.Length).Where(i => visits[i] == 0)
                                .Select(i => (i, rootLogits[i])).ToArray()
                        };
                    }
                }
                return winRoot;

                double PolicyGap(int r) => rootLogits[r] - maxRootLogit;
                double PriorGap(int r) => Math.Clamp(PolicyGap(r), -5.0, 0.0);
                double CombinedScore(double prob, int r) =>
                    search.EvPriorLambda > 0 ? prob + search.EvPriorLambda * PriorGap(r) : prob;

                IOrderedEnumerable<int> RankEvRoots(bool combined, IEnumerable<int> subset = null) => (subset ?? bestProbByRoot.Keys)
                    .OrderByDescending(r => combined ? CombinedScore(bestProbByRoot[r], r) : bestProbByRoot[r])
                    .ThenByDescending(r => bestProbByRoot[r])
                    .ThenByDescending(r => qStats.AggScore(r))
                    .ThenByDescending(r => rootLogits[r]);

                double ExpectedProbability(EvFinalist line)
                {
                    double first = line.Probabilities.Values.First();
                    return line.Random ? line.Probabilities.Where(pair => pair.Key >= evalWorldOffset && pair.Key < evalWorldOffset + search.EvWorlds)
                        .Select(pair => pair.Value).DefaultIfEmpty(first).Average() : first;
                }

                static string PathKey(SearchLane lane) => string.Join("|", lane.Path.Select(move => move.ToString()));

                static EvFinalist Finalist(IEnumerable<SearchLane> lanes)
                {
                    SearchLane representative = null;
                    bool random = false;
                    var probabilities = new Dictionary<int, double>();
                    foreach (var lane in lanes)
                    {
                        if (representative == null || representative.WorldIndex != 0 && lane.WorldIndex == 0)
                            representative = lane;
                        random |= lane.Random;
                        probabilities.TryAdd(lane.WorldIndex, lane.EvProbability);
                    }
                    return new EvFinalist(representative, random, probabilities);
                }
            }

            FairBotState CreateRoot(int worldSeed) => TryV7Simulation(() => (template ??= FairBotState.CreateTemplate(game, actor,
                DeckStyle.Control, new FairOptions { TrackOwnDeck = true, Observations = trace.Ledger(actor),
                    RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true, ExplicitOwnDeck = explicitOwnDeck,
                    ShowOwnCarriedCards = true, ShowPublicCaptures = true })).Instantiate(worldSeed));

            AutoEndpointKey EndpointKey(SearchLane lane)
            {
                if (search.EotEval == "neural" && !logSiblings)
                {
                    int world = worldCount > 1 ? lane.WorldIndex : -1;
                    return lane.Node is { } node && ObserveEndpointKey == null
                        ? node.EndpointKey ??= FastV7EotKey(lane.State, world, turnEvalCache?.EndpointCards)
                        : FastV7EotKey(lane.State, world, turnEvalCache?.EndpointCards);
                }
                string key = search.EotEval == "neural" ? V7EotKey(lane.State) : V63EotKey(lane.State, lane.BeforeEnd);
                return new AutoEndpointKey(key, worldCount > 1 ? lane.WorldIndex : -1);
            }

            void AddTrailingHeroPowerSiblings(List<SearchLane> completed)
            {
                int originalCount = completed.Count, expansions = 0;
                var seen = new HashSet<(int World, string Key)>();
                for (int i = 0; i < originalCount && expansions < 4; i++)
                {
                    var original = completed[i];
                    var before = original.BeforeEnd;
                    try
                    {
                        if (before == null || original.PreEndLog == null || original.State.IsTerminal ||
                            original.State.CurrentPlayerId != 3 - actor || !seen.Add((original.WorldIndex, V7EotKey(before))))
                            continue;
                        var power = TrailingHeroPower(before);
                        if (power == null) continue;
                        int rootIndex = original.RootIndex;
                        if (original.Path.Count == 1)
                        {
                            rootIndex = Array.IndexOf(moves, BotAction.From(power));
                            if (rootIndex < 0 || (requiredRoot >= 0 && rootIndex != requiredRoot)) continue;
                        }
                        expansions++;
                        var sibling = new SearchLane(rootIndex, original.WorldIndex, original.RolloutNumber,
                            before, original.PreEndLog.Clone(), original.PreEndReplyLog?.Clone())
                        {
                            OriginalLane = original,
                            Random = original.BeforeEndRandom,
                            TwoLayerPlays = original.TwoLayerPlays == null ? null : [.. original.TwoLayerPlays]
                        };
                        sibling.Path.AddRange(original.Path.Take(original.Path.Count - 1));
                        if (cachePlan) sibling.Keys.AddRange(original.Keys.Take(original.Keys.Count - 1));
                        var running = new List<SearchLane>(1);
                        var endpoints = new List<SearchLane>(1);
                        ApplyStep(power);
                        if (running.Count > 0 && IsAttackHeroPower(HeroPowerId(power)))
                        {
                            var enemy = Seat(sibling.State.FingerprintGame, actor).Opponent;
                            if (SafeTrailingFaceAttack(sibling.State, enemy))
                            {
                                var attack = Array.Find(V7SearchTasks(sibling.State),
                                    task => task.PlayerTaskType == PlayerTaskType.HERO_ATTACK && task.ActionTarget == enemy.Hero);
                                if (attack != null) ApplyStep(attack);
                            }
                        }
                        if (running.Count > 0)
                        {
                            var pass = Array.Find(V7SearchTasks(sibling.State), task => task.PlayerTaskType == PlayerTaskType.END_TURN);
                            if (pass != null) ApplyStep(pass);
                        }
                        if (endpoints.Count == 1 && (sibling.State.IsTerminal || sibling.Path[^1].Type == PlayerTaskType.END_TURN))
                            completed.Add(sibling);

                        void ApplyStep(PlayerTask task)
                        {
                            running.Clear();
                            // Even when the original lane passed at the root, a synthetic win needs replay.
                            Advance(sibling, task, BotAction.From(task), Math.Max(1, sibling.Path.Count), running, endpoints);
                        }
                    }
                    catch (Exception error) when (error is not OutOfMemoryException) { }
                }
            }

            double Rank(int i, int maxVisits)
            {
                double scale = (search.GumbelCVisit + maxVisits) * search.GumbelCScale;
                if (search.QNorm == "minmax")
                    return MinMaxQRank(prior[i], scale, qStats, i, active, search.QNormEps);
                // Preserve the original division and its rounding in max mode.
                return prior[i] + (effectiveQAgg == "max" ? scale / (1 + Math.Exp(-qStats.AggScore(i)))
                    : scale * qStats.AggProb(i));
            }

            bool Advance(SearchLane lane, PlayerTask task, BotAction move, int step,
                List<SearchLane> nextRunning, List<SearchLane> completed, bool allowConsume = true)
            {
                var before = lane.State;
                var gameBefore = before.FingerprintGame;
                bool pass = move.Type == PlayerTaskType.END_TURN;
                var parent = lane.Node;
                bool lastLane = step > 0 && parent != null && --parent.RemainingLanes == 0;
                bool exclusive = parent == null || lastLane &&
                    currentPhase == phases - 1 && parent.Phase == currentPhase && !parent.Retained;
                var child = parent?.Find(move);
                bool reused = child != null;
                var preEndLog = pass && (search.TrailingHp || search.EndTurnCompletion) ? lane.Log.Clone() : null;
                var preEndReplyLog = pass && search.TrailingHp ? lane.ReplyLog?.Clone() : null;
                AutoEventLog.PendingEvent? replyEvent = null;
                var capturedPlay = default(TwoLayerPlay);
                bool capturePlay = planEval && move.Type == PlayerTaskType.PLAY_CARD && !blunderGuards;
                FairBotState next;
                bool randomStep = false;
                if (reused)
                {
                    // The first move of each candidate is pinned for all phases.
                    // Deeper single-owner tails can leave a transition without
                    // a game. Restore only revisited tails from the same world,
                    // without replaying policy sampling or choice coverage.
                    if (child.State == null)
                    {
                        child.State = ReferenceEquals(task.Game, gameBefore) ? before.ApplyLegal(move) : before.Apply(move);
                    }
                    next = child.State;
                    lane.Log = child.Log;
                    lane.ReplyLog = child.ReplyLog;
                    capturedPlay = child.Play;
                    if (rerankEv) randomStep = child.RandomStep;
                }
                else
                {
                    // Outstanding sibling lanes, retained pre-pass worlds and
                    // lazy parents all keep their original state. A non-final
                    // phase keeps the log and transition, never a moved game.
                    // Keep the first three transitions through halving. These
                    // short prefixes are frequently revisited in the next phase.
                    bool movable = FairBotState.FastPath
                        ? lastLane && (exclusive || step > 3) && parent is { IsLeaf: true, Retained: false } &&
                          ReferenceEquals(before, parent.State) && before.CanConsume(move, !keepBeforeEnd) &&
                          (!pass || !NeedsHandSnapshot(gameBefore.CurrentPlayer))
                        : exclusive;
                    bool consume = allowConsume && step > 0 && movable && (!pass || !keepBeforeEnd) &&
                        lane.OriginalLane == null && !blunderGuards && fastPathAudit?.Reference != true;
                    if (parent != null && !exclusive)
                    {
                        lane.Log = lane.Log.Clone();
                        lane.ReplyLog = lane.ReplyLog?.Clone();
                    }
                    var actionEvent = lane.Log.Before(gameBefore, task);
                    replyEvent = pass && !truncCrnReply && !batchedEvReply ? null : lane.ReplyLog?.Before(gameBefore, task);
                    bool legalHere = ReferenceEquals(task.Game, gameBefore);
                    // A consumable action can mutate the game shared by the checkpoint.
                    if (cachePlan && consume && lane.Keys.Count != 0) lane.Keys[^1].Key(actor);
                    if (consume && capturePlay) capturedPlay = CaptureTwoLayerPlay(gameBefore, actor, move);
                    long rng = 0;
                    int deckCount = 0, draws = 0;
                    if (rerankEv)
                    {
                        var ownBefore = Seat(gameBefore, actor);
                        rng = GetRngDrawCount(gameBefore);
                        deckCount = ownBefore.DeckZone.Count;
                        draws = ownBefore.NumCardsDrawnThisTurn;
                    }
                    if (consume && FairBotState.FastPath)
                    {
                        // Invalidate before resolution. A refusal can leave the
                        // source game partially mutated, even without a result.
                        parent.State = null;
                        parent.Tasks = null;
                    }
                    try
                    {
                        next = consume ? before.ApplyConsumable(move, legalHere, allowEndTurn: !keepBeforeEnd) :
                            legalHere && fastPathAudit?.Reference != true ? before.ApplyLegal(move) : before.Apply(move);
                    }
                    catch (Exception error) when (error is not OutOfMemoryException)
                    {
                        fastPathAudit?.Refusal(move, error);
                        return false;
                    }
                    if (next == null) return false;
                    if (rerankEv) randomStep = BeamStepIsRandom(rng, deckCount, draws, next.FingerprintGame, actor);
                    lane.Log.After(next.FingerprintGame, actionEvent);
                    if (!consume && capturePlay) capturedPlay = CaptureTwoLayerPlay(gameBefore, actor, move);
                    if (parent != null)
                    {
                        child = new GumbelTrieNode(next, lane.Log, lane.ReplyLog, currentPhase) { Play = capturedPlay, RandomStep = randomStep };
                        parent.Remember(move, child);
                    }
                }
                var gameAfter = next.FingerprintGame;
                fastPathAudit?.Transition(move, next, reused, ReferenceEquals(gameAfter, gameBefore));
                if (rerankEv)
                {
                    if (pass) lane.BeforeEndRandom = lane.Random;
                    lane.Random |= randomStep;
                }
                lane.Path.Add(move);
                // Snapshot the fair observation before a later move can consume this game.
                if (proposalRoot != null) (lane.ProposalAfter ??= []).Add(FairReplayKey(gameAfter, actor));
                if ((move.Type == PlayerTaskType.PLAY_CARD && (planEval || blunderGuards)) ||
                    (move.Type == PlayerTaskType.HERO_POWER && blunderGuards))
                {
                    if (!blunderGuards)
                        (lane.TwoLayerPlays ??= []).Add(capturedPlay);
                    else
                    {
                        TwoLayerPlay play = default;
                        try
                        {
                            if (planEval && move.Type == PlayerTaskType.PLAY_CARD)
                                play = CaptureTwoLayerPlay(gameBefore, actor, move);
                        }
                        catch (Exception error) when (error is not OutOfMemoryException) { }
                        try { play = CaptureTwoLayerBlunder(before, actor, move, lane.Path.Count - 1, play); }
                        catch (Exception error) when (error is not OutOfMemoryException) { }
                        if (play.CardId != null && (move.Type == PlayerTaskType.PLAY_CARD ||
                            play.OverwroteUnswungWeapon || play.PureHealOnEnemy))
                            (lane.TwoLayerPlays ??= []).Add(play);
                    }
                }
                if (cachePlan) lane.Keys.Add(child == null ? new PlanCheckpoint(gameAfter)
                    : child.Checkpoint ??= new PlanCheckpoint(gameAfter));
                lane.State = next;
                lane.Node = child;
                // Keep the pre-pass world before the opponent's turn-start draw.
                if (pass)
                {
                    lane.BeforeEnd = keepBeforeEnd || lane.OriginalLane != null ? before : null;
                    if (parent != null && lane.BeforeEnd != null) parent.Retained = true;
                    lane.PreEndLog = preEndLog;
                    lane.PreEndReplyLog = preEndReplyLog;
                }
                if (next.OwnPlayState == PlayState.WON)
                {
                    bool verified = rerankEv ? !lane.Random : search.AntiOptimism
                        ? step == 0 || worldCount == 1 || ReplayWinsInOtherWorld(lane.WorldIndex == 0 ? secondRoot : root, lane.Path)
                        : world2max ? worldCount == 1 : effectiveQAgg == "max" || step == 0;
                    if (lane.OriginalLane != null)
                    {
                        if (lane.ReplyLog != null && (!pass || truncCrnReply || batchedEvReply)) lane.ReplyLog.After(gameAfter, replyEvent);
                        lane.VerifiedSiblingWin = verified;
                        completed.Add(lane);
                        return false;
                    }
                    if (verified) return true;
                    Record(lane, 1_000_000);
                    return false;
                }
                if (!reused && lane.ReplyLog != null && (!pass || truncCrnReply || batchedEvReply)) lane.ReplyLog.After(gameAfter, replyEvent);
                if (pass || next.IsTerminal || next.CurrentPlayerId != actor) completed.Add(lane);
                else nextRunning.Add(lane);
                return false;
            }

            void Record(SearchLane lane, double score)
            {
                if (rerankEv)
                {
                    // Replay estimates use the endpoint value before two-layer bonuses and penalties.
                    lane.EvProbability = lane.State.IsTerminal ? (lane.State.OwnPlayState == PlayState.WON ? 1 : 0)
                        : ScoreToProb(score);
                    if (lane.OriginalLane == null &&
                        (lane.Path[^1].Type == PlayerTaskType.END_TURN || lane.State.IsTerminal || lane.State.CurrentPlayerId != actor))
                        evCompleted.Add(lane);
                }
                double? clockAdjustedA = null;
                if (useClock)
                {
                    if (lane.State.IsTerminal)
                    {
                        lane.Clock = lane.State.OwnPlayState switch
                        {
                            PlayState.WON => new AutoClockEstimate(0, 9, 1),
                            PlayState.LOST => new AutoClockEstimate(9, 0, 0),
                            _ => null
                        };
                    }
                    else if (lane.Clock is { } clock)
                        clockAdjustedA = search.ClockMode == "only" ? clock.PWin : score + search.ClockLambda * clock.PWin;
                }
                bool logEndpoint = (collected != null || siblingLanes != null) &&
                    (lane.BeforeEnd != null || lane.State.IsTerminal || lane.State.CurrentPlayerId != actor);
                string syntheticKey = lane.OriginalLane != null && logEndpoint ? V63EotKey(lane.State, lane.BeforeEnd) : null;
                if (boardLethalCache != null || explain || blunderGuards || search.TrailingHp)
                {
                    var end = boardLethalCache == null ? null : lane.State.FingerprintGame;
                    var own = end == null ? null : Seat(end, actor);
                    bool oppTurn = !lane.State.IsTerminal && lane.State.CurrentPlayerId == 3 - actor;
                    int raw = oppTurn && own != null ? AutopsyRawDamage(own.Opponent) : 0;
                    var boardOutcome = oppTurn && own != null && raw >= AutopsyHp(own)
                        ? BoardOutcome(end) : LethalOutcome.None;
                    bool exact = boardOutcome == LethalOutcome.Found;
                    double threatPenalty = oppTurn && threatEval ? TwoLayerThreatPenalty(sit, own, raw, exact, search.PlanScale) : 0;
                    if (rescue)
                    {
                        lane.SurvivesBoard = oppTurn && boardOutcome == LethalOutcome.None;
                        hasSurvivor |= lane.SurvivesBoard;
                        hasWin |= lane.State.OwnPlayState == PlayState.WON;
                    }
                    double planBonus = 0;
                    bool appliedPlan = false;
                    if (planEval)
                    {
                        try
                        {
                            planBonus = TwoLayerPlanBonus(deckPlan, sit, own.Opponent, lane.BeforeEnd, lane.TwoLayerPlays,
                                lane.State.IsTerminal, exact, search.PlanScale, blunderGuards, search.TrailingHp);
                            appliedPlan = true;
                        }
                        catch (Exception error) when (blunderGuards && error is not OutOfMemoryException) { }
                    }
                    if (search.TrailingHp && !exact && lane.BeforeEnd != null)
                    {
                        try
                        {
                            if (TrailingHeroPower(lane.BeforeEnd) != null) planBonus -= 0.25;
                        }
                        catch (Exception error) when (error is not OutOfMemoryException) { }
                    }
                    if (blunderGuards)
                    {
                        int lastAction = lane.Path.Count - (lane.BeforeEnd == null ? 1 : 2);
                        planBonus -= TwoLayerBlunderPenalty(sit, lane.BeforeEnd, lane.TwoLayerPlays, exact, lastAction,
                            appliedPlan && search.PlanScale > 0 ? deckPlan : null);
                    }
                    lane.TwoLayerScore = new(score, planBonus, threatPenalty, clockAdjustedA);
                    if (explain && (rawBest == null || score > rawBest.TwoLayerScore.ScoreA ||
                        (score == rawBest.TwoLayerScore.ScoreA && rootLogits[lane.RootIndex] > rootLogits[rawBest.RootIndex])))
                        rawBest = lane;
                    score = lane.TwoLayerScore.TotalScore;
                }
                else score = clockAdjustedA ?? score;
                int i = lane.RootIndex;
                if (lane.OriginalLane != null && !double.IsFinite(score)) return;
                lane.RecordedScore = score;
                if (qStats.Record(i, lane.WorldIndex, score, countVisit: lane.OriginalLane == null,
                    originalScore: lane.OriginalLane?.RootIndex == i ? lane.OriginalLane.RecordedScore : null))
                    bestLanes[i] = lane;
                allRollouts?.Add((lane, score));
                if (!logEndpoint) return;
                string key = syntheticKey ?? V63EotKey(lane.State, lane.BeforeEnd);
                collected?.TryAdd(key, lane);
                if (siblingLanes == null) return;
                if (siblingLanes.TryGetValue(key, out var priorLane))
                {
                    if (score > priorLane.Score) siblingLanes[key] = (lane, score);
                    return;
                }
                if (siblingLanes.Count == 12)
                {
                    var worst = siblingLanes.MinBy(item => item.Value.Score);
                    if (score <= worst.Value.Score) return;
                    siblingLanes.Remove(worst.Key);
                }
                siblingLanes.Add(key, (lane, score));
            }

            LethalOutcome BoardOutcome(Game end)
            {
                string key = TwoLayerBoardKey(end, actor);
                if (!boardLethalCache.TryGetValue(key, out var outcome))
                {
                    try
                    {
                        outcome = BoardOnlyLethalSearch(end, 3 - actor, turnSeed, null, allowHeroPower: true, cap: 400).Outcome;
                    }
                    catch (Exception e) when (e is not OutOfMemoryException)
                    {
                        outcome = LethalOutcome.Incomplete;
                    }
                    boardLethalCache.Add(key, outcome);
                }
                return outcome;
            }

            SearchLane TryRescue()
            {
                try
                {
                    return Rescue();
                }
                catch (Exception e) when (e is not OutOfMemoryException)
                {
                    return null;
                }
            }

            SearchLane Rescue()
            {
                var (_, line, _) = FindPreventingBoardLethalActions(game, actor, trace.Ledger(actor), seed, game.Turn,
                    allowOppHeroPower: true, maxNodes: 350, boardCap: 400);
                if (line.Length == 0) return null;
                int index = Array.FindIndex(moves, line[0].Equals);
                if (index < 0) return null;
                var endpoints = new List<SearchLane>(worldCount);
                for (int w = 0; w < worldCount; w++)
                {
                    var lane = new SearchLane(index, w, qStats.WorldVisits(index, w), w == 0 ? root : secondRoot,
                        rootLog.Clone(), replyRoot?.Clone());
                    var running = new List<SearchLane>(1);
                    var completed = new List<SearchLane>(1);
                    for (int step = 0; step < line.Length; step++)
                    {
                        var move = line[step];
                        var task = Array.Find(V7SearchTasks(lane.State), t => move.Equals(BotAction.From(t)));
                        if (task == null) break;
                        Advance(lane, task, move, step, running, completed, allowConsume: false);
                        running.Clear();
                    }
                    if (lane.Path.Count != line.Length || completed.Count != 1 || lane.State.IsTerminal ||
                        lane.State.CurrentPlayerId != 3 - actor) continue;
                    endpoints.Add(lane);
                }
                if (endpoints.Count != worldCount ||
                    endpoints.Any(lane => BoardOutcome(lane.State.FingerprintGame) != LethalOutcome.None)) return null;
                foreach (var lane in endpoints)
                {
                    var sample = SimulationSample(lane.State, lane.Log, out _, needPointers: false);
                    var history = lane.Log.Recent();
                    float score;
                    if (deltaEot)
                    {
                        var (advantages, values, clocks) = EvaluateNeuralEndpoints([sample], [history]);
                        lane.EvaluatedVLogit = values[0];
                        lane.Clock = clocks?[0];
                        score = AutoDeltaScore(advantages[0], values[0], search.DeltaVBeta);
                    }
                    else
                    {
                        float value = model.EvaluateValues([sample], [history])[0];
                        lane.EvaluatedVLogit = value;
                        score = !neuralEot ? ScoreV63StaticLeaf(lane.State, lane.BeforeEnd, v63Turn)
                            : search.EotEval == "neural_h" ? NeuralHScore(lane.State, lane.BeforeEnd, value) : value;
                    }
                    Record(lane, score);
                }
                return endpoints.MaxBy(lane => lane.TwoLayerScore.TotalScore);
            }

            (float[] Adv, float[] Values, AutoClockEstimate[] Clocks) EvaluateNeuralEndpoints(
                AutoState[] samples, AutoEvent[][] histories)
            {
                if (useClock)
                {
                    var batch = model.EvaluateDeltaWithClock(rootSample, rootEvents, samples, histories);
                    rootClock ??= new AutoClockEstimate(batch.RootGf, batch.RootSv, batch.RootPWin);
                    var clocks = new AutoClockEstimate[samples.Length];
                    for (int i = 0; i < clocks.Length; i++)
                        clocks[i] = new AutoClockEstimate(batch.EotGf[i], batch.EotSv[i], batch.EotPWin[i]);
                    return (batch.Adv, batch.Values, clocks);
                }
                if (deltaEot)
                {
                    var (adv, values) = model.EvaluateDeltaValues(rootSample, rootEvents, samples, histories);
                    return (adv, values, null);
                }
                return (null, model.EvaluateValues(samples, histories), null);
            }

            AutoSearchResult Win(SearchLane lane)
            {
                Record(lane, 1_000_000);
                return FinishWin(lane);
            }

            AutoSearchResult FinishWin(SearchLane lane)
            {
                if (rerankEv)
                {
                    bestLanes[lane.RootIndex] = lane;
                    chosenEv = 1;
                }
                SavePlan(lane);
                return Finish(lane.RootIndex, deterministicWin: rerankEv);
            }

            void SavePlan(SearchLane lane)
            {
                if (cachePlan && lane.Path.Count > 1 && lane.Keys.Count >= lane.Path.Count - 1)
                {
                    var keys = new string[lane.Path.Count - 1];
                    for (int i = 0; i < keys.Length; i++) keys[i] = lane.Keys[i].Key(actor);
                    cachedPlan = new TurnPlan(game.Turn, lane.Path.ToArray(), keys);
                }
            }

            AutoSearchResult Finish(int chosen, bool deterministicWin = false)
            {
                try { Explain(chosen); }
                catch (Exception e) when (e is not OutOfMemoryException) { }
                if (siblingLanes?.Count >= 2) LogSiblingGroup();
                if (collected != null)
                    foreach (var lane in collected.Values)
                        collect(new AutoTurnCandidate(lane.Path.ToArray(),
                            qStats.AggScore(lane.RootIndex), visits[lane.RootIndex]));
                MaxDistinctSearchRoots = Math.Max(MaxDistinctSearchRoots, visits.Count(n => n > 0));
                var q = new double[visits.Length];
                var resultBestQ = new double[visits.Length];
                for (int i = 0; i < visits.Length; i++)
                {
                    double score = evAdjustedScores != null && evAdjustedScores.TryGetValue(i, out var evScore)
                        ? evScore
                        : replyAdjustedScores != null && replyAdjustedScores.TryGetValue(i, out var adjusted)
                            ? adjusted : qStats.AggScore(i);
                    q[i] = Math.Clamp(score, -12, 12);
                    resultBestQ[i] = qStats.IsScored(i) ? score : double.NegativeInfinity;
                }
                if (chosenEv is double expected) resultBestQ[chosen] = ProbToLogit(expected);
                var winner = capturePath && chosen >= 0 ? bestLanes[chosen] : null;
                if (allRollouts != null)
                    observer(new GumbelSearchSnapshot(game.CloneExact(history: true), actor,
                        moves ?? Array.ConvertAll(legal, BotAction.From), rootLogits, initialActive ?? [], visits, qStats,
                        chosen, chosen < 0 ? null : bestLanes[chosen], allRollouts, root, secondRoot, totalK,
                        initialActive != null && boost));
                return new AutoSearchResult(chosen, q, visits, rootValue, resultBestQ, winner?.Path.ToArray(),
                    winner == null ? null : winner.WorldIndex == 0 ? root : secondRoot, deterministicWin);
            }

            void Explain(int chosen)
            {
                if (explain && chosen >= 0 && rawBest != null && bestLanes[chosen] is { } chosenLane)
                {
                    explainedTurn = game.Turn;
                    FairBotState World(SearchLane l) => l.WorldIndex == 0 ? root : secondRoot;
                    var chosenActions = AutopsyRenderFair(World(chosenLane), chosenLane.Path);
                    var rawActions = AutopsyRenderFair(World(rawBest), rawBest.Path);
                    bool flipped = !chosenLane.Path.SequenceEqual(rawBest.Path);
                    var score = chosenLane.TwoLayerScore;
                    var raw = rawBest.TwoLayerScore;
                    if (useClock && rootClock == null && chosenLane.Clock.HasValue)
                    {
                        // A terminal winner can bypass all endpoint inference. Opcode 5 requires one candidate.
                        _ = EvaluateNeuralEndpoints([rootSample], [rootEvents]);
                    }
                    string intentZh = sit.PrimaryIntent switch
                    {
                        TurnIntent.Stabilize => "稳场防斩杀",
                        TurnIntent.PushFace => "压血抢斩杀",
                        TurnIntent.SetupValue => "准备后续收益",
                        _ => "控制场面"
                    };
                    string term = !score.ClockAdjustedA.HasValue ? "A" :
                        search.ClockMode == "only" ? "P(先斩)" : "A+lambda*P(先斩)";
                    string rationale = FormattableString.Invariant(
                        $"思路={intentZh} ({sit.IntentReasonZh}) | 选计划: {string.Join(" ; ", chosenActions)} (总={score.TotalScore:F2} = {term}:{score.ClockAdjustedA ?? score.ScoreA:F2} + Plan:{score.PlanBonus:+0.00;-0.00;0.00} - Threat:{score.ThreatPenalty:F2})");
                    if (flipped) rationale += FormattableString.Invariant($" | 改判原A#1(原A={raw.ScoreA:F2}, Threat={raw.ThreatPenalty:F2})");
                    var eotClock = chosenLane.Clock;
                    if (rootClock is { } rc && eotClock is { } ec)
                        rationale += FormattableString.Invariant(
                            $" | 空过时钟 {rc.Goldfish:0.#}→{ec.Goldfish:0.#}，生存时钟 {rc.Survival:0.#}→{ec.Survival:0.#}，P(先斩) = {ec.PWin:0.00}");
                    WriteTwoLayerExplanation(search.ExplainLog, new(seed, actor, game.Turn, deckLabel, trace.DeckLabel(3 - actor),
                        sit.PrimaryIntent.ToString(), sit.IntentReasonZh, chosenActions, score.ScoreA, score.PlanBonus,
                        score.ThreatPenalty, score.TotalScore, rawActions, raw.ScoreA, flipped, rationale,
                        rootClock?.Goldfish, eotClock?.Goldfish, rootClock?.Survival, eotClock?.Survival, eotClock?.PWin));
                }
            }

            void LogSiblingGroup()
            {
                var kept = siblingLanes.OrderByDescending(item => item.Value.Score).ToArray();
                var states = Array.ConvertAll(kept, item => item.Value.Lane.EotSample ??
                    SimulationSample(item.Value.Lane.State, item.Value.Lane.Log, out _, needPointers: false));
                // Neural reply paths reuse EOT logits, including cache hits.
                // Legacy diagnostics reuse only directly evaluated neural lanes, so cache hits use their own history.
                var diagnosticValues = Array.ConvertAll(kept, item =>
                    neuralDeltaReply || neuralReplyTeacher || (search.EotEval == "neural" && item.Value.Lane.EotSample != null)
                        ? item.Value.Lane.EvaluatedVLogit : null);
                var missing = Enumerable.Range(0, kept.Length).Where(i =>
                    !kept[i].Value.Lane.State.IsTerminal && diagnosticValues[i] == null).ToArray();
                var values = missing.Length == 0 ? [] : model.EvaluateValues(
                    Array.ConvertAll(missing, i => states[i]), Array.ConvertAll(missing, i => kept[i].Value.Lane.Log.Recent()));
                for (int i = 0; i < missing.Length; i++) diagnosticValues[missing[i]] = values[i];

                double[] neuralReplies = [];
                if (neuralReplyTeacher)
                {
                    var top = kept.Take(6).Select(item => item.Value).ToArray();
                    var endpoints = Array.ConvertAll(top, item => new AutoEndpoint(item.Lane.State, item.Lane.Log,
                        item.Lane.RootIndex, item.Lane.BeforeEnd, item.Lane.ReplyLog));
                    // SearchQ stores the raw 1-ply lane score, already on the search score scale.
                    var eotVLogits = diagnosticValues[..top.Length];
                    neuralReplies = EvaluateNeuralReplyDeltas(endpoints, Array.ConvertAll(top, item => item.Score),
                        eotVLogits, turnSeed, search.ReplyNodes > 0 ? search.ReplyNodes : 64,
                        search.ReplyWorlds > 0 ? search.ReplyWorlds : 4,
                        search.ReplyBlend > 0 ? search.ReplyBlend : 0.5, search.ReplyBeta).FinalScores;
                }

                bool handTeacher = search.SiblingTeacher is "h" or "all" or "all_minimax";
                var candidates = new AutoSiblingCand[kept.Length];
                for (int i = 0; i < kept.Length; i++)
                {
                    var (lane, score) = kept[i].Value;
                    double? terminalScore = lane.State.IsTerminal ? V7TerminalScore(lane.State, 1_000_000) : null;
                    double? hand = handTeacher ? terminalScore ?? HandcraftedEot(SettleEot(lane.State, lane.BeforeEnd)) / 100.0 : null;
                    double? stat = staticTeacher ? terminalScore ?? ScoreV63StaticLeaf(lane.State, lane.BeforeEnd, v63Turn, "v63_static") : null;
                    double? deep = deepTeacher && i < 4
                        ? terminalScore ?? ScoreV63StaticLeaf(lane.State, lane.BeforeEnd, v63Turn, "v63_deep") : null;
                    double? minimax = null, replyRaw = null;
                    if (minimaxTeacher && i < 6)
                    {
                        if (terminalScore is double terminal) minimax = replyRaw = terminal;
                        else
                        {
                            var endpoint = new AutoEndpoint(lane.State, lane.Log, lane.RootIndex, lane.BeforeEnd, lane.ReplyLog);
                            var (blended, raw) = WithV63Hooks(() => EvaluateV63MinimaxScores(endpoint, turnSeed, v63Turn,
                                search.ReplyNodes > 0 ? search.ReplyNodes : 64, search.ReplyWorlds > 0 ? search.ReplyWorlds : 4));
                            minimax = NormalizeMinimaxTeacher(blended);
                            replyRaw = NormalizeMinimaxTeacher(raw);
                        }
                    }
                    candidates[i] = new AutoSiblingCand(states[i], lane.Log.Since(rootEventCursor), score,
                        terminalScore ?? diagnosticValues[i].Value, lane.State.IsTerminal,
                        terminalScore is double value ? ScoreToProb(value) : null, hand, stat, deep, kept[i].Key, minimax, replyRaw,
                        i < neuralReplies.Length ? neuralReplies[i] : null);
                }
                trace.AddSiblingGroup(new AutoSiblingGroup(actor, game.Turn, rootEventCursor, rootSample, candidates));
            }

            static double NormalizeMinimaxTeacher(double score) => !double.IsFinite(score) ? 0.0
                : Math.Abs(score) >= 999000 ? Math.CopySign(1_000_000.0, score) : score / 100.0;
        }
    }

    private static float AutoDeltaScore(float advantage, float value, double beta)
    {
        float score = advantage + (float)(beta * value);
        if (!float.IsFinite(score)) throw new InvalidDataException("Nonfinite delta EOT score.");
        return score;
    }
}
