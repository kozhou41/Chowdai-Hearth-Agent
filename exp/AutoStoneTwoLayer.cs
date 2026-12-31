using System.Collections.Concurrent;
using System.Collections.Frozen;
using System.Collections.Immutable;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private sealed record TwoLayerThreat(string CardId, double Bonus);
    private sealed record TwoLayerSetup(string CardId, double Bonus, int MinMaxMana, int MaxMaxMana,
        bool RequireSafe, bool ProtectInTopM)
    {
        public bool InWindow(int mana) => mana >= MinMaxMana && mana <= MaxMaxMana;
    }
    private sealed record TwoLayerGuard(string CardId, string Condition, double Penalty);
    private sealed record TwoLayerRoleSwitch(int SwitchToControlIfOppClockLe = 3, int SwitchToControlIfOwnHpLe = 14,
        int SwitchToBeatdownIfOppHpLe = 12, int SwitchToBeatdownIfMyClockLe = 2);
    private sealed record TwoLayerDeckPlan(string DefaultRole, TwoLayerRoleSwitch RoleSwitch,
        ImmutableArray<TwoLayerSetup> SetupCards, ImmutableArray<TwoLayerThreat> MustKillThreats,
        ImmutableArray<TwoLayerGuard> AvoidBlunderCards, double BoardControlBias, double FacePushBias,
        double HeroPowerFloatPenalty)
    {
        public FrozenDictionary<string, double> MustKillBonus { get; init; }
    }

    private sealed class TwoLayerPlanBook
    {
        private sealed record Document(int SchemaVersion, TwoLayerThreat[] GlobalMustKillThreats,
            Dictionary<string, TwoLayerDeckPlan> Decks);

        private static readonly ConcurrentDictionary<string, Lazy<TwoLayerPlanBook>> Books =
            new(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);
        private readonly FrozenDictionary<string, TwoLayerDeckPlan> decks;
        public readonly FrozenDictionary<string, double> GlobalMustKillBonus;

        private TwoLayerPlanBook(string path)
        {
            using var stream = File.OpenRead(path);
            var document = JsonSerializer.Deserialize<Document>(stream,
                new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower });
            if (document is not { SchemaVersion: 1, GlobalMustKillThreats: not null, Decks: not null })
                throw new ArgumentException($"Invalid deck_plans schema in '{path}'. Expected schema_version 1.");
            GlobalMustKillBonus = document.GlobalMustKillThreats.ToFrozenDictionary(x => x.CardId, x => x.Bonus,
                StringComparer.Ordinal);
            decks = document.Decks.ToFrozenDictionary(pair => pair.Key, pair =>
            {
                var plan = pair.Value;
                var merged = new Dictionary<string, double>(GlobalMustKillBonus, StringComparer.Ordinal);
                foreach (var threat in plan.MustKillThreats) merged[threat.CardId] = threat.Bonus;
                return plan with { MustKillBonus = merged.ToFrozenDictionary(StringComparer.Ordinal) };
            }, StringComparer.Ordinal);
        }

        public static TwoLayerPlanBook Load(string path) => Books.GetOrAdd(Path.GetFullPath(V7Path(path)),
            static fullPath => new Lazy<TwoLayerPlanBook>(() => new TwoLayerPlanBook(fullPath))).Value;
        public TwoLayerDeckPlan Plan(string deckName)
        {
            if (deckName == null) return null;
            if (decks.TryGetValue(deckName, out var plan)) return plan;
            return LegacyPlanName(deckName) is string legacy ? decks.GetValueOrDefault(legacy) : null;
        }
    }

    private enum TurnIntent { Stabilize, PushFace, SetupValue, ControlBoard }

    private sealed record TurnSituation(TurnIntent PrimaryIntent, string IntentReasonZh, int OwnEffHp, int OppEffHp,
        int OwnTauntHp, int OppKnownBoardDmg, bool OppBoardLethalDanger, int OppHandBurstEst, int OppClock,
        int MyBoardDmg, int MyClock, int StartOppBoardAtk, HashSet<string> StartOppMinionCardIds,
        HashSet<string> StartOppMustKillIds, HashSet<string> AffordableSetupIds, int StartBaseMana,
        int StartOppHandCount, int StartOppDeckCount, int Turn, IReadOnlyDictionary<string, double> MustKillBonus);

    private static bool ActiveMinion(Minion m) => !m.IsDormant && !m.Untouchable && !m.IsDead;
    private static int TwoLayerTauntHp(Controller p) =>
        ClampBoardTotal(p.BoardZone.Where(m => ActiveMinion(m) && m.HasTaunt).Sum(m => (long)m.Health));
    private static int TwoLayerBoardDamage(Controller p, bool blunderGuards = true) =>
        ClampBoardTotal(p.BoardZone.Where(m => ActiveMinion(m) && !m.IsFrozen && (!blunderGuards || !m.CantAttack))
            .Sum(m => (long)Math.Max(0, m.AttackDamage) *
            (m[GameTag.MEGA_WINDFURY] > 0 ? 4 : m.HasWindfury ? 2 : 1)) +
            (p.Hero.Weapon is { Durability: > 0 } weapon &&
                (!blunderGuards || (!p.Hero.IsFrozen && !p.Hero.CantAttack)) ? weapon.AttackDamage : 0));

    private static TurnSituation AnalyzeTurnSituation(Game game, int actor, TwoLayerPlanBook book, string deckName,
        bool blunderGuards = false, bool disableDeckSetup = false)
    {
        var own = Seat(game, actor);
        var opp = own.Opponent;
        var plan = book?.Plan(deckName);
        var thresholds = plan?.RoleSwitch ?? new TwoLayerRoleSwitch();
        var mustKill = plan?.MustKillBonus ?? book?.GlobalMustKillBonus;
        int ownHp = AutopsyHp(own), oppHp = AutopsyHp(opp), tauntHp = TwoLayerTauntHp(own);
        int ping = opp.HeroPowerDisabled ? 0 : opp.BaseClass switch
        {
            CardClass.HUNTER => 2,
            CardClass.MAGE or CardClass.DEMONHUNTER or CardClass.DRUID or CardClass.DEATHKNIGHT => 1,
            CardClass.ROGUE when opp.Hero.Weapon == null => 1,
            _ => 0
        };
        int oppBoardDamage = TwoLayerBoardDamage(opp, blunderGuards);
        int oppDamage = blunderGuards ? ClampBoardTotal((long)oppBoardDamage + ping) : oppBoardDamage + ping;
        int myDamage = TwoLayerBoardDamage(own, blunderGuards);
        bool danger = oppDamage >= ownHp;
        int hand = opp.HandZone.Count;
        int burst = Math.Min(hand * 2, Math.Min(Math.Max(1, opp.BaseMana + 1), 7)) +
            (opp.BaseClass is CardClass.MAGE or CardClass.HUNTER or CardClass.DEMONHUNTER or CardClass.ROGUE ? 2 : 0);
        int oppClock = oppDamage <= 0 ? 99 : (int)Math.Min(int.MaxValue, Math.Ceiling(((long)ownHp + tauntHp) / (double)oppDamage));
        int myClock = myDamage <= 0 ? 99 : (int)Math.Ceiling(oppHp / (double)myDamage);
        var setups = new HashSet<string>(StringComparer.Ordinal);
        if (plan != null && !disableDeckSetup)
            foreach (var card in own.HandZone)
                if (card.Cost <= own.RemainingMana && plan.SetupCards.Any(s => s.CardId == card.Card.Id && s.InWindow(own.BaseMana)))
                    setups.Add(card.Card.Id);
        var boardIds = opp.BoardZone.Select(m => m.Card.Id).ToHashSet(StringComparer.Ordinal);
        var mustKillIds = mustKill == null ? [] : boardIds.Where(mustKill.ContainsKey).ToHashSet(StringComparer.Ordinal);
        var (intent, reason) = (danger, ownHp, oppClock, oppHp, myClock) switch
        {
            (true, _, _, _, _) => (TurnIntent.Stabilize, $"对手场攻{oppDamage}>=我方血量{ownHp}"),
            _ when disableDeckSetup => (TurnIntent.ControlBoard, "优先争夺场面"),
            _ when blunderGuards && plan?.DefaultRole == "beatdown" && myClock <= 2 && myClock < oppClock =>
                (TurnIntent.PushFace, "\u5feb\u653b\u7ade\u901f\u9886\u5148"),
            (_, var hp, _, _, _) when hp <= thresholds.SwitchToControlIfOwnHpLe => (TurnIntent.Stabilize, $"我方血量仅{hp}"),
            (_, _, var clock, _, _) when clock <= thresholds.SwitchToControlIfOppClockLe => (TurnIntent.Stabilize, $"对手{clock}回合致死"),
            _ when plan?.DefaultRole == "beatdown" => (TurnIntent.PushFace, "套牌默认进攻"),
            (_, _, _, var hp, _) when hp <= thresholds.SwitchToBeatdownIfOppHpLe => (TurnIntent.PushFace, $"对手血量仅{hp}"),
            (_, _, _, _, var clock) when clock <= thresholds.SwitchToBeatdownIfMyClockLe => (TurnIntent.PushFace, $"我方{clock}回合斩杀"),
            _ when setups.Count > 0 && oppDamage < ownHp - 6 => (TurnIntent.SetupValue, "血量安全且可打准备牌"),
            _ => (TurnIntent.ControlBoard, "优先争夺场面")
        };
        return new(intent, $"{reason}, 敌{oppClock}回合/我{myClock}回合", ownHp, oppHp, tauntHp, oppDamage,
            danger, burst, oppClock, myDamage, myClock, AutopsyAttack(opp),
            boardIds, mustKillIds, setups, own.BaseMana, hand, opp.DeckZone.Count, game.Turn, mustKill);
    }

    private static int[] TwoLayerRoots(BotAction[] moves, int[] ranked, int count)
    {
        var keys = new HashSet<(int Source, int Target, int Choice)>();
        var kept = new List<int>(count);
        var alternate = new List<int>();
        foreach (int i in ranked)
        {
            var a = moves[i];
            if (a.Type != PlayerTaskType.PLAY_CARD || keys.Add((a.Source, a.Target, a.ChooseOne))) kept.Add(i);
            else alternate.Add(i);
            if (kept.Count == count) break;
        }
        kept.AddRange(alternate.Take(count - kept.Count));
        return kept.ToArray();
    }

    private static readonly string[] TwoLayerDefensiveTerms =
        ["restore", "heal", "armor", "freeze", "destroy", "silence", "transform", "return", "all minions", "all enemies", "enemy minions"];

    private static bool TwoLayerDefensivePlay(PlayerTask task)
    {
        if (task.PlayerTaskType != PlayerTaskType.PLAY_CARD || task.Source == null) return false;
        if (task.Source is Minion { HasTaunt: true }) return true;
        if (task.Source.Card.Type != CardType.SPELL) return false;
        string description = task.Source.Card.Text ?? "";
        if (task.ActionTarget is Minion target && target.Controller != task.Controller &&
            description.Contains("damage", StringComparison.OrdinalIgnoreCase)) return true;
        return TwoLayerDefensiveTerms.Any(term => description.Contains(term, StringComparison.OrdinalIgnoreCase));
    }

    private static bool TwoLayerAttack(PlayerTask task) =>
        task.PlayerTaskType is PlayerTaskType.MINION_ATTACK or PlayerTaskType.HERO_ATTACK;

    private static bool IsAttackHeroPower(string id) => id is "HERO_10bp" or "HERO_10bp2" or "CS2_017" or "AT_132_DRUID";

    private static string HeroPowerId(PlayerTask task) => (task.Source ?? task.Controller.Hero.HeroPower).Card.Id;

    private static bool UsableAttackHeroPower(PlayerTask task) =>
        task.PlayerTaskType == PlayerTaskType.HERO_POWER && IsAttackHeroPower(HeroPowerId(task)) &&
        !task.Controller.HeroPowerDisabled && task.Controller.Hero.NumAttacksThisTurn == 0 &&
        !task.Controller.Hero.IsFrozen;

    private static PlayerTask ProtectableAttackPower(PlayerTask[] legal, IEnumerable<int> ranked)
    {
        if (!legal.Any(task => task.PlayerTaskType == PlayerTaskType.HERO_ATTACK)) return null;
        return ranked.Select(i => legal[i]).FirstOrDefault(UsableAttackHeroPower);
    }

    private static void ProtectTwoLayerRoots(PlayerTask[] legal, BotAction[] moves, int[] ranked, int[] active,
        TurnSituation situation, TwoLayerDeckPlan plan, bool trailingHp = false)
    {
        var protectedRoots = new HashSet<int>();
        var playKeys = new HashSet<(int, int, int)>();
        var setupIds = new HashSet<string>(StringComparer.Ordinal);
        var attackPower = trailingHp ? TryV7Simulation(() => ProtectableAttackPower(legal, ranked)) : null;
        if (attackPower != null) protectedRoots.Add(Array.IndexOf(legal, attackPower));
        int limit = Math.Min(attackPower == null ? 2 : 3, active.Length);
        if (situation != null && protectedRoots.Count < limit)
        {
            bool stabilize = situation.PrimaryIntent == TurnIntent.Stabilize;
            int highest = legal[0].Controller.Opponent.BoardZone.Where(ActiveMinion)
                .Select(m => m.AttackDamage).DefaultIfEmpty().Max();
            foreach (int index in ranked)
            {
                var task = legal[index];
                var move = moves[index];
                bool protect = stabilize
                    ? TwoLayerDefensivePlay(task) || (TwoLayerAttack(task) &&
                        task.ActionTarget is Minion target && target.AttackDamage == highest)
                    : plan != null && move.Type == PlayerTaskType.PLAY_CARD && task.Source is { } card &&
                        situation.AffordableSetupIds.Contains(card.Card.Id) &&
                        plan.SetupCards.Any(s => s.CardId == card.Card.Id && s.ProtectInTopM && s.InWindow(situation.StartBaseMana)) &&
                        setupIds.Add(card.Card.Id);
                if (!protect || (move.Type == PlayerTaskType.PLAY_CARD &&
                    !playKeys.Add((move.Source, move.Target, move.ChooseOne)))) continue;
                protectedRoots.Add(index);
                if (protectedRoots.Count == limit) break;
            }
        }
        var activeSet = active.ToHashSet();
        var replace = ranked.Reverse().Where(i => activeSet.Contains(i) && !protectedRoots.Contains(i)).ToArray();
        int slot = 0;
        foreach (int index in ranked)
            if (protectedRoots.Contains(index) && !activeSet.Contains(index))
                active[Array.IndexOf(active, replace[slot++])] = index;
        activeSet = active.ToHashSet();
        int position = 0;
        foreach (int index in ranked)
            if (activeSet.Contains(index)) active[position++] = index;
    }

    private static float[] TwoLayerRolloutLogits(float[] logits, PlayerTask[] tasks, TurnSituation situation, int rollout,
        bool trailingHp = false)
    {
        if (rollout % 2 != 1) return logits;
        var biased = situation == null ? logits : TwoLayerIntentLogits(logits, tasks, situation);
        if (!trailingHp) return biased;
        return TryV7Simulation(() =>
        {
            if (!tasks.Any(task => task.PlayerTaskType == PlayerTaskType.HERO_ATTACK)) return biased;
            var powers = Array.ConvertAll(tasks, UsableAttackHeroPower);
            if (!powers.Contains(true)) return biased;
            var attackBias = ReferenceEquals(biased, logits) ? (float[])logits.Clone() : biased;
            for (int i = 0; i < tasks.Length; i++)
            {
                if (powers[i]) attackBias[i] += 1.8f;
                else if (tasks[i].PlayerTaskType == PlayerTaskType.HERO_ATTACK) attackBias[i] -= 1.4f;
            }
            return attackBias;
        }) ?? biased;
    }

    private static float[] TwoLayerIntentLogits(float[] logits, PlayerTask[] tasks, TurnSituation situation)
    {
        var intent = situation.PrimaryIntent;
        if (intent == TurnIntent.PushFace ||
            (intent == TurnIntent.Stabilize && !situation.OppBoardLethalDanger && situation.OppClock > 2) ||
            (intent == TurnIntent.ControlBoard && situation.StartOppMustKillIds.Count == 0) ||
            (intent == TurnIntent.SetupValue && situation.AffordableSetupIds.Count == 0)) return logits;
        var biased = (float[])logits.Clone();
        var enemy = tasks[0].Controller.Opponent;
        int highest = enemy.BoardZone.Where(ActiveMinion).Select(m => m.AttackDamage).DefaultIfEmpty().Max();
        for (int i = 0; i < tasks.Length; i++)
        {
            var task = tasks[i];
            var enemyTarget = task.ActionTarget is Minion m && m.Controller == enemy ? m : null;
            if (intent == TurnIntent.Stabilize)
            {
                if (TwoLayerDefensivePlay(task)) biased[i] += 1.6f;
                if (enemyTarget != null && (enemyTarget.AttackDamage == highest || enemyTarget.HasTaunt)) biased[i] += 1.4f;
                if (TwoLayerAttack(task) && task.ActionTarget == enemy.Hero && task.Source is Character source &&
                    source.AttackDamage < AutopsyHp(enemy)) biased[i] -= 0.8f;
            }
            else if (intent == TurnIntent.ControlBoard && enemyTarget != null &&
                situation.MustKillBonus.ContainsKey(enemyTarget.Card.Id)) biased[i] += 1.5f;
            else if (intent == TurnIntent.SetupValue && task.PlayerTaskType == PlayerTaskType.PLAY_CARD &&
                situation.AffordableSetupIds.Contains(task.Source.Card.Id)) biased[i] += 1.6f;
        }
        return biased;
    }

    private static bool SafeTrailingFace(FairBotState state, Controller enemy) =>
        state.Facts.OpponentSecretCount == 0 && enemy.SecretZone.Count == 0 && enemy.Hero[GameTag.IMMUNE] == 0;

    private static bool SafeTrailingFaceAttack(FairBotState state, Controller enemy) =>
        SafeTrailingFace(state, enemy) && !enemy.BoardZone.Any(m => ActiveMinion(m) && m.HasTaunt);

    private static PlayerTask TrailingHeroPower(FairBotState state)
    {
        var own = Seat(state.FingerprintGame, state.Facts.Own.PlayerId);
        if (own.RemainingMana < 1 || own.HeroPowerDisabled) return null;
        var enemy = own.Opponent;
        PlayerTask best = null;
        long bestPriority = long.MinValue;
        foreach (var task in V7SearchTasks(state))
        {
            if (task.PlayerTaskType != PlayerTaskType.HERO_POWER) continue;
            string id = HeroPowerId(task);
            long priority = id switch
            {
                "CS2_101" or "HERO_11bp" or "HERO_11bp2" or "CS2_049" when !own.BoardZone.IsFull => 0,
                "CS2_102" or "AT_132_WARRIOR" or "DS1h_292" or "HERO_05bp" or "AT_132_HUNTER" or "HERO_05bp2" => 0,
                "CS2_083b" or "AT_132_ROGUE" when own.Hero.Weapon == null => 0,
                "CS2_017" or "AT_132_DRUID" => 0,
                "HERO_10bp" or "HERO_10bp2" when UsableAttackHeroPower(task) && !own.Hero.CantAttack &&
                    SafeTrailingFaceAttack(state, enemy) => 0,
                "CS2_034" or "HERO_08bp" or "AT_132_MAGE" or "HERO_08bp2" => PingPriority(task, enemy, state,
                    id is "AT_132_MAGE" or "HERO_08bp2" ? 2 : 1),
                _ => long.MinValue
            };
            if (priority <= bestPriority) continue;
            best = task;
            bestPriority = priority;
        }
        return best;

        static long PingPriority(PlayerTask task, Controller enemy, FairBotState state, int damage)
        {
            if (task.ActionTarget is Minion target && target.Controller == enemy && ActiveMinion(target) &&
                target.Health <= damage && !target.HasDivineShield && target[GameTag.IMMUNE] == 0)
                return 1L + Math.Max(0, target.AttackDamage);
            return task.ActionTarget == enemy.Hero && SafeTrailingFace(state, enemy) ? 0 : long.MinValue;
        }
    }

    private static bool ReplayWinsInOtherWorld(FairBotState state, IReadOnlyList<BotAction> path)
    {
        foreach (var action in path)
        {
            if (state?.CanExpand != true) return false;
            var before = state;
            state = TryV7Simulation(() => before.Apply(action));
        }
        return state?.Facts.Own.PlayState == PlayState.WON;
    }

    private readonly record struct TwoLayerPlay(string CardId, bool TargetEnemyMinionDamaged,
        bool TargetEnemyHeroWithArmor, bool SynergyActive, PlayerTaskType Type = PlayerTaskType.PLAY_CARD,
        int ActionIndex = -1, bool OverwroteUnswungWeapon = false, bool PureHealOnEnemy = false,
        bool IsCombo = false, bool IsSpell = false, int ManaCost = 0);
    private readonly record struct TwoLayerScores(double ScoreA, double PlanBonus, double ThreatPenalty,
        double? ClockAdjustedA = null)
    {
        public double TotalScore => (ClockAdjustedA ?? ScoreA) + PlanBonus - ThreatPenalty;
    }

    private static TwoLayerPlay CaptureTwoLayerPlay(Game before, int actor, BotAction move)
    {
        var own = Seat(before, actor);
        var card = before.IdEntityDic[move.Source].Card.Id;
        before.IdEntityDic.TryGetValue(move.Target, out var target);
        bool synergyActive;
        try
        {
            synergyActive = card switch
            {
                "TIME_019" => AuraSpellRules.HasActive(own),
                "BE_090" => ObjectiveRules.CompletedRituals(own) > 0,
                _ => true
            };
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            synergyActive = true;
        }
        return new(card, target is Minion m && m.Controller == own.Opponent && m.Damage > 0,
            target == own.Opponent.Hero && own.Opponent.Hero.Armor > 0, synergyActive);
    }

    private static TwoLayerPlay CaptureTwoLayerBlunder(FairBotState before, int actor, BotAction move, int actionIndex,
        TwoLayerPlay play)
    {
        var game = before.FingerprintGame;
        var own = Seat(game, actor);
        var source = game.IdEntityDic[move.Source];
        var card = source.Card;
        game.IdEntityDic.TryGetValue(move.Target, out var target);
        string description = card.Text ?? "";
        bool equipsWeapon = move.Type == PlayerTaskType.PLAY_CARD ? card.Type == CardType.WEAPON
            : card.Id is "CS2_083b" or "AT_132_ROGUE";
        bool overwrites = equipsWeapon && own.Hero.Weapon is { Durability: > 0, AttackDamage: > 0 } &&
            own.Hero.NumAttacksThisTurn == 0 && !own.Hero.IsFrozen && !own.Hero.CantAttack &&
            before.Facts.OpponentSecretCount == 0 && own.Opponent.SecretZone.Count == 0;
        bool pureHeal = target is Character && target.Controller == own.Opponent &&
            (card.Id is "CATA_302" or "CS1h_001" or "AT_132_PRIEST" or "CORE_AT_055" ||
                TextHas(description, "restore") && !TextHas(description, "damage") &&
                !TextHas(description, "all") && !TextHas(description, "enemy")) &&
            !own.BoardZone.Any(m => ActiveMinion(m) && !m.IsSilenced && TextHas(m.Card.Text, "instead deal damage"));
        return play with
        {
            CardId = card.Id, Type = move.Type, ActionIndex = actionIndex,
            OverwroteUnswungWeapon = overwrites, PureHealOnEnemy = pureHeal,
            IsCombo = card.Combo || source[GameTag.COMBO] != 0 || TextHas(description, "combo:"),
            IsSpell = card.Type == CardType.SPELL, ManaCost = source.Cost
        };

        static bool TextHas(string text, string term) => text?.Contains(term, StringComparison.OrdinalIgnoreCase) == true;
    }

    private static double TwoLayerBlunderPenalty(TurnSituation sit, FairBotState beforeEnd, List<TwoLayerPlay> plays,
        bool exact, int lastActionIndex, TwoLayerDeckPlan appliedPlan)
    {
        if (plays == null) return 0;
        double penalty = plays.Any(p => p.OverwroteUnswungWeapon) ? 0.75 : 0;
        if (plays.Any(p => p.PureHealOnEnemy && !(p.Type == PlayerTaskType.PLAY_CARD && p.TargetEnemyMinionDamaged &&
            appliedPlan?.AvoidBlunderCards.Any(g => g.CardId == p.CardId && g.Condition == "never_heal_enemy_minion" &&
                g.Penalty > 0) == true))) penalty += 0.90;
        if (beforeEnd == null) return penalty;
        try
        {
            if (Seat(beforeEnd.FingerprintGame, beforeEnd.Facts.Own.PlayerId).RemainingMana < 1) return penalty;
        }
        catch (Exception error) when (error is not OutOfMemoryException) { return penalty; }
        var coins = plays.Where(p => p.Type == PlayerTaskType.PLAY_CARD && p.CardId == "GAME_005");
        if (coins.Any(p => p.ActionIndex == lastActionIndex)) return penalty + 0.80;
        if (sit.Turn <= 6 && coins.Any(coin => !plays.Any(p => p.Type == PlayerTaskType.PLAY_CARD &&
            p.IsCombo && p.ActionIndex > coin.ActionIndex))) penalty += 0.45;
        return penalty;
    }

    private static string TwoLayerBoardKey(Game game, int actor)
    {
        var key = new StringBuilder();
        foreach (var p in new[] { Seat(game, actor), Seat(game, 3 - actor) })
        {
            key.Append('|').Append(p.RemainingMana).Append(':').Append(p.BaseMana).Append(':')
                .Append(p.HeroPowerDisabled).Append(':').Append(p.HandZone.Count).Append(':')
                .Append(p.DeckZone.Count).Append(':').Append(p.SecretZone.Count);
            EntityKey(p.Hero);
            if (p.Hero.Weapon is { } weapon) EntityKey(weapon);
            foreach (var power in p.HeroPowers) EntityKey(power);
            foreach (var minion in p.BoardZone) EntityKey(minion);
            // Only the original actor's private identities are available for the cache key.
            if (p.PlayerId == actor)
                foreach (var secret in p.SecretZone) EntityKey(secret);
        }
        return key.ToString();

        void EntityKey(IPlayable entity)
        {
            key.Append(';').Append(entity.Card.Id).Append(':').Append(entity.Cost);
            if (entity is Character c)
                key.Append(':').Append(c.AttackDamage).Append(':').Append(c.Health);
            if (entity is Hero hero) key.Append(':').Append(hero.Armor);
            if (entity is Weapon weapon) key.Append(':').Append(weapon.AttackDamage).Append(':').Append(weapon.Durability)
                .Append(':').Append(PayloadRules.WeaponSpellDbfId(weapon));
            Tags(entity);
            if (entity.AppliedEnchantments != null)
                foreach (var enchant in entity.AppliedEnchantments)
                {
                    key.Append('/').Append(enchant.Card.Id);
                    Tags(enchant);
                }
        }
        void Tags(IEntity entity)
        {
            foreach (var pair in entity.NativeTags.OrderBy(t => t.Key))
                if (pair.Key is not (GameTag.ENTITY_ID or GameTag.CREATOR))
                    key.Append(',').Append((int)pair.Key).Append('=').Append(pair.Value);
        }
    }

    private static double TwoLayerThreatPenalty(TurnSituation sit, Controller own, int raw, bool exact, double planScale)
    {
        double penalty = 0;
        if (!exact && raw > 0 && sit.PrimaryIntent is TurnIntent.Stabilize or TurnIntent.ControlBoard)
        {
            int effective = Math.Max(0, raw - TwoLayerTauntHp(own)) + sit.OppHandBurstEst;
            int hp = AutopsyHp(own);
            if (effective >= hp) penalty += Math.Min(1.0, 0.12 * ((long)effective - hp + 1));
        }
        if (sit.MustKillBonus != null)
            penalty += Math.Min(1.2, own.Opponent.BoardZone.Where(m => !m.IsDead && sit.StartOppMustKillIds.Contains(m.Card.Id))
                .Sum(m => sit.MustKillBonus[m.Card.Id]));
        return (exact ? 8.0 : 0) + penalty * Math.Min(1.0, planScale * 1.5);
    }

    private static bool IsOrderFirstSetup(string id) => QuestValue.IsQuest(id) ||
        id is "END_011" or "BE_146" or "JAIL_327" or "TIME_700" or "BE_208" or "BE_221" or "BE_726" or
            "BE_085" or "TLC_817" or "TLC_460" or "TLC_602";

    private static double TwoLayerPlanBonus(TwoLayerDeckPlan plan, TurnSituation sit, Controller enemy,
        FairBotState beforeEnd, List<TwoLayerPlay> plays, bool terminal, bool exact, double planScale,
        bool blunderGuards = false, bool trailingHp = false)
    {
        double bonus = 0;
        var own = beforeEnd == null ? null : Seat(beforeEnd.FingerprintGame, 3 - enemy.PlayerId);
        if (plays != null)
        {
            var cardPlays = blunderGuards ? plays.Where(p => p.Type == PlayerTaskType.PLAY_CARD).ToList() : plays;
            var setups = plan.SetupCards.Where(s => s.InWindow(sit.StartBaseMana) &&
                (!s.RequireSafe || (!exact && !sit.OppBoardLethalDanger)) &&
                cardPlays.Any(p => p.CardId == s.CardId)).DistinctBy(s => s.CardId).ToArray();
            double SetupWeight(TwoLayerSetup s) => s.RequireSafe && sit.PrimaryIntent == TurnIntent.Stabilize ? 0.4 : 1.0;
            bonus = Math.Min(2.0, setups.Sum(s => s.Bonus * SetupWeight(s))) * planScale;
            if (setups.Length > 0 && own?.RemainingMana == 0)
                bonus += 0.20 * setups.Max(SetupWeight) * planScale;
            if (blunderGuards && cardPlays.Count > 1 && IsOrderFirstSetup(cardPlays[0].CardId) &&
                setups.Any(s => s.CardId == cardPlays[0].CardId) &&
                cardPlays.Skip(1).Any(p => !plan.SetupCards.Any(s => s.CardId == p.CardId))) bonus += 0.12 * planScale;
            foreach (var play in cardPlays)
                foreach (var guard in plan.AvoidBlunderCards)
                {
                    if (play.CardId != guard.CardId) continue;
                    bonus -= guard.Condition switch
                    {
                        "never_heal_enemy_minion" when play.TargetEnemyMinionDamaged => guard.Penalty,
                        "avoid_give_opp_resources_unless_ahead_aggro" when sit.PrimaryIntent != TurnIntent.PushFace &&
                            sit.StartOppHandCount <= 8 => guard.Penalty,
                        "avoid_burn_into_armor_when_threats_live" when play.TargetEnemyHeroWithArmor && !terminal &&
                            enemy.BoardZone.Count > 0 && sit.PrimaryIntent != TurnIntent.PushFace => guard.Penalty,
                        "hold_until_synergy_active" when !play.SynergyActive => guard.Penalty,
                        "hold_until_synergy_active" when play.CardId == "TIME_875" && sit.StartOppDeckCount > 12 &&
                            sit.Turn <= 12 && sit.PrimaryIntent != TurnIntent.PushFace => 0.35,
                        _ => 0
                    };
                }
        }
        if (!exact && own != null)
        {
            try
            {
                int idle = AutoSearchTasks(beforeEnd).Where(t => t.PlayerTaskType == PlayerTaskType.MINION_ATTACK &&
                    t.Source is Minion source && source.NumAttacksThisTurn == 0 && !source.HasStealth &&
                    t.ActionTarget is Minion target &&
                    (target.AttackDamage >= 2 || sit.MustKillBonus?.ContainsKey(target.Card.Id) == true) &&
                    ((source.IsRush && source[GameTag.NUM_TURNS_IN_PLAY] == 0) ||
                     source.AttackDamage >= target.Health || target.AttackDamage < source.Health))
                    .Select(t => t.Source.Id).Distinct().Take(2).Count();
                bonus -= 0.30 * idle;
            }
            catch (Exception e) when (e is not OutOfMemoryException) { }
            if (!trailingHp && plan.HeroPowerFloatPenalty > 0 && own.RemainingMana >= 1 && !own.HeroPowerDisabled &&
                own.HeroPowers.Any(p => !p.IsExhausted && p.Cost <= own.RemainingMana && p.Card.Id switch
                {
                    "CS2_083b" => own.Hero.Weapon == null,
                    "HERO_11bp" => !own.BoardZone.IsFull,
                    "HERO_10bp" or "CS2_101" or "CS2_034" or "DS1h_292" or "CS2_049" or
                        "CS2_102" or "CS2_017" or "HERO_08bp" or "HERO_05bp" => true,
                    _ => false
                })) bonus -= plan.HeroPowerFloatPenalty * planScale;
        }
        return bonus + planScale * (sit.PrimaryIntent switch
        {
            TurnIntent.ControlBoard or TurnIntent.Stabilize => Math.Clamp(plan.BoardControlBias * 0.08 *
                (sit.StartOppBoardAtk - AutopsyAttack(enemy)), -0.30, 0.40),
            TurnIntent.PushFace => Math.Clamp(plan.FacePushBias * 0.05 * (sit.OppEffHp - AutopsyHp(enemy)), 0.0, 0.35),
            _ => 0
        });
    }

    private sealed record TwoLayerExplanation(int Seed, int Seat, int Turn, string Deck, string OppDeck,
        string Intent, string IntentReason, string[] ChosenActions, double ScoreA, double PlanBonus,
        double ThreatPenalty, double TotalScore, string[] RawTop1Actions, double RawTop1ScoreA,
        bool FlippedFromRawA, string RationaleZh,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] float? RootGoldfishExp = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] float? ChosenGoldfishExp = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] float? RootSurvivalExp = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] float? ChosenSurvivalExp = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] float? ChosenPWinRace = null);

    private static readonly object TwoLayerExplainLock = new();
    private static readonly JsonSerializerOptions TwoLayerExplainJson = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private static void WriteTwoLayerExplanation(string path, TwoLayerExplanation explanation)
    {
        string json = JsonSerializer.Serialize(explanation, TwoLayerExplainJson);
        lock (TwoLayerExplainLock)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
            File.AppendAllText(path, json + Environment.NewLine);
        }
    }
}
