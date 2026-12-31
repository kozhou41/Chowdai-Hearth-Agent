using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private sealed record ShadowInput(JsonElement Id, string Kind, AdvisorRequest Before,
        string ChosenCardId = "", int SourceEntityId = 0, int TargetEntityId = 0,
        int Position = -1, int ChooseOne = -1);

    public static int LiveShadowAudit()
    {
        var output = Console.Out;
        Console.SetOut(Console.Error);
        var meta = ExperimentMeta.Load("black-empire");
        while (Console.ReadLine() is string line)
        {
            object id = null;
            var warnings = new List<string>();
            bool usedFallback = false;
            try
            {
                using var doc = JsonDocument.Parse(line);
                if (doc.RootElement.TryGetProperty("id", out var key)) id = key.Clone();
                var input = doc.RootElement.Deserialize<ShadowInput>(AdvisorJsonOpts);
                var result = ShadowStep(input, meta, warnings, ref usedFallback);
                output.WriteLine(JsonSerializer.Serialize(result));
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                output.WriteLine(JsonSerializer.Serialize(new { id, ok = false, error = ex.ToString(),
                    usedFallback, warnings, legalFound = false, legalCount = 0, awaitingChoice = false }));
            }
        }
        return 0;
    }

    private static object ShadowStep(ShadowInput input, ExperimentMeta meta, List<string> warnings, ref bool usedFallback)
    {
        var before = input.Before ?? throw new ArgumentException("Missing before");
        var liveIds = new Dictionary<int, int>();
        var game = BuildLiveSnapshot(before, meta, warnings, out _, liveIds);
        var own = game.Player1;
        var enemy = game.Player2;
        int Live(IPlayable card) => card == null ? 0 : liveIds.GetValueOrDefault(card.Id);
        object Board(Controller player) => player.BoardZone.Select(m => new {
            liveId = Live(m), cardId = m.Card.Id, atk = m.AttackDamage, hp = m.Health,
            maxHp = m.BaseHealth, damage = m.Damage, taunt = m.HasTaunt,
            divineShield = m.HasDivineShield, reborn = m[GameTag.REBORN] != 0,
            frozen = m.IsFrozen, stealth = m.HasStealth, silenced = m.IsSilenced,
            dormant = m[GameTag.DORMANT] > 0 ? Math.Max(1, DormantRules.TurnsRemaining(m)) : 0
        }).ToArray();
        object Hero(Controller p) => new {
            hp = p.Hero.Health, maxHp = p.Hero.BaseHealth, armor = p.Hero.Armor,
            atk = p.Hero.AttackDamage, manaAvail = p.RemainingMana, corpses = p[GameTag.CORPSES],
            fatigue = p.Hero.Fatigue, dead = p.Hero.IsDead
        };
        var discount = (GameTag)31161; // CthunRules' controller ledger, even without a C'Thun in hand.
        object Summary() {
            int mask = CthunRules.Progress(own);
            return new {
                ownHero = Hero(own), enemyHero = Hero(enemy), ownBoard = Board(own), enemyBoard = Board(enemy),
                ownHandCount = own.HandZone.Count, enemyHandCount = enemy.HandZone.Count,
                ownCthunProgress = new { mask, count = System.Numerics.BitOperations.PopCount((uint)mask) },
                ownCthunDiscount = own[discount], gameState = game.State.ToString()
            };
        }

        var initial = Summary();
        bool legalFound = true, ok = true;
        int legalCount = 0;
        switch (input.Kind)
        {
            case "snapshot_only": break;
            case "cthun_ability":
                int source = CthunSourceId(game, liveIds, before.ChoiceSource,
                    before.ChoiceSourceEntityId > 0 ? before.ChoiceSourceEntityId : input.SourceEntityId);
                IPlayable target = null;
                if (input.TargetEntityId > 0)
                {
                    var simId = liveIds.FirstOrDefault(p => p.Value == input.TargetEntityId).Key;
                    if (!game.IdEntityDic.TryGetValue(simId, out var entity) || entity is not IPlayable playable)
                        throw new ArgumentException("Unknown ability target");
                    target = playable;
                }
                ok = SimulateCthunChoice(game, before.ChoiceSource, source, input.ChosenCardId, target);
                break;
            case "target_choice":
                if (input.TargetEntityId <= 0 || !liveIds.ContainsValue(input.TargetEntityId))
                    throw new ArgumentException("Unknown choice target");
                ok = TrySimulateTargetChoice(game, liveIds, input.TargetEntityId,
                    before.ChoiceSource, before.ChoiceEffect, before.ChoiceSourceEntityId, out usedFallback, out var choiceError);
                if (choiceError != null) throw new InvalidOperationException("Target simulation failed", choiceError);
                break;
            default:
                var type = input.Kind switch {
                    "play_card" => PlayerTaskType.PLAY_CARD,
                    "minion_attack" => PlayerTaskType.MINION_ATTACK,
                    "hero_attack" => PlayerTaskType.HERO_ATTACK,
                    "hero_power" => PlayerTaskType.HERO_POWER,
                    "activate_location" => PlayerTaskType.ACTIVATE_LOCATION,
                    "activate_old_god" => PlayerTaskType.ACTIVATE_OLD_GOD,
                    _ => throw new ArgumentException("Unknown shadow kind: " + input.Kind)
                };
                var options = own.Options();
                legalCount = options.Count;
                bool activation = type == PlayerTaskType.ACTIVATE_OLD_GOD;
                int Source(PlayerTask t) => type switch {
                    PlayerTaskType.HERO_ATTACK => Live(own.Hero),
                    PlayerTaskType.HERO_POWER => Live(t.Source ?? own.Hero.HeroPower),
                    _ => Live(t.Source)
                };
                bool TargetMatches(PlayerTask t) => input.TargetEntityId == 0
                    ? t.ActionTarget == null : Live(t.ActionTarget) == input.TargetEntityId;
                var matches = options.Where(t => t.PlayerTaskType == type && input.SourceEntityId > 0
                    && Source(t) == input.SourceEntityId
                    && (activation || TargetMatches(t))
                    && (activation || input.ChooseOne < 0 || t.ChooseOne == input.ChooseOne + 1));
                var task = matches.FirstOrDefault(t => input.Position < 0 || t is not PlayCardTask play
                    || play.ZonePosition == input.Position) ?? matches.FirstOrDefault();
                legalFound = task != null;
                if (legalFound) ok = game.Process(task);
                // Retail folds the ability and target into PLAY. Options exposes them as decisions.
                if (ok && activation && legalFound)
                {
                    var catalog = OldGodRules.Catalog(task.Source.Card.Id);
                    string ability = !string.IsNullOrEmpty(input.ChosenCardId) ? input.ChosenCardId
                        : catalog.ElementAtOrDefault(input.ChooseOne);
                    if (ability == "BE_013t3") ability = "BE_013t6";
                    if (string.IsNullOrEmpty(ability) && input.ChooseOne >= 0) legalFound = false;
                    if (!string.IsNullOrEmpty(ability))
                    {
                        int pick = own.Choice?.Choices.FirstOrDefault(n => game.IdEntityDic[n].Card.Id == ability) ?? 0;
                        legalFound = pick > 0;
                        if (legalFound) ok = StepSimTask(game, ChooseTask.Pick(own, pick));
                        if (ok && legalFound && input.TargetEntityId > 0)
                        {
                            int targetId = own.Choice?.Choices.FirstOrDefault(n => liveIds.GetValueOrDefault(n) == input.TargetEntityId) ?? 0;
                            legalFound = targetId > 0;
                            if (legalFound) ok = StepSimTask(game, ChooseTask.Pick(own, targetId));
                        }
                    }
                }
                break;
        }

        // Include the reconstructed baseline so aura drift is not attributed to the action.
        var result = new Dictionary<string, object> {
            ["id"] = input.Id, ["ok"] = ok, ["error"] = ok ? null : "Simulation returned false",
            ["legalFound"] = legalFound, ["legalCount"] = legalCount,
            ["awaitingChoice"] = own.Choice != null || enemy.Choice != null,
            ["usedFallback"] = usedFallback, ["warnings"] = warnings, ["initial"] = initial };
        foreach (var field in JsonSerializer.SerializeToElement(Summary()).EnumerateObject())
            result.Add(field.Name, field.Value);
        return result;
    }
}
