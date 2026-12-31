using System.Collections.Generic;
using SabberStoneCore.Actions;
using SabberStoneCore.EffectSystem;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks;
using SabberStoneCore.Tasks.SimpleTasks;

namespace SabberStoneCore.CardSets.Client.Sets
{
    internal static class PastCorruptedAdditionalEffects
    {
        private static readonly OfflinePoolFilter SevenCostMinions =
            OfflinePoolFilter.Random(type: CardType.MINION, minCost: 7, maxCost: 7);

        [OfflinePool("DMF_186a", 61668)]
        private static PoolRequirement[] AuspiciousSpiritsPools() => new[] {
            new PoolRequirement("7-cost-minion", SevenCostMinions, new[] { "PRIEST" }, destination: PoolDestination.Summon)
        };

        private const string StageDiveBuff = "DMF_526e", MoontouchedBuff = "DMF_730e",
            NitroboostBuff = "YOP_015e", SoulFragment = "SCH_307t";

        internal static void Configure(Card card)
        {
            switch (card.Id)
            {
                case "DMF_186a":
                    card.Power = new Power { PowerTask = new CustomTask((game, player, source, target, stack) =>
                    {
                        if (player.BoardZone.IsFull) return;
                        var context = new EffectContext(game, player.Id, source.Id);
                        var summoned = context.PickRandomCard(SevenCostMinions);
                        if (summoned != null) context.Summon(summoned.Id);
                    }) };
                    break;
                case "DMF_244t":
                    card.Power = new Power { PowerTask = new SummonTask("CS2_101t", 5) };
                    break;
                case "DMF_526a":
                    card.Power = new Power { PowerTask = new CustomTask((game, player, source, target, stack) =>
                    {
                        var context = new EffectContext(game, player.Id, source.Id);
                        var drawn = context.DrawWhere(candidate =>
                            candidate is Minion && candidate.Card[GameTag.RUSH] != 0);
                        if (drawn?.Zone == player.HandZone)
                            context.GiveBuff(drawn.Id, StageDiveBuff);
                    }) };
                    break;
                case StageDiveBuff:
                    card.Power = new Power { Enchant = new Enchant(Effects.Attack_N(2), Effects.Health_N(1)) };
                    break;
                case "DMF_701t":
                    RequireTarget(card);
                    card.Power = new Power { PowerTask = ComplexTask.Create(
                        new DamageTask(4, EntityType.TARGET, spellDmg: true),
                        new DamageTask(2, EntityType.OP_MINIONS, spellDmg: true)) };
                    break;
                case "DMF_703t":
                    card.Power = new Power { PowerTask = new SummonTask("DMF_703t2", 2) };
                    break;
                case "DMF_730t":
                    card.Power = new Power { PowerTask = ComplexTask.Create(
                        new AddEnchantmentTask(MoontouchedBuff, EntityType.HERO), new ArmorTask(6)) };
                    break;
                case MoontouchedBuff:
                    card.Power = new Power { Enchant = new Enchant(Effects.Attack_N(4)) { IsOneTurnEffect = true } };
                    break;
                case "YOP_003t":
                    card.Power = new Power { PowerTask = ComplexTask.Create(
                        new AddCardTo(SoulFragment, EntityType.DECK, 2), new DrawTask()) };
                    break;
                case SoulFragment:
                    var heal = new HealTask(2, EntityType.HERO);
                    card.Power = new Power { PowerTask = heal, TopdeckTask = ComplexTask.Create(heal, new DrawTask()) };
                    break;
                case "YOP_015t":
                    RequireTarget(card, minionOnly: true);
                    card.Power = new Power { PowerTask = new CustomTask((game, player, source, target, stack) =>
                    {
                        var buff = Cards.FromId(NitroboostBuff);
                        if (target != null) Generic.AddEnchantmentBlock(game, buff, (IPlayable)source, target);
                        if (player.Hero.Weapon != null)
                            Generic.AddEnchantmentBlock(game, buff, (IPlayable)source, player.Hero.Weapon);
                    }) };
                    break;
                case NitroboostBuff:
                    card.Power = new Power { Enchant = new Enchant(Effects.Attack_N(2)) };
                    break;
            }
        }

        private static void RequireTarget(Card card, bool minionOnly = false)
        {
            var requirements = new Dictionary<PlayReq, int> { { PlayReq.REQ_TARGET_TO_PLAY, 0 } };
            if (minionOnly) requirements.Add(PlayReq.REQ_MINION_TARGET, 0);
            card.SetPlayRequirements(requirements);
        }
    }
}
