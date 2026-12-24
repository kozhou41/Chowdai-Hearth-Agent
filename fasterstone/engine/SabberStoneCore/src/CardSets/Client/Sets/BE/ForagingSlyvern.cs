using SabberStoneCore.Actions;
using SabberStoneCore.Enchants;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.SimpleTasks;

namespace SabberStoneCore.CardSets.Client.Sets
{
    internal static class ForagingSlyvern
    {
        internal const int DbfId = 134936;
        internal static void Configure(Card card)
        {
            card.Implemented = true;
            card.ExcludeFromLegacyRandomPools = true;
            // Judgment can copy infinite Attack. Snapshot it once, then resolve draws through lethal.
            card.Power = new Power { DeathrattleTask = new CustomTask((g, c, s, t, stack) =>
                Generic.DrawRepeated(c, ((Minion)s).AttackDamage)) };
        }

    }
}
