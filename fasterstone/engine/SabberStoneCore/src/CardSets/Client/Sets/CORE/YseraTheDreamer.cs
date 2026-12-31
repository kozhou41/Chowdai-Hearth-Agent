using System.Linq;
using SabberStoneCore.Actions;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Loader;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.SimpleTasks;

namespace SabberStoneCore.CardSets.Client.Sets
{
    internal static class YseraTheDreamer
    {
        internal static void Configure(Card card)
        {
            card.Implemented = true;
            card.ExcludeFromLegacyRandomPools = true;
            var dreams = new[] { "DREAM_01", "DREAM_02", "DREAM_03", "DREAM_04", "DREAM_05" }
                .Select(ClientOverlay.Snapshot).ToArray();
            foreach (var dream in dreams) dream.UseBehaviourFrom(Cards.FromId(dream.Id));
            card.Power = new Power { PowerTask = new CustomTask((g, c, s, t, stack) => {
                foreach (var dream in dreams)
                    Generic.AddHandPhase(c, Entity.FromCard(c, dream,
                        new EntityData { [GameTag.DISPLAYED_CREATOR] = s.Id }));
            }) };
        }
    }
}
