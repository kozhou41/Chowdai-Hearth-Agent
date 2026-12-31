using System.Collections.Generic;
using System.Linq;
using SabberStoneCore.Actions;
using SabberStoneCore.Auras;
using SabberStoneCore.EffectSystem;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks;
using SabberStoneCore.Tasks.SimpleTasks;
using SabberStoneCore.Triggers;

namespace SabberStoneCore.CardSets.Client.Sets
{
    internal static class PastCorruptedEffects
    {
        private static readonly OfflinePoolFilter Secret = OfflinePoolFilter.Discover(type: CardType.SPELL, keyword: GameTag.SECRET);

        [OfflinePool("DMF_105t", 61292)]
        private static PoolRequirement[] RingTossPools() => new[] {
            new PoolRequirement("secret", Secret, new[] { "MAGE" }, destination: PoolDestination.Other)
        };

        internal static void Configure(Card card)
        {
            card.Implemented = true;
            card.ExcludeFromLegacyRandomPools = true;
            switch (card.Id)
            {
                case "DMF_054t":
                    card.Power = new Power { PowerTask = new CustomTask((game, owner, source, target, stack) =>
                    {
                        var drawn = new EffectContext(game, owner.Id, source.Id).DrawWhere(candidate => candidate.Card.Type == CardType.MINION);
                        if (drawn?.Zone == owner.HandZone)
                            Generic.AddEnchantmentBlock(game, Cards.FromId("DMF_054e"), (IPlayable)source, drawn);
                    }) };
                    break;
                case "DMF_054e":
                    card.Power = new Power { Enchant = new Enchant(Effects.ReduceCost(2)) };
                    break;
                case "DMF_061t":
                    card.Power = new Power { PowerTask = ComplexTask.Create(new SummonTask("DMF_061t2", side: SummonSide.RIGHT), new DrawTask()) };
                    break;
                case "DMF_082t":
                    card.Power = new Power { Aura = new Aura(AuraType.BOARD_EXCEPT_SOURCE, Effects.Attack_N(1)) };
                    break;
                case "DMF_090t":
                    card.Power = new Power { PowerTask = new CustomTask((game, owner, source, target, stack) =>
                    {
                        var buff = Cards.FromId("DMF_090e");
                        foreach (var beast in owner.HandZone.GetAll(candidate => candidate.Card.Type == CardType.MINION && candidate.Card.IsRace(Race.BEAST)))
                            Generic.AddEnchantmentBlock(game, buff, (IPlayable)source, beast);
                    }) };
                    break;
                case "DMF_090e":
                    card.Power = new Power { Enchant = new Enchant(Effects.Attack_N(2), Effects.Health_N(2)) };
                    break;
                case "DMF_101t":
                    ConfigureDamage(card, 12, minionOnly: true);
                    break;
                case "DMF_105t":
                    card.Power = new Power { PowerTask = new DecisionSpellTask("client/DMF_105t/v1",
                        new DiscoverThenContinueTask(Secret, recipeDbfId: card.AssetId),
                        CastChosenSecret,
                        new DiscoverThenContinueTask(Secret, recipeDbfId: card.AssetId),
                        CastChosenSecret) };
                    break;
                case "DMF_117t":
                    card.Power = new Power
                    {
                        PowerTask = DestroyRandomEnemies(2),
                        Trigger = Corrupt(new CustomTask((game, owner, source, played, stack) =>
                            Generic.ChangeEntityBlock(owner, (IPlayable)source, Cards.FromId("DMF_117t2"), false)))
                    };
                    break;
                case "DMF_117t2":
                    card.Power = new Power { PowerTask = DestroyRandomEnemies(3) };
                    break;
                case "DMF_118t":
                    card.Power = new Power { PowerTask = new CustomTask((game, owner, source, target, stack) =>
                    {
                        var deck = owner.Opponent.DeckZone;
                        for (int i = 0; i < 5 && deck.Count != 0; i++)
                            RemoveFromDeck.Process(game, owner, source, deck.TopCard, stack);
                    }) };
                    break;
                case "DMF_124t":
                    card.Power = new Power { Trigger = Corrupt(new CustomTask((game, owner, source, played, stack) =>
                        Generic.AddEnchantmentBlock(game, Cards.FromId("CATA_139te"), (IPlayable)source,
                            (IPlayable)source))) };
                    break;
                case "DMF_163t":
                    card.Power = new Power { PowerTask = new CustomTask((game, owner, source, target, stack) =>
                    {
                        int copies = owner.BoardZone.FreeSpace;
                        for (int i = 0; i < copies && !owner.BoardZone.IsFull; i++)
                            CopyClown.Process(game, owner, source, target, stack);
                    }) };
                    break;
                case "DMF_174t":
                    ConfigureDamage(card, 4, minionOnly: false);
                    break;
            }
        }

        private static readonly ISimpleTask RemoveFromDeck = new MoveToGraveYard(EntityType.TARGET, destroy: true);
        private static readonly ISimpleTask CopyClown = new SummonCopyTask(EntityType.SOURCE, side: SummonSide.RIGHT);

        private static readonly ISimpleTask CastChosenSecret = new CustomTask((game, owner, source, target, stack) =>
        {
            var secret = stack.Playables?.FirstOrDefault();
            if (secret == null) return;
            stack.Playables.Clear();
            Generic.RemoveFromZone(owner, secret);
            AutoPlayRules.Play(secret, source);
        });

        private static void ConfigureDamage(Card card, int damage, bool minionOnly)
        {
            var requirements = new Dictionary<PlayReq, int> { [PlayReq.REQ_TARGET_IF_AVAILABLE] = 0 };
            if (minionOnly) requirements.Add(PlayReq.REQ_MINION_TARGET, 0);
            card.SetPlayRequirements(requirements);
            card.Power = new Power { PowerTask = new DamageTask(damage, EntityType.TARGET) };
        }

        private static Trigger Corrupt(ISimpleTask effect) => new Trigger(TriggerType.AFTER_PLAY_CARD)
        {
            TriggerActivation = TriggerActivation.HAND,
            TriggerSource = TriggerSource.FRIENDLY,
            SingleTask = new CustomTask((game, owner, source, played, stack) =>
            {
                if (played != null && ((IPlayable)source).Zone == owner.HandZone
                    && played[GameTag.TAG_LAST_KNOWN_COST_IN_HAND] > ((IPlayable)source).Cost)
                    effect.Process(game, owner, source, played, stack);
            })
        };

        private static ISimpleTask DestroyRandomEnemies(int count) => new CustomTask((game, owner, source, target, stack) =>
        {
            var context = new EffectContext(game, owner.Id, source.Id);
            foreach (var minion in context.SampleDistinct(owner.Opponent.BoardZone.Interactable, count))
                minion.Destroy();
        });
    }
}
