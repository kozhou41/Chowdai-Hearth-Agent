using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using SabberStoneCore.CardSets.Client;
using SabberStoneCore.Enchants;
using SabberStoneCore.EffectSystem;
using SabberStoneCore.Enums;
using SabberStoneCore.Loader;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks;
using SabberStoneCore.Tasks.SimpleTasks;

namespace SabberStoneCore.Actions
{
    public static class AssembleRules
    {
        // Pinned CardTextBuilder and TextUtils.ParseTextForCraftableSplit consume these dbfIds.
        public const GameTag FirstHalf = (GameTag)4572;
        public const GameTag SecondHalf = (GameTag)4573;
        public static OfflinePoolFilter Pool => OfflinePoolFilter.Random(type: CardType.MINION);

        private static readonly IReadOnlyDictionary<string, (string Token, int Count,
            Action<Game, Controller, IEntity, IPlayable, TaskStack> Run)> SummonPayloads =
            new Dictionary<string, (string, int, Action<Game, Controller, IEntity, IPlayable, TaskStack>)>(StringComparer.Ordinal) {
                ["CORE_EX1_110"] = ("EX1_110t", 1, SummonBaine),
                ["CORE_AV_337"] = ("AV_337t", 2, SummonCubs),
                ["TLC_225"] = ("TLC_249", 1, SummonCinder),
                ["TLC_237"] = ("TLC_237t", 4, SummonHatchlings),
                ["EDR_492"] = ("EDR_492t", 3, SummonDucklings),
                ["JAIL_440"] = ("HERO_11bpt", 2, SummonGhouls),
                ["CATA_476"] = ("CATA_476t", 1, SummonBronzeDragon),
                ["CORE_GVG_114"] = (null, 1, SummonLegendary),
                ["CORE_BOT_256"] = (null, 1, SummonHandSize),
                ["BE_349"] = ("BE_349t", 2, SummonRushers),
                ["BE_873"] = ("BE_873t", 3, SummonShredclaws),
                ["CATA_528"] = ("CATA_528t", 1, SummonNaga),
                ["CORE_EX1_131"] = ("EX1_131t", 1, SummonBandit),
                ["CORE_OG_031"] = ("OG_031a", 1, SummonElemental),
                ["FIR_901"] = ("FIR_901t", 2, SummonDragons),
                ["BE_270"] = ("CS2_033", 1, SummonWaterElemental),
                ["TLC_232"] = ("TLC_237t", 3, SummonNextHatchlings),
                ["TLC_429"] = ("TLC_429t", 2, SummonMurlocs),
                ["TLC_443"] = ("TLC_443t", 1, SummonBeast),
                ["TLC_833"] = ("TLC_903t", 1, SummonGrub),
            };

        internal static IEnumerable<(string Key, Action<Game, Controller, IEntity, IPlayable, TaskStack> Run)> SummonRecipes =>
            SummonPayloads.Select(p => ("assemble/summon-payload/" + p.Key + "/v1", p.Value.Run));

        internal static Action<Game, Controller, IEntity, IPlayable, TaskStack> SummonCallback(Card card) =>
            SummonPayloads.TryGetValue(card.Id, out var recipe) ? recipe.Run : null;

        private static void SummonBaine(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("CORE_EX1_110", g, c, s);
        private static void SummonCubs(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("CORE_AV_337", g, c, s);
        private static void SummonCinder(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("TLC_225", g, c, s);
        private static void SummonHatchlings(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("TLC_237", g, c, s);
        private static void SummonDucklings(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("EDR_492", g, c, s);
        private static void SummonGhouls(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("JAIL_440", g, c, s);
        private static void SummonBronzeDragon(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("CATA_476", g, c, s);

        private static void SummonRushers(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("BE_349", g, c, s);
        private static void SummonShredclaws(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("BE_873", g, c, s);
        private static void SummonNaga(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("CATA_528", g, c, s);
        private static void SummonBandit(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("CORE_EX1_131", g, c, s);
        private static void SummonElemental(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("CORE_OG_031", g, c, s);
        private static void SummonDragons(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("FIR_901", g, c, s);
        private static void SummonWaterElemental(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("BE_270", g, c, s);
        private static void SummonNextHatchlings(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("TLC_232", g, c, s);
        private static void SummonMurlocs(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("TLC_429", g, c, s);
        private static void SummonBeast(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("TLC_443", g, c, s);
        private static void SummonGrub(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack) => ExecuteSummonPayload("TLC_833", g, c, s);

        private static void SummonLegendary(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack)
        {
            if (c.BoardZone.IsFull) return;
            // Use Sneed's normal match-pool roll, but place the result relative to the selected upper half.
            var roll = new TaskStack { Number = EffectContext.DeathrattlePosition(c, s) + 1 };
            if (new RandomMinionTask(GameTag.RARITY, (int)Rarity.LEGENDARY).Process(g, c, s, t, roll) == TaskState.COMPLETE)
                new SummonTask(SummonSide.NUMBER).Process(g, c, s, t, roll);
        }

        private static void SummonHandSize(Game g, Controller c, IEntity s, IPlayable t, TaskStack stack)
        {
            if (c.BoardZone.IsFull) return;
            var ctx = new EffectContext(g, c.Id, s.Id, stack: new TaskStack { Number = c.HandZone.Count });
            var chosen = ctx.PickRandomCard(B14H4CorePools.Minion(), PoolCostBinding.StackNumber, recipeDbfId: 129846);
            if (chosen != null) ctx.Summon(chosen.Id, EffectContext.DeathrattlePosition(c, s));
        }

        private static void ExecuteSummonPayload(string payloadId, Game game, Controller controller, IEntity source)
        {
            var recipe = SummonPayloads[payloadId];
            // Core Cairne carries a pinned 5/5 Baine definition, separate from the legacy token.
            var token = payloadId == "CORE_EX1_110" ? ((SummonTask)Cards.FromId(payloadId).Power.DeathrattleTask).Card : Cards.FromId(recipe.Token);
            int position = EffectContext.DeathrattlePosition(controller, source);
            for (int i = 0; i < recipe.Count && !controller.BoardZone.IsFull; i++)
                new SummonTask(SummonSide.NUMBER, token).Process(game, controller, source, null,
                    new TaskStack { Number = position + i + 1 });
        }

        public static void Configure(Card card)
        {
            card.Implemented = true;
            card.ExcludeFromLegacyRandomPools = true;
            string recipe = card.Id;
            int dbfId = card.AssetId;
            var steps = new ISimpleTask[] {
                new CustomTask((g, c, s, t, stack) => {
                    stack.Number = stack.Number1 = 0;
                    if (recipe == "BE_087")
                        for (int i = 0; i < 2; i++) new SummonTask("BE_087t").Process(g, c, s, t, stack);
                }),
                new DiscoverThenContinueTask((g, c, s, stack) => DonorOffers(g, c, s, recipe, dbfId, stack)),
                new DiscoverThenContinueTask(HalfOffers),
                new CustomTask((g, c, s, t, stack) => Finish(g, c, s, stack, recipe))
            };
            var task = card.Type == CardType.SPELL
                ? (ISimpleTask)new DecisionSpellTask("assemble/" + recipe + "/v1", steps)
                : new DecisionBattlecryTask("assemble/" + recipe + "/v1", steps);
            // The decision-play boundary owns suspension; Combo eligibility is checked before offers.
            card.Power = new Power { PowerTask = task };
        }

        public static bool PrimaryMatches(Card card, string recipe, CardClass heroClass)
        {
            if (card?.Type != CardType.MINION || !AssembleCatalog.Supports(card)) return false;
            if (recipe == "BE_004") return CardSets.Client.Sets.Rajh.Supports(card);
            bool own = card.Class == CardClass.NEUTRAL || CardClassRules.IsAllowedInDeck(card, heroClass);
            if (recipe == "BE_702")
                return card.Class != CardClass.NEUTRAL && !CardClassRules.IsAllowedInDeck(card, heroClass);
            if (recipe == "BE_257") return card.Class != CardClass.NEUTRAL && CardClassRules.IsAllowedInDeck(card, CardClass.MAGE);
            if (!own) return false;
            switch (recipe)
            {
                case "BE_044": return card.Cost == 4;
                case "BE_262": return card.Cost == 1;
                case "BE_045": return card.Cost <= 3;
                case "BE_229": return AssembleCatalog.HasOwnerEnd(card);
                case "BE_553": return card.IsRace(Race.MECHANICAL);
                case "BE_571": return AssembleCatalog.HasDeathrattle(card);
                case "BE_740": return card.Taunt;
                case "BE_851": return card.IsRace(Race.BEAST);
                default: return true;
            }
        }

        public static bool DonorMatches(Card body, Card donor, string recipe, CardClass heroClass)
        {
            if (recipe == "BE_004") return body.Id != donor.Id && CardSets.Client.Sets.Rajh.Supports(donor)
                && (Changes(body, donor, true) || Changes(body, donor, false));
            if (donor?.Type != CardType.MINION || !AssembleCatalog.Supports(donor) || body.Id == donor.Id
                || donor.Class != CardClass.NEUTRAL && !CardClassRules.IsAllowedInDeck(donor, heroClass)) return false;
            bool cost = recipe == "BE_045" ? donor.Cost >= 5 : body.Cost >= 9
                ? donor.Cost >= 8 && donor.Cost <= 10 : donor.Cost >= body.Cost && donor.Cost <= body.Cost + 2;
            return cost && (Changes(body, donor, true) || Changes(body, donor, false));
        }

        private static bool Changes(Card body, Card donor, bool top) =>
            AssembleCatalog.NormalizedHalf(body, top) != AssembleCatalog.NormalizedHalf(donor, top);

        private static readonly Lazy<HashSet<(int, OfflinePoolFilter)>> DeclaredPools =
            new Lazy<HashSet<(int, OfflinePoolFilter)>>(() => new HashSet<(int, OfflinePoolFilter)>(
                OfflinePoolDeclarations.Cards.SelectMany(c => c.Pools.Select(p => (c.DbfId, p.Filter)))));
        private static readonly ConditionalWeakTable<IReadOnlyList<Card>,
            ConcurrentDictionary<(string, CardClass), OfferTable>> OfferTables =
            new ConditionalWeakTable<IReadOnlyList<Card>, ConcurrentDictionary<(string, CardClass), OfferTable>>();

        private sealed class OfferTable
        {
            internal readonly Card[] Candidates, Primaries;
            internal readonly Dictionary<Card, Card[]> Donors = new Dictionary<Card, Card[]>();

            internal OfferTable(IReadOnlyList<Card> pool, string recipe, CardClass heroClass)
            {
                Candidates = pool.Where(AssembleCatalog.Supports).ToArray();
                var primaries = new List<Card>();
                foreach (var body in Candidates)
                {
                    if (!PrimaryMatches(body, recipe, heroClass)) continue;
                    var donors = Candidates.Where(d => DonorMatches(body, d, recipe, heroClass)).ToArray();
                    if (donors.Length == 0) continue;
                    primaries.Add(body);
                    Donors[body] = donors;
                }
                Primaries = primaries.ToArray();
            }
        }

        private static OfferTable Table(Game game, Controller controller, string recipe, int sourceDbfId)
        {
            var pool = recipe == "BE_004" ? CardSets.Client.Sets.Rajh.Pool : Pool;
            if (!DeclaredPools.Value.Contains((sourceDbfId, pool)))
                throw new InvalidOperationException("Assemble requires its declared offline pool.");
            var heroClass = controller.HeroClass;
            var candidates = OfflineCardPools.Candidates(game, heroClass, pool, sourceDbfId, PoolDestination.Other);
            return OfferTables.GetOrCreateValue(candidates).GetOrAdd((recipe, heroClass),
                key => new OfferTable(candidates, key.Item1, key.Item2));
        }

        public static Card[] Candidates(Game game, Controller controller, string recipe, int sourceDbfId) =>
            (Card[])Table(game, controller, recipe, sourceDbfId).Candidates.Clone();

        private static Card[] DonorOffers(Game game, Controller controller, IEntity source, string recipe, int dbfId, TaskStack stack)
        {
            if (recipe == "BE_702" && !controller.IsComboActive) return Array.Empty<Card>();
            var heroClass = controller.HeroClass;
            var table = Table(game, controller, recipe, dbfId);
            var primaries = table.Primaries;
            if (primaries.Length == 0) return Array.Empty<Card>();
            var body = primaries[game.Random.Next(primaries.Length)];
            var generated = Entity.FromCard(controller, body, new EntityData {
                [GameTag.CREATOR] = source.Id, [GameTag.DISPLAYED_CREATOR] = source.Id,
                [Generic.PrivateDecisionOfferTag] = controller.PlayerId
            }, controller.SetasideZone);
            // Save an entity reference, never a hidden definition's dbfId in the decision frame.
            stack.Number = generated.Id;
            // The core assumption grants the body first; these newer card-specific records grant the finished card.
            if (recipe != "BE_004" && recipe != "BE_851" && recipe != "BE_553" && recipe != "BE_702")
            {
                stack.Number1 = generated.Id;
                Generic.AddHandPhase(controller, controller.SetasideZone.Remove(generated));
            }
            // Hand entry can run game rules before the donor draw.
            if (heroClass != controller.HeroClass)
                return TakeTwo(game, table.Candidates.Where(d => DonorMatches(body, d, recipe, controller.HeroClass)).ToArray());
            return TakeTwo(game, table.Donors[body]);
        }

        internal static Card[] TakeTwo(Game game, Card[] candidates)
        {
            if (candidates.Length == 0) return Array.Empty<Card>();
            int first = game.Random.Next(candidates.Length);
            if (candidates.Length == 1) return new[] { candidates[first] };
            int second = game.Random.Next(candidates.Length - 1);
            return new[] { candidates[first], candidates[second < first ? second : second + 1] };
        }
        internal static Card[] Take(Game game, List<Card> candidates, int count)
        {
            var result = new List<Card>();
            while (candidates.Count != 0 && result.Count < count)
            {
                int index = game.Random.Next(candidates.Count);
                result.Add(candidates[index]); candidates.RemoveAt(index);
            }
            return result.ToArray();
        }

        private static Card[] HalfOffers(Game game, Controller controller, IEntity source, TaskStack stack)
        {
            var donor = stack.Playables?.LastOrDefault()?.Card;
            if (stack.Number <= 0 || donor == null) return Array.Empty<Card>();
            var body = game.IdEntityDic[stack.Number].Card;
            bool top = Changes(body, donor, true), bottom = Changes(body, donor, false);
            if (top)
            {
                var first = AssembleCatalog.AssembleOffer(body, donor, body);
                return bottom ? new[] { first, AssembleCatalog.AssembleOffer(body, body, donor) } : new[] { first };
            }
            return bottom ? new[] { AssembleCatalog.AssembleOffer(body, body, donor) } : Array.Empty<Card>();
        }

        private static void Finish(Game game, Controller controller, IEntity source, TaskStack stack, string recipe)
        {
            var definition = stack.Playables?.LastOrDefault()?.Card;
            if (recipe == "BE_004") {
                if (definition != null && definition[FirstHalf] != definition[SecondHalf])
                    BasicHeroPowerRules.InstallPassive(controller, source, definition);
                return;
            }
            IPlayable result = null;
            if (definition != null && definition[FirstHalf] != definition[SecondHalf])
            {
                using var handEntry = controller.HandZone.DeferCardStateEntry();
                if (stack.Number1 != 0)
                {
                    result = game.IdEntityDic[stack.Number1];
                    if (result.Card.Id != definition.Id) result = null;
                    else Generic.ChangeEntityBlock(controller, result, definition, false);
                }
                else
                {
                    result = Entity.FromCard(controller, definition, new EntityData {
                        [GameTag.CREATOR] = source.Id, [GameTag.DISPLAYED_CREATOR] = source.Id
                    });
                    Generic.AddHandPhase(controller, result);
                }
                if (result?.Zone == controller.HandZone)
                {
                    if (recipe == "BE_114") CostRules.AddModifier((Playable)result, EffectOperator.SUB, 2);
                    if (recipe == "BE_740") Generic.AddEnchantmentBlock(game, Cards.FromId("BE_740e"), (IPlayable)source, result);
                    if (recipe == "BE_257") Generic.AddEnchantmentBlock(game, Cards.FromId("BE_257e"), (IPlayable)source, result);
                }
            }
            if (recipe == "BE_553") new AddCardTo("BE_553t", EntityType.HAND).Process(game, controller, source, null, stack);
            if (recipe == "BE_571")
                foreach (var held in controller.HandZone.OfType<Minion>().ToArray())
                    Generic.AddEnchantmentBlock(game, Cards.FromId("BE_571e"), (IPlayable)source, held);
        }
    }
}
