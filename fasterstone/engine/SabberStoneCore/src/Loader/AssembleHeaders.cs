using System.Collections.Generic;
using System.Linq;
using SabberStoneCore.Actions;
using SabberStoneCore.CardSets.Client;
using SabberStoneCore.CardSets.Client.Sets;
using SabberStoneCore.Enums;
using SabberStoneCore.EffectSystem;
using SabberStoneCore.Enchants;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks;
using SabberStoneCore.Tasks.SimpleTasks;
using SabberStoneCore.Triggers;

namespace SabberStoneCore.Loader
{
    public static partial class AssembleCatalog
    {
        private static ISimpleTask Gated(string id, ISimpleTask payload, bool death = false)
        {
            if (death && id == "TLC_226") return Cards.FromId(id).Power.DeathrattleTask;
            if (!death && (id == "BE_550" || id == "DINO_434")) return Cards.FromId(id).Power.PowerTask;
            if (death != (id is "BE_749" or "JAIL_328" or "JAIL_912")) return payload;
            return Headers.TryGetValue(id, out var prefix)
                ? StateTaskList.Chain(prefix, new EnqueueNumberTask(payload)) : payload;
        }

        // Prefixes compute the number of independent executions. EnqueueNumberTask
        // captures the selected payload even if the source transforms before it runs.
        private static readonly ISimpleTask HeaderTask = new CustomTask(ResolveHeader);
        internal static readonly IReadOnlyDictionary<string, ISimpleTask> Headers =
            new[] {
                "BE_264", "BE_270", "BE_997", "CATA_483", "CORE_BAR_313", "CORE_BT_480",
                "CORE_LOE_039", "CORE_RLK_066", "CORE_RLK_814", "DINO_138", "DINO_404",
                "EDR_014", "EDR_457", "END_015", "END_019", "FIR_901",
                "FIR_956", "FIR_961", "JAIL_379", "JAIL_462", "TIME_019", "TIME_021", "TIME_037",
                "TIME_062", "TIME_213", "TLC_226", "TLC_429", "TLC_903",
                "BE_749", "JAIL_328", "JAIL_912"
            }.ToDictionary(id => id, _ => HeaderTask, System.StringComparer.Ordinal);

        private static void ResolveHeader(Game game, Controller controller, IEntity source, IPlayable target, TaskStack stack)
        {
            string id = Cards.FromAssetId(((IPlayable)source).Card[AssembleRules.FirstHalf])?.Id;
            if (id == null) { stack.Number = 0; return; }
            stack.Number = Activations(id, game, controller, source, target, stack);
        }

        private static void AddRandomDiscoverOffer(Game g, Controller c, IEntity s, Card[] offers)
        {
            if (offers == null || offers.Length == 0) return;
            var chosen = offers[g.Random.Next(offers.Length)];
            var generated = Entity.FromCard(c, chosen, new EntityData {
                [GameTag.DISPLAYED_CREATOR] = s.Id
            });
            Generic.AddHandPhase(c, generated);
        }

        private static void DiscoverPayload(Game g, Controller c, IEntity s, TaskStack stack, string id)
        {
            bool canOpen = c == g.CurrentPlayer && g.Player1.Choice == null && g.Player2.Choice == null;
            var ctx = new EffectContext(g, c.Id, s.Id, stack: stack);
            if (id == "CORE_LOE_039")
            {
                if (canOpen) ctx.Discover(CoreCostPools.Mech(), recipeDbfId: 86548);
                else AddRandomDiscoverOffer(g, c, s, OfflineCardPools.SampleDistinct(g, CoreCostPools.Mech(), c.HeroClass,
                    s.Card.AssetId, PoolDestination.Hand, OfflineCardPools.PrintedClassMask(s.Card)));
                return;
            }
            if (id == "CORE_RLK_066")
            {
                if (canOpen) ctx.Discover(OfflinePoolDeclarations.BloodRuneCard(), recipeDbfId: 111320);
                else AddRandomDiscoverOffer(g, c, s, OfflineCardPools.SampleDistinct(g, OfflinePoolDeclarations.BloodRuneCard(), c.HeroClass,
                    s.Card.AssetId, PoolDestination.Hand, OfflineCardPools.PrintedClassMask(s.Card)));
                return;
            }
            if (id == "TIME_013")
            {
                var offers = TimeTravelPastPools.Offers(g, c, s, "TIME_013", "nature");
                if (offers.Length == 0) offers = TimeTravelPastPools.Offers(g, c, s, "TIME_013", "fallback", CardClass.SHAMAN);
                if (canOpen) TimeTravelPastPools.Open(g, c, s, offers);
                else AddRandomDiscoverOffer(g, c, s, offers);
                return;
            }
            stack ??= new TaskStack();
            stack.Number = c.RemainingMana;
            if (canOpen)
            {
                ctx = new EffectContext(g, c.Id, s.Id, stack: stack);
                ctx.Discover(TheLostCityPools.ScavengerCard(), costBinding: PoolCostBinding.StackNumber, recipeDbfId: 118192);
                return;
            }
            var candidates = OfflineCardPools.Candidates(g, c.HeroClass, TheLostCityPools.ScavengerCard(), s.Card.AssetId,
                PoolDestination.Hand, OfflineCardPools.PrintedClassMask(s.Card)).Where(card => card.Cost == c.RemainingMana).ToList();
            AddRandomDiscoverOffer(g, c, s, AssembleRules.Take(g, candidates, 3).ToArray());
        }

        internal static readonly IReadOnlyDictionary<string, ISimpleTask> SplitRecipes =
            new Dictionary<string, ISimpleTask>(System.StringComparer.Ordinal) {
                ["BE_264"] = EffectContext.Task(ctx => {
                    var chosen = ctx.PickRandomCard(BEPools.OutcastCard(), recipeDbfId: 130785);
                    return chosen == null ? TaskState.COMPLETE : ctx.AddToHand(chosen.Id);
                }),
                ["BE_734"] = new CustomTask((g,c,s,t,stack) => {
                    if (s is not Minion ooze || ooze.Zone != c.BoardZone || ooze.IsDead) return;
                    ooze[GameTag.TAG_SCRIPT_DATA_NUM_1]++;
                    var prototype = Cards.FromId("BE_734").Power.Trigger;
                    bool registered = g.Triggers.Any(trigger => trigger.SourceId == ooze.Id && trigger.Type == TriggerType.TURN_END
                        && ReferenceEquals(trigger.Condition, prototype.Condition) && ReferenceEquals(trigger.SingleTask, prototype.SingleTask));
                    if (!registered)
                        new Trigger(TriggerType.TURN_END) {
                            RemoveAfterTriggered = true,
                            EitherTurn = true,
                            Condition = prototype.Condition,
                            SingleTask = prototype.SingleTask
                        }.Activate(ooze, asAncillary: ooze.ActivatedTrigger != null);
                }),
                ["BE_749"] = new CustomTask((g,c,s,t,stack) => {
                    var ctx = new EffectContext(g,c.Id,s.Id,stack: stack);
                    foreach (int id in ctx.FriendlyMinionIds) ctx.GiveBuff(id, "BE_749e");
                }),
                ["BE_997"] = new CustomTask((g,c,s,t,stack) => {
                    var chosen = new EffectContext(g,c.Id,s.Id,stack: stack)
                        .PickRandomCard(BEHistoryExtPools.Spell(), recipeDbfId: 132135);
                    if (chosen == null) return;
                    new EffectContext(g,c.Id,s.Id).AddToHand(chosen.Id);
                    new EffectContext(g,c.Opponent.Id,s.Id).AddToHand(chosen.Id);
                }),
                ["CATA_483"] = new SummonCopyTask(EntityType.SOURCE, side: SummonSide.RIGHT),
                ["CATA_723"] = new CustomTask((g,c,s,t,stack) => {
                    var ctx = new EffectContext(g,c.Id,s.Id,stack: stack);
                    int position = EffectContext.DeathrattlePosition(c,s);
                    for (int i = 0; i < 2; i++) {
                        var chosen = ctx.PickRandomCard(OfflinePoolDeclarations.FourCostMinion(), recipeDbfId: 122641);
                        if (chosen != null) ctx.Summon(chosen.Id, position++);
                    }
                }),
                ["CATA_487"] = new AddEnchantmentTask("CATA_487e", EntityType.SOURCE),
                ["CORE_BAR_313"] = new AddEnchantmentTask("BAR_313e", EntityType.SOURCE),
                ["CORE_BT_480"] = new DrawTask(),
                ["CORE_LOE_039"] = new CustomTask((g,c,s,t,stack) => DiscoverPayload(g,c,s,stack,"CORE_LOE_039")),
                ["CORE_RLK_066"] = new CustomTask((g,c,s,t,stack) => DiscoverPayload(g,c,s,stack,"CORE_RLK_066")),
                ["CORE_RLK_814"] = new AddEnchantmentTask("RLK_814e", EntityType.SOURCE),
                ["DINO_130"] = new CustomTask((g,c,s,t,stack) => {
                    var ctx = new EffectContext(g,c.Id,s.Id,stack: stack);
                    ctx.Summon("DINO_130t", EffectContext.DeathrattlePosition(c,s));
                    foreach (int id in ctx.FriendlyMinionIds) ctx.GiveBuff(id, "DINO_130e");
                }),
                ["DINO_138"] = new CustomTask((g,c,s,t,stack) => {
                    var enemies = c.Opponent.BoardZone.Interactable.Where(m => !m.IsDead).ToArray();
                    if (enemies.Length == 0) return;
                    foreach (var minion in new[] { enemies.First(), enemies.Last() }.Distinct())
                        Generic.DamageCharFunc((IPlayable)s, minion, 6, false);
                }),
                ["DINO_404"] = new ApplyEffectTask(EntityType.MINIONS_NOSOURCE, Effects.Rush),
                ["EDR_014"] = new CustomTask((g,c,s,t,stack) => {
                    var pool = c.Opponent.BoardZone.GetAll();
                    if (pool.Length == 0) return;
                    foreach (var enemy in new EffectContext(g,c.Id,s.Id,stack: stack).SampleDistinct(pool, 2))
                        new AttackTask(EntityType.SOURCE, EntityType.TARGET).Process(g,c,s,enemy,stack);
                }),
                ["EDR_457"] = new WeaponTask("EDR_457t"),
                ["END_019"] = new AddEnchantmentTask("END_019e", EntityType.SOURCE),
                ["FIR_956"] = ComplexTask.Create(new AddEnchantmentTask("FIR_956e", EntityType.HERO), new ArmorTask(6)),
                ["FIR_961"] = ComplexTask.Create(new SetGameTagTask(GameTag.DIVINE_SHIELD, 1, EntityType.SOURCE),
                    new SetGameTagTask(GameTag.LIFESTEAL, 1, EntityType.SOURCE)),
                ["JAIL_328"] = new CustomTask((g,c,s,t,stack) => {
                    var chosen = new EffectContext(g,c.Id,s.Id,stack: stack)
                        .PickRandomCard(OfflinePoolDeclarations.PaladinCard(), recipeDbfId: 126618);
                    if (chosen != null) {
                        var generated = Entity.FromCard(c, chosen);
                        generated[GameTag.DISPLAYED_CREATOR] = s.Id;
                        generated.Cost -= 2; Generic.AddHandPhase(c, generated);
                    }
                }),
                ["JAIL_912"] = new CustomTask((g,c,s,t,stack) => {
                    var chosen = new EffectContext(g,c.Id,s.Id,stack: stack)
                        .PickRandomCard(EscapeFromVioletHoldPools.SixCostMinion(), recipeDbfId: 124079);
                    if (chosen != null) new EffectContext(g,c.Id,s.Id,stack:stack)
                        .Summon(chosen.Id, EffectContext.DeathrattlePosition(c,s));
                }),
                ["JAIL_379"] = SplitHits.Inline(5, ComplexTask.DamageRandomTargets(1, EntityType.OP_MINIONS, 1), deathProcessing: false),
                ["JAIL_462"] = new CustomTask((g,c,s,t,stack) => { if (s is Minion self && self.Zone == c.BoardZone) self.HasCharge = true; }),
                ["TIME_019"] = new DamageTask(3, EntityType.ENEMIES),
                ["TIME_021"] = new AddEnchantmentTask("BE_784e", EntityType.HERO),
                ["TIME_037"] = new CustomTask((g,c,s,t,stack) => {
                    var ctx = new EffectContext(g,c.Id,s.Id,stack: stack);
                    foreach (var m in c.HandZone.OfType<Minion>().ToArray()) ctx.GiveBuff(m.Id, "TIME_037e");
                }),
                ["TIME_062"] = ComplexTask.Create(new SetGameTagTask(GameTag.TAUNT, 1, EntityType.SOURCE),
                    new SetGameTagTask(GameTag.DIVINE_SHIELD, 1, EntityType.SOURCE)),
                ["TIME_213"] = new CustomTask((g,c,s,t,stack) => {
                    foreach (var effect in Effects.AttackHealth_N(1)) effect.ApplyTo((IPlayable)s);
                    new EffectContext(g,c.Id,s.Id,stack: stack).Draw();
                }),
                ["TLC_226"] = new SummonCopyTask(EntityType.SOURCE, side: SummonSide.RIGHT),
                ["TLC_903"] = new AddEnchantmentTask("TLC_903e", EntityType.HERO),
                ["TIME_013"] = new CustomTask((g,c,s,t,stack) => DiscoverPayload(g,c,s,stack,"TIME_013")),
                ["TLC_461"] = new CustomTask((g,c,s,t,stack) => DiscoverPayload(g,c,s,stack,"TLC_461"))
            };

        private static int Activations(string id, Game game, Controller c, IEntity source, IPlayable target, TaskStack stack)
        {
            var actor = (IPlayable)source;
            int count = 1;
            switch (id)
            {
                case "BE_270":
                    count = 0;
                    for (int i = 0; i < 2; i++)
                    {
                        bool room = !c.HandZone.IsFull;
                        var card = Generic.Draw(c);
                        if (room && card != null && card is not Minion) count++;
                    }
                    break;
                case "BE_749":
                    var ctx = new EffectContext(game, c.Id, source.Id, stack: stack);
                    int position = EffectContext.DeathrattlePosition(c, source);
                    for (int i = 0; i < 2; i++)
                    {
                        var chosen = ctx.PickRandomCard(OfflinePoolDeclarations.OneCostMinion(), recipeDbfId: 131157);
                        if (chosen == null) continue;
                        int summoned = ctx.Summon(chosen.Id, System.Math.Min(position, c.BoardZone.SlotCount));
                        if (summoned != 0 && game.IdEntityDic[summoned].Zone == c.BoardZone)
                            position = game.IdEntityDic[summoned].ZonePosition + 1;
                    }
                    break;
                case "BE_997":
                    if (target == null || game.HistoryFacts.Query.LatestHandEntry(target.Id)?.SourceId == source.Id)
                        return 0;
                    break;
                case "JAIL_379":
                    var spells = c.DeckZone.Where(p => p is Spell).ToArray();
                    if (spells.Length == 0) return 0;
                    var chosenSpell = spells[game.Random.Next(spells.Length)];
                    game.OnRandomHappened(true);
                    Generic.RevealCardBlock(actor, chosenSpell);
                    if (chosenSpell.Cost < 5) return 0;
                    break;
                case "JAIL_462":
                    var draws = new EffectContext(game, c.Id, source.Id, stack: stack);
                    var first = draws.DrawEntity();
                    var second = draws.DrawEntity();
                    if (first is not Minion || second is not Minion) return 0;
                    break;
                case "CORE_LOE_039":
                    if (!LegacyPoweredUpRules.AnotherMech(actor)) return 0;
                    break;
                case "BE_264": case "CORE_BT_480": case "TIME_021":
                    if (!OutcastRules.PlayedFromEdge(actor)) return 0;
                    break;
                case "DINO_138": case "DINO_404": case "END_015": case "TLC_226": case "TLC_429": case "TLC_903":
                    count = KindredRules.BeginMatchedClause(actor);
                    break;
                case "JAIL_328":
                    if (c.DeckZone.Any(p => p.Card.Class == CardClass.NEUTRAL)) return 0;
                    break;
                case "CORE_RLK_066":
                    if (!CorpseRules.TrySpend(c, 1)) return 0;
                    break;
                case "JAIL_912":
                    new EffectContext(game, c.Id, source.Id).Heal(c.Hero.Id, 6);
                    break;
                case "TIME_037":
                    ComplexTask.DrawFromDeck(1, Conditions.SelfCondition.IsMinion)
                        .Process(game, c, source, null, new TaskStack());
                    break;
                default:
                    if (!PoweredUp.MatchesClause(id, actor)) return 0;
                    break;
            }
            return count;
        }
    }
}
