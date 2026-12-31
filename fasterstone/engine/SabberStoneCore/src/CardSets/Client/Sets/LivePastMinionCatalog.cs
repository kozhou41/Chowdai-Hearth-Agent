using System;
using System.Collections.Generic;
using System.Linq;
using SabberStoneCore.Actions;
using SabberStoneCore.Conditions;
using SabberStoneCore.EffectSystem;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.SimpleTasks;
using SabberStoneCore.Triggers;

namespace SabberStoneCore.CardSets.Client.Sets
{
    // Lookup-only retail definitions. Never enumerate these for deck building or generation.
    internal static class LivePastMinionCatalog
    {
        private static readonly Dictionary<string, Card> Printed = new Dictionary<string, Card>(StringComparer.Ordinal);
        private static readonly Dictionary<int, Card> Assets = new Dictionary<int, Card>();
        internal static IEnumerable<Card> Definitions => Printed.Values;
        internal static Card ByAsset(int id) => Assets.TryGetValue(id, out var card) ? card : null;
        internal static Card ById(string id) => id switch {
            "CATA_550t2" or "CATA_550t3" or "CATA_550t4" => Cards.FromId("CATA_550t"),
            _ => Printed.TryGetValue(id, out var card) ? card : null
        };

        static LivePastMinionCatalog()
        {
            // Synthetic dbfIds are reserved for local enchantments, never offered as playables.
            Buff("SCH_232e", 2000232, new Enchant(Effects.Attack_N(1), Effects.TauntEff));
            Buff("GDB_860e", 2000860, new Enchant(ATK.Effect(EffectOperator.MUL, 2)));
            Buff("TOY_823e1", 2008231, new Enchant(Effects.Lifesteal));
            Buff("TOY_823e2", 2008232, new Enchant(new Effect(GameTag.REBORN, EffectOperator.SET, 1)));
            Buff("TOY_823e3", 2008233, new Enchant(Effects.Rush));
            Buff("VAC_927e", 2000927, new Enchant(Effects.Attack_N(1)) { IsOneTurnEffect = true });

            // These two appeared in the anomaly log as board summons from TIME_711.
            var stunner = MinionCard("BT_711", 56528, "Blackjack Stunner",
                "Battlecry: If you control a Secret, return a minion to its owner's hand. It costs (2) more.",
                1, 2, 2, CardClass.ROGUE, Race.INVALID, Rarity.RARE, GameTag.BATTLECRY,
                new Power { PowerTask = new CustomTask((g, c, s, t, stack) => {
                    if (t is Minion target && c.SecretZone.Any(secret => secret.Card.IsSecret) &&
                        Generic.ReturnToHandBlock(target.Controller, target))
                        CostRules.AddModifier(target, EffectOperator.ADD, 2);
                }) });
            stunner.SetPlayRequirements(new Dictionary<PlayReq, int> {
                [PlayReq.REQ_MINION_TARGET] = 0, [PlayReq.REQ_TARGET_IF_AVAILABLE_AND_MINIMUM_FRIENDLY_SECRETS] = 1
            });
            // The legacy minimum counts Quests in the same zone. Only Secrets enable this target.
            stunner.TargetingAvailabilityPredicate = (c, _) => c.SecretZone.Any(secret => secret.Card.IsSecret);
            MinionCard("DMF_122", 61682, "Mystery Winner", "Battlecry: Discover a Secret.",
                1, 2, 1, CardClass.HUNTER, Race.DRAENEI, Rarity.COMMON, GameTag.BATTLECRY,
                new Power { PowerTask = new CustomTask((g, c, s, t, stack) => {
                    var pool = Cards.RandomPool(g, PoolDestination.Hand, s);
                    var own = pool.Legacy ? pool.All.Where(card => card.IsSecret && card.Class == c.HeroClass).ToArray()
                        : pool.Secrets(c.HeroClass);
                    var options = own.Count > 0 ? own : pool.All.Where(card => card.IsSecret).ToArray();
                    if (options.Count == 0) return;
                    var offers = options.ChooseNElements(3, g.Random);
                    g.OnRandomHappened(true);
                    new EffectContext(g, c.Id, s.Id, stack: stack).Discover(offers);
                }) }, new Tag(GameTag.DISCOVER, 1));

            MinionCard("SCH_232", 58973, "Crimson Hothead", "Spellburst: Gain +1 Attack and Taunt.",
                4, 3, 6, CardClass.NEUTRAL, Race.DRAGON, Rarity.COMMON, GameTag.SPELLBURST, Burst("SCH_232e"));
            MinionCard("GDB_860", 111180, "Starscale Constellar", "Spellburst: Double this minion's Attack.",
                5, 4, 7, CardClass.NEUTRAL, Race.DRAGON, Rarity.COMMON, GameTag.SPELLBURST, Burst("GDB_860e"));
            MinionCard("TTN_715", 97575, "Time-Lost Protodrake", "Taunt. When you draw this, add a random Dragon to your hand.",
                4, 4, 5, CardClass.NEUTRAL, Race.DRAGON, Rarity.COMMON, GameTag.TAUNT,
                new Power { TopdeckTask = new CustomTask((g, c, s, t, stack) => {
                    var pool = Cards.RandomPool(g, PoolDestination.Hand, s);
                    var dragons = pool.All.Where(card => card.Type == CardType.MINION && card.IsRace(Race.DRAGON)).ToArray();
                    if (dragons.Length == 0) return;
                    var chosen = dragons[g.Random.Next(dragons.Length)];
                    g.OnRandomHappened(true);
                    Generic.AddHandPhase(c, Entity.FromCard(c, chosen, new EntityData { [GameTag.DISPLAYED_CREATOR] = s.Id }));
                }) });
            MinionCard("TOY_823", 104633, "Rainbow Seamstress",
                "Battlecry: If your deck started with a Blood, Frost, or Unholy card, gain Lifesteal, Reborn, or Rush respectively.",
                3, 3, 3, CardClass.DEATHKNIGHT, Race.UNDEAD, Rarity.EPIC, GameTag.BATTLECRY,
                new Power { PowerTask = new CustomTask((g, c, s, t, stack) => {
                    if (!(s is Minion m) || m.IsDead) return;
                    var runes = RuneRules.FromCards(c.DeckCards);
                    if (runes.Blood > 0) Generic.AddEnchantmentBlock(g, ById("TOY_823e1"), m, m);
                    if (runes.Frost > 0) Generic.AddEnchantmentBlock(g, ById("TOY_823e2"), m, m);
                    if (runes.Unholy > 0) Generic.AddEnchantmentBlock(g, ById("TOY_823e3"), m, m);
                }) });
            MinionCard("VAC_927", 106584, "Adrenaline Fiend", "After a friendly Pirate attacks, give your hero +1 Attack this turn.",
                2, 2, 2, CardClass.DEMONHUNTER, Race.DEMON, Rarity.COMMON, GameTag.TRIGGER_VISUAL,
                new Power { Trigger = new Trigger(TriggerType.AFTER_ATTACK) {
                    TriggerSource = TriggerSource.MINIONS, Condition = SelfCondition.IsRace(Race.PIRATE),
                    SingleTask = new AddEnchantmentTask("VAC_927e", EntityType.HERO)
                } }, new Tag((GameTag)2522, 1));
        }

        private static Power Burst(string buff) => new Power { Trigger = new Trigger(TriggerType.AFTER_CAST) {
            TriggerSource = TriggerSource.FRIENDLY, RemoveAfterTriggered = true,
            SingleTask = new CustomTask((g, c, s, t, stack) => {
                if (!(s is Minion m) || m.Zone != c.BoardZone || m.IsDead || m.IsSilenced || m[GameTag.SPELLBURST] == 0) return;
                m[GameTag.SPELLBURST] = 0;
                Generic.AddEnchantmentBlock(g, ById(buff), m, m);
            })
        } };

        private static void Buff(string id, int dbf, Enchant enchant) =>
            Define(id, dbf, id, "", CardType.ENCHANTMENT, new Power { Enchant = enchant });

        private static Card MinionCard(string id, int dbf, string name, string text, int cost, int atk, int health,
            CardClass cls, Race race, Rarity rarity, GameTag keyword, Power power, params Tag[] additional) =>
            Define(id, dbf, name, text, CardType.MINION, power, new[] {
                new Tag(GameTag.COST, cost), new Tag(GameTag.ATK, atk), new Tag(GameTag.HEALTH, health),
                new Tag(GameTag.CLASS, (int)cls), new Tag(GameTag.CARDRACE, (int)race),
                new Tag(GameTag.RARITY, (int)rarity), new Tag(GameTag.COLLECTIBLE, 1), new Tag(keyword, 1)
            }.Concat(additional).ToArray());

        private static Card Define(string id, int dbf, string name, string text, CardType type, Power power, params Tag[] tags)
        {
            var printed = new[] { new Tag(GameTag.CARDNAME, name), new Tag(GameTag.CARDTEXT, text),
                new Tag(GameTag.CARDTYPE, (int)type) }.Concat(tags).ToArray();
            var card = new Card(id, dbf, printed, new Dictionary<PlayReq, int>(), Array.Empty<string>(), Array.Empty<Tag>()) {
                Implemented = true, ExcludeFromLegacyRandomPools = true, Power = power
            };
            Printed.Add(id, card);
            Assets.Add(dbf, card);
            return card;
        }
    }
}
