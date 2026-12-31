extern alias simulator;
using Canonical = simulator::HsSim.Canonical;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private static void VerifyMacAssemble(ExperimentMeta meta)
    {
        // Keep zero halves exactly as logged: the body supplies the missing half.
        (string Body, int First, int Second)[] observations =
        [
            ("CORE_GVG_114", 119809, 0), ("MEND_045", 0, 126698),
            ("CORE_CFM_781", 121051, 0), ("BE_855", 131432, 0),
            ("CORE_BOT_256", 123115, 0), ("EDR_971", 0, 115039),
            ("EDR_492", 123482, 0), ("TIME_051", 0, 131432)
        ];
        const string marker = "CS2_182", expensive = "CS2_200"; // 4/5 Yeti and 6-Cost Ogre
        const string drawTarget = "EDR_000";
        foreach (var (id, first, second) in observations)
        foreach (bool reverse in new[] { false, true })
        {
            var body = Cards.FromId(id);
            int a = reverse ? second : first, b = reverse ? first : second;
            var top = a == 0 ? body : Cards.FromAssetId(a);
            var bottom = b == 0 ? body : Cards.FromAssetId(b);
            string label = $"Assemble {id} {a}/{b}";
            var expected = Card.CreateAssembledCard(body, top, bottom);
            bool play = expected.Power.PowerTask != null;
            var request = new AdvisorRequest
            {
                Turn = 7, IsOwnTurn = true,
                OwnHero = new() { Class = "ROGUE", BaseMana = 10, Damage = 6 },
                EnemyHero = new() { Class = "MAGE", Damage = 6 },
                OwnDeckRemaining = [drawTarget, expensive], EnemyDeckCount = 2,
                OwnHand = [new() { EntityId = 101, CardId = marker, Cost = 4 },
                    new() { EntityId = 102, CardId = marker, Cost = 4 }],
                EnemyBoard = [Board(301), Board(302)]
            };
            if (play)
            {
                request.OwnHand = [new() { EntityId = 100, CardId = id, Cost = 1, Attack = 4, Health = 5,
                    AssembleFirstHalfDbfId = a, AssembleSecondHalfDbfId = b }, ..request.OwnHand];
            }
            else
            {
                var source = Board(201);
                source.CardId = id;
                source.AssembleFirstHalfDbfId = a;
                source.AssembleSecondHalfDbfId = b;
                source.Stealth = top.Stealth;
                source.Taunt = top.Taunt;
                source.DivineShield = top.DivineShield;
                request.OwnBoard = [Board(200), source, Board(202)];
            }

            var warnings = new List<string>();
            var live = BuildLiveSnapshot(request, meta, warnings, out _);
            Check(warnings.Count == 0, string.Join("; ", warnings));
            foreach (var g in new[] { live, live.CloneExact(), RestoreRetail372Snapshot(null, live.SaveSnapshot(), meta.Manifest) })
            {
                var c = g.Player1;
                var enemy = g.Player2;
                var m = play ? (Minion)c.HandZone[0] : (Minion)c.BoardZone[1];
                if (!play)
                {
                    var muted = g.CloneExact();
                    var copy = (Minion)muted.Player1.BoardZone[1];
                    copy.Silence();
                    Check(copy.ActivatedTrigger == null && !copy.HasDeathrattle && !copy.HasStealth &&
                        !copy.HasTaunt && !copy.HasDivineShield, "silence retained an assembled trigger or keyword");
                }
                Check(m.Card[AssembleRules.FirstHalf] == top.AssetId &&
                    m.Card[AssembleRules.SecondHalf] == bottom.AssetId, "lost ordered card definition");
                int atk = m.AttackDamage, hp = m.Health;
                if (play)
                {
                    var option = c.Options().First(t => t.PlayerTaskType == PlayerTaskType.PLAY_CARD && t.Source.Id == m.Id);
                    Check(g.Process(option), "Battlecry play");
                }
                else if (expected.Power.DeathrattleTask != null)
                {
                    m.Destroy();
                    g.DeathProcessingAndAuraUpdate();
                }
                else if (top.Id == "CORE_CFM_781")
                    Check(g.Process(MinionAttackTask.Any(c, m, enemy.Hero)), "Stealth attack");
                else if (top.Id == "BE_996")
                {
                    KillEnemy();
                    Check(bottom.Id == "BE_855" ? c.Hero.AttackDamage == atk : m.AttackDamage == 2 * atk,
                        "own-turn death did not apply the selected payload");
                    Check(g.Process(EndTurnTask.Any(c)), "opponent turn");
                    KillEnemy();
                    Check(c.Hero.AttackDamage == 0 && m.AttackDamage == (bottom.Id == "BE_855" ? atk : 2 * atk),
                        "opponent-turn death incorrectly triggered");
                    CheckState();
                    continue;
                }
                else Check(g.Process(EndTurnTask.Any(c)), "turn-end trigger");

                switch (bottom.Id)
                {
                    case "CORE_GVG_114":
                        Check(c.BoardZone.Count == 4 && c.BoardZone[2].Card.Rarity == Rarity.LEGENDARY,
                            "Legendary missing or not immediately to the right");
                        break;
                    case "TLC_480":
                        Check(enemy.BoardZone.Count == 2 && enemy.BoardZone.All(e => e.AttackDamage == 1 && e.Health == 1),
                            "enemy board not set to 1/1");
                        break;
                    case "CATA_EVENT_000":
                        Check(c.HandZone.Count == 3 && c.HandZone[2].Card[(GameTag)2247] > 0 &&
                            meta.Manifest.Past.Any(p => p.DbfId == c.HandZone[2].Card.AssetId), "missing past Colossal");
                        break;
                    case "MEND_045":
                        Check(c.HandZone.Count == 3 && c.HandZone[2].Card.IsRace(Race.DRAGON) &&
                            c.HandZone[2].Cost == Math.Max(0, c.HandZone[2].Card.Cost - 2), "missing discounted Dragon");
                        break;
                    case "CORE_CFM_781":
                        Check(c.HandZone.Count == 3 && OfflineCardPools.Candidates(g, c.HeroClass,
                            new OfflinePoolFilter(classMode: PoolClassMode.OtherClass), 120463)
                            .Contains(c.HandZone[2].Card), "missing other-class card");
                        break;
                    case "TIME_100":
                        Check(c.HandZone.Count == 2 && c.HandZone.Cast<Minion>().All(x => x.AttackDamage == 5 && x.Health == 6),
                            "attack did not buff hand");
                        break;
                    case "BE_996":
                        Check(m.AttackDamage == atk + 2 && m.Health == hp + 2 &&
                            BonusEffects.Pool.Count(k => BonusEffects.Active(m, k)) == (top.Rush ? 2 : 1),
                            "missing +2/+2 or Bonus Effect");
                        break;
                    case "CORE_BOT_256":
                        Check(c.BoardZone.Count == 4 && c.BoardZone[2].Card.Cost == 2, "hand-size summon or position");
                        break;
                    case "CATA_476":
                        Check(c.BoardZone.Count == 2 && c.BoardZone.Any(x => x.Card.Id == "CATA_476t"), "missing Dragon token");
                        break;
                    case "EDR_485":
                        Check(c.HandZone.Count == 3 && c.HandZone[2].Card.Id == drawTarget, "wrong 7+ minion draw");
                        break;
                    case "EDR_971":
                        Check(c.Hero.Health == 27 && enemy.Hero.Health == 27, "both heroes should heal for 3");
                        break;
                    case "EDR_492":
                        Check(c.BoardZone.Count == 5 && c.BoardZone.Skip(1).Take(3).All(x => x.Card.Id == "EDR_492t"),
                            "missing death-position Ducklings");
                        break;
                    default: throw new InvalidOperationException(label + ": missing payload check");
                }

                CheckState();

                void CheckState()
                {
                    var restored = RestoreRetail372Snapshot(null, g.SaveSnapshot(), meta.Manifest);
                    Check(Canonical.State(g.CloneExact(history: true)) == Canonical.State(restored),
                        "post-resolution clone/snapshot state mismatch");
                }

                void KillEnemy()
                {
                    ((Minion)enemy.BoardZone[0]).Destroy();
                    g.DeathProcessingAndAuraUpdate();
                }
            }

            void Check(bool value, string reason)
            {
                if (!value) throw new InvalidOperationException($"{label}: {reason}");
            }
        }
        Console.WriteLine("advisor-live-smoke: Mac Assemble 8 live + 8 reversed recipes x 3 branches passed");

        static LiveBoardEntityDto Board(int entityId) => new()
            { EntityId = entityId, CardId = marker, Attack = 4, Health = 5, NumTurnsInPlay = 2 };
    }
}
