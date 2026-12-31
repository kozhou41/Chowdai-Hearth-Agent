extern alias simulator;
using System.Runtime.CompilerServices;
using Canonical = simulator::HsSim.Canonical;
using SabberStoneCore.Actions;
using SabberStoneCore.Config;
using SabberStoneCore.Enchants;
using SabberStoneCore.EffectSystem;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Decisions;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    // Exercise retail card rules in the offline simulator.
    private static void VerifyRetail372(ExperimentMeta meta)
    {
        const string treasureFiend = "BE_EVENT_103", firstCorrupted = "BE_EVENT_104",
            fallenHorusath = "BE_EVENT_105", arcaneSeal = "BE_EVENT_106",
            remnant = "BE_EVENT_107", whispers = "BE_EVENT_108";
        const string titanBane = "BE_784", improvisor = "JAIL_321",
            aqir = "BE_721", brute = "BE_085t", yeti = "CS2_182", crocolisk = "CS2_120";
        const string fanatic = "BE_013t5", summonAbility = "BE_013t4";
        Assert(Cards.FromId(arcaneSeal).Cost == 5, "Arcane Seal should cost 5 Mana");
        VerifyChefDruid();
        VerifyShamanDecks();
        VerifySmartRewindChoice();
        VerifyTaughtMarkOfTheWild();

        VerifyLiveHuskRevive();
        VerifyLiveDeathwing();
        VerifyMacMinions();
        VerifyMacAssemble(meta);
        VerifyFatigueLethal();
        VerifySampledHandLock();

        void VerifySampledHandLock()
        {
            var request = Request("PRIEST", [Hand("EDR_526")], []);
            request.EnemyDeckCount = 0;
            var live = Build(request);
            Entity.FromCard(live.Player2, Cards.FromId(yeti), zone: live.Player2.HandZone);
            var masked = Fair(live);
            var root = masked.FingerprintGame;
            var slot = root.Player2.HandZone.Single();
            Assert(slot is Unknown, "Renferal fixture needs a masked hand slot");
            Play(root, root.Player1.HandZone.Single().Id);
            var original = slot.AppliedEnchantments.Single(e => e.Card.Id == "EDR_526e");
            var sampled = masked.Determinize([yeti], 9710128).FingerprintGame;
            Assert(sampled.Player2.HandZone.Single().Id == slot.Id, "sampling changed the locked slot's id");

            Play(live, live.Player1.HandZone.Single().Id);
            foreach (var branch in new[] { sampled.CloneExact(history: true), sampled, Restore(live) })
            {
                var card = branch.Player2.HandZone.Single();
                var actor = card.AppliedEnchantments?.SingleOrDefault(e => e.Card.Id == "EDR_526e");
                Assert(card.Card.Id == yeti && card[GameTag.CANT_PLAY] == 1 &&
                    actor != null && branch.IdEntityDic[actor.Id] == actor &&
                    actor.Target == card && actor.ActivatedTrigger != null,
                    "sampled card lost its hand lock");
                Assert(branch.Process(EndTurnTask.Any(branch.Player1)) && card[GameTag.CANT_PLAY] == 1,
                    "Renferal expired on the caster's turn");
                Assert(branch.Process(EndTurnTask.Any(branch.Player2)) && card[GameTag.CANT_PLAY] == 0 &&
                    !card.AppliedEnchantments.Contains(actor) && actor.ActivatedTrigger == null,
                    "Renferal did not detach at the owner's turn end");
            }
            var exit = masked.Determinize([yeti], 9710128).FingerprintGame;
            var held = exit.Player2.HandZone.Single();
            var lockActor = (Enchantment)exit.IdEntityDic[original.Id];
            exit.Player2.SetasideZone.Add(exit.Player2.HandZone.Remove(held));
            Assert(!held.AppliedEnchantments.Contains(lockActor) && lockActor.ActivatedTrigger == null,
                "leaving the sampled hand did not cancel expiry");
            Assert(original.Target == slot && slot.AppliedEnchantments.Contains(original) && original.ActivatedTrigger != null,
                "reply expiry mutated the masked parent");
        }

        void VerifyFatigueLethal()
        {
            AdvisorRequest Fixture(int hp)
            {
                var req = Request("DEMONHUNTER", [Hand(yeti)], [crocolisk]);
                req.OwnHero.BaseMana = 0;
                req.EnemyDeckCount = 0;
                req.EnemyHero.Fatigue = 2;
                req.EnemyHero.Damage = 30 - hp;
                return req;
            }

            void Fast(Game game, PlayerTaskType? expected = null, bool direct = false)
            {
                var legal = Legal(game, 0).ToArray();
                int index = V7Lethal(game, 1, legal, 15, deterministicSearch: true);
                Assert(game.State == State.RUNNING && game.CurrentPlayer == game.Player1, "fast probe mutated root");
                if (expected == null) Assert(index == -1, "unexpected fast fatigue lethal");
                else
                {
                    Assert(index >= 0 && legal[index].PlayerTaskType == expected &&
                        (expected != PlayerTaskType.MINION_ATTACK || legal[index].Target == game.Player2.Hero),
                        $"expected {expected} for fatigue lethal, got index {index}");
                    Assert(game.Process(legal[index]), "fatigue first action failed");
                    if (!direct && expected == PlayerTaskType.MINION_ATTACK)
                    {
                        Assert(game.State == State.RUNNING && game.Player2.Hero.Health == 3, "expected fatigue setup");
                        Assert(game.Process(EndTurnTask.Any(game.Player1)), "post-attack pass failed");
                    }
                    Assert(game.State == State.COMPLETE && Winner(game) == 1, "fast fatigue replay did not win");
                }
            }

            var pass = Build(Fixture(3));
            Assert(LethalBound.Plausible(Fair(pass).Facts), "root fatigue pass pruned");
            Assert(LethalJob.ImmediateActions(Fair(pass))[0].Type == PlayerTaskType.END_TURN, "fatigue pass delayed");
            Fast(pass, PlayerTaskType.END_TURN);

            var attack = Fixture(6);
            attack.OwnBoard = [new() { EntityId = 201, CardId = yeti, Attack = 3, Health = 3 }];
            var board = Build(attack);
            Assert(LethalBound.Plausible(Fair(board).Facts), "attack plus fatigue pruned");
            Fast(board, PlayerTaskType.MINION_ATTACK);
            attack.EnemyHero.Damage = 28;
            attack.OwnBoard[0].Attack = 4;
            attack.OwnBoard[0].Health = 5;
            var direct = Build(attack);
            Assert(LethalJob.ImmediateActions(Fair(direct))[0].Type == PlayerTaskType.MINION_ATTACK,
                "immediate pass displaced direct face lethal");
            Fast(direct, PlayerTaskType.MINION_ATTACK, direct: true);

            var mac = Fixture(6);
            mac.Turn = 14;
            mac.WeWentFirst = false;
            mac.OwnHero.BaseMana = 7;
            mac.EnemyHero.Class = "WARLOCK";
            mac.OwnHand = new[] { "BE_204", "CORE_BT_187", "BE_014", "TLC_249", "FIR_902" }
                .Select((id, i) => Hand(id, 100 + i)).ToArray();
            mac.OwnBoard = [Board("EDR_840t", 200)];
            mac.OwnBoard[0].Exhausted = true;
            mac.EnemyBoard = [Board("CORE_SCH_713", 300), Board(fanatic, 301), Board(fanatic, 302), Board("JAIL_EVENT_100", 303)];
            mac.EnemyBoard[1].Taunt = mac.EnemyBoard[2].Taunt = true;
            var warnings = new List<string>();
            var liveIds = new Dictionary<int, int>();
            var game = BuildLiveSnapshot(mac, meta, warnings, out var labels, liveIds);
            Assert(warnings.Count == 0, string.Join("; ", warnings));
            Assert(LethalBound.Plausible(Fair(game).Facts), "T14 Kayn fatigue pruned");
            Fast(game);
            var trace = new AutoMatchTrace(17, null, null, null, false, false);
            var policy = new AutoStoneSeatPolicy(null, 17, 1, null, 0, 15,
                new AutoSearchOptions(1, 0, 0, 0, "gumbel", 1, null, 0, 0, true, 0,
                    ExactLethal: true, DeterministicSearch: true), trace, 0, 0);
            var tasks = AutoFilterActions(Legal(game, 0), Fair(game).Facts, false);
            int chosen = policy.TryExactFairLethal(game, tasks, 60, out var root, out var line);
            Assert(chosen >= 0 && tasks[chosen].Source.Card.Id == "CORE_BT_187" &&
                line is { Length: 3 } && line[0].Equals(BotAction.From(tasks[chosen])) &&
                line[0].Type == PlayerTaskType.PLAY_CARD && line[1].Type == PlayerTaskType.MINION_ATTACK &&
                line[1].Target == game.Player2.Hero.Id && line[2].Type == PlayerTaskType.END_TURN,
                $"T14 expected Kayn, face attack, pass; got {chosen}: {string.Join(",", line ?? [])}");
            Assert(DescribeLine(root, line, labels, liveIds, 12).Length == 3, "T14 truncated live lethal line");
            // Four expansions plus four three-action verification replays.
            var available = tasks.Select(BotAction.From).ToHashSet();
            var job = new LethalJob(root, 16, null, LethalJob.OrderedActions(root).Where(available.Contains).ToArray());
            while (!job.IsDone) job.StepNode();
            Assert(job.Result.Outcome == LethalOutcome.Found && job.Result.Line.SequenceEqual(line),
                $"T14 lethal not verified within 16 nodes: {job.Result.Outcome}");
            foreach (var move in line)
                Assert(game.Process(move.Resolve(Legal(game, 0))), $"T14 replay failed: {move}");
            Assert(game.State == State.COMPLETE && Winner(game) == 1, "T14 fatigue replay did not win");

            mac.EnemyDeckCount = 1;
            game = Build(mac);
            Fast(game);
            Assert(policy.TryExactFairLethal(game, Legal(game, 0).ToArray(), 60, out _, out _) == -1,
                "T14 lethal with a card still in deck");
            var secret = Fixture(3);
            secret.EnemySecretCount = 1;
            Fast(Build(secret));
            var shortfall = Fixture(4);
            shortfall.OwnHand = [];
            var safe = Build(shortfall);
            Assert(!LethalBound.Plausible(Fair(safe).Facts), "fatigue bound credited excess damage");
            Fast(safe);
            var armor = Fixture(2);
            armor.EnemyHero.Armor = 1;
            Fast(Build(armor), PlayerTaskType.END_TURN);
            armor.EnemyHero.Armor = 2;
            Fast(Build(armor));
            var loss = Fixture(3);
            loss.OwnHero.Damage = 29;
            loss.OwnBoard = [Board("EX1_249", 401)];
            loss.OwnBoard[0].Exhausted = true;
            var doomed = Build(loss);
            Fast(doomed);
            Assert(doomed.Process(EndTurnTask.Any(doomed.Player1)) && Winner(doomed) == 2,
                "Baron Geddon should kill the acting hero before the fatigue draw");
            Console.WriteLine($"advisor-live-smoke: fatigue pass, face priority, T14 Kayn ({job.Result.Nodes} nodes including replays), and safety guards passed");

            static LiveBoardEntityDto Board(string id, int entity) => new() { EntityId = entity, CardId = id,
                Attack = Cards.FromId(id).ATK, Health = Cards.FromId(id).Health };
        }

        void VerifyLiveHuskRevive()
        {
            AdvisorRequest Fixture(int corpses)
            {
                var request = Request("MAGE", []);
                request.EnemyHero = new LiveHeroDto {
                    EntityId = 902, Class = "DEATHKNIGHT", BaseHealth = 30, Damage = 27, Corpses = corpses
                };
                request.EnemyDeckCount = 0;
                request.OwnBoard = [new LiveBoardEntityDto {
                    EntityId = 901, CardId = yeti, Attack = 5, Health = 5
                }];
                request.EnemyActiveEnchantments = [new LiveActiveEnchantmentDto {
                    EntityId = 217, CardId = "TIME_618e", ScriptData1 = 216
                }];
                return request;
            }

            var revivedRequest = Fixture(12);
            var revived = Build(revivedRequest);
            Assert(revived.Player2.AppliedEnchantments?.Any(e => e.Card.Id == "TIME_618e") == true,
                "live TIME_618e was not attached to the enemy controller");
            Assert(CorpseRules.Available(revived.Player2) == 12,
                "enemy corpse total was not reconstructed from the live request");
            var revivedFair = Fair(revived);
            Assert(revivedFair.Facts.Opponent.PlayerEffects.Any(e => e.CardId == "TIME_618e"),
                "TIME_618e was omitted from enemy PlayerEffects");
            var revivedLegal = Legal(revived, 0).ToArray();
            Assert(V7Lethal(revived, 1, revivedLegal, 15, deterministicSearch: true) == -1,
                "V7Lethal incorrectly called a 3-health Husk lethal with 12 corpses");
            var trace = new AutoMatchTrace(7, null, null, null, false, false);
            var policy = new AutoStoneSeatPolicy(null, 7, 1, null, 0, 15,
                new AutoSearchOptions(1, 0, 0, 0, "gumbel", 1, null, 0, 0, true, 0,
                    ExactLethal: true, DeterministicSearch: true), trace, 0, 0);
            var tasks = AutoFilterActions(revivedLegal.ToList(), revivedFair.Facts, false);
            Assert(policy.TryExactFairLethal(revived, tasks, 60, out _, out _) == -1,
                "TryExactFairLethal incorrectly called a Husk lethal with 12 corpses");

            var noCorpses = Build(Fixture(0));
            var noCorpsesLegal = Legal(noCorpses, 0).ToArray();
            Assert(V7Lethal(noCorpses, 1, noCorpsesLegal, 15, deterministicSearch: true) >= 0,
                "V7Lethal missed the same 5-attack lethal without corpses");
            var noCorpsesFair = Fair(noCorpses);
            var noCorpsesTasks = AutoFilterActions(noCorpsesLegal.ToList(), noCorpsesFair.Facts, false);
            Assert(policy.TryExactFairLethal(noCorpses, noCorpsesTasks, 60, out _, out _) >= 0,
                "TryExactFairLethal missed the same lethal without corpses");
        }

        void VerifyLiveDeathwing()
        {
            var req = Request("DEMONHUNTER", [], [yeti]);
            req.EnemyHero.Class = "WARLOCK";
            req.EnemyHandCount = 1;
            foreach (var hero in new[] { req.OwnHero, req.EnemyHero })
            {
                hero.CardId = "CATA_190h";
                hero.HeroPowerId = "CATA_190p";
            }
            var game = Build(req);
            foreach (var branch in new[] { game, Fair(game).FingerprintGame.CloneExact(), Restore(game) })
            {
                foreach (var (player, cls) in new[] { (branch.Player1, CardClass.DEMONHUNTER), (branch.Player2, CardClass.WARLOCK) })
                    Assert(player.BaseClass == cls && player.HeroClass == cls && player.Hero.Card.Id == "CATA_190h" &&
                        player.Hero.HeroPower.Card.Id == "CATA_190p", $"Deathwing lost {cls} class or power");
                MaterializeFair(branch, branch.Player2, new Random(17), "pool");
                Assert(branch.Player2.HandZone.Single() is not Unknown && branch.Player2.DeckZone.Single() is not Unknown,
                    "Deathwing opponent still has unknown cards");
            }

            req.OwnHero.Class = "NEUTRAL";
            req.EnemyHero = new() { Class = "INVALID", CardId = "HERO_08" };
            var fallback = Build(req);
            Assert(fallback.Player1.BaseClass == CardClass.WARRIOR && fallback.Player1.HeroClass == CardClass.WARRIOR &&
                fallback.Player2.BaseClass == CardClass.MAGE, "invalid live class fallback");
            fallback.Player2.BaseClass = CardClass.INVALID;
            fallback.Player2.Hero[GameTag.CLASS] = (int)CardClass.NEUTRAL;
            MaterializeFair(fallback, fallback.Player2, new Random(17), "class");
        }

        void VerifyMacMinions()
        {
            int cases = 0;
            int count = Cards.Count;
            foreach (var (id, dbf) in new[] { ("SCH_232", 58973), ("GDB_860", 111180), ("TTN_715", 97575),
                ("TOY_823", 104633), ("VAC_927", 106584), ("BT_711", 56528), ("DMF_122", 61682) })
                Assert(ReferenceEquals(Cards.FromId(id), Cards.FromAssetId(dbf)) &&
                    !Cards.All.Any(card => card.Id == id || card.AssetId == dbf), id + " isolated identity");
            Assert(Cards.Count == count, "lookup changed printed card count");
            Assert(Cards.FromId("BT_711") is { Cost: 1, ATK: 2, Health: 2 } &&
                Cards.FromId("DMF_122") is { Cost: 1, ATK: 2, Health: 1 }, "37.2.2 Stunner and Winner printed stats");
            var past = Request("MAGE", []);
            past.OwnBoard = new[] { "SCH_232", "GDB_860", "TTN_715", "TOY_823", "VAC_927", "BT_711", "DMF_122" }
                .Select((id, i) => Board(id, 200 + i)).ToArray();
            past.OwnBoard[2].Taunt = true;
            Check(past, g => {
                Assert(g.Player1.BoardZone.Select(m => m.Card).SequenceEqual(past.OwnBoard.Select(b => Cards.FromId(b.CardId)))
                    && ((Minion)g.Player1.BoardZone[2]).HasTaunt, "live past board lost identity or Taunt");
                var fiend = (Minion)g.Player1.BoardZone[4];
                fiend.Silence();
                Assert(fiend.ActivatedTrigger == null, "silenced Fiend retained its trigger");
            });
            foreach (var id in new[] { "CS3_033", "LEG_CS3_033" })
            {
                Check(Request("DRUID", [Hand(id)]), g => {
                    var source = g.Player1.HandZone[0].Id;
                    Play(g, source);
                    var dreams = g.Player1.HandZone.ToArray();
                    Assert(dreams.Select(p => p.Card.Id).SequenceEqual(new[] {
                        "DREAM_01", "DREAM_02", "DREAM_03", "DREAM_04", "DREAM_05" }) &&
                        dreams.All(p => p[GameTag.DISPLAYED_CREATOR] == source && p.Card.Implemented),
                        id + " Dream set or creator");
                    var next = Restore(g);
                    var dream = next.Player1.HandZone.Single(p => p.Card.Id == "DREAM_04");
                    var target = (Minion)next.Player1.BoardZone.Single();
                    Assert(next.Process(PlayCardTask.Any(next.Player1, dream, target)) &&
                        target.Zone == next.Player1.HandZone, id + " generated Dream did not return its target");
                });
            }

            foreach (var id in new[] { "CATA_550t2", "CATA_550t3", "CATA_550t4" })
            {
                var body = Cards.FromId("CATA_550t");
                Assert(ReferenceEquals(Cards.FromId(id), body) && body.Cost == 1 && body.ATK == 2 && body.Health == 1,
                    id + " lookup or printed stats");
                var req = Request("MAGE", []);
                req.OwnBoard = [Board(id), Board(yeti, 201)];
                Check(req, g => {
                    var m = (Minion)g.Player1.BoardZone[0];
                    Assert(m.Card == body && m.IsRace(Race.BEAST) && m.IsRace(Race.MECHANICAL), id + " tribes");
                    m.Destroy();
                    g.DeathProcessingAndAuraUpdate();
                    Assert(g.Player1.BoardZone.Single().AttackDamage == 6, id + " Deathrattle");
                });
                req.OwnBoard[0].Silenced = true;
                Check(req, g => {
                    ((Minion)g.Player1.BoardZone[0]).Destroy();
                    g.DeathProcessingAndAuraUpdate();
                    Assert(g.Player1.BoardZone.Single().AttackDamage == 4, id + " silenced Deathrattle");
                });
            }

            foreach (var id in new[] { "SCH_232", "GDB_860" })
            {
                var req = Request("MAGE", [Hand("GAME_005"), Hand("GAME_005", 101)]);
                req.OwnBoard = [Board(id)];
                Check(req, g => {
                    var m = (Minion)g.Player1.BoardZone[0];
                    Play(g, g.Player1.HandZone[0].Id);
                    int expected = id == "SCH_232" ? 4 : 8;
                    Assert(m.AttackDamage == expected && m.HasTaunt == (id == "SCH_232") &&
                        m[GameTag.SPELLBURST] == 0, id + " first Spellburst");
                    var next = Restore(g);
                    Play(next, next.Player1.HandZone[0].Id);
                    m = (Minion)next.Player1.BoardZone[0];
                    Assert(m.AttackDamage == expected, id + " Spellburst repeated");
                    m.Silence();
                    Assert(!m.HasTaunt && m.AttackDamage == m.Card.ATK, id + " silence");
                });
                Check(req, g => {
                    var m = (Minion)g.Player1.BoardZone.Single();
                    m.Silence();
                    Play(g, g.Player1.HandZone[0].Id);
                    Assert(m[GameTag.SPELLBURST] == 0 && !m.HasTaunt && m.AttackDamage == m.Card.ATK,
                        id + " silenced before Spellburst");
                });
                req.OwnBoard[0].Spellburst = false;
                Check(req, g => {
                    var m = (Minion)g.Player1.BoardZone.Single();
                    Play(g, g.Player1.HandZone[0].Id);
                    Assert(!m.HasTaunt && m.AttackDamage == m.Card.ATK, id + " spent live Spellburst");
                });
            }

            string chosenDragon = null;
            Check(Request("MAGE", [], ["TTN_715"]), g => {
                var p = g.Player1;
                var drawn = Generic.Draw(p);
                Assert(p.HandZone.Count == 2 && p.HandZone[0] == drawn && drawn.Card.Id == "TTN_715" &&
                    p.HandZone[1].Card.IsRace(Race.DRAGON) && p.HandZone[1][GameTag.DISPLAYED_CREATOR] == drawn.Id,
                    "Protodrake must stay in hand and generate one Dragon");
                chosenDragon ??= p.HandZone[1].Card.Id;
                Assert(p.HandZone[1].Card.Id == chosenDragon, "Dragon RNG diverged after clone or restore");
            });

            foreach (var list in new[] { Array.Empty<string>(), new[] { "BE_571", "BE_284" }, new[] { "BE_284" },
                new[] { "BE_285" }, new[] { "BE_749" } })
            {
                // Already drawn rune cards still count; cards generated after deck creation do not.
                var req = Request("DEATHKNIGHT", [Hand("TOY_823"), Hand("BE_571", 101)]);
                req.OwnStartingDeck = ["TOY_823", .. list];
                Check(req, g => {
                    Play(g, g.Player1.HandZone[0].Id);
                    var m = (Minion)Restore(g).Player1.BoardZone.Single();
                    Assert(m.HasLifeSteal == (list.Contains("BE_571") || list.Contains("BE_285")) &&
                        m.IsRush == (list.Contains("BE_571") || list.Contains("BE_749")) &&
                        m[GameTag.REBORN] == (list.Contains("BE_284") ? 1 : 0),
                        "Rainbow Seamstress starting-deck runes");
                    m.Silence();
                    Assert(!m.HasLifeSteal && !m.IsRush && m[GameTag.REBORN] == 0, "Seamstress silence");
                });
            }

            foreach (bool secret in new[] { false, true })
            {
                var req = Request("ROGUE", [Hand("BT_711")]);
                if (secret) req.OwnSecrets = [new() { EntityId = 300, CardId = "CORE_EX1_287" }];
                req.EnemyBoard = [Board(yeti)];
                Check(req, g => {
                    var c = g.Player1;
                    var target = (Minion)g.Player2.BoardZone.Single();
                    Assert(g.Process(PlayCardTask.Any(c, c.HandZone[0], secret ? target : null)), "Stunner play");
                    Assert(secret ? target.Zone == g.Player2.HandZone && target.Cost == 6 :
                        target.Zone == g.Player2.BoardZone, "Stunner Secret or +2 cost");
                });
            }

            Check(Request("HUNTER", [Hand("DMF_122")]), g => {
                Play(g, g.Player1.HandZone[0].Id);
                var next = Restore(g);
                var offered = next.GetPendingDecisions().Single().Options.Select(o => next.IdEntityDic[o.EntityId].Card).ToArray();
                Assert(offered.Length is > 0 and <= 3 && offered.Distinct().Count() == offered.Length &&
                    offered.All(c => c.IsSecret && c.Class == CardClass.HUNTER), "Mystery Winner Secret offers");
                Choose(next, offered[0].Id);
                Assert(next.Player1.HandZone.Single().Card == offered[0], "Mystery Winner did not deliver the chosen Secret");
            });

            var pirates = Request("DEMONHUNTER", [], [yeti]);
            pirates.OwnBoard = [Board("VAC_927"), Board(yeti, 201), Board("CORE_NEW1_018", 202)];
            Check(pirates, g => {
                var p = g.Player1;
                var fiend = (Minion)p.BoardZone[0];
                Assert(fiend.IsRace(Race.DEMON) && fiend.IsRace(Race.PIRATE), "Fiend tribes");
                Assert(g.Process(MinionAttackTask.Any(p, (Minion)p.BoardZone[1], g.Player2.Hero)) &&
                    p.Hero.AttackDamage == 0, "non-Pirate triggered Fiend");
                Assert(g.Process(MinionAttackTask.Any(p, fiend, g.Player2.Hero)) && p.Hero.AttackDamage == 1,
                    "Fiend self-attack");
                Assert(g.Process(MinionAttackTask.Any(p, (Minion)p.BoardZone[2], g.Player2.Hero)) &&
                    p.Hero.AttackDamage == 2, "friendly Pirate did not stack");
                var next = Restore(g);
                Assert(next.Process(EndTurnTask.Any(next.Player1)) && next.Player1.Hero.AttackDamage == 0,
                    "Fiend Attack did not expire");
            });
            Console.WriteLine($"advisor-live-smoke: Mac minions {cases} live fixtures x 3 branches passed");

            void Check(AdvisorRequest request, Action<Game> verify)
            {
                var game = Build(request);
                foreach (var branch in new[] { game, game.CloneExact(), Restore(game) })
                {
                    verify(branch);
                    Assert(Canonical.State(branch.CloneExact(history: true)) == Canonical.State(Restore(branch)),
                        "post-effect clone and snapshot disagree: " + (request.OwnHand.FirstOrDefault()?.CardId ??
                            request.OwnBoard.FirstOrDefault()?.CardId ?? request.OwnDeckRemaining?.FirstOrDefault()));
                }
                cases++;
            }

            static LiveBoardEntityDto Board(string id, int entity = 200)
            {
                var card = Cards.FromId(id);
                return new() { EntityId = entity, CardId = id, Attack = card.ATK, Health = card.Health, NumTurnsInPlay = 2 };
            }
        }

        void VerifyTaughtMarkOfTheWild()
        {
            const string mark = "CORE_CS2_009";
            foreach (var id in new[] { "MEND_046t", "TIME_704t" })
            foreach (bool hasTarget in new[] { false, true })
            {
                var request = Request("DRUID", [Hand(id)]);
                if (hasTarget) request.OwnBoard = [new() { EntityId = 201, CardId = yeti, Attack = 4, Health = 5 }];
                var game = Build(request);
                var owner = game.CurrentPlayer;
                var target = hasTarget ? (Minion)owner.BoardZone.Single() : null;
                var token = (Minion)owner.HandZone.Single();
                var taught = PayloadRules.StoreCard(token, 1, Cards.FromId(mark),
                    PayloadPolicy.Copy | PayloadPolicy.Silence | PayloadPolicy.ShowOwner);
                token[GameTag.TAG_SCRIPT_DATA_NUM_1] = taught.Id;
                var play = owner.Options().OfType<PlayCardTask>().First(task => task.Source.Id == token.Id);
                Assert(play.Target == target && game.Process(play),
                    $"{id} failed to play taught Mark of the Wild");
                Assert(owner.GraveyardZone.Any(card => card.Card.Id == mark) && !token.HasTaunt && token.Health == token.BaseHealth,
                    $"{id} must cast and retire Mark without retargeting its own body");
                if (hasTarget)
                {
                    Assert(target.AttackDamage == 6 && target.Health == 8 && target.HasTaunt,
                        $"{id} failed to apply Mark to its chosen target");
                }
            }
        }



        void VerifyShamanDecks()
        {
            const string zee = "随从萨（Zee）", mug = "法术萨（Mug）";
            foreach (string file in new[] { "standard-decks.json", "standard-decks-v3722.json",
                "standard-decks-top50.json", "standard-decks-legend18.json" })
            {
                var decks = V7ReadDecks(V7Path(file), meta);
                var indices = AutoRun.ReadPrimaryDecks(decks, "吉兆萨,法术萨");
                var minions = decks[indices[0]];
                var spells = decks[indices[1]];
                Assert(minions.Label == zee && spells.Label == mug, $"{file}: incorrect legacy aliases");
                var game = ImportedDeck.CreateGame(minions, spells, 260747, meta);
                foreach (var player in new[] { game.Player1, game.Player2 })
                    Assert(game.Process(ChooseTask.Mulligan(player, player.Choice.Choices.ToList())), $"{file}: mulligan failed");
                game.MainBegin();
                Assert(game.Player1.Hero.HeroPower.Card.Id == "JAIL_800hp2" && game.Player2.Hero.HeroPower.Card.Id == "JAIL_800hp1",
                    $"{file}: expected Zee and Mug starting hero powers");
                Reject("吉兆萨," + zee, "duplicate");
                Reject("随从萨", zee, mug);
                ImportedDeck[] custom = [minions, spells, spells with { Label = "随从萨" }, minions with { Label = "法术萨" }];
                Assert(AutoRun.ReadPrimaryDecks(custom, "随从萨,法术萨").SequenceEqual(new[] { 2, 3 }),
                    "Explicit custom deck labels must take precedence over legacy aliases");

                void Reject(string selection, params string[] expected)
                {
                    try { AutoRun.ReadPrimaryDecks(decks, selection); }
                    catch (ArgumentException error)
                    {
                        Assert(expected.All(part => error.Message.Contains(part, StringComparison.Ordinal)),
                            $"{file}: unexpected error for '{selection}': {error.Message}");
                        return;
                    }
                    throw new InvalidOperationException($"{file}: accepted '{selection}'");
                }
            }
            var plans = new LlmPlanBundle();
            plans.Decks["吉兆萨"] = new();
            plans.Decks["随从萨"] = new();
            Assert(plans.ForDeck(zee) == plans.Decks["吉兆萨"] && plans.ForDeck(mug) == null,
                "Only unambiguous legacy plan keys may be reused");
            plans.Decks[zee] = new();
            Assert(plans.ForDeck(zee) == plans.Decks[zee], "Canonical plan must take precedence");
            Console.WriteLine("advisor-live-smoke: Shaman starting powers and deck label resolution passed across four pools");
        }

        void VerifyChefDruid()
        {
            const string code = "AAECAZICAt3YB6f3Bw71gQfXlwfIrgeqrwfWwAep2Af92QfK5wf87geF9gfl9gep+AeggQicgggAAA==";
            var deck = ImportedDeck.Parse("主厨德", code, meta);
            Assert(deck is { Hero.Class: CardClass.DRUID, Format: FormatType.FT_STANDARD, Main.Length: 30 } &&
                deck.Main.All(card => card.Implemented && card.Cost <= 3),
                "Chef Druid requires 30 implemented Standard cards costing at most 3 Mana");
            foreach (var id in new[] { "JAIL_860", "JAIL_EVENT_100", "BE_044", "BE_255", "JAIL_507", "JAIL_866", "CORE_EDR_004_2026" })
                Assert(deck.Main.Any(card => card.Id == id), $"Chef Druid is missing {id}");

            var game = ImportedDeck.CreateGame(deck, deck, 260747, meta);
            foreach (var player in new[] { game.Player1, game.Player2 })
                Assert(game.Process(ChooseTask.Mulligan(player, player.Choice.Choices.ToList())), "Chef Druid mulligan failed");
            game.MainBegin();
            Assert(game.Player1.AppliedEnchantments?.Count(e => e.Card.Id == "JAIL_860e") == 1,
                "Chef Neth'rek did not apply Good Soup exactly once at game start");

            var request = Request("DRUID", [Hand("JAIL_860")],
                deck.Main.Where(card => card.Id != "JAIL_860").Select(card => card.Id).ToArray());
            request.DeckCode = code;
            Build(request);
            Console.WriteLine("advisor-live-smoke: 主厨德 triggered Good Soup and imported with 0 warnings");
        }

        void VerifySmartRewindChoice()
        {
            var before = Request("WARRIOR", [Hand("TIME_004", 500)]);
            before.EnemyHero.Damage = 23;
            before.EnemyBoard = [new() { EntityId = 201, CardId = "CS2_168", Attack = 1, Health = 1 }];
            var now = Request("WARRIOR", []);
            now.EnemyHero.Damage = 23;
            now.OwnBoard = [new() { EntityId = 500, CardId = "TIME_004", Exhausted = true }];
            now.ChoiceSource = "TIME_004";
            now.ChoiceLayout = "rewind";
            now.ChoiceOptions = [Hand("TIME_000ta", 301), Hand("TIME_000tb", 302)];
            now.RewindContext = new() { Before = before, SourceEntityId = 500, SourceCardId = "TIME_004", Position = 0 };
            Check("TIME_000tb", 0);
            now.EnemyHero.Damage = 29;
            now.OwnBoard = [now.OwnBoard[0], new() { EntityId = 202, CardId = "CS2_172", Attack = 2, Health = 2, NumTurnsInPlay = 1 }];
            Check("TIME_000ta", 100);
            now.RewindContext = null;
            Check("TIME_000ta", 0);

            // Synthetic targeted replay: omit SourceCardId so fallback cannot mask a bad lookup.
            var targeted = Request("MAGE", [Hand("CS2_029", 500)]);
            targeted.EnemyBoard = [new() { EntityId = 600, CardId = "CS2_168", Attack = 1, Health = 1 }];
            now = Request("MAGE", []);
            now.ChoiceLayout = "rewind";
            now.ChoiceOptions = [Hand("TIME_000ta", 301), Hand("TIME_000tb", 302)];
            now.RewindContext = new() { Before = targeted, SourceEntityId = 500, TargetEntityId = 600 };
            Check("TIME_000ta", 0);

            void Check(string expected, int lethalMs)
            {
                int count = 0;
                var result = AutoAdvisorChoose(now, meta, null, null, new BrainOptions(),
                    (states, _) => new float[count = states.Length], "smoke", lethalMs, System.Diagnostics.Stopwatch.StartNew());
                var response = System.Text.Json.JsonSerializer.SerializeToElement(result);
                Assert(response.GetProperty("ok").GetBoolean() && count == (now.RewindContext == null ? 1 : 9) &&
                    response.GetProperty("options")[0].GetProperty("cardId").GetString() == expected,
                    $"Smart Rewind expected {expected}, samples={count}, response={response}");
            }
        }

        foreach (var (cardId, dbfId) in new[]
        {
            (treasureFiend, 129818), (firstCorrupted, 132666), (fallenHorusath, 132665),
            (arcaneSeal, 132663), (remnant, 132533), (whispers, 132536)
        })
        {
            var card = Cards.FromId(cardId);
            Assert(card.AssetId == dbfId && card.Implemented && meta.IsStandard(card) &&
                meta.Manifest.Standard.Any(member => member.DbfId == dbfId), $"{cardId} is missing from black-empire Standard");
        }

        Assert(Cards.FromId(titanBane).Cost == 9, "Y'Shaarj should cost 9");
        Assert(Cards.FromId(improvisor).Health == 3, "Tricksy Improviser should have 3 Health");
        Assert(Cards.FromId(brute).Cost == 3, "C'thrax Brute should cost 3");
        var goliath = Build(Request("ROGUE", [Hand(aqir)], [yeti, crocolisk, yeti]));
        Play(goliath, goliath.Player1.HandZone.Single().Id);
        Assert(goliath.Player1.HandZone.Count == 2 && goliath.Player1.DeckZone.Count == 1,
            "Aqir Goliath did not draw exactly two cards");
        Console.WriteLine("advisor-live-smoke: 37.2.0 balance changes passed");

        Assert(Cards.FromId("BE_009").Cost == 10, "Mastermind Yogg-Saron should cost 10");
        Assert(Cards.FromId("TIME_713").Cost == 6, "Time Adm'ral Hooktail should cost 6");
        Assert(Cards.FromId("BE_349t") is { Cost: 2, ATK: 2, Health: 1, Rush: true },
            "Tremoring Elemental should be a 2-Cost 2/1 with Rush");
        Assert(Cards.FromId("BE_349").Text.Contains("2/1 Elementals", StringComparison.Ordinal),
            "Eyemaul text should describe 2/1 Elementals");
        Console.WriteLine("advisor-live-smoke: 37.2.2 balance changes passed");

        VerifyTreasureFiend();
        VerifyArcaneSeal();
        VerifyRemnant();
        VerifyWhispers();
        VerifyLivePlayerEnchantments();
        VerifyFirstCorrupted();
        VerifyFallenHorusath();
        VerifyWickerfangLegCopy();
        Console.WriteLine("advisor-live-smoke: six 37.2.0 Standard events passed");
        VerifyStoredTreantAndOldGodAlias();
        VerifyEctoplasmLiveSync();
        VerifyCthunDruid();
        VerifyDormantLiveSync();
        VerifyOverloadLiveSync();
        VerifyNativeDormantTaunt();
        VerifyUnknownDeadMinions();
        VerifyYshaarjOwnCost();
        VerifyYshaarjMightOverflow();
        VerifyUnknownHandMinionFallback();
        VerifyFelwoodTreantLiveProgress();
        VerifyCthunLiveProgress();
        VerifyRafaamLiveProgress();
        VerifyCthunTurn17LethalAndLookahead();
        VerifyCthunLiveAbilityChoice();
        VerifyCthunDomainSources();
        VerifyLiveEnchantmentSafety();
        VerifyAmirdrassilLiveUses();
        VerifyEliseLiveCompositeLocation();
        VerifyHandManaLiveProgress();
        VerifyGlobalLiveProgress();
        VerifyTargetChoiceSimulation();
        VerifyAdaptChoiceSimulation();
        VerifySilencedLiveSync();

        void VerifyAdaptChoiceSimulation()
        {
            const string source = "TLC_246";
            var request = Request("PRIEST", []);
            var minion = new LiveBoardEntityDto { EntityId = 201, CardId = source, Attack = 2, Health = 4 };
            request.OwnBoard = [new() { EntityId = 200, CardId = source }, minion];
            request.ChoiceSource = source;
            request.ChoiceSourceEntityId = minion.EntityId;
            request.ChoiceType = "GENERAL";
            var options = request.ChoiceOptions = [Hand("UNG_999t3", 301), Hand("UNG_999t4", 302),
                Hand("UNG_999t5", 303), Hand("UNG_999t7", 304)];
            Assert(TryResolveAdaptChoice(request.OwnBoard, request, options, out var resolved) && resolved == minion,
                "Adapt did not resolve the source by entity ID");
            request.ChoiceSourceEntityId = 0;
            Assert(!TryResolveAdaptChoice(request.OwnBoard, request, options, out _),
                "Adapt accepted an ambiguous source card ID");
            request.OwnBoard = [minion];
            Assert(TryResolveAdaptChoice(request.OwnBoard, request, options, out resolved) && resolved == minion,
                "Adapt did not resolve the unique source by card ID");

            Minion Adapt(int index)
            {
                var warnings = new List<string>();
                var game = BuildAdaptChoiceSnapshot(request, minion, options[index], meta, warnings);
                Assert(warnings.Count == 0 && game.Player1.HandZone.Count == 0,
                    $"Adapt {options[index].CardId} changed the hand or produced warnings: {string.Join("; ", warnings)}");
                return game.Player1.BoardZone.Single();
            }

            Assert(Adapt(0) is { AttackDamage: 5, Health: 4 }, "Adapt did not grant +3 Attack");
            Assert(Adapt(1) is { AttackDamage: 2, Health: 7 }, "Adapt did not grant +3 Health");
            Assert(Adapt(2).CantBeTargetedBySpells, "Adapt did not grant Elusive");
            Assert(Adapt(3).HasWindfury, "Adapt did not grant Windfury");
            minion.Elusive = true;
            Assert(Adapt(2) is { AttackDamage: 2, Health: 4, CantBeTargetedBySpells: true, HasWindfury: false },
                "Reapplying Elusive changed the minion");
            minion.Elusive = false;

            // At five health, +3 Attack is exact lethal while two Windfury attacks fall short.
            request.EnemyHero.Damage = 25;
            int calls = 0;
            AutoState[] samples = [];
            var result = AutoAdvisorChoose(request, meta, null, null, new BrainOptions(), (states, _) =>
            {
                calls++;
                samples = states;
                return [0f, 1f, 0f, 0f];
            }, "smoke", 500, System.Diagnostics.Stopwatch.StartNew());
            Assert(calls == 1 && samples.Length == 4 && samples.All(s => s.Tokens.All(t => t.Zone != 3)),
                "Adapt added hand tokens or evaluated the wrong number of samples");
            for (int i = 0; i < samples.Length; i++)
            {
                var token = samples[i].Tokens.Single(t => t.Zone == 4 && t.CardId == source);
                Assert(token.CompIds?.Contains(options[i].CardId + "e") == true,
                    $"Adapt did not encode the {options[i].CardId} enchantment on the source");
            }
            var response = System.Text.Json.JsonSerializer.SerializeToElement(result);
            var ranked = response.GetProperty("options");
            Assert(ranked[0].GetProperty("cardId").GetString() == "UNG_999t3" &&
                ranked[0].GetProperty("recommended").GetBoolean() && ranked[0].GetProperty("lethal").GetBoolean() &&
                ranked.EnumerateArray().Count(o => o.GetProperty("lethal").GetBoolean()) == 1 &&
                ranked[1].GetProperty("score").GetDouble() == 1,
                $"Adapt did not prioritize exact lethal over the higher evaluation: {response}");
            Console.WriteLine("advisor-live-smoke: Adapt choice snapshots and exact lethal passed");
        }

        void VerifyAmirdrassilLiveUses()
        {
            foreach (var (damage, scriptData1, nextUse) in new[] { (1, 2, 2), (2, 3, 3), (1, 3, 3), (2, 0, 3) })
            {
                var request = Request("DRUID", [], [yeti, crocolisk, yeti, crocolisk]);
                request.OwnHero.UsedMana = 5;
                request.OwnBoard = [new LiveBoardEntityDto
                {
                    EntityId = 202, CardId = "FIR_907", IsLocation = true,
                    Health = 3, Damage = damage, ScriptData1 = scriptData1
                }];
                var game = Build(request);
                var owner = game.Player1;
                var location = owner.BoardZone.GetLocations().Single();
                int expectedScriptData = scriptData1 != 0 ? scriptData1 : location.Card[GameTag.TAG_SCRIPT_DATA_NUM_1];
                int restoredScriptData = location[GameTag.TAG_SCRIPT_DATA_NUM_1];
                Assert(location.Location.UsesCompleted == nextUse - 1 && restoredScriptData == expectedScriptData,
                    $"Amirdrassil use {nextUse} restored {location.Location.UsesCompleted} completed uses and script data {restoredScriptData} (expected {expectedScriptData})");
                int mana = owner.RemainingMana, armor = owner.Hero.Armor;
                Assert(LocationRules.Activate(owner, location), $"Amirdrassil use {nextUse} was not legal");
                Assert(owner.RemainingMana == mana + nextUse && owner.HandZone.Count == nextUse &&
                    owner.Hero.Armor == armor + nextUse,
                    $"Amirdrassil use {nextUse} should refresh {nextUse} mana, draw {nextUse} cards and gain {nextUse} armor");
            }
            Console.WriteLine("advisor-live-smoke: Amirdrassil live uses passed");
        }

        void VerifyEliseLiveCompositeLocation()
        {
            const string body = "TLC_100t2";
            const int first = 117843, second = 117785;
            var hand = Hand(body);
            hand.ModularPart1 = first;
            hand.ModularPart2 = second;
            var location = new LiveBoardEntityDto
            {
                EntityId = 201, CardId = body, IsLocation = true, Health = Cards.FromId(body).Health,
                ModularPart1 = first, ModularPart2 = second
            };
            var friendly = new LiveBoardEntityDto { EntityId = 202, CardId = yeti, Attack = 4, Health = 5 };
            var request = Request("DRUID", [hand]);
            request.OwnBoard = [location, friendly];

            var owner = Fair(Build(request)).FingerprintGame.Player1;
            var handCard = owner.HandZone.Single().Card;
            Assert(handCard[GameTag.MODULAR_ENTITY_PART_1] == first && handCard[GameTag.MODULAR_ENTITY_PART_2] == second &&
                handCard.Power.LocationActivation.Target == LocationTargetKind.Minion,
                "Elise's location in hand lost its components or minion targeting");
            var target = owner.BoardZone.Single(m => m.Card.Id == yeti);
            var activations = ActivationOptions(owner).ToArray();
            Assert(activations.Length == 1 && activations[0].Target?.Id == target.Id,
                "Elise's location should offer exactly one activation targeting the friendly minion");

            request.OwnBoard = [location];
            request.EnemyBoard = [friendly];
            Assert(!ActivationOptions(Fair(Build(request)).FingerprintGame.Player1).Any(),
                "Elise's location offered activation without a friendly minion");

            request.OwnBoard = [];
            request.EnemyBoard = [location, friendly];
            var restored = Build(request).Player2.BoardZone.GetLocations().Single().Card;
            Assert(restored[GameTag.MODULAR_ENTITY_PART_1] == first && restored[GameTag.MODULAR_ENTITY_PART_2] == second &&
                restored.Power.LocationActivation.Target == LocationTargetKind.Minion,
                "Elise's location on the enemy board lost its components or minion targeting");

            foreach (int invalid in new[] { 0, int.MaxValue, second, 117784 })
            {
                hand.ModularPart1 = location.ModularPart1 = invalid;
                var game = Build(request);
                Assert(IsBase(game.Player1.HandZone.Single().Card) && IsBase(game.Player2.BoardZone.GetLocations().Single().Card),
                    $"invalid Elise component {invalid} did not fall back to the base location");
            }
            Console.WriteLine("advisor-live-smoke: Elise live composite location passed");

            static IEnumerable<PlayerTask> ActivationOptions(Controller owner) =>
                owner.Options().Where(t => t.PlayerTaskType == PlayerTaskType.ACTIVATE_LOCATION && t.Source.Card.Id == body);

            static bool IsBase(Card card) => card.Id == body && card[GameTag.MODULAR_ENTITY_PART_1] == 0 &&
                card[GameTag.MODULAR_ENTITY_PART_2] == 0 && card.Power.LocationActivation.Target == LocationTargetKind.None;
        }

        void VerifyCthunTurn17LethalAndLookahead()
        {
            string[] ids = ["BE_013t1", "BE_013t2", "BE_013t3", summonAbility];
            var request = Request("WARRIOR", []);
            request.Turn = 17;
            var body = new LiveBoardEntityDto { EntityId = 202, CardId = "BE_013", Attack = 12,
                Health = 2, UsedAbilities = ids[1..] };
            request.OwnBoard = [body];
            request.EnemyBoard = [];
            request.EnemyHero.BaseHealth = 30;
            request.EnemyHero.Damage = 8;
            request.OwnCthunUsedAbilities = ids;
            var game = Build(request);
            Assert(LethalBound.Plausible(Fair(game).Facts), "Turn 17 Wrath pruned by lethal bound");
            var legal = Legal(game, 0).ToArray();
            int index = V7Lethal(game, 1, legal, 15);
            Assert(index >= 0 && legal[index].PlayerTaskType == PlayerTaskType.ACTIVATE_OLD_GOD &&
                legal[index].Source.Card.Id == "BE_013", "Turn 17 missed empowered Wrath");
            // Empowered Wrath deals 24 and the follow-up attack deals 12.
            request.EnemyHero.Armor = 15;
            var survives = Build(request);
            Assert(V7Lethal(survives, 1, Legal(survives, 0).ToArray(), 15, deterministicSearch: true) < 0,
                "Turn 17 Wrath falsely credited a fatigue draw with a nonempty deck");
            request.EnemyDeckCount = 0;
            var fatigue = Build(request);
            legal = Legal(fatigue, 0).ToArray();
            index = V7Lethal(fatigue, 1, legal, 15, deterministicSearch: true);
            Assert(index >= 0 && legal[index].PlayerTaskType == PlayerTaskType.ACTIVATE_OLD_GOD,
                "Turn 17 missed empowered Wrath plus attack plus fatigue");
            request.EnemyDeckCount = 1;
            request.EnemyHero.Armor = 0;
            body.Exhausted = true;
            Assert(!LethalBound.Plausible(Fair(Build(request)).Facts), "exhausted Wrath credited");
            body.Exhausted = false;
            body.Silenced = true;
            Assert(!LethalBound.Plausible(Fair(Build(request)).Facts), "silenced Wrath credited");
            body.Silenced = false;
            request.EnemyHero.Damage = 2;
            request.OwnCthunUsedAbilities = ids[1..];
            request.ChoiceSource = arcaneSeal;
            request.ChoiceType = "GENERAL";
            request.ChoiceOptions = ids.Select((id, i) => Hand(id, 400 + i)).ToArray();
            var best = Rank(s => s.Tokens.Any(t => t.CardId == "BE_013" && t.Attrs[0] > 1.2f) ? 2.5f : 0);
            Assert(best.GetProperty("cardId").GetString() == ids[0] && best.GetProperty("lethal").GetBoolean() &&
                best.GetProperty("winProb").GetDouble() == 1, "Turn 17 chose buff over lethal Wrath");

            request.EnemyHero.BaseHealth = 50;
            request.EnemyHero.Damage = 0;
            body.Attack = body.Health = 6;
            request.OwnCthunUsedAbilities = ids[..3];
            best = Rank(s => 30 - 10 * s.Tokens.Single(t => t.Zone == 2).Attrs[0]);
            Assert(best.GetProperty("cardId").GetString() == summonAbility && !best.GetProperty("lethal").GetBoolean(),
                "missed summon into empowered Wrath");
            Console.WriteLine("advisor-live-smoke: Turn 17 C'Thun lethal and lookahead passed");

            System.Text.Json.JsonElement Rank(Func<AutoState, float> value)
            {
                var result = AutoAdvisorChoose(request, meta, null, null, new BrainOptions(),
                    (states, _) => states.Select(value).ToArray(), "smoke", 15, System.Diagnostics.Stopwatch.StartNew());
                return System.Text.Json.JsonSerializer.SerializeToElement(result).GetProperty("options")[0];
            }
        }

        void VerifyRafaamLiveProgress()
        {
            const string progress = "GLOBAL_RAFAAM_PROGRESS";
            const string first = "TIME_005t1", fourth = "TIME_005t4", ninth = "TIME_005t9";
            string[] all = Enumerable.Range(1, 9).Select(i => $"TIME_005t{i}").ToArray();
            float[] partialBits = [1, 0, 0, 1, 0, 0, 0, 0, 1];
            float[] completeBits = [1, 1, 1, 1, 1, 1, 1, 1, 1];

            var request = Request("WARLOCK", [Hand("TIME_005")]);
            var zero = Build(request);
            Check(zero, "empty history");
            Assert(!PoweredUp.IsMet(zero.Player1.HandZone.Single()),
                "TIME_005 was powered up with empty play history");
            request.OppPlayed = all;
            request.OwnDeadMinions = [first, fourth];
            request.EnemyDeadMinions = [ninth];
            request.HistoryEvents = [Event(first, true, 12), Event(fourth, false, 12)];
            Check(Build(request), "reveals, deaths and non-play events");

            request = Request("WARLOCK", []);
            request.OwnPlayedRafaams = [first, fourth, ninth, first];
            request.EnemyPlayedRafaams = [ninth, first, fourth, ninth];
            Check(Build(request), "explicit duplicates", partialBits, partialBits);

            request = Request("WARLOCK", []);
            request.OwnPlayedRafaams = [first, first];
            request.OwnPlayedCards = [first, ninth, ninth];
            request.EnemyPlayedRafaams = [ninth, ninth];
            request.OwnLastTurnPlayedCards = [first];
            request.OpponentLastTurnOtherPlayedCards = [ninth];
            request.HistoryEvents = [
                Event(first, true), Event(fourth, true), Event(fourth, true),
                Event(ninth, false), Event(first, false), Event(fourth, false), Event(first, false)
            ];
            var mixed = Build(request);
            Check(mixed, "merged play sources", partialBits, partialBits);
            var expectedPlays = new[] { first, fourth, ninth }.Select(id => Cards.FromId(id).AssetId).OrderBy(id => id);
            foreach (var player in new[] { mixed.Player1, mixed.Player2 })
            {
                var plays = mixed.HistoryFacts.Query.Plays()
                    .Where(p => p.ControllerId == player.Id && p.DefinitionKnown)
                    .Select(p => p.DbfId).OrderBy(id => id);
                Assert(plays.SequenceEqual(expectedPlays), $"Rafaam plays not deduplicated for player {player.Id}");
            }

            request = Request("WARLOCK", []);
            request.OwnPlayedCards = [first, fourth, ninth, fourth];
            Check(Build(request), "OwnPlayedCards fallback", partialBits);
            foreach (int turn in new[] { 10, 30 })
            foreach (bool explicitIds in new[] { true, false })
            {
                request = Request("WARLOCK", [Hand("TIME_005")]);
                request.Turn = turn;
                if (explicitIds) request.OwnPlayedRafaams = all;
                else request.HistoryEvents = all.Select(id => Event(id, true)).ToArray();
                string source = $"turn {turn} {(explicitIds ? "OwnPlayedRafaams" : "HistoryEvents")}";
                var game = Build(request);
                Check(game, source, completeBits);
                if (turn == 10)
                {
                    var fair = Fair(game);
                    var root = fair.FingerprintGame;
                    var brain = new BrainOptions();
                    var trace = new AutoMatchTrace(17, null, null, brain, false, false);
                    SeedAdvisorHistory(trace, 1, request);
                    var log = trace.Log(1);
                    var temporal = trace.TemporalBase(root, root.Player1, []);
                    var cache = new TurnEvalCache(fair, root.Player1, null, brain);
                    Assert(cache.TryRead(root, root.Player1, out _, out _, out var recent, out _) &&
                        recent is { OwnPlays: 0, OppPlays: 0 }, $"{source}: inflated cached recent plays");
                    Assert(temporal[9] == 0 && temporal[10] == 0 &&
                        log.RecentPlayFrequency(turn, true) == 0 && log.RecentPlayFrequency(turn, false) == 0,
                        $"{source}: earlier Rafaams counted as recent plays");
                }
                Assert(PoweredUp.IsMet(game.Player1.HandZone.Single()),
                    $"TIME_005 was not powered up after nine distinct plays from {source}");
                Play(game, game.Player1.HandZone.Single().Id);
                Assert(game.Player2.Hero.IsDead && game.State == State.COMPLETE && game.Player1.PlayState == PlayState.WON,
                    $"TIME_005 did not kill the enemy after nine distinct plays from {source}");
            }

            string path = Environment.GetEnvironmentVariable("ADVISOR_RAFAAM_SEEDS");
            if (string.IsNullOrEmpty(path)) return;
            const string match = "Hearthstone_2026_12_24_19_05_40:5";
            int checkedSeeds = 0;
            foreach (string line in File.ReadLines(path))
            {
                if (!line.Contains(match, StringComparison.Ordinal)) continue;
                using var doc = System.Text.Json.JsonDocument.Parse(line);
                var row = doc.RootElement;
                if (!row.GetProperty("match_uid").ValueEquals(match) || row.GetProperty("turn").GetInt32() != 30) continue;
                var seed = System.Text.Json.JsonSerializer.Deserialize<AdvisorRequest>(row.GetProperty("request"), AdvisorJsonOpts);
                string label = $"{match} turn 30 step {row.GetProperty("step_in_game").GetInt32()}";
                Assert(seed?.Turn == 30, $"invalid Rafaam request: {label}");
                Check(Build(seed), label, enemy: completeBits);
                checkedSeeds++;
            }
            Assert(checkedSeeds > 0, $"missing Rafaam seed {match} turn 30 in {path}");
            Console.WriteLine($"advisor-live-smoke: {match} turn 30, zone 7 Rafaam complete in {checkedSeeds} snapshots");

            static LiveHistoryEventDto Event(string id, bool own, int type = 1) =>
                new() { Turn = 5, EventType = type, IsOwn = own, SourceCardId = id };

            void Check(Game game, string label, float[] own = null, float[] enemy = null)
            {
                var tokens = Encode(Fair(game)).Tokens.Where(t => t.CardId == progress).ToArray();
                Assert(tokens.Length == (own == null ? 0 : 1) + (enemy == null ? 0 : 1),
                    $"{label}: unexpected Rafaam token count {tokens.Length}");
                CheckSide(6, own);
                CheckSide(7, enemy);

                void CheckSide(int zone, float[] bits)
                {
                    if (bits == null) return;
                    var side = tokens.Where(t => t.Zone == zone).ToArray();
                    Assert(side.Length == 1, $"{label}: expected one Rafaam token in zone {zone}");
                    var attrs = side[0].Attrs;
                    float[] expected = bits.Sum() == 9 ? [1f, 1f, 1f, 0f] : [1f, 3 / 9f, 0f, 6 / 9f];
                    Assert(attrs[7..11].SequenceEqual(expected) && attrs[15..24].SequenceEqual(bits),
                        $"{label}: zone {zone} Rafaam attrs 7..10 [{string.Join(",", attrs[7..11])}], bits [{string.Join(",", attrs[15..24])}]");
                }
            }
        }

        void VerifyCthunLiveProgress()
        {
            var request = Request("WARRIOR", []);
            request.OwnBoard = [new LiveBoardEntityDto { EntityId = 202, CardId = "BE_013", Attack = 6, Health = 6 }];
            request.OwnCthunUsedAbilities = ["BE_013t1", "BE_013t2", "BE_013t3", "BE_013t4"];
            var game = Build(request);
            Assert(CthunRules.Progress(game.Player1) == 15, "C'Thun did not import all four global abilities");
            var progress = Encode(Fair(game)).Tokens.Single(token => token.CardId == "GLOBAL_CTHUN_PROGRESS");
            Assert(progress.Attrs[15..19].SequenceEqual([1f, 1f, 1f, 1f]) &&
                (progress.CompIds?.Length ?? 0) == 0 && (progress.CompRoles?.Length ?? 0) == 0,
                "completed C'Thun progress had incorrect bits or remaining abilities");
            Assert(OldGodRules.Activate(game.Player1, game.Player1.BoardZone.Single()),
                "C'Thun could not activate its on-board ability");
            Choose(game, summonAbility);
            var fanatics = game.Player1.BoardZone.Where(minion => minion.Card.Id == fanatic).ToArray();
            Assert(fanatics.Length == 2 && fanatics.All(minion => minion.AttackDamage == 8 && minion.Health == 8),
                "completed C'Thun progress did not summon two 8/8 Fanatics");

            request.OwnCthunUsedAbilities = ["BE_013t1", "BE_013t2", "BE_013t4"];
            progress = Encode(Fair(Build(request))).Tokens.Single(token => token.CardId == "GLOBAL_CTHUN_PROGRESS");
            Assert(progress.Attrs[15..19].SequenceEqual([1f, 1f, 0f, 1f]) &&
                progress.CompIds.SequenceEqual(["BE_013t6"]) && progress.CompRoles.SequenceEqual([3]),
                "partial C'Thun progress did not expose its remaining Glare ability");

            request.OwnCthunUsedAbilities = [];
            request.OwnCthunDiscount = 2;
            request.EnemyCthunUsedAbilities = ["BE_013t6", "BE_013t3", "unknown"];
            request.EnemyCthunDiscount = -1;
            game = Build(request);
            var encoded = Encode(Fair(game));
            progress = encoded.Tokens.Single(token => token.CardId == "GLOBAL_CTHUN_PROGRESS" && token.Zone == 6);
            Assert(progress.Attrs[10] == 0.2f && progress.Attrs[15..19].SequenceEqual([0f, 0f, 0f, 0f]) &&
                progress.CompIds.SequenceEqual(["BE_013t1", "BE_013t2", "BE_013t6", "BE_013t4"]),
                "a discount alone did not emit C'Thun progress");
            var enemy = encoded.Tokens.Single(token => token.CardId == "GLOBAL_CTHUN_PROGRESS" && token.Zone == 7);
            Assert(CthunRules.Progress(game.Player2) == 4 && enemy.Attrs[10] == 0,
                "enemy C'Thun did not deduplicate alias bits or clamp a negative discount");
            Console.WriteLine("advisor-live-smoke: C'Thun live progress passed");
        }

        void VerifyCthunLiveAbilityChoice()
        {
            const string missiles = "BE_013t1", buff = "BE_013t2", glare = "BE_013t3", glareAlias = "BE_013t6";
            var request = Request("WARRIOR", [Hand(crocolisk)], [yeti, yeti]);
            request.OwnHero.Damage = 8;
            request.OwnBoard = [Board(202), Board(203)];
            request.EnemyBoard = [Board(302), Board(303), Board(304), Board(305)];
            request.EnemyBoard[2].Stealth = true;
            request.EnemyBoard[3].Immune = true;
            request.ChoiceType = "GENERAL";
            request.ChoiceSource = arcaneSeal;
            request.ChoiceOptions = new[] { missiles, buff, glare, summonAbility }
                .Select((id, index) => Hand(id, 400 + index)).ToArray();

            Assert(CthunRules.IsAbility(glareAlias) && !CthunRules.IsAbility(fanatic), "incorrect C'Thun ability IDs");
            foreach (int previousMask in new[] { 0, 0b0001 })
            {
                request.OwnCthunUsedAbilities = previousMask == 0 ? [] : [missiles];
                foreach (var (id, bit) in new[] { (missiles, 1), (buff, 2), (glare, 4), (glareAlias, 4), (summonAbility, 8) })
                {
                    var game = Build(request);
                    var own = game.Player1;
                    Assert(CthunRules.Progress(own) == previousMask, "C'Thun test failed to import the starting ledger");
                    var targets = CthunRules.LiveGlareTargets(game, own);
                    Assert(targets.SequenceEqual(game.Player2.BoardZone.Take(2)), "Glare offered an ineligible character or missed an enemy minion");
                    var target = (Minion)targets[0];
                    Assert(!CthunRules.TrySimulateLiveAbility(game, own, fanatic), "Fanatic resolved as a C'Thun ability");
                    Assert(CthunRules.TrySimulateLiveAbility(game, own, id, bit == 4 ? target : null), $"failed to simulate {id}");
                    Assert(CthunRules.Progress(own) == (previousMask | bit), $"{id} set the wrong C'Thun ledger bits");
                    Assert(own.HandZone.Single().Card.Id == crocolisk &&
                        game.IdEntityDic.Values.Where(e => CthunRules.IsAbility(e.Card.Id)).Single()[GameTag.ZONE] == (int)Zone.REMOVEDFROMGAME,
                        $"{id} leaked the temporary ability entity into hand or play");
                    switch (bit)
                    {
                        case 1:
                            Assert(game.Player2.Hero.Damage + game.Player2.BoardZone.Sum(m => m.Damage) == 6,
                                "C'Thun missiles did not deal six total damage");
                            break;
                        case 2:
                            Assert(own.BoardZone.Count == 2 && own.BoardZone.All(m => m.AttackDamage == 6 && m.Health == 9),
                                "C'Thun failed to give two distinct friendlies +2/+2");
                            break;
                        case 4:
                            Assert(target.Damage == 5 && own.Hero.Damage == 3, "Glare did not deal and heal five damage");
                            break;
                        case 8:
                            var summoned = own.BoardZone.Where(m => m.Card.Id == fanatic).ToArray();
                            Assert(summoned.Length == 2 && summoned.All(m => m.AttackDamage == 2 && m.Health == 2),
                                "C'Thun did not summon two 2/2 Fanatics");
                            break;
                    }
                }
            }

            var normalBoard = request.OwnBoard;
            request.OwnBoard = [Board(202)];
            var oneFriendly = Build(request);
            Assert(CthunRules.TrySimulateLiveAbility(oneFriendly, oneFriendly.Player1, buff) &&
                oneFriendly.Player1.BoardZone.Single() is { AttackDamage: 6, Health: 9 },
                "C'Thun should buff a lone friendly minion once");
            request.OwnBoard = Enumerable.Range(202, 6).Select(Board).ToArray();
            var oneSlot = Build(request);
            Assert(CthunRules.TrySimulateLiveAbility(oneSlot, oneSlot.Player1, summonAbility) &&
                oneSlot.Player1.BoardZone.Count == 7 && oneSlot.Player1.BoardZone.Count(m => m.Card.Id == fanatic) == 1,
                "C'Thun's temporary ability occupied the last board slot or summoned past the board limit");
            request.OwnBoard = normalBoard;

            request.ChoiceOptions[2] = Hand(glareAlias, 402);
            var ranked = ChooseLive(states =>
            {
                Assert(states.Length == 19, "expected 8 missile worlds, 8 buff worlds, 2 Glare targets and 1 summon");
                for (int i = 0; i < states.Length; i++)
                {
                    var state = states[i];
                    int bit = i < 8 ? 1 : i < 16 ? 2 : i < 18 ? 4 : 8;
                    var progress = state.Tokens.Single(t => t.CardId == "GLOBAL_CTHUN_PROGRESS" && t.Zone == 6);
                    Assert(progress.Attrs[15..19].SequenceEqual(Enumerable.Range(0, 4).Select(b => (float)(((bit | 1) >> b) & 1))) &&
                        state.Tokens.All(t => !CthunRules.IsAbility(t.CardId)) && state.OwnDeck.Single().Count == 2,
                        "C'Thun choice encoded incorrect progress, ability entities or deck counts");
                }
                return Enumerable.Range(0, states.Length).Select(i => (float)i).ToArray();
            });
            Assert(Score(missiles) == 3.5 && Score(buff) == 11.5 && Score(glareAlias) == 17 && Score(summonAbility) == 18,
                "C'Thun choices used the wrong score aggregation");

            request.EnemyBoard = [Board(302)];
            request.EnemyHero.Damage = 26;
            ranked = ChooseLive(states => new float[states.Length]);
            Assert(Score(missiles) is > 0 and < 12 && !Lethal(missiles), "a partly lethal missile roll was marked guaranteed lethal");

            request.EnemyBoard = [];
            request.EnemyHero.Damage = 24;
            ranked = ChooseLive(states =>
            {
                Assert(states.Length == 18 && states[16].Tokens.Single(t => t.CardId == "GLOBAL_CTHUN_PROGRESS").Attrs[17] == 1,
                    "targetless Glare did not produce a sample with its ledger bit");
                return new float[states.Length];
            });
            Assert(Score(missiles) == 12 && Lethal(missiles), "guaranteed immediate missile lethal was not recognized");
            var rollout = Request("WARRIOR", [], [yeti, yeti]);
            rollout.ChoiceType = "GENERAL";
            rollout.ChoiceSource = "BE_204";
            rollout.ChoiceOptions = [Hand(buff, 400), Hand(summonAbility, 401)];
            rollout.OwnBoard = [new LiveBoardEntityDto
            {
                EntityId = 202, CardId = yeti, Attack = 4, Health = 5, NumTurnsInPlay = 2, Exhausted = false
            }];
            var policy = new BeamVerifyEvaluator
            {
                Prior = (_, _, a) => a.ActionType == 1 && a.SourceCardId == yeti && a.TargetIsEnemyHero
                    ? 20 : a.ActionType == AutoEnd ? 10 : 0
            };
            var batches = new List<AutoEvent[][]>();
            var response = AutoAdvisorChoose(rollout, meta, null, null, new BrainOptions(), (states, histories) =>
            {
                batches.Add(histories);
                return Enumerable.Repeat(batches.Count == 1 ? 0f : 2f, states.Length).ToArray();
            }, "smoke", 0, System.Diagnostics.Stopwatch.StartNew(), policy, new AutoSearchOptions() with
            {
                ReplyMode = "ev_reply_crn", TruncPlies = 2, TruncWorlds = 6, ReplyBlend = 0.5
            });
            Assert(batches[0].Length == 5 && policy.PolicyBatches.First().Length == 5,
                "C'Thun rollout did not batch the four buff worlds and summon together");
            Assert(batches[0].All(h => h.Any(e => e.IsOwn && e.SourceCardId == yeti && e.EventType == 2) &&
                h.Last() is { IsOwn: true, EventType: AutoEnd + 1 }),
                "C'Thun critic saw an unspent attack or missing end-turn history");
            Assert(batches.Count == 2 && batches[1].Length == 8 && batches[1].All(h =>
                h.Any(e => !e.IsOwn && e.SourceCardId == yeti && e.EventType == 2) &&
                h.Last() is { IsOwn: true, EventType: AutoEnd + 1 }),
                "expected four opponent EOT worlds per ability with flipped attack history");
            double expected = ProbToLogit(0.25 + 0.5 * (1 - ScoreToProb(2)));
            Assert(System.Text.Json.JsonSerializer.SerializeToElement(response).GetProperty("options").EnumerateArray()
                .All(o => Math.Abs(o.GetProperty("score").GetDouble() - expected) < 0.0001),
                "opponent reply was not blended in probability space");

            // Identify each random board by the two buffed slots, even after the perspective flips.
            rollout.OwnBoard = Enumerable.Range(202, 6).Select(Board).ToArray();
            var passPolicy = new BeamVerifyEvaluator { Prior = (_, _, a) => a.ActionType == AutoEnd ? 10 : 0 };
            static int BuffMask(AutoState state) => state.Tokens
                .Where(t => t.CardId == yeti && t.Zone is 4 or 5 && t.Attrs[0] > 0.5f)
                .Sum(t => 1 << t.Slot);
            int[] ownMasks = [], replyMasks = [];
            float[] replyLogits = [3, 2, 1, -3];
            int batch = 0;
            var varied = AutoAdvisorChoose(rollout, meta, null, null, new BrainOptions(), (states, _) =>
            {
                if (++batch == 1)
                {
                    ownMasks = states.Take(4).Select(BuffMask).ToArray();
                    return [-1, -1, -1, 3, 0];
                }
                replyMasks = states.Select(BuffMask).Where(mask => mask != 0).ToArray();
                return states.Select(s => BuffMask(s) == 0 ? 0f : replyLogits[Array.IndexOf(ownMasks, BuffMask(s))]).ToArray();
            }, "smoke", 0, System.Diagnostics.Stopwatch.StartNew(), passPolicy, new AutoSearchOptions() with
            {
                ReplyMode = "ev_reply_crn", TruncPlies = 2, TruncWorlds = 4, ReplyBlend = 0.5
            });
            Assert(batch == 2 && ownMasks.Distinct().Count() == 4 && replyMasks.Order().SequenceEqual(ownMasks.Order()),
                $"expected one reply per buff world: own [{string.Join(",", ownMasks)}], replies [{string.Join(",", replyMasks)}]");
            double meanReply = replyLogits.Average(v => 1 - ScoreToProb(v));
            double buffScore = System.Text.Json.JsonSerializer.SerializeToElement(varied).GetProperty("options").EnumerateArray()
                .Single(o => o.GetProperty("cardId").GetString() == buff).GetProperty("score").GetDouble();
            Assert(Math.Abs(buffScore - ProbToLogit(0.25 + 0.5 * meanReply)) < 0.0001,
                "C'Thun buff did not blend all four random worlds' reply probabilities equally");
            Console.WriteLine("advisor-live-smoke: C'Thun live ability choice passed");

            static LiveBoardEntityDto Board(int id) => new() { EntityId = id, CardId = yeti, Attack = 4, Health = 7 };

            double Score(string id) => ranked[id].GetProperty("score").GetDouble();
            bool Lethal(string id) => ranked[id].GetProperty("lethal").GetBoolean();

            Dictionary<string, System.Text.Json.JsonElement> ChooseLive(Func<AutoState[], float[]> values)
            {
                int calls = 0;
                var result = AutoAdvisorChoose(request, meta, null, null, new BrainOptions(), (states, _) =>
                {
                    calls++;
                    return values(states);
                }, "smoke", 0, System.Diagnostics.Stopwatch.StartNew());
                Assert(calls == 1, "C'Thun choice did not use a single evaluation batch");
                return System.Text.Json.JsonSerializer.SerializeToElement(result).GetProperty("options").EnumerateArray()
                    .ToDictionary(option => option.GetProperty("cardId").GetString());
            }
        }

        void VerifyCthunDomainSources()
        {
            Check("BE_014", 61, ["BE_014"]);
            Check("BE_014", 61, ["BE_014", yeti]);
            Check("BE_014", 61, ["BE_014", "BE_014"]);
            Check("BE_204", 61, ["BE_204", yeti]);
            Check("BE_204", 0, ["BE_204", "BE_204"]);
            Check("BE_771", 61, [yeti]);

            void Check(string source, int sourceId, string[] board)
            {
                var request = Request("WARRIOR", []);
                request.ChoiceType = "GENERAL";
                request.ChoiceSource = source;
                request.ChoiceSourceEntityId = sourceId;
                request.ChoiceOptions = [Hand("BE_013t2", 400), Hand(summonAbility, 401)];
                if (source == "BE_771")
                    request.OwnHero.Weapon = new LiveWeaponDto { CardId = source, Attack = 2, Durability = 2 };
                request.OwnBoard = board.Select((id, i) => new LiveBoardEntityDto
                {
                    EntityId = i == 0 && source != "BE_771" ? 61 : 100, CardId = id,
                    Attack = Cards.FromId(id).ATK, Health = Cards.FromId(id).Health,
                    // Only legacy requests should infer the source from turns in play.
                    NumTurnsInPlay = sourceId == 0 ? i : 0
                }).ToArray();
                int worlds = 0;
                AutoAdvisorChoose(request, meta, null, null, new BrainOptions(), (states, _) =>
                {
                    foreach (var state in states.Where(s => s.Tokens.Single(t => t.CardId == "GLOBAL_CTHUN_PROGRESS").Attrs[16] == 1))
                    {
                        worlds++;
                        var minions = state.Tokens.Where(t => t.Zone == 4).OrderBy(t => t.Slot).ToArray();
                        Assert(minions.Length == board.Length, "Domain changed the board size");
                        for (int i = 0; i < board.Length; i++)
                        {
                            var body = request.OwnBoard[i];
                            int bonus = body.EntityId == 61 ? 0 : 2;
                            Assert(minions[i].Attrs[0] == (body.Attack + bonus) / 10f &&
                                minions[i].Attrs[1] == (body.Health + bonus) / 10f,
                                $"Domain from {source}/{sourceId} gave the wrong stats to {body.CardId}/{body.EntityId}");
                        }
                    }
                    return new float[states.Length];
                }, "smoke", 0, System.Diagnostics.Stopwatch.StartNew());
                Assert(worlds == 8, $"expected eight Domain samples from {source}, got {worlds}");
            }
        }

        void VerifyLiveEnchantmentSafety()
        {
            // 2026-12-14 17:38:31: Arcane Seal against five enchanted minions.
            const string missiles = "BE_013t1", glare = "BE_013t3";
            var request = Request("DRUID", []);
            request.EnemyBoard = new[] { "CORE_ETC_111", "CORE_ULD_280", "BE_723", "CORE_CFM_753", "CORE_BT_321" }
                .Select((id, i) => Body(300 + i, id, "CATA_567e")).ToArray();
            request.ChoiceType = "GENERAL";
            request.ChoiceSource = arcaneSeal;
            request.ChoiceOptions = new[] { missiles, "BE_013t2", glare, summonAbility }
                .Select((id, i) => Hand(id, 400 + i)).ToArray();
            foreach (var option in request.ChoiceOptions)
            {
                var game = Build(request);
                game.SetRandomSeed(1);
                var enemies = game.Player2.BoardZone;
                var original = enemies.Select(m => m.Id).ToHashSet();
                var target = option.CardId == glare ? CthunRules.LiveGlareTargets(game, game.Player1).First() : null;
                Assert(CthunRules.TrySimulateLiveAbility(game, game.Player1, option.CardId, target),
                    $"could not simulate {option.CardId} against CATA_567e");
                if (option.CardId == missiles)
                    Assert(enemies.Count(m => original.Contains(m.Id)) < original.Count, "C'Thun missiles killed no enchanted minion");
                if (option.CardId == glare)
                    Assert(enemies.All(m => m.Id != target.Id), "C'Thun Glare did not kill its enchanted target");
            }

            var result = AutoAdvisorChoose(request, meta, null, null, new BrainOptions(),
                (states, _) => new float[states.Length], "smoke", 0, System.Diagnostics.Stopwatch.StartNew());
            var response = System.Text.Json.JsonSerializer.SerializeToElement(result);
            var offered = request.ChoiceOptions.Select(o => (o.EntityId, o.CardId)).ToHashSet();
            Assert(response.GetProperty("ok").GetBoolean() &&
                response.GetProperty("options").EnumerateArray().All(o =>
                    offered.Remove((o.GetProperty("entityId").GetInt32(), o.GetProperty("cardId").GetString())) &&
                    double.IsFinite(o.GetProperty("score").GetDouble())) && offered.Count == 0,
                "Arcane Seal did not rank all four enchanted-board choices");

            var targeted = Request("DRUID", []);
            targeted.EnemyBoard = [Body(903, yeti, "CATA_567e", "EDR_494e", "CATA_563e2")];
            var ids = new Dictionary<int, int>();
            var stacked = BuildLiveSnapshot(targeted, meta, [], out _, ids);
            int victim = stacked.Player2.BoardZone.Single().Id;
            Assert(TrySimulateTargetChoice(stacked, ids, 903, arcaneSeal, glare) &&
                stacked.Player2.BoardZone.All(m => m.Id != victim), "Glare failed against stacked live enchantments");

            var failures = new List<string>();
            var enchantments = Cards.All.Where(IsBehavioralEnchantment).Select(c => c.Id).Distinct().Order().ToArray();
            foreach (var id in enchantments)
            foreach (bool friendly in new[] { true, false })
            foreach (bool lethal in new[] { true, false })
            {
                try
                {
                    var fixture = Request("DRUID", []);
                    var body = Body(301, yeti, id);
                    if (friendly) fixture.OwnBoard = [body];
                    else fixture.EnemyBoard = [body];
                    var game = BuildLiveSnapshot(fixture, meta, [], out _);
                    var owner = friendly ? game.Player1 : game.Player2;
                    var minion = owner.BoardZone.Single();
                    if (lethal)
                    {
                        minion.TakeDamage(owner.Opponent.Hero, 5);
                        game.DeathProcessingAndAuraUpdate();
                    }
                    Assert(game.Process(EndTurnTask.Any(game.Player1)), "end turn rejected");
                }
                catch (Exception ex)
                {
                    failures.Add($"{id} {(friendly ? "friendly" : "enemy")} {(lethal ? "lethal" : "living")}: {ex}");
                }
            }
            Console.WriteLine($"advisor-live-smoke: {enchantments.Length} behavioral live enchantments, {failures.Count} failures");
            Assert(enchantments.Length > 0 && failures.Count == 0, string.Join(Environment.NewLine, failures));

            static LiveBoardEntityDto Body(int entityId, string cardId, params string[] enchantments) =>
                new() { EntityId = entityId, CardId = cardId, Attack = 1, Health = 1, Enchantments = enchantments };
        }

        void VerifyHandManaLiveProgress()
        {
            var merithra = Hand("CATA_140");
            var broodwatcher = Hand("CATA_132", 101);
            merithra.ScriptData1 = broodwatcher.ScriptData1 = 1;
            var request = Request("DRUID", [merithra, broodwatcher, Hand("CS2_172", 102)]);
            var fair = Fair(Build(request));
            var cache = new TurnEvalCache(fair, fair.FingerprintGame.Player1, null, new BrainOptions());
            Check(fair, false, 24, 7, cache);

            var other = fair.FingerprintGame.Player1.HandZone.Single(card => card.Card.Id == "CS2_172");
            var after = fair.Apply(BotAction.From(PlayOption(fair.FingerprintGame.Player1.Options(), other.Id)));
            Check(after, true, 26, 9, cache);
            cache.ReleaseTokens();

            merithra.PoweredUp = broodwatcher.PoweredUp = true;
            Check(Fair(Build(request)), true, 25, 8);
            Console.WriteLine("advisor-live-smoke: Merithra and Broodwatcher live progress and glow passed");

            void Check(FairBotState state, bool powered, int merithraSpent, int broodwatcherSpent, TurnEvalCache evalCache = null)
            {
                var game = state.FingerprintGame;
                var player = game.Player1;
                var encoded = Encode(state, evalCache);
                foreach (var (id, spent) in new[] { (merithra.CardId, merithraSpent), (broodwatcher.CardId, broodwatcherSpent) })
                {
                    var card = player.HandZone.Single(entity => entity.Card.Id == id);
                    Assert(game.HistoryFacts.Query.ManaSpentWhileHolding(card.Id, player.Id) == spent &&
                        PoweredUp.IsMet(card) == powered &&
                        encoded.Tokens.Single(token => token.Zone == 3 && token.CardId == id).Attrs[35] == (powered ? 1f : 0f),
                        $"{id} did not sync {spent} mana spent or its PoweredUp hand attribute");
                }
            }
        }

        void VerifyGlobalLiveProgress()
        {
            var request = Request("DRUID", []);
            request.OwnHeraldProgress = 3;
            request.OwnHeraldProfile = (int)CardClass.DRUID;
            request.OwnImbue = 2;
            request.OwnCorpsesSpent = 12;
            request.OwnHeroPortal = 5;
            request.OwnSpellSchools = [1, 4, 4, 0, 8];
            request.OwnHero.SpellsPlayedThisGame = 5;
            request.OwnDrSummons = 4;
            request.EnemyHeraldProgress = 99;
            request.EnemyHeraldProfile = (int)CardClass.MAGE;
            request.EnemyImbue = 99;
            request.EnemyCorpsesSpent = 600;
            request.EnemyHeroPortal = 7;
            request.EnemyDrSummons = 200;
            request.EnemySpellSchools = [7];
            request.EnemyHero.SpellsPlayedThisGame = 2;
            request.EnemyDeadMinions = ["WON_310", fanatic];
            var game = Restore(Build(request));
            Assert(game.Player1[HeraldRules.Profile] == (int)CardClass.DRUID &&
                game.Player1[GameTag.CORPSES_SPENT_THIS_GAME] == 12 && game.Player1.Hero[(GameTag)4717] == 5 &&
                game.Player2[HeraldRules.Progress] == 32 && game.Player2[HeraldRules.Profile] == (int)CardClass.MAGE &&
                game.Player2[GameTag.IMBUE] == 32 && game.Player2[GameTag.CORPSES_SPENT_THIS_GAME] == 512 &&
                game.Player2.Hero[(GameTag)4717] == 7 && game.Player2[(GameTag)32702] == 128,
                "live global tags did not survive snapshot restore");
            Assert(game.Player2.GraveyardZone.Any(entity => entity.Card.Id == fanatic) &&
                game.Player1.GraveyardZone.All(entity => entity.Card.Id != fanatic) &&
                game.HistoryFacts.Query.Deaths().Any(death => death.ControllerId == game.Player2.Id && death.DbfId == Cards.FromId(fanatic).AssetId),
                "enemy dead minions were not attributed to the enemy");
            var casts = game.HistoryFacts.Query.Casts().Where(cast => cast.ControllerId == game.Player1.Id).ToArray();
            Assert(casts.Length == 5 && casts.All(cast => cast.Turn == game.Turn - 1 &&
                cast.CasterKind == HistoryCastKind.LiveSnapshot && !cast.DefinitionKnown) &&
                casts.Select(cast => cast.SpellSchool).Order().SequenceEqual([0, 0, 0, 1, 4]),
                "live spell casts did not reconstruct the distinct schools and total");

            var fair = Fair(game);
            var cache = new TurnEvalCache(fair, fair.FingerprintGame.Player1, null, new BrainOptions());
            var encoded = Encode(fair, cache);
            var dense = encoded.Dense128;
            Assert(dense.Length == 128 && dense[110] == 0.75f && dense[112] == 0.4f &&
                dense[114] == 0.4f && dense[116] == 0.5f && dense[118] == 2f / 7 &&
                dense[117] == 0.2f && dense[119] == 1f / 7 && dense[121] >= 1f / 15,
                "live global progress did not reach the expected dense features");
            var schools = encoded.Tokens.Single(token => token.CardId == "GLOBAL_SPELL_SCHOOLS" && token.Zone == 6);
            Assert(schools.Attrs.Length == 44 && schools.Attrs[15..22].SequenceEqual([1f, 0f, 0f, 1f, 0f, 0f, 0f]),
                "live spell school bits did not reach the token");
            request.OwnSpellSchools = [2, 7];
            schools = Encode(Fair(Build(request)), cache).Tokens.Single(token => token.CardId == "GLOBAL_SPELL_SCHOOLS" && token.Zone == 6);
            Assert(schools.Attrs[15..22].SequenceEqual([0f, 1f, 0f, 0f, 0f, 0f, 1f]),
                "school masks with equal populations collided in the effect token cache");
            cache.ReleaseTokens();
            Console.WriteLine("advisor-live-smoke: live global progress, snapshot, and token cache passed");
        }

        static FairBotState Fair(Game game) => FairBotState.Create(game, 1, 17, DeckStyle.Control);

        static AutoState Encode(FairBotState state, TurnEvalCache cache = null) =>
            EncodeAutoState(state.FingerprintGame, state.FingerprintGame.Player1, state.Facts, [], new double[12],
                0, out _, cache: cache);

        void VerifySilencedLiveSync()
        {
            foreach (bool silenced in new[] { false, true })
            {
                // Taunt here stands for a keyword gained after the silence.
                var request = Request("DRUID", []);
                request.OwnBoard = [new LiveBoardEntityDto {
                    EntityId = 611, CardId = "DINO_410", Attack = 0, Health = 3, Taunt = true, Silenced = silenced }];
                var egg = Build(request).Player1.BoardZone.Single();
                Assert(egg.IsSilenced == silenced && egg.HasDeathrattle == !silenced,
                    $"live egg has the wrong deathrattle state (silenced={silenced})");
                Assert(egg.HasTaunt && egg.AttackDamage == 0 && egg.Health == 3,
                    $"live egg lost its live stats or keywords (silenced={silenced})");
            }
        }

        void VerifyUnknownDeadMinions()
        {
            var request = Request("MAGE", []);
            request.OwnDeadMinions = ["CATA_131", "WON_310", "UNKNOWN_XYZ_999"];
            var game = Build(request);
            Assert(game != null, "unknown live dead minions stopped snapshot construction");
            Console.WriteLine("advisor-live-smoke: unknown dead minions passed");
        }

        void VerifyUnknownHandMinionFallback()
        {
            var request = Request("MAGE", [new LiveHandCardDto {
                EntityId = 704, CardId = "WON_310", CardType = "MINION", Cost = 3,
                Attack = 4, Health = 5, Taunt = true
            }]);
            var warnings = new List<string>();
            var game = BuildLiveSnapshot(request, meta, warnings, out _);
            var hand = game.Player1.HandZone.Single();
            Assert(hand.Card.Id == "CS2_182" && hand is Minion minion && hand.Cost == 3 &&
                minion.AttackDamage == 4 && minion.Health == 5 && minion.HasTaunt,
                "unknown hand minion did not use the live 3-cost 4/5 Taunt fallback");
            Assert(game.Player1.Options().Any(option => option.PlayerTaskType == PlayerTaskType.PLAY_CARD &&
                option.Source.Id == hand.Id), "unknown hand minion was not playable");
            Assert(warnings.Count == 1 && warnings[0].Contains("已按白板属性近似", StringComparison.Ordinal),
                "unknown hand minion did not emit the approximation warning");
            Console.WriteLine("advisor-live-smoke: unknown hand minion fallback passed");
        }

        void VerifyFelwoodTreantLiveProgress()
        {
            var ready = new LiveHandCardDto {
                EntityId = 701, CardId = "CATA_131", Cost = Cards.FromId("CATA_131").Cost,
                PoweredUp = true, ScriptData2 = 1
            };
            var partial = new LiveHandCardDto {
                EntityId = 702, CardId = "CATA_131", Cost = Cards.FromId("CATA_131").Cost,
                ScriptData1 = 2
            };
            var request = Request("MAGE", [ready, partial]);
            request.OwnHero.BaseMana = 4;
            request.OwnHero.MaxMana = 10;
            var game = Build(request);
            var treants = game.Player1.HandZone.Where(card => card.Card.Id == "CATA_131").ToArray();
            var progress = treants.Select(card => game.HistoryFacts.Query.ManaSpentWhileHolding(card.Id, game.Player1.Id)).Order().ToArray();
            Assert(progress.SequenceEqual([2, 4]),
                $"live Felwood Treant history did not restore 4/2 mana progress: [{string.Join(',', progress)}]");
            Play(game, treants.Single(card => game.HistoryFacts.Query.ManaSpentWhileHolding(card.Id, game.Player1.Id) == 4).Id);
            Assert(game.Player1.BaseMana == 5, "charged Felwood Treant did not grant a permanent empty crystal");

            request = Request("MAGE", [
                new LiveHandCardDto {
                    EntityId = 703, CardId = "CATA_131", Cost = Cards.FromId("CATA_131").Cost,
                    ScriptData1 = 2
                }
            ]);
            request.OwnHero.BaseMana = 4;
            game = Build(request);
            Play(game, game.Player1.HandZone.Single().Id);
            Assert(game.Player1.BaseMana == 4, "partially charged Felwood Treant granted a permanent crystal early");

            request = Request("MAGE", [
                new LiveHandCardDto {
                    EntityId = 704, CardId = "CATA_131", Cost = Cards.FromId("CATA_131").Cost,
                    ScriptData1 = 2
                },
                Hand("CS2_172", 705)
            ]);
            request.OwnHero.BaseMana = 4;
            game = Build(request);
            var dynamicTreant = game.Player1.HandZone.Single(card => card.Card.Id == "CATA_131");
            Assert(game.HistoryFacts.Query.ManaSpentWhileHolding(dynamicTreant.Id, game.Player1.Id) == 2,
                "partial live Felwood Treant progress was not recorded");
            Play(game, game.Player1.HandZone.Single(card => card.Card.Id == "CS2_172").Id);
            Assert(game.HistoryFacts.Query.ManaSpentWhileHolding(dynamicTreant.Id, game.Player1.Id) == 4,
                "live Felwood Treant did not accumulate later mana spent while held");
            Play(game, game.Player1.HandZone.Single(card => card.Card.Id == "CATA_131").Id);
            Assert(game.Player1.BaseMana == 5,
                "Felwood Treant did not charge from two mana spent while held");
            Console.WriteLine("advisor-live-smoke: Felwood Treant live progress passed");
        }

        void VerifyTargetChoiceSimulation()
        {
            var heroRequest = Request("MAGE", []);
            heroRequest.OwnHero.EntityId = 901;
            heroRequest.EnemyHero = new LiveHeroDto { EntityId = 902, Class = "MAGE", BaseHealth = 5 };
            var ids = new Dictionary<int, int>();
            var heroGame = BuildLiveSnapshot(heroRequest, meta, [], out _, ids);
            Assert(TrySimulateTargetChoice(heroGame, ids, 902, "BE_204", "BE_013t3") &&
                heroGame.State == State.COMPLETE && heroGame.Player1.PlayState == PlayState.WON,
                "C'Thun Deal 5 did not kill a 5-health enemy hero");

            var minionRequest = Request("MAGE", []);
            minionRequest.EnemyBoard = [new LiveBoardEntityDto { EntityId = 903, CardId = "BE_204", Attack = 5, Health = 5 }];
            ids = new Dictionary<int, int>();
            var minionGame = BuildLiveSnapshot(minionRequest, meta, [], out _, ids);
            Assert(TrySimulateTargetChoice(minionGame, ids, 903, "BE_204", "BE_013t3") &&
                minionGame.Player2.BoardZone.All(m => m.Id != ids.First(p => p.Value == 903).Key),
                "C'Thun Deal 5 did not remove a lethal 5/5 minion");

            var shieldRequest = Request("MAGE", []);
            shieldRequest.EnemyBoard = [new LiveBoardEntityDto { EntityId = 904, CardId = "BE_204", Attack = 5, Health = 5, DivineShield = true }];
            ids = new Dictionary<int, int>();
            var shieldGame = BuildLiveSnapshot(shieldRequest, meta, [], out _, ids);
            Assert(TrySimulateTargetChoice(shieldGame, ids, 904, "BE_204", "BE_013t3") &&
                shieldGame.Player2.BoardZone.Single().HasDivineShield == false && shieldGame.Player2.BoardZone.Single().Health == 5,
                "C'Thun Deal 5 did not pop Divine Shield cleanly");
            foreach (var (source, damage) in new[] { ("BE_771", 5), ("BE_013", 20), ("BE_726", 6) })
        {
            var request = Request("MAGE", []);
                request.OwnHero.Damage = 20;
                request.EnemyHero.EntityId = 902;
                request.OwnCthunUsedAbilities = ["BE_013t1", "BE_013t2", "BE_013t3", "BE_013t4"];
                if (source == "BE_013")
                    request.OwnBoard = [new() { EntityId = 61, CardId = source, Attack = 10, Health = 10 }];
                if (source == "BE_726")
                    request.OwnBoard = [new() { EntityId = 100, CardId = "CS2_142", Attack = 2, Health = 2, SpellPower = 1 }];
                ids = [];
                var game = BuildLiveSnapshot(request, meta, [], out _, ids);
                Assert(TrySimulateTargetChoice(game, ids, 902, source, "") &&
                    game.Player2.Hero.Damage == damage && game.Player1.Hero.Damage == 20 - damage,
                    $"{source} Glare expected {damage} damage and healing, got {game.Player2.Hero.Damage} and {20 - game.Player1.Hero.Damage}");
            }
            Console.WriteLine("advisor-live-smoke: target choice damage pipeline passed");
        }

        void VerifyDormantLiveSync()
        {
            var request = Request("DRUID", []);
            request.OwnBoard = [new LiveBoardEntityDto {
                EntityId = 601, CardId = "CORE_GIL_531", Attack = 3, Health = 4,
                Enchantments = ["JAIL_850e2"]
            }];
            request.EnemyBoard = [
                new LiveBoardEntityDto { EntityId = 602, CardId = "JAIL_850", Attack = 1, Health = 3 },
                new LiveBoardEntityDto {
                    EntityId = 603, CardId = "CORE_UNG_809", Attack = 1, Health = 2,
                    Dormant = 1, DormantTurns = 1, Enchantments = ["JAIL_850e2", "JAIL_850e"]
                }
            ];
            var game = Build(request);
            var dormant = game.Player2.BoardZone.Single(card => card.Card.Id == "CORE_UNG_809");
            var awake = game.Player1.BoardZone.Single(card => card.Card.Id == "CORE_GIL_531");
            Assert(dormant.IsDormant && dormant.Untouchable && DormantRules.HasState(dormant),
                "live dormant minion did not receive DormantRules state");
            Assert(awake.AttackDamage == 3 && awake.Health == 4,
                "awake minion with hidden dormant buff was double-buffed");
            Assert(game.Process(EndTurnTask.Any(game.Player1)) && game.Process(EndTurnTask.Any(game.Player2)),
                "could not advance through dormant minion's turn");
            dormant = game.Player2.BoardZone.Single(card => card.Card.Id == "CORE_UNG_809");
            Assert(!dormant.IsDormant && !dormant.Untouchable && dormant.AttackDamage == 4 && dormant.Health == 5,
                "live dormant minion did not awaken with its hidden +3/+3 buff");
        }

        void VerifyNativeDormantTaunt()
        {
            var request = Request("DRUID", []);
            request.OwnHero.Attack = 1;
            var token = new LiveBoardEntityDto {
                EntityId = 604, CardId = "EDR_840t2", Attack = 5, Health = 5, Taunt = true,
                Dormant = 0, DormantTurns = 0
            };
            request.EnemyBoard = [token];
            var game = Build(request);
            var awake = game.Player2.BoardZone.Single();
            Assert(!awake.IsDormant && awake[GameTag.UNTOUCHABLE] == 0 && awake[GameTag.DORMANT_VISUAL] == 0 &&
                awake.HasTaunt && awake.AttackDamage == 5 && awake.Health == 5,
                "live EDR_840t2 was not restored as an awake 5/5 Taunt");
            var attacks = game.Player1.Options().Where(t => t.PlayerTaskType == PlayerTaskType.HERO_ATTACK).ToArray();
            Assert(attacks.Any(t => t.ActionTarget?.Id == awake.Id) &&
                !attacks.Any(t => t.ActionTarget?.Id == game.Player2.Hero.Id),
                "awake EDR_840t2 did not force the hero to attack the Taunt");

            token.Dormant = 1;
            token.DormantTurns = 2;
            var dormant = Build(request).Player2.BoardZone.Single();
            Assert(dormant.IsDormant && dormant[GameTag.UNTOUCHABLE] == 1,
                "live dormant EDR_840t2 did not remain dormant and untouchable");

            token.DormantTurns = 1;
            token.Taunt = false;
            token.Lifesteal = false;
            token.Enchantments = ["EDR_840t2e1"];
            var nativeGame = Build(request);
            Assert(nativeGame.Process(EndTurnTask.Any(nativeGame.Player1))
                && nativeGame.Process(EndTurnTask.Any(nativeGame.Player2)),
                "could not advance through sleeping Dreadseed Serpent's turn");
            var serpent = nativeGame.Player2.BoardZone.Single();
            Assert(!serpent.IsDormant && !serpent.Untouchable,
                "sleeping Dreadseed Serpent did not awaken after its 1 remaining turn");
            Assert(serpent.HasTaunt && serpent.HasLifeSteal, "awakened Serpent lost Taunt or Lifesteal");

            foreach (bool silenced in new[] { false, true })
            {
                var mage = Request("MAGE", [Hand("CS2_029")], [yeti]);
                mage.OwnHero.CardId = "HERO_08";
                mage.OwnHero.HeroPowerId = "CS2_034";
                mage.EnemyBoard = [new LiveBoardEntityDto {
                    EntityId = 613, CardId = "EDR_840t1", Attack = 3, Health = 3,
                    Dormant = 1, DormantTurns = 1, Elusive = false, Silenced = silenced
                }];
                var duel = Build(mage);
                var target = duel.Player2.BoardZone.Single();
                Assert(target.IsDormant && target.Untouchable, "live Crow should start dormant");
                Assert(duel.Process(EndTurnTask.Any(duel.Player1)) && !target.IsDormant && !target.Untouchable
                    && duel.Process(EndTurnTask.Any(duel.Player2)) && duel.CurrentPlayer == duel.Player1,
                    $"Crow did not awaken on the enemy turn (silenced={silenced})");
                Assert(target.CantBeTargetedBySpells == !silenced && target.CantBeTargetedByHeroPowers == !silenced,
                    $"incorrect Elusive after Crow awakened (silenced={silenced})");
                var options = duel.Player1.Options().ToArray();
                foreach (var action in new[] { PlayerTaskType.PLAY_CARD, PlayerTaskType.HERO_POWER })
                {
                    var targets = options.Where(task => task.PlayerTaskType == action
                        && (action == PlayerTaskType.HERO_POWER || task.Source.Card.Id == "CS2_029"))
                        .Select(task => task.Target).ToArray();
                    Assert(targets.Contains(duel.Player2.Hero), $"{action} has no legal enemy hero target");
                    Assert(targets.Contains(target) == silenced, $"{action} target mismatch for Crow (silenced={silenced})");
                }
            }
        }

        void VerifyOverloadLiveSync()
        {
            // The client counts overloaded crystals in RESOURCES_USED as well as OVERLOAD_LOCKED.
            var request = Request("SHAMAN", []);
            request.OwnHero.BaseMana = 5;
            request.OwnHero.UsedMana = 4;
            request.OwnHero.OverloadLocked = 1;
            var game = Build(request);
            Assert(game.Player1.RemainingMana == 1 && game.Player1.OverloadLocked == 1,
                $"overload was charged twice ({game.Player1.RemainingMana} mana left instead of 1)");
        }

        void VerifyStoredTreantAndOldGodAlias()
        {
            var stored = Hand("MEND_046t");
            stored.StoredSpellCardId = "TLC_230";
            stored.ScriptData1 = 987654;
            var request = Request("DRUID", [stored]);
            request.EnemyBoard = [new LiveBoardEntityDto { EntityId = 201, CardId = "TIME_035", Attack = 3, Health = 3 }];
            var game = Build(request);
            var treant = game.Player1.HandZone.Single();
            Assert(PayloadRules.Entries(treant, 1).FirstOrDefault()?.Card?.Id == "TLC_230" &&
                treant[GameTag.TAG_SCRIPT_DATA_NUM_1] != stored.ScriptData1,
                "Bashana Treant did not rebuild its carved spell payload");
            Assert(game.Player1.Options().OfType<PlayCardTask>().Any(task => task.Target?.Card?.Id == "TIME_035"),
                "Bashana Treant did not expose the carved spell's legal minion target");

            request = Request("WARRIOR", []);
            request.OwnBoard = [new LiveBoardEntityDto { EntityId = 202, CardId = "BE_013", Attack = 6, Health = 6 }];
            game = Build(request);
            var cthun = game.Player1.BoardZone.Single();
            game.SyncLiveOldGodState(cthun, ["BE_013t3"], 0);
            Assert((cthun[(GameTag)32700] & (1 << 2)) != 0,
                "retail BE_013t3 did not mark engine BE_013t6 used");

            var burnLog = new AutoEventLog(1);
            burnLog.SeedHistory([new AutoEvent(7, 1, 13, true, "BE_014", "CATA_131", 1, new float[6])], 7);
            var opponentView = burnLog.FromOtherSeat().Single();
            Assert(opponentView.EventType == 13 && !opponentView.IsOwn && opponentView.SourceCardId == "BE_014" &&
                opponentView.TargetCardId == "CATA_131" && opponentView.TargetSide == 2,
                "burned-card history did not remain public across seat projection");
        }

        void VerifyEctoplasmLiveSync()
        {
            var ectoplasm = Hand("CAP_805t", 701);
            ectoplasm.CapturedCardIds = [yeti, crocolisk];
            var request = Request("PRIEST", [ectoplasm]);
            var game = Build(request);
            var spell = game.Player1.HandZone.Single();
            Assert(spell.AppliedEnchantments?.Count(e => e.Card.Id == "CAP_805e") == 2,
                "live CAP_805t did not attach captured CAP_805e enchantments");

            foreach (var variant in new[] { game.CloneExact(), Fair(game).FingerprintGame, Restore(game) })
            {
                var handSpell = variant.Player1.HandZone.Single(c => c.Card.Id == "CAP_805t");
                Play(variant, handSpell.Id);
                Assert(variant.Player1.BoardZone.Select(m => m.Card.Id).SequenceEqual([yeti, crocolisk]),
                    $"live CAP_805t summoned [{string.Join(',', variant.Player1.BoardZone.Select(m => m.Card.Id))}] instead of [{yeti},{crocolisk}]");
            }

            var empty = Build(Request("PRIEST", [Hand("CAP_805t", 702)]));
            Play(empty, empty.Player1.HandZone.Single().Id);
            Assert(empty.Player1.BoardZone.Count == 0,
                "empty CAP_805t unexpectedly summoned minions");
            Console.WriteLine("advisor-live-smoke: Ectoplasm live sync passed");
        }

        void VerifyCthunDruid()
        {
            const string label = "\u514B\u82CF\u6069\u5FB7";
            const string code = "AAECAaHDAwzTngap9QahgQfDgwevhwesiAeCmAfosQfgwAfiwAflxAfziQgJrp8EiIMHqq8HrK8HvrIH18AH1+kH+4kIt4wIAAA=";
            var deck = ImportedDeck.Parse(label, code, meta);
            Assert(deck is { Hero.Class: CardClass.DRUID, Format: FormatType.FT_STANDARD, Main.Length: 30 } &&
                deck.Main.All(card => card.Implemented), "C'Thun Druid should import 30 implemented Standard cards");
            foreach (var cardId in new[] { arcaneSeal, "MEND_046", "FIR_907" })
                Assert(deck.Main.Any(card => card.Id == cardId), $"C'Thun Druid is missing {cardId}");

            var remaining = deck.Main.Select(card => card.Id).ToList();
            remaining.Remove(arcaneSeal);
            var request = Request("DRUID", [Hand(arcaneSeal)], remaining.ToArray());
            request.DeckCode = code;
            request.OwnHero.BaseMana = 5;
            var game = Build(request);
            Assert(game.Player1.DeckZone.Select(card => card.Card.Id).Order().SequenceEqual(remaining.Order()),
                "C'Thun Druid snapshot replaced or dropped a deck card");
            var seal = game.Player1.HandZone.Single();
            Assert(PoweredUp.IsMet(seal), "Arcane Seal did not detect the imported starting C'Thun");
            Play(game, seal.Id);
            Assert(game.Player1.BaseMana == 6 && game.Player1.RemainingMana == 0,
                "C'Thun Druid Arcane Seal did not grant an empty Mana Crystal");
            ResolveSummonChoice(game);
            Console.WriteLine($"advisor-live-smoke: {label} imported and simulated with 0 warnings");
        }

        void VerifyTreasureFiend()
        {
            var game = Build(Request("WARLOCK", [Hand(treasureFiend), Hand(yeti, 101)], [yeti, yeti]));
            var player = game.Player1;
            int unbound = player.HandZone[1].Id;
            Play(game, player.HandZone[0].Id);
            var bound = player.HandZone.Where(c => c.Id != unbound).Select(c => c.Id).ToArray();
            Assert(bound.Length == 2 && player.DeckZone.Count == 0, "Treasure Fiend did not draw its pair");

            var fair = FairBotState.Create(game, player.PlayerId, 17, DeckStyle.Control);
            for (int i = 0; i < bound.Length; i++)
            {
                int played = bound[i], discarded = bound[1 - i];
                var options = fair.FingerprintGame.Player1.Options();
                var branched = fair.Apply(BotAction.From(PlayOption(options, played))).FingerprintGame;
                AssertDiscard(branched, played, discarded);

                foreach (var restored in new[] { game.CloneExact(), Restore(game) })
                {
                    Play(restored, played);
                    AssertDiscard(restored, played, discarded);
                }
            }
            Assert(player.HandZone.Count == 3 && fair.FingerprintGame.Player1.HandZone.Count == 3,
                "Treasure Fiend changed the original hand while testing a branch");

            var missingPartner = game.CloneExact();
            Generic.DiscardBlock(missingPartner.Player1, missingPartner.Player1.HandZone.Single(c => c.Id == bound[0]));
            Play(missingPartner, bound[1]);
            AssertDiscard(missingPartner, bound[1], bound[0]);

            var nearlyFull = Build(Request("WARLOCK",
                [Hand(treasureFiend), .. Enumerable.Range(101, 9).Select(i => Hand(yeti, i))], [yeti, yeti]));
            var initialIds = nearlyFull.Player1.HandZone.Select(c => c.Id).ToHashSet();
            Play(nearlyFull, nearlyFull.Player1.HandZone[0].Id);
            var drawn = nearlyFull.Player1.HandZone.Single(c => !initialIds.Contains(c.Id));
            Play(nearlyFull, drawn.Id);
            Assert(nearlyFull.Player1.HandZone.Count == 9, "a burned draw bound or discarded an unrelated card");

            void AssertDiscard(Game branch, int played, int discarded)
            {
                var owner = branch.Player1;
                Assert(owner.BoardZone.Any(c => c.Id == played) && owner.GraveyardZone.Any(c => c.Id == discarded) &&
                    owner.HandZone.Select(c => c.Id).SequenceEqual([unbound]),
                    "Treasure Fiend did not discard only the other bound entity");
                Assert(owner.AppliedEnchantments?.Any(e => e.Card.Id == "BE_EVENT_103e") != true,
                    "Treasure Fiend did not clear the binding");
            }
        }

        void VerifyArcaneSeal()
        {
            var request = Request("DRUID", [Hand(arcaneSeal)]);
            request.OwnHero.BaseMana = 5;
            request.OwnDeckStartedWithCthun = true;
            var game = Build(request);
            var fair = FairBotState.Create(game, 1, 17, DeckStyle.Control);
            Assert(PoweredUp.IsMet(fair.FingerprintGame.Player1.HandZone.Single()),
                "Arcane Seal lost the C'Thun start-deck condition in the fair clone");
            var after = fair.Apply(BotAction.From(PlayOption(fair.FingerprintGame.Player1.Options(),
                fair.FingerprintGame.Player1.HandZone.Single().Id))).FingerprintGame;
            Assert(after.Player1.BaseMana == 6 && after.Player1.RemainingMana == 0,
                "Arcane Seal needs to grant an empty Mana Crystal");
            ResolveSummonChoice(after);

            foreach (var (source, configure) in new (string Source, Action<AdvisorRequest> Configure)[]
            {
                ("deck code", live => live.DeckCode = "AAECAVAB84kIAAA="),
                ("remaining deck", live => live.OwnDeckRemaining = ["BE_013"]),
                ("hand", live => live.OwnHand = [Hand(arcaneSeal), Hand("BE_013", 101)]),
                ("board", live => live.OwnBoard = [new LiveBoardEntityDto { CardId = "BE_013", Attack = 6, Health = 6 }]),
                ("played cards", live => live.OwnPlayedCards = ["BE_013"]),
                ("last turn's plays", live => live.OwnLastTurnPlayedCards = ["BE_013"]),
                ("dead minions", live => live.OwnDeadMinions = ["BE_013"])
            })
            {
                var live = Request("DRUID", [Hand(arcaneSeal)]);
                configure(live);
                var seal = Build(live).Player1.HandZone.Single(card => card.Card.Id == arcaneSeal);
                Assert(PoweredUp.IsMet(seal), $"Arcane Seal lost the C'Thun condition from {source}");
            }

            request.OwnHero.BaseMana = 10;
            request.OwnDeckStartedWithCthun = false;
            request.OwnCthunUsedAbilities = ["BE_013t2"];
            game = Build(request);
            Assert(!PoweredUp.IsMet(game.Player1.HandZone.Single()), "Arcane Seal highlighted with only C'Thun ability progress");
            Play(game, game.Player1.HandZone.Single().Id);
            Assert(game.Player1.BaseMana == 10 && game.Player1.RemainingMana == 5 && game.Player1.Choice == null,
                "Arcane Seal exceeded the Mana Crystal cap or offered an unearned C'Thun choice");
        }

        void VerifyRemnant()
        {
            foreach (int armor in new[] { 2, 3, 4 })
            {
                var request = Request("WARRIOR", [Hand(remnant)]);
                request.OwnHero.Armor = armor;
                var game = Build(request);
                var source = game.Player1.HandZone.Single();
                Assert(PoweredUp.IsMet(source) == (armor >= 3), "Remnant highlighted at the wrong Armor threshold");
                Play(game, source.Id);
                Assert(game.Player1.Hero.Armor == (armor >= 3 ? armor - 3 : armor),
                    "Remnant paid an incorrect amount of Armor");
                if (armor >= 3) ResolveSummonChoice(game);
                else Assert(game.Player1.Choice == null, "Remnant offered a C'Thun choice with insufficient Armor");
            }
        }

        void ResolveSummonChoice(Game game)
        {
            Assert(game.Player1.Choice?.Choices.Select(id => game.IdEntityDic[id].Card.Id).Order()
                .SequenceEqual(["BE_013t1", "BE_013t2", "BE_013t3", summonAbility]) == true,
                "C'Thun did not offer its four abilities");
            Choose(game, summonAbility);
            Assert(game.Player1.Choice == null && game.Player1.BoardZone.Count(m => m.Card.Id == fanatic) == 2,
                "the chosen C'Thun ability did not summon two Faceless Fanatics");
        }

        void VerifyWhispers()
        {
            var game = Build(Request("ROGUE", [Hand(whispers), Hand(whispers, 101), Hand(titanBane, 102)],
                [titanBane, yeti, titanBane, yeti]));
            Play(game, game.Player1.HandZone[0].Id);
            Assert(game.Player1.HandZone.Count == 4 && game.Player1.DeckZone.Count == 2, "Whispers did not draw two cards");
            AssertCosts(game, 7);

            var fair = FairBotState.Create(game, 1, 17, DeckStyle.Control);
            AssertCosts(fair.FingerprintGame, 7);
            foreach (var next in new[] { game.CloneExact(), Restore(game) })
            {
                Play(next, next.Player1.HandZone.Single(c => c.Card.Id == whispers).Id);
                Assert(next.Player1.HandZone.Count == 5 && next.Player1.DeckZone.Count == 0,
                    "stacked Whispers did not draw its second pair");
                AssertCosts(next, 5);
                Assert(next.Process(EndTurnTask.Any(next.Player1)) && next.Process(EndTurnTask.Any(next.Player2)),
                    "could not advance to the next turn with Whispers active");
                AssertCosts(Restore(next), 5);
            }
            AssertCosts(game, 7);

            static void AssertCosts(Game state, int cost)
            {
                Assert(state.Player1.HandZone.Count(c => c.Card.Id == titanBane) >= 2 &&
                    state.Player1.HandZone.Where(c => c.Card.Id == titanBane).All(c => c.Cost == cost) &&
                    state.Player1.HandZone.Where(c => c.Card.Id == yeti).All(c => c.Cost == 4),
                    "Whispers applied the wrong discount to existing or newly drawn cards");
            }
        }

        void VerifyLivePlayerEnchantments()
        {
            var oldGodSync = Request("ROGUE", [Hand(aqir)], [titanBane, yeti]);
            oldGodSync.OwnActiveEnchantments = [new LiveActiveEnchantmentDto { EntityId = 900, CardId = "BE_EVENT_108e" }];
            var game = Build(oldGodSync);
            Play(game, game.Player1.HandZone.Single().Id);
            Assert(game.Player1.HandZone.Any(card => card.Card.Id == titanBane && card.Cost == 7),
                $"live BE_EVENT_108e was not restored before a newly drawn Old God (" +
                $"attachments={game.Player1.AppliedEnchantments?.Count ?? 0}, " +
                $"ids={string.Join(',', game.Player1.AppliedEnchantments?.Select(enchantment => enchantment.Card.Id) ?? [])}, " +
                $"costs={string.Join(',', game.Player1.HandZone.Select(card => $"{card.Card.Id}:{card.Cost}"))})");

            var bindingSync = Request("WARLOCK", [Hand(yeti, 501), Hand(crocolisk, 502)]);
            bindingSync.OwnActiveEnchantments = [new LiveActiveEnchantmentDto {
                EntityId = 901, CardId = "BE_EVENT_103e", ScriptData1 = 501, ScriptData2 = 502
            }];
            game = Build(bindingSync);
            int first = game.Player1.HandZone.Single(card => card.Card.Id == yeti).Id;
            int second = game.Player1.HandZone.Single(card => card.Card.Id == crocolisk).Id;
            Play(game, first);
            Assert(game.Player1.GraveyardZone.Any(card => card.Id == second) &&
                !game.Player1.HandZone.Any(card => card.Id == second) &&
                game.Player1.AppliedEnchantments?.Any(enchantment => enchantment.Card.Id == "BE_EVENT_103e") != true,
                "live BE_EVENT_103e did not bind rebuilt hand entities");
        }

        void VerifyWickerfangLegCopy()
        {
            var request = Request("DRUID", []);
            request.OwnBoard = [
                new LiveBoardEntityDto { EntityId = 301, CardId = "CATA_139", Attack = 6, Health = 6 },
                new LiveBoardEntityDto { EntityId = 302, CardId = "CATA_139t", Attack = 1, Health = 3 }
            ];
            var game = Build(request);
            var body = game.Player1.BoardZone.Single(card => card.Card.Id == "CATA_139");
            var leg = game.Player1.BoardZone.Single(card => card.Card.Id == "CATA_139t");
            new Enchant(Effects.Health_N(2)).ActivateTo(leg);
            Assert(body.AttackDamage == 6 && body.Health == 8,
                "Wickerfang copied an asymmetric +0/+2 leg gain onto both stats");
        }

        void VerifyFirstCorrupted()
        {
            var request = Request("PALADIN", [Hand(firstCorrupted), Hand(yeti, 101)]);
            var game = Build(request);
            var source = game.Player1.HandZone[0];
            Assert(!PoweredUp.IsMet(source), "The First Corrupted highlighted before a higher-Cost play");
            Play(game, game.Player1.HandZone[1].Id);
            var fair = FairBotState.Create(game, 1, 17, DeckStyle.Control);
            Assert(PoweredUp.IsMet(fair.FingerprintGame.Player1.HandZone.Single()),
                "The First Corrupted lost its qualifying hand residence in a fair clone");
            var after = fair.Apply(BotAction.From(PlayOption(fair.FingerprintGame.Player1.Options(), source.Id)))
                .FingerprintGame;
            var offers = after.Player1.Choice?.Choices.Select(id => after.IdEntityDic[id].Card).ToArray();
            var manifest = meta.Manifest.Standard.Single(member => member.CardId == firstCorrupted);
            var pastForms = manifest.DependencyIds.Select(Cards.FromId)
                .Where(card => !card.Collectible && card[(GameTag)1551] != 0).ToArray();
            var discoverableForms = pastForms.Where(card => card.Id != "DMF_117t2").ToArray();
            Assert(pastForms.Length == 31 && discoverableForms.Length == 30 && pastForms.All(card => card.Implemented),
                "The First Corrupted's pinned pool did not contain all 31 implemented forms");
            Assert(offers is { Length: 3 } &&
                offers.All(card => discoverableForms.Any(form => form.AssetId == card.AssetId)),
                "The First Corrupted did not Discover from the black-empire Past pool");
            Choose(after, offers[0].Id);
            Assert(after.Player1.HandZone.Single().Card.Id == offers[0].Id && after.Player1.Choice == null,
                "The First Corrupted did not grant the chosen card");

            request.OwnHand[1].Cost = request.OwnHand[0].Cost;
            game = Build(request);
            Play(game, game.Player1.HandZone[1].Id);
            Assert(!PoweredUp.IsMet(game.Player1.HandZone.Single()), "The First Corrupted counted an equal-Cost play");
            Play(game, game.Player1.HandZone.Single().Id);
            Assert(game.Player1.Choice == null, "The First Corrupted offered Discover after an equal-Cost play");

            game = Build(Request("PALADIN", [Hand(yeti)]));
            Play(game, game.Player1.HandZone.Single().Id);
            Generic.AddHandPhase(game.Player1, Entity.FromCard(game.Player1, Cards.FromId(firstCorrupted)));
            Assert(!PoweredUp.IsMet(game.Player1.HandZone.Single()), "The First Corrupted counted a play before entering hand");

            var highlighted = Hand(firstCorrupted);
            highlighted.PoweredUp = true;
            game = Build(Request("PALADIN", [highlighted]));
            Play(game, game.Player1.HandZone.Single().Id);
            Assert(game.Player1.Choice?.Choices.Count == 3,
                "The First Corrupted lost its live powered-up hand tag");

            game = Build(Request("PALADIN", [Hand("DMF_117t"), Hand(titanBane, 101)]));
            Play(game, game.Player1.HandZone.Single(card => card.Card.Id == titanBane).Id);
            Assert(game.Player1.HandZone.Any(card => card.Card.Id == "DMF_117t2"),
                "a second corruption did not transform DMF_117t into DMF_117t2");

            game = Build(Request("PALADIN", [Hand("DMF_124t"), Hand(titanBane, 101)]));
            Play(game, game.Player1.HandZone.Single(card => card.Card.Id == titanBane).Id);
            var growth = game.Player1.HandZone.Single(card => card.Card.Id == "DMF_124t");
            Assert(growth.AppliedEnchantments?.Any(enchantment => enchantment.Card.Id == "CATA_139te") == true,
                "Horrendous Growth did not retain a silenceable +1/+1 enchantment");

            game = Build(Request("PRIEST", [Hand("DMF_186a")]));
            Play(game, game.Player1.HandZone.Single().Id);
            Assert(game.Player1.BoardZone.Single().Card.Cost == 7,
                "Corrupted Auspicious Spirits did not summon a 7-Cost minion");

            game = Build(Request("MAGE", [Hand("DMF_105t")]));
            Play(game, game.Player1.HandZone.Single().Id);
            for (int pick = 1; pick <= 2; pick++)
            {
                var decision = game.GetPendingDecisions().Single();
                Assert(decision.Kind == DecisionKind.SuspendedEffect, $"Corrupted Ring Toss missing Discover {pick}");
                var secrets = decision.Options
                    .Select(option => game.IdEntityDic[option.EntityId].Card).ToArray();
                Assert(secrets.Length > 0 && secrets.All(card => card.IsSecret && card.Class == CardClass.MAGE),
                    $"Corrupted Ring Toss Discover {pick} did not offer Mage Secrets");
                var chosen = secrets.First(card => !game.Player1.SecretZone.Any(active => active.Card.Id == card.Id));
                Choose(game, chosen.Id);
                Assert(game.Player1.SecretZone.Count == pick && game.Player1.SecretZone.Any(active => active.Card.Id == chosen.Id),
                    $"Corrupted Ring Toss did not cast Secret {pick}");
            }
            Assert(game.GetPendingDecisions().Single().Kind == DecisionKind.Options,
                "Corrupted Ring Toss did not return to normal play after two choices");
        }

        void VerifyFallenHorusath()
        {
            var nonMage = WheelRequest();
            nonMage.OwnHero.Class = "ROGUE";
            var nonMageGame = Build(nonMage);
            Assert(OfflineCardPools.Candidates(nonMageGame, nonMageGame.Player1.HeroClass,
                    OfflinePoolFilter.Random(type: CardType.MINION), 132665, PoolDestination.Summon).Count > 0 &&
                OfflineCardPools.Candidates(nonMageGame, nonMageGame.Player1.HeroClass,
                    OfflinePoolFilter.Random(type: CardType.SPELL), 132665).Count > 0,
                "Fallen Horusath's Any-class wheel pools were empty for a non-Mage controller");

            var effectCastGame = Build(WheelRequest());
            var effectSpell = (Spell)Entity.FromCard(effectCastGame.Player1, Cards.FromId("CS2_029"));
            new EffectContext(effectCastGame, effectCastGame.Player1.Id, effectCastGame.Player1.Hero.Id)
                .CastSpell(effectSpell.Id, HistoryCastKind.Effect);
            int effectCastsBefore = effectCastGame.HistoryFacts.Query.Casts()
                .Count(f => f.ControllerId == effectCastGame.Player1.Id &&
                    f.CasterKind == HistoryCastKind.Effect && f.Outcome == HistoryCastOutcome.Completed);
            effectCastGame.SetRandomSeed(Enumerable.Range(1, 4096).First(candidate =>
                new Util.DeepCloneableRandom(candidate).Next(100) == 76));
            Play(effectCastGame, effectCastGame.Player1.HandZone.Single(card => card.Card.Id == fallenHorusath).Id);
            Assert(effectCastGame.HistoryFacts.Query.Casts().Count(f => f.ControllerId == effectCastGame.Player1.Id &&
                    f.CasterKind == HistoryCastKind.Effect && f.Outcome == HistoryCastOutcome.Completed) == effectCastsBefore,
                "Mysterybox counted an effect-cast spell as a player spell");

            var request = WheelRequest();
            request.OwnPlayedCards = [];
            request.OpponentLastTurnOtherPlayedCards = [titanBane];
            var game = Build(request);
            Assert(!PoweredUp.IsMet(game.Player1.HandZone.Single()), "Horusath counted an opponent's Old God");
            Play(game, game.Player1.HandZone.Single().Id);
            Assert(game.Player1.BoardZone.Count == 2 && game.Player2.BoardZone.Count == 3 &&
                game.Player1.HandZone.Count == 0, "Horusath spun without a qualifying friendly Old God");

            // Exercise both endpoints of each probability interval through the normal play and RNG path.
            foreach (int roll in new[] { 0, 18, 19, 37, 38, 56, 57, 75, 76, 94, 95, 99 })
            {
                request = WheelRequest();
                if (roll == 76)
                    request.OwnHero.SpellsPlayedThisGame = 1;
                else if (roll == 94)
                    request.OwnHand = [.. request.OwnHand, Hand("GAME_005", 101)];
                game = Build(request);
                var sourceId = game.Player1.HandZone[0].Id;
                Assert(PoweredUp.IsMet(game.Player1.HandZone[0]), "Horusath ignored a previously played Old God");
                if (roll == 94)
                    Play(game, game.Player1.HandZone[1].Id);
                var seed = Enumerable.Range(1, 4096).First(candidate =>
                    new Util.DeepCloneableRandom(candidate).Next(100) == roll);
                game.SetRandomSeed(seed);
                Play(game, sourceId);
                var owner = game.Player1;
                var enemy = game.Player2;
                string outcome;
                bool matched;
                switch (roll)
                {
                    case < 19:
                        outcome = "Curse of Flesh";
                        matched = owner.BoardZone.IsFull && enemy.BoardZone.IsFull &&
                            owner.BoardZone.Count(m => m.IsRush) >= 5;
                        break;
                    case < 38:
                        outcome = "Devouring Hunger";
                        var body = owner.BoardZone.Count == 1 ? owner.BoardZone[0] : null;
                        matched = body?.Id == sourceId && body.AttackDamage == 16 && body.Health == 20 &&
                            enemy.BoardZone.Count == 0;
                        break;
                    case < 57:
                        outcome = "Hand of Fate";
                        matched = owner.HandZone.IsFull && owner.HandZone.All(c => c.Card.Type == CardType.SPELL && c.Cost == 0);
                        break;
                    case < 76:
                        outcome = "Mindflayer Goggles";
                        matched = enemy.BoardZone.Count == 0 && owner.BoardZone.Count == 5 &&
                            owner.BoardZone.Count(c => c.Card.Id == crocolisk) == 3;
                        break;
                    case < 95:
                        outcome = "Mysterybox";
                        matched = game.HistoryFacts.Query.Casts().Any(f => f.ControllerId == owner.Id &&
                            f.CasterKind == HistoryCastKind.Effect && f.Outcome == HistoryCastOutcome.Completed);
                        break;
                    default:
                        outcome = "Rod of Roasting";
                        matched = (owner.Hero.IsDead || enemy.Hero.IsDead) && game.State == State.COMPLETE;
                        break;
                }
                Assert(matched, $"Horusath roll {roll} did not resolve {outcome}");

                if (roll == 38)
                {
                    Assert(game.Process(EndTurnTask.Any(owner)) && game.Process(EndTurnTask.Any(enemy)) &&
                        owner.HandZone.Any(c => c.Cost > 0), "Hand of Fate's discount did not expire");
                }
            }

            AdvisorRequest WheelRequest()
            {
                var fixture = Request("MAGE", [Hand(fallenHorusath)]);
                fixture.OwnPlayedCards = [titanBane];
                fixture.OwnBoard = [new LiveBoardEntityDto { EntityId = 102, CardId = yeti, Attack = 4, Health = 5 }];
                fixture.EnemyBoard = Enumerable.Range(103, 3).Select(id =>
                    new LiveBoardEntityDto { EntityId = id, CardId = crocolisk, Attack = 2, Health = 3 }).ToArray();
                return fixture;
            }
        }

        void VerifyYshaarjMightOverflow()
        {
            const int huge = 1_500_000_000;
            var request = Request("WARRIOR", []);
            request.OwnBoard = [
                new() { EntityId = 100, CardId = titanBane, Attack = huge, Health = 10 },
                new() { EntityId = 101, CardId = titanBane, Attack = huge, Health = huge, Damage = 3 },
                new() { EntityId = 102, CardId = yeti, Attack = huge, Health = huge }
            ];
            var game = Build(request);
            var board = game.Player1.BoardZone;
            // One neighbor fits in int, but adding its Attack to the first body does not.
            UseMight(board[0]);
            Assert(board[0].AttackDamage == int.MaxValue && board[0].Health == huge + 7,
                "Might should cap Attack independently and copy current Health");
            // Both adjacent sums now exceed int.MaxValue. Reapply at the cap with damage still present.
            for (int i = 0; i < 2; i++)
            {
                if (i > 0) game.SyncLiveOldGodState(board[1], [], 0);
                UseMight(board[1]);
                Assert(board[1].AttackDamage == int.MaxValue && board[1].BaseHealth == int.MaxValue &&
                    board[1].Health == int.MaxValue - 3, "Might overflowed or lost existing damage");
            }
            Console.WriteLine("advisor-live-smoke: Old God Y'Shaarj repeated Might saturation passed");

            void UseMight(Minion god)
            {
                Assert(OldGodRules.Activate(game.Player1, god), "Y'Shaarj could not activate Might");
                Choose(game, "BE_784t3");
            }
        }

        void VerifyYshaarjOwnCost()
        {
            // Only Mana spent before Y'Shaarj counts; its own 9 must not complete the requirement.
            const string golem = "CS2_186";
            foreach (var (minions, spent, immune) in new[]
            {
                (new[] { golem, golem, golem }, 21, false),
                (new[] { golem, golem, golem, yeti, yeti }, 29, false),
                (new[] { golem, golem, golem, golem, crocolisk }, 30, true)
            })
            {
                var game = Build(Request("WARRIOR", [.. minions.Select((id, i) => Hand(id, 100 + i)), Hand(titanBane, 200)]));
                foreach (var id in minions)
                {
                    game.Player1.UsedMana = 0;
                    Play(game, game.Player1.HandZone.First(c => c.Card.Id == id).Id);
                }
                game.Player1.UsedMana = 0;
                Play(game, game.Player1.HandZone.Single(c => c.Card.Id == titanBane).Id);
                Assert(game.Player1.BoardZone.Single(m => m.Card.Id == titanBane).IsImmune == immune,
                    $"Y'Shaarj after {spent} Mana should {(immune ? "" : "not ")}be Immune");
            }
            Console.WriteLine("advisor-live-smoke: Y'Shaarj own-Cost exclusion passed");
        }

        Game Build(AdvisorRequest request)
        {
            var warnings = new List<string>();
            var game = BuildLiveSnapshot(request, meta, warnings, out _);
            Assert(warnings.Count == 0, string.Join("; ", warnings));
            return game;
        }

        Game Restore(Game game) => RestoreRetail372Snapshot(null, game.SaveSnapshot(), meta.Manifest);

        static AdvisorRequest Request(string heroClass, LiveHandCardDto[] hand, string[] deck = null) => new()
        {
            Turn = 7,
            IsOwnTurn = true,
            OwnHero = new LiveHeroDto { Class = heroClass, BaseMana = 10 },
            EnemyHero = new LiveHeroDto { Class = "MAGE" },
            OwnHand = hand,
            OwnDeckRemaining = deck,
            EnemyDeckCount = 1
        };

        static LiveHandCardDto Hand(string cardId, int id = 100) =>
            new() { EntityId = id, CardId = cardId, Cost = Cards.FromId(cardId).Cost };

        static PlayerTask PlayOption(IEnumerable<PlayerTask> options, int id) =>
            options.First(t => t.PlayerTaskType == PlayerTaskType.PLAY_CARD && t.Source.Id == id);

        static void Play(Game game, int id) =>
            Assert(game.Process(PlayOption(game.Player1.Options(), id)), $"could not play entity {id}");

        static void Choose(Game game, string cardId)
        {
            var decision = game.GetPendingDecisions().Single(d => d.ControllerId == game.Player1.Id);
            int entityId = decision.Options.Single(option => game.IdEntityDic[option.EntityId].Card.Id == cardId).EntityId;
            Assert(game.TryAnswer(new DecisionAnswer(decision.Id, decision.ControllerId, [entityId]), out var error),
                $"could not choose {cardId}: {error}");
        }

        static void Assert(bool condition, string reason)
        {
            if (!condition) throw new InvalidOperationException($"37.2.2 Standard smoke: {reason}");
        }
    }

    [UnsafeAccessor(UnsafeAccessorKind.StaticMethod, Name = "LoadSnapshotWithPools")]
    private static extern Game RestoreRetail372Snapshot(Game _, byte[] data,
        OfflinePoolManifest pools, GameConfig config = null);
}
