using System.Text.Json;
using System.Diagnostics;
using SabberStoneCore.Actions;
using SabberStoneCore.EffectSystem;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Model.Zones;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    public static int AdvisorLiveSmoke(string[] args)
    {
        const int umbraId = 38, gnomeId = 46, nzothId = 91;
        const string domain = "BE_017t6", enchantment = "BE_017t6e";
        var meta = ExperimentMeta.Load("black-empire");
        const string decksOption = "decks=";
        if (args.Length > 0 && args[0].StartsWith(decksOption, StringComparison.Ordinal))
        {
            InstallPool(V7ReadDecks(V7Path(args[0][decksOption.Length..]), meta));
            args = args[1..];
        }
        var request = JsonSerializer.Deserialize<AdvisorRequest>("""
            {
              "matchId": 16, "turn": 15, "isOwnTurn": true,
              "ownHero": { "entityId": 20, "class": "WARRIOR", "baseMana": 10,
                           "heroPowerId": "HERO_01bp", "heroPowerEntityId": 22, "exhausted": true },
              "enemyHero": { "entityId": 21, "class": "DEATHKNIGHT", "baseMana": 7, "exhausted": true },
              "ownHand": [{ "entityId": 91, "cardId": "BE_017", "cost": 8, "attack": 5, "health": 7 }],
              "ownBoard": [{ "entityId": 38, "cardId": "TLC_106", "attack": 6, "health": 6,
                             "cost": 7, "numTurnsInPlay": 2 }],
              "enemyBoard": [{ "entityId": 46, "cardId": "RLK_720", "attack": 8, "health": 8,
                               "cost": 6, "taunt": true, "lifesteal": true, "numTurnsInPlay": 2 }]
            }
            """, AdvisorJsonOpts);
        var initial = Build(out var ids, out _);
        var root = FairBotState.Create(initial, 1, 17, DeckStyle.Control);
        var play = Action(root, PlayerTaskType.PLAY_CARD, t => t.Source.Card.Id == "BE_017" &&
            ((PlayCardTask)t).ZonePosition == 1);
        var afterPlay = root.Apply(play);
        var activate = Action(afterPlay, PlayerTaskType.ACTIVATE_OLD_GOD, t => t.Source.Card.Id == "BE_017");
        var afterActivation = afterPlay.Apply(activate);
        var chooseAbility = Choice(afterActivation, card => card.Card.Id == domain);
        var afterAbility = afterActivation.Apply(chooseAbility);
        var chooseTarget = Choice(afterAbility, card => card.Card.Id == "TLC_106");
        var afterDomain = afterAbility.Apply(chooseTarget);
        var attack = Action(afterDomain, PlayerTaskType.MINION_ATTACK,
            t => t.Source.Card.Id == "TLC_106" && t.Target.Card.Id == "RLK_720");
        BotAction[] line = [play, activate, chooseAbility, chooseTarget, attack];
        var plan = AdvanceLivePlan(root, line, ids, request.MatchId, request.Turn, 0, 0, 0.5);
        Require(plan != null, "PLAY_CARD did not cache ACTIVATE_OLD_GOD");

        request.OwnHand = [];
        request.OwnHero.UsedMana = 8;
        request.OwnCardsPlayedThisTurn = 1;
        var god = new LiveBoardEntityDto { EntityId = nzothId, CardId = "BE_017", Cost = 15, Attack = 5, Health = 7 };
        request.OwnBoard = [request.OwnBoard[0], god];
        var liveAfterPlay = Build(out var afterPlayIds, out _);
        var boundPlay = Bind(plan, liveAfterPlay, afterPlayIds);
        var resolvedActivation = ResolveLivePlanStep(plan.Actions[0], liveAfterPlay.Player1.Options().ToArray(),
            afterPlayIds, boundPlay);
        Require(resolvedActivation is { Type: PlayerTaskType.ACTIVATE_OLD_GOD } &&
            afterPlayIds[resolvedActivation.Source] == nzothId, "reused ACTIVATE_OLD_GOD selected the wrong source");
        var rendered = DescribeLine(plan.NextRoot, plan.Actions, [], boundPlay);
        var activation = JsonSerializer.SerializeToElement(rendered[0]);
        Require(rendered.Length == 2 && activation.GetProperty("ability").GetString() == domain &&
            activation.GetProperty("targetEntityId").GetInt32() == umbraId &&
            activation.GetProperty("sourceEntityId").GetInt32() == nzothId,
            "rendered activation did not fold both CHOOSEs into the correct live activation");

        plan = AdvanceLivePlan(plan.NextRoot, plan.Actions, boundPlay, request.MatchId, request.Turn, 0, 0, 0.5);
        Require(plan is { FoldedActivation: true, Actions.Length: 1 }, "activation did not cache the next action");
        Require(KeepLivePlan(plan, request, "choose", choiceRequest: true), "choice request discarded the folded plan");
        god.UsedAbilities = [domain];
        god.OldGodActivationsThisTurn = 1;
        god.ScriptData2 = 1;
        var umbraDto = request.OwnBoard[0];
        umbraDto.Enchantments = [enchantment];
        var live = Build(out var liveIds, out _);
        var umbra = live.Player1.BoardZone[0];
        var gnome = live.Player2.BoardZone[0];
        live.DeathProcessingAndAuraUpdate();
        Require(umbra.AttackDamage == 6 && umbra.Health == 6 && umbra.HasDeathrattle &&
            Attachments(umbra) == 1 && gnome.AttackDamage == 8 && gnome.Health == 8,
            "cleanup changed live stats or removed the deathrattle");
        var boundAttack = Bind(plan, live, liveIds);
        var reused = ResolveLivePlanStep(plan.Actions[0], live.Player1.Options().ToArray(), liveIds, boundAttack);
        Require(reused is { Type: PlayerTaskType.MINION_ATTACK } && liveIds[reused.Source] == umbraId &&
            liveIds[reused.Target] == gnomeId, "plan reuse did not resolve the trade");
        VerifyTrade(live, reused, umbra, gnome);

        god.UsedAbilities = ["BE_017t3"];
        Require(plan.Signature != LivePlanSignature(Build(out _, out _)), "ability mask did not affect the signature");
        god.UsedAbilities = [domain];
        umbraDto.Enchantments = [enchantment, "", null, "CS2_009e", "BE_017", enchantment];
        var duplicate = Build(out _, out _);
        Require(Attachments(duplicate.Player1.BoardZone[0]) == 2 &&
            duplicate.Player1.BoardZone[0].AppliedEnchantments.Count == 2 &&
            plan.Signature != LivePlanSignature(duplicate), "the snapshot lost duplicate copies or kept nonbehavioral cards");
        umbraDto.Enchantments = [enchantment, enchantment, enchantment];
        AttachLiveEnchantments(duplicate, duplicate.Player1, duplicate.Player1.BoardZone[0], umbraDto, []);
        Require(Attachments(duplicate.Player1.BoardZone[0]) == 3, "existing copies did not count toward live multiplicity");
        umbraDto.Silenced = true;
        Require(Attachments(Build(out _, out _).Player1.BoardZone[0]) == 0, "silenced minion gained a live attachment");
        umbraDto.Silenced = false;
        umbraDto.Enchantments = null;
        var plain = Build(out _, out _);
        var plainAttack = ActionFor(plain, PlayerTaskType.MINION_ATTACK, t => t.Source.Card.Id == "TLC_106");
        Require(plain.Process(plainAttack.Resolve(plain.Player1.Options())) && plain.Player2.BoardZone[0].Health == 2,
            "the unenchanted trade should leave the 8/8 with 2 Health");

        if (args.Length > 0)
        {
            request = JsonSerializer.Deserialize<AdvisorRequest>(File.ReadAllText(args[0]), AdvisorJsonOpts)
                ?? throw new InvalidDataException("Missing captured advisor request.");
            var captured = Build(out _, out _);
            var capturedUmbra = captured.Player1.BoardZone.Single(m => m.Card.Id == "TLC_106" &&
                m.AttackDamage == 6 && m.Health == 6 && Attachments(m) > 0);
            var capturedGnome = captured.Player2.BoardZone.Single(m => m.Card.Id == "RLK_720" &&
                m.AttackDamage == 8 && m.Health == 8);
            var capturedAttack = ActionFor(captured, PlayerTaskType.MINION_ATTACK,
                t => t.Source == capturedUmbra && t.Target == capturedGnome);
            VerifyTrade(captured, capturedAttack, capturedUmbra, capturedGnome);
            Console.WriteLine("advisor-live-smoke: captured snapshot trade passed");
        }

        VerifyVoidPortalPlanReuse();
        VerifyHammer();
        VerifyChronoLordEpoch();
        VerifySnapshotHeroAttack();
        VerifyColossals();
        VerifySnapshotZoneEffects();
        VerifyAdjacentAuraRemoval();
        VerifySnapshotHandReplay();
        VerifySnapshotOverflows();
        VerifyActiveQuest();
        VerifyVanillaTokenAliases();
        VerifyAssembledDamageReentry();
        VerifyChoiceComponents();
        VerifyRetail372(meta);
        Console.WriteLine("advisor-live-smoke: PLAY_CARD -> ACTIVATE_OLD_GOD + two CHOOSEs -> reused MINION_ATTACK; PASS");
        return 0;

        Game Build(out Dictionary<int, int> liveIds, out Dictionary<int, string> labels, bool ownTurn = true)
        {
            liveIds = [];
            var warnings = new List<string>();
            var game = BuildLiveSnapshot(request, meta, warnings, out labels, liveIds, ownTurn);
            Require(warnings.Count == 0, string.Join("; ", warnings));
            return game;
        }

        void VerifyVoidPortalPlanReuse()
        {
            request = JsonSerializer.Deserialize<AdvisorRequest>("""
                {
                  "matchId": 19, "turn": 9, "isOwnTurn": true,
                  "ownHero": { "entityId": 20, "class": "DEMONHUNTER", "baseMana": 5,
                               "heroPowerEntityId": 22 },
                  "enemyHero": { "entityId": 21, "class": "MAGE" },
                  "ownActiveEnchantments": [
                    { "cardId": "JAIL_719e2", "entityId": 109, "scriptData1": 17,
                      "payloadCards": ["CS2_182", "CS2_172"] }
                  ],
                  "ownHand": [{ "entityId": 90, "cardId": "GAME_005", "cost": 0 }]
                }
                """, AdvisorJsonOpts);
            request.OwnBoard = [BoardCard(38)];
            var initial = Build(out var ids, out var labels);
            int ledger = ids.Single(p => p.Value == 109).Key;
            Require(ids.Keys.All(labels.ContainsKey) && labels[ledger] == "JAIL_719e2",
                "Void Portal snapshot has missing or incorrect entity labels");
            var root = FairBotState.Create(initial, 1, 17, DeckStyle.Control);
            var coin = Action(root, PlayerTaskType.PLAY_CARD, t => t.Source.Card.Id == "GAME_005");
            var attack = Action(root.Apply(coin), PlayerTaskType.MINION_ATTACK, t => t.Target is Hero);
            var cached = AdvanceLivePlan(root, [coin, attack], ids, request.MatchId, request.Turn, 0, 0, 0.5);
            Require(cached != null, "Void Portal did not cache the attack after Coin");

            request.OwnHand = [];
            request.OwnHero.TempMana = 1;
            request.OwnCardsPlayedThisTurn = 1;
            var fresh = Build(out var freshIds, out var freshLabels);
            var bound = Bind(cached, fresh, freshIds);
            // An unlabeled token and a duplicate live ID must not prevent reuse.
            freshIds[int.MaxValue] = bound[int.MaxValue] = 110;
            freshIds[int.MaxValue - 1] = 109;
            var cachedLabels = BuildCachedLabels(bound, freshIds, freshLabels);
            Require(!cachedLabels.ContainsKey(int.MaxValue) && cachedLabels[ledger] == "JAIL_719e2",
                "cached labels lost the ledger or included the unlabeled token");
            Require(ResolveLivePlanStep(cached.Actions[0], fresh.Player1.Options().ToArray(), freshIds, bound)
                ?.Type == PlayerTaskType.MINION_ATTACK, "Void Portal cached attack did not resolve");
            var steps = DescribeLine(cached.NextRoot, cached.Actions, cachedLabels, bound);
            var step = JsonSerializer.SerializeToElement(steps.Single());
            Require(step.GetProperty("sourceEntityId").GetInt32() == 38 &&
                step.GetProperty("targetEntityId").GetInt32() == 21, "Void Portal rendered the wrong attack");
            Console.WriteLine("advisor-live-smoke: Void Portal labels and cached plan reuse passed");
        }

        void VerifyChronoLordEpoch()
        {
            foreach (var (turn, played, ownPlayed) in new[]
                { (1, false, false), (2, true, false), (3, false, false), (8, true, true), (8, false, false) })
            {
                request = new AdvisorRequest
                {
                    Turn = turn, IsOwnTurn = true, OwnGainedArmorThisTurn = true,
                    OwnHero = new LiveHeroDto { Class = "WARRIOR", BaseMana = 10 },
                    EnemyHero = new LiveHeroDto { Class = "MAGE" },
                    OwnHand = [
                        new LiveHandCardDto { EntityId = 101, CardId = "TIME_714", Cost = Cards.FromId("TIME_714").Cost },
                        new LiveHandCardDto { EntityId = 106, CardId = "CORE_TRL_345", Cost = Cards.FromId("CORE_TRL_345").Cost },
                        new LiveHandCardDto { EntityId = 107, CardId = "MEND_043", Cost = Cards.FromId("MEND_043").Cost },
                        new LiveHandCardDto { EntityId = 108, CardId = "MEND_041", Cost = Cards.FromId("MEND_041").Cost }
                    ],
                    OwnDeckRemaining = ["CS2_182", "CS2_182"],
                    OwnLastTurnPlayedCards = ownPlayed ? ["CORE_EX1_238", "CORE_CS2_042", "", "NO_SUCH_CARD"] : [],
                    OpponentLastTurnOtherPlayedCards = turn is 2 or 8 ? ["BE_013", "CS2_029", "CATA_584"] : [],
                    OwnBoard = [BoardCard(102)],
                    EnemyBoard = [BoardCard(103, "CATA_139"), BoardCard(104, "CATA_139t3"), BoardCard(105, "BE_013")]
                };
                request.OwnBoard[0].PlayedByOpponentLastTurn = played;
                request.EnemyBoard[0].PlayedByOpponentLastTurn = played;

                var live = Build(out var liveIds, out _);
                live.HistoryFacts.Validate(live);
                live.HistoryFacts.Fork().Validate(live);
                var state = FairBotState.Create(live, 1, 17, DeckStyle.Control);
                var game = state.FingerprintGame;
                game.HistoryFacts.Validate(game);
                var history = game.HistoryFacts.Query;
                var oppWindow = history.PreviousTurnOf(game.Player2.Id);
                var ownWindow = history.PreviousTurnOf(game.Player1.Id);
                var plays = history.Plays(oppWindow).ToArray();
                var boardPlays = plays.Where(f => f.EntityId != 0).ToArray();
                var otherPlays = plays.Where(f => f.EntityId == 0).ToArray();
                var ownPlays = history.Plays(ownWindow).ToArray();
                Require(game.Turn == turn && game.CurrentPlayer == game.Player1 &&
                    history.Events<ArmorGainedFact>(history.ThisTurn).Any(f => f.ControllerId == game.Player1.Id),
                    "Epoch import changed the live turn or lost current-turn armor");
                Require(oppWindow.Turn == (turn >= 2 ? turn - 1 : -1) &&
                    ownWindow.Turn == (turn >= 3 ? turn - 2 : -1),
                    "Live import lost the previous turn markers");
                Require(boardPlays.Length == (played ? 2 : 0) && boardPlays.All(f => f.Turn == turn - 1 &&
                    f.ControllerId == game.Player2.Id && f.CardType == CardType.MINION &&
                    game.HistoryFacts.Board(f.EntityId)?.PlayId == f.PlayId) &&
                    (!played || boardPlays.Select(f => liveIds[f.EntityId]).Order().SequenceEqual(new[] { 102, 103 })),
                    "Epoch import lost the opponent's public play-to-board links");
                Require(otherPlays.All(f => f.ControllerId == game.Player2.Id && f.PaidCost == 0 && !f.OriginKnown) &&
                    otherPlays.Select(f => f.Definition.Materialize().Id).SequenceEqual(request.OpponentLastTurnOtherPlayedCards),
                    "Fair projection lost opponent plays without a board incarnation");
                Require(ownPlays.All(f => f.ControllerId == game.Player1.Id && f.EntityId == 0 && !f.OriginKnown) &&
                    ownPlays.Select(f => f.Definition.Materialize().Id)
                        .SequenceEqual(ownPlayed ? new[] { "CORE_EX1_238", "CORE_CS2_042" } : Array.Empty<string>()) &&
                    game.Player1.NumElementalsPlayedLastTurn == (ownPlayed ? 1 : 0),
                    "Live import lost own last-turn plays or the Elemental counter");

                if (ownPlayed)
                {
                    var kragwa = Action(state, PlayerTaskType.PLAY_CARD, t => t.Source.Card.Id == "CORE_TRL_345" &&
                        ((PlayCardTask)t).ZonePosition == 1);
                    var returned = state.Apply(kragwa).FingerprintGame.Player1.HandZone;
                    Require(returned.Any(card => card.Card.Id == "CORE_EX1_238"),
                        "Krag'wa did not return the imported last-turn spell");
                }

                if (turn >= 3)
                {
                    var heartroot = Action(state, PlayerTaskType.PLAY_CARD, t => t.Source.Card.Id == "MEND_043");
                    var afterHeartroot = state.Apply(heartroot).FingerprintGame.Player1;
                    Require(afterHeartroot.Hero.Armor - game.Player1.Hero.Armor == (ownPlayed ? 3 : 6),
                        "Heartroot Stones did not use the imported previous-turn minion condition");
                    var wildspeaker = Action(state, PlayerTaskType.PLAY_CARD, t => t.Source.Card.Id == "MEND_041" &&
                        ((PlayCardTask)t).ZonePosition == 1);
                    var cost = request.OwnHand.Single(c => c.CardId == "MEND_041").Cost;
                    var afterWildspeaker = state.Apply(wildspeaker).FingerprintGame.Player1;
                    Require(afterWildspeaker.RemainingMana == game.Player1.RemainingMana - cost +
                        (ownPlayed ? 0 : Math.Min(cost, 3)),
                        "Wizened Wildspeaker did not use the imported previous-turn minion condition");
                }

                var play = Action(state, PlayerTaskType.PLAY_CARD, t => t.Source.Card.Id == "TIME_714" &&
                    ((PlayCardTask)t).ZonePosition == 1);
                var result = state.Apply(play).FingerprintGame;
                result.HistoryFacts.Validate(result);
                Require(result.Player1.BoardZone.Any(m => m.Card.Id == "CS2_182") == !played &&
                    result.Player2.BoardZone.Any(m => m.Card.Id == "CATA_139") == !played &&
                    result.Player2.BoardZone.Any(m => m.Card.Id == "CATA_139t3") &&
                    result.Player2.BoardZone.Any(m => m.Card.Id == "BE_013"),
                    "Epoch Battlecry destroyed the wrong board minions");
            }
            Console.WriteLine("advisor-live-smoke: live last-turn history and card effects passed");
        }

        void VerifyHammer()
        {
            const int handHammerId = 92;
            request = JsonSerializer.Deserialize<AdvisorRequest>("""
                {
                  "matchId": 17, "turn": 15, "isOwnTurn": true, "enemyDeckCount": 0,
                  "ownHero": { "entityId": 20, "class": "WARRIOR", "baseMana": 5, "attack": 3,
                               "heroPowerId": "HERO_01bp", "heroPowerEntityId": 22,
                               "weapon": { "cardId": "BE_055t", "attack": 3, "durability": 3,
                                           "storedSpellCardId": "TLC_622" } },
                  "enemyHero": { "entityId": 21, "class": "MAGE" },
                  "ownHand": [
                    { "entityId": 90, "cardId": "GAME_005", "cost": 0 },
                    { "entityId": 92, "cardId": "BE_055t", "cost": 2, "attack": 3, "health": 3,
                      "scriptData1": 9001, "storedSpellCardId": "CATA_610" }
                  ]
                }
                """, AdvisorJsonOpts);
            var live = Build(out var liveIds, out _);
            var fair = Fair(live);
            var own = fair.FingerprintGame.Player1;
            var equipped = own.Hero.Weapon;
            var inHand = own.HandZone.Single(c => c.Card.Id == "BE_055t");
            int cityDefenses = Cards.FromId("TLC_622").AssetId;
            int handSpell = Cards.FromId("CATA_610").AssetId;
            Require(PayloadRules.WeaponSpellDbfId(equipped) == cityDefenses, "fair view lost the equipped Hammer spell");
            Require(PayloadRules.WeaponSpellDbfId(inHand) == handSpell, "fair view lost the hand Hammer spell");

            int payloadId = equipped[GameTag.TAG_SCRIPT_DATA_NUM_1];
            var reply = fair.ForReplyEndTurn().ForReply().FingerprintGame;
            var replyWeapon = reply.Player1.Hero.Weapon;
            Require(replyWeapon.Card.Id == "BE_055t" && PayloadRules.WeaponSpellDbfId(replyWeapon) == 0 &&
                replyWeapon[GameTag.TAG_SCRIPT_DATA_NUM_1] == 0 && reply.IdEntityDic[payloadId] is Unknown,
                "reply view revealed the equipped Hammer spell");

            var swing = Action(fair, PlayerTaskType.HERO_ATTACK, t => t.Target is Hero);
            var afterSwing = fair.Apply(swing).FingerprintGame;
            Require(afterSwing.Player1.BoardZone.Count(m => m.Card.Id == "TLC_622t" && m.HasTaunt) == 2,
                "hero attack did not cast City Defenses");

            var coin = Action(fair, PlayerTaskType.PLAY_CARD, t => t.Source.Card.Id == "GAME_005");
            var cached = AdvanceLivePlan(fair, [coin, swing], liveIds, request.MatchId, request.Turn, 0, 0, 0.5);
            Require(cached != null, "Coin did not cache the Hammer attack");
            request.OwnHand = [request.OwnHand[1]];
            request.OwnHero.TempMana = 1;
            request.OwnCardsPlayedThisTurn = 1;
            var fresh = Build(out var freshIds, out _);
            var rebuiltHammer = fresh.Player1.HandZone.Single();
            Require(inHand[GameTag.TAG_SCRIPT_DATA_NUM_1] != rebuiltHammer[GameTag.TAG_SCRIPT_DATA_NUM_1],
                "fixture did not change the simulated spell entity ID");
            var bound = Bind(cached, fresh, freshIds);
            Require(bound[inHand.Id] == handHammerId &&
                ResolveLivePlanStep(cached.Actions[0], fresh.Player1.Options().ToArray(), freshIds, bound)?.Type ==
                    PlayerTaskType.HERO_ATTACK, "could not rebind the cached Hammer attack");

            request.OwnHero.Weapon.StoredSpellCardId = "CORE_CS2_108";
            var alternate = Build(out _, out _);
            Require(StrictPlanKey(fresh, 1) != StrictPlanKey(alternate, 1) &&
                V7EotKey(Fair(fresh)) != V7EotKey(Fair(alternate)) &&
                LivePlanSignature(fresh) != LivePlanSignature(alternate),
                "a cache key ignored the equipped spell identity");
            Console.WriteLine("advisor-live-smoke: Hammer payloads, reply privacy, attack, and plan binding passed");

            static FairBotState Fair(Game game) => FairBotState.Create(game, 1, 17, DeckStyle.Control,
                new FairOptions { TrackOwnDeck = true, RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
                    ShowOwnCarriedCards = true, ShowPublicCaptures = true });
        }

        void VerifySnapshotHeroAttack()
        {
            request = new AdvisorRequest
            {
                Turn = 20,
                OwnHero = new LiveHeroDto
                {
                    BaseMana = 0,
                    Attack = 3,
                    Weapon = new LiveWeaponDto
                    {
                        CardId = "BE_055t", Attack = 3, Durability = 3, Damage = 2,
                        StoredSpellCardId = "CORE_EX1_391"
                    }
                },
                EnemyHero = new LiveHeroDto { Damage = 26 }
            };
            var game = Build(out _, out _);
            Require(game.Player1.Hero.AttackDamage == 3, "live hero attack counted the Hammer twice");
            var swing = ActionFor(game, PlayerTaskType.HERO_ATTACK, t => t.Target == game.Player2.Hero);
            Require(game.Process(swing.Resolve(game.Player1.Options())) && game.Player2.Hero.Health == 1,
                "the live 3-attack Hammer did not leave the 4-HP enemy hero at 1 HP");

            request.OwnHero.Weapon = new LiveWeaponDto { CardId = "BE_055t", Attack = 3, Durability = 2 };
            request.OwnHero.Attack = 5;
            game = Build(out _, out _);
            Require(game.Player1.Hero.AttackDamage == 5, "live hero lost or doubled bonus attack");
            Require(game.Process(EndTurnTask.Any(game.Player1)) && game.Player1.Hero.AttackDamage == 0 &&
                game.Player1.Hero.Weapon?.AttackDamage == 3, "bonus attack cleanup changed the equipped weapon");
            request.OwnHero.Attack = 0;
            Require(Build(out _, out _).Player1.Hero.AttackDamage == 3, "omitting hero attack lost weapon attack");

            request.OwnHero.Weapon = null;
            request.OwnHero.Attack = 2;
            Require(Build(out _, out _).Player1.Hero.AttackDamage == 2, "unarmed hero lost live attack");
            request.OwnHero.Attack = 1;
            game = Build(out _, out _).CloneExact();
            Require(game.Player1.Hero.AttackDamage == 1 && game.Process(EndTurnTask.Any(game.Player1)) &&
                game.CurrentPlayer == game.Player2 && game.Player1.Hero.AttackDamage == 0,
                "restored temporary hero attack survived end of turn");
            request.OwnHero.Attack = 2;
            request.OwnHero.Weapon = new LiveWeaponDto
                { CardId = "BE_055t", Attack = 3, Durability = 2, Damage = 2 };
            game = Build(out _, out _);
            Require(game.Player1.Hero.Weapon == null && game.Player1.Hero.AttackDamage == 2,
                "broken weapon changed live hero attack");

            request = JsonSerializer.Deserialize<AdvisorRequest>("""
                {
                  "turn": 20, "isOwnTurn": true,
                  "enemyHero": { "attack": 0, "weapon": { "cardId": "BE_055t", "attack": 3, "durability": 2 } }
                }
                """, AdvisorJsonOpts);
            game = Build(out _, out _);
            Require(game.CurrentPlayer == game.Player1 && game.Player2.Hero.AttackDamage == 0,
                "enemy weapon contributed attack on our turn");
            Require(game.Process(EndTurnTask.Any(game.Player1)) && game.CurrentPlayer == game.Player2 &&
                game.Player2.Hero.AttackDamage == 3, "enemy weapon did not contribute attack on its owner's turn");

            request.OwnHero.Weapon = new LiveWeaponDto { CardId = "BE_055t", Attack = 3, Durability = 2 };
            request.EnemyHero.Attack = 3;
            game = Build(out _, out _, ownTurn: false);
            Require(game.CurrentPlayer == game.Player2 && game.Player1.Hero.AttackDamage == 0 &&
                game.Player2.Hero.AttackDamage == 3, "snapshot did not restore hero attacks for the enemy turn");
            Console.WriteLine("advisor-live-smoke: live hero attack restoration passed");
        }

        void VerifyColossals()
        {
            request = new AdvisorRequest
            {
                Turn = 9,
                OwnBoard =
                [
                    BoardCard(42, "CATA_726t", 3, 3), BoardCard(40, "CATA_726", 7, 7),
                    BoardCard(41, "CATA_726t1", 3, 3)
                ],
                EnemyBoard =
                [
                    BoardCard(31, "CATA_139t", 1, 3),
                    new LiveBoardEntityDto
                    {
                        EntityId = 32, CardId = "CATA_139", Cost = 6, Attack = 9, Health = 14,
                        Damage = 2, NumTurnsInPlay = 2, AttacksThisTurn = 1, Exhausted = true
                    },
                    BoardCard(33, "CATA_139t2", 1, 3), BoardCard(34, "CATA_139t3", 2, 4),
                    BoardCard(35, "CATA_139t4", 2, 4)
                ]
            };
            var game = Build(out var ids, out var labels);
            CheckBoard(game.Player1, request.OwnBoard);
            CheckBoard(game.Player2, request.EnemyBoard);

            var wickerfang = game.Player2.BoardZone[1];
            Require(wickerfang.Card.ColossalAppendageIds.SequenceEqual(
                    new[] { "CATA_139t", "CATA_139t2", "CATA_139t3", "CATA_139t4" }) && wickerfang.AttackDamage == 9 &&
                wickerfang.Health == 12 && wickerfang.Damage == 2 && wickerfang.IsExhausted &&
                wickerfang.NumAttacksThisTurn == 1 && wickerfang[GameTag.NUM_TURNS_IN_PLAY] == 2,
                "Wickerfang lost its live stats or readiness");
            var chogall = game.Player1.BoardZone[1];
            Require(chogall.Card.ColossalAppendageIds.SequenceEqual(new[] { "CATA_726t", "CATA_726t1" }) &&
                game.Player1.BoardZone.Slots.Where(e => e != chogall).All(e => e.ActivatedTrigger != null) &&
                game.Player2.BoardZone.Slots.Where(e => e != wickerfang).All(e => e.ActivatedTrigger != null),
                "Colossal or appendage trigger fixture is missing");
            Console.WriteLine("advisor-live-smoke: exact Wickerfang and Cho'gall boards passed");

            void CheckBoard(Controller player, LiveBoardEntityDto[] expected)
            {
                var actual = player.BoardZone.Slots;
                Require(player.BoardZone.Count == expected.Length &&
                    actual.Select(e => e.Card.Id).SequenceEqual(expected.Select(e => e.CardId)) &&
                    actual.Select(e => ids[e.Id]).SequenceEqual(expected.Select(e => e.EntityId)) &&
                    actual.Select(e => labels[e.Id]).SequenceEqual(expected.Select(e => e.CardId)),
                    "snapshot changed the Colossal board order, identities, or live IDs");
            }
        }

        void VerifySnapshotZoneEffects()
        {
            request = new AdvisorRequest
            {
                Turn = 6,
                OwnBoard = [BoardCard(30, "NEW1_019", 2, 2), BoardCard(31, "BE_729", 2, 3), BoardCard(32)],
                OwnHand =
                [
                    new LiveHandCardDto { CardId = "GAME_005", Cost = 1 },
                    new LiveHandCardDto { CardId = "CATA_551", Cost = 3 }
                ]
            };
            var game = Build(out _, out _);
            var own = game.Player1;
            var coin = own.HandZone.Single(c => c.Card.Id == "GAME_005");
            var striker = own.HandZone.Single(c => c.Card.Id == "CATA_551");
            Require(game.Player2.Hero.Damage == 0, "Knife Juggler fired while restoring the board");
            Require(own.BoardZone[0].ActivatedTrigger != null && striker.ActivatedTrigger != null,
                "snapshot insertion did not register board and hand triggers");
            var cultist = own.BoardZone[1];
            Require(cultist.OngoingEffect != null && coin.Cost == 1, "Cultist aura was not applied");
            own.BoardZone.Remove(cultist);
            game.AuraUpdate();
            Require(coin.Cost == 0, "removing the Cultist did not undo the live cost aura");

            var summoned = (Minion)Entity.FromCard(own, Cards.FromId("CS2_182"));
            Generic.SummonBlock(game, summoned, -1, null);
            Require(game.Player2.Hero.Damage == 1, "Knife Juggler did not fire on an actual summon");
            Console.WriteLine("advisor-live-smoke: summon suppression, aura, and zone triggers passed");
        }

        void VerifyAdjacentAuraRemoval()
        {
            request = new AdvisorRequest { Turn = 6, OwnBoard = [BoardCard(30), BoardCard(31)] };
            var game = Build(out _, out _);
            var board = game.Player1.BoardZone;
            var wolf = (Minion)Entity.FromCard(game.Player1, Cards.FromId("CORE_EX1_162"));
            Generic.SummonBlock(game, wolf, -1, null);
            game.AuraUpdate();
            Require(board[1].AttackDamage == 5, "adjacent aura did not buff the left neighbour");

            // Clone between removal and cleanup. The departed source still remembers slot 2.
            game.Player1.GraveyardZone.Add(board.Remove(wolf));
            var clone = game.CloneExact();
            var other = clone.Player1.BoardZone;
            foreach (var minion in other.ToArray()) minion.Destroy();
            clone.DeathProcessingAndAuraUpdate();
            Require(other.Count == 0 && other.AdjacentAuras.Count == 0,
                "the cloned board retained a departed adjacent aura after simultaneous deaths");
            game.AuraUpdate();
            Require(board[1].AttackDamage == 4 && board.AdjacentAuras.Count == 0,
                "the original board retained a departed owner's buff");
            Console.WriteLine("advisor-live-smoke: adjacent aura removal across a clone and board clear passed");
        }

        void VerifySnapshotHandReplay()
        {
            const string informant = "CATA_614";
            const int liveClass = (int)CardClass.MAGE, liveScriptData2 = 7;
            var card = Cards.FromId(informant);
            request = new AdvisorRequest
            {
                Turn = 6,
                OwnHand =
                [
                    new LiveHandCardDto { EntityId = 300, CardId = informant, Cost = card.Cost },
                    new LiveHandCardDto
                    {
                        EntityId = 301, CardId = informant, Cost = card.Cost,
                        ScriptData1 = liveClass, ScriptData2 = liveScriptData2
                    }
                ],
                OwnDeckRemaining = [informant],
                EnemyHandCount = 2,
                EnemyDeckCount = 1
            };
            var game = Build(out var ids, out _);
            var hand = game.Player1.HandZone;
            var defaultInformant = hand[0];
            var liveInformant = hand[1];
            var enemyHand = game.Player2.HandZone;
            Require(hand.Count == 2 && ids[defaultInformant.Id] == 300 && ids[liveInformant.Id] == 301 &&
                hand.All(e => e.Zone == hand) &&
                hand.Select(e => e.ZonePosition).SequenceEqual(new[] { 0, 1 }) &&
                enemyHand.Count == 2 && enemyHand.All(e => e.Zone == enemyHand) &&
                enemyHand.Select(e => e.ZonePosition).SequenceEqual(new[] { 0, 1 }),
                "snapshot did not restore hand membership and positions");
            Require(defaultInformant[GameTag.TAG_SCRIPT_DATA_NUM_1] == 0 &&
                liveInformant[GameTag.TAG_SCRIPT_DATA_NUM_1] == liveClass &&
                liveInformant[GameTag.TAG_SCRIPT_DATA_NUM_2] == liveScriptData2 &&
                defaultInformant.ActivatedTrigger != null && liveInformant.ActivatedTrigger != null,
                "snapshot rerolled the Informant, lost live script data, or missed the hand trigger");

            Require(game.Process(EndTurnTask.Any(game.Player1)) && game.Process(EndTurnTask.Any(game.Player2)),
                "could not advance to the restored Informants' next turn");
            Require(defaultInformant[GameTag.TAG_SCRIPT_DATA_NUM_1] != 0 &&
                liveInformant[GameTag.TAG_SCRIPT_DATA_NUM_1] != liveClass,
                "restored Informants did not reroll on their next turn");
            Require(hand.Count == 3 && hand[2].Card.Id == informant &&
                hand[2][GameTag.TAG_SCRIPT_DATA_NUM_1] != 0 && hand[2].ActivatedTrigger != null,
                "drawing an Informant did not run its normal hand entry");
            Console.WriteLine("advisor-live-smoke: restored hand skipped entry and preserved forward triggers");
        }

        void VerifySnapshotOverflows()
        {
            const string secret = "EX1_287";
            const int largeDeckCount = 65;
            const int deckCapacity = DeckZone.DeckMaximumCapcity;
            request = new AdvisorRequest
            {
                Turn = 6,
                OwnDeckRemaining = Enumerable.Repeat("CS2_182", largeDeckCount).ToArray(),
                EnemyDeckCount = largeDeckCount
            };
            var largeDeckGame = Build(out _, out _);
            Require(largeDeckGame.Player1.DeckZone.Count == largeDeckCount &&
                largeDeckGame.Player2.DeckZone.Count == largeDeckCount,
                "snapshot truncated a legal 65-card deck");

            var quest = new LiveSecretDto { CardId = "TLC_446", QuestProgress = 2, QuestTotal = 6 };
            request = new AdvisorRequest
            {
                Turn = 6,
                OwnHero = new LiveHeroDto { BaseMana = 6 },
                OwnBoard =
                [
                    .. Enumerable.Range(100, 6).Select(id => BoardCard(id)),
                    new LiveBoardEntityDto { EntityId = 106, CardId = "CATA_584", IsLocation = true, Health = 3 },
                    BoardCard(107)
                ],
                EnemyBoard = Enumerable.Range(200, 8).Select(id => BoardCard(id)).ToArray(),
                OwnHand = Enumerable.Range(300, 11).Select(id => new LiveHandCardDto
                {
                    EntityId = id, CardId = id == 310 ? "BE_055t" : "GAME_005"
                }).ToArray(),
                EnemyHandCount = 11,
                OwnSecrets = Enumerable.Range(0, 6).Select(_ => new LiveSecretDto { CardId = secret }).ToArray(),
                EnemyQuests = [quest, .. Enumerable.Range(0, 5).Select(_ => new LiveSecretDto { CardId = secret })],
                EnemySecretCount = 5,
                OwnDeckRemaining = Enumerable.Repeat("CS2_182", deckCapacity + 1).ToArray(),
                EnemyDeckCount = deckCapacity + 1
            };
            var warnings = new List<string>();
            var ids = new Dictionary<int, int>();
            var game = BuildLiveSnapshot(request, meta, warnings, out var labels, ids);
            Require(game.Player1.BoardZone.SlotCount == 7 && game.Player2.BoardZone.SlotCount == 7 &&
                game.Player1.BoardZone.GetSlot(6) is BoardObject location && ids[location.Id] == 106 &&
                game.Player1.HandZone.Count == 10 && game.Player2.HandZone.Count == 10 &&
                game.Player1.GraveyardZone.Count == 0 && game.Player2.GraveyardZone.Count == 0 &&
                !labels.ContainsValue("BE_055t") && !ids.ContainsValue(107) && !ids.ContainsValue(207) &&
                !ids.ContainsValue(310), "board or hand overflow made an extra live entity or burned a card");
            Require(game.Player1.SecretZone.Count == 5 && game.Player2.SecretZone.Count == 4 &&
                game.Player2.SecretZone.ModernQuests.Single()[GameTag.QUEST_PROGRESS] == 2,
                "secret or quest overflow lost the retained slots or quest progress");
            Require(game.Player1.DeckZone.Count == deckCapacity && game.Player2.DeckZone.Count == deckCapacity &&
                game.Player1.DeckZone.IsFull && game.Player2.DeckZone.IsFull,
                "deck overflow did not respect the engine capacity on both sides");
            string[] zones = ["Own board", "Enemy board", "Own hand", "Enemy hand", "Own secrets",
                "Enemy quests", "Enemy hidden secrets", "Own deck", "Enemy deck"];
            Require(warnings.Count == zones.Length && zones.All(zone => warnings.Any(w => w.StartsWith(zone, StringComparison.Ordinal))),
                "snapshot did not warn for every overflowing zone: " + string.Join("; ", warnings));

            request = new AdvisorRequest { Turn = 6, EnemyQuests = [quest], EnemySecretCount = 5 };
            warnings.Clear();
            game = BuildLiveSnapshot(request, meta, warnings, out _);
            Require(game.Player2.SecretZone.OccupiedSecretSlots == 5 && game.Player2.SecretZone.Count == 4 &&
                warnings.Count == 1 && warnings[0].StartsWith("Enemy hidden secrets", StringComparison.Ordinal),
                "hidden secrets did not fill only the slots left by the enemy quest");

            var opt = new LiveHandCardDto { CardId = "TLC_622", Cost = 2 };
            var storedSpell = Cards.FromId(opt.CardId);
            request = new AdvisorRequest
            {
                Turn = 6, OwnHero = new LiveHeroDto { BaseMana = 6 },
                OwnHand = Enumerable.Range(0, 10).Select(_ => new LiveHandCardDto { CardId = "GAME_005" }).ToArray()
            };
            warnings.Clear();
            Require(BuildArchaedasCurrent(request, opt, meta, storedSpell, warnings: warnings) == null &&
                warnings.Count == 1 && warnings[0].Contains("BE_055t", StringComparison.Ordinal),
                "full Archaedas probe hand did not skip the Hammer with a warning");
            request.OwnHand = request.OwnHand[..^1];
            warnings.Clear();
            var probe = BuildArchaedasCurrent(request, opt, meta, storedSpell, warnings: warnings);
            Require(probe != null && warnings.Count == 0 && probe.Player1.HandZone.Count == 10 &&
                probe.Player1.HandZone.Last() is Weapon hammer && hammer.Card.Id == "BE_055t" &&
                hammer.Cost == opt.Cost && PayloadRules.WeaponSpellDbfId(hammer) == storedSpell.AssetId,
                "Archaedas probe did not restore the Hammer and payload into the open slot");
            Console.WriteLine("advisor-live-smoke: snapshot and Archaedas overflow guards passed");
        }

        void VerifyActiveQuest()
        {
            const string questId = "TLC_602";
            const string rewardId = "TLC_602t";
            foreach (int progress in new[] { 2, 9 })
            {
                request = new AdvisorRequest
                {
                    Turn = 6,
                    OwnSecrets = [new LiveSecretDto { CardId = questId, QuestProgress = progress, QuestTotal = 10 }],
                    EnemyDeckCount = 1
                };
                var live = Build(out _, out var labels);
                var quest = live.Player1.SecretZone.ModernQuests.Single();
                Require(quest.QuestProgress == progress && quest.QuestTotalProgress == 10 && labels[quest.Id] == questId,
                    "live quest did not retain its progress, total and label");

                var fair = FairBotState.CreateTemplate(live, live.Player1.PlayerId, DeckStyle.Control, new FairOptions())
                    .Instantiate(17);
                var after = fair.ForReplyEndTurn().FingerprintGame;
                Require(after.CurrentPlayer == after.Player2 && quest.QuestProgress == progress,
                    "simulated END_TURN did not pass the turn or mutated the original live quest");
                if (progress == 2)
                {
                    Require(after.Player1.SecretZone.ModernQuests.Single().QuestProgress == 3,
                        "cloned live quest did not advance from 2/10 to 3/10");
                    Require(live.Process(EndTurnTask.Any(live.Player1)) && quest.QuestProgress == 3,
                        "original live quest did not advance from 2/10 to 3/10");
                }
                else
                {
                    Require(after.Player1.SecretZone.ModernQuests.Count == 0 &&
                        after.Player1.GraveyardZone.Any(c => c.Id == quest.Id && c is Spell { QuestProgress: 10 }) &&
                        after.Player1.HandZone.Count(c => c.Card.Id == rewardId) == 1,
                        "cloned live quest did not complete at 10/10 and grant TLC_602t to its owner");
                }
            }
            Console.WriteLine("advisor-live-smoke: active live quest progress and cloned reward passed");
        }

        void VerifyVanillaTokenAliases()
        {
            var tokens = new[]
            {
                (Live: BoardCard(201, "JAIL_504tt01", 1, 1), EngineId: "CFM_712_t01"),
                (Live: BoardCard(202, "JAIL_504tt04", 4, 4), EngineId: "CFM_712_t04"),
                (Live: BoardCard(203, "JAIL_504tt07", 7, 7), EngineId: "CFM_712_t07"),
                (Live: BoardCard(204, "CS2_101t8", 1, 1), EngineId: "CS2_101t"),
                (Live: BoardCard(205, "jail_504TT30", 30, 30), EngineId: "CFM_712_t30")
            };
            request = new AdvisorRequest { Turn = 6, EnemyBoard = tokens.Select(t => t.Live).ToArray() };
            var game = Build(out var liveIds, out var labels);
            Require(game.Player2.BoardZone.Count == tokens.Length, "live token alias snapshot lost a board entity");
            foreach (var (live, engineId) in tokens)
            {
                var minion = game.Player2.BoardZone.Single(m => liveIds[m.Id] == live.EntityId);
                Require(minion.Card.Id == engineId && labels[minion.Id] == live.CardId &&
                    minion.AttackDamage == live.Attack && minion.Health == live.Health,
                    $"live token {live.CardId} did not retain its identity or stats");
            }

            string[] unsupported = ["JAIL_504tt00", "JAIL_504tt31", "JAIL_504tt1", "CS2_101t8x", "TOY_896"];
            request.EnemyBoard = unsupported.Select((id, i) => BoardCard(210 + i, id)).ToArray();
            var warnings = new List<string>();
            BuildLiveSnapshot(request, meta, warnings, out _);
            Require(warnings.Count == unsupported.Length &&
                unsupported.All(id => warnings.Any(w => w.Contains($" {id} ", StringComparison.Ordinal))),
                "malformed token aliases and unimplemented cards must still warn: " + string.Join("; ", warnings));
            Console.WriteLine("advisor-live-smoke: vanilla token aliases and unsupported-card warnings passed");
        }

        void VerifyAssembledDamageReentry()
        {
            var acolyteCard = Cards.FromId("CORE_EX1_007");
            var attendant = Cards.FromId("CATA_304");
            request = new AdvisorRequest { Turn = 6, OwnDeckRemaining = [attendant.Id] };
            foreach (bool immediate in new[] { false, true })
            {
                var game = Build(out _, out _);
                var owner = game.Player1;
                var composed = Card.CreateAssembledCard(attendant, acolyteCard, attendant);
                Require(composed.Power.Trigger is { Type: TriggerType.TAKE_DAMAGE, TriggerSource: TriggerSource.SELF },
                    "assembled card did not retain the self-damage trigger");
                composed.Power.Trigger.FastExecution = immediate;
                var minion = (Minion)Entity.FromCard(owner, composed);
                Generic.SummonBlock(game, minion, -1, null);
                Require(minion.Health == 8, "the assembled minion must start at full Health");

                int hits = 0;
                void CountHit(IEntity _) => hits++;
                minion.TakeDamageTrigger += CountHit;
                minion.TakeDamage(game.Player2.Hero, 1);
                minion.TakeDamageTrigger -= CountHit;
                Require(hits is 3 or 4,
                    $"assembled trigger did not settle after the living repeats and lethal hit (hits={hits}, immediate={immediate})");
                game.DeathProcessingAndAuraUpdate();
                Require(minion.Zone == owner.GraveyardZone && owner.BoardZone.Count == 0 && game.IsSnapshotBoundary,
                    $"assembled trigger did not finish at a decision boundary with its owner in the graveyard (immediate={immediate})");
            }

            var lethalGame = Build(out _, out _);
            var player = lethalGame.Player1;
            var acolyte = (Minion)Entity.FromCard(player, acolyteCard);
            Generic.SummonBlock(lethalGame, acolyte, -1, null);
            acolyte.TakeDamage(lethalGame.Player2.Hero, acolyte.Health);
            lethalGame.DeathProcessingAndAuraUpdate();
            Require(acolyte.Zone == player.GraveyardZone && player.HandZone.Any(c => c.Card.Id == attendant.Id) &&
                lethalGame.IsSnapshotBoundary, "the Acolyte must draw on its first lethal hit");
            Console.WriteLine("advisor-live-smoke: assembled damage trigger reentry passed");
        }

        void VerifyChoiceComponents()
        {
            var body = Cards.FromId("CATA_304");
            var donor = Cards.FromId("CORE_EX1_007");
            Require(ResolveAssembledCard(body, 1, 1) == body &&
                ResolveAssembledCard(body, int.MaxValue, 1) == body &&
                ResolveAssembledCard(body, 1, Cards.FromId("CS2_023").AssetId) == body,
                "Sentinel, unknown, and unsupported Assemble halves must fall back to the base card");
            var deck = new ImportedDeck("choice-smoke", "Choice smoke", FormatType.FT_STANDARD,
                Cards.FromId("HERO_01"), [body, donor], new Dictionary<string, string[]>());
            var brain = new BrainOptions();
            request = new AdvisorRequest { Turn = 8, OwnHero = new LiveHeroDto { BaseMana = 10 } };

            var game = Build(out _, out _);
            var own = game.Player1;
            var context = new EffectContext(game, own.Id, own.Hero.Id);
            Require(context.DiscoverWithDarkGift([body, donor, Cards.FromId("CS2_182")]), "Dark Gift did not open");
            var state = Encode(game, out var pointers);
            foreach (int offerId in own.Choice.Choices)
            {
                var offer = game.IdEntityDic[offerId];
                var gift = DarkGifts.Registry.Single(g => g.SpellId == game.IdEntityDic[offer[GameTag.DARK_GIFT_ENTITY]].Card.Id);
                var token = state.Tokens[pointers[offerId] - 1];
                Require(token.Zone == 8 && Has(token, gift.EnchantmentId, CompEnchantment) &&
                    !Has(token, gift.SpellId, CompEnchantment), "pre-pick Dark Gift lacked its enchantment component");
                Require(ExtractComponents(game, offer, null, false, false).CompRoles == null,
                    "opponent Dark Gift leaked a private component");
            }

            request.OwnHero.Class = "HUNTER";
            request.OwnHand = [new LiveHandCardDto { CardId = "BE_553", Cost = 1 }];
            game = Build(out _, out _);
            Require(game.Process(game.Player1.Options().First(t => t.PlayerTaskType == PlayerTaskType.PLAY_CARD &&
                t.Source?.Card?.Id == "BE_553")), "Assemble donor prompt did not open");
            var frame = game.Resolution.CurrentEffect;
            Require(frame is { NextStep: 2 } && game.Player1.Choice.Choices.Count > 0, "missing Assemble donor frame");
            var pendingBody = game.IdEntityDic[frame.Restore(game).Number];
            Require(pendingBody.Zone?.Type == Zone.SETASIDE, "Assemble body was not set aside");
            state = Encode(game, out pointers);
            foreach (int id in game.Player1.Choice.Choices)
            {
                var token = state.Tokens[pointers[id] - 1];
                Require(token.Zone == 8 && Has(token, pendingBody.Card.Id, CompCreator),
                    "Assemble donor did not expose exactly one body component");
            }

            request.OwnHand =
            [
                new LiveHandCardDto { EntityId = 201, CardId = body.Id, Cost = 3, Attack = 9, Health = 10,
                    AssembleFirstHalfDbfId = donor.AssetId, AssembleSecondHalfDbfId = 1 },
                new LiveHandCardDto { EntityId = 202, CardId = body.Id, Cost = 4,
                    AssembleSecondHalfDbfId = donor.AssetId }
            ];
            request.OwnBoard = [BoardCard(203, body.Id, 7, 9)];
            request.OwnBoard[0].Damage = 2;
            request.OwnBoard[0].AssembleFirstHalfDbfId = donor.AssetId;
            request.EnemyBoard = [BoardCard(204, body.Id, 5, 10)];
            request.EnemyBoard[0].AssembleFirstHalfDbfId = 1;
            request.EnemyBoard[0].AssembleSecondHalfDbfId = donor.AssetId;
            game = Build(out var liveIds, out _);
            state = Encode(game, out pointers);
            foreach (var (live, top, bottom, zone) in new[]
                { (201, donor.Id, body.Id, 3), (202, body.Id, donor.Id, 3),
                  (203, donor.Id, body.Id, 4), (204, body.Id, donor.Id, 5) })
            {
                var token = state.Tokens[pointers[liveIds.Single(p => p.Value == live).Key] - 1];
                Require(token.Zone == zone && Has(token, top, CompAssembleFirstHalf) &&
                    Has(token, bottom, CompAssembleSecondHalf) && AutoHasParts(token.CompRoles),
                    $"Assemble snapshot lost ordered halves for entity {live}");
            }
            Require(game.Player1.HandZone[0] is Minion { Cost: 3, AttackDamage: 9, Health: 10 },
                $"Assemble changed hand stats: cost={game.Player1.HandZone[0].Cost}, atk={((Minion)game.Player1.HandZone[0]).AttackDamage}, hp={((Minion)game.Player1.HandZone[0]).Health}");
            Require(game.Player1.BoardZone[0] is Minion { AttackDamage: 7, Damage: 2, Health: 7 } &&
                game.Player2.BoardZone[0] is Minion { AttackDamage: 5, Health: 10 }, "Assemble changed board stats");

            request.OwnBoard = [];
            request.EnemyBoard = [];
            request.OwnHand = [];
            request.PendingChoice = true;
            request.Type = "choose";
            request.ChoiceLayout = "assemble";
            request.ChoiceSource = "BE_553";
            request.AssembleTarget = new LiveHandCardDto { CardId = body.Id, Cost = 1 };
            request.ChoiceOptions = JsonSerializer.Deserialize<LiveHandCardDto[]>("""
                [
                  {"entityId": 301, "cardId": "CORE_EX1_007", "assembleSide": "left", "assembleSlot": "first"},
                  {"entityId": 302, "cardId": "CORE_EX1_007", "assembleSide": "left", "assembleSlot": "second"},
                  {"entityId": 303, "cardId": "CORE_EX1_110", "assembleSide": "right", "assembleSlot": "first"},
                  {"entityId": 304, "cardId": "CORE_EX1_110", "assembleSide": "right", "assembleSlot": "second"}
                ]
                """, AdvisorJsonOpts);
            var existing = new LiveHandCardDto { EntityId = 205, CardId = body.Id, Cost = 5, DarkGiftCardId = "EDR_100t2" };
            var fullHand = new AdvisorRequest
            {
                OwnHero = new LiveHeroDto { BaseMana = 2 },
                OwnHand = Enumerable.Repeat(new LiveHandCardDto { CardId = donor.Id }, 10).ToArray()
            };
            fullHand.OwnHand[4] = existing;
            var result = BuildAssembleChoiceCard(existing, request.ChoiceOptions[0]);
            var post = BuildPostChoiceRequest(fullHand, result, false, existing.EntityId);
            var probe = BuildChoiceProbeRequest(fullHand, result, darkGiftAlreadyApplied: true);
            Require(fullHand.OwnHand[4] == existing && post.OwnHand.Length == 10 &&
                post.OwnHand[4].EntityId == result.EntityId && !post.OwnHand[4].ApplyDarkGiftStats &&
                probe.OwnHero.BaseMana == result.Cost && !probe.OwnHand[0].ApplyDarkGiftStats,
                "Assemble must replace its slot in a full hand and preserve the existing Dark Gift discount");
            VerifyAdvice(301, (token, i) => Has(token, request.ChoiceOptions[i].CardId,
                i % 2 == 0 ? CompAssembleFirstHalf : CompAssembleSecondHalf), body.Id);

            request.ChoiceLayout = "";
            request.ChoiceSource = "MEND_046";
            request.AssembleTarget = null;
            request.ChoiceOptions = new[] { "CORE_CS2_029", "CORE_CS2_032", "CORE_EX1_391", "CS2_023" }
                .Select((id, i) => new LiveHandCardDto { EntityId = 401 + i, CardId = id }).ToArray();
            VerifyAdvice(401, (token, i) => Has(token, request.ChoiceOptions[i].CardId, CompStoredSpell), "MEND_046t");
            VerifyRetailAssemble();
            Console.WriteLine("advisor-live-smoke: Dark Gift offers, both Assemble half orders, and four-option Assemble/Bashana passed");

            void VerifyRetailAssemble()
            {
                const string bodyId = "BE_152", chariotId = "BE_701", approximation = "已按白板属性近似";
                const int chariotDbf = 129943;
                var retailBody = Cards.FromId(bodyId);
                var donors = new[] { Cards.FromId(chariotId), Cards.FromId("BE_552") };
                Require(donors[0].AssetId == chariotDbf && donors.Append(retailBody).All(c => c.AssetId > 1 &&
                    SabberStoneCore.Loader.AssembleCatalog.Supports(c)), "Retail Assemble recipes unavailable");
                var fallbackWarnings = new List<string>();
                Require(RestoreLiveAssembledCard(retailBody, chariotDbf, int.MaxValue, fallbackWarnings) == retailBody &&
                    fallbackWarnings.Count == 1 && fallbackWarnings[0].Contains(approximation, StringComparison.Ordinal),
                    "Unknown Assemble donor must retain the approximation warning");
                var caster = RestoreLiveAssembledCard(retailBody, Cards.FromId("CATA_483").AssetId,
                    Cards.FromId("FIR_913").AssetId, fallbackWarnings);
                Require(caster.SpellPower == 1 && caster.Power.PowerTask != null && caster.Power.Trigger == null &&
                    fallbackWarnings.Count == 1, "CATA_483/FIR_913 failed to restore as a conditional Battlecry");

                var target = new LiveHandCardDto { EntityId = 501, CardId = bodyId,
                    Cost = retailBody.Cost, Attack = retailBody.ATK, Health = retailBody.Health };
                var assembled = target.Copy();
                assembled.CardType = "MINION";
                assembled.AssembleFirstHalfDbfId = chariotDbf;
                assembled.AssembleSecondHalfDbfId = retailBody.AssetId;
                var board = BoardCard(502, bodyId, 7, 9);
                board.AssembleFirstHalfDbfId = chariotDbf;
                board.AssembleSecondHalfDbfId = retailBody.AssetId;
                request = new AdvisorRequest { Turn = 8, OwnHero = new LiveHeroDto { Class = "DRUID", BaseMana = 4, UsedMana = 4 },
                    OwnHand = [assembled], OwnBoard = [board] };
                var warnings = new List<string>();
                var restored = BuildLiveSnapshot(request, meta, warnings, out _);
                var encoded = Encode(restored, out _);
                Require(warnings.Count == 0 && restored.Player1.BoardZone[0].Card.Power.Trigger?.Type ==
                    SabberStoneCore.Enums.TriggerType.AFTER_PLAY_MINION,
                    "Retail Assemble snapshot warnings: " + string.Join("; ", warnings));
                Require(encoded.Tokens.Any(t => Matches(t, 3, chariotId, donorFirst: true)),
                    "Retail Assemble lost the BE_701/BE_152 hand components");
                Require(encoded.Tokens.Any(t => Matches(t, 4, chariotId, donorFirst: true)),
                    "Retail Assemble lost the BE_701/BE_152 board components");

                request.Type = "choose";
                request.PendingChoice = true;
                request.ChoiceLayout = "assemble";
                request.ChoiceSource = "BE_044";
                request.OwnHand = [target];
                request.OwnBoard = [];
                request.AssembleTarget = target;
                request.ChoiceOptions = new[] { "first", "second" }.SelectMany(slot => donors.Select(card => (slot, card)))
                    .Select((offer, i) => new LiveHandCardDto { EntityId = 510 + i,
                        CardId = offer.card.Id, Cost = offer.card.Cost, AssembleSlot = offer.slot }).ToArray();
                var batches = new List<AutoState[]>();
                var advice = JsonSerializer.SerializeToElement(AutoAdvisorChoose(request, meta, deck, deck, brain,
                    (states, _) => { batches.Add(states); return new float[states.Length]; }, "smoke", 0, Stopwatch.StartNew()));
                var choiceWarnings = advice.GetProperty("warnings");
                const int optionCount = 4;
                Require(advice.GetProperty("ok").GetBoolean() && advice.GetProperty("options").GetArrayLength() == optionCount &&
                    choiceWarnings.GetArrayLength() == 0, $"Retail Assemble advice: {advice}");
                Require(batches.Count == 2 && batches[0].Length == optionCount && batches[1].Length == optionCount,
                    "Retail Assemble did not evaluate all four options in both stages");
                for (int i = 0; i < optionCount; i++)
                {
                    var option = request.ChoiceOptions[i];
                    string donorId = option.CardId;
                    bool donorFirst = option.AssembleSlot == "first";
                    Require(batches[0][i].Tokens.Any(t => Matches(t, 3, donorId, donorFirst)),
                        $"Retail Assemble did not sample the {donorId} {option.AssembleSlot}-slot result in hand");
                    Require(batches[1].Any(s => s.Tokens.Any(t => Matches(t, 4, donorId, donorFirst))),
                        $"Retail Assemble did not play the {donorId} {option.AssembleSlot}-slot result in its probe");
                }
                Console.WriteLine("advisor-live-smoke: retail Assemble passed");

                static bool Matches(AutoToken token, int zone, string donorId, bool donorFirst) =>
                    token.Zone == zone && token.CardId == bodyId &&
                    Has(token, donorFirst ? donorId : bodyId, CompAssembleFirstHalf) &&
                    Has(token, donorFirst ? bodyId : donorId, CompAssembleSecondHalf);
            }

            AutoState Encode(Game snapshot, out Dictionary<int, int> ids)
            {
                var trace = new AutoMatchTrace(2, deck, deck, brain, false, false);
                trace.BeforeDecision(snapshot);
                return EncodeAutoState(snapshot, snapshot.Player1, trace.Facts(snapshot, snapshot.Player1), [], [], 0, out ids);
            }

            void VerifyAdvice(int expected, Func<AutoToken, int, bool> valid, string resultId)
            {
                var batches = new List<AutoState[]>();
                var advice = JsonSerializer.SerializeToElement(AutoAdvisorChoose(request, meta, deck, deck, brain,
                    (states, _) =>
                    {
                        batches.Add(states);
                        return batches.Count == 1 ? [1f, 0.8f, 0.6f, 0.4f] : new float[states.Length];
                    }, "smoke", 15, Stopwatch.StartNew()));
                Require(advice.GetProperty("ok").GetBoolean() && advice.GetProperty("warnings").GetArrayLength() == 0,
                    $"Unexpected {request.ChoiceSource} advice warnings/errors: {advice}");
                var options = advice.GetProperty("options");
                Require(options.GetArrayLength() == 4 && options[0].GetProperty("entityId").GetInt32() == expected,
                    $"Unexpected {request.ChoiceSource} option ranking: {advice}");
                Require(batches.Count == 2 && batches[0].Length == 4 && batches[1].Length >= 4,
                    $"{request.ChoiceSource} did not evaluate all four options and their plays");
                for (int i = 0; i < 4; i++)
                    Require(batches[0][i].Tokens.Any(t => t.Zone == 3 && t.CardId == resultId && valid(t, i)),
                        $"{request.ChoiceSource} did not encode the result of {request.ChoiceOptions[i].CardId}");
                Require(batches[1].All(s => s.Tokens.Any(t => t.Zone == 4 && t.CardId == resultId)),
                    $"{request.ChoiceSource} probe did not play the reconstructed card: " +
                    string.Join("; ", batches[1].Select(s => string.Join(",", s.Tokens.Where(t => t.Zone is 3 or 4).Select(t => $"{t.CardId}:{t.Zone}")))));
            }

            static bool Has(AutoToken token, string id, int role) => token.CompIds != null &&
                token.CompIds.Zip(token.CompRoles).Count(p => p.First == id && p.Second == role) == 1;
        }

        static LiveBoardEntityDto BoardCard(int id, string cardId = "CS2_182", int attack = 4, int health = 5) =>
            new() { EntityId = id, CardId = cardId, Attack = attack, Health = health, NumTurnsInPlay = 1 };

        Dictionary<int, int> Bind(LiveTurnPlan cached, Game actual, Dictionary<int, int> actualIds)
        {
            var actualSignature = LivePlanSignature(actual);
            Require(cached.Signature == actualSignature,
                $"cached and live signatures differ\nexpected: {cached.Signature}\nactual:   {actualSignature}");
            Require(BindLivePlan(cached, actual, actualIds, out var bound), "could not bind cached entities to live IDs");
            return bound;
        }

        int Attachments(Minion m) => m.AppliedEnchantments?.Count(e => e.Card.Id == enchantment) ?? 0;
        static void VerifyTrade(Game game, BotAction move, Minion umbra, Minion gnome) =>
            Require(game.Process(move.Resolve(game.Player1.Options())) &&
                umbra.Zone == game.Player1.GraveyardZone && gnome.Zone == game.Player2.GraveyardZone,
                "Domain did not finish off the 8/8 after the 6/6 traded into it");
        static BotAction Action(FairBotState state, PlayerTaskType type, Func<PlayerTask, bool> matches) =>
            ActionFor(state.FingerprintGame, type, matches);
        static BotAction ActionFor(Game game, PlayerTaskType type, Func<PlayerTask, bool> matches) =>
            BotAction.From(game.Player1.Options().Single(t => t.PlayerTaskType == type && matches(t)));
        static BotAction Choice(FairBotState state, Func<IEntity, bool> matches) =>
            Action(state, PlayerTaskType.CHOOSE,
                t => ((ChooseTask)t).Choices.Any(id => matches(state.FingerprintGame.IdEntityDic[id])));
        static void Require(bool condition, string message)
        {
            if (!condition) throw new InvalidOperationException(message);
        }
    }
}
