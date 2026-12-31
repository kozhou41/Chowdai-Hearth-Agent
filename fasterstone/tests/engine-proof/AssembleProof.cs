using System.IO.Compression;
using System.Text.Json;
using HsSim;
using SabberStoneCore.Enchants;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Loader;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using static Core2026Proof;
using static PoolPilotProof;

internal static class AssembleProof
{
    private static void Check(bool condition, string message) => Core2026Proof.Check(condition, message);

    [GroupProof("b15-assemble")]
    internal static void Run()
    {
        SplitBehavior();
        Sweep();
        Catalog();
        Unpinned_SummonPayloadPosition();
        Unpinned_QueuedPayloadIdentity();
        Unpinned_IndependentHalves();
        Unpinned_TriggerLifecycle();
        Unpinned_ThawHandResidence();
        Pinned_FilterStages();
        SeededOrderedSampling();
        TwoDonorSampling();
        Unpinned_CapacityAndCombo();
        Unpinned_ComboRepetition();
        Unpinned_SourceLeaves();
        Unpinned_AssembleReviewRegressions();
        Console.WriteLine("PASS Assemble catalog, independent halves, lifecycle, hand residence, filters, seeded ordering, capacity");
    }

    private static Minion PlaySplit(Game g, string top, string bottom, string body = "CORE_LOOT_413")
    {
        var p = g.CurrentPlayer;
        var card = Card.CreateAssembledCard(Cards.FromId(body), Cards.FromId(top), Cards.FromId(bottom));
        var source = (Minion)Generic.DrawCard(p, card);
        p.BaseMana = 10; p.UsedMana = 0;
        Check(g.Process(PlayCardTask.Any(p, source)), top + "/" + bottom + " play");
        return source;
    }

    private static void SplitBehavior()
    {
        Game Fresh() => KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE);
        var g = Fresh(); var p = g.Player1;
        var caster = PlaySplit(g, "CATA_483", "FIR_913");
        Check(caster.SpellPower == 1 && p.HandZone.Count == 0, "spell damage header gates Elemental generation");
        Play(g, p, "CS2_029", p.Opponent.Hero);
        Check(p.HandZone.Count == 0, "Fire trigger does not travel with the bottom");
        PlaySplit(g, "CATA_483", "FIR_913");
        var elemental = p.HandZone.Single();
        Check(elemental.Card.IsRace(Race.ELEMENTAL) && elemental.Cost == Math.Max(0, elemental.Card.Cost - 3),
            "positive spell damage unlocks a discounted Elemental from the donor pool");
        g = Fresh(); p = g.Player1;
        PlaySplit(g, "CORE_DMF_067", "CATA_483");
        Check(p.BoardZone.Count == 2 && p.BoardZone.All(m => m.SpellPower == 0),
            "lower copy has neither the damage gate nor spell power");

        g = Fresh(); p = g.Player1;
        PlaySplit(g, "FIR_913", "BE_152");
        Play(g, p, "GAME_005");
        Check(p.HandZone.Count == 0, "schoolless spell excluded");
        Play(g, p, "CS2_029", p.Opponent.Hero);
        Check(p.HandZone.Single().Card.Id == "BE_152t", "Fire trigger grants the selected Blessing");
        g = Fresh(); p = g.Player1;
        PlaySplit(g, "BE_701", "BE_152");
        Check(p.HandZone.Count == 0, "chariot excludes itself");
        Play(g, p, "CS2_182");
        Check(p.HandZone.Single().Card.Id == "BE_152t", "chariot triggers immediately after another play");
        End(g);
        Check(p.HandZone.Count == 1, "Blessing does not carry its end-turn trigger");

        g = Fresh(); p = g.Player1;
        PlaySplit(g, "EDR_540", "BE_552");
        Play(g, p, "CS2_182");
        Check(!p.HandZone.Any(m => m.Card.Id == "BE_553t"), "first play does not qualify");
        Play(g, p, "CS2_182");
        Check(p.HandZone.Count(m => m.Card.Id == "BE_553t") == 1, "repeat grants one Overdrive");
        g = Fresh(); p = g.Player1;
        PlaySplit(g, "BE_552", "BE_552");
        Play(g, p, "CS2_082");
        Check(g.Process(p.Options().First(t => t.PlayerTaskType == PlayerTaskType.HERO_ATTACK &&
            t.Target == p.Opponent.Hero)) && p.HandZone.Any(m => m.Card.Id == "BE_553t"), "hero attack header");

        foreach (string id in new[] { "CATA_528", "FIR_902", "BE_873", "TLC_232" })
        {
            g = Fresh(); p = g.Player1;
            int armor = p.Hero.Armor;
            PlaySplit(g, id, "CORE_LOOT_413");
            End(g); Check(p.Hero.Armor == armor, id + " did not fire on enemy turn");
            RoundTrip(g, id);
            End(g); Check(p.Hero.Armor == armor + 3, id + " fires at owner start");
            End(g); End(g); Check(p.Hero.Armor == armor + 3, id + " fires just once");
        }

        foreach (string id in new[] { "EDR_102", "BE_204" })
        {
            g = Fresh(); p = g.Player1;
            PlaySplit(g, "CORE_DMF_067", id);
            Check(p.Choice?.Choices.Count > 0, id + " must suspend on direct Battlecry");
            RoundTrip(g, id);
            var copy = Game.LoadSnapshotWithPools(g.SaveSnapshot(), g.OfflinePools);
            foreach (var next in new[] { g, copy })
            {
                if (id == "BE_204") CthunRulesProof.Pick(next, "BE_013t4");
                else AnswerAll(next, next.Player1);
            }
            Check(Canonical.State(g) == Canonical.State(copy), id + " resumes the donor choice");
            if (id == "EDR_102") Check(p.HandZone.Any(m => m.Card.Rarity == Rarity.LEGENDARY),
                "Legendary Discover awarded a card");
            else Check(p.BoardZone.Count(m => m.Card.Id == "BE_013t5") == 2, "C'Thun executes the chosen ability");
            g = Fresh(); p = g.Player1;
            var victim = PlaySplit(g, "CORE_LOOT_413", id);
            End(g); Kill(g, victim);
            Check(p.Choice == null && !g.Resolution.HasSuspendedEffect, id + " enemy-turn death resolves automatically");
            RoundTrip(g, id);
        }

        foreach (string id in new[] { "CORE_BT_480", "BE_264", "TIME_021" })
        {
            g = Fresh(); p = g.Player1;
            PlaySplit(g, id, "CORE_LOOT_413");
            Check(p.Hero.Armor == 3, id + " Outcast at edge");
            Add(p, "CS2_182");
            var middle = Generic.DrawCard(p, ArmorBody(id));
            Add(p, "CS2_182");
            PlayEntity(g, p, middle);
            Check(p.Hero.Armor == 3, id + " Outcast not in middle");
        }
        g = Fresh(); p = g.Player1;
        PlaySplit(g, "CORE_EX1_131", "CORE_LOOT_413");
        Check(p.Hero.Armor == 0, "Combo off");
        PlaySplit(g, "CORE_EX1_131", "CORE_LOOT_413");
        Check(p.Hero.Armor == 3, "Combo on");
        g = Fresh(); p = g.Player1;
        PlaySplit(g, "TLC_903", "CORE_LOOT_413", "CORE_LOE_039");
        Check(p.Hero.Armor == 0, "Kindred off");
        Play(g, p, "CS2_171");
        End(g); End(g);
        PlaySplit(g, "TLC_903", "CORE_LOOT_413", "CORE_LOE_039");
        Check(p.Hero.Armor == 3, "Kindred checks the body race");
    }

    private static void Sweep()
    {
        var body = Cards.FromId("CORE_LOOT_413");
        var cry = Cards.FromId("CORE_DMF_067");
        foreach (var donor in Cards.All.Where(AssembleCatalog.Supports))
        foreach (bool header in new[] { true, false })
        {
            string label = donor.Id + (header ? "/top" : "/bottom");
            try
            {
                var game = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE);
                var p = game.Player1;
                var definition = Card.CreateAssembledCard(body, header ? donor : cry, header ? body : donor);
                var source = (Minion)Generic.DrawCard(p, definition);
                p.BaseMana = 10; p.UsedMana = 0;
                Check(game.Process(PlayCardTask.Any(p, source)), label + " play");
                int answers = 0;
                while (p.Choice != null)
                {
                    RoundTrip(game, label);
                    Check(++answers <= 8, label + " looping choice");
                    PlayerDecisionProof.Answer(game, p.Choice.Choices[0]);
                }
                RoundTrip(game, label);
                if (source.Zone == p.BoardZone && game.State == State.RUNNING)
                {
                    if (!p.HandZone.IsFull && !p.BoardZone.IsFull) Play(game, p, "CS2_182");
                    End(game);
                    End(game);
                    if (source.Zone == p.BoardZone) Kill(game, source);
                    End(game);
                }
                RoundTrip(game, label);
            }
            catch (Exception e) { throw new Exception(label, e); }
        }
    }

    private static void RoundTrip(Game game, string label)
    {
        string state = Canonical.State(game);
        byte[] bytes = game.SaveSnapshot();
        var clone = game.CloneExact(history: true);
        var loaded = Game.LoadSnapshotWithPools(bytes, game.OfflinePools);
        Check(state == Canonical.State(clone) && state == Canonical.State(loaded), label + " clone/snapshot");
        clone.RestoreRewindBaseline(bytes);
        Check(state == Canonical.State(clone), label + " rewind");
    }

    private static void TwoDonorSampling()
    {
        var cards = Cards.All.Where(AssembleCatalog.Supports).Take(8).ToArray();
        var game = new Game(new SabberStoneCore.Config.GameConfig());
        foreach (int count in new[] { 0, 1, 2, cards.Length })
        {
            var pool = cards.Take(count).ToArray();
            for (int seed = 0; seed < 32; seed++)
            {
                game.Random = new Util.DeepCloneableRandom(seed);
                var expected = AssembleRules.Take(game, pool.ToList(), 2);
                long draws = game.Random.DrawCount;
                game.Random = new Util.DeepCloneableRandom(seed);
                Check(expected.SequenceEqual(AssembleRules.TakeTwo(game, pool)) && game.Random.DrawCount == draws,
                    "two-donor fast path preserves order and RNG consumption");
            }
        }
    }

    internal static void Catalog()
    {
        // The catalogue is compared with the client export's rows in the client tier only (ClientExport.Oracle).
        var rows = ClientExport.Oracle ? ClientExport.RequireCards().Values.Where(c =>
            c.GetProperty("tags").TryGetProperty("4533", out var tag) && tag.GetInt32() != 0
            && c.GetProperty("text").GetString().Count(ch => ch == '&') == 1).ToArray() : null;
        if (rows != null)
        {
            Check(rows.Length == 321 && rows.Length == AssembleCatalog.Entries.Count, "exact curated export catalog, including alias identities");
            foreach (var row in rows)
            {
                var entry = AssembleCatalog.Entries[row.GetProperty("cardId").GetString()];
                Check(entry.DbfId == row.GetProperty("dbfId").GetInt32() && entry.Text == row.GetProperty("text").GetString(),
                    "catalog identity and split text match pinned export");
            }
        }
        else ClientExport.Skip("Assemble catalogue against the client export");
        var supported = Cards.All.Where(AssembleCatalog.Supports).ToArray();
        Check(supported.Length >= 50, "audited executable subset installed");
        foreach (var top in supported)
        foreach (var bottom in supported)
        {
            var composed = Card.CreateAssembledCard(bottom, top, bottom);
            Check(composed.Id == bottom.Id && composed.AssetId == bottom.AssetId && composed.Cost == bottom.Cost
                && composed.ATK == bottom.ATK && composed.Health == bottom.Health && composed.Class == bottom.Class
                && composed.Text == AssembleCatalog.Half(top, true) + AssembleCatalog.Half(bottom, false),
                "all audited halves compose without changing body metadata");
            Check(composed[(GameTag)32] == top[(GameTag)32] && composed[(GameTag)4577] == top[(GameTag)4577],
                "native trigger presentation follows the chosen upper half");
        }
        Console.WriteLine($"assemble catalog: pinned={rows?.Length.ToString() ?? "skipped"}; executable={supported.Length}");
    }

    private static void Unpinned_SummonPayloadPosition()
    {
        foreach (string top in new[] { "CORE_DMF_067", "CORE_LOOT_413", "TIME_428" })
        foreach (string lower in new[] { "CORE_EX1_110", "TLC_225", "TLC_237", "EDR_492", "JAIL_440", "CATA_476", "CORE_AV_337",
            "CORE_BOT_256", "CORE_GVG_114", "FIR_901", "BE_270" })
        {
            var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.WARRIOR); var p = g.Player1;
            var location = LocationProofs.Location(p); var left = Summon(p, "CS2_182");
            var definition = Card.CreateAssembledCard(Cards.FromId("CORE_LOOT_413"), Cards.FromId(top), Cards.FromId(lower));
            var source = (Minion)Generic.DrawCard(p, definition);
            var right = Summon(p, "CS2_182"); p.BaseMana = 10; p.UsedMana = 0;
            Check(g.Process(PlayCardTask.Any(p, source, zonePosition: 2)), "positioned composite play accepted");
            if (top == "CORE_LOOT_413") Kill(g, source);
            if (top == "TIME_428") End(g);
            var tokens = p.BoardZone.Where(m => m.Id != left.Id && m.Id != right.Id && m.Id != source.Id).ToArray();
            Check(tokens.Length > 0, "composed summon payload executes");
            var prefix = new[] { location.Id, left.Id }.Concat(source.Zone == p.BoardZone ? new[] { source.Id } : Array.Empty<int>());
            Check(p.BoardZone.Slots.Select(e => e.Id).SequenceEqual(prefix.Concat(tokens.Select(m => m.Id)).Append(right.Id)),
                "Unpinned_Assemble summon payload uses selected event's physical source slot: " + top + "/" + lower);
            if (lower == "CORE_EX1_110") Check(tokens.All(m => m.AttackDamage == 5 && m.Health == 5), "pinned Core Baine snapshot retained");
            // Direct death fixtures settle their summons at the next public action boundary.
            End(g);
            Check(Canonical.State(g) == Canonical.State(Game.LoadSnapshotWithPools(g.SaveSnapshot(), g.OfflinePools)), "adapted summon payload snapshot");
        }
    }

    private static Game CorpseGame()
    {
        var game = new Game(new SabberStoneCore.Config.GameConfig {
            EnableCorpses = true, RandomSeed = 7, StartPlayer = 1, Shuffle = false, SkipMulligan = true,
            History = true, Logging = false, FormatType = FormatType.FT_STANDARD,
            Player1HeroClass = CardClass.DEATHKNIGHT, Player2HeroClass = CardClass.MAGE,
            Player1Deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 30).ToList(),
            Player2Deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 30).ToList()
        });
        game.StartGame();
        KnownMetaProofFixture.UseBlackEmpire(game);
        foreach (var owner in new[] { game.Player1, game.Player2 })
        {
            foreach (var card in owner.HandZone.ToArray()) owner.SetasideZone.Add(owner.HandZone.Remove(card));
            owner.BaseMana = 10;
        }
        return game;
    }

    private static void Unpinned_AssembleReviewRegressions()
    {
        foreach (var (id, armor) in new[] { ("CS2_182", 0), ("CS2_029", 6) })
        {
            var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE); var p = g.Player1;
            for (int i = 0; i < 2; i++) p.DeckZone.Add(Entity.FromCard(p, Cards.FromId(id)));
            PlaySplit(g, "BE_270", "CORE_LOOT_413");
            Check(p.HandZone.Count == 2 && p.HandZone.All(card => card.Card.Id == id) && p.Hero.Armor == armor,
                $"BE_270 draws two {id} and gains {armor} Armor");
        }

        foreach (bool gifted in new[] { false, true })
        {
            var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE); var p = g.Player1;
            var minion = (Minion)Add(p, "CS2_182");
            if (gifted) Check(DarkGifts.Give(minion, p.Hero), "FIR_901 grant Dark Gift in hand");
            PlaySplit(g, "FIR_901", "CORE_LOOT_413");
            Check(p.Hero.Armor == (gifted ? 3 : 0), $"FIR_901 checks for a Dark Gift in hand (gifted={gifted})");
        }

        foreach (string id in new[] { "BE_550", "DINO_434" })
        {
            var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE); var p = g.Player1;
            var source = PlaySplit(g, id, "CORE_LOOT_413");
            Check(p.Hero.Armor == 0, id + " Battlecry does not run the lower payload");
            Check(id == "BE_550" ? p.BoardZone.Count > 1 : p.HandZone.Any(card => card.Card.Cost == 1 && card.Card.Type == CardType.MINION),
                id + " printed Battlecry still executes");
            Kill(g, source);
            Check(p.Hero.Armor == 3, id + " Deathrattle runs the lower payload once");
            RoundTrip(g, id + " payload routing");
        }

        {
            var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE); var p = g.Player1;
            PlaySplit(g, "CORE_EX1_319", "BE_734");
            int before = p.BoardZone.Count;
            End(g);
            Check(p.BoardZone.Count == before + 1, "BE_734 summons one copy at turn end");
            RoundTrip(g, "BE_734 turn end");

            g = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE); p = g.Player1;
            Summon(p, "LOE_077");
            PlaySplit(g, "CORE_EX1_319", "BE_734");
            before = p.BoardZone.Count;
            End(g);
            Check(p.BoardZone.Count == before + 2, "Brann BE_734 registers one trigger for two Battlecries");

            g = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE); p = g.Player1;
            var silenced = PlaySplit(g, "CORE_EX1_319", "BE_734");
            before = p.BoardZone.Count; silenced.Silence(); g.DeathProcessingAndAuraUpdate(); End(g);
            Check(p.BoardZone.Count == before, "Silenced BE_734 clears its end trigger");

            g = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE); p = g.Player1;
            var chariot = PlaySplit(g, "BE_701", "BE_734");
            Play(g, p, "CS2_182"); End(g);
            int firstTurn = p.BoardZone.Count;
            End(g); Play(g, p, "CS2_182"); End(g);
            Check(p.BoardZone.Count > firstTurn && chariot.Zone == p.BoardZone, $"BE_701 re-arms BE_734 on the next turn ({firstTurn}->{p.BoardZone.Count})");
            RoundTrip(g, "BE_734 lifecycle");
        }

        {
            var g = CorpseGame(); var p = g.Player1; p[GameTag.CORPSES] = 0;
            PlaySplit(g, "DINO_416", "CORE_LOOT_413");
            var victim = Summon(p, "CS2_182"); int armor = p.Hero.Armor; Kill(g, victim);
            Check(p.Hero.Armor == armor + 3, "DINO_416 top death trigger ignores corpse cost on the lower half");

            g = CorpseGame(); p = g.Player1; p[GameTag.CORPSES] = 0;
            var direhorn = PlaySplit(g, "CORE_DMF_067", "DINO_416");
            Check(direhorn[GameTag.REBORN] == 0 && CorpseRules.Available(p) == 0, "DINO_416 lower payload requires three Corpses");
            p[GameTag.CORPSES] = 3; var paid = PlaySplit(g, "CORE_DMF_067", "DINO_416");
            Check(paid[GameTag.REBORN] == 1 && CorpseRules.Available(p) == 0, "DINO_416 lower payload spends three Corpses for Reborn");
        }

        {
            var g = CorpseGame(); var p = g.Player1; p[GameTag.CORPSES] = 0;
            PlaySplit(g, "CORE_EDR_003", "CORE_LOOT_413");
            Kill(g, Summon(p, "CS2_182"));
            Check(CorpseRules.Available(p) == 2, "Falric in FirstHalf doubles Corpses");
            g = CorpseGame(); p = g.Player1; p[GameTag.CORPSES] = 0;
            PlaySplit(g, "CORE_LOOT_413", "CORE_LOOT_413", "CORE_EDR_003");
            Kill(g, Summon(p, "CS2_182"));
            Check(CorpseRules.Available(p) == 1, "Falric only as body does not double Assemble Corpses");
        }

        foreach (string id in new[] { "BE_150", "BE_204", "CATA_484", "CORE_BT_321", "CORE_LOE_039", "CORE_ONY_022",
            "CORE_RLK_066", "CORE_WON_096", "EDR_102", "END_013", "FIR_924", "JAIL_123", "MEND_301", "TIME_013", "TLC_461" })
        {
            var g = CorpseGame(); var p = g.Player1; var opponent = g.Player2;
            var victim = PlaySplit(g, "CORE_LOOT_413", id);
            End(g); Kill(g, victim);
            Check(p.Choice == null && opponent.Choice == null && !g.Resolution.HasSuspendedEffect, id + " enemy-turn Discover does not suspend");
            Add(opponent, "EDR_102"); Play(g, opponent, "EDR_102");
            AnswerAll(g, opponent); RoundTrip(g, id + " enemy-turn Discover");
        }

        foreach (string id in new[] { "CORE_SW_047", "MEND_801" })
        {
            var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE); var p = g.Player1;
            var silenced = PlaySplit(g, id, "CORE_LOOT_413");
            silenced.Silence(); g.DeathProcessingAndAuraUpdate(); g.ProcessTasks();
            Check(p.Hero.Armor == 0, "Silenced " + id + " does not run the lower payload");
            RoundTrip(g, id + " Silence");
        }

        {
            var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE); var p = g.Player1;
            PlaySplit(g, "TLC_522", "EDR_102");
            Check(p.Choice != null, "Opu opens its first Discover");
            AnswerAll(g, p);
            Add(p, "GAME_005"); Play(g, p, "GAME_005");
            int before = p.HandZone.Count;
            PlaySplit(g, "TLC_522", "EDR_102");
            Check(p.Choice != null, "Opu Combo opens its first Discover");
            PlayerDecisionProof.Answer(g, p.Choice.Choices[0]);
            RoundTrip(g, "Opu Combo continuation");
            AnswerAll(g, p);
            Check(p.HandZone.Count >= before + 2, "Opu Combo resolves two Discovers");
        }
    }

    private static void Unpinned_QueuedPayloadIdentity()
    {
        var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.WARRIOR); var p = g.Player1;
        var definition = Card.CreateAssembledCard(Cards.FromId("CORE_LOOT_413"), Cards.FromId("CORE_DMF_067"), Cards.FromId("CORE_EX1_110"));
        var source = (Minion)Generic.DrawCard(p, definition); PlayEntity(g, p, source);
        var queued = source.Power.PowerTask;
        Generic.ChangeEntityBlock(p, source, Cards.FromId("CS2_182"), true);
        int count = p.BoardZone.Count;
        queued.Process(g, p, source, null, new TaskStack());
        Check(p.BoardZone.Count == count + 1 && p.BoardZone.Last().Card.Id == "EX1_110t", "queued payload retains its recipe after source transformation");
    }

    private static Card ArmorBody(string top = "CORE_DMF_067") => Card.CreateAssembledCard(
        Cards.FromId("CORE_LOOT_413"), Cards.FromId(top), Cards.FromId("CORE_LOOT_413"));

    private static void Unpinned_IndependentHalves()
    {
        var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.WARRIOR); var p = g.Player1;
        var definition = ArmorBody();
        int armor = p.Hero.Armor;
        var source = Generic.DrawCard(p, definition);
        PlayEntity(g, p, source);
        Check(p.Hero.Armor == armor + 3 && source.HasDeathrattle, "new Battlecry and Deathrattle execute selected armor payload");
        var clone = g.CloneExact(history: true); var loaded = Game.LoadSnapshotWithPools(g.SaveSnapshot(), g.OfflinePools);
        foreach (var next in new[] { g, clone, loaded })
        {
            var player = next.Player1; var body = (Minion)next.IdEntityDic[source.Id];
            var handCopy = Generic.Copy(player, player.Hero, body, Zone.HAND);
            Check(handCopy.Card.Text == definition.Text && handCopy.Card[AssembleRules.FirstHalf] == definition[AssembleRules.FirstHalf],
                "backward copy keeps composed definition");
            body.Silence(); next.DeathProcessingAndAuraUpdate();
            Check(!body.HasDeathrattle, "Silence suppresses composed text");
            Check(Generic.ReturnToHandBlock(player, body) && body.Card.Text == definition.Text, "bounce keeps composed identity");
            PlayEntity(next, player, body);
            Check(player.Hero.Armor == armor + 6 && body.HasDeathrattle, "bounce restores composed intrinsic text");
            Kill(next, body);
            Check(player.Hero.Armor == armor + 9, "selected Deathrattle runs after replay");
            var revived = Generic.Copy(player, player.Hero, body, Zone.PLAY);
            Check(revived.Card.Text == definition.Text && revived.HasDeathrattle, "graveyard resummon keeps composition");
            Kill(next, (Minion)revived);
            Check(player.Hero.Armor == armor + 12, "resummoned selected payload executes");
        }
        Check(Canonical.State(g) == Canonical.State(clone) && Canonical.State(g) == Canonical.State(loaded),
            "stateful composed payload exact clone/snapshot and future identity");
    }

    private static void Unpinned_TriggerLifecycle()
    {
        var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.WARRIOR); var p = g.Player1;
        var definition = ArmorBody("TIME_428");
        var source = (Minion)Generic.DrawCard(p, definition); PlayEntity(g, p, source);
        int armor = p.Hero.Armor;
        End(g); Check(p.Hero.Armor == armor + 3, "owner end triggers lower payload");
        End(g); Check(p.Hero.Armor == armor + 3, "opponent end cannot trigger");
        source.Silence(); g.DeathProcessingAndAuraUpdate();
        End(g); Check(p.Hero.Armor == armor + 3, "Silence removes selected trigger");
        End(g); Generic.ReturnToHandBlock(p, source); PlayEntity(g, p, source);
        Generic.ReturnToHandBlock(p, source);
        End(g); Check(p.Hero.Armor == armor + 3, "leave-play cancels trigger");
    }

    private static void Unpinned_ThawHandResidence()
    {
        var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE); var p = g.Player1;
        Play(g, p, "BE_257"); AnswerAll(g, p);
        var held = p.HandZone.Single(c => c.Card[AssembleRules.FirstHalf] != c.Card[AssembleRules.SecondHalf]);
        int cost = held.Cost;
        var copy = Generic.Copy(p, p.Hero, held, Zone.HAND);
        var foreign = Generic.Copy(p.Opponent, p.Hero, held, Zone.HAND);
        var saved = Game.LoadSnapshotWithPools(g.SaveSnapshot(), g.OfflinePools);
        foreach (var next in new[] { g, g.CloneExact(history: true), saved })
        {
            var owner = next.Player1; var original = next.IdEntityDic[held.Id]; var localCopy = next.IdEntityDic[copy.Id];
            var opponentCopy = next.IdEntityDic[foreign.Id];
            End(next);
            Check(original.Cost == cost - 1 && localCopy.Cost == cost - 1 && opponentCopy.Cost == cost,
                "independent recurrence uses current controller owner end");
            End(next); Check(original.Cost == cost - 1 && opponentCopy.Cost == cost - 1, "opponent recurrence independent");
            owner.DeckZone.Add(owner.HandZone.Remove(original));
            Generic.Draw(owner, original);
            PlayEntity(next, owner, localCopy);
            AnswerAll(next, owner);
            Generic.ReturnToHandBlock(owner, (Minion)localCopy);
            Check(original.AppliedEnchantments.All(e => e.Card.Id != "BE_257e")
                && localCopy.AppliedEnchantments.All(e => e.Card.Id != "BE_257e"), "shuffle/play permanently end recurrence");
            int drawnCost = original.Cost, bouncedCost = localCopy.Cost;
            End(next); Check(original.Cost == drawnCost && localCopy.Cost == bouncedCost, "draw/bounce do not restart recurrence");
        }
        // Effective zero must not bank reductions behind another modifier.
        var zeroGame = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE); var zeroPlayer = zeroGame.Player1;
        var zero = Generic.DrawCard(zeroPlayer, ArmorBody());
        Generic.AddEnchantmentBlock(zeroGame, Cards.FromId("BE_257e"), zero, zero);
        CostRules.AddModifier((Playable)zero, EffectOperator.SUB, 20);
        End(zeroGame);
        Check(zero.AppliedEnchantments.All(e => e.Card.Id != "BE_257e2"), "zero effective Cost banks no negative discounts");
    }

    internal static void AnswerAll(Game game, Controller player)
    {
        while (player.Choice != null) PlayerDecisionProof.Answer(game, player.Choice.Choices[0]);
    }

    private static void Pinned_FilterStages()
    {
        var body = Cards.FromId("CORE_LOOT_413"); var donor = Cards.FromId("CORE_EX1_007");
        Check(AssembleRules.DonorMatches(body, donor, "BE_851", CardClass.DRUID), "Unpinned_StewardOnlyBaseBeast: non-Beast donor admitted");
        Check(AssembleRules.DonorMatches(body, donor, "BE_553", CardClass.HUNTER), "Unpinned_TinkerOnlyBaseMech: non-Mech donor admitted");
        Check(AssembleRules.DonorMatches(body, donor, "BE_571", CardClass.DEATHKNIGHT), "Pinned_Fleshshape: no Deathrattle predicate on donors");
        Check(AssembleRules.DonorMatches(body, donor, "BE_740", CardClass.WARRIOR), "Pinned_Chisel: no Taunt predicate on donors");
        Check(AssembleRules.DonorMatches(body, donor, "BE_229", CardClass.PALADIN), "Pinned_Sandcrafter: no owner-end predicate on donors");
        var one = Cards.FromId("BE_207");
        Check(AssembleRules.DonorMatches(one, body, "BE_262", (CardClass)14)
            && AssembleRules.DonorMatches(one, donor, "BE_262", (CardClass)14)
            && !AssembleRules.DonorMatches(one, Cards.FromId("TIME_100"), "BE_262", (CardClass)14),
            "Pinned_AttentiveTenderBaseOneDonorsOneThroughThree");
        var four = Cards.FromId("TIME_100");
        Check(AssembleRules.DonorMatches(four, Cards.FromId("CS3_024"), "BE_044", CardClass.MAGE)
            && AssembleRules.DonorMatches(four, Cards.FromId("CORE_EX1_110"), "BE_044", CardClass.MAGE)
            && !AssembleRules.DonorMatches(four, Cards.FromId("CORE_EX1_559"), "BE_044", CardClass.MAGE),
            "Pinned_FetcherPrimaryFourDonorsFourToSix");
        Check(AssembleRules.PrimaryMatches(Cards.FromId("CORE_EX1_559"), "BE_257", CardClass.ROGUE),
            "explicit Mage primary remains Mage when acquired by another hero class");
        Check(AssembleRules.DonorMatches(Cards.FromId("CORE_EX1_559"), Cards.FromId("CORE_UNG_848"), "BE_257", CardClass.MAGE),
            "Pinned_ThawMageBaseAllowsNeutralDonor");
        Check(!AssembleRules.PrimaryMatches(body, "BE_702", CardClass.ROGUE)
            && AssembleRules.PrimaryMatches(Cards.FromId("CORE_EX1_319"), "BE_702", CardClass.ROGUE),
            "Unpinned_Shadowcrafter excludes Neutral and current class from body");
    }

    private static void Unpinned_SourceLeaves()
    {
        var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE); var p = g.Player1;
        var source = (Minion)Play(g, p, "BE_044");
        Kill(g, source);
        AnswerAll(g, p);
        Check(p.Choice == null && p.HandZone.Count(c => c.Card[AssembleRules.FirstHalf] != c.Card[AssembleRules.SecondHalf]) == 1,
            "started composition finishes after source leaves play");
        var stable = g.SaveSnapshot();
        g.RestoreRewindBaseline(stable);
        Check(p != g.Player1 && g.Player1.HandZone.Any(c => c.Card[AssembleRules.FirstHalf] != c.Card[AssembleRules.SecondHalf]),
            "in-place Rewind restores composed definition");
    }

    private static void SeededOrderedSampling()
    {
        var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.MAGE); var reference = g.CloneExact(history: true);
        var cards = new[] { "CORE_LOOT_413", "CORE_EX1_007", "CORE_EX1_110", "TIME_100", "EDR_492" }.Select(Cards.FromId).ToList();
        var expected = new List<string>(); var candidates = cards.ToList();
        for (int i = 0; i < 2; i++) { int pick = reference.Random.Next(candidates.Count); expected.Add(candidates[pick].Id); candidates.RemoveAt(pick); }
        var actual = AssembleRules.Take(g, cards, 2).Select(c => c.Id).ToArray();
        Check(actual.SequenceEqual(expected) && g.Random.CaptureState().Equals(reference.Random.CaptureState()),
            "seeded, order-sensitive donor selection and exact RNG consumption");
        Check(AssembleRules.Take(g, new List<Card>(), 2).Length == 0, "empty bucket yields nothing");
    }

    private static void Unpinned_CapacityAndCombo()
    {
        var g = KnownMetaProofFixture.BlackEmpireGame(CardClass.HUNTER); var p = g.Player1;
        while (!p.BoardZone.IsFull) Summon(p, "CS2_182");
        Play(g, p, "BE_553"); AnswerAll(g, p);
        Check(p.HandZone.Any(c => c.Card[AssembleRules.FirstHalf] != c.Card[AssembleRules.SecondHalf]), "full board does not constrain hand generation");
        FillHand(p); var source = p.BoardZone[0]; int before = p.HandZone.Count;
        Cards.FromId("BE_553").Power.PowerTask.Process(g, p, source, null, new TaskStack());
        Check(p.HandZone.Count == before && p.GraveyardZone.Any(c => c.Card[AssembleRules.FirstHalf] != c.Card[AssembleRules.SecondHalf]),
            "full hand burns composed result and Overdrive without replacing held cards");
        var combo = KnownMetaProofFixture.BlackEmpireGame(CardClass.ROGUE); var rogue = combo.Player1;
        Play(combo, rogue, "BE_702");
        Check(rogue.Choice == null && !rogue.HandZone.Any(c => c.Card[AssembleRules.FirstHalf] != c.Card[AssembleRules.SecondHalf]),
            "inactive Combo generates nothing");
    }

    private static void Unpinned_ComboRepetition()
    {
        foreach (var (support, coin, combos, battlecries) in new[] {
            ("shark", true, 2, 2), ("shark", false, 0, 2),
            ("none", true, 1, 1), ("brann", true, 1, 2),
            ("opposing-shark", true, 1, 1), ("silenced-shark", true, 1, 1),
            ("shark-and-brann", true, 2, 2)
        })
        foreach (string id in new[] { "CORE_EX1_131", "BE_702", "BE_044" })
        {
            var game = KnownMetaProofFixture.BlackEmpireGame(CardClass.ROGUE); var p = game.Player1;
            if (support.Contains("shark"))
            {
                var shark = Summon(support == "opposing-shark" ? p.Opponent : p, "TRL_092");
                if (support == "silenced-shark") { shark.Silence(); game.DeathProcessingAndAuraUpdate(); }
            }
            if (support.Contains("brann")) Summon(p, "LOE_077");
            if (coin) Play(game, p, "GAME_005");
            int plays = p.PlayHistory.Count, minions = p.NumMinionsPlayedThisTurn;
            var source = Play(game, p, id);
            int answers = 0, expected = id == "BE_044" ? battlecries : combos;
            while (p.Choice != null)
            {
                Check(answers++ < 4, "Combo/Battlecry repetition must terminate");
                var clone = game.CloneExact(history: true);
                var bytes = game.SaveSnapshot(); var loaded = Game.LoadSnapshotWithPools(bytes, game.OfflinePools);
                Check(bytes.SequenceEqual(loaded.SaveSnapshot()), "repeated decision snapshot bytes stable");
                foreach (var next in new[] { game, clone, loaded })
                    PlayerDecisionProof.Answer(next, next.Player1.Choice.Choices[0]);
                Check(Canonical.State(game) == Canonical.State(clone) && Canonical.State(game) == Canonical.State(loaded)
                    && Canonical.History(game) == Canonical.History(loaded)
                    && game.Random.CaptureState().Equals(clone.Random.CaptureState())
                    && game.Random.CaptureState().Equals(loaded.Random.CaptureState()),
                    "repetition resumes identically at each donor/half boundary");
            }
            int results = id == "CORE_EX1_131" ? p.BoardZone.Count(m => m.Card.Id == "EX1_131t")
                : p.HandZone.Count(c => c.Card[AssembleRules.FirstHalf] != c.Card[AssembleRules.SecondHalf]);
            Check(results == expected && answers == (id == "CORE_EX1_131" ? 0 : expected * 2),
                $"Unpinned_ComboRepetition {id}/{support}/coin={coin}: expected {expected}, got {results}, answers={answers}");
            Check(p.PlayHistory.Count == plays + 1 && p.NumMinionsPlayedThisTurn == minions + 1
                && p.UsedMana == source.Cost && !game.Resolution.HasSuspendedEffect,
                "repeated effect pays, records and plays source once");
        }
        var decisions = Cards.All.Where(c => c.Power?.PowerTask is SabberStoneCore.Tasks.SimpleTasks.DecisionBattlecryTask).ToArray();
        Console.WriteLine($"decision repetition audit: recipes={decisions.Length}; Combo={string.Join(",", decisions.Where(c => c.Combo).Select(c => c.Id))}");
    }
}
