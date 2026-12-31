using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using static Core2026Proof;

internal static class HeraldPlacementProof
{
    internal static void Run()
    {
        var game = HeraldProof.New(CardClass.SHAMAN);
        var own = game.Player1;
        own.BaseMana = 2;
        own.Opponent.Hero.Damage = own.Opponent.Hero.Health - 2;
        var left = Summon(own, "UNG_809t1");
        left.NumAttacksThisTurn = 1;
        left.IsExhausted = true;
        var attacker = Summon(own, "UNG_809t1");
        attacker.IsExhausted = false;
        var beetle = Summon(own, "EDR_818t");
        beetle.NumAttacksThisTurn = 1;
        beetle.IsExhausted = true;
        var sentinel = Add(own, "CATA_565");
        var state = FairBotState.Create(game, own.PlayerId, 1, DeckStyle.Tempo);
        Core2026Proof.Check(attacker.AttackDamage == 1 && attacker.Health == 2 && own.Opponent.Hero.Armor == 0
            && own.Opponent.BoardZone.Count == 0, "Herald lethal setup");
        CheckSlots(state, sentinel.Id, 4);
        var profile = NpcCatalog.All[2];
        var job = TurnPlanner.Job(state, profile, DeckPlans.ForId(profile.PlanId), 1);
        while (!job.IsDone) job.StepNode();
        var line = job.Result.Line;
        Core2026Proof.Check(job.HasVerifiedLethal && line.Count == 2 && line[0].Source == sentinel.Id && line[0].Position == 1
            && line[1].Source == attacker.Id && line[1].Target == own.Opponent.Hero.Id
            && state.Apply(line[0]).Apply(line[1]).OwnPlayState == PlayState.WON, "Herald: interior Soldier gives lethal");

        Verify(CardClass.WARLOCK, "CATA_725", 4);
        Verify(CardClass.WARRIOR, "CS2_182", 4, partner: "CATA_725t");
        Verify(CardClass.WARRIOR, "CATA_722", 3);
        Verify(CardClass.WARRIOR, "CATA_722", 4, current: CardClass.SHAMAN);
        Verify(CardClass.WARRIOR, "CATA_722", 4, selected: CardClass.SHAMAN);
        Verify(CardClass.PRIEST, "CATA_565", 4);
        Verify(CardClass.PRIEST, "CATA_722", 4, opponent: CardClass.WARLOCK);
        Verify(CardClass.SHAMAN, "CATA_153", 4); // Al'Akir summons two adjacent auras without Herald.
        Console.WriteLine("PASS Herald placements: Shaman lethal, Warlock neighbor, class fallbacks and pruning");
    }

    private static void Verify(CardClass hero, string source, int count, string partner = "UNG_809t1",
        CardClass selected = CardClass.INVALID, CardClass opponent = CardClass.MAGE, CardClass current = CardClass.INVALID)
    {
        var game = HeraldProof.New(hero, opponent: opponent);
        var own = game.Player1;
        if (selected != CardClass.INVALID) own[HeraldRules.Profile] = (int)selected;
        if (current != CardClass.INVALID) own.Hero[GameTag.CLASS] = (int)current;
        Summon(own, "UNG_809t1");
        Summon(own, partner);
        Summon(own, "EDR_818t");
        var card = Add(own, source);
        CheckSlots(FairBotState.Create(game, own.PlayerId, 1, DeckStyle.Tempo), card.Id, count);
    }

    private static void CheckSlots(FairBotState state, int source, int count)
    {
        var plays = TurnBeam.FilterLegalActions(state.Facts, state.Actions).Where(a => a.Source == source).ToArray();
        var expected = count == 4 ? new[] { 0, 1, 2, 3 } : new[] { 0, 1, 3 };
        Core2026Proof.Check(plays.Select(a => a.Position).SequenceEqual(expected),
            $"{state.Facts.Own.Class} {state.Facts.Own.Hand.Single().CardId}: expected {count} slots, got {string.Join(",", plays.Select(a => a.Position))}");
    }
}
