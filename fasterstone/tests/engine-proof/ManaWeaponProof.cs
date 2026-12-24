using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

internal static class ManaWeaponProof
{
    internal static void Run()
    {
        var game = PlayerDecisionProof.Fixture();
        var p = game.CurrentPlayer;
        p.BaseMana = 1;
        p.OverloadOwed = 5;
        game.MainRessources();
        Core2026Proof.Check(p.OverloadLocked == 2 && p.RemainingMana == 0 && p.OverloadOwed == 0,
            "overload locks at most the refreshed mana crystals");

        var old = (Weapon)Entity.FromCard(p, Cards.FromId("CS2_106"));
        p.Hero.AddWeapon(old);
        Core2026Proof.Check(!old.HasDeathrattle, "plain weapon has no printed Deathrattle");
        old.HasDeathrattle = true;
        Core2026Proof.Check(old.HasDeathrattle, "granted weapon Deathrattle");
        old.HasDeathrattle = false;
        old.ToBeDestroyed = true;

        var replacement = (Weapon)Entity.FromCard(p, Cards.FromId("FP1_021"));
        p.Hero.AddWeapon(replacement);
        game.DeathProcessingAndAuraUpdate();
        Core2026Proof.Check(p.Hero.Weapon == replacement && p.GraveyardZone.Count(w => w == old) == 1,
            "stale destruction leaves replacement equipped and old weapon buried once");
        Core2026Proof.Check(replacement.HasDeathrattle, "printed weapon Deathrattle");
        replacement.HasDeathrattle = false;
        Core2026Proof.Check(!replacement.HasDeathrattle, "explicit zero suppresses printed weapon Deathrattle");
        replacement.ToBeDestroyed = true;
        game.DeathProcessingAndAuraUpdate();
        Core2026Proof.Check(p.Hero.Weapon == null && replacement.Zone == p.GraveyardZone,
            "queued destruction still removes the equipped weapon");
        Console.WriteLine("PASS overload cap, weapon replacement and dynamic Deathrattle");
    }
}
