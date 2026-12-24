using System.Diagnostics;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using static Core2026Proof;

internal static class ForagingSlyvernProof
{
    internal static void Run() => StandardSetsProof.Case("BE_859", (g, p, id) => {
        InfinityTrade(g.CloneExact(history: false, suppressPowerHistory: true), id, 0);
        InfinityTrade(g.CloneExact(history: true), id, 2);

        var source = (Minion)Play(g, p, id); Core2026Proof.Check(source.HasTaunt, "printed Taunt"); int before = p.HandZone.Count;
        source.AttackDamage = 4; Kill(g, source); Core2026Proof.Check(p.HandZone.Count == before + 4, "Deathrattle draws buffed Attack");
        source = Summon(p, id); source.AttackDamage = 0; before = p.HandZone.Count; Kill(g, source); Core2026Proof.Check(p.HandZone.Count == before, "zero Attack draws none");
        source = Summon(p, id); source.AttackDamage = 3; Kill(g, source);
        Core2026Proof.Check(p.HandZone.Count == before + 3, "three Attack draws three cards");
        while (p.HandZone.Count < 9) Add(p, "CS2_182"); source = Summon(p, id); int deck = p.DeckZone.Count; Kill(g, source);
        Core2026Proof.Check(p.HandZone.Count == 10 && p.DeckZone.Count == deck - 2, "hand cap burns excess draw");
        foreach (var card in p.DeckZone.ToArray()) { p.DeckZone.Remove(card); p.SetasideZone.Add(card); }
        source = Summon(p, id); source.AttackDamage = 4; int health = p.Hero.Health; Kill(g, source);
        Core2026Proof.Check(p.Hero.Fatigue == 4 && p.Hero.Health == health - 10, "four-Attack Deathrattle attempts all draws: 1+2+3+4 fatigue");
        p.Hero.Armor = 16;
        source = Summon(p, id); source.AttackDamage = 5; Kill(g, source);
        Core2026Proof.Check(p.Hero.Fatigue == 9 && p.Hero.Armor == 0 && p.Hero.Health == 1, "fatigue 5 through 9 consumes armor and leaves one Health");

        ImmuneFatigue(g.CloneExact(history: false), id);
        p.Hero.IsImmune = true;
        int start = g.PowerHistory.Full.Count;
        Kill(g, Summon(p, id));
        Core2026Proof.Check(p.Hero.Fatigue == 11 && p.Hero.Health == 1 && g.PowerHistory.Full.Skip(start)
            .OfType<PowerHistoryBlockStart>().Count(b => b.BlockType == BlockType.FATIGUE) == 2, "record each prevented fatigue hit");
        p.Hero.IsImmune = false;
        p.Hero.Fatigue = int.MaxValue;
        Kill(g, Summon(p, id));
        Core2026Proof.Check(p.Hero.Fatigue == int.MaxValue && p.Hero.Damage == int.MaxValue && p.Hero.IsDead, "fatigue cannot wrap at the integer limit");
    });

    private static void ImmuneFatigue(Game g, string id)
    {
        var p = g.Player1;
        p.Hero.IsImmune = true;
        var source = Summon(p, id);
        source.AttackDamage = 10_000_000;
        var timer = Stopwatch.StartNew();
        Kill(g, source);
        timer.Stop();
        Core2026Proof.Check(p.Hero.Fatigue == 10_000_009 && p.Hero.Health == 1, "immune hero still advances fatigue on every draw attempt");
        Core2026Proof.Check(timer.Elapsed.TotalMilliseconds < 100, $"immune fatigue took {timer.Elapsed.TotalMilliseconds:F3} ms");
        Console.WriteLine($"PASS BE_859 immune Attack={source.AttackDamage} fatigue={p.Hero.Fatigue} death={timer.Elapsed.TotalMilliseconds:F3} ms");

        int attempts = 0;
        p.Hero.PreDamageTrigger += _ => attempts++;
        Kill(g, Summon(p, id));
        Core2026Proof.Check(attempts == 2 && p.Hero.Fatigue == 10_000_011, "pre-damage reactions still see each immune hit");
    }

    private static void InfinityTrade(Game g, string id, int remaining)
    {
        var attacker = g.Player1;
        var owner = g.Player2;
        Play(g, attacker, "END_012"); // Hand of Infinity
        var raider = (Minion)Play(g, attacker, "CORE_NEW1_018");
        End(g);
        var slyvern = (Minion)Play(g, owner, id);
        End(g);
        Play(g, attacker, "JAIL_326", raider); // Judgment copies the Raider's permanent Attack to both boards.
        Core2026Proof.Check(slyvern.AttackDamage == int.MaxValue, "Judgment grants infinite Attack to the opposing Slyvern");
        foreach (var card in owner.DeckZone.Skip(remaining).ToArray()) owner.SetasideZone.Add(owner.DeckZone.Remove(card));
        int hand = owner.HandZone.Count, hits = 0;
        // Fail on the first extra hit even if the billion-iteration loop returns.
        owner.Hero.TakeDamageTrigger += _ => Core2026Proof.Check(++hits <= 8, $"fatigue hit {hits} after lethal, state={g.State}");
        var attack = MinionAttackTask.Any(attacker, raider, slyvern);
        var timer = Stopwatch.StartNew();
        Core2026Proof.Check(g.Process(attack), "Raider trades into Slyvern");
        timer.Stop();
        Core2026Proof.Check(owner.DeckZone.IsEmpty && owner.HandZone.Count == hand + remaining, "draw the remaining cards before fatigue");
        Core2026Proof.Check(hits == 8 && owner.Hero.Fatigue == 8 && owner.Hero.Damage == 36, "first lethal fatigue is 1+...+8 at 30 Health");
        Core2026Proof.Check(g.State == State.COMPLETE && owner.PlayState == PlayState.LOST && attacker.PlayState == PlayState.WON, "Slyvern owner loses");
        Core2026Proof.Check(timer.Elapsed.TotalMilliseconds < 100, $"infinite Attack trade took {timer.Elapsed.TotalMilliseconds:F3} ms");
        Console.WriteLine($"PASS BE_859 Attack={slyvern.AttackDamage} deck={remaining} fatigue={hits} trade={timer.Elapsed.TotalMilliseconds:F3} ms");
    }
}
