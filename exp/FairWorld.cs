using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

// Fair world sampling for the opponent's hidden cards.
//
// World() used to fill the opponent's unknown hand and deck from the opponent's real deck list ("list"), which a real
// player never has. The fair priors sample a plausible 30-card list for the opponent's class instead, drop the cards
// already seen, and fill the unknown slots from what remains:
//   class: the shipping GoldenPilot reply prior (CardFrequencies: SoloStone's built-in decks of that class, plus every
//          class-legal Standard card at a tiny weight);
//   meta:  the imported deck pool of that class ("I know the meta decks, not which one I am facing");
//   pool:  the same pool through SoloStone's own Bayesian deck inference (DeckInference.Table, the GoldenPilot
//          "Inferred" reply prior): pool lists of the class reweighted by the opponent's public plays (default).
// The pilot's own deck is still sampled from its own list: you know your own cards.
internal static partial class TurnValueExperiment
{
    internal static string WorldPrior = "pool";
    // Starter loaners are excluded so the pool is exactly the imported decks; a small floor keeps off-list cards possible.
    internal static readonly BrainOptions PoolBrain = new BrainOptions(replyPrior: ReplyPrior.Inferred, inferenceFloor: .02,
        excludedDecks: LocalDecks.PlayerCoreStarterDecks.Select(deck => deck.Id));

    // Installs the imported decks as the public deck population for DeckInference (both the harness and GoldenPilot).
    internal static void InstallPool(IEnumerable<ImportedDeck> decks)
    {
        var population = decks.Select(deck => new PopulationDeck("lab:" + deck.Label, deck.Hero.Class,
            deck.Main.Select(card => card?.Id).Where(id => !string.IsNullOrEmpty(id)))).ToArray();
        NpcWorldHooks.Population = () => population;
    }

    // Cards the opponent has publicly played from its original deck (generated cards excluded): the inference evidence.
    internal static string[] PublicPlayed(Controller foe) =>
        foe.GraveyardZone.Cast<IPlayable>().Concat(foe.BoardZone.Cast<IPlayable>())
            .Concat(foe.Hero.Weapon == null ? Enumerable.Empty<IPlayable>() : new IPlayable[] { foe.Hero.Weapon })
            .Where(card => card[GameTag.CREATOR] == 0 && card.Card.Collectible && !string.IsNullOrEmpty(card.Card.Id))
            .Select(card => card.Card.Id)
            .OrderBy(id => id, StringComparer.Ordinal).ToArray();
    private static Dictionary<CardClass, (string Id, double Weight)[]> metaTables;
    private static readonly Dictionary<CardClass, (string Id, double Weight)[]> classTables = new();

    internal static void SetMetaPopulation(IEnumerable<ImportedDeck> decks)
    {
        metaTables = decks.GroupBy(deck => deck.Hero.Class).ToDictionary(group => group.Key, group =>
        {
            int count = group.Count();
            return group.SelectMany(deck => deck.Main.Where(card => !LocalDecks.IsFabledCompanion(card.Id)))
                .GroupBy(card => card.Id).OrderBy(card => card.Key, StringComparer.Ordinal)
                .Select(card => (card.Key, card.Count() / (double)count)).ToArray();
        });
    }

    private static (string Id, double Weight)[] PriorTable(CardClass heroClass, string prior)
    {
        if (prior == "meta" && metaTables != null && metaTables.TryGetValue(heroClass, out var meta)) return meta;
        lock (classTables)
        {
            if (!classTables.TryGetValue(heroClass, out var table))
                classTables[heroClass] = table = CardFrequencies.ForOrEmpty(heroClass).Select(f => (f.CardId, f.Weight)).ToArray();
            return table;
        }
    }

    // A 30-card list drawn from expected-copy weights: each card offers a first copy (weight min(w, 1)) and, unless
    // Legendary, a second (weight w - 1); 30 copies are drawn without replacement (Efraimidis-Spirakis keys).
    private static List<string> SampleList(IReadOnlyList<(string Id, double Weight)> table, Random random, int size = 30)
    {
        var keyed = new List<(double Key, string Id)>();
        foreach (var (id, weight) in table)
        {
            var card = TryCard(id);
            if (card == null || card.Type == CardType.INVALID) continue;
            bool legendary = card.Rarity == Rarity.LEGENDARY;
            double first = Math.Min(1, weight), second = legendary ? 0 : Math.Max(0, Math.Min(1, weight - 1));
            if (first > 0) keyed.Add((Math.Pow(random.NextDouble(), 1 / first), id));
            if (second > 0) keyed.Add((Math.Pow(random.NextDouble(), 1 / second), id));
        }
        return keyed.OrderByDescending(entry => entry.Key).Take(size).Select(entry => entry.Id).ToList();
    }

    private static void MaterializeFair(Game game, Controller actor, Random random, string prior = null)
    {
        prior ??= WorldPrior;
        var cls = actor.BaseClass;
        if (!IsPlayableClass(cls)) cls = actor.HeroClass;
        if (!IsPlayableClass(cls))
            cls = actor.DeckCards.Select(card => card.Class).FirstOrDefault(IsPlayableClass, CardClass.WARRIOR);
        var table = prior == "pool"
            ? DeckInference.Table(cls, PublicPlayed(actor), PoolBrain).Select(f => (f.CardId, f.Weight)).ToArray()
            : PriorTable(cls, prior);
        var pool = SampleList(table, random);
        if (pool.Count == 0) throw new InvalidOperationException($"No fair prior for {cls}.");
        var observed = actor.HandZone.Where(card => card is not Unknown).Concat(actor.BoardZone.Cast<IPlayable>())
            .Concat(actor.GraveyardZone).Concat(actor.SecretZone).Select(card => card.Card.Id);
        foreach (string card in observed) pool.Remove(card);
        var slots = actor.DeckZone.Where(card => card is Unknown).Concat(actor.HandZone.Where(card => card is Unknown)).ToArray();
        foreach (var slot in slots)
        {
            if (pool.Count == 0) pool = SampleList(table, random);
            int index = random.Next(pool.Count);
            string id = pool[index];
            pool.RemoveAt(index);
            ReplaceUnknown(null, game, actor, slot, id);
        }
    }
}
