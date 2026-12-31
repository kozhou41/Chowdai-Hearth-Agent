extern alias simulator;

using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using SabberStoneCore.Actions;
using SabberStoneCore.Auras;
using SabberStoneCore.Config;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Loader;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Model.Zones;
using SabberStoneCore.Tasks.PlayerTasks;
using SabberStoneCore.Tasks;
using SabberStoneCore.Tasks.SimpleTasks;

// Live ladder advisor backend (stdin/stdout JSON-lines daemon).
// Reconstructs an executable SabberStoneCore.Model.Game from a live Hearthstone Power.log snapshot,
// wraps it in FairBotState, and runs GoldenPilot + our trained card-aware Reranker (LightGBM or Card-Embedding MLP).
internal static partial class TurnValueExperiment
{
    internal sealed class LiveHeroDto
    {
        public int EntityId { get; set; }
        public int HeroPowerEntityId { get; set; }
        public string Class { get; set; } = "WARRIOR";
        public string CardId { get; set; }
        public int BaseHealth { get; set; } = 30;
        public int Damage { get; set; }
        public int Armor { get; set; }
        public int Attack { get; set; }
        public bool Frozen { get; set; }
        public bool CantAttack { get; set; }
        public bool Exhausted { get; set; }
        public int AttacksThisTurn { get; set; }
        public bool Immune { get; set; }
        public bool Windfury { get; set; }
        public int BaseMana { get; set; } = 1;
        public int UsedMana { get; set; }
        public int TempMana { get; set; }
        public int MaxMana { get; set; } = 10;
        public int OverloadOwed { get; set; }
        public int OverloadLocked { get; set; }
        public string HeroPowerId { get; set; }
        public int HeroPowerCost { get; set; } = 2;
        public bool HeroPowerExhausted { get; set; }
        public int Fatigue { get; set; }
        public int Corpses { get; set; }
        public int SpellsPlayedThisGame { get; set; }
        public LiveWeaponDto Weapon { get; set; }
    }

    internal sealed class LiveWeaponDto
    {
        public string CardId { get; set; }
        public int Attack { get; set; }
        public int Durability { get; set; }
        public int Damage { get; set; }
        public string StoredSpellCardId { get; set; }
    }

    internal sealed class LiveHandCardDto
    {
        public int EntityId { get; set; }
        public string CardId { get; set; }
        public string CardType { get; set; }
        public int Cost { get; set; }
        public int Attack { get; set; }
        public int Health { get; set; }
        public int ScriptData1 { get; set; }
        public int ScriptData2 { get; set; }
        public int ModularPart1 { get; set; }
        public int ModularPart2 { get; set; }
        public int AssembleFirstHalfDbfId { get; set; }
        public int AssembleSecondHalfDbfId { get; set; }
        public string AssembleSlot { get; set; }
        public string AssembleSide { get; set; }
        public bool PoweredUp { get; set; }
        public string DarkGiftCardId { get; set; }
        public string StoredSpellCardId { get; set; }
        public string[] CapturedCardIds { get; set; } = [];
        public bool Taunt { get; set; }
        public bool DivineShield { get; set; }
        public bool Rush { get; set; }
        public bool Charge { get; set; }
        public bool Lifesteal { get; set; }
        public bool Reborn { get; set; }
        public bool Windfury { get; set; }
        public bool Stealth { get; set; }
        public bool Poisonous { get; set; }
        public bool Elusive { get; set; }
        public bool CantPlay { get; set; }
        public string LockEnchantment { get; set; }
        public bool? Prepare { get; set; }
        public bool Preparing { get; set; }
        public bool Prepared { get; set; }
        public bool? Tradeable { get; set; }
        [JsonIgnore] internal bool ApplyDarkGiftStats { get; set; }

        internal LiveHandCardDto Copy() => (LiveHandCardDto)MemberwiseClone();
    }

    internal sealed class LiveBoardEntityDto
    {
        public int EntityId { get; set; }
        public string CardId { get; set; }
        public int Cost { get; set; }
        public int Attack { get; set; }
        public int Health { get; set; }
        public int Damage { get; set; }
        public bool Taunt { get; set; }
        public bool DivineShield { get; set; }
        public bool Frozen { get; set; }
        public bool CantAttack { get; set; }
        public bool Exhausted { get; set; }
        public int AttacksThisTurn { get; set; }
        public int NumTurnsInPlay { get; set; } = 1;
        public bool PlayedByOpponentLastTurn { get; set; }
        public bool? Spellburst { get; set; }
        public bool Stealth { get; set; }
        public bool Immune { get; set; }
        public bool Silenced { get; set; }
        public int Dormant { get; set; }
        public int DormantTurns { get; set; }
        public bool Reborn { get; set; }
        public bool Rush { get; set; }
        public bool Charge { get; set; }
        public bool Windfury { get; set; }
        public int SpellPower { get; set; }
        public bool Lifesteal { get; set; }
        public bool Poisonous { get; set; }
        public bool Elusive { get; set; }
        public bool IsLocation { get; set; }
        public int Cooldown { get; set; }
        public int ModularPart1 { get; set; }
        public int ModularPart2 { get; set; }
        public int AssembleFirstHalfDbfId { get; set; }
        public int AssembleSecondHalfDbfId { get; set; }
        public int ScriptData1 { get; set; }
        public int ScriptData2 { get; set; }
        public string[] Enchantments { get; set; } = [];
        public string[] UsedAbilities { get; set; } = [];
        public int OldGodActivationsThisTurn { get; set; }
    }

    internal sealed class LiveActiveEnchantmentDto
    {
        public int EntityId { get; set; }
        public string CardId { get; set; }
        public int ScriptData1 { get; set; }
        public int ScriptData2 { get; set; }
        public string[] PayloadCards { get; set; } = [];
    }

    internal sealed class LiveSecretDto
    {
        public int EntityId { get; set; }
        public string CardId { get; set; }
        public int QuestProgress { get; set; }
        public int QuestTotal { get; set; }
    }

    internal sealed class LiveMulliganCardDto
    {
        public int EntityId { get; set; }
        public string CardId { get; set; }
        public int Cost { get; set; }
    }

    internal sealed class LiveHistoryEventDto
    {
        public int Turn { get; set; }
        public int TurnStep { get; set; }
        public int EventType { get; set; }
        public bool IsOwn { get; set; }
        public string SourceCardId { get; set; }
        public string TargetCardId { get; set; }
        public int TargetSide { get; set; }
        public float[] Delta6 { get; set; }
    }

    internal sealed class RewindContextDto
    {
        public AdvisorRequest Before { get; set; }
        public int SourceEntityId { get; set; }
        public string SourceCardId { get; set; } = "";
        public int TargetEntityId { get; set; }
        public int Position { get; set; } = -1;
        public string ActionType { get; set; } = "PLAY_CARD";
    }

    internal sealed class AdvisorRequest
    {
        public string ChoiceLayout { get; set; } = "";
        public LiveHandCardDto AssembleTarget { get; set; }
        internal AdvisorRequest Copy() => (AdvisorRequest)MemberwiseClone();
        public RewindContextDto RewindContext { get; set; }
        public string Type { get; set; } = "advise"; // "advise" | "mulligan" | "choose" | "ping"
        public string DeckName { get; set; } = "防战";
        public string DeckCode { get; set; }
        // Mulligan fields
        public string OpponentClass { get; set; }
        public bool HasCoin { get; set; }
        public LiveMulliganCardDto[] Offered { get; set; } = [];
        // Discover / Choice fields
        public string ChoiceSource { get; set; }
        public int ChoiceSourceEntityId { get; set; }
        public string ChoiceType { get; set; } = "";
        public string ChoiceEffect { get; set; } = "";
        public LiveHandCardDto[] ChoiceOptions { get; set; } = [];
        // Advise fields
        public int Turn { get; set; } = 1;
        public int MatchId { get; set; }
        public int OwnCardsPlayedThisTurn { get; set; }
        public LiveHistoryEventDto[] HistoryEvents { get; set; }
        public bool PendingChoice { get; set; }
        public bool WeWentFirst { get; set; } = true;
        public bool? IsOwnTurn { get; set; }
        public bool OwnGainedArmorThisTurn { get; set; }
        public bool OwnDeckStartedWithCthun { get; set; }
        public string[] OwnCthunUsedAbilities { get; set; } = [];
        public string[] EnemyCthunUsedAbilities { get; set; } = [];
        public int OwnCthunDiscount { get; set; }
        public int EnemyCthunDiscount { get; set; }
        public int OwnHeraldProgress { get; set; }
        public int OwnHeraldProfile { get; set; }
        public int OwnImbue { get; set; }
        public int OwnCorpsesSpent { get; set; }
        public int OwnHeroPortal { get; set; }
        public int OwnDrSummons { get; set; }
        public int[] OwnSpellSchools { get; set; } = [];
        public int EnemyHeraldProgress { get; set; }
        public int EnemyHeraldProfile { get; set; }
        public int EnemyImbue { get; set; }
        public int EnemyCorpsesSpent { get; set; }
        public int EnemyHeroPortal { get; set; }
        public int EnemyDrSummons { get; set; }
        public int[] EnemySpellSchools { get; set; } = [];
        public string[] OwnPlayedCards { get; set; } = [];
        public string[] OwnPlayedRafaams { get; set; } = [];
        public string[] EnemyPlayedRafaams { get; set; } = [];
        public string[] OwnLastTurnPlayedCards { get; set; } = [];
        public string[] OpponentLastTurnOtherPlayedCards { get; set; } = [];
        public int OwnSeteshTurns { get; set; }
        public string OwnCoinReplacement { get; set; }
        public int OwnJadeGolem { get; set; }
        public string EnemyCoinReplacement { get; set; }
        public int EnemyJadeGolem { get; set; }
        public LiveHeroDto OwnHero { get; set; } = new();
        public LiveHeroDto EnemyHero { get; set; } = new();
        public LiveHandCardDto[] OwnHand { get; set; } = [];
        public LiveBoardEntityDto[] OwnBoard { get; set; } = [];
        public LiveBoardEntityDto[] EnemyBoard { get; set; } = [];
        public LiveActiveEnchantmentDto[] OwnActiveEnchantments { get; set; } = [];
        public LiveActiveEnchantmentDto[] EnemyActiveEnchantments { get; set; } = [];
        public LiveSecretDto[] OwnSecrets { get; set; } = [];
        public LiveSecretDto[] EnemyQuests { get; set; } = [];
        public int EnemySecretCount { get; set; }
        public string[] OwnDeckRemaining { get; set; }
        public string[] OwnStartingDeck { get; set; }
        public string[] OwnDeadMinions { get; set; } = [];
        public string[] EnemyDeadMinions { get; set; } = [];
        public int EnemyHandCount { get; set; }
        public int EnemyDeckCount { get; set; } = 20;
        public string[] OppPlayed { get; set; } = [];
        public double[] Temporal12 { get; set; }
        public bool Debug { get; set; }
    }

    private static readonly JsonSerializerOptions AdvisorJsonOpts = new() { PropertyNameCaseInsensitive = true };

    private static Card TryCard(string cardId)
    {
        if (string.IsNullOrEmpty(cardId)) return null;
        try { return Cards.FromId(cardId); }
        catch (KeyNotFoundException) { return null; }
        catch (ArgumentException) { return null; }
    }

    private static int CthunSourceId(Game game, Dictionary<int, int> liveIds, string cardId, int liveId)
    {
        if (liveId > 0) return liveIds?.FirstOrDefault(pair => pair.Value == liveId).Key ?? 0;
        if (cardId is not ("BE_014" or "BE_204" or "BE_013")) return 0;
        return game.Player1.BoardZone.Where(m => m.Card.Id == cardId)
            .OrderByDescending(m => m[GameTag.NUM_TURNS_IN_PLAY] == 0)
            .ThenByDescending(m => m.Id).FirstOrDefault()?.Id ?? 0;
    }

    private static bool SimulateCthunChoice(Game game, string cardId, int sourceId, string ability, IPlayable target)
    {
        IEntity source = null;
        if (sourceId > 0 && game.IdEntityDic.TryGetValue(sourceId, out var resolved)) source = resolved;
        else if (cardId == "BE_726" && TryCard(cardId) is { } ritual)
            source = Entity.FromCard(game.Player1, ritual, zone: game.Player1.GraveyardZone);
        bool onBoard = source is Minion m && m.Card.Id == "BE_013" && m.Zone == game.Player1.BoardZone;
        int multiplier = onBoard && CthunRules.Progress(game.Player1) == 15 ? 4 : 1;
        return CthunRules.TrySimulateLiveAbility(game, game.Player1, ability, target, multiplier, source, onBoard);
    }

    internal static bool TrySimulateTargetChoice(Game game, Dictionary<int, int> liveIds,
        int targetLiveEntityId, string choiceSource, string choiceEffect, int choiceSourceEntityId = 0) =>
        TrySimulateTargetChoice(game, liveIds, targetLiveEntityId, choiceSource, choiceEffect, choiceSourceEntityId, out _, out _);

    private static bool TrySimulateTargetChoice(Game game, Dictionary<int, int> liveIds,
        int targetLiveEntityId, string choiceSource, string choiceEffect, int choiceSourceEntityId,
        out bool usedFallback, out Exception simulationError)
    {
        usedFallback = false;
        simulationError = null;
        if (game == null) return false;
        int targetSimId = 0;
        if (liveIds != null)
            foreach (var pair in liveIds)
                if (pair.Value == targetLiveEntityId) { targetSimId = pair.Key; break; }
        if (targetSimId == 0)
        {
            if (game.Player1.Hero.Id == targetLiveEntityId)
                targetSimId = game.Player1.Hero.Id;
            else if (game.Player2.Hero.Id == targetLiveEntityId)
                targetSimId = game.Player2.Hero.Id;
        }
        if (targetSimId == 0) return false;
        if (!game.IdEntityDic.TryGetValue(targetSimId, out var targetEntity) || targetEntity is not Character target) return false;

        bool cthun = choiceEffect is "BE_013t3" or "BE_013t6" ||
            string.IsNullOrEmpty(choiceEffect) && choiceSource is "BE_204" or "BE_014" or "BE_EVENT_106" or "BE_013" or "BE_771" or "BE_726";
        if (cthun)
        {
            try
            {
                int sourceId = CthunSourceId(game, liveIds, choiceSource, choiceSourceEntityId);
                return SimulateCthunChoice(game, choiceSource, sourceId, "BE_013t3", target);
            }
            catch (Exception error) when (error is not OutOfMemoryException) { simulationError = error; return false; }
        }

        var effectCard = TryCard(choiceEffect);
        if (effectCard is { Implemented: true, Power.PowerTask: not null })
        {
            try
            {
                var source = Entity.FromCard(game.Player1, effectCard, zone: game.Player1.GraveyardZone);
                effectCard.Power.PowerTask.Process(game, game.Player1, source, target, new TaskStack());
                game.ProcessTasks();
                game.DeathProcessingAndAuraUpdate();
                return true;
            }
            catch (Exception error) when (error is not OutOfMemoryException) { simulationError = error; }
        }

        // Unknown target payloads retain a deterministic, board-safe approximation.
        usedFallback = true;
        try
        {
            if (target.Controller == game.Player1)
            {
                target[GameTag.ATK] = target.AttackDamage + 2;
                target[GameTag.HEALTH] = target.Health + 2;
            }
            else
                Generic.DamageCharFunc.Invoke(game.Player1.Hero, target, 3, true);
            game.DeathProcessingAndAuraUpdate();
            return true;
        }
        catch (Exception error) when (error is not OutOfMemoryException) { simulationError = error; return false; }
    }

    private static bool IsOldGod(Card card) => card?.Implemented == true && card[(GameTag)4754] != 0;

    private static Card ResolveHeroCard(string cardId, Card baseHero)
    {
        var c = TryCard(cardId);
        return c is { Type: CardType.HERO, Implemented: true } ? c : baseHero;
    }

    private static bool IsPlayableClass(CardClass cls) =>
        cls is >= CardClass.DEATHKNIGHT and <= CardClass.WARRIOR or CardClass.DEMONHUNTER;

    private static CardClass ParseCardClass(string name, string heroId = null)
    {
        if (Enum.TryParse<CardClass>(name, true, out var cls) && IsPlayableClass(cls)) return cls;
        if (TryCard(heroId) is { Type: CardType.HERO } hero && IsPlayableClass(hero.Class)) return hero.Class;
        return CardClass.WARRIOR;
    }

    private static Game BuildLiveSnapshot(AdvisorRequest req, ExperimentMeta meta, List<string> warnings,
        out Dictionary<int, string> entityLabels, Dictionary<int, int> liveIds = null, bool ownTurn = true)
    {
        entityLabels = new Dictionary<int, string>();
        liveIds ??= new Dictionary<int, int>();
        var ownCls = ParseCardClass(req.OwnHero.Class, req.OwnHero.CardId);
        var enemyCls = ParseCardClass(req.EnemyHero.Class, req.EnemyHero.CardId);
        var ownHeroCard = Cards.HeroCard(ownCls);
        var enemyHeroCard = Cards.HeroCard(enemyCls);
        var dummyCard = TryCard("CS2_182") ?? TryCard("GAME_005");

        var config = new GameConfig
        {
            Player1Name = "You", Player2Name = "Opponent",
            Player1HeroClass = ownCls, Player2HeroClass = enemyCls,
            Player1HeroCard = ownHeroCard, Player2HeroCard = enemyHeroCard,
            // Give enough dummy cards so StartGame + MainReady complete without fatigue.
            Player1Deck = Enumerable.Repeat(dummyCard, 10).ToList(),
            Player2Deck = Enumerable.Repeat(dummyCard, 10).ToList(),
            FormatType = FormatType.FT_STANDARD, PoolFormat = GenerationFormat.Standard,
            EnableCorpses = true, StartPlayer = 1, Shuffle = false,
            RandomSeed = Math.Max(1, req.Turn * 97 + req.OwnHand.Length * 13),
            SkipMulligan = false, History = true, Logging = false
        };
        ExperimentMeta.UseManifest(config, meta.Manifest);
        var game = new Game(config);
        game.StartGame();
        game.Process(ChooseTask.Mulligan(game.Player1, new List<int>()));
        game.Process(ChooseTask.Mulligan(game.Player2, new List<int>()));

        var p1 = game.Player1;
        var p2 = game.Player2;
        // Game captures BaseClass at construction. Restore replacements only after startup.
        RestoreLiveHero(p1, ResolveHeroCard(req.OwnHero.CardId, ownHeroCard));
        RestoreLiveHero(p2, ResolveHeroCard(req.EnemyHero.CardId, enemyHeroCard));

        static void RestoreLiveHero(Controller player, Card liveHero)
        {
            if (player.Hero.Card.Id != liveHero.Id) player.AddHeroAndPower(liveHero);
            if (player.HeroClass is CardClass.INVALID or CardClass.NEUTRAL)
                player.Hero[GameTag.CLASS] = (int)player.BaseClass;
        }

        var startingDeck = DeckCodeText.TryDecode(DeckCodeText.FindCode(req.DeckCode ?? "", out _));
        bool startedWithCthun = req.OwnDeckStartedWithCthun ||
            startingDeck?.Cards.Any(card => card.dbId == 132339) == true ||
            req.OwnDeckRemaining?.Contains("BE_013") == true ||
            req.OwnHand.Any(card => card.CardId == "BE_013") ||
            req.OwnBoard.Any(card => card.CardId == "BE_013") ||
            req.OwnPlayedCards?.Contains("BE_013") == true ||
            req.OwnLastTurnPlayedCards?.Contains("BE_013") == true ||
            req.OwnDeadMinions?.Contains("BE_013") == true;
        CthunRules.SetLiveStartingDeckCthun(p1, startedWithCthun);
        // GameConfig uses dummy cards for startup. Rune battlecries need the original list,
        // including cards no longer in the deck. Without a deck code use known printed cards.
        p1.DeckCards = new List<Card>();
        if (req.OwnStartingDeck is { Length: > 0 })
        {
            foreach (var id in req.OwnStartingDeck)
                if (TryCard(id) is Card printed) p1.DeckCards.Add(printed);
        }
        else if (startingDeck != null && startingDeck.Cards.Sum(entry => (long)entry.qty) <= 60)
        {
            foreach (var (dbId, qty) in startingDeck.Cards)
                if (Cards.FromAssetId(dbId) is Card printed)
                    p1.DeckCards.AddRange(Enumerable.Repeat(printed, qty));
        }
        else
        {
            foreach (var id in (req.OwnDeckRemaining ?? []).Concat(req.OwnHand.Select(h => h.CardId))
                .Concat(req.OwnBoard.Select(m => m.CardId)).Concat(req.OwnPlayedCards ?? [])
                .Concat(req.OwnDeadMinions ?? []))
                if (TryCard(id) is Card printed) p1.DeckCards.Add(printed);
        }

        // Clear any initial entities in zones
        foreach (var ctrl in new[] { p1, p2 })
        {
            foreach (var e in ctrl.HandZone.ToArray()) ctrl.HandZone.Remove(e);
            foreach (var e in ctrl.BoardZone.ToArray()) ctrl.BoardZone.Remove(e);
            foreach (var e in ctrl.DeckZone.ToArray()) ctrl.DeckZone.Remove(e);
            foreach (var e in ctrl.SecretZone.ToArray()) ctrl.SecretZone.Remove(e);
            foreach (var e in ctrl.GraveyardZone.ToArray()) ctrl.GraveyardZone.Remove(e);
        }

        // Apply hero state BEFORE advancing game.Turn so pre-existing armor from prior turns
        // is NOT recorded as an ArmorGainedFact on ThisTurn (which would falsely activate BE_559!).
        game.Turn = Math.Max(0, req.Turn - 1);
        game.FirstPlayer = req.WeWentFirst ? p1 : p2;
        game.CurrentPlayer = p1;
        game.Step = Step.MAIN_ACTION;
        game.NextStep = Step.MAIN_ACTION;

        ApplyHeroState(p1, req.OwnHero, true, warnings, entityLabels);
        ApplyHeroState(p2, req.EnemyHero, false, warnings, entityLabels);
        liveIds[p1.Hero.Id] = req.OwnHero.EntityId;
        liveIds[p2.Hero.Id] = req.EnemyHero.EntityId;
        liveIds[p1.Hero.HeroPower.Id] = req.OwnHero.HeroPowerEntityId;
        liveIds[p2.Hero.HeroPower.Id] = req.EnemyHero.HeroPowerEntityId;

        AttachLivePlayerEnchantments(game, p1, req.OwnActiveEnchantments, liveIds, entityLabels, warnings, "BE_EVENT_108e");

        // Now advance to the real current turn!
        game.Turn = Math.Max(1, req.Turn);
        game.BeginLiveSnapshotHistory();

        // Boards first so board auras (e.g., BE_729 spells cost +1) are active before syncing hand costs!
        var boardPairs = new List<(Minion Minion, LiveBoardEntityDto Live)>();
        PopulateBoard(game, p1, req.OwnBoard, true, warnings, entityLabels, liveIds, boardPairs);
        PopulateBoard(game, p2, req.EnemyBoard, false, warnings, entityLabels, liveIds, boardPairs);

        // Own Hand (create at printed cost first, let live board auras apply, then adjust only permanent delta)
        var handPairs = new List<(IPlayable Ent, int LiveCost, LiveHandCardDto Live)>(req.OwnHand.Length);
        foreach (var hc in req.OwnHand)
        {
            if (!CanAddLiveCard(p1.HandZone, warnings, "Own hand")) break;
            bool isMinionFallback = string.Equals(hc.CardType, "MINION", StringComparison.OrdinalIgnoreCase);
            var card = SafeLookupCard(hc.CardId, fallbackMinion: isMinionFallback, warnings, "己方手牌");
            card = TryComposeModularLocation(card, hc.ModularPart1, hc.ModularPart2);
            var composed = RestoreLiveAssembledCard(card, hc.AssembleFirstHalfDbfId, hc.AssembleSecondHalfDbfId, warnings);
            bool assembled = composed != card;
            card = composed;
            // TradeCardTask reads the card definition. Keep this override local to the live entity.
            if (hc.Tradeable is bool tradeable && tradeable != (card[GameTag.TRADEABLE] == 1))
            {
                card = card.Clone();
                card.Tags[GameTag.TRADEABLE] = tradeable ? 1 : 0;
            }
            var tags = new Dictionary<GameTag, int>
            {
                [GameTag.ZONE] = (int)Zone.HAND
            };
            if (card.Type == CardType.MINION && hc.Health > 0 && string.IsNullOrEmpty(hc.DarkGiftCardId))
            {
                tags[GameTag.ATK] = Math.Max(0, hc.Attack);
                tags[GameTag.HEALTH] = Math.Max(1, hc.Health);
            }
            else if (card.Type == CardType.WEAPON && hc.Health > 0)
            {
                tags[GameTag.ATK] = Math.Max(0, hc.Attack);
                tags[GameTag.DURABILITY] = Math.Max(1, hc.Health);
            }
            if (hc.ScriptData1 != 0 && hc.CardId != "MEND_046t")
                tags[GameTag.TAG_SCRIPT_DATA_NUM_1] = hc.ScriptData1;
            if (hc.ScriptData2 != 0) tags[GameTag.TAG_SCRIPT_DATA_NUM_2] = hc.ScriptData2;
            if (hc.PoweredUp && card.Id == "BE_EVENT_104") tags[(GameTag)31164] = 1;
            var ent = Entity.FromCard(p1, card, tags);
            ApplyFallbackAssembleTags(ent, card, hc.AssembleFirstHalfDbfId, hc.AssembleSecondHalfDbfId);
            RestoreLiveHandMember(p1.HandZone, ent);
            if (assembled && ent is Minion hm && hc.Health > 0 && string.IsNullOrEmpty(hc.DarkGiftCardId))
            {
                hm.AttackDamage = Math.Max(0, hc.Attack);
                hm.BaseHealth = Math.Max(1, hc.Health);
            }
            if (ent is Weapon hw && hc.Health > 0)
            {
                hw.AttackDamage = Math.Max(0, hc.Attack);
                hw[GameTag.DURABILITY] = Math.Max(1, hc.Health);
            }
            if ((hc.CardId == "BE_055t" || hc.CardId == "MEND_046t") && !string.IsNullOrEmpty(hc.StoredSpellCardId))
            {
                var sp = TryCard(hc.StoredSpellCardId);
                if (sp != null && sp.Implemented)
                {
                    int payloadKey = hc.CardId == "MEND_046t" ? 1 : PayloadRules.WeaponSpell;
                    var carved = PayloadRules.StoreCard(ent, payloadKey, sp,
                        PayloadPolicy.Copy | PayloadPolicy.Silence | PayloadPolicy.ShowOwner);
                    if (hc.CardId == "MEND_046t") ent[GameTag.TAG_SCRIPT_DATA_NUM_1] = carved.Id;
                    ent.Card.UpdateHistoryDisplays(ent);
                }
            }
            if (hc.CardId == "CAP_805t" && hc.CapturedCardIds is { Length: > 0 })
            {
                var captureEnchant = TryCard("CAP_805e");
                if (captureEnchant != null)
                {
                    foreach (var rawCapturedId in hc.CapturedCardIds)
                    {
                        var capturedId = rawCapturedId?.Trim();
                        if (string.IsNullOrEmpty(capturedId)) continue;
                        var captured = SafeLookupCard(capturedId, fallbackMinion: true, warnings, "灵质捕获随从");
                        Enchantment.GetInstance(p1, ent, ent, captureEnchant).CapturedCard = captured;
                    }
                }
            }

            int liveCost = Math.Max(0, hc.Cost);
            if (!string.IsNullOrEmpty(hc.DarkGiftCardId))
            {
                var gift = DarkGifts.Registry.FirstOrDefault(g =>
                    string.Equals(g.SpellId, hc.DarkGiftCardId, StringComparison.OrdinalIgnoreCase));
                if (gift != null)
                {
                    if (hc.ApplyDarkGiftStats && ent is Minion mPre && hc.Health > 0)
                    {
                        mPre.AttackDamage = Math.Max(0, hc.Attack);
                        mPre.BaseHealth = Math.Max(1, hc.Health);
                    }
                    var giftSpell = Entity.FromCard(p1, Cards.FromId(gift.SpellId),
                        new Dictionary<GameTag, int> { [GameTag.CREATOR] = p1.Hero.Id }, p1.SetasideZone);
                    Generic.AddEnchantmentBlock(game, Cards.FromId(gift.EnchantmentId), giftSpell, ent);
                    if (hc.ApplyDarkGiftStats)
                    {
                        liveCost = Math.Max(0, ent.Cost);
                    }
                    else if (ent is Minion mPost && hc.Health > 0)
                    {
                        // OwnHand already includes Dark Gift stat/cost buffs from Power.log; restore exact live stats.
                        mPost.AttackDamage = Math.Max(0, hc.Attack);
                        mPost.BaseHealth = Math.Max(1, hc.Health);
                    }
                }
            }

            if (hc.Taunt) ent[GameTag.TAUNT] = 1;
            if (hc.DivineShield) ent[GameTag.DIVINE_SHIELD] = 1;
            if (hc.Rush) ent[GameTag.RUSH] = 1;
            if (hc.Charge) ent[GameTag.CHARGE] = 1;
            if (hc.Lifesteal) ent[GameTag.LIFESTEAL] = 1;
            if (hc.Reborn) ent[GameTag.REBORN] = 1;
            if (hc.Windfury) ent[GameTag.WINDFURY] = 1;
            if (hc.Stealth) ent[GameTag.STEALTH] = 1;
            if (hc.Poisonous) ent[GameTag.POISONOUS] = 1;
            if (hc.Elusive)
            {
                ent[GameTag.CANT_BE_TARGETED_BY_SPELLS] = 1;
                ent[GameTag.CANT_BE_TARGETED_BY_HERO_POWERS] = 1;
            }

            bool wasCoinSkin = hc.CardId != null && hc.CardId.Contains("_COIN", StringComparison.OrdinalIgnoreCase);
            entityLabels[ent.Id] = wasCoinSkin ? card.Id : (hc.CardId ?? card.Id);
            if (liveIds != null) liveIds[ent.Id] = hc.EntityId;
            handPairs.Add((ent, liveCost, hc));
        }

        AttachLivePlayerEnchantments(game, p1, req.OwnActiveEnchantments, liveIds, entityLabels, warnings);
        AttachLivePlayerEnchantments(game, p2, req.EnemyActiveEnchantments, liveIds, entityLabels, warnings);

        // Enemy Hand placeholders (masked by FairBotState anyway)
        for (int i = 0; i < req.EnemyHandCount; i++)
        {
            if (!CanAddLiveCard(p2.HandZone, warnings, "Enemy hand")) break;
            var ent = Entity.FromCard(p2, dummyCard, new Dictionary<GameTag, int> { [GameTag.ZONE] = (int)Zone.HAND });
            RestoreLiveHandMember(p2.HandZone, ent);
        }

        // Secrets / Quests / Auras
        foreach (var sec in req.OwnSecrets)
            AddLiveSecret(p1, sec, warnings, entityLabels, "己方奥秘/任务", "Own secrets");
        foreach (var q in req.EnemyQuests)
            AddLiveSecret(p2, q, warnings, entityLabels, "敌方任务/光环", "Enemy quests");
        // Enemy hidden secrets (only count matters; FairBotState strips secret identities anyway)
        var genericSecret = TryCard("CORE_EX1_287") ?? TryCard("EX1_287") ?? TryCard("GAME_005");
        for (int i = 0; i < req.EnemySecretCount; i++)
        {
            if (!CanAddLiveCard(p2.SecretZone, warnings, "Enemy hidden secrets")) break;
            Entity.FromCard(p2, genericSecret, new Dictionary<GameTag, int> { [GameTag.ZONE] = (int)Zone.SECRET }, p2.SecretZone);
        }

        // Own remaining deck (exact known cards!)
        foreach (var rawId in req.OwnDeckRemaining ?? Array.Empty<string>())
        {
            var cid = rawId?.Trim();
            if (string.IsNullOrEmpty(cid)) continue;
            if (!CanAddLiveCard(p1.DeckZone, warnings, "Own deck")) break;
            var c = TryCard(cid);
            if (c == null || !c.Implemented) c = dummyCard;
            Entity.FromCard(p1, c, new Dictionary<GameTag, int> { [GameTag.ZONE] = (int)Zone.DECK }, p1.DeckZone);
        }
        // Enemy remaining deck placeholders
        for (int i = 0; i < req.EnemyDeckCount; i++)
        {
            if (!CanAddLiveCard(p2.DeckZone, warnings, "Enemy deck")) break;
            Entity.FromCard(p2, dummyCard, new Dictionary<GameTag, int> { [GameTag.ZONE] = (int)Zone.DECK }, p2.DeckZone);
        }

        var opponentLastTurnPlayedMinions = boardPairs.Where(pair => pair.Live.PlayedByOpponentLastTurn)
            .Select(pair => pair.Minion).ToArray();
        var earlierOwnOldGod = req.OwnPlayedCards?.Select(TryCard).FirstOrDefault(IsOldGod);
        if (earlierOwnOldGod != null && req.OwnLastTurnPlayedCards?.Select(TryCard).Any(IsOldGod) == true)
            earlierOwnOldGod = null;
        game.SyncLiveTurnHistory(req.OwnGainedArmorThisTurn, opponentLastTurnPlayedMinions,
            req.OwnLastTurnPlayedCards, req.OpponentLastTurnOtherPlayedCards, earlierOwnOldGod);
        var ownRafaams = new List<string>(req.OwnPlayedRafaams ?? []);
        ownRafaams.AddRange(req.OwnPlayedCards ?? []);
        var enemyRafaams = new List<string>(req.EnemyPlayedRafaams ?? []);
        foreach (var ev in req.HistoryEvents ?? [])
            if (ev?.EventType == 1)
                (ev.IsOwn ? ownRafaams : enemyRafaams).Add(ev.SourceCardId);
        game.SyncLivePlayedRafaams(p1, ownRafaams);
        game.SyncLivePlayedRafaams(p2, enemyRafaams);

        var handManaSpent = handPairs
            .Select(pair => (pair.Ent, pair.Live, Threshold: pair.Ent.Card.Id switch
            {
                "CATA_131" => 4,
                "CATA_140" => 25,
                "CATA_132" => 8,
                _ => 0
            }))
            .Where(pair => pair.Threshold > 0)
            .Select(pair => (pair.Ent, ManaSpent: pair.Live.PoweredUp || pair.Live.ScriptData2 > 0
                ? pair.Threshold
                : Math.Clamp(pair.Threshold - (pair.Live.ScriptData1 > 0 ? pair.Live.ScriptData1 : pair.Threshold),
                    0, pair.Threshold)))
            .ToArray();
        game.SyncLiveHandManaSpent(handManaSpent);
        p1.NumCardsPlayedThisTurn = Math.Max(0, req.OwnCardsPlayedThisTurn);
        if (req.OwnSeteshTurns > 0) game.SyncLiveSeteshCountdown(req.OwnSeteshTurns);
        if (req.OwnDeadMinions != null && req.OwnDeadMinions.Length > 0)
            game.SyncLiveOwnDeadMinions(req.OwnDeadMinions);
        CthunRules.SyncLiveProgress(p1, req.OwnCthunUsedAbilities, req.OwnCthunDiscount);
        CthunRules.SyncLiveProgress(p2, req.EnemyCthunUsedAbilities, req.EnemyCthunDiscount);
        game.SyncLiveGlobalProgress(p1, req.OwnHeraldProgress, req.OwnHeraldProfile, req.OwnImbue,
            req.OwnCorpsesSpent, req.OwnHeroPortal, req.OwnHero?.SpellsPlayedThisGame ?? 0,
            req.OwnSpellSchools, req.OwnDrSummons, null);
        game.SyncLiveGlobalProgress(p2, req.EnemyHeraldProgress, req.EnemyHeraldProfile, req.EnemyImbue,
            req.EnemyCorpsesSpent, req.EnemyHeroPortal, req.EnemyHero?.SpellsPlayedThisGame ?? 0,
            req.EnemySpellSchools, req.EnemyDrSummons, req.EnemyDeadMinions);

        // 2) Run AuraUpdate so board cost auras (e.g. BE_729) take effect, then apply ONLY permanent hand cost deltas.
        game.AuraUpdate();
        foreach (var (minion, live) in boardPairs)
            RestoreLiveMinion(game, minion, live);
        foreach (var (ent, liveCost, _) in handPairs)
            game.SyncLiveHandCost(ent, liveCost);
        if (!ownTurn) game.CurrentPlayer = p2;
        game.DeathProcessingAndAuraUpdate();
        RestoreLiveHeroAttack(game, p1, req.OwnHero);
        RestoreLiveHeroAttack(game, p2, req.EnemyHero);
        foreach (var (minion, live) in boardPairs)
            if (minion.Zone == minion.Controller.BoardZone)
            {
                RestoreLiveMinion(game, minion, live);
                if (live.Silenced && live.Dormant <= 0 && !minion.IsDormant)
                {
                    // The SILENCED tag alone leaves deathrattles, triggers and auras active. Silence for real,
                    // then restore the live stats and keywords, which may have been gained after the silence.
                    try { minion.Silence(); }
                    catch (Exception ex) when (ex is not OutOfMemoryException)
                    { warnings.Add($"Could not silence {live.CardId}: {ex.Message}"); }
                    RestoreLiveMinion(game, minion, live);
                }
                SyncLiveDormantMinion(game, minion, live, warnings);
            }
        foreach (var (ent, _, live) in handPairs)
            if (ent.Zone == p1.HandZone)
                RestoreLiveHandActions(game, ent, live, p2.Hero);

        // The supplied hand is already resolved. Restore replacement for future coin creation.
        ApplyPlayerAura(p1, req.OwnCoinReplacement, req.OwnJadeGolem);
        ApplyPlayerAura(p2, req.EnemyCoinReplacement, req.EnemyJadeGolem);
        return game;
    }

    private static void RestoreLiveHandActions(Game game, IPlayable ent, LiveHandCardDto live, Hero opposingHero)
    {
        if (live.Preparing)
        {
            // The live cost already includes the discount. Attach only the temporary play lock.
            Enchantment.GetInstance(ent.Controller, ent, ent, Cards.FromId("JAIL_907e02"), game.Turn);
            ent[GameTag.PREPARING] = 1;
        }
        if (live.Preparing || live.Prepared)
        {
            ent[GameTag.PREPARED] = 1;
            ent[GameTag.PREPARE] = 0;
        }
        else if (live.Prepare == true)
        {
            PrepareRules.Grant(ent);
        }
        else if (live.Prepare == false || live.CantPlay)
        {
            ent[GameTag.PREPARE] = 0;
        }

        if (live.CantPlay && !live.Preparing)
        {
            string lockId = TryCard(live.LockEnchantment) is { Type: CardType.ENCHANTMENT, Implemented: true } actor
                ? actor.Id : "EDR_526e";
            int ownerEnds = lockId switch { "JAIL_987e" => 0, "EDR_234e2" => 2, _ => 1 };
            PlayLockRules.LockHand(ent, opposingHero, lockId, ownerEnds);
        }
    }

    private static void RestoreLiveHandMember(HandZone hand, IPlayable entity)
    {
        // Snapshot members have already entered hand. Restore positioning and passive effects only.
        hand.MoveTo(entity);
        entity.ZonePosition = hand.Count - 1;
        for (int i = hand.Auras.Count - 1; i >= 0; i--)
            hand.Auras[i].EntityAdded(entity);

        if (entity.Power?.Aura is AdaptiveCostEffect adaptive)
            adaptive.Activate((Playable)entity);
        else if (entity.Power?.Aura is HandAdjacencyCostAura adjacency && entity.OngoingEffect is not HandAdjacencyCostAura)
            adjacency.Activate(entity);
        entity.Power?.Trigger?.Activate(entity, TriggerActivation.HAND);
    }

    private static bool CanAddLiveCard(IZone zone, List<string> warnings, string label)
    {
        if (zone == null || zone.IsFull || zone.FreeSpace <= 0)
        {
            string warning = zone == null
                ? $"{label} is unavailable. Snapshot entry skipped."
                : $"{label} is full. Snapshot entry skipped.";
            if (warnings == null) Console.Error.WriteLine(warning);
            else warnings.Add(warning);
            return false;
        }
        return true;
    }

    private static void AddLiveSecret(Controller player, LiveSecretDto live, List<string> warnings,
        Dictionary<int, string> entityLabels, string lookupLabel, string zoneLabel)
    {
        var card = SafeLookupCard(live.CardId, fallbackMinion: false, warnings, lookupLabel);
        if (card.Type != CardType.SPELL)
        {
            warnings.Add($"{zoneLabel} cannot contain {card.Id}. Snapshot entry skipped.");
            return;
        }
        if (card.IsQuest && !QuestRules.CanInstall(player, card))
        {
            warnings.Add($"{zoneLabel} cannot fit {card.Id} in the current quest and secret slots. Snapshot entry skipped.");
            return;
        }
        if (card.IsSecret && !CanAddLiveCard(player.SecretZone, warnings, zoneLabel)) return;

        bool isModernQuest = card.IsQuest && QuestDefinition.TryGet(card.AssetId, out _);
        var tags = new Dictionary<GameTag, int> { [GameTag.ZONE] = (int)Zone.SECRET };
        if (!isModernQuest && live.QuestTotal > 0)
        {
            tags[GameTag.QUEST_PROGRESS] = live.QuestProgress;
            tags[GameTag.QUEST_PROGRESS_TOTAL] = live.QuestTotal;
        }
        var ent = (Spell)Entity.FromCard(player, card, tags);
        if (isModernQuest)
        {
            if (!QuestRules.Install(ent))
            {
                warnings.Add($"{zoneLabel} could not install {card.Id}. Snapshot entry skipped.");
                return;
            }
            ent.QuestProgress = Math.Max(0, live.QuestProgress);
            if (live.QuestTotal > 0) ent[GameTag.QUEST_PROGRESS_TOTAL] = live.QuestTotal;
        }
        else
        {
            // Auras, objectives and sigils are stored separately from the five shared slots.
            if (!card.IsQuest && !card.IsSecret && !ent.IsAura &&
                !ObjectiveRules.IsObjective(ent) && !SigilRules.IsSigil(ent) &&
                !CanAddLiveCard(player.SecretZone, warnings, zoneLabel)) return;
            player.SecretZone.Add(ent);
        }
        entityLabels[ent.Id] = live.CardId ?? card.Id;
    }

    private static void ApplyPlayerAura(Controller player, string coinReplacement, int jadeGolem)
    {
        var coinId = coinReplacement?.Trim();
        int dbfId = int.TryParse(coinId, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsed)
            ? parsed : (TryCard(coinId)?.AssetId ?? 0);
        if (dbfId > 0) player[PayloadRules.CoinReplacement] = dbfId;
        if (jadeGolem > 0) player.JadeGolem = jadeGolem;
    }

    private static Card SafeLookupCard(string cardId, bool fallbackMinion, List<string> warnings, string zoneLabel)
    {
        if (!string.IsNullOrEmpty(cardId))
        {
            const string jadePrefix = "JAIL_504tt";
            const string recruitId = "CS2_101t";
            if (cardId is "CATA_550t2" or "CATA_550t3" or "CATA_550t4") cardId = "CATA_550t";
            var normalized = cardId.Contains("_COIN", StringComparison.OrdinalIgnoreCase) ? "GAME_005" : cardId;
            if (cardId.Length == jadePrefix.Length + 2 && cardId.StartsWith(jadePrefix, StringComparison.OrdinalIgnoreCase))
            {
                var suffix = cardId.AsSpan(jadePrefix.Length);
                if (suffix.IndexOfAnyExceptInRange('0', '9') < 0 &&
                    int.TryParse(suffix, NumberStyles.None, CultureInfo.InvariantCulture, out int size) && size is >= 1 and <= 30)
                    normalized = "CFM_712_t" + cardId[jadePrefix.Length..];
            }
            else if (cardId.Length > recruitId.Length && cardId.StartsWith(recruitId, StringComparison.OrdinalIgnoreCase) &&
                cardId.AsSpan(recruitId.Length).IndexOfAnyExceptInRange('0', '9') < 0 &&
                TryCard(recruitId) is { Implemented: true } recruit)
                return recruit;

            var c = TryCard(normalized);
            if (c != null && c.Implemented) return c;
            warnings.Add($"{zoneLabel} {cardId} 未在 37.2.2 引擎实现，已按白板属性近似");
        }
        return fallbackMinion ? TryCard("CS2_182") : TryCard("GAME_005");
    }

    private static void ApplyHeroState(Controller ctrl, LiveHeroDto dto, bool isOwn,
        List<string> warnings, Dictionary<int, string> entityLabels)
    {
        if (dto.MaxMana > 10) ctrl[GameTag.MAXRESOURCES] = dto.MaxMana;
        ctrl.BaseMana = Math.Clamp(dto.BaseMana, 0, Math.Max(10, dto.MaxMana));
        // The client's RESOURCES_USED already includes the crystals locked by overload, while
        // Controller.RemainingMana subtracts OverloadLocked separately.
        ctrl.UsedMana = Math.Clamp(dto.UsedMana - Math.Max(0, dto.OverloadLocked), 0, 30);
        ctrl.TemporaryMana = Math.Clamp(dto.TempMana, 0, 20);
        ctrl.OverloadOwed = Math.Max(0, dto.OverloadOwed);
        ctrl.OverloadLocked = Math.Max(0, dto.OverloadLocked);
        ctrl.Hero.Fatigue = Math.Max(0, dto.Fatigue);
        if (dto.Corpses > 0) ctrl[GameTag.CORPSES] = dto.Corpses;
        if (dto.SpellsPlayedThisGame > 0)
            ctrl[GameTag.RETAIL_NUM_SPELLS_PLAYED_THIS_GAME] = Math.Min(dto.SpellsPlayedThisGame, 2048);

        ctrl.Hero.BaseHealth = Math.Max(1, dto.BaseHealth);
        ctrl.Hero.Damage = Math.Max(0, dto.Damage);
        ctrl.Hero.Armor = Math.Max(0, dto.Armor);
        ctrl.Hero.IsFrozen = dto.Frozen;
        if (dto.CantAttack) ctrl.Hero[GameTag.CANT_ATTACK] = 1;
        ctrl.Hero.IsExhausted = dto.Exhausted;
        ctrl.Hero.NumAttacksThisTurn = Math.Max(0, dto.AttacksThisTurn);
        ctrl.Hero[GameTag.IMMUNE] = dto.Immune ? 1 : 0;
        ctrl.Hero[GameTag.WINDFURY] = dto.Windfury ? 1 : 0;

        // The live hero's attack already includes the weapon when it is their turn.
        bool hasWeapon = dto.Weapon != null && dto.Weapon.Durability > dto.Weapon.Damage;
        int weaponAtk = hasWeapon && ctrl == ctrl.Game.CurrentPlayer ? Math.Max(0, dto.Weapon.Attack) : 0;
        ctrl.Hero.AttackDamage = dto.Attack > 0 ? Math.Max(0, dto.Attack - weaponAtk) : 0;
        entityLabels[ctrl.Hero.Id] = isOwn ? "__OWN_HERO__" : "__ENEMY_HERO__";

        if (!string.IsNullOrEmpty(dto.HeroPowerId))
        {
            var hpCard = TryCard(dto.HeroPowerId);
            if (hpCard != null && hpCard.Type == CardType.HERO_POWER && hpCard.Implemented
                && ctrl.Hero.HeroPower?.Card.Id != hpCard.Id)
            {
                var hp = (HeroPower)Entity.FromCard(ctrl, hpCard, new Dictionary<GameTag, int> { [GameTag.ZONE] = (int)Zone.PLAY });
                ctrl.Hero.HeroPower = hp;
            }
        }
        if (ctrl.Hero.HeroPower != null)
        {
            ctrl.Hero.HeroPower[GameTag.COST] = Math.Max(0, dto.HeroPowerCost);
            ctrl.Hero.HeroPower.IsExhausted = dto.HeroPowerExhausted;
            entityLabels.TryAdd(ctrl.Hero.HeroPower.Id, ctrl.Hero.HeroPower.Card.Id);
        }

        if (hasWeapon)
        {
            var wCard = SafeLookupCard(dto.Weapon.CardId, fallbackMinion: false, warnings, isOwn ? "己方武器" : "敌方武器");
            if (wCard.Type != CardType.WEAPON) wCard = TryCard("CORE_CS2_106") ?? TryCard("CS2_106") ?? TryCard("BE_055t"); // Safe weapon fallback
            var wEnt = (Weapon)Entity.FromCard(ctrl, wCard, new Dictionary<GameTag, int>
            {
                [GameTag.ZONE] = (int)Zone.PLAY,
                [GameTag.ATK] = Math.Max(0, dto.Weapon.Attack),
                [GameTag.DURABILITY] = Math.Max(1, dto.Weapon.Durability),
                [GameTag.DAMAGE] = Math.Max(0, dto.Weapon.Damage)
            });
            ctrl.Hero.Weapon = wEnt;
            ctrl.Hero.EquippedWeapon = wEnt.Id;
            if (!string.IsNullOrEmpty(dto.Weapon.StoredSpellCardId))
            {
                var sp = TryCard(dto.Weapon.StoredSpellCardId);
                if (sp != null && sp.Implemented)
                {
                    PayloadRules.StoreCard(wEnt, PayloadRules.WeaponSpell, sp,
                        PayloadPolicy.Copy | PayloadPolicy.Silence | PayloadPolicy.ShowOwner);
                    wEnt.Card.UpdateHistoryDisplays(wEnt);
                }
            }
            if (wEnt.OngoingEffect == null) wEnt.Card.Power?.Aura?.Activate(wEnt);
            if (wEnt.ActivatedTrigger == null) wEnt.Card.Power?.Trigger?.Activate(wEnt);
            ctrl.Hero.IsExhausted = dto.Exhausted;
            ctrl.Hero.NumAttacksThisTurn = Math.Max(0, dto.AttacksThisTurn);
            entityLabels[wEnt.Id] = dto.Weapon.CardId ?? wCard.Id;
        }
    }

    private static void RestoreLiveHeroAttack(Game game, Controller ctrl, LiveHeroDto dto)
    {
        var weapon = ctrl.Hero.Weapon;
        if (weapon != null && dto.Weapon != null)
            weapon.AttackDamage = Math.Max(0, dto.Weapon.Attack) - (weapon.AuraEffects?.ATK ?? 0);

        int weaponAtk = ctrl == game.CurrentPlayer ? (weapon?.AttackDamage ?? 0) : 0;
        int heroAuraAtk = ctrl.Hero.AuraEffects?.ATK ?? 0;
        int bonus = Math.Max(0, dto.Attack - weaponAtk - heroAuraAtk);
        ctrl.Hero.AttackDamage = ctrl == game.CurrentPlayer ? 0 : bonus;
        // Demon Claws modifies native ATK, so cleanup never subtracts from a weapon-inclusive total.
        if (ctrl == game.CurrentPlayer && bonus > 0)
            Cards.FromId("HERO_10bpe").Power.Enchant.Effects.Single(e => e.Tag == GameTag.ATK)
                .ChangeValue(bonus).ApplyTo(ctrl.Hero, true);
    }

    private static Card TryComposeModularLocation(Card card, int modularPart1, int modularPart2)
    {
        if (card.Id is not ("TLC_100t1" or "TLC_100t2" or "TLC_100t3") ||
            modularPart1 <= 0 || modularPart2 <= 0)
            return card;

        var first = Cards.FromAssetId(modularPart1);
        var second = Cards.FromAssetId(modularPart2);
        if (first == null || second == null || first.Id == second.Id)
            return card;

        var components = CompositeLocationRules.Components(card.Id[^1] - '0');
        return components.Contains(first.Id) && components.Contains(second.Id)
            ? CompositeLocationRules.Compose(card, first, second)
            : card;
    }

    private static Card ResolveAssembledCard(Card baseCard, int firstHalfDbf, int secondHalfDbf)
    {
        if (firstHalfDbf <= 1 && secondHalfDbf <= 1) return baseCard;
        try
        {
            var first = firstHalfDbf > 1 ? Cards.FromAssetId(firstHalfDbf) : baseCard;
            var second = secondHalfDbf > 1 ? Cards.FromAssetId(secondHalfDbf) : baseCard;
            if (AssembleCatalog.Supports(baseCard) && AssembleCatalog.Supports(first) && AssembleCatalog.Supports(second))
                return Card.CreateAssembledCard(baseCard, first, second);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException) { }
        return baseCard;
    }

    private static Card RestoreLiveAssembledCard(Card baseCard, int firstHalfDbf, int secondHalfDbf, List<string> warnings)
    {
        var card = ResolveAssembledCard(baseCard, firstHalfDbf, secondHalfDbf);
        if (card == baseCard && (firstHalfDbf > 1 || secondHalfDbf > 1))
            warnings.Add($"拼装牌 {baseCard.Id} 半段({firstHalfDbf}/{secondHalfDbf})暂未实现，已按白板属性近似");
        return card;
    }

    private static void ApplyFallbackAssembleTags(IPlayable ent, Card baseCard, int firstHalfDbf, int secondHalfDbf)
    {
        if ((firstHalfDbf <= 1 && secondHalfDbf <= 1) ||
            ent.Card[AssembleRules.FirstHalf] != 0 || ent.Card[AssembleRules.SecondHalf] != 0) return;
        ent[AssembleRules.FirstHalf] = firstHalfDbf > 1 ? firstHalfDbf : baseCard.AssetId;
        ent[AssembleRules.SecondHalf] = secondHalfDbf > 1 ? secondHalfDbf : baseCard.AssetId;
    }

    private static void PopulateBoard(Game game, Controller ctrl, LiveBoardEntityDto[] items, bool isOwn,
        List<string> warnings, Dictionary<int, string> entityLabels, Dictionary<int, int> liveIds,
        List<(Minion Minion, LiveBoardEntityDto Live)> boardPairs)
    {
        foreach (var b in items)
        {
            if (!CanAddLiveCard(ctrl.BoardZone, warnings, isOwn ? "Own board" : "Enemy board")) break;
            var card = SafeLookupCard(b.CardId, fallbackMinion: true, warnings, isOwn ? "己方场面" : "敌方场面");
            card = TryComposeModularLocation(card, b.ModularPart1, b.ModularPart2);
            card = RestoreLiveAssembledCard(card, b.AssembleFirstHalfDbfId, b.AssembleSecondHalfDbfId, warnings);
            var tags = new Dictionary<GameTag, int>
            {
                [GameTag.ZONE] = (int)Zone.PLAY,
                [GameTag.COST] = Math.Max(0, b.Cost),
                [GameTag.NUM_TURNS_IN_PLAY] = Math.Max(0, b.NumTurnsInPlay),
                [GameTag.EXHAUSTED] = b.Exhausted ? 1 : 0,
                [GameTag.NUM_ATTACKS_THIS_TURN] = Math.Max(0, b.AttacksThisTurn)
            };
            if (b.IsLocation || card.Type == CardType.LOCATION)
            {
                tags[GameTag.HEALTH] = Math.Max(1, b.Health);
                tags[GameTag.DAMAGE] = Math.Max(0, b.Damage);
                if (b.Cooldown > 0) tags[GameTag.LOCATION_ACTION_COOLDOWN] = b.Cooldown;
            }
            else
            {
                tags[GameTag.ATK] = Math.Max(0, b.Attack);
                tags[GameTag.HEALTH] = Math.Max(1, b.Health);
                tags[GameTag.DAMAGE] = Math.Max(0, b.Damage);
                if (b.Taunt) tags[GameTag.TAUNT] = 1;
                if (b.DivineShield) tags[GameTag.DIVINE_SHIELD] = 1;
                if (b.Frozen) tags[GameTag.FROZEN] = 1;
                if (b.Stealth) tags[GameTag.STEALTH] = 1;
                if (b.Immune) tags[GameTag.IMMUNE] = 1;
                if (b.Silenced) tags[GameTag.SILENCED] = 1;
                if (b.Dormant > 0) tags[GameTag.DORMANT] = b.Dormant;
                if (b.Reborn) tags[GameTag.REBORN] = 1;
                if (b.Rush) tags[GameTag.RUSH] = 1;
                if (b.Charge) tags[GameTag.CHARGE] = 1;
                if (b.Windfury) tags[GameTag.WINDFURY] = 1;
                if (b.SpellPower > 0) tags[GameTag.SPELLPOWER] = b.SpellPower;
                if (b.Lifesteal) tags[GameTag.LIFESTEAL] = 1;
                if (b.Poisonous) tags[GameTag.POISONOUS] = 1;
                if (b.Elusive)
                {
                    tags[GameTag.CANT_BE_TARGETED_BY_SPELLS] = 1;
                    tags[GameTag.CANT_BE_TARGETED_BY_HERO_POWERS] = 1;
                }
            }
            // The minion is already in play. Install its zone effects without running summon effects.
            var ent = Entity.FromCard(ctrl, card, tags);
            ApplyFallbackAssembleTags(ent, card, b.AssembleFirstHalfDbfId, b.AssembleSecondHalfDbfId);
            if (ent is Minion preMinion && b.Dormant <= 0) DormantRules.MarkLiveAwake(preMinion);
            if (ent is BoardObject boardObject) ctrl.BoardZone.Add(boardObject);
            else ctrl.BoardZone.Add((Minion)ent);
            if (b.ScriptData1 != 0) ent[GameTag.TAG_SCRIPT_DATA_NUM_1] = b.ScriptData1;
            if (b.ScriptData2 > 0) ent[GameTag.TAG_SCRIPT_DATA_NUM_2] = b.ScriptData2;
            if (ent is Minion m)
            {
                AttachLiveEnchantments(game, ctrl, m, b, warnings);
                RestoreLiveMinion(game, m, b);
                boardPairs.Add((m, b));
            }
            else if (ent is BoardObject location)
            {
                ent[GameTag.HEALTH] = Math.Max(1, b.Health);
                ent[GameTag.DAMAGE] = Math.Max(0, b.Damage);
                ent[GameTag.EXHAUSTED] = b.Exhausted ? 1 : 0;
                if (b.Cooldown > 0) ent[GameTag.LOCATION_ACTION_COOLDOWN] = b.Cooldown;
                location.Location.UsesCompleted = ent[GameTag.DAMAGE];
                if (card.Id == "FIR_907" && b.ScriptData1 > 0)
                    location.Location.UsesCompleted = Math.Max(location.Location.UsesCompleted, b.ScriptData1 - 1);
            }
            entityLabels[ent.Id] = b.CardId ?? card.Id;
            if (liveIds != null) liveIds[ent.Id] = b.EntityId;
        }
    }

    private static bool IsBehavioralEnchantment(Card card) =>
        card is { Implemented: true, Type: CardType.ENCHANTMENT, Power: { } power }
        && (power.DeathrattleTask != null || power.Trigger != null || power.Aura != null || power.Enchant != null);

    private static bool IsPureStatEnchantment(Card card) =>
        card is { Implemented: true, Type: CardType.ENCHANTMENT, Power: { Enchant: not null } power }
        && power.DeathrattleTask == null && power.Trigger == null && power.Aura == null;

    private static readonly HashSet<string> LivePlayerEnchantmentIds = new(StringComparer.Ordinal)
    {
        "BE_EVENT_103e", "BE_EVENT_108e", "JAIL_719e2", "TIME_618e",
        "BE_009e2", "BE_250e", "BE_852e", "CATA_216e", "CATA_301e",
        "CATA_497e", "CATA_591e", "JAIL_509e", "JAIL_860e", "MEND_801e",
        "TIME_706e3", "TIME_EVENT_998e1", "TLC_250e", "TLC_251e",
    };

    private const GameTag LivePlayerDeathrattleTag = (GameTag)4398;

    private static void AttachLivePlayerEnchantments(Game game, Controller player,
        LiveActiveEnchantmentDto[] liveEnchantments, Dictionary<int, int> liveIds,
        Dictionary<int, string> entityLabels, List<string> warnings, string cardId = null)
    {
        foreach (var live in liveEnchantments ?? [])
        {
            if (cardId != null && !string.Equals(live.CardId, cardId, StringComparison.Ordinal)) continue;
            if (!LivePlayerEnchantmentIds.Contains(live.CardId ?? string.Empty)) continue;
            if (live.EntityId > 0 && liveIds.Values.Contains(live.EntityId)) continue;
            var enchantment = TryCard(live.CardId);
            if (enchantment is not { Implemented: true, Type: CardType.ENCHANTMENT })
            {
                warnings.Add($"Could not attach {live.CardId}: card is unavailable");
                continue;
            }

            int scriptData1 = live.ScriptData1;
            int scriptData2 = live.ScriptData2;
            if (live.CardId == "BE_EVENT_103e")
                {
                    var hand = player.HandZone.ToArray();
                var firstPair = liveIds.FirstOrDefault(pair => pair.Value == scriptData1);
                var secondPair = liveIds.FirstOrDefault(pair => pair.Value == scriptData2);
                var first = hand.FirstOrDefault(entity => entity.Id == scriptData1 || firstPair.Key == entity.Id
                    || entity.ZonePosition == scriptData1 - 1);
                var second = hand.FirstOrDefault(entity => entity.Id == scriptData2 || secondPair.Key == entity.Id
                    || entity.ZonePosition == scriptData2 - 1);
                    if (first == null || second == null)
                    {
                    warnings.Add($"Could not attach {live.CardId ?? cardId}: bound hand entity is missing");
                        continue;
                    }
                    scriptData1 = first.Id;
                    scriptData2 = second.Id;
                }

            try
            {
                // These two event bindings have engine-owned trigger/aura setup
                // (including hand-bound entity bookkeeping); retain that path.
                if (live.CardId is "BE_EVENT_103e" or "BE_EVENT_108e")
                {
                Generic.AddEnchantmentBlock(game, enchantment, player.Hero, player, scriptData1, scriptData2);
                    var attached = player.AppliedEnchantments?.LastOrDefault(e => e.Card.Id == live.CardId);
                    if (attached != null)
                    {
                        entityLabels[attached.Id] = live.CardId;
                        if (live.EntityId > 0) liveIds[attached.Id] = live.EntityId;
                    }
                    continue;
                }

                // Controller markers must be attached to Controller, not the hero.
                // Several of these cards intentionally have an empty Power and are
                // consumed by static rules (corpse revive, healing, draw ledgers).
                var ledger = Enchantment.GetInstance(player, player.Hero, player, enchantment,
                    scriptData1, scriptData2);
                if (scriptData1 != 0) ledger[GameTag.TAG_SCRIPT_DATA_NUM_1] = scriptData1;
                if (scriptData2 != 0) ledger[GameTag.TAG_SCRIPT_DATA_NUM_2] = scriptData2;

                if (live.CardId == "TIME_618e")
                    player.Hero[LivePlayerDeathrattleTag] = live.ScriptData1 > 0 ? live.ScriptData1 : 1;

                if (live.CardId == "JAIL_719e2")
                {
                    ledger.Power?.Trigger?.Activate(ledger);
                    var cards = player == game.Player1 ? live.PayloadCards ?? [] : Array.Empty<string>();
                    int total = Math.Max(cards.Length, scriptData1);
                    for (int i = 0; i < total; i++)
                    {
                        var card = i < cards.Length ? TryCard(cards[i]) : null;
                        bool known = card is { Implemented: true } && card.Type != CardType.ENCHANTMENT;
                        PayloadRules.StoreCard(ledger, 1, known ? card : TryCard("CS2_182"),
                            known ? PayloadPolicy.ShowOwner : (PayloadPolicy)0);
                    }
                    ledger[GameTag.TAG_SCRIPT_DATA_NUM_1] = total;
                    entityLabels[ledger.Id] = live.CardId ?? cardId;
                    if (live.EntityId > 0) liveIds[ledger.Id] = live.EntityId;
                    continue;
                }

                enchantment.Power?.Aura?.Activate(ledger);
                enchantment.Power?.Trigger?.Activate(ledger);
                entityLabels[ledger.Id] = live.CardId;
                if (live.EntityId > 0) liveIds[ledger.Id] = live.EntityId;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                warnings.Add($"Could not attach {live.CardId ?? cardId} to player: {ex.Message}");
            }
        }
    }

    private static bool RequiresCapturedCard(Card card)
    {
        if (card?.Id is "EDR_494e" or "CAP_805e") return true;
        var power = card?.Power;
        if (power == null) return false;

        // ComplexTask builds chains as StateTaskList instances.
        static bool NeedsCapture(ISimpleTask task) =>
            task is GetCapturedCardTask or ActivateCapturedDeathrattleTask ||
            task is StateTaskList list && list.AnyTask(NeedsCapture);

        var trigger = power.Trigger;
        if (NeedsCapture(power.DeathrattleTask) || NeedsCapture(power.PowerTask) ||
            NeedsCapture(trigger?.SingleTask)) return true;
        // Some engine versions expose a separate trigger action.
        var action = trigger?.GetType().GetProperty("Action")?.GetValue(trigger)
            ?? trigger?.GetType().GetField("Action")?.GetValue(trigger);
        return NeedsCapture(action as ISimpleTask);
    }

    private static void AttachLiveEnchantments(Game game, Controller ctrl, Minion m, LiveBoardEntityDto b,
        List<string> warnings)
    {
        if (b.Silenced || b.Enchantments is not { Length: > 0 }) return;
        var existing = m.AppliedEnchantments?.GroupBy(e => e.Card.Id, StringComparer.Ordinal)
            .ToDictionary(group => group.Key, group => group.Count(), StringComparer.Ordinal);
        foreach (var rawId in b.Enchantments)
        {
            var id = rawId?.Trim();
            if (string.IsNullOrEmpty(id)) continue;
            if (existing != null && existing.TryGetValue(id, out int count) && count > 0)
            {
                existing[id] = count - 1;
                continue;
            }
            // Fleeting Soul's turn-end discard requires a target in hand.
            if (id == "BOT_568e") continue;
            // Bare IDs lack the cursed or devoured entity ID in TAG_SCRIPT_DATA_NUM_1.
            if (id is "GIL_614e2" or "LOOT_161e") continue;
            var ec = TryCard(id);
            if (RequiresCapturedCard(ec)) continue;
            if (IsPureStatEnchantment(ec) && (b.Dormant <= 0 || b.Attack != m.Card.ATK || b.Health != m.Card.Health))
                continue;
            if (!IsBehavioralEnchantment(ec)) continue;
            int attachmentCount = m.AppliedEnchantments?.Count ?? 0;
            bool hadDeathrattle = m.HasDeathrattle;
            try
            {
                Generic.AddEnchantmentBlock(game, ec, ctrl.Hero, m);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                warnings.Add($"Could not attach {id} to {b.CardId}: {ex.Message}");
                try
                {
                    if (m.AppliedEnchantments != null)
                        foreach (var added in m.AppliedEnchantments.Skip(attachmentCount).ToArray())
                            added.Remove();
                }
                catch (Exception cleanup) when (cleanup is not OutOfMemoryException)
                {
                    warnings.Add($"Could not remove partial {id} attachment: {cleanup.Message}");
                }
                m.HasDeathrattle = hadDeathrattle;
            }
        }
    }

    private static void RestoreLiveMinion(Game game, Minion m, LiveBoardEntityDto b)
    {
        // The live snapshot already includes active auras. Leave their deltas in the engine.
        bool dormantUnsilenced = b.Dormant > 0 && !b.Silenced;
        bool nativeDormantUnsilenced = dormantUnsilenced && m.Card.Dormant != null;
        bool hasDormantStatEnchant = dormantUnsilenced && (b.Enchantments ?? Array.Empty<string>())
            .Select(TryCard)
            .Any(card => IsPureStatEnchantment(card) && b.Attack == m.Card.ATK && b.Health == m.Card.Health);
        if (!hasDormantStatEnchant)
        {
            m.AttackDamage = Math.Max(0, b.Attack) - (m.AuraEffects?.ATK ?? 0);
            m.BaseHealth = Math.Max(1, b.Health) - (m.AuraEffects?.Health ?? 0);
        }
        m.Damage = Math.Max(0, b.Damage);
        // Retail hides active keywords during dormancy. A previously awake minion
        // may already have spent its Shield, Stealth or Reborn before going to sleep.
        bool elusive = b.Elusive || (dormantUnsilenced && m.Card.CantBeTargetedBySpells);
        m[GameTag.TAUNT] = b.Taunt || (dormantUnsilenced && m.Card.Taunt) ? 1 : 0;
        m[GameTag.DIVINE_SHIELD] = b.DivineShield || (nativeDormantUnsilenced && m.Card.DivineShield) ? 1 : 0;
        m[GameTag.FROZEN] = b.Frozen ? 1 : 0;
        if (b.CantAttack) m[GameTag.CANT_ATTACK] = 1;
        m[GameTag.STEALTH] = b.Stealth || (nativeDormantUnsilenced && m.Card.Stealth) ? 1 : 0;
        m[GameTag.IMMUNE] = b.Immune ? 1 : 0;
        m[GameTag.SILENCED] = b.Silenced ? 1 : 0;
        if (m.Card[GameTag.SPELLBURST] != 0 && (b.Silenced || b.Spellburst == false))
        {
            m[GameTag.SPELLBURST] = 0;
            m.ActivatedTrigger?.Remove();
        }
        m[GameTag.REBORN] = b.Reborn || (nativeDormantUnsilenced && m.Card[GameTag.REBORN] > 0) ? 1 : 0;
        m[GameTag.RUSH] = b.Rush || (dormantUnsilenced && m.Card.Rush) ? 1 : 0;
        m[GameTag.CHARGE] = b.Charge || (dormantUnsilenced && m.Card.Charge) ? 1 : 0;
        m[GameTag.WINDFURY] = b.Windfury || (dormantUnsilenced && m.Card.Windfury) ? 1 : 0;
        m[GameTag.LIFESTEAL] = b.Lifesteal || (dormantUnsilenced && m.Card.LifeSteal) ? 1 : 0;
        m[GameTag.POISONOUS] = b.Poisonous || (dormantUnsilenced && m.Card.Poisonous) ? 1 : 0;
        m[GameTag.CANT_BE_TARGETED_BY_SPELLS] = elusive ? 1 : 0;
        m[GameTag.CANT_BE_TARGETED_BY_HERO_POWERS] = elusive ? 1 : 0;
        m[GameTag.SPELLPOWER] = Math.Max(b.SpellPower, dormantUnsilenced ? m.Card.SpellPower : 0);
        if (b.ScriptData1 != 0) m[GameTag.TAG_SCRIPT_DATA_NUM_1] = b.ScriptData1;
        if (b.ScriptData2 > 0) m[GameTag.TAG_SCRIPT_DATA_NUM_2] = b.ScriptData2;
        if (b.Dormant <= 0 && (!DormantRules.HasState(m) || !m.IsDormant))
        {
            m[GameTag.DORMANT] = 0;
            m[GameTag.DORMANT_VISUAL] = 0;
            m[GameTag.UNTOUCHABLE] = 0;
        }
        m[GameTag.NUM_TURNS_IN_PLAY] = Math.Max(0, b.NumTurnsInPlay);
        game.SyncLiveMinionReadiness(m, b.Exhausted, b.NumTurnsInPlay, b.AttacksThisTurn);
        if ((b.UsedAbilities != null && b.UsedAbilities.Length > 0) || b.OldGodActivationsThisTurn > 0)
            game.SyncLiveOldGodState(m, b.UsedAbilities, b.OldGodActivationsThisTurn);
    }

    private static void SyncLiveDormantMinion(Game game, Minion m, LiveBoardEntityDto b, List<string> warnings)
    {
        if (b.Dormant <= 0 || b.Silenced) return;
        bool alreadyHasState = DormantRules.HasState(m);
        if (alreadyHasState)
        {
            // Native timed-dormant minions enter with printed turns in PopulateBoard; resync
            // remaining turns when the live snapshot reports a shorter/different counter.
            if (b.DormantTurns <= 0 || m.Card.Dormant?.Turns is not > 0
                || DormantRules.TurnsRemaining(m) == b.DormantTurns)
                return;
        }
        var enchantmentIds = b.Enchantments ?? Array.Empty<string>();
        var statEnchantments = enchantmentIds
            .Select(TryCard)
            .Where(card => IsPureStatEnchantment(card) && b.Attack == m.Card.ATK && b.Health == m.Card.Health)
            .ToArray();
        foreach (var enchantment in statEnchantments)
        {
            if (m.AppliedEnchantments?.Any(e => e.Card.Id == enchantment.Id) == true) continue;
            try
            {
                Generic.AddEnchantmentBlock(game, enchantment, m.Controller.Hero, m);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                warnings.Add($"Could not attach {enchantment.Id} to {b.CardId}: {ex.Message}");
            }
        }

        string conditionId = enchantmentIds.FirstOrDefault(id => id is "JAIL_850e" or "JAIL_997e3");
        conditionId ??= m.Card.Dormant?.ConditionId;
        conditionId ??= "JAIL_850e";
        int turns = b.DormantTurns > 0 ? b.DormantTurns : b.Dormant;
        try
        {
            DormantRules.Make(m, turns, conditionId, m.Controller.Hero);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            warnings.Add($"Could not restore dormant state for {b.CardId}: {ex.Message}");
        }
    }

    private static object DescribeStep(Game game, BotAction action, Dictionary<int, string> labels,
        Dictionary<int, int> liveIds, string abilityCardId = "", int overrideTargetSimId = 0, int overrideTargetLiveId = 0)
    {
        string LabelOf(int id)
        {
            if (id == 0) return "";
            if (labels.TryGetValue(id, out var lbl)) return lbl;
            if (game.IdEntityDic.TryGetValue(id, out var ent))
            {
                if (ent is Hero h) return h.Controller == game.Player1 ? "__OWN_HERO__" : "__ENEMY_HERO__";
                return ent.Card.Id;
            }
            return $"#{id}";
        }
        int tgtSim = overrideTargetSimId > 0 ? overrideTargetSimId : action.Target;
        int tgtLive = overrideTargetLiveId > 0 ? overrideTargetLiveId : (liveIds?.GetValueOrDefault(action.Target) ?? 0);
        return new
        {
            type = action.Type.ToString(),
            source = LabelOf(action.Source),
            ability = abilityCardId ?? "",
            target = LabelOf(tgtSim),
            sourceEntityId = liveIds?.GetValueOrDefault(action.Source) ?? 0,
            targetEntityId = tgtLive,
            chooseOne = action.ChooseOne,
            position = action.Position
        };
    }

    private static bool StepSimTask(Game sim, PlayerTask task)
    {
        if (task is ChooseTask choice)
        {
            var decision = sim.GetPendingDecisions().FirstOrDefault(d => d.ControllerId == sim.Player1.Id);
            return decision != null && sim.TryAnswer(
                new SabberStoneCore.Model.Decisions.DecisionAnswer(decision.Id, decision.ControllerId, choice.Choices),
                out _);
        }
        return sim.Process(task);
    }

    private static object[] DescribeLine(Game rootGame, IReadOnlyList<BotAction> fullLine,
        Dictionary<int, string> labels, Dictionary<int, int> liveIds, int maxSteps = 12)
    {
        var steps = new List<object>(Math.Min(maxSteps, fullLine.Count));
        Game sim = null;
        bool simAlive = true;
        try { sim = rootGame.CloneExact(history: false); }
        catch { simAlive = false; }

        int i = 0;
        while (i < fullLine.Count && steps.Count < maxSteps)
        {
            var action = fullLine[i];
            if (action.Type == PlayerTaskType.ACTIVATE_OLD_GOD && simAlive && sim != null)
            {
                string abilityId = "";
                int targetSimId = 0;
                int targetLiveId = 0;
                try
                {
                    var actTask = action.Resolve(sim.Player1.Options());
                    if (StepSimTask(sim, actTask))
                    {
                        int nextIdx = i + 1;
                        while (sim.Player1.Choice != null)
                        {
                            ChooseTask pickTask;
                            if (nextIdx < fullLine.Count && fullLine[nextIdx].Type == PlayerTaskType.CHOOSE)
                                pickTask = (ChooseTask)fullLine[nextIdx].Resolve(sim.Player1.Options());
                            else if (sim.Player1.Choice.Choices.Count > 0)
                                pickTask = ChooseTask.Pick(sim.Player1, sim.Player1.Choice.Choices[0]);
                            else break;
                            int chosenEntId = pickTask.Choices.Count > 0 ? pickTask.Choices[0] : 0;
                            if (chosenEntId > 0 && sim.IdEntityDic.TryGetValue(chosenEntId, out var abEnt))
                            {
                                if (string.IsNullOrEmpty(abilityId)) abilityId = abEnt.Card.Id;
                                else if (liveIds != null && liveIds.TryGetValue(chosenEntId, out var liveTgt))
                                {
                                    targetSimId = chosenEntId;
                                    targetLiveId = liveTgt;
                                }
                            }
                            if (StepSimTask(sim, pickTask))
                            {
                                if (nextIdx < fullLine.Count && fullLine[nextIdx].Type == PlayerTaskType.CHOOSE) nextIdx++;
                            }
                            else
                            {
                                simAlive = false;
                                break;
                            }
                        }
                        steps.Add(DescribeStep(rootGame, action, labels, liveIds, abilityId, targetSimId, targetLiveId));
                        i = nextIdx;
                        continue;
                    }
                    simAlive = false;
                }
                catch
                {
                    simAlive = false;
                }
            }
            else if (simAlive && sim != null)
            {
                try
                {
                    var task = action.Resolve(sim.Player1.Options());
                    if (!StepSimTask(sim, task)) simAlive = false;
                }
                catch
                {
                    simAlive = false;
                }
            }
            steps.Add(DescribeStep(rootGame, action, labels, liveIds));
            i++;
        }
        return steps.ToArray();
    }

    private static FairBotState FoldOldGodActivation(FairBotState view, IReadOnlyList<BotAction> line,
        int start, Dictionary<int, int> liveIds, out int nextIdx, out string abilityId,
        out int targetSimId, out int targetLiveId)
    {
        nextIdx = start + 1;
        abilityId = "";
        targetSimId = 0;
        targetLiveId = 0;
        try
        {
            view = view.Apply(line[start]);
            while (view != null && view.HasPendingChoice && nextIdx < line.Count &&
                line[nextIdx].Type == PlayerTaskType.CHOOSE)
            {
                var beforeChoice = view.FingerprintGame;
                if (line[nextIdx].Resolve(beforeChoice.Player1.Options()) is not ChooseTask choice) return null;
                int chosenId = choice.Choices.FirstOrDefault();
                if (nextIdx == start + 1 && beforeChoice.IdEntityDic.TryGetValue(chosenId, out var ability))
                    abilityId = ability.Card.Id;
                else if (liveIds != null && liveIds.TryGetValue(chosenId, out int liveTarget) && liveTarget > 0)
                {
                    targetSimId = chosenId;
                    targetLiveId = liveTarget;
                }
                view = view.Apply(line[nextIdx++]);
            }
            return view;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException) { return null; }
    }

    private static object[] DescribeLine(FairBotState rootView, IReadOnlyList<BotAction> fullLine,
        Dictionary<int, string> labels, Dictionary<int, int> liveIds, int maxSteps = int.MaxValue)
    {
        var steps = new List<object>(Math.Min(maxSteps, fullLine.Count));
        var view = rootView;
        int i = 0;
        while (i < fullLine.Count && steps.Count < maxSteps)
        {
            var action = fullLine[i];
            if (action.Type == PlayerTaskType.ACTIVATE_OLD_GOD && view != null)
            {
                var beforeGame = view.FingerprintGame;
                view = FoldOldGodActivation(view, fullLine, i, liveIds, out int nextIdx,
                    out string abilityId, out int targetSimId, out int targetLiveId);
                steps.Add(DescribeStep(beforeGame, action, labels, liveIds, abilityId, targetSimId, targetLiveId));
                i = nextIdx;
                continue;
            }

            var game = (view ?? rootView).FingerprintGame;
            int chosenId = 0;
            if (view != null && action.Type != PlayerTaskType.END_TURN)
            {
                try
                {
                    if (action.Type == PlayerTaskType.CHOOSE && action.Resolve(game.Player1.Options()) is ChooseTask choice)
                        chosenId = choice.Choices.FirstOrDefault();
                    view = view.Apply(action);
                }
                catch (Exception ex) when (ex is not OutOfMemoryException) { view = null; }
            }
            steps.Add(DescribeStep(game, action, labels, liveIds, overrideTargetSimId: chosenId,
                overrideTargetLiveId: liveIds?.GetValueOrDefault(chosenId) ?? 0));
            i++;
        }
        return steps.ToArray();
    }

    private static string CoreBoardAndHeroSignature(Game g)
    {
        var p1 = g.Player1;
        var p2 = g.Player2;
        var ownBoard = string.Join(",", p1.BoardZone
            .Select(m => $"{m.Card.Id}:{m.AttackDamage}:{m.Health}:{m.Damage}:{m.IsExhausted}:{m.HasDivineShield}:{m.HasTaunt}")
            .OrderBy(s => s, StringComparer.Ordinal));
        var oppBoard = string.Join(",", p2.BoardZone
            .Select(m => $"{m.Card.Id}:{m.AttackDamage}:{m.Health}:{m.Damage}:{m.IsExhausted}:{m.HasDivineShield}:{m.HasTaunt}")
            .OrderBy(s => s, StringComparer.Ordinal));
        var w = p1.Hero.Weapon;
        string p1WeaponSig = w != null ? $"{w.Card.Id}:{w.AttackDamage}:{w.Durability}" : "none";
        var w2 = p2.Hero.Weapon;
        string p2WeaponSig = w2 != null ? $"{w2.Card.Id}:{w2.AttackDamage}:{w2.Durability}" : "none";
        var p1Secrets = string.Join(",", p1.SecretZone
            .Select(s => $"{s.Card.Id}:{s[GameTag.QUEST_PROGRESS]}")
            .OrderBy(s => s, StringComparer.Ordinal));
        var p2Secrets = string.Join(",", p2.SecretZone
            .Select(s => $"{s.Card.Id}:{s[GameTag.QUEST_PROGRESS]}")
            .OrderBy(s => s, StringComparer.Ordinal));
        return string.Join("|",
            p1.RemainingMana, p1.Hero.Health, p1.Hero.Armor, p1.Hero.AttackDamage, p1.Hero.IsExhausted,
            p1.Hero.HeroPower?.IsExhausted ?? false, p1WeaponSig, p1Secrets, ownBoard,
            p2.Hero.Health, p2.Hero.Armor, p2.HandZone.Count, p2.DeckZone.Count, p2.GraveyardZone.Count,
            p2WeaponSig, p2Secrets, oppBoard);
    }

    private static string StateSignature(Game g)
    {
        var p1 = g.Player1;
        var hand = string.Join(",", p1.HandZone
            .Select(c => $"{c.Card.Id}:{c.Cost}")
            .OrderBy(s => s, StringComparer.Ordinal));
        return string.Join("|",
            CoreBoardAndHeroSignature(g), p1.DeckZone.Count, p1.GraveyardZone.Count, p1.HandZone.Count, hand);
    }

    private static bool IsEquivalentOrStrictlyBetterDraw(Game baseline, string baselineSig, string baselineCoreSig, Game trial)
    {
        if (StateSignature(trial) == baselineSig) return true;
        if (CoreBoardAndHeroSignature(trial) != baselineCoreSig) return false;

        int extraDrawn = baseline.Player1.DeckZone.Count - trial.Player1.DeckZone.Count;
        if (extraDrawn <= 0) return false;
        if (trial.Player1.HandZone.Count - baseline.Player1.HandZone.Count != extraDrawn) return false;
        if (trial.Player1.GraveyardZone.Count != baseline.Player1.GraveyardZone.Count) return false;

        var trialHandCounts = new Dictionary<(string Id, int Cost), int>();
        foreach (var c in trial.Player1.HandZone)
        {
            var key = (c.Card.Id, c.Cost);
            trialHandCounts[key] = trialHandCounts.GetValueOrDefault(key) + 1;
        }
        foreach (var c in baseline.Player1.HandZone)
        {
            var key = (c.Card.Id, c.Cost);
            if (!trialHandCounts.TryGetValue(key, out int cnt) || cnt <= 0) return false;
            trialHandCounts[key] = cnt - 1;
        }
        return true;
    }

    private static Game SimulateActiveLine(Game rootGame, IReadOnlyList<BotAction> steps, out List<bool> actualInfoFlags, out List<bool> candidateFlags)
    {
        actualInfoFlags = new List<bool>(steps.Count);
        candidateFlags = new List<bool>(steps.Count);
        var g = rootGame.CloneExact(history: false);
        var p1 = g.Player1;
        foreach (var a in steps)
        {
            if (g.State == State.COMPLETE || p1.Choice != null) return null;
            var task = p1.Options().FirstOrDefault(t => a.Equals(BotAction.From(t)));
            if (task == null) return null;

            bool potentialInfo = false;
            if (a.Type == PlayerTaskType.PLAY_CARD && task.Source?.Card != null)
            {
                string cid = task.Source.Card.Id ?? "";
                string txt = task.Source.Card.Text ?? "";
                if (cid == "CORE_EX1_391"
                    || txt.Contains("Draw", StringComparison.OrdinalIgnoreCase)
                    || txt.Contains("Discover", StringComparison.OrdinalIgnoreCase))
                {
                    potentialInfo = true;
                }
            }

            int deckBefore = p1.DeckZone.Count;
            int handBefore = p1.HandZone.Count;
            try { g.Process(task); }
            catch { return null; }

            bool drew = p1.DeckZone.Count < deckBefore;
            bool chose = p1.Choice != null;
            bool gen = a.Type == PlayerTaskType.PLAY_CARD && p1.HandZone.Count >= handBefore && !drew;
            if (chose)
            {
                var choiceTask = p1.Options().FirstOrDefault(t => t.PlayerTaskType == PlayerTaskType.CHOOSE);
                if (choiceTask == null) return null;
                try { g.Process(choiceTask); }
                catch { return null; }
            }
            bool actual = drew || chose || gen;
            actualInfoFlags.Add(actual);
            candidateFlags.Add(actual || potentialInfo);
        }
        return g;
    }

    /// <summary>
    /// Reorders non-lethal end-of-turn action sequences so card-draw / Discover / card-generation actions
    /// run first whenever SabberStoneCore verifies the reordered prefix reaches the exact same or strictly
    /// draw-dominant end state. Avoids FairBotState's EngineUnknown stop boundary penalizing draw-first lines.
    /// </summary>
    private static IReadOnlyList<BotAction> HoistInfoGainActions(Game rootGame, IReadOnlyList<BotAction> line, out bool reordered)
    {
        reordered = false;
        if (line == null || line.Count < 2) return line;

        bool hasEndTurn = line[^1].Type == PlayerTaskType.END_TURN;
        var current = (hasEndTurn ? line.Take(line.Count - 1) : line).ToList();
        if (current.Count < 2) return line;

        var origGame = SimulateActiveLine(rootGame, current, out var actualInfoFlags, out var candidateFlags);
        if (origGame == null || !candidateFlags.Any(f => f)) return line;
        var bestGame = origGame;
        string bestSig = StateSignature(bestGame);
        string bestCoreSig = CoreBoardAndHeroSignature(bestGame);

        for (int slot = 0; slot < current.Count - 1; slot++)
        {
            if (actualInfoFlags[slot]) continue;
            for (int j = slot + 1; j < current.Count; j++)
            {
                if (!candidateFlags[j]) continue;
                var trial = new List<BotAction>(current.Count);
                for (int k = 0; k < slot; k++) trial.Add(current[k]);
                trial.Add(current[j]);
                for (int k = slot; k < j; k++) trial.Add(current[k]);
                for (int k = j + 1; k < current.Count; k++) trial.Add(current[k]);

                var trialGame = SimulateActiveLine(rootGame, trial, out var trialActual, out var trialCandidate);
                if (trialGame != null && trialActual[slot] && IsEquivalentOrStrictlyBetterDraw(bestGame, bestSig, bestCoreSig, trialGame))
                {
                    current = trial;
                    actualInfoFlags = trialActual;
                    candidateFlags = trialCandidate;
                    bestGame = trialGame;
                    bestSig = StateSignature(bestGame);
                    bestCoreSig = CoreBoardAndHeroSignature(bestGame);
                    reordered = true;
                    break;
                }
            }
        }

        if (!reordered) return line;
        if (hasEndTurn) current.Add(line[^1]);
        return current;
    }

    private static LiveHandCardDto CloneWithDarkGiftApply(LiveHandCardDto o, bool alreadyApplied = false)
    {
        var copy = o.Copy();
        copy.ApplyDarkGiftStats = !alreadyApplied && !string.IsNullOrEmpty(o.DarkGiftCardId);
        return copy;
    }

    // Adapt-style battlecries (e.g. TLC_246 远古翼手龙 / TLC_245 远古迅猛龙 / TLC_242 始生怪熊)
    // present three UNG_999t* adaptation tokens as a GENERAL choice. Unlike Discover options these
    // tokens are not cards added to hand — selecting one immediately attaches <token>e to the battlecry
    // source minion on board. Treating them as Discover cards produced three nearly identical dead-card
    // snapshots, so the pick degenerated to evaluation noise (issue #37).
    private static bool IsAdaptChoiceOption(LiveHandCardDto opt) =>
        opt?.CardId != null
        && opt.CardId.StartsWith("UNG_999t", StringComparison.OrdinalIgnoreCase)
        && TryCard(opt.CardId + "e") is { Type: CardType.ENCHANTMENT, Implemented: true };

    private static bool TryResolveAdaptChoice(LiveBoardEntityDto[] ownBoard, AdvisorRequest req,
        LiveHandCardDto[] options, out LiveBoardEntityDto source)
    {
        source = null;
        if (ownBoard == null || ownBoard.Length == 0 || options == null || options.Length == 0) return false;
        if (!options.All(IsAdaptChoiceOption)) return false;
        if (req.ChoiceSourceEntityId > 0)
            source = ownBoard.FirstOrDefault(b => b.EntityId == req.ChoiceSourceEntityId);
        if (source == null && !string.IsNullOrEmpty(req.ChoiceSource))
        {
            var matches = ownBoard
                .Where(b => string.Equals(b.CardId, req.ChoiceSource, StringComparison.OrdinalIgnoreCase))
                .ToArray();
            if (matches.Length == 1) source = matches[0];
        }
        return source != null;
    }

    private static Game BuildAdaptChoiceSnapshot(AdvisorRequest req, LiveBoardEntityDto adaptSource,
        LiveHandCardDto opt, ExperimentMeta meta, List<string> warnings)
    {
        var adaptLiveIds = new Dictionary<int, int>();
        var gOpt = BuildLiveSnapshot(req, meta, warnings, out _, adaptLiveIds);
        int simSourceId = adaptLiveIds.FirstOrDefault(kv => kv.Value == adaptSource.EntityId).Key;
        if (simSourceId > 0 && gOpt.IdEntityDic.TryGetValue(simSourceId, out var simSource)
            && simSource is Minion adaptMinion && TryCard(opt.CardId + "e") is { } adaptBuff)
        {
            Generic.AddEnchantmentBlock(gOpt, adaptBuff, adaptMinion, adaptMinion);
            gOpt.AuraUpdate();
        }
        return gOpt;
    }

    private static AdvisorRequest BuildPostChoiceRequest(AdvisorRequest req, LiveHandCardDto opt, bool isDarkGiftDiscover,
        int? assembleTargetEntityId = null)
    {
        var optSim = CloneWithDarkGiftApply(opt, alreadyApplied: assembleTargetEntityId.HasValue);
        bool isSweetDreams = isDarkGiftDiscover && string.Equals(opt.DarkGiftCardId, "EDR_100t8", StringComparison.OrdinalIgnoreCase);
        var handWithOpt = req.OwnHand;
        int targetIndex = assembleTargetEntityId is > 0
            ? Array.FindIndex(handWithOpt, c => c.EntityId == assembleTargetEntityId.Value)
            : -1;
        if (targetIndex >= 0)
        {
            handWithOpt = (LiveHandCardDto[])handWithOpt.Clone();
            handWithOpt[targetIndex] = optSim;
        }
        else if (!isSweetDreams && handWithOpt.Length < 10)
            handWithOpt = [.. handWithOpt, optSim];
        var deckRem = isSweetDreams
            ? new[] { opt.CardId }.Concat(req.OwnDeckRemaining ?? []).ToArray()
            : req.OwnDeckRemaining;
        return new AdvisorRequest
        {
            Type = "advise",
            DeckName = req.DeckName,
            DeckCode = req.DeckCode,
            Turn = req.Turn,
            OwnCardsPlayedThisTurn = req.OwnCardsPlayedThisTurn,
            WeWentFirst = req.WeWentFirst,
            OwnGainedArmorThisTurn = req.OwnGainedArmorThisTurn,
            OwnDeckStartedWithCthun = req.OwnDeckStartedWithCthun,
            OwnCthunUsedAbilities = req.OwnCthunUsedAbilities, OwnCthunDiscount = req.OwnCthunDiscount,
            EnemyCthunUsedAbilities = req.EnemyCthunUsedAbilities, EnemyCthunDiscount = req.EnemyCthunDiscount,
            OwnHeraldProgress = req.OwnHeraldProgress, OwnHeraldProfile = req.OwnHeraldProfile,
            OwnImbue = req.OwnImbue, OwnCorpsesSpent = req.OwnCorpsesSpent, OwnHeroPortal = req.OwnHeroPortal,
            OwnDrSummons = req.OwnDrSummons, OwnSpellSchools = req.OwnSpellSchools,
            EnemyHeraldProgress = req.EnemyHeraldProgress, EnemyHeraldProfile = req.EnemyHeraldProfile,
            EnemyImbue = req.EnemyImbue, EnemyCorpsesSpent = req.EnemyCorpsesSpent, EnemyHeroPortal = req.EnemyHeroPortal,
            EnemyDrSummons = req.EnemyDrSummons, EnemySpellSchools = req.EnemySpellSchools,
            EnemyDeadMinions = req.EnemyDeadMinions,
            OwnPlayedCards = req.OwnPlayedCards,
            OwnPlayedRafaams = req.OwnPlayedRafaams,
            EnemyPlayedRafaams = req.EnemyPlayedRafaams,
            HistoryEvents = req.HistoryEvents,
            OwnLastTurnPlayedCards = req.OwnLastTurnPlayedCards,
            OpponentLastTurnOtherPlayedCards = req.OpponentLastTurnOtherPlayedCards,
            OwnSeteshTurns = req.OwnSeteshTurns,
            OwnCoinReplacement = req.OwnCoinReplacement, OwnJadeGolem = req.OwnJadeGolem,
            EnemyCoinReplacement = req.EnemyCoinReplacement, EnemyJadeGolem = req.EnemyJadeGolem,
            OwnHero = req.OwnHero,
            EnemyHero = req.EnemyHero,
            OwnHand = handWithOpt,
            OwnBoard = req.OwnBoard,
            EnemyBoard = req.EnemyBoard,
            OwnActiveEnchantments = req.OwnActiveEnchantments,
            EnemyActiveEnchantments = req.EnemyActiveEnchantments,
            OwnSecrets = req.OwnSecrets,
            EnemyQuests = req.EnemyQuests,
            EnemySecretCount = req.EnemySecretCount,
            OwnDeckRemaining = deckRem,
            OwnStartingDeck = req.OwnStartingDeck,
            OwnDeadMinions = req.OwnDeadMinions,
            EnemyHandCount = req.EnemyHandCount,
            EnemyDeckCount = req.EnemyDeckCount,
            OppPlayed = req.OppPlayed
        };
    }

    private static AdvisorRequest BuildChoiceProbeRequest(AdvisorRequest req, LiveHandCardDto opt, bool darkGiftAlreadyApplied = false)
    {
        var optSim = CloneWithDarkGiftApply(opt, alreadyApplied: darkGiftAlreadyApplied);
        int effCost = optSim.ApplyDarkGiftStats && string.Equals(opt.DarkGiftCardId, "EDR_100t2", StringComparison.OrdinalIgnoreCase)
            ? Math.Max(0, opt.Cost - 2)
            : opt.Cost;
        var probeHero = new LiveHeroDto
        {
            Class = req.OwnHero.Class, CardId = req.OwnHero.CardId,
            BaseHealth = req.OwnHero.BaseHealth, Damage = req.OwnHero.Damage,
            Armor = req.OwnHero.Armor, Attack = req.OwnHero.Attack,
            Frozen = req.OwnHero.Frozen, Exhausted = true, AttacksThisTurn = 1,
            BaseMana = Math.Clamp(Math.Max(req.OwnHero.BaseMana + 1, effCost), 1, Math.Max(10, req.OwnHero.MaxMana)),
            UsedMana = 0, TempMana = 0, MaxMana = req.OwnHero.MaxMana,
            HeroPowerId = req.OwnHero.HeroPowerId, HeroPowerCost = req.OwnHero.HeroPowerCost,
            HeroPowerExhausted = true, Weapon = req.OwnHero.Weapon,
            SpellsPlayedThisGame = req.OwnHero.SpellsPlayedThisGame
        };
        return new AdvisorRequest
        {
            Type = "advise", DeckName = req.DeckName, DeckCode = req.DeckCode,
            Turn = req.Turn + 2, WeWentFirst = req.WeWentFirst,
            OwnGainedArmorThisTurn = req.OwnGainedArmorThisTurn,
            OwnDeckStartedWithCthun = req.OwnDeckStartedWithCthun,
            OwnCthunUsedAbilities = req.OwnCthunUsedAbilities, OwnCthunDiscount = req.OwnCthunDiscount,
            EnemyCthunUsedAbilities = req.EnemyCthunUsedAbilities, EnemyCthunDiscount = req.EnemyCthunDiscount,
            OwnHeraldProgress = req.OwnHeraldProgress, OwnHeraldProfile = req.OwnHeraldProfile,
            OwnImbue = req.OwnImbue, OwnCorpsesSpent = req.OwnCorpsesSpent, OwnHeroPortal = req.OwnHeroPortal,
            OwnDrSummons = req.OwnDrSummons, OwnSpellSchools = req.OwnSpellSchools,
            EnemyHeraldProgress = req.EnemyHeraldProgress, EnemyHeraldProfile = req.EnemyHeraldProfile,
            EnemyImbue = req.EnemyImbue, EnemyCorpsesSpent = req.EnemyCorpsesSpent, EnemyHeroPortal = req.EnemyHeroPortal,
            EnemyDrSummons = req.EnemyDrSummons, EnemySpellSchools = req.EnemySpellSchools,
            EnemyDeadMinions = req.EnemyDeadMinions,
            OwnPlayedCards = req.OwnPlayedCards,
            OwnPlayedRafaams = req.OwnPlayedRafaams,
            EnemyPlayedRafaams = req.EnemyPlayedRafaams,
            HistoryEvents = req.HistoryEvents,
            OwnSeteshTurns = req.OwnSeteshTurns,
            OwnCoinReplacement = req.OwnCoinReplacement, OwnJadeGolem = req.OwnJadeGolem,
            EnemyCoinReplacement = req.EnemyCoinReplacement, EnemyJadeGolem = req.EnemyJadeGolem,
            OwnHero = probeHero, EnemyHero = req.EnemyHero,
            OwnHand = [optSim],
            OwnBoard = req.OwnBoard, EnemyBoard = req.EnemyBoard,
            OwnActiveEnchantments = req.OwnActiveEnchantments,
            EnemyActiveEnchantments = req.EnemyActiveEnchantments,
            OwnSecrets = req.OwnSecrets, EnemyQuests = req.EnemyQuests,
            EnemySecretCount = req.EnemySecretCount,
            OwnDeckRemaining = req.OwnDeckRemaining,
            OwnStartingDeck = req.OwnStartingDeck,
            EnemyHandCount = req.EnemyHandCount, EnemyDeckCount = req.EnemyDeckCount,
            OppPlayed = req.OppPlayed
        };
    }

    private static Game BuildArchaedasCurrent(AdvisorRequest req, LiveHandCardDto opt, ExperimentMeta meta, Card spellCard,
        bool requirePlayable = true, List<string> warnings = null)
    {
        int mana = req.OwnHero.BaseMana - req.OwnHero.UsedMana + req.OwnHero.TempMana;
        if (requirePlayable && mana < opt.Cost) return null;
        var nowReq = new AdvisorRequest
        {
            Type = "advise", DeckName = req.DeckName, DeckCode = req.DeckCode,
            Turn = req.Turn, WeWentFirst = req.WeWentFirst, OwnCardsPlayedThisTurn = req.OwnCardsPlayedThisTurn,
            OwnGainedArmorThisTurn = req.OwnGainedArmorThisTurn, OwnSeteshTurns = req.OwnSeteshTurns,
            OwnDeckStartedWithCthun = req.OwnDeckStartedWithCthun,
            OwnCthunUsedAbilities = req.OwnCthunUsedAbilities, OwnCthunDiscount = req.OwnCthunDiscount,
            EnemyCthunUsedAbilities = req.EnemyCthunUsedAbilities, EnemyCthunDiscount = req.EnemyCthunDiscount,
            OwnHeraldProgress = req.OwnHeraldProgress, OwnHeraldProfile = req.OwnHeraldProfile,
            OwnImbue = req.OwnImbue, OwnCorpsesSpent = req.OwnCorpsesSpent, OwnHeroPortal = req.OwnHeroPortal,
            OwnDrSummons = req.OwnDrSummons, OwnSpellSchools = req.OwnSpellSchools,
            EnemyHeraldProgress = req.EnemyHeraldProgress, EnemyHeraldProfile = req.EnemyHeraldProfile,
            EnemyImbue = req.EnemyImbue, EnemyCorpsesSpent = req.EnemyCorpsesSpent, EnemyHeroPortal = req.EnemyHeroPortal,
            EnemyDrSummons = req.EnemyDrSummons, EnemySpellSchools = req.EnemySpellSchools,
            EnemyDeadMinions = req.EnemyDeadMinions,
            OwnPlayedCards = req.OwnPlayedCards,
            OwnPlayedRafaams = req.OwnPlayedRafaams,
            EnemyPlayedRafaams = req.EnemyPlayedRafaams,
            HistoryEvents = req.HistoryEvents,
            OwnCoinReplacement = req.OwnCoinReplacement, OwnJadeGolem = req.OwnJadeGolem,
            EnemyCoinReplacement = req.EnemyCoinReplacement, EnemyJadeGolem = req.EnemyJadeGolem,
            OwnHero = req.OwnHero, EnemyHero = req.EnemyHero,
            OwnHand = req.OwnHand, OwnBoard = req.OwnBoard, EnemyBoard = req.EnemyBoard,
            OwnActiveEnchantments = req.OwnActiveEnchantments,
            EnemyActiveEnchantments = req.EnemyActiveEnchantments,
            OwnSecrets = req.OwnSecrets, EnemyQuests = req.EnemyQuests, EnemySecretCount = req.EnemySecretCount,
            OwnDeckRemaining = req.OwnDeckRemaining, OwnStartingDeck = req.OwnStartingDeck, EnemyHandCount = req.EnemyHandCount,
            EnemyDeckCount = req.EnemyDeckCount, OppPlayed = req.OppPlayed
        };
        var gNow = BuildLiveSnapshot(nowReq, meta, warnings ?? [], out _);
        var wCard = TryCard("BE_055t");
        if (wCard == null) return null;
        var p1 = gNow.Player1;
        if (!CanAddLiveCard(p1.HandZone, warnings, "Archaedas BE_055t probe hand")) return null;
        var wHand = (Weapon)Entity.FromCard(p1, wCard, new Dictionary<GameTag, int>
        {
            [GameTag.ZONE] = (int)Zone.HAND,
            [GameTag.ATK] = 3,
            [GameTag.DURABILITY] = 3
        });
        p1.HandZone.Add(wHand);
        CostRules.AddModifier(wHand, EffectOperator.SET, opt.Cost);
        PayloadRules.StoreCard(wHand, PayloadRules.WeaponSpell, spellCard,
            PayloadPolicy.Copy | PayloadPolicy.Silence | PayloadPolicy.ShowOwner);
        wHand.Card.UpdateHistoryDisplays(wHand);
        return gNow;
    }

    private static (Game Plain, Game Spell, int Turn) BuildArchaedasProbe(
        AdvisorRequest req, ExperimentMeta meta, Card spellCard, int probeIdx, List<string> warnings = null)
    {
        var probeHero = new LiveHeroDto
        {
            Class = req.OwnHero.Class, CardId = req.OwnHero.CardId,
            BaseHealth = req.OwnHero.BaseHealth, Damage = req.OwnHero.Damage, Armor = req.OwnHero.Armor,
            Attack = 0, Frozen = false, Exhausted = false, AttacksThisTurn = 0,
            BaseMana = Math.Clamp(Math.Max(req.OwnHero.BaseMana, 4), 1, Math.Max(10, req.OwnHero.MaxMana)),
            UsedMana = 0, TempMana = 0, MaxMana = req.OwnHero.MaxMana,
            HeroPowerId = req.OwnHero.HeroPowerId, HeroPowerCost = req.OwnHero.HeroPowerCost, HeroPowerExhausted = true,
            SpellsPlayedThisGame = req.OwnHero.SpellsPlayedThisGame,
            Weapon = new LiveWeaponDto { CardId = "BE_055t", Attack = 3, Durability = 3, Damage = 0 }
        };
        var enemyBoard = req.EnemyBoard ?? [];
        if (probeIdx >= 3 && enemyBoard.Length < 7)
        {
            enemyBoard = enemyBoard.Concat(new[]
            {
                new LiveBoardEntityDto
                {
                    EntityId = 9000 + probeIdx, CardId = "CS2_182", Cost = 4,
                    Attack = 4, Health = 5, Damage = probeIdx == 5 ? 1 : 0, NumTurnsInPlay = 1
                }
            }).ToArray();
        }
        var probeReq = new AdvisorRequest
        {
            Type = "advise", DeckName = req.DeckName, DeckCode = req.DeckCode,
            Turn = req.Turn + (probeIdx >= 3 ? 2 : 0) + probeIdx * 2,
            OwnCardsPlayedThisTurn = probeIdx == 0 ? req.OwnCardsPlayedThisTurn : 0,
            WeWentFirst = req.WeWentFirst,
            OwnGainedArmorThisTurn = req.OwnGainedArmorThisTurn,
            OwnDeckStartedWithCthun = req.OwnDeckStartedWithCthun,
            OwnCthunUsedAbilities = req.OwnCthunUsedAbilities, OwnCthunDiscount = req.OwnCthunDiscount,
            EnemyCthunUsedAbilities = req.EnemyCthunUsedAbilities, EnemyCthunDiscount = req.EnemyCthunDiscount,
            OwnHeraldProgress = req.OwnHeraldProgress, OwnHeraldProfile = req.OwnHeraldProfile,
            OwnImbue = req.OwnImbue, OwnCorpsesSpent = req.OwnCorpsesSpent, OwnHeroPortal = req.OwnHeroPortal,
            OwnDrSummons = req.OwnDrSummons, OwnSpellSchools = req.OwnSpellSchools,
            EnemyHeraldProgress = req.EnemyHeraldProgress, EnemyHeraldProfile = req.EnemyHeraldProfile,
            EnemyImbue = req.EnemyImbue, EnemyCorpsesSpent = req.EnemyCorpsesSpent, EnemyHeroPortal = req.EnemyHeroPortal,
            EnemyDrSummons = req.EnemyDrSummons, EnemySpellSchools = req.EnemySpellSchools,
            EnemyDeadMinions = req.EnemyDeadMinions,
            OwnPlayedCards = req.OwnPlayedCards,
            OwnPlayedRafaams = req.OwnPlayedRafaams,
            EnemyPlayedRafaams = req.EnemyPlayedRafaams,
            HistoryEvents = req.HistoryEvents,
            OwnSeteshTurns = req.OwnSeteshTurns,
            OwnCoinReplacement = req.OwnCoinReplacement, OwnJadeGolem = req.OwnJadeGolem,
            EnemyCoinReplacement = req.EnemyCoinReplacement, EnemyJadeGolem = req.EnemyJadeGolem,
            OwnHero = probeHero, EnemyHero = req.EnemyHero,
            OwnHand = req.OwnHand, OwnBoard = req.OwnBoard, EnemyBoard = enemyBoard,
            OwnActiveEnchantments = req.OwnActiveEnchantments,
            EnemyActiveEnchantments = req.EnemyActiveEnchantments,
            OwnSecrets = req.OwnSecrets, EnemyQuests = req.EnemyQuests, EnemySecretCount = req.EnemySecretCount,
            OwnDeckRemaining = req.OwnDeckRemaining, OwnStartingDeck = req.OwnStartingDeck, EnemyHandCount = req.EnemyHandCount,
            EnemyDeckCount = req.EnemyDeckCount, OppPlayed = req.OppPlayed
        };

        var gPlain = BuildLiveSnapshot(probeReq, meta, warnings ?? [], out _);
        var gSpell = gPlain.CloneExact(history: false);
        var weaponSpell = gSpell.Player1.Hero.Weapon;
        if (weaponSpell != null)
        {
            PayloadRules.StoreCard(weaponSpell, PayloadRules.WeaponSpell, spellCard,
                PayloadPolicy.Copy | PayloadPolicy.Silence | PayloadPolicy.ShowOwner);
            weaponSpell.Card.UpdateHistoryDisplays(weaponSpell);
            if (weaponSpell.OngoingEffect == null) weaponSpell.Card.Power?.Aura?.Activate(weaponSpell);
            if (weaponSpell.ActivatedTrigger == null) weaponSpell.Card.Power?.Trigger?.Activate(weaponSpell);
        }

        return (gPlain, gSpell, probeReq.Turn);
    }

    private static bool RunArchaedasProbe(Game game, AdvisorRequest req, string cardId, int probeIdx, Action evaluate = null)
    {
        var p1 = game.Player1;
        var atk = p1.Options().FirstOrDefault(t =>
            t.PlayerTaskType == PlayerTaskType.HERO_ATTACK && t.ActionTarget?.Id == game.Player2.Hero.Id)
            ?? p1.Options().FirstOrDefault(t => t.PlayerTaskType == PlayerTaskType.HERO_ATTACK);
        if (atk == null) return false;
        try
        {
            game.Process(atk);
            if (game.State != State.COMPLETE && p1.Choice != null)
            {
                var ch = p1.Options().FirstOrDefault(t => t.PlayerTaskType == PlayerTaskType.CHOOSE);
                if (ch != null) game.Process(ch);
            }
            if (game.State != State.COMPLETE)
            {
                var endTurn = p1.Options().FirstOrDefault(t => t.PlayerTaskType == PlayerTaskType.END_TURN);
                if (endTurn != null) game.Process(endTurn);
            }
            evaluate?.Invoke();
            return true;
        }
        catch (Exception ex) { if (req.Debug) Console.Error.WriteLine($"[BE_055DBG] {cardId} p{probeIdx} ex: {ex.GetType().Name}: {ex.Message}"); return false; }
    }

    private static (double Score, double AvgDelta, bool Lethal) ScoreArchaedasOption(
        AdvisorRequest req,
        LiveHandCardDto opt,
        ExperimentMeta meta,
        ImportedDeck primary,
        GoldenPilot pilot,
        int oi,
        List<string> warnings)
    {
        var spellCard = TryCard(opt.CardId);
        if (spellCard == null) return (-1000.0, 0.0, false);

        int availMana = req.OwnHero.BaseMana - req.OwnHero.UsedMana + req.OwnHero.TempMana;
        bool isLethal = false;
        var gNow = BuildArchaedasCurrent(req, opt, meta, spellCard, warnings: warnings);
        if (gNow != null)
        {
            var p1 = gNow.Player1;
            int seedNow = unchecked(9173 * gNow.Turn + p1.HandZone.Count * 37 + oi * 13 + 17);
            var viewNow = pilot.Options.FairViewFactory(gNow, p1.PlayerId, seedNow, LabDeckStyles.StyleFor(LabArchetype(primary)));
            if (viewNow.Actions.Length > 0)
            {
                var decNow = pilot.Decide(viewNow, new GoldenContext(gNow.Turn, 0, seedNow, pilot.Profile, new GoldenPublicInputs(req.OppPlayed)));
                isLethal = pilot.LastLethal == LethalOutcome.Found || decNow.Value >= 999000;
            }
        }

        var evaluator = new DeckPlanEvaluator(pilot.Plan, pilot.Profile.Budget.Brain)
        {
            RecurringValue = pilot.Profile.Fixes.On("recurring-value"),
            ZeroDoomed = pilot.Profile.Fixes.On("doomed-minions"),
            DeathFixes = pilot.Profile.Fixes,
            TriggerFixes = pilot.Profile.Fixes,
            OwnDeckValue = pilot.Profile.Fixes.On("own-deck-value")
        };
        var style = LabDeckStyles.StyleFor(LabArchetype(primary));

        double EvalState(Game gEval, int seed)
        {
            if (gEval.State == State.COMPLETE)
            {
                if (gEval.Player1.PlayState == PlayState.WON) return 100.0;
                if (gEval.Player1.PlayState == PlayState.LOST) return -100.0;
            }
            var v = pilot.Options.FairViewFactory(gEval, gEval.Player1.PlayerId, seed, style);
            return v.Evaluate(evaluator);
        }

        double deltaSum = 0.0;
        int validProbes = 0;
        for (int probeIdx = 0; probeIdx < 6; probeIdx++)
        {
            var (gPlain, gSpell, probeTurn) = BuildArchaedasProbe(req, meta, spellCard, probeIdx, warnings);
            int probeSeed = unchecked(4111 * probeTurn + probeIdx * 31 + 7);
            double vPlain = 0.0, vSpell = 0.0;
            bool okP = RunArchaedasProbe(gPlain, req, opt.CardId, probeIdx, () => vPlain = EvalState(gPlain, probeSeed));
            bool okS = okP && RunArchaedasProbe(gSpell, req, opt.CardId, probeIdx, () => vSpell = EvalState(gSpell, probeSeed));
            if (req.Debug) Console.Error.WriteLine($"[BE_055DBG] {opt.CardId} p{probeIdx} okP={okP} okS={okS} vP={vPlain:F2} vS={vSpell:F2} atk={gPlain.Player1.Hero.AttackDamage} w={gPlain.Player1.Hero.Weapon?.Card.Id}");
            if (okP && okS)
            {
                deltaSum += (vSpell - vPlain);
                validProbes++;
            }
        }

        double avgDelta = validProbes > 0 ? deltaSum / validProbes : 0.0;
        bool playableNow = availMana >= opt.Cost && !req.OwnHero.Exhausted && !req.OwnHero.Frozen;
        double costPenalty = 1.8 * opt.Cost + 2.0 * Math.Max(0, opt.Cost - (req.OwnHero.BaseMana + 1));
        double score = 2.35 * avgDelta - costPenalty + (playableNow ? 2.0 : 0.0);
        return (score, avgDelta, isLethal);
    }

    // validate-decks <raw.json>
    public static int ValidateDecks(string[] args)
    {
        if (args.Length < 1) { Console.Error.WriteLine("Usage: Experiment validate-decks <raw.json>"); return 2; }
        var meta = ExperimentMeta.Load("black-empire");
        using var doc = JsonDocument.Parse(File.ReadAllText(args[0]));
        var results = new List<object>();
        foreach (var el in doc.RootElement.EnumerateArray())
        {
            int rank = el.GetProperty("rank").GetInt32();
            string arch = el.GetProperty("arch").GetString() ?? "";
            string title = el.GetProperty("title").GetString() ?? "";
            string date = el.GetProperty("date").GetString() ?? "";
            string code = el.GetProperty("code").GetString() ?? "";
            try
            {
                var d = ImportedDeck.Parse(arch, code, meta);
                results.Add(new
                {
                    ok = true, rank, arch, title, date, code,
                    heroClass = d.Hero.Class.ToString(),
                    cards = d.Main.Select(c => c.Id).OrderBy(x => x, StringComparer.Ordinal).ToArray()
                });
            }
            catch (Exception ex)
            {
                results.Add(new { ok = false, rank, arch, title, date, code, error = ex.Message });
            }
        }
        Console.WriteLine(JsonSerializer.Serialize(results));
        return 0;
    }

    internal sealed class AdvisorPresetDto
    {
        public string Model { get; set; } = "golden";
        public string Meta { get; set; } = "";
        public string Tf { get; set; } = "";
        public string Unistone { get; set; } = "";
        public string OppUnistone { get; set; } = "";
        public double? TfBlend { get; set; }
        public double? HMix { get; set; }
        public double? NScale { get; set; }
        public string SReply { get; set; }
        public bool? Mull { get; set; }
        public string Budget { get; set; }
        public string LlmPlan { get; set; }
        public double? Blend { get; set; }
        public double? Floor { get; set; }
        public string Search { get; set; }
        public int? MctsSims { get; set; }
        public double? MctsCpuct { get; set; }
        public int? MctsMs { get; set; }
        public bool? MctsFast { get; set; }
        public string MctsEv { get; set; }
        public string MctsPrior { get; set; }
    }

    // advisor-serve [model=lgbm:PATH|mlp:PATH|preset:PATH|golden] [blend=0.5] [floor=0.15] [deck=防战] [decks=standard-decks.json]
    public static int AdvisorServe(string[] args)
    {
        var options = args.Select(a => a.Split('=', 2)).Where(p => p.Length == 2).ToDictionary(p => p[0], p => p[1]);
        var meta = ExperimentMeta.Load("black-empire");
        string decksFile = options.GetValueOrDefault("decks", "standard-decks.json");
        var decks = LabReadDecks("all", meta, decksFile);
        InstallPool(decks);
        var poolDeckIds = decks.Select(d => "lab:" + d.Label).OrderBy(id => id, StringComparer.Ordinal).ToArray();
        var deckByName = decks.ToDictionary(d => d.Label, StringComparer.Ordinal);

        string modelSpec = options.GetValueOrDefault("model", "golden");
        AdvisorPresetDto preset = null;
        if (modelSpec.StartsWith("preset:", StringComparison.OrdinalIgnoreCase))
        {
            string presetPath = modelSpec["preset:".Length..];
            preset = JsonSerializer.Deserialize<AdvisorPresetDto>(File.ReadAllText(presetPath), AdvisorJsonOpts)
                ?? throw new InvalidOperationException($"Failed to parse preset: {presetPath}");
        }

        string rerankerModelSpec = preset != null
            ? (string.IsNullOrWhiteSpace(preset.Model) ? "golden" : preset.Model)
            : modelSpec;
        IRerankModel reranker = rerankerModelSpec == "golden" ? null : LoadRerankModel(rerankerModelSpec);

        double floor = options.TryGetValue("floor", out var fTxt) ? double.Parse(fTxt, CultureInfo.InvariantCulture) : (preset?.Floor ?? 0.15);
        double blend = options.TryGetValue("blend", out var bTxt) ? double.Parse(bTxt, CultureInfo.InvariantCulture) : (preset?.Blend ?? 0.5);
        string searchSpec = options.GetValueOrDefault("search", preset?.Search ?? "");
        IsMctsConfig mctsCfg = null;
        ActionDeltaEnsemble deltaEns = null;
        string mctsEvStr = "";
        string priorSpec = "";
        if (string.Equals(searchSpec, "ismcts", StringComparison.OrdinalIgnoreCase))
        {
            bool mctsFast = options.TryGetValue("mcts_fast", out var fastTxt)
                ? fastTxt == "1" : preset?.MctsFast ?? true;
            mctsCfg = new IsMctsConfig { FastLeaf = mctsFast };
            mctsCfg.Sims = options.TryGetValue("mcts_sims", out var simsTxt)
                ? int.Parse(simsTxt, CultureInfo.InvariantCulture) : preset?.MctsSims ?? mctsCfg.Sims;
            mctsCfg.CPuct = options.TryGetValue("mcts_cpuct", out var cpuctTxt)
                ? double.Parse(cpuctTxt, CultureInfo.InvariantCulture) : preset?.MctsCpuct ?? mctsCfg.CPuct;
            mctsCfg.MaxMs = options.TryGetValue("mcts_ms", out var msTxt)
                ? int.Parse(msTxt, CultureInfo.InvariantCulture) : preset?.MctsMs ?? mctsCfg.MaxMs;
            mctsEvStr = options.TryGetValue("mcts_ev", out var evTxt) ? evTxt : (preset?.MctsEv ?? "logit");
            mctsCfg.ExpectWinProb = string.Equals(mctsEvStr, "prob", StringComparison.OrdinalIgnoreCase);
            priorSpec = options.TryGetValue("mcts_prior", out var prTxt) ? prTxt : (preset?.MctsPrior ?? "");
            if (!string.IsNullOrWhiteSpace(priorSpec))
                deltaEns = ActionDeltaEnsemble.Load(priorSpec);
        }
        string metaSpec = options.TryGetValue("meta", out var mTxt) ? mTxt : (preset?.Meta ?? "");
        string tfSpec = options.TryGetValue("tf", out var tTxt) ? tTxt : (preset?.Tf ?? "");
        string uniSpec = options.TryGetValue("unistone", out var uTxt) ? uTxt : (preset?.Unistone ?? "");
        string oppUniSpec = options.TryGetValue("opp_unistone", out var ouTxt) ? ouTxt : (preset?.OppUnistone ?? "");
        bool hasMetaSearch = !string.IsNullOrWhiteSpace(metaSpec) || !string.IsNullOrWhiteSpace(uniSpec);
        double tfBlend = options.TryGetValue("tf_blend", out var tbTxt) ? double.Parse(tbTxt, CultureInfo.InvariantCulture) : (preset?.TfBlend ?? 0.6);
        double hMix = options.TryGetValue("hmix", out var hmTxt) ? double.Parse(hmTxt, CultureInfo.InvariantCulture) : (preset?.HMix ?? (hasMetaSearch ? 0.5 : 1.0));
        double nnScale = options.TryGetValue("nscale", out var nsTxt) ? double.Parse(nsTxt, CultureInfo.InvariantCulture) : (preset?.NScale ?? (hasMetaSearch ? 45.0 : 35.0));
        string sreplyStr = options.TryGetValue("sreply", out var srTxt) ? srTxt : (!string.IsNullOrWhiteSpace(preset?.SReply) ? preset.SReply : (hasMetaSearch || !string.IsNullOrWhiteSpace(oppUniSpec) ? "sym" : "1"));
        bool applySearchOnReply = sreplyStr != "0" && !string.Equals(sreplyStr, "off", StringComparison.OrdinalIgnoreCase);
        bool useMetaMull = options.TryGetValue("mull", out var muTxt) ? (muTxt == "1") : (preset?.Mull ?? false);
        string budgetName = options.TryGetValue("budget", out var buTxt) ? buTxt : (!string.IsNullOrWhiteSpace(preset?.Budget) ? preset.Budget : "golden");
        string llmPlanSpec = options.TryGetValue("llm_plan", out var lpTxt) ? lpTxt : (preset?.LlmPlan ?? "");
        LlmPlanBundle llmBundle = string.IsNullOrWhiteSpace(llmPlanSpec) ? null : LlmPlanBundle.Load(llmPlanSpec);

        MetaSearchEnsemble metaEns = string.IsNullOrWhiteSpace(metaSpec) ? null : MetaSearchEnsemble.Load(metaSpec);
        MetaTransformerEnsemble tfEns = string.IsNullOrWhiteSpace(tfSpec) ? null : MetaTransformerEnsemble.Load(tfSpec);
        UniStoneEnsemble uniEns = string.IsNullOrWhiteSpace(uniSpec) ? null : UniStoneEnsemble.Load(uniSpec);
        UniStoneEnsemble oppUniEns = string.IsNullOrWhiteSpace(oppUniSpec) ? null : UniStoneEnsemble.Load(oppUniSpec);
        Func<MetaSample, double, double> finalistScore = tfEns != null ? tfEns.Score : uniEns == null ? null : uniEns.ScoreFinalist;
        Func<FairPlayer, FairPlayer, int, IReadOnlyDictionary<string, int>, IReadOnlyList<FairCard>, IReadOnlyList<string>, double, bool, double> searchHook = null;
        Func<FairBotState, FairFacts, DeckPlanEvaluator, string[], BrainOptions, double> replyHook = null;
        if (metaEns != null)
        {
            (searchHook, replyHook) = metaEns.CreateHooks(hMix, nnScale, sreplyStr);
        }
        else if (uniEns != null)
        {
            (searchHook, replyHook) = uniEns.CreateHooks(hMix, nnScale, sreplyStr);
        }
        // Older advisor callers pass a search-value model path in the same option.
        else if (mctsCfg == null && !string.IsNullOrWhiteSpace(searchSpec)
            && !string.Equals(searchSpec, "beam", StringComparison.OrdinalIgnoreCase))
        {
            searchHook = SearchValueEnsemble.Load(searchSpec).CreateHook(hMix, nnScale, applySearchOnReply);
        }

        var brain = new BrainOptions(replyPrior: ReplyPrior.Inferred, inferenceFloor: floor,
            excludedDecks: LocalDecks.PlayerCoreStarterDecks.Select(d => d.Id));
        var searchBudget = ResolveSearchBudget(budgetName, brain);
        if (metaEns == null && oppUniEns != null)
            replyHook = oppUniEns.CreateHooks(hMix, nnScale, sreplyStr).ReplyHook;

        Console.WriteLine(JsonSerializer.Serialize(new
        {
            status = "ready",
            model = modelSpec,
            meta = metaSpec,
            tf = tfSpec,
            unistone = uniSpec,
            tfBlend,
            mull = useMetaMull,
            budget = budgetName,
            llmPlan = llmPlanSpec,
            search = searchSpec,
            mctsEv = mctsEvStr,
            mctsPrior = priorSpec,
            supportsWinrate = true,
            hmix = hMix,
            nscale = nnScale,
            sreply = sreplyStr,
            blend,
            floor,
            decks = decks.Select(d => d.Label).ToArray()
        }));
        Console.Out.Flush();

        string line;
        while ((line = Console.ReadLine()) != null)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            try
            {
                var req = JsonSerializer.Deserialize<AdvisorRequest>(line, AdvisorJsonOpts);
                if (req == null || req.Type == "ping")
                {
                    Console.WriteLine("{\"ok\":true,\"type\":\"pong\"}");
                    Console.Out.Flush();
                    continue;
                }

                ImportedDeck primary = !string.IsNullOrEmpty(req.DeckCode)
                    ? ImportedDeck.Parse(req.DeckName ?? "Custom", req.DeckCode, meta)
                    : ResolveDeck(deckByName, req.DeckName ?? "防战") ?? decks[0];
                var pilot = BuildCleanGolden(primary, brain, searchBudget);
                var deckPlan = llmBundle?.ForDeck(primary.Label);
                var effSearchHook = deckPlan == null ? searchHook : (searchHook != null
                    ? (FairPlayer own, FairPlayer enemy, int trn, IReadOnlyDictionary<string, int> dk, IReadOnlyList<FairCard> hnd, IReadOnlyList<string> oppPl, double hVal, bool rev) =>
                        searchHook(own, enemy, trn, dk, hnd, oppPl, hVal, rev) + deckPlan.ScoreState(own, enemy, trn, dk, hnd)
                    : (FairPlayer own, FairPlayer enemy, int trn, IReadOnlyDictionary<string, int> dk, IReadOnlyList<FairCard> hnd, IReadOnlyList<string> oppPl, double hVal, bool rev) =>
                        hVal + deckPlan.ScoreState(own, enemy, trn, dk, hnd));
                Func<string, string, double> effDisc = deckPlan == null ? null : deckPlan.ScoreDiscover;

                var inferPosterior = (AdvisorRequest liveReq) =>
                    DeckInference.Posterior(ParseCardClass(liveReq.EnemyHero.Class), liveReq.OppPlayed, brain.ExcludedDecks)
                        .OrderByDescending(p => p.Value).Take(3)
                        .Select(p => new { deck = p.Key.StartsWith("lab:") ? p.Key[4..] : p.Key, prob = Math.Round(p.Value, 3) })
                        .ToArray();

                double[] BuildAdviseTemporal(double topPosteriorProb)
                {
                    if (req.Temporal12 != null) return req.Temporal12;
                    var temporal = new double[12];
                    temporal[11] = topPosteriorProb;
                    return temporal;
                }

                int LiveSeed(Game liveGame) => unchecked(9173 * liveGame.Turn + req.OwnHand.Length * 37 + 17);

                FairBotState BuildLiveView(AdvisorRequest liveReq, Game liveGame, int liveSeed)
                {
#if ENGINE_SOURCE
                    Dictionary<string, int> explicitDeck = null;
                    if (liveReq.OwnDeckRemaining != null && liveReq.OwnDeckRemaining.Length > 0)
                    {
                        explicitDeck = new Dictionary<string, int>(StringComparer.Ordinal);
                        foreach (var rawId in liveReq.OwnDeckRemaining)
                        {
                            var cardId = rawId?.Trim();
                            if (string.IsNullOrEmpty(cardId)) continue;
                            explicitDeck[cardId] = explicitDeck.GetValueOrDefault(cardId) + 1;
                        }
                    }
                    if (explicitDeck?.Count > 0)
                    {
                        return FairBotState.Create(liveGame, liveGame.Player1.PlayerId, liveSeed, LabDeckStyles.StyleFor(LabArchetype(primary)), new FairOptions
                        {
                            RemoveOpponentSecrets = true,
                            ShowOwnCarriedCards = pilot.Profile.Fixes.On("carried-cards"),
                            ShowPublicCaptures = pilot.Profile.Fixes.On("death-value") && pilot.Profile.Fixes.On("death-held"),
                            FallbackEvaluator = DeckPlanEvaluator.ForFallback(pilot.Plan, pilot.Profile),
                            TrackOwnDeck = true,
                            MaterializeOwnDeckTriggers = true,
                            ExplicitOwnDeck = explicitDeck
                        });
                    }
#endif
                    return pilot.Options.FairViewFactory(liveGame, liveGame.Player1.PlayerId, liveSeed, LabDeckStyles.StyleFor(LabArchetype(primary)));
                }

                double? TryNeuralLogit(FairBotState state, string[] oppPlayed, double[] temporal12)
                {
                    if (metaEns == null && uniEns == null) return null;
                    var sample = ExtractMetaSample(state, oppPlayed, 1, primary.Label, "", 0.0, 0.0, 1, 0, temporal12);
                    return metaEns?.PredictLogit(sample) ?? uniEns.FastPredict(sample);
                }

                static double LogitToProb(double logit) => 1.0 / (1.0 + Math.Exp(-Math.Clamp(logit, -20.0, 20.0)));

                if (req.Type == "mulligan")
                {
                    var oppCls = ParseCardClass(req.OpponentClass);
                    var offered = req.Offered.Select(c => new MulliganCard(c.EntityId, c.CardId, c.Cost)).ToArray();
                    var deckIds = primary.Main.Select(c => c.Id).ToArray();
                    int mullSeed = unchecked(131 * offered.Length + (req.HasCoin ? 7 : 3));
                    Func<string, bool, double> mullBonus = deckPlan != null ? deckPlan.MulliganBonus : null;
                    IReadOnlyList<int> recommended;
                    if (useMetaMull && uniEns != null)
                        recommended = uniEns.ChooseMulligan(offered, req.HasCoin, deckIds, primary.Hero.Class, oppCls, mullSeed, 16, mullBonus);
                    else if (useMetaMull && metaEns != null)
                        recommended = metaEns.ChooseMulligan(offered, req.HasCoin, deckIds, primary.Hero.Class, oppCls, mullSeed, 16, mullBonus);
                    else
                        recommended = pilot.Mulligan(new MulliganView(offered, req.HasCoin, deckIds, oppCls));
                    var keeps = new HashSet<int>(recommended);
                    Console.WriteLine(JsonSerializer.Serialize(new
                    {
                        ok = true,
                        type = "mulligan",
                        keep = req.Offered.Where(c => keeps.Contains(c.EntityId)).Select(c => new { c.EntityId, c.CardId, c.Cost }).ToArray(),
                        replace = req.Offered.Where(c => !keeps.Contains(c.EntityId)).Select(c => new { c.EntityId, c.CardId, c.Cost }).ToArray()
                    }));
                    Console.Out.Flush();
                    continue;
                }

                if (req.Type == "choose")
                {
                    static double ChooseWinProb(double score, bool lethal) => lethal ? 1.0 : IsMctsPlanner.ScoreToWinProb(score);

                    var swC = Stopwatch.StartNew();
                    var optList = req.ChoiceOptions ?? [];
                    bool isTargetChoice = string.Equals(req.ChoiceType, "TARGET", StringComparison.OrdinalIgnoreCase);
                    if (isTargetChoice)
                    {
                        var targetScored = new List<(LiveHandCardDto Opt, double Score, bool Lethal)>();
                        foreach (var opt in optList)
                        {
                            var ids = new Dictionary<int, int>();
                            var targetGame = BuildLiveSnapshot(req, meta, [], out _, ids);
                            if (!TrySimulateTargetChoice(targetGame, ids, opt.EntityId, req.ChoiceSource, req.ChoiceEffect, req.ChoiceSourceEntityId))
                                throw new InvalidOperationException($"Could not resolve target entity {opt.EntityId}.");
                            bool win = targetGame.State == State.COMPLETE && targetGame.Player1.PlayState == PlayState.WON;
                            var targetView = BuildLiveView(req, targetGame, LiveSeed(targetGame));
                            double score = win ? 1_000_000 : TryNeuralLogit(targetView, req.OppPlayed, req.Temporal12)
                                ?? (-targetGame.Player2.Hero.Health - targetGame.Player2.Hero.Armor);
                            targetScored.Add((opt, score, win));
                        }
                        var targetOrdered = targetScored.OrderByDescending(x => x.Lethal).ThenByDescending(x => x.Score).ToArray();
                        double targetTop = targetOrdered.Length == 0 ? 0 : targetOrdered[0].Score;
                        swC.Stop();
                        Console.WriteLine(JsonSerializer.Serialize(new
                        {
                            ok = true, type = "choose", model = modelSpec, source = req.ChoiceSource ?? "",
                            elapsedMs = swC.ElapsedMilliseconds,
                            winProb = targetOrdered.Length > 0 && targetOrdered[0].Lethal ? 1.0 : ChooseWinProb(targetTop, false),
                            options = targetOrdered.Select((x, idx) => new
                            {
                                entityId = x.Opt.EntityId, cardId = x.Opt.CardId, cost = x.Opt.Cost,
                                score = Math.Round(x.Score, 4), delta = Math.Round(x.Score - targetTop, 4),
                                winProb = x.Lethal ? 1.0 : ChooseWinProb(x.Score, false),
                                winrateDelta = x.Lethal ? 1.0 - (targetOrdered[0].Lethal ? 1.0 : ChooseWinProb(targetTop, false)) : 0.0,
                                lethal = x.Lethal, recommended = idx == 0
                            }).ToArray()
                        }));
                        Console.Out.Flush();
                        continue;
                    }
                    bool isArchaedas = string.Equals(req.ChoiceSource, "BE_055", StringComparison.OrdinalIgnoreCase);
                    if (isArchaedas)
                    {
                        var archScored = new List<(LiveHandCardDto Opt, double Score, double AvgDelta, bool Lethal)>();
                        var archWarnings = new List<string>();
                        DeckPlanEvaluator.NeuralSearchOverride = effSearchHook;
                        DeckPlanEvaluator.LlmDiscoverOverride = effDisc;
                        ReplyModel.NeuralReplyPolicyEval = replyHook;
                        try
                        {
                            for (int oi = 0; oi < optList.Length; oi++)
                            {
                                var opt = optList[oi];
                                var (sc, avgD, lethal) = ScoreArchaedasOption(req, opt, meta, primary, pilot, oi, archWarnings);
                                archScored.Add((opt, sc, avgD, lethal));
                            }
                        }
                        finally { ReplyModel.NeuralReplyPolicyEval = null; DeckPlanEvaluator.LlmDiscoverOverride = null; DeckPlanEvaluator.NeuralSearchOverride = null; }
                        var archOrdered = archScored.OrderByDescending(x => x.Lethal).ThenByDescending(x => x.Score).ToList();
                        double archTop = archOrdered.Count > 0 ? archOrdered[0].Score : 0;
                        double archTopProb = ChooseWinProb(archTop, archOrdered.FirstOrDefault().Lethal);
                        swC.Stop();

                        Console.WriteLine(JsonSerializer.Serialize(new
                        {
                            ok = true,
                            type = "choose",
                            model = modelSpec,
                            source = req.ChoiceSource ?? "",
                            elapsedMs = swC.ElapsedMilliseconds,
                            winProb = Math.Round(archTopProb, 4),
                            warnings = archWarnings.Distinct().ToArray(),
                            options = archOrdered.Select((x, idx) =>
                            {
                                double optProb = ChooseWinProb(x.Score, x.Lethal);
                                return new
                                {
                                    entityId = x.Opt.EntityId,
                                    cardId = x.Opt.CardId,
                                    cost = x.Opt.Cost,
                                    score = Math.Round(x.Score, 1),
                                    delta = Math.Round(x.Score - archTop, 1),
                                    winProb = Math.Round(optProb, 4),
                                    winrateDelta = Math.Round(optProb - archTopProb, 4),
                                    lethal = x.Lethal,
                                    recommended = idx == 0
                                };
                            }).ToArray()
                        }));
                        Console.Out.Flush();
                        continue;
                    }

                    bool isDarkGiftDiscover = string.Equals(req.ChoiceSource, "EDR_102t", StringComparison.OrdinalIgnoreCase);
                    bool isAdaptChoice = TryResolveAdaptChoice(req.OwnBoard, req, optList, out var adaptSource);

                    var evals = new List<(LiveHandCardDto Opt, double TacticalVal, FairBotState EndState, bool Lethal, List<string> Warns)>();
                    for (int oi = 0; oi < optList.Length; oi++)
                    {
                        var opt = optList[oi];
                        var wOpt = new List<string>();
                        AdvisorRequest optReq;
                        Game gOpt;
                        if (isAdaptChoice)
                        {
                            optReq = req;
                            gOpt = BuildAdaptChoiceSnapshot(req, adaptSource, opt, meta, wOpt);
                        }
                        else
                        {
                            optReq = BuildPostChoiceRequest(req, opt, isDarkGiftDiscover);
                            gOpt = BuildLiveSnapshot(optReq, meta, wOpt, out _);
                        }
                        int seedC = unchecked(9173 * gOpt.Turn + optReq.OwnHand.Length * 37 + oi * 13 + 17);
                        var viewC = pilot.Options.FairViewFactory(gOpt, gOpt.Player1.PlayerId, seedC, LabDeckStyles.StyleFor(LabArchetype(primary)));
                        double tVal = 0;
                        FairBotState endState = viewC;
                        bool isLethal = false;
                        if (viewC.Actions.Length > 0)
                        {
                            TurnLine bestLine = null;
                            TurnPlannerJob.FinalistSelector = (root, candidates, played) =>
                            {
                                var ranked = TurnLine.Rank(candidates).ToList();
                                bestLine = ranked.Count > 0 ? ranked[0] : null;
                                return bestLine;
                            };
                            DeckPlanEvaluator.NeuralSearchOverride = effSearchHook;
                            DeckPlanEvaluator.LlmDiscoverOverride = effDisc;
                            ReplyModel.NeuralReplyPolicyEval = replyHook;
                            try
                            {
                                var dec = pilot.Decide(viewC, new GoldenContext(gOpt.Turn, 0, seedC, pilot.Profile, new GoldenPublicInputs(req.OppPlayed)));
                                tVal = dec.Value;
                                isLethal = pilot.LastLethal == LethalOutcome.Found || tVal >= 999000;
                                if (bestLine?.State != null) endState = bestLine.State;
                            }
                            finally { ReplyModel.NeuralReplyPolicyEval = null; DeckPlanEvaluator.LlmDiscoverOverride = null; DeckPlanEvaluator.NeuralSearchOverride = null; TurnPlannerJob.FinalistSelector = null; }
                        }
                        evals.Add((opt, tVal, endState, isLethal, wOpt));
                    }

                    double bestReplyC = evals.Count > 0 ? evals.Max(e => e.TacticalVal) : 0;
                    // If all options are unplayable this turn (e.g. 0 mana left right after playing Discover source),
                    // or evaluating Dark Gift payoffs (whose bonus stats/keywords matter on play), run a fast next-turn probe.
                    bool allTied = evals.Count > 1 && (evals.Max(e => e.TacticalVal) - evals.Min(e => e.TacticalVal)) < 0.05;
                    var nextTurnBonus = new double[evals.Count];
                    bool probeNextTurn = (allTied && !isAdaptChoice) || isDarkGiftDiscover;
                    if (probeNextTurn)
                    {
                        for (int oi = 0; oi < evals.Count; oi++)
                        {
                            var opt = evals[oi].Opt;
                            var probeReq = BuildChoiceProbeRequest(req, opt);
                            var gProbe = BuildLiveSnapshot(probeReq, meta, new List<string>(), out _);
                            int seedP = unchecked(4111 * gProbe.Turn + oi * 19 + 7);
                            var viewP = pilot.Options.FairViewFactory(gProbe, gProbe.Player1.PlayerId, seedP, LabDeckStyles.StyleFor(LabArchetype(primary)));
                            if (viewP.Actions.Length > 0)
                            {
                                DeckPlanEvaluator.NeuralSearchOverride = effSearchHook;
                                DeckPlanEvaluator.LlmDiscoverOverride = effDisc;
                                ReplyModel.NeuralReplyPolicyEval = replyHook;
                                try
                                {
                                    var decP = pilot.Decide(viewP, new GoldenContext(gProbe.Turn, 0, seedP, pilot.Profile, new GoldenPublicInputs(req.OppPlayed)));
                                    bool isSweetDreams = isDarkGiftDiscover && string.Equals(opt.DarkGiftCardId, "EDR_100t8", StringComparison.OrdinalIgnoreCase);
                                    nextTurnBonus[oi] = decP.Value - (isSweetDreams ? 5.5 : 0.0);
                                }
                                finally { ReplyModel.NeuralReplyPolicyEval = null; DeckPlanEvaluator.LlmDiscoverOverride = null; DeckPlanEvaluator.NeuralSearchOverride = null; }
                            }
                        }
                    }

                    var scored = new List<(LiveHandCardDto Opt, double Score, double TacticalVal, bool Lethal)>();
                    for (int oi = 0; oi < evals.Count; oi++)
                    {
                        var ev = evals[oi];
                        double baseVal = isDarkGiftDiscover && !allTied
                            ? (0.35 * ev.TacticalVal + 0.65 * nextTurnBonus[oi])
                            : (probeNextTurn ? nextTurnBonus[oi] : ev.TacticalVal);
                        double sc = baseVal;
                        if (!ev.Lethal && (reranker != null || finalistScore != null) && ev.EndState != null && evals.Count > 1)
                        {
                            double rr = finalistScore != null
                                ? finalistScore(ExtractMetaSample(ev.EndState, req.OppPlayed, 1, primary.Label, "", ev.TacticalVal, bestReplyC, evals.Count, oi, req.Temporal12), tfBlend) * 100.0
                                : reranker.Score(ExtractRerankSample(ev.EndState, ev.TacticalVal, bestReplyC, evals.Count, oi, req.OppPlayed, primary, poolDeckIds, brain), blend) * 100.0;
                            sc = probeNextTurn ? (0.7 * baseVal + 0.3 * rr) : rr;
                        }
                        scored.Add((ev.Opt, sc, ev.TacticalVal, ev.Lethal));
                    }
                    var ordered = scored.OrderByDescending(x => x.Lethal).ThenByDescending(x => x.Score).ToList();
                    double topSc = ordered.Count > 0 ? ordered[0].Score : 0;
                    double topProb = ChooseWinProb(topSc, ordered.FirstOrDefault().Lethal);
                    swC.Stop();

                    Console.WriteLine(JsonSerializer.Serialize(new
                    {
                        ok = true,
                        type = "choose",
                        model = modelSpec,
                        source = req.ChoiceSource ?? "",
                        elapsedMs = swC.ElapsedMilliseconds,
                        winProb = Math.Round(topProb, 4),
                        options = ordered.Select((x, idx) =>
                        {
                            double optProb = ChooseWinProb(x.Score, x.Lethal);
                            return new
                            {
                                entityId = x.Opt.EntityId,
                                cardId = x.Opt.CardId,
                                cost = x.Opt.Cost,
                                score = Math.Round(x.Score, 1),
                                delta = Math.Round(x.Score - topSc, 1),
                                winProb = Math.Round(optProb, 4),
                                winrateDelta = Math.Round(optProb - topProb, 4),
                                lethal = x.Lethal,
                                recommended = idx == 0
                            };
                        }).ToArray()
                    }));
                    Console.Out.Flush();
                    continue;
                }

                if (string.Equals(req.Type, "winrate", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(req.Type, "evaluate", StringComparison.OrdinalIgnoreCase))
                {
                    var swW = Stopwatch.StartNew();
                    var warningsW = new List<string>();
                    var gameW = BuildLiveSnapshot(req, meta, warningsW, out _);
                    var posteriorW = inferPosterior(req);
                    var viewW = BuildLiveView(req, gameW, LiveSeed(gameW));
                    var temporalW = BuildAdviseTemporal(posteriorW.FirstOrDefault()?.prob ?? 0.0);
                    double? neuralLogit = TryNeuralLogit(viewW, req.OppPlayed, temporalW);
                    double? neuralWinProb = neuralLogit.HasValue ? LogitToProb(neuralLogit.Value) : (double?)null;
                    double winProb = neuralWinProb ?? 0.5;
                    string source = neuralWinProb.HasValue ? "value_net" : "fallback";
                    swW.Stop();

                    Console.WriteLine(JsonSerializer.Serialize(new
                    {
                        ok = true,
                        type = "winrate",
                        model = modelSpec,
                        elapsedMs = swW.ElapsedMilliseconds,
                        winProb = Math.Round(winProb, 4),
                        neuralWinProb = neuralWinProb.HasValue ? Math.Round(neuralWinProb.Value, 4) : (double?)null,
                        logit = neuralLogit.HasValue ? Math.Round(neuralLogit.Value, 4) : (double?)null,
                        source,
                        posterior = posteriorW,
                        warnings = warningsW.Distinct().ToArray()
                    }));
                    Console.Out.Flush();
                    continue;
                }

                // Live turn advice
                var sw = Stopwatch.StartNew();
                var warnings = new List<string>();
                var liveIds = new Dictionary<int, int>();
                var game = BuildLiveSnapshot(req, meta, warnings, out var entityLabels, liveIds);
                var posterior = inferPosterior(req);
                double[] AdviseTemporal() => BuildAdviseTemporal(posterior.FirstOrDefault()?.prob ?? 0.0);

                if (mctsCfg == null && game.Turn <= 2 && game.Player1.SecretZone.ModernQuests.Count == 0)
                {
                    var openingQuestTask = game.Player1.Options().FirstOrDefault(t =>
                        t.PlayerTaskType == PlayerTaskType.PLAY_CARD && QuestValue.IsQuest(t.Source?.Card.Id));
                    if (openingQuestTask != null)
                    {
                        double? questNeuralLogit = metaEns == null ? null
                            : TryNeuralLogit(BuildLiveView(req, game, LiveSeed(game)), req.OppPlayed, AdviseTemporal());
                        double? questNeuralWinProb = questNeuralLogit.HasValue ? LogitToProb(questNeuralLogit.Value) : (double?)null;
                        sw.Stop();
                        var qStep = DescribeStep(game, BotAction.From(openingQuestTask), entityLabels, liveIds);
                        const double questScore = 100.0;
                        double questWinProb = Math.Round(IsMctsPlanner.ScoreToWinProb(questScore), 4);
                        Console.WriteLine(JsonSerializer.Serialize(new
                        {
                            ok = true,
                            type = "advise",
                            lethal = false,
                            rerankerChanged = false,
                            drawFirstReordered = false,
                            model = modelSpec,
                            elapsedMs = sw.ElapsedMilliseconds,
                            nodes = 0,
                            line = new[] { qStep },
                            candidates = new[] { new { step = qStep, score = questScore, delta = 0.0, winProb = questWinProb, winrateDelta = 0.0 } },
                            winProb = questWinProb,
                            neuralWinProb = questNeuralWinProb.HasValue ? Math.Round(questNeuralWinProb.Value, 4) : (double?)null,
                            neuralLogit = questNeuralLogit.HasValue ? Math.Round(questNeuralLogit.Value, 4) : (double?)null,
                            posterior,
                            warnings = warnings.Distinct().ToArray()
                        }));
                        Console.Out.Flush();
                        continue;
                    }
                }

                bool rerankerChanged = false;
                TurnPlannerJob.FinalistSelector = mctsCfg != null ? null : (root, candidates, played) =>
                {
                    var ranked = TurnLine.Rank(candidates).ToList();
                    if (ranked.Count == 0) return null;
                    var goldenBest = ranked[0];
                    if (goldenBest.Value >= 999000 || goldenBest.Survival.HasValue) return goldenBest;
                    var safe = ranked.Where(n => !n.Survival.HasValue && Math.Abs(n.Value) < 999000 && n.State != null).ToList();
                    if (game.Turn <= 6 && safe.Count > 1 && root.Facts.Own.Quests.Count == 0 && safe[0].State.Facts.Own.Quests.Count == 0)
                    {
                        var questSafe = safe.Where(n => n.State.Facts.Own.Quests.Count > 0).ToList();
                        if (questSafe.Count > 0 && (safe[0].Value - questSafe[0].Value) < 25.0)
                            safe = questSafe;
                    }
                    if (safe.Count == 0) return goldenBest;
                    if (reranker == null && finalistScore == null) return safe[0];
                    if (safe.Count == 1)
                    {
                        rerankerChanged = !ReferenceEquals(safe[0], goldenBest);
                        return safe[0];
                    }

                    double bestReply = safe[0].Value;
                    var adviseT12 = AdviseTemporal();
                    int chosenIdx = 0;
                    double bestScore = double.NegativeInfinity;
                    for (int i = 0; i < safe.Count; i++)
                    {
                        double sc = finalistScore != null
                            ? finalistScore(ExtractMetaSample(safe[i].State, played, 1, primary.Label, "", safe[i].Value, bestReply, safe.Count, i, adviseT12), tfBlend)
                            : reranker.Score(ExtractRerankSample(safe[i].State, safe[i].Value, bestReply, safe.Count, i, played, primary, poolDeckIds, brain), blend);
                        if (sc > bestScore) { bestScore = sc; chosenIdx = i; }
                    }
                    rerankerChanged = chosenIdx != 0 || !ReferenceEquals(safe[chosenIdx], goldenBest);
                    return safe[chosenIdx];
                };

                GoldenDecision decision = null;
                IsMctsResult mctsRes = null;
                FairBotState view;
                double? rootNeuralLogit;
                IReadOnlyList<BotAction> fullLine;
                try
                {
                    int seed = LiveSeed(game);
                    DeckPlanEvaluator.NeuralSearchOverride = effSearchHook;
                    DeckPlanEvaluator.LlmDiscoverOverride = effDisc;
                    ReplyModel.NeuralReplyPolicyEval = replyHook;
                    view = BuildLiveView(req, game, seed);
                    rootNeuralLogit = TryNeuralLogit(view, req.OppPlayed, AdviseTemporal());
                    if (req.Debug)
                    {
                        Console.Error.WriteLine("[DEBUG] rawOpts=" + string.Join(", ", game.Player1.Options().Select(o => $"{o.PlayerTaskType}:{o.Source?.Card.Id}(id={o.Source?.Id},c={o.Source?.Cost},s1={o.Source?[GameTag.TAG_SCRIPT_DATA_NUM_1]})->{o.Target?.Card.Id}(dmg={(o.Target as Character)?.Damage})")));
                        Console.Error.WriteLine("[DEBUG] viewActs=" + string.Join(", ", view.Actions.Select(a => $"{a.Type}:{a.Source}->{a.Target}")));
                        Console.Error.WriteLine("[DEBUG] p1Hand=" + string.Join(", ", game.Player1.HandZone.Select(h => $"{h.Card.Id}(c={h.Cost},s1={h[GameTag.TAG_SCRIPT_DATA_NUM_1]},play={h.IsPlayableByPlayer})")));
                        Console.Error.WriteLine("[DEBUG] p2Board=" + string.Join(", ", game.Player2.BoardZone.Select(m => $"{m.Card.Id}(hp={m.Health},base={m.BaseHealth},dmg={m.Damage},zone={m.Zone?.Type})")));
                    }
                    if (view.Actions.Length == 0)
                        throw new InvalidOperationException($"Empty actions: state={game.State} step={game.Step} cur={game.CurrentPlayer?.PlayerId} p1={game.Player1.PlayerId} rawOpts={game.Player1.Options().Count} canExpand={view.CanExpand} hand={game.Player1.HandZone.Count}");
                    var context = new GoldenContext(game.Turn, 0, seed, pilot.Profile, new GoldenPublicInputs(req.OppPlayed));
                    if (mctsCfg != null)
                    {
                        mctsRes = IsMctsPlanner.PlanTurn(view, pilot, context, mctsCfg, tfEns, tfBlend, AdviseTemporal(),
                            policyPriorHook: deltaEns != null
                                ? (st, acts) => deltaEns.ScoreActions(st, acts, context.PublicInputs?.OpponentPlayed)
                                : uniEns == null ? null : (st, acts) => uniEns.ScoreActions(st, acts, context.PublicInputs?.OpponentPlayed),
                            uniEns: uniEns);
                        fullLine = mctsRes.BestLine;
                    }
                    else
                    {
                        decision = pilot.Decide(view, context);
                        fullLine = pilot.LastLine != null && pilot.LastLine.Count > 0 && pilot.LastLine[0].Equals(decision.Action)
                            ? pilot.LastLine : new[] { decision.Action };
                    }
                }
                finally { ReplyModel.NeuralReplyPolicyEval = null; DeckPlanEvaluator.LlmDiscoverOverride = null; DeckPlanEvaluator.NeuralSearchOverride = null; TurnPlannerJob.FinalistSelector = null; }
                sw.Stop();

                bool adviseLethal = mctsRes?.LethalFound ?? (pilot.LastLethal == LethalOutcome.Found || decision.Value >= 999000);
                bool drawFirstReordered = false;
                if (mctsRes == null && !adviseLethal && fullLine.Count >= 2)
                    fullLine = HoistInfoGainActions(game, fullLine, out drawFirstReordered);

                double topVal = mctsRes?.RootRawScore ?? decision.Value;
                double topWinProb = IsMctsPlanner.ScoreToWinProb(topVal);
                double? rootNeuralWinProb = rootNeuralLogit.HasValue ? LogitToProb(rootNeuralLogit.Value) : (double?)null;
                var altList = new List<object>();
                if (drawFirstReordered && fullLine.Count > 0)
                {
                    altList.Add(new
                    {
                        step = DescribeStep(game, fullLine[0], entityLabels, liveIds),
                        score = Math.Round(topVal, 1),
                        delta = 0.0,
                        winProb = Math.Round(topWinProb, 4),
                        winrateDelta = 0.0
                    });
                }
                IEnumerable<KeyValuePair<BotAction, double>> candidates = mctsRes != null
                    ? mctsRes.Candidates
                    : (decision.Candidates ?? Array.Empty<KeyValuePair<BotAction, double>>()).OrderByDescending(p => p.Value);
                foreach (var p in candidates)
                {
                    if (drawFirstReordered && fullLine.Count > 0 && p.Key.Equals(fullLine[0])) continue;
                    double cProb = IsMctsPlanner.ScoreToWinProb(p.Value);
                    altList.Add(new
                    {
                        step = DescribeStep(game, p.Key, entityLabels, liveIds),
                        score = Math.Round(p.Value, 1),
                        delta = Math.Round(p.Value - topVal, 1),
                        winProb = Math.Round(cProb, 4),
                        winrateDelta = Math.Round(cProb - topWinProb, 4)
                    });
                    if (altList.Count >= 3) break;
                }

                var response = new
                {
                    ok = true,
                    type = "advise",
                    lethal = adviseLethal,
                    rerankerChanged,
                    drawFirstReordered,
                    model = modelSpec,
                    elapsedMs = sw.ElapsedMilliseconds,
                    nodes = mctsRes?.Simulations ?? decision.Nodes,
                    line = mctsRes == null ? DescribeLine(game, fullLine, entityLabels, liveIds, 12)
                        : DescribeLine(view, fullLine, entityLabels, liveIds),
                    candidates = altList.ToArray(),
                    winProb = Math.Round(topWinProb, 4),
                    neuralWinProb = rootNeuralWinProb.HasValue ? Math.Round(rootNeuralWinProb.Value, 4) : (double?)null,
                    neuralLogit = rootNeuralLogit.HasValue ? Math.Round(rootNeuralLogit.Value, 4) : (double?)null,
                    posterior,
                    warnings = warnings.Distinct().ToArray()
                };
                if (mctsRes == null)
                    Console.WriteLine(JsonSerializer.Serialize(response));
                else
                {
                    var result = JsonSerializer.SerializeToNode(response).AsObject();
                    result["search"] = "ismcts";
                    result["mctsSims"] = mctsRes.Simulations;
                    result["mctsUniqueEot"] = mctsRes.UniqueEotEvals;
                    result["mctsCacheHits"] = mctsRes.CacheHits;
                    result["rootPolicy"] = JsonSerializer.SerializeToNode(mctsRes.RootPolicy.Take(8).Select(entry =>
                    {
                        double cProb = IsMctsPlanner.ScoreToWinProb(entry.MeanRawScore);
                        return new
                        {
                            actionKey = entry.ActionKey,
                            visits = entry.Visits,
                            meanRawScore = entry.MeanRawScore,
                            meanNormValue = entry.MeanNormValue,
                            prior = entry.Prior,
                            winProb = Math.Round(cProb, 4),
                            winrateDelta = Math.Round(cProb - topWinProb, 4)
                        };
                    }));
                    Console.WriteLine(result.ToJsonString());
                }
                Console.Out.Flush();
            }
            catch (Exception error)
            {
                Console.Error.WriteLine(error.ToString());
                Console.WriteLine(JsonSerializer.Serialize(new
                {
                    ok = false,
                    error = $"{error.GetType().Name}: {error.Message}"
                }));
                Console.Out.Flush();
            }
        }
        return 0;
    }

    // Quick self-test of LiveSnapshotBuilder + GoldenPilot + Reranker
    public static int AdvisorTest(string[] args)
    {
        var sampleReq = new AdvisorRequest
        {
            Type = "advise",
            DeckName = "防战",
            Turn = 6,
            WeWentFirst = true,
            OwnHero = new LiveHeroDto { Class = "WARRIOR", BaseHealth = 30, Damage = 8, Armor = 4, BaseMana = 6, UsedMana = 0, MaxMana = 15, HeroPowerId = "HERO_01bp", HeroPowerCost = 2 },
            EnemyHero = new LiveHeroDto { Class = "WARRIOR", BaseHealth = 30, Damage = 2, Armor = 0, BaseMana = 5, UsedMana = 0, MaxMana = 15 },
            OwnHand = [
                new LiveHandCardDto { EntityId = 10, CardId = "CORE_EX1_606", Cost = 2 }, // Shield Block
                new LiveHandCardDto { EntityId = 11, CardId = "CORE_EX1_391", Cost = 1 }, // Slam
                new LiveHandCardDto { EntityId = 12, CardId = "BE_557", Cost = 6, Attack = 6, Health = 6 }, // Setesh
                new LiveHandCardDto { EntityId = 13, CardId = "CORE_CFM_790", Cost = 2, Attack = 2, Health = 6 } // Dirty Rat
            ],
            OwnBoard = [],
            EnemyBoard = [
                new LiveBoardEntityDto { EntityId = 20, CardId = "CAP_104", Cost = 2, Attack = 2, Health = 3, NumTurnsInPlay = 1 },
                new LiveBoardEntityDto { EntityId = 21, CardId = "CAP_106", Cost = 5, Attack = 4, Health = 5, NumTurnsInPlay = 1 }
            ],
            OwnDeckRemaining = ["CATA_581", "EDR_000", "JAIL_384", "BE_009", "TIME_715", "CATA_585", "BE_572"],
            EnemyHandCount = 4,
            EnemyDeckCount = 20,
            OppPlayed = ["CAP_105", "CAP_104", "CAP_106", "CAP_103"]
        };
        var json = JsonSerializer.Serialize(sampleReq);
        Console.SetIn(new StringReader(json + "\n"));
        return AdvisorServe(args);
    }
}
