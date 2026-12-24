using System.Text.Json;
using System.Text.RegularExpressions;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private sealed record SrbRenderedState(int Turn, bool CurrentPlayerIsOwn, bool IsTerminal,
        string TerminalOutcome, object Own, object Opponent);
    private sealed record SrbRenderedCandidate(int CandId, string[] Actions, int? UnspentManaAtEndOfTurn,
        SrbRenderedState EndState);
    private sealed record SrbRenderedCard(string CardId, string Name);
    private sealed record SrbRenderedCount(string CardId, string Name, int Count);

    public static int AutoStoneSrbRender(string[] args)
    {
        using var v5Guard = V5PathGuard.Forbid();
        var options = V7Options(args);
        options.TryAdd("workers", "8");
        int maxCandidates = SrbPositive(options, "max_candidates", 4);
        int limit = SrbPositive(options, "limit", int.MaxValue);
        SrbShard(options);
        SrbRenderPaths(options, outputRequired: true);
        var run = new AutoRun(options, seeds: 1);
        return SrbProcess(options, run, root =>
        {
            var position = SrbReplayRoot(root, run);
            // Preserve explicit null fields through SrbProcess's shared JSON writer.
            return JsonSerializer.SerializeToElement(SrbRenderRoot(root, position, maxCandidates));
        }, limit);
    }

    private static string SrbRenderPaths(Dictionary<string, string> options, bool outputRequired)
    {
        string input = Path.GetFullPath(V7Required(options, "in"));
        if (outputRequired || options.ContainsKey("out"))
        {
            string output = Path.GetFullPath(V7Required(options, "out"));
            if (string.Equals(input, output, StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException("SRB input and output must be separate files.");
        }
        return input;
    }

    private sealed class SrbRenderCards
    {
        private readonly SortedSet<string> ids = new(StringComparer.Ordinal);
        public string[] Ids => ids.ToArray();

        public string Name(string id)
        {
            if (string.IsNullOrEmpty(id)) return "";
            if (id == "UNKNOWN_SECRET") return id;
            ids.Add(id);
            return TryCard(id)?.Name ?? id;
        }

        public SrbRenderedCard Card(string id) => new(id, Name(id));
        public SrbRenderedCount Count(string id, int count) => new(id, Name(id), count);
        public Dictionary<string, string> Fallbacks() => ids.ToDictionary(id => id, SrbRenderFallback, StringComparer.Ordinal);
    }

    private sealed record SrbRenderedRoot(string RootId, int Seed, int Seat, int Turn, string TurnBucket,
        string OwnClass, string OppClass, SrbRenderedState StartState, object[] RecentEvents,
        SrbRenderedCandidate[] Candidates, string[] ReferencedCardIds, Dictionary<string, string> CardFallbacks);

    private static SrbRenderedRoot SrbRenderRoot(SrbRootRecord root, SrbPosition position, int maxCandidates,
        Action<SrbCandidate, SrbRenderedCandidate, SrbEndpoint> onCandidate = null)
    {
        var cards = new SrbRenderCards();
        var startView = SrbFair(position.Game, root.Seat, Salt(root.Seed, root.StepIndex, 0), position.Trace.Ledger(root.Seat));
        var start = SrbRenderSnapshot(startView, root.Seat, cards);
        var recent = position.Trace.Log(root.Seat).Recent().TakeLast(16).Select(ev =>
        {
            // Opening deck effects and private-zone targets lack visibility metadata in the event log.
            string source = !ev.IsOwn && ev.EventType == AutoStartOfGameEventType ? "" : ev.SourceCardId;
            string target = ev.TargetSide is 5 or 6 ? "" : ev.TargetCardId;
            if (source == "UNKNOWN_SECRET") target = "";
            return new
            {
                ev.Turn, Side = ev.IsOwn ? "Own" : "Opp", Action = SrbRenderActionName(ev.EventType),
                SourceCardId = source, SourceName = cards.Name(source), TargetCardId = target,
                TargetName = cards.Name(target), TargetSide = SrbRenderTargetSide(ev.TargetSide)
            };
        }).ToArray();
        var rendered = root.Candidates.Take(maxCandidates).Select(candidate =>
        {
            var actions = new List<string>(candidate.ActionSteps.Length);
            var endpoint = SrbFollowTurn(position, root.Seat, root.StepIndex, (game, _, index, legal) =>
            {
                int selected = candidate.ActionSteps[index];
                if ((uint)selected < (uint)legal.Count)
                    actions.Add(SrbRenderTask(game, root.Seat, legal[selected], cards));
                return selected;
            }, candidate.ActionSteps.Length);
            if (endpoint == null || SrbPlanKey(endpoint, root.Seat) != candidate.PlanKey ||
                endpoint.Stochastic != candidate.Stochastic ||
                (endpoint.Game.State == State.COMPLETE) != candidate.IsTerminal ||
                (candidate.IsTerminal && SrbOutcome(Winner(endpoint.Game), root.Seat) != candidate.TerminalOutcome))
                throw new InvalidDataException($"Candidate replay mismatch for {root.RootId}/{candidate.CandId}.");

            var result = new SrbRenderedCandidate(candidate.CandId, actions.ToArray(),
                SrbRenderUnspentMana(endpoint, root.Seat), SrbRenderEnd(root, candidate, endpoint, cards));
            onCandidate?.Invoke(candidate, result, endpoint);
            return result;
        }).ToArray();
        return new SrbRenderedRoot(root.RootId, root.Seed, root.Seat, root.Turn, root.TurnBucket,
            startView.Facts.Own.Class.ToString(), startView.Facts.Opponent.Class.ToString(), start, recent,
            rendered, cards.Ids, cards.Fallbacks());
    }

    private static int? SrbRenderUnspentMana(SrbEndpoint endpoint, int seat) =>
        endpoint.BeforeEnd == null ? null : Seat(endpoint.BeforeEnd, seat).RemainingMana;

    private static SrbRenderedState SrbRenderEnd(SrbRootRecord root, SrbCandidate candidate, SrbEndpoint endpoint,
        SrbRenderCards cards)
    {
        // FairBotState.Create accepts completed games and masks their hidden zones too.
        var view = SrbFair(endpoint.Game, root.Seat, Salt(root.Seed, root.StepIndex, 100 + candidate.CandId),
            endpoint.Trace.Ledger(root.Seat));
        return SrbRenderSnapshot(view, root.Seat, cards);
    }

    private static SrbRenderedState SrbRenderSnapshot(FairBotState view, int seat, SrbRenderCards cards)
    {
        var facts = view.Facts;
        var game = view.FingerprintGame;
        var own = facts.Own;
        var opp = facts.Opponent;
        var ownCtrl = Seat(game, seat);
        var oppCtrl = Seat(game, 3 - seat);
        bool terminal = game.State == State.COMPLETE;
        string outcome = terminal ? Winner(game) == seat ? "WIN" : Winner(game) == 0 ? "DRAW" : "LOSS" : null;

        return new SrbRenderedState(facts.Turn, facts.CurrentPlayerId == seat, terminal, outcome,
            new
            {
                Class = own.Class.ToString(), own.Mana, own.BaseMana, own.MaxMana, own.OverloadOwed,
                own.OverloadLocked, own.Corpses, own.Fatigue, SpellPower = ownCtrl.CurrentSpellPower,
                CardsPlayedThisTurn = ownCtrl.NumCardsPlayedThisTurn, own.DeckCount,
                Hero = HeroState(own.Hero, ownCtrl.Hero), HeroPower = PowerState(own.HeroPower, ownCtrl.Hero.HeroPower),
                Weapon = WeaponState(own.Weapon, ownCtrl, isOwn: true),
                Hand = own.Hand.Select(card => HandState(card, ownCtrl)).ToArray(),
                Board = BoardState(own, ownCtrl, isOwn: true), Locations = Locations(own),
                Secrets = own.Secrets.Select(card => cards.Card(card.CardId)).ToArray(), Quests = Quests(own),
                Auras = Auras(own), Effects = Effects(own),
                RemainingDeck = facts.OwnDeckKnowledge.Where(pair => pair.Value > 0)
                    .OrderBy(pair => pair.Key, StringComparer.Ordinal).Select(pair => cards.Count(pair.Key, pair.Value)).ToArray()
            },
            new
            {
                Class = opp.Class.ToString(), opp.Mana, opp.BaseMana, opp.MaxMana, opp.OverloadOwed,
                opp.OverloadLocked, opp.Corpses, opp.Fatigue, SpellPower = oppCtrl.CurrentSpellPower,
                HandCount = opp.Hand.Count, opp.DeckCount, opp.SecretCount,
                Hero = HeroState(opp.Hero, oppCtrl.Hero), HeroPower = PowerState(opp.HeroPower, oppCtrl.Hero.HeroPower),
                Weapon = WeaponState(opp.Weapon, oppCtrl, isOwn: false),
                Board = BoardState(opp, oppCtrl, isOwn: false), Locations = Locations(opp), Quests = Quests(opp),
                Auras = Auras(opp), Effects = Effects(opp),
                PubliclyPlayedCards = AutoCounts(AutoPublicPlays(game, ownCtrl))
                    .Select(card => cards.Count(card.Id, card.Count)).ToArray()
            });

        object HeroState(FairCard card, Hero hero) => new
        {
            card.CardId, Name = cards.Name(card.CardId), card.Health, MaxHealth = hero.BaseHealth,
            card.Damage, card.Armor, card.Attack, card.Frozen, card.Immune, hero.CanAttack
        };

        object PowerState(FairCard card, HeroPower power) => new
        {
            card.CardId, Name = cards.Name(card.CardId), card.Cost, card.Exhausted, Passive = power.IsPassiveHeroPower
        };

        object WeaponState(FairCard card, Controller controller, bool isOwn)
        {
            if (card == null) return null;
            var (components, enchantments) = Attachments(card, controller.Hero.Weapon, isOwn);
            return new { card.CardId, Name = cards.Name(card.CardId), card.Attack, card.Durability,
                Components = components, Enchantments = enchantments };
        }

        object HandState(FairCard card, Controller controller)
        {
            var entity = card.Unknown ? null : controller.HandZone.First(ent => ent.Id == card.EntityId);
            var (components, enchantments) = Attachments(card, entity, isOwn: true);
            return new
            {
                Slot = card.Position, card.CardId, Name = card.Unknown ? "Unknown" : cards.Name(card.CardId),
                card.Cost, BaseCost = entity?.Card.Cost ?? 0, Type = card.Type.ToString(), card.Attack, card.Health,
                card.Durability, Keywords = entity == null ? [] : SrbRenderKeywords(entity),
                ScriptData1 = SrbRenderTag(card, GameTag.TAG_SCRIPT_DATA_NUM_1),
                ScriptData2 = SrbRenderTag(card, GameTag.TAG_SCRIPT_DATA_NUM_2),
                Components = components, Enchantments = enchantments
            };
        }

        object[] BoardState(FairPlayer player, Controller controller, bool isOwn) => player.Board.Select(card =>
        {
            var entity = controller.BoardZone.First(ent => ent.Id == card.EntityId);
            var (components, enchantments) = Attachments(card, entity, isOwn);
            return (object)new
            {
                Pos = card.Position, card.CardId, Name = cards.Name(card.CardId), card.Attack, card.Health,
                MaxHealth = entity.BaseHealth, card.Damage, Keywords = SrbRenderKeywords(entity), card.Exhausted,
                card.CantAttack, card.CantAttackHeroes, card.AttacksThisTurn, card.AttackLimit, card.Frozen,
                card.Stealth, card.Immune, card.Untouchable, card.RushOnly, card.Doomed,
                Components = components, Enchantments = enchantments
            };
        }).ToArray();

        (string[], SrbRenderedCard[]) Attachments(FairCard card, IPlayable entity, bool isOwn)
        {
            if (entity == null) return ([], []);
            bool onBoard = entity is Minion && entity.Zone?.Type == Zone.PLAY;
            var (ids, roles) = ExtractComponents(game, entity, card, isOwn, includeCreator: false);
            var components = new List<string>();
            for (int i = 0; i < (ids?.Length ?? 0); i++)
            {
                string role = roles[i] switch
                {
                    CompModular => "Modular", CompAssembleFirstHalf => "AssembleFirstHalf",
                    CompAssembleSecondHalf => "AssembleSecondHalf", CompOldGodAbility => "OldGodAbility",
                    CompStoredSpell when isOwn => "StoredSpell", CompHeldMinion when isOwn || onBoard => "HeldMinion", _ => null
                };
                if (role != null) AddComponent(role, ids[i]);
            }
            if ((isOwn || onBoard) && PayloadRules.ReferencesEntity(entity.Card, GameTag.TAG_SCRIPT_DATA_NUM_1))
                foreach (var stored in PayloadRules.Entries(entity).Where(stored => PayloadRules.SharedWith(stored, seat)))
                {
                    if (isOwn && stored is Spell) AddComponent("StoredSpell", stored.Card.Id);
                    if (onBoard && stored is Minion) AddComponent("HeldMinion", stored.Card.Id);
                }

            var enchantments = new List<SrbRenderedCard>();
            if (entity.AppliedEnchantments != null)
                foreach (var effect in entity.AppliedEnchantments)
                {
                    if (effect == null) continue;
                    enchantments.Add(cards.Card(effect.Card.Id));
                    // Ascendance's captured original was a face-up minion and is displayed on its public attachment.
                    if (onBoard && effect.Card.Id == "CATA_567e" && effect.CapturedCard?.Type == CardType.MINION)
                        AddComponent("HeldMinion", effect.CapturedCard.Id);
                }
            return (components.ToArray(), enchantments.ToArray());

            void AddComponent(string role, string id)
            {
                string component = $"{role}:{id}({cards.Name(id)})";
                if (!components.Contains(component)) components.Add(component);
            }
        }

        object[] Locations(FairPlayer player) => player.Locations.Select(card => new
        {
            Pos = card.Position, card.CardId, Name = cards.Name(card.CardId), card.Durability, card.Exhausted,
            Cooldown = SrbRenderTag(card, GameTag.LOCATION_ACTION_COOLDOWN)
        }).ToArray();

        object[] Quests(FairPlayer player) => player.Quests.Select(card => new
        {
            card.CardId, Name = cards.Name(card.CardId), Progress = SrbRenderTag(card, GameTag.QUEST_PROGRESS),
            ProgressTotal = SrbRenderTag(card, GameTag.QUEST_PROGRESS_TOTAL)
        }).ToArray();

        SrbRenderedCard[] Auras(FairPlayer player) => player.Auras.Select(card => cards.Card(card.CardId)).ToArray();
        SrbRenderedCard[] Effects(FairPlayer player) => player.PlayerEffects.Concat(player.QuestEffects)
            .Select(card => card.CardId).Distinct(StringComparer.Ordinal).Select(cards.Card).ToArray();
    }

    private static int SrbRenderTag(FairCard card, GameTag tag) => card.Tags.TryGetValue(tag, out int value) ? value : 0;

    private static readonly (GameTag Tag, string Name)[] SrbRenderKeywordTags =
    [
        (GameTag.TAUNT, "Taunt"), (GameTag.DIVINE_SHIELD, "DivineShield"), (GameTag.RUSH, "Rush"),
        (GameTag.CHARGE, "Charge"), (GameTag.LIFESTEAL, "Lifesteal"), (GameTag.POISONOUS, "Poisonous"),
        (GameTag.REBORN, "Reborn"), (GameTag.WINDFURY, "Windfury"), (GameTag.MEGA_WINDFURY, "MegaWindfury"),
        (GameTag.DEATHRATTLE, "Deathrattle"), (GameTag.BATTLECRY, "Battlecry"), (GameTag.TRADEABLE, "Tradeable"),
        (GameTag.STEALTH, "Stealth"), (GameTag.FROZEN, "Frozen"), (GameTag.SILENCED, "Silenced"),
        (GameTag.IMMUNE, "Immune"), (GameTag.DORMANT, "Dormant"), (GameTag.MODULAR, "Modular"), (GameTag.ECHO, "Echo"),
        (GameTag.INSPIRE, "Inspire"), (GameTag.OVERKILL, "Overkill"), (GameTag.COMBO, "Combo"),
        (GameTag.CANT_BE_TARGETED_BY_OPPONENTS, "CantBeTargeted")
    ];

    private static string[] SrbRenderKeywords(IPlayable entity) => SrbRenderKeywords(tag => tag switch
    {
        GameTag.TAUNT when entity is Minion minion => minion.HasTaunt ? 1 : 0,
        GameTag.DIVINE_SHIELD when entity is Minion minion => minion.HasDivineShield ? 1 : 0,
        GameTag.STEALTH when entity is Character character => character.HasStealth ? 1 : 0,
        GameTag.CHARGE when entity is Minion minion => minion.HasCharge ? 1 : 0,
        GameTag.RUSH when entity is Minion minion => minion.IsRush ? 1 : 0,
        GameTag.LIFESTEAL => entity.HasLifeSteal ? 1 : 0,
        GameTag.POISONOUS when entity is Minion minion => minion.Poisonous ? 1 : 0,
        GameTag.WINDFURY when entity is Character character => character.HasWindfury ? 1 : 0,
        GameTag.DEATHRATTLE => entity.HasDeathrattle ? 1 : entity[tag],
        GameTag.SPELLPOWER when entity is Minion minion => minion.SpellPower,
        GameTag.REBORN when entity[GameTag.HAS_BEEN_REBORN] != 0 => 0,
        _ => entity[tag]
    });

    private static string[] SrbRenderKeywords(Func<GameTag, int> tagValue)
    {
        var names = SrbRenderKeywordTags.Where(keyword => tagValue(keyword.Tag) > 0).Select(keyword => keyword.Name).ToList();
        int spellPower = tagValue(GameTag.SPELLPOWER);
        if (spellPower > 0) names.Add($"SpellDamage+{spellPower}");
        if (tagValue(GameTag.CANT_BE_TARGETED_BY_SPELLS) > 0 || tagValue(GameTag.CANT_BE_TARGETED_BY_HERO_POWERS) > 0)
            names.Add("Elusive");
        return names.ToArray();
    }

    private static string SrbRenderTask(Game game, int seat, PlayerTask task, SrbRenderCards cards)
    {
        if (task.Controller.PlayerId != seat)
            throw new InvalidDataException("Candidate action belongs to the opponent.");

        var source = task.Source;
        if (source != null && source.Controller.PlayerId != seat)
            throw new InvalidDataException("Candidate action source belongs to the opponent.");

        var target = task.ActionTarget;
        string arrow = target == null ? "" : " -> " + TargetDescription(target);
        switch (task.PlayerTaskType)
        {
            case PlayerTaskType.PLAY_CARD:
                var play = (PlayCardTask)task;
                string position = source is Minion && play.ZonePosition >= 0 ? $" at pos {play.ZonePosition}" : "";
                var options = source.ChooseOnePlayables;
                string choice = task.ChooseOne > 0 ? " [ChooseOne: " +
                    (options != null && task.ChooseOne <= options.Length ? Name(options[task.ChooseOne - 1]) : "Unknown") + "]" : "";
                return $"Play {SourceLabel(source, includeCost: true)}{position}{arrow}{choice}";
            case PlayerTaskType.MINION_ATTACK:
                var minion = (Minion)source;
                return $"Minion Attack: {Name(minion)} ({minion.AttackDamage}/{minion.Health}, pos {minion.ZonePosition}){arrow}";
            case PlayerTaskType.HERO_ATTACK:
                var hero = task.Controller.Hero;
                Name(hero);
                return $"Hero Attack ({hero.AttackDamage} atk){arrow}";
            case PlayerTaskType.HERO_POWER:
                return $"Hero Power: {SourceLabel(source ?? task.Controller.Hero.HeroPower, includeCost: true)}{arrow}";
            case PlayerTaskType.ACTIVATE_LOCATION:
                return $"Activate Location: {SourceLabel(source)}{arrow}";
            case PlayerTaskType.ACTIVATE_OLD_GOD:
                return $"Activate Old God: {SourceLabel(source)}{arrow}";
            case PlayerTaskType.TRADE_CARD:
                return $"Trade: {SourceLabel(source)}";
            case PlayerTaskType.PREPARE_CARD:
                return $"Prepare: {SourceLabel(source)}";
            case PlayerTaskType.CHOOSE:
                var pick = (ChooseTask)task;
                return "Choose: " + string.Join(", ", pick.Choices.Select(id =>
                    task.Controller.Choice?.Choices.Contains(id) == true && game.IdEntityDic.TryGetValue(id, out var offered)
                        ? Name(offered) : "Unknown"));
            case PlayerTaskType.END_TURN:
                return "End Turn";
            default:
                throw new InvalidDataException($"Unsupported SRB candidate action: {task.PlayerTaskType}.");
        }

        bool IsPublic(IPlayable entity) => entity is Hero or HeroPower || entity.Zone?.Type == Zone.PLAY ||
            entity is Weapon && ReferenceEquals(entity, entity.Controller.Hero.Weapon);

        string Name(IPlayable entity) => entity is null or Unknown ||
            (entity.Controller.PlayerId != seat && !IsPublic(entity)) ? "Unknown" : cards.Name(entity.Card.Id);

        string SourceLabel(IPlayable entity, bool includeCost = false) => includeCost
            ? $"{Name(entity)} ({entity.Card.Id}, cost {entity.Cost})" : $"{Name(entity)} ({entity.Card.Id})";

        string TargetDescription(IPlayable entity)
        {
            bool isOwn = entity.Controller.PlayerId == seat;
            string side = isOwn ? "Own" : "Enemy";
            if (entity is Unknown || (!isOwn && !IsPublic(entity))) return "Unknown";
            string name = Name(entity);
            return entity switch
            {
                Hero targetHero => $"{side} Hero ({targetHero.Health} HP + {targetHero.Armor} Armor)",
                Minion targetMinion => $"{side} {name} ({targetMinion.AttackDamage}/{targetMinion.Health}, pos {targetMinion.ZonePosition}" +
                    (!isOwn && targetMinion.HasTaunt ? ", Taunt" : "") +
                    (!isOwn && targetMinion.HasDivineShield ? ", DS" : "") + ")",
                _ => $"{side} {name}"
            };
        }
    }

    private static string SrbRenderActionName(int type) => type switch
    {
        1 => "Play Card", 2 => "Minion Attack", 3 => "Hero Attack", 4 => "Hero Power", 5 => "Choose",
        6 => "End Turn", 7 => "Activate Old God", 8 => "Trade", 9 => "Activate Location", 10 => "Prepare",
        AutoStartOfGameEventType => "Start of Game", _ => "Other"
    };

    private static string SrbRenderTargetSide(int side) => side switch
    {
        1 => "Own Hero", 2 => "Enemy Hero", 3 => "Own Board", 4 => "Enemy Board",
        5 => "Hand or Choice", 6 => "Other", _ => "None"
    };

    private static string SrbRenderFallback(string id)
    {
        var card = Cards.FromId(id);
        string stats = card.Type switch
        {
            CardType.MINION => $" | {card.ATK}/{card.Health}",
            CardType.HERO => $" | Health {card.Health}",
            CardType.WEAPON => $" | {card.ATK} attack / {card[GameTag.DURABILITY]} durability",
            CardType.LOCATION => $" | Durability {card.Health}",
            _ => ""
        };
        var keywords = SrbRenderKeywords(tag => card[tag]);
        string keywordText = keywords.Length == 0 ? "" : " | " + string.Join(", ", keywords);
        string clean = Regex.Replace(card.Text ?? "", @"<[^>]*>|\[x\]|[$#]", "", RegexOptions.IgnoreCase);
        clean = Regex.Replace(clean, @"\s+", " ").Trim();
        return $"{card.Name} | {card.Type} | {card.Class} | Cost {card.Cost}{stats}{keywordText}" +
            (clean.Length == 0 ? "" : " | " + clean);
    }

    public static int AutoStoneSrbRenderVerify(string[] args)
    {
        using var v5Guard = V5PathGuard.Forbid();
        long v5HitsBefore = V5PathGuard.Hits;
        var options = V7Options(args);
        options.TryAdd("workers", "8");
        int cases = SrbPositive(options, "cases", 16);
        int maxCandidates = SrbPositive(options, "max_candidates", 4);
        string input = SrbRenderPaths(options, outputRequired: false);
        var run = new AutoRun(options, seeds: 1);
        var roots = SrbRenderVerifyRoots(input, cases, maxCandidates);
        foreach (var root in roots) ValidateDevSeedRange(root.Seed, 1, options);
        int startIdentical = 0, endChecked = 0, endIdentical = 0, errors = 0;

        if (roots.Count != cases)
        {
            Console.Error.WriteLine($"Requested {cases} verification cases, found {roots.Count} roots.");
            errors++;
        }

        Parallel.ForEach(roots, new ParallelOptions { MaxDegreeOfParallelism = run.Workers }, root =>
        {
            try
            {
                var position = SrbReplayRoot(root, run);
                var endpoints = new List<(SrbCandidate Candidate, SrbRenderedCandidate Rendered, SrbEndpoint Endpoint)>();
                var original = SrbRenderRoot(root, position, maxCandidates, (candidate, rendered, endpoint) =>
                    endpoints.Add((candidate, rendered, endpoint)));
                string jsonOrig = JsonSerializer.Serialize(original);
                if (!string.IsNullOrEmpty(root.Opponent) && root.Opponent != original.OwnClass &&
                    root.Opponent != original.OppClass &&
                    jsonOrig.Contains(JsonEncodedText.Encode(root.Opponent).ToString(), StringComparison.Ordinal))
                    Fail("Opponent deck label appears in the rendered root.");

                if (original.ReferencedCardIds.Length != original.CardFallbacks.Count ||
                    original.ReferencedCardIds.Any(id => TryCard(id) == null ||
                        !original.CardFallbacks.TryGetValue(id, out string fallback) || string.IsNullOrWhiteSpace(fallback)))
                    Fail("Card fallbacks do not cover the referenced definitions.");

                var originalDeckIds = position.Opponent.Main.Select(card => card.Id).Order(StringComparer.Ordinal).ToArray();
                var changed = position with
                {
                    Game = SrbRenderMutateHidden(position.Game, position.Primary, root.Seat),
                    Opponent = run.Decks.First(deck => deck.Label != position.Opponent.Label &&
                        !deck.Main.Select(card => card.Id).Order(StringComparer.Ordinal).SequenceEqual(originalDeckIds))
                };
                var view = SrbFair(changed.Game, root.Seat, Salt(root.Seed, root.StepIndex, 0), changed.Trace.Ledger(root.Seat));
                var changedStart = SrbRenderSnapshot(view, root.Seat, new SrbRenderCards());
                string startDifference = SrbRenderStateDifference(original.StartState, changedStart);
                if (startDifference == null)
                    Interlocked.Increment(ref startIdentical);
                else Fail($"StartState changed after hidden-state mutation at {startDifference}.");

                // Replay can observe hidden state. Compare the already replayed endpoint before and after masking tests.
                foreach (var (candidate, rendered, endpoint) in endpoints)
                {
                    Interlocked.Increment(ref endChecked);
                    var changedEndpoint = endpoint with
                    {
                        Game = SrbRenderMutateHidden(endpoint.Game, position.Primary, root.Seat),
                        BeforeEnd = SrbRenderMutateHidden(endpoint.BeforeEnd, position.Primary, root.Seat)
                    };
                    var changedEnd = SrbRenderEnd(root, candidate, changedEndpoint, new SrbRenderCards());
                    string endDifference = SrbRenderStateDifference(rendered.EndState, changedEnd);
                    if (rendered.UnspentManaAtEndOfTurn != SrbRenderUnspentMana(changedEndpoint, root.Seat))
                        endDifference ??= "UnspentManaAtEndOfTurn";
                    if (endDifference == null)
                        Interlocked.Increment(ref endIdentical);
                    else Fail($"EndState changed after hidden-state mutation for candidate {candidate.CandId} at {endDifference}.");
                }
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Fail($"{error.GetType().Name}: {error.Message}");
            }

            void Fail(string error)
            {
                Console.Error.WriteLine($"SRB root {root.RootId}: {error}");
                Interlocked.Increment(ref errors);
            }
        });

        long v5Hits = V5PathGuard.Hits - v5HitsBefore;
        int expectedEndpoints = roots.Sum(root => Math.Min(root.Candidates.Length, maxCandidates));
        bool passed = errors == 0 && startIdentical == cases && endChecked == expectedEndpoints &&
            endIdentical == endChecked && v5Hits == 0;
        string json = JsonSerializer.Serialize(new
        {
            cases, start_non_leak_identical = startIdentical, end_cands_checked = endChecked,
            end_non_leak_identical = endIdentical, v5_hits = v5Hits, errors, passed
        });
        Console.WriteLine(json);
        if (options.TryGetValue("out", out string output))
        {
            using var writer = V7Output(output);
            writer.WriteLine(json);
        }
        return passed ? 0 : 1;
    }

    private static string SrbRenderStateDifference(SrbRenderedState original, SrbRenderedState changed)
    {
        var left = JsonSerializer.SerializeToElement(original);
        var right = JsonSerializer.SerializeToElement(changed);
        return Difference(left, right, "$");

        static string Difference(JsonElement a, JsonElement b, string path)
        {
            if (a.GetRawText() == b.GetRawText()) return null;
            if (a.ValueKind != b.ValueKind) return path;
            if (a.ValueKind == JsonValueKind.Object)
                foreach (var (x, y) in a.EnumerateObject().Zip(b.EnumerateObject()))
                {
                    if (x.Name != y.Name) return path;
                    string found = Difference(x.Value, y.Value, path + "." + x.Name);
                    if (found != null) return found;
                }
            if (a.ValueKind == JsonValueKind.Array)
            {
                if (a.GetArrayLength() != b.GetArrayLength()) return path + ".Length";
                for (int i = 0; i < a.GetArrayLength(); i++)
                {
                    string found = Difference(a[i], b[i], $"{path}[{i}]");
                    if (found != null) return found;
                }
            }
            return path;
        }
    }

    private static Game SrbRenderMutateHidden(Game source, ImportedDeck primary, int seat)
    {
        var changed = SrbSimLabelMutateHidden(source, primary, seat);
        if (changed != null)
        {
            foreach (var secret in Seat(changed, 3 - seat).SecretZone.Where(card => card.IsSecret))
                secret.Card = Cards.FromId(secret.Card.Id == "EX1_295" ? "EX1_287" : "EX1_295");
            // CloneExact drops presentation packets. Preserve the player's existing observations.
            if (source.PowerHistory != null && changed.PowerHistory != null)
            {
                changed.PowerHistory.Full.Clear();
                changed.PowerHistory.Full.AddRange(source.PowerHistory.Full);
            }
        }
        return changed;
    }

    private static List<SrbRootRecord> SrbRenderVerifyRoots(string input, int cases, int maxCandidates)
    {
        var buckets = File.ReadLines(input).Where(line => !string.IsNullOrWhiteSpace(line))
            .Select(line => JsonSerializer.Deserialize<SrbRootRecord>(line, AutoJson) ??
                throw new InvalidDataException("Expected an SRB root record."))
            .GroupBy(root => SrbBucket(root.Turn))
            .Select(group => new Queue<SrbRootRecord>(group.OrderByDescending(root =>
                root.Candidates.Take(maxCandidates).Any(candidate => candidate.IsTerminal))))
            .OrderByDescending(queue => queue.Peek().Candidates.Take(maxCandidates).Any(candidate => candidate.IsTerminal))
            .ToArray();
        var picked = new List<SrbRootRecord>();
        while (picked.Count < cases && buckets.Any(queue => queue.Count != 0))
            foreach (var bucket in buckets)
                if (picked.Count < cases && bucket.TryDequeue(out var root)) picked.Add(root);
        return picked;
    }
}
