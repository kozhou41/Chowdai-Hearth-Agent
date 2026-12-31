using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;

internal static partial class TurnValueExperiment
{
    internal sealed class HoldSynergyRule
    {
        public string[] CardIds { get; set; } = [];
        public string[] EnabledBy { get; set; } = [];
        public bool AllowInDeck { get; set; } = true;
        public int MinTurn { get; set; } = 1;
        public int MaxTurn { get; set; } = 99;
        public int MinOwnLife { get; set; } = 0;
        public int MaxEnemyBoardAtk { get; set; } = 999;
        public double BonusPerCopy { get; set; }
        public double BonusIfAny { get; set; }
        public int Cap { get; set; } = 6;
        public string[] RequireMissingBoardCard { get; set; } = [];
    }

    internal sealed class ChargeHoldRule
    {
        public string[] CardIds { get; set; } = [];
        public int MinScriptData1 { get; set; } = 1;
        public int MaxScriptData1 { get; set; } = 999;
        public int MaxTurn { get; set; } = 99;
        public int MinOwnLife { get; set; } = 0;
        public double BonusPerCopy { get; set; }
        public int Cap { get; set; } = 4;
    }

    internal sealed class HandTokenValueRule
    {
        public string[] CardIds { get; set; } = [];
        public double BonusPerCopy { get; set; }
        public double ScriptData1Scale { get; set; }
        public int MaxTurn { get; set; } = 99;
        public int Cap { get; set; } = 10;
    }

    internal sealed class HeroAttackRule
    {
        public string[] EnabledBy { get; set; } = [];
        public bool AllowInDeck { get; set; } = true;
        public int MaxTurn { get; set; } = 10;
        public int MinOwnLife { get; set; } = 12;
        public double Bonus { get; set; }
    }

    internal sealed class DiscoverRule
    {
        public string SourceCardId { get; set; } = "*";
        public string[] PreferredCardIds { get; set; } = [];
        public double TopBonus { get; set; } = 12.0;
        public double StepDecay { get; set; } = 4.0;
        public Dictionary<string, double> CardAdjustments { get; set; }
    }

    internal sealed class MulliganKeepBonusRule
    {
        public string[] CardIds { get; set; } = [];
        public double Bonus { get; set; }
        public bool? OnlyWithCoin { get; set; }
    }

    internal sealed class LlmDeckPlan
    {
        public string DeckName { get; set; } = "";
        public string Rationale { get; set; } = "";
        public HoldSynergyRule[] HoldSynergyRules { get; set; } = [];
        public ChargeHoldRule[] ChargeHoldRules { get; set; } = [];
        public HandTokenValueRule[] HandTokenValueRules { get; set; } = [];
        public HeroAttackRule[] HeroAttackRules { get; set; } = [];
        public DiscoverRule[] DiscoverRules { get; set; } = [];
        public MulliganKeepBonusRule[] MulliganRules { get; set; } = [];

        private static bool HasAnyId(IReadOnlyList<FairCard> cards, string[] ids)
        {
            for (int i = 0; i < cards.Count; i++)
            {
                var cid = cards[i].CardId;
                if (string.IsNullOrEmpty(cid)) continue;
                for (int j = 0; j < ids.Length; j++)
                    if (string.Equals(cid, ids[j], StringComparison.Ordinal))
                        return true;
            }
            return false;
        }

        private static bool IsEnabled(string[] enabledBy, bool allowInDeck, IReadOnlyList<FairCard> hand, IReadOnlyDictionary<string, int> deck)
        {
            if (enabledBy == null || enabledBy.Length == 0) return true;
            if (HasAnyId(hand, enabledBy)) return true;
            if (!allowInDeck || deck == null) return false;
            for (int i = 0; i < enabledBy.Length; i++)
                if (deck.TryGetValue(enabledBy[i], out int cnt) && cnt > 0)
                    return true;
            return false;
        }

        public double ScoreState(
            FairPlayer own,
            FairPlayer enemy,
            int turn,
            IReadOnlyDictionary<string, int> deck,
            IReadOnlyList<FairCard> hand)
        {
            double total = 0.0;
            long ownLife = (long)own.Hero.Health + own.Hero.Armor;
            long enemyAtk = 0;
            var enemyBoard = enemy.Board;
            for (int i = 0; i < enemyBoard.Count; i++)
                if (!enemyBoard[i].Frozen) enemyAtk += enemyBoard[i].Attack;

            if (HoldSynergyRules != null)
            {
                for (int r = 0; r < HoldSynergyRules.Length; r++)
                {
                    var rule = HoldSynergyRules[r];
                    if (rule.CardIds == null || rule.CardIds.Length == 0) continue;
                    if (turn < rule.MinTurn || turn > rule.MaxTurn || ownLife < rule.MinOwnLife || enemyAtk > rule.MaxEnemyBoardAtk)
                        continue;
                    if (!IsEnabled(rule.EnabledBy, rule.AllowInDeck, hand, deck)) continue;
                    if (rule.RequireMissingBoardCard != null && rule.RequireMissingBoardCard.Length > 0
                        && HasAnyId(own.Board, rule.RequireMissingBoardCard))
                        continue;

                    int count = 0;
                    for (int i = 0; i < hand.Count; i++)
                    {
                        var cid = hand[i].CardId;
                        if (string.IsNullOrEmpty(cid)) continue;
                        for (int j = 0; j < rule.CardIds.Length; j++)
                        {
                            if (string.Equals(cid, rule.CardIds[j], StringComparison.Ordinal))
                            {
                                count++;
                                break;
                            }
                        }
                    }
                    int n = Math.Min(rule.Cap, count);
                    if (n > 0) total += rule.BonusIfAny + rule.BonusPerCopy * n;
                }
            }

            if (ChargeHoldRules != null)
            {
                for (int r = 0; r < ChargeHoldRules.Length; r++)
                {
                    var rule = ChargeHoldRules[r];
                    if (rule.CardIds == null || rule.CardIds.Length == 0) continue;
                    if (turn > rule.MaxTurn || ownLife < rule.MinOwnLife) continue;
                    int count = 0;
                    for (int i = 0; i < hand.Count && count < rule.Cap; i++)
                    {
                        var c = hand[i];
                        if (string.IsNullOrEmpty(c.CardId)) continue;
                        bool match = false;
                        for (int j = 0; j < rule.CardIds.Length; j++)
                            if (string.Equals(c.CardId, rule.CardIds[j], StringComparison.Ordinal)) { match = true; break; }
                        if (!match) continue;
                        int s1 = DeckPlanEvaluator.Tag(c, GameTag.TAG_SCRIPT_DATA_NUM_1);
                        if (s1 >= rule.MinScriptData1 && s1 <= rule.MaxScriptData1) count++;
                    }
                    total += rule.BonusPerCopy * Math.Min(rule.Cap, count);
                }
            }

            if (HandTokenValueRules != null)
            {
                for (int r = 0; r < HandTokenValueRules.Length; r++)
                {
                    var rule = HandTokenValueRules[r];
                    if (rule.CardIds == null || rule.CardIds.Length == 0 || turn > rule.MaxTurn) continue;
                    int used = 0;
                    for (int i = 0; i < hand.Count && used < rule.Cap; i++)
                    {
                        var c = hand[i];
                        if (string.IsNullOrEmpty(c.CardId)) continue;
                        bool match = false;
                        for (int j = 0; j < rule.CardIds.Length; j++)
                            if (string.Equals(c.CardId, rule.CardIds[j], StringComparison.Ordinal)) { match = true; break; }
                        if (!match) continue;
                        used++;
                        total += rule.BonusPerCopy + rule.ScriptData1Scale * DeckPlanEvaluator.Tag(c, GameTag.TAG_SCRIPT_DATA_NUM_1);
                    }
                }
            }

            if (HeroAttackRules != null && own.Hero.AttacksThisTurn > 0)
            {
                for (int r = 0; r < HeroAttackRules.Length; r++)
                {
                    var rule = HeroAttackRules[r];
                    if (turn <= rule.MaxTurn && ownLife >= rule.MinOwnLife
                        && IsEnabled(rule.EnabledBy, rule.AllowInDeck, hand, deck))
                        total += rule.Bonus;
                }
            }

            return Math.Clamp(total, -80.0, 80.0);
        }

        public double ScoreDiscover(string cardId, string sourceCardId)
        {
            if (string.IsNullOrEmpty(cardId) || DiscoverRules == null) return 0.0;
            double total = 0.0;
            for (int r = 0; r < DiscoverRules.Length; r++)
            {
                var rule = DiscoverRules[r];
                bool srcMatch = string.IsNullOrEmpty(sourceCardId)
                    || rule.SourceCardId == "*"
                    || string.Equals(rule.SourceCardId, sourceCardId, StringComparison.OrdinalIgnoreCase);
                if (!srcMatch) continue;
                if (rule.CardAdjustments != null && rule.CardAdjustments.TryGetValue(cardId, out double adj))
                    total += adj;
                if (rule.PreferredCardIds != null && rule.PreferredCardIds.Length > 0)
                {
                    for (int i = 0; i < rule.PreferredCardIds.Length; i++)
                    {
                        if (string.Equals(rule.PreferredCardIds[i], cardId, StringComparison.Ordinal))
                        {
                            total += Math.Max(0.5, rule.TopBonus - i * rule.StepDecay);
                            break;
                        }
                    }
                }
            }
            return Math.Clamp(total, -80.0, 80.0);
        }

        public double MulliganBonus(string cardId, bool hasCoin)
        {
            if (string.IsNullOrEmpty(cardId) || MulliganRules == null) return 0.0;
            double bonus = 0.0;
            for (int r = 0; r < MulliganRules.Length; r++)
            {
                var rule = MulliganRules[r];
                if (rule.OnlyWithCoin.HasValue && rule.OnlyWithCoin.Value != hasCoin) continue;
                if (rule.CardIds == null) continue;
                for (int i = 0; i < rule.CardIds.Length; i++)
                {
                    if (string.Equals(rule.CardIds[i], cardId, StringComparison.Ordinal))
                    {
                        bonus += rule.Bonus;
                        break;
                    }
                }
            }
            return bonus;
        }
    }

    internal sealed class LlmPlanBundle
    {
        public Dictionary<string, LlmDeckPlan> Decks { get; set; } = new(StringComparer.Ordinal);

        public LlmDeckPlan ForDeck(string deckLabel)
        {
            if (Decks == null) return null;
            if (!string.IsNullOrEmpty(deckLabel) && Decks.TryGetValue(deckLabel, out var plan)) return plan;
            if (LegacyPlanName(deckLabel) is string legacy && Decks.TryGetValue(legacy, out plan)) return plan;
            return Decks.GetValueOrDefault("*");
        }

        public static LlmPlanBundle Load(string path)
        {
            var opts = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };
            string json = File.ReadAllText(path);
            var bundle = JsonSerializer.Deserialize<LlmPlanBundle>(json, opts);
            if (bundle?.Decks != null && bundle.Decks.Count > 0)
            {
                var norm = new Dictionary<string, LlmDeckPlan>(StringComparer.Ordinal);
                foreach (var kv in bundle.Decks) norm[kv.Key] = kv.Value;
                bundle.Decks = norm;
                return bundle;
            }
            var single = JsonSerializer.Deserialize<LlmDeckPlan>(json, opts);
            if (single != null && !string.IsNullOrEmpty(single.DeckName))
            {
                return new LlmPlanBundle
                {
                    Decks = new Dictionary<string, LlmDeckPlan>(StringComparer.Ordinal) { [single.DeckName] = single }
                };
            }
            throw new InvalidDataException($"Invalid LlmPlan JSON: {path}");
        }
    }

    private static string CleanCardText(string raw) =>
        Regex.Replace(raw ?? "", "<.*?>", "").Replace("$", "").Replace("#", "").Replace("\n", " ").Trim();

    // deck-dossier <decks.json> <deckName> [out.json]
    public static int DeckDossier(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: Experiment deck-dossier <decks.json> <deckName> [out.json]");
            return 2;
        }
        var meta = ExperimentMeta.Load("black-empire");
        var decks = LabReadDecks("all", meta, args[0]);
        var deck = ResolveDeck(decks.ToDictionary(d => d.Label, StringComparer.Ordinal), args[1])
            ?? throw new KeyNotFoundException($"Deck not found: {args[1]}");

        string[] suffixes = ["t", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "a", "b", "c", "d", "e", "e1", "e2", "hp", "hp2", "t1t", "t2t", "t3t", "tt"];
        var seenCards = new HashSet<string>(StringComparer.Ordinal);
        var entries = new List<object>();

        foreach (var grp in deck.Main.GroupBy(c => c.Id, StringComparer.Ordinal).OrderBy(g => Cards.FromId(g.Key).Cost).ThenBy(g => g.Key, StringComparer.Ordinal))
        {
            var card = Cards.FromId(grp.Key);
            seenCards.Add(card.Id);
            var tokens = new List<object>();
            int tokCnt = 0;
            foreach (var suf in suffixes)
            {
                if (tokCnt >= 8) break;
                var tc = TryCard(card.Id + suf);
                if (tc != null && seenCards.Add(tc.Id))
                {
                    tokens.Add(new
                    {
                        id = tc.Id,
                        name = tc.Name ?? "",
                        cost = tc.Cost,
                        type = tc.Type.ToString(),
                        attack = tc.ATK,
                        health = tc.Health,
                        text = CleanCardText(tc.Text)
                    });
                    tokCnt++;
                }
            }
            entries.Add(new
            {
                id = card.Id,
                name = card.Name ?? "",
                count = grp.Count(),
                cost = card.Cost,
                type = card.Type.ToString(),
                attack = card.ATK,
                health = card.Health,
                text = CleanCardText(card.Text),
                tokens = tokens.ToArray()
            });
        }

        var payload = new
        {
            deckName = deck.Label,
            heroClass = deck.Hero.Class.ToString(),
            cards = entries.ToArray()
        };
        string pretty = JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true });
        if (args.Length >= 3 && !string.IsNullOrWhiteSpace(args[2]))
        {
            var outPath = Path.GetFullPath(args[2]);
            Directory.CreateDirectory(Path.GetDirectoryName(outPath)!);
            File.WriteAllText(outPath, pretty);
        }
        Console.WriteLine(pretty);
        return 0;
    }
}
