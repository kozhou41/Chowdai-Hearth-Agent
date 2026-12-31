using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Serialization;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;

internal static partial class TurnValueExperiment
{
    internal sealed record EffectAtom(string Id, int Kind, double Val1, double Val2);

    internal sealed record MetaSample(
        int Seat,
        string OwnDeckLabel,
        string OppDeckLabel,
        int Turn,
        double[] Dense64,
        CardAtom[] Hand,
        BoardAtom[] OwnBoard,
        BoardAtom[] EnemyBoard,
        CountAtom[] OwnDeck,
        CountAtom[] OppPlayed,
        double ReplyScore = 0.0,
        double BestReplyScore = 0.0,
        int SafeCount = 1,
        int ChosenRank = 0,
        double[] Temporal12 = null,
        double[] Aura4 = null)
    {
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public double? MctsRootValue { get; set; }
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public IsMctsPolicyEntry[] MctsPolicy { get; set; }
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public double[] GlobalRules12 { get; set; }
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public EffectAtom[] OwnEffects { get; set; }
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public EffectAtom[] EnemyEffects { get; set; }
        [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        public bool? IsRoot { get; set; }
    }

    internal sealed record MetaGame(
        int Seed,
        string Deck1,
        string Deck2,
        int Winner,
        int Turns,
        int Decisions1,
        int Decisions2,
        int Explored1,
        int Explored2,
        MetaSample[] Samples);

    internal sealed class MetaSearchNet
    {
        public int EmbDim { get; set; }
        public Dictionary<string, int> Vocab { get; set; }
        public float[] CardEmb { get; set; }
        public float[] DenseMean { get; set; }
        public float[] DenseStd { get; set; }
        public float[] HandAttrW { get; set; }
        public float[] HandAttrB { get; set; }
        public float[] BoardAttrW { get; set; }
        public float[] BoardAttrB { get; set; }
        public float[] EffectAttrW { get; set; }
        public float[] EffectAttrB { get; set; }
        public float[] LnGamma { get; set; }
        public float[] LnBeta { get; set; }
        public float LnEps { get; set; } = 1e-5f;
        public float[] W1 { get; set; }
        public float[] B1 { get; set; }
        public float[] W2 { get; set; }
        public float[] B2 { get; set; }
        public float[] W3 { get; set; }
        public float B3 { get; set; }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private int VocabId(string cardId) =>
            cardId != null && Vocab.TryGetValue(cardId, out int id) ? id : 0;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float DotSimd(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            int len = a.Length;
            int i = 0;
            float sum = 0f;
            int step = Vector<float>.Count;
            if (Vector.IsHardwareAccelerated && len >= step)
            {
                var acc = Vector<float>.Zero;
                int limit = len - step;
                for (; i <= limit; i += step)
                    acc += new Vector<float>(a.Slice(i, step)) * new Vector<float>(b.Slice(i, step));
                sum = Vector.Dot(acc, Vector<float>.One);
            }
            for (; i < len; i++) sum += a[i] * b[i];
            return sum;
        }

        private float ForwardNormalized(Span<float> inp)
        {
            int totalIn = inp.Length;
            float sum = 0f;
            for (int i = 0; i < totalIn; i++) sum += inp[i];
            float mean = sum / totalIn;
            float varSum = 0f;
            for (int i = 0; i < totalIn; i++)
            {
                float diff = inp[i] - mean;
                varSum += diff * diff;
            }
            float invStd = 1f / MathF.Sqrt(varSum / totalIn + LnEps);
            for (int i = 0; i < totalIn; i++)
                inp[i] = (inp[i] - mean) * invStd * LnGamma[i] + LnBeta[i];

            int h1Len = B1.Length;
            int h2Len = B2.Length;
            Span<float> h1 = h1Len <= 256 ? stackalloc float[h1Len] : new float[h1Len];
            ReadOnlySpan<float> w1Span = W1;
            for (int i = 0; i < h1Len; i++)
            {
                float v = B1[i] + DotSimd(w1Span.Slice(i * totalIn, totalIn), inp);
                h1[i] = v > 0f ? v : 0f;
            }

            Span<float> h2 = h2Len <= 256 ? stackalloc float[h2Len] : new float[h2Len];
            ReadOnlySpan<float> w2Span = W2;
            for (int i = 0; i < h2Len; i++)
            {
                float v = B2[i] + DotSimd(w2Span.Slice(i * h1Len, h1Len), h1);
                h2[i] = v > 0f ? v : 0f;
            }

            return B3 + DotSimd(W3, h2);
        }

        internal static double[] BuildGlobalRules12(FairPlayer own, FairPlayer enemy)
        {
            var rules = new double[12];
            FillLiveGlobalRules12(own, enemy, rules);
            return rules;
        }

        internal static void FillLiveGlobalRules12(FairPlayer own, FairPlayer enemy, Span<double> dst)
        {
            dst[0] = Math.Clamp(own.MaxMana, 0, 20) / 10.0;
            dst[1] = Math.Clamp(enemy.MaxMana, 0, 20) / 10.0;
            dst[2] = Math.Clamp(own.DeckCount, 0, 60) / 30.0;
            dst[3] = Math.Clamp(enemy.DeckCount, 0, 60) / 30.0;
            dst[4] = Math.Clamp(own.Fatigue, 0, 20) / 10.0;
            dst[5] = Math.Clamp(enemy.Fatigue, 0, 20) / 10.0;
            dst[6] = Math.Clamp(own.OverloadOwed, 0, 10) / 5.0;
            dst[7] = Math.Clamp(own.OverloadLocked, 0, 10) / 5.0;
            dst[8] = Math.Clamp(enemy.OverloadOwed, 0, 10) / 5.0;
            dst[9] = Math.Clamp(enemy.OverloadLocked, 0, 10) / 5.0;
            dst[10] = Math.Clamp(own.Corpses, 0, 30) / 10.0;
            dst[11] = Math.Clamp(enemy.Corpses, 0, 30) / 10.0;
        }

        internal static double[] BuildGlobalRules20(FairPlayer own, FairPlayer enemy)
        {
            var rules = new double[20];
            FillLiveGlobalRules20(own, enemy, rules);
            return rules;
        }

        internal static void FillLiveGlobalRules20(FairPlayer own, FairPlayer enemy, Span<double> dst)
        {
            FillLiveGlobalRules12(own, enemy, dst);
            dst[12] = Math.Clamp(own.Mana, 0, 20) / 10.0;
            dst[13] = Math.Clamp(own.Hero.Attack, 0, 20) / 5.0;
            dst[14] = Math.Clamp(enemy.Hero.Attack, 0, 20) / 5.0;
            dst[15] = own.Hero.Frozen ? 1.0 : 0.0;
            dst[16] = enemy.Hero.Frozen ? 1.0 : 0.0;
            dst[17] = own.Hero.Immune ? 1.0 : 0.0;
            dst[18] = enemy.Hero.Immune ? 1.0 : 0.0;
            dst[19] = Math.Clamp(enemy.SecretCount, 0, 5) / 5.0;
        }

        internal static void FillGlobalRules12(MetaSample s, Span<float> dst)
        {
            if (s.GlobalRules12 is { Length: >= 12 } rules)
            {
                for (int i = 0; i < 12; i++) dst[i] = (float)Math.Clamp(rules[i], -50.0, 50.0);
                return;
            }

            dst.Slice(0, 12).Clear();
            dst[0] = dst[1] = 1f;
            dst[2] = (float)Math.Clamp(Math.Clamp(s.Dense64[21], -50.0, 50.0) / 3.0, 0.0, 2.0);
            dst[3] = (float)Math.Clamp(Math.Clamp(s.Dense64[22], -50.0, 50.0) / 3.0, 0.0, 2.0);
        }

        internal static void FillGlobalRules20(MetaSample s, Span<float> dst)
        {
            FillGlobalRules12(s, dst);
            var rules = s.GlobalRules12;
            for (int i = 12; i < 20; i++)
                dst[i] = i < (rules?.Length ?? 0) ? (float)Math.Clamp(rules[i], -50.0, 50.0) : 0f;
        }

        internal static EffectAtom[] BuildEffectAtoms(FairPlayer p, bool includeExtended = true)
        {
            var atoms = new List<EffectAtom>();
            var heroPower = p.HeroPower;
            if (heroPower != null && !heroPower.Unknown && !string.IsNullOrEmpty(heroPower.CardId))
                atoms.Add(new EffectAtom(heroPower.CardId, 0, Math.Clamp(heroPower.Cost, 0, 15) / 10.0,
                    heroPower.Exhausted ? 1.0 : 0.0));

            var seen = new HashSet<(string, int, int)>();
            foreach (var c in (p.PlayerEffects ?? Array.Empty<FairCard>()).Concat(p.Auras ?? Array.Empty<FairCard>()))
            {
                if (c.Unknown || string.IsNullOrEmpty(c.CardId)) continue;
                c.Tags.TryGetValue(GameTag.TAG_SCRIPT_DATA_NUM_1, out int s1);
                c.Tags.TryGetValue(GameTag.TAG_SCRIPT_DATA_NUM_2, out int s2);
                if (seen.Add((c.CardId, s1, s2)))
                    atoms.Add(new EffectAtom(c.CardId, 1, SignedLog1p(s1), SignedLog1p(s2)));
            }

            foreach (var c in p.Quests)
            {
                if (c.Unknown || string.IsNullOrEmpty(c.CardId)) continue;
                c.Tags.TryGetValue(GameTag.QUEST_PROGRESS, out int prog);
                c.Tags.TryGetValue(GameTag.QUEST_PROGRESS_TOTAL, out int total);
                atoms.Add(new EffectAtom(c.CardId, 2, (double)prog / Math.Max(1, total),
                    Math.Log(1.0 + Math.Max(0, prog))));
            }

            foreach (var c in p.Locations)
            {
                if (c.Unknown || string.IsNullOrEmpty(c.CardId)) continue;
                atoms.Add(new EffectAtom(c.CardId, 3, Math.Clamp(c.Durability, 0, 10) / 5.0,
                    c.Exhausted ? 1.0 : 0.0));
            }

            foreach (var kv in p.PublicTags)
            {
                if (kv.Value == 0) continue;
#if ENGINE_SOURCE
                if (kv.Key == SabberStoneCore.Actions.PayloadRules.CoinReplacement)
                {
                    var card = Cards.FromAssetId(kv.Value);
                    if (!string.IsNullOrEmpty(card?.Id))
                    {
                        atoms.Add(new EffectAtom(card.Id, 4, 1.0, 0.0));
                        continue;
                    }
                }
#endif
                atoms.Add(new EffectAtom($"TAG_{(int)kv.Key}", 4, SignedLog1p(kv.Value), 0.0));
            }

            if (includeExtended)
            {
                var weapon = p.Weapon;
                if (weapon != null && !weapon.Unknown && !string.IsNullOrEmpty(weapon.CardId))
                    atoms.Add(new EffectAtom(weapon.CardId, 5, Math.Clamp(weapon.Attack, 0, 15) / 5.0,
                        Math.Clamp(weapon.Durability, 0, 10) / 5.0));

                int knownSecrets = 0;
                foreach (var secret in p.Secrets)
                {
                    if (secret.Unknown || string.IsNullOrEmpty(secret.CardId)) continue;
                    atoms.Add(new EffectAtom(secret.CardId, 6, 1.0, 0.0));
                    knownSecrets++;
                }
                int unknownSecrets = p.SecretCount - knownSecrets;
                if (unknownSecrets > 0)
                    atoms.Add(new EffectAtom("UNKNOWN_SECRET", 6, Math.Clamp(unknownSecrets, 0, 5) / 5.0, 1.0));
            }

            return atoms.OrderBy(a => a.Kind).ThenBy(a => a.Id, StringComparer.Ordinal)
                .ThenBy(a => a.Val1).ThenBy(a => a.Val2).ToArray();
        }

        private static double SignedLog1p(int v) => v == 0 ? 0.0 : Math.Sign(v) * Math.Log(1.0 + Math.Abs((double)v));

        internal static void FillBoardAtomAttributes(BoardAtom m, Span<float> attrs) =>
            TurnValueExperiment.FillBoardAtomAttributes(m, attrs);

        internal static void FillDense64(FairPlayer own, FairPlayer enemy, int turn, IReadOnlyList<FairCard> hand, Span<float> raw)
        {
            long life = (long)own.Hero.Health + own.Hero.Armor;
            long other = (long)enemy.Hero.Health + enemy.Hero.Armor;

            long ownAtk = 0, ownHp = 0, ownTauntHp = 0, ownCostSum = 0, ownBoardReady = 0;
            int ownShields = 0, ownDr = 0;
            var ownBoard = own.Board;
            for (int i = 0; i < ownBoard.Count; i++)
            {
                var c = ownBoard[i];
                ownAtk += c.Attack;
                ownHp += c.Health;
                ownCostSum += c.Cost;
                if (c.Taunt) ownTauntHp += c.Health;
                if (c.DivineShield) ownShields++;
                if (DeckPlanEvaluator.Deathrattle(c)) ownDr++;
                if (!c.Frozen) ownBoardReady += c.Attack;
            }
            long ownReady = ownBoardReady + (own.Weapon == null ? 0L : own.Weapon.Attack);

            long enemyAtk = 0, enemyHp = 0, enemyTauntHp = 0, enemyCostSum = 0, enemyBoardReady = 0;
            int enemyShields = 0, enemyDr = 0;
            var enemyBoard = enemy.Board;
            for (int i = 0; i < enemyBoard.Count; i++)
            {
                var c = enemyBoard[i];
                enemyAtk += c.Attack;
                enemyHp += c.Health;
                enemyCostSum += c.Cost;
                if (c.Taunt) enemyTauntHp += c.Health;
                if (c.DivineShield) enemyShields++;
                if (DeckPlanEvaluator.Deathrattle(c)) enemyDr++;
                if (!c.Frozen) enemyBoardReady += c.Attack;
            }
            long enemyReady = enemyBoardReady + (enemy.Weapon == null ? 0L : enemy.Weapon.Attack);

            long handCostSum = 0;
            int unknownHandCount = 0;
            for (int i = 0; i < hand.Count; i++)
            {
                var c = hand[i];
                if (!c.Unknown) handCostSum += Math.Min(10, c.Cost);
                if (c.Unknown || string.IsNullOrEmpty(c.CardId)) unknownHandCount++;
            }

            raw[0] = 1f;
            raw[1] = Math.Min(turn, 30) / 10.0f;
            raw[2] = (float)(life / 10.0);
            raw[3] = (float)(other / 10.0);
            raw[4] = (float)(Math.Max(0, 12 - life) / 10.0);
            raw[5] = (float)(Math.Max(0, 12 - other) / 10.0);
            raw[6] = ownBoard.Count;
            raw[7] = enemyBoard.Count;
            raw[8] = (float)(ownAtk / 5.0);
            raw[9] = (float)(enemyAtk / 5.0);
            raw[10] = (float)(ownHp / 5.0);
            raw[11] = (float)(enemyHp / 5.0);
            raw[12] = (float)(ownTauntHp / 5.0);
            raw[13] = (float)(enemyTauntHp / 5.0);
            raw[14] = ownShields;
            raw[15] = enemyShields;
            raw[16] = hand.Count;
            raw[17] = enemy.Hand.Count;
            raw[18] = (float)(handCostSum / 10.0);
            raw[19] = (float)(own.BaseMana / 5.0);
            raw[20] = (float)(enemy.BaseMana / 5.0);
            raw[21] = Math.Min(30, own.DeckCount) / 10.0f;
            raw[22] = Math.Min(30, enemy.DeckCount) / 10.0f;
            raw[23] = own.Weapon == null ? 0f : (float)((long)own.Weapon.Attack * own.Weapon.Durability / 5.0);
            raw[24] = enemy.Weapon == null ? 0f : (float)((long)enemy.Weapon.Attack * enemy.Weapon.Durability / 5.0);
            raw[25] = (float)(ownCostSum / 10.0);
            raw[26] = (float)(enemyCostSum / 10.0);
            raw[27] = ownDr;
            raw[28] = enemyDr;
            raw[29] = (float)(Math.Max(0, enemyReady - life + 1) / 5.0);
            raw[30] = (float)(Math.Max(0, ownReady - other + 1) / 5.0);
            raw[31] = (float)(ownReady / 5.0);
            raw[32] = (float)(enemyReady / 5.0);

            raw[33] = own.PlayerId == 1 ? 1f : 0f;
            raw[34] = own.Hero.Armor / 10.0f;
            raw[35] = enemy.Hero.Armor / 10.0f;
            raw[36] = own.Hero.Health / 10.0f;
            raw[37] = enemy.Hero.Health / 10.0f;
            raw[38] = own.Quests.Count == 0 ? -1.0f : DeckPlanEvaluator.Tag(own.Quests[0], GameTag.QUEST_PROGRESS) / 10.0f;
            raw[39] = own.Quests.Count > 0 ? 1f : 0f;
            raw[40] = enemy.Quests.Count > 0 ? 1f : 0f;
            raw[41] = unknownHandCount;

            var ownCls = own.Class;
            for (int i = 0; i < 11; i++)
                raw[42 + i] = ownCls == AllElevenClasses[i] ? 1f : 0f;

            var enemyCls = enemy.Class;
            for (int i = 0; i < 11; i++)
                raw[53 + i] = enemyCls == AllElevenClasses[i] ? 1f : 0f;
        }

        internal static float EncodeCoinReplacement(int dbfId) =>
            dbfId == 127152 ? 1.0f : dbfId == 127153 ? 0.5f : dbfId == 127154 ? 0.25f : (dbfId > 0 ? 0.5f : 0.0f);

        internal static void FillAura4(FairPlayer own, FairPlayer enemy, Span<float> dst)
        {
            dst[0] = EncodeCoinReplacement(own.CoinReplacement);
            dst[1] = Math.Clamp(own.JadeGolem / 10.0f, 0f, 3f);
            dst[2] = EncodeCoinReplacement(enemy.CoinReplacement);
            dst[3] = Math.Clamp(enemy.JadeGolem / 10.0f, 0f, 3f);
        }

        private void NormalizeDense(Span<float> dense)
        {
            for (int i = 0; i < dense.Length; i++)
            {
                float c = Math.Clamp(dense[i], -50f, 50f);
                dense[i] = (c - DenseMean[i]) / DenseStd[i];
            }
        }

        private void PoolHand(IReadOnlyList<FairCard> hand, Span<float> dst, int d)
        {
            int hAttrDim = HandAttrW.Length / d;
            bool useDynamicHand = hAttrDim >= 8;
            Span<float> attrs = stackalloc float[hAttrDim];
            attrs.Clear();
            Span<float> sumV = d <= 64 ? stackalloc float[d] : new float[d];
            Span<float> maxV = d <= 64 ? stackalloc float[d] : new float[d];
            sumV.Clear();
            maxV.Fill(float.NegativeInfinity);
            int cnt = 0;

            for (int k = 0; k < hand.Count; k++)
            {
                var c = hand[k];
                if (c.Unknown || string.IsNullOrEmpty(c.CardId)) continue;
                cnt++;
                var def = useDynamicHand ? TryCard(c.CardId) : null;
                int printed = useDynamicHand ? (def?.Cost ?? c.Cost) : GetPrintedCost(c.CardId, c.Cost);
                attrs[0] = (float)(Math.Min(15, c.Cost) / 10.0);
                attrs[1] = (float)(Math.Clamp(printed - c.Cost, -5, 10) / 5.0);
                if (hAttrDim >= 4)
                {
                    var (s1Log, hasS1) = HandScriptDataFeatures(c);
                    attrs[2] = (float)s1Log;
                    attrs[3] = (float)hasS1;
                }
                if (useDynamicHand)
                {
                    var (statBoost, kwScore, hasAttached, statsTotal) = HandDynamicFeatures(c, def);
                    attrs[4] = (float)statBoost;
                    attrs[5] = (float)kwScore;
                    attrs[6] = (float)hasAttached;
                    attrs[7] = (float)statsTotal;
                }
                AccumulateToken(c.CardId, attrs, HandAttrW, HandAttrB, sumV, maxV, useDynamicHand);
            }
            if (cnt == 0) return;
            float inv = 1.0f / cnt;
            for (int i = 0; i < d; i++) { dst[i] = sumV[i] * inv; dst[d + i] = maxV[i]; }
        }

        private void PoolBoard(FairPlayer p, Span<float> dst, int d)
        {
            int bAttrDim = BoardAttrW.Length / d;
            Span<float> attrs = stackalloc float[bAttrDim];
            Span<float> sumV = d <= 64 ? stackalloc float[d] : new float[d];
            Span<float> maxV = d <= 64 ? stackalloc float[d] : new float[d];
            sumV.Clear();
            maxV.Fill(float.NegativeInfinity);
            int cnt = 0;

            var board = p.Board;
            for (int k = 0; k < board.Count; k++)
            {
                var c = board[k];
                if (c.Unknown || string.IsNullOrEmpty(c.CardId)) continue;
                cnt++;
                attrs[0] = (float)(Math.Min(30, c.Attack) / 10.0);
                attrs[1] = (float)(Math.Min(30, c.Health) / 10.0);
                attrs[2] = c.Taunt ? 1f : 0f;
                attrs[3] = c.DivineShield ? 1f : 0f;
                attrs[4] = c.Frozen ? 1f : 0f;
                attrs[5] = DeckPlanEvaluator.Deathrattle(c) ? 1f : 0f;
                attrs[6] = 0f;
                if (bAttrDim == 14)
                {
                    var extra = MinionExtraFeatures(c);
                    attrs[7] = (float)extra.Lifesteal;
                    attrs[8] = (float)extra.Poisonous;
                    attrs[9] = (float)extra.Reborn;
                    attrs[10] = (float)extra.Windfury;
                    attrs[11] = (float)extra.ElusiveStealth;
                    attrs[12] = (float)extra.DeathVal;
                    attrs[13] = (float)extra.EffectThreat;
                }
                AccumulateToken(c.CardId, attrs, BoardAttrW, BoardAttrB, sumV, maxV);
            }

            attrs.Clear();
            attrs[6] = 1f;
            var locs = p.Locations;
            for (int k = 0; k < locs.Count; k++)
            {
                var loc = locs[k];
                if (loc.Unknown || string.IsNullOrEmpty(loc.CardId)) continue;
                cnt++;
                attrs[1] = (float)(loc.Durability / 5.0);
                if (bAttrDim == 14) attrs[13] = (float)LocationEffectThreat(loc);
                AccumulateToken(loc.CardId, attrs, BoardAttrW, BoardAttrB, sumV, maxV);
            }

            if (cnt == 0) return;
            float invSqrt = 1.0f / MathF.Sqrt(cnt);
            for (int i = 0; i < d; i++) { dst[i] = sumV[i] * invSqrt; dst[d + i] = maxV[i]; }
        }

        private void AccumulateToken(string cardId, ReadOnlySpan<float> attrs, ReadOnlySpan<float> weights,
            ReadOnlySpan<float> bias, Span<float> sumV, Span<float> maxV, bool projectBeforeEmbedding = false)
        {
            int d = sumV.Length;
            int eOff = VocabId(cardId) * d;
            for (int i = 0; i < d; i++)
            {
                int wOff = i * attrs.Length;
                float val = projectBeforeEmbedding ? 0f : CardEmb[eOff + i] + bias[i];
                for (int a = 0; a < attrs.Length; a++) val += weights[wOff + a] * attrs[a];
                if (projectBeforeEmbedding) val = CardEmb[eOff + i] + (val + bias[i]);
                sumV[i] += val;
                if (val > maxV[i]) maxV[i] = val;
            }
        }

        private void PoolDeckDict(IReadOnlyDictionary<string, int> deck, Span<float> dst, int d)
        {
            if (deck == null || deck.Count == 0) return;
            int total = 0;
            ReadOnlySpan<float> embAll = CardEmb;
            foreach (var kv in deck)
            {
                if (kv.Value <= 0) continue;
                total += kv.Value;
                int eOff = VocabId(kv.Key) * d;
                float w = kv.Value;
                for (int i = 0; i < d; i++) dst[i] += w * embAll[eOff + i];
            }
            if (total == 0) return;
            float inv = 1.0f / total;
            for (int i = 0; i < d; i++) dst[i] *= inv;
        }

        private void PoolFreqDeck(IReadOnlyList<CardFrequency> table, Span<float> dst, int d)
        {
            if (table == null || table.Count == 0) return;
            double total = 0;
            ReadOnlySpan<float> embAll = CardEmb;
            for (int k = 0; k < table.Count; k++)
            {
                var cf = table[k];
                if (cf.Weight <= 0) continue;
                total += cf.Weight;
                int eOff = VocabId(cf.CardId) * d;
                float w = (float)cf.Weight;
                for (int i = 0; i < d; i++) dst[i] += w * embAll[eOff + i];
            }
            if (total <= 0) return;
            float inv = (float)(1.0 / total);
            for (int i = 0; i < d; i++) dst[i] *= inv;
        }

        private void PoolIdList(IReadOnlyList<string> ids, Span<float> dst, int d)
        {
            if (ids == null || ids.Count == 0) return;
            ReadOnlySpan<float> embAll = CardEmb;
            for (int k = 0; k < ids.Count; k++)
            {
                int eOff = VocabId(ids[k]) * d;
                for (int i = 0; i < d; i++) dst[i] += embAll[eOff + i];
            }
            float inv = 1.0f / ids.Count;
            for (int i = 0; i < d; i++) dst[i] *= inv;
        }

        public float PredictLogit(
            FairPlayer own, FairPlayer enemy, int turn,
            IReadOnlyDictionary<string, int> ownDeck,
            IReadOnlyList<FairCard> hand,
            IReadOnlyList<string> oppPlayed)
        {
            int d = EmbDim;
            int denseDim = DenseMean.Length;
            bool useEffects = EffectAttrW != null && EffectAttrW.Length > 0;
            int totalIn = denseDim + (useEffects ? 10 : 8) * d;
            Span<float> inp = totalIn <= 512 ? stackalloc float[totalIn] : new float[totalIn];
            inp.Clear();

            FillLiveDense(own, enemy, turn, hand, inp.Slice(0, denseDim));

            PoolHand(hand, inp.Slice(denseDim, 2 * d), d);
            PoolBoard(own, inp.Slice(denseDim + 2 * d, 2 * d), d);
            PoolBoard(enemy, inp.Slice(denseDim + 4 * d, 2 * d), d);
            PoolDeckDict(ownDeck, inp.Slice(denseDim + 6 * d, d), d);
            PoolIdList(oppPlayed, inp.Slice(denseDim + 7 * d, d), d);
            if (useEffects)
            {
                PoolEffectsMean(BuildEffectAtoms(own, includeExtended: false), inp.Slice(denseDim + 8 * d, d), d);
                PoolEffectsMean(BuildEffectAtoms(enemy, includeExtended: false), inp.Slice(denseDim + 9 * d, d), d);
            }

            return ForwardNormalized(inp);
        }

        public float PredictLogitWithFreqDeck(
            FairPlayer own, FairPlayer enemy, int turn,
            IReadOnlyList<CardFrequency> deckTable,
            IReadOnlyList<FairCard> hand,
            IReadOnlyList<string> oppPlayed)
        {
            int d = EmbDim;
            int denseDim = DenseMean.Length;
            bool useEffects = EffectAttrW != null && EffectAttrW.Length > 0;
            int totalIn = denseDim + (useEffects ? 10 : 8) * d;
            Span<float> inp = totalIn <= 512 ? stackalloc float[totalIn] : new float[totalIn];
            inp.Clear();

            FillLiveDense(own, enemy, turn, hand, inp.Slice(0, denseDim));

            PoolHand(hand, inp.Slice(denseDim, 2 * d), d);
            PoolBoard(own, inp.Slice(denseDim + 2 * d, 2 * d), d);
            PoolBoard(enemy, inp.Slice(denseDim + 4 * d, 2 * d), d);
            PoolFreqDeck(deckTable, inp.Slice(denseDim + 6 * d, d), d);
            PoolIdList(oppPlayed, inp.Slice(denseDim + 7 * d, d), d);
            if (useEffects)
            {
                PoolEffectsMean(BuildEffectAtoms(own, includeExtended: false), inp.Slice(denseDim + 8 * d, d), d);
                PoolEffectsMean(BuildEffectAtoms(enemy, includeExtended: false), inp.Slice(denseDim + 9 * d, d), d);
            }

            return ForwardNormalized(inp);
        }

        private void FillLiveDense(FairPlayer own, FairPlayer enemy, int turn, IReadOnlyList<FairCard> hand,
            Span<float> dense)
        {
            FillDense64(own, enemy, turn, hand, dense.Slice(0, 64));
            if (dense.Length == 76)
            {
                var rules = BuildGlobalRules12(own, enemy);
                for (int i = 0; i < 12; i++) dense[64 + i] = (float)Math.Clamp(rules[i], -50.0, 50.0);
            }
            else if (dense.Length >= 68) FillAura4(own, enemy, dense.Slice(64, 4));
            NormalizeDense(dense);
        }

        public float PredictLogit(MetaSample s)
        {
            int d = EmbDim;
            int denseDim = DenseMean.Length;
            bool useEffects = EffectAttrW != null && EffectAttrW.Length > 0;
            int totalIn = denseDim + (useEffects ? 10 : 8) * d;
            Span<float> inp = totalIn <= 512 ? stackalloc float[totalIn] : new float[totalIn];
            inp.Clear();

            if (denseDim == 76)
            {
                for (int i = 0; i < 64; i++) inp[i] = Math.Clamp((float)s.Dense64[i], -50f, 50f);
                FillGlobalRules12(s, inp.Slice(64, 12));
            }
            else
            {
                for (int i = 0; i < 64; i++) inp[i] = (float)s.Dense64[i];
                if (denseDim >= 68 && s.Aura4 != null)
                    for (int i = 0; i < Math.Min(4, s.Aura4.Length); i++) inp[64 + i] = (float)s.Aura4[i];
            }
            NormalizeDense(inp.Slice(0, denseDim));

            PoolHand(s.Hand, inp.Slice(denseDim, 2 * d), d);
            PoolBoard(s.OwnBoard, inp.Slice(denseDim + 2 * d, 2 * d), d);
            PoolBoard(s.EnemyBoard, inp.Slice(denseDim + 4 * d, 2 * d), d);
            PoolCountAtomsMean(s.OwnDeck, inp.Slice(denseDim + 6 * d, d), d);
            PoolCountAtomsMean(s.OppPlayed, inp.Slice(denseDim + 7 * d, d), d);
            if (useEffects)
            {
                PoolEffectsMean(s.OwnEffects, inp.Slice(denseDim + 8 * d, d), d);
                PoolEffectsMean(s.EnemyEffects, inp.Slice(denseDim + 9 * d, d), d);
            }

            return ForwardNormalized(inp);
        }

        private void PoolHand(CardAtom[] items, Span<float> dst, int d)
        {
            if (items == null || items.Length == 0) return;
            int hAttrDim = HandAttrW.Length / d;
            bool useDynamicHand = hAttrDim >= 8;
            Span<float> attrs = stackalloc float[hAttrDim];
            attrs.Clear();
            Span<float> sumV = d <= 64 ? stackalloc float[d] : new float[d];
            Span<float> maxV = d <= 64 ? stackalloc float[d] : new float[d];
            sumV.Clear();
            maxV.Fill(float.NegativeInfinity);
            foreach (var c in items)
            {
                attrs[0] = (float)c.Cost;
                attrs[1] = (float)c.CostDelta;
                if (hAttrDim >= 4)
                {
                    attrs[2] = (float)c.ScriptData1Log;
                    attrs[3] = (float)c.HasScriptData1;
                }
                if (useDynamicHand)
                {
                    attrs[4] = (float)c.HandStatBoost;
                    attrs[5] = (float)c.HandKeywordScore;
                    attrs[6] = (float)c.HasAttachedOrStored;
                    attrs[7] = (float)c.HandStatsTotal;
                }
                AccumulateToken(c.Id, attrs, HandAttrW, HandAttrB, sumV, maxV, useDynamicHand);
            }
            float inv = 1.0f / items.Length;
            for (int i = 0; i < d; i++) { dst[i] = sumV[i] * inv; dst[d + i] = maxV[i]; }
        }

        private void PoolBoard(BoardAtom[] items, Span<float> dst, int d)
        {
            if (items == null || items.Length == 0) return;
            int bAttrDim = BoardAttrW.Length / d;
            Span<float> attrs = stackalloc float[bAttrDim];
            Span<float> sumV = d <= 64 ? stackalloc float[d] : new float[d];
            Span<float> maxV = d <= 64 ? stackalloc float[d] : new float[d];
            sumV.Clear();
            maxV.Fill(float.NegativeInfinity);
            foreach (var m in items)
            {
                FillBoardAtomAttributes(m, attrs);
                AccumulateToken(m.Id, attrs, BoardAttrW, BoardAttrB, sumV, maxV);
            }
            float invSqrt = 1.0f / MathF.Sqrt(items.Length);
            for (int i = 0; i < d; i++) { dst[i] = sumV[i] * invSqrt; dst[d + i] = maxV[i]; }
        }

        private void PoolEffectsMean(EffectAtom[] items, Span<float> dst, int d)
        {
            dst.Clear();
            if (items == null || items.Length == 0 || EffectAttrW == null) return;

            Span<float> attrs = stackalloc float[7];
            ReadOnlySpan<float> weights = EffectAttrW;
            int count = 0;
            foreach (var a in items)
            {
                if (a.Kind >= 5) continue;
                count++;
                for (int k = 0; k < 5; k++) attrs[k] = a.Kind == k ? 1f : 0f;
                attrs[5] = (float)Math.Clamp(a.Val1, -10.0, 10.0);
                attrs[6] = (float)Math.Clamp(a.Val2, -10.0, 10.0);
                int eOff = VocabId(a.Id) * d;
                for (int i = 0; i < d; i++)
                {
                    float projected = EffectAttrB[i] + DotSimd(weights.Slice(i * 7, 7), attrs);
                    dst[i] += CardEmb[eOff + i] + projected;
                }
            }
            if (count > 0)
                for (int i = 0; i < d; i++) dst[i] /= count;
        }

        private void PoolCountAtomsMean(CountAtom[] items, Span<float> dst, int d)
        {
            if (items == null || items.Length == 0) return;
            int total = 0;
            ReadOnlySpan<float> embAll = CardEmb;
            for (int k = 0; k < items.Length; k++)
            {
                int cnt = items[k].Count;
                if (cnt <= 0) continue;
                total += cnt;
                int eOff = VocabId(items[k].Id) * d;
                float w = cnt;
                for (int i = 0; i < d; i++) dst[i] += w * embAll[eOff + i];
            }
            if (total == 0) return;
            float inv = 1.0f / total;
            for (int i = 0; i < d; i++) dst[i] *= inv;
        }
    }

    internal sealed class MetaSearchEnsemble
    {
        private readonly MetaSearchNet[] _nets;

        private MetaSearchEnsemble(MetaSearchNet[] nets) => _nets = nets;

        public static MetaSearchEnsemble Load(string spec)
        {
            V5PathGuard.OnV5Entry("MetaSearchEnsemble.Load");
            var paths = spec.Split('|', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            if (paths.Length == 0) throw new ArgumentException("Empty meta search model spec.");
            var nets = paths.Select(p => JsonSerializer.Deserialize<MetaSearchNet>(File.ReadAllText(p))).ToArray();
            return new MetaSearchEnsemble(nets);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public double PredictLogit(
            FairPlayer own, FairPlayer enemy, int turn,
            IReadOnlyDictionary<string, int> ownDeck,
            IReadOnlyList<FairCard> hand,
            IReadOnlyList<string> oppPlayed)
        {
            V5PathGuard.OnV5Entry("MetaSearchEnsemble.PredictLogit");
            double sum = 0;
            for (int i = 0; i < _nets.Length; i++)
                sum += _nets[i].PredictLogit(own, enemy, turn, ownDeck, hand, oppPlayed);
            return sum / _nets.Length;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public double PredictLogitWithFreqDeck(
            FairPlayer own, FairPlayer enemy, int turn,
            IReadOnlyList<CardFrequency> deckTable,
            IReadOnlyList<FairCard> hand,
            IReadOnlyList<string> oppPlayed)
        {
            double sum = 0;
            for (int i = 0; i < _nets.Length; i++)
                sum += _nets[i].PredictLogitWithFreqDeck(own, enemy, turn, deckTable, hand, oppPlayed);
            return sum / _nets.Length;
        }

        public double PredictLogit(MetaSample s)
        {
            V5PathGuard.OnV5Entry("MetaSearchEnsemble.PredictLogit");
            double sum = 0;
            for (int i = 0; i < _nets.Length; i++)
                sum += _nets[i].PredictLogit(s);
            return sum / _nets.Length;
        }

        public Func<FairPlayer, FairPlayer, int, IReadOnlyDictionary<string, int>, IReadOnlyList<FairCard>, IReadOnlyList<string>, double, bool, double> SearchHook => null;

        internal static MetaSample BuildTurn0MetaSample(
            int seat,
            string ownDeckLabel,
            string oppDeckLabel,
            bool hasCoin,
            CardClass ownClass,
            CardClass oppClass,
            IReadOnlyList<(string Id, int Cost)> handCards,
            IReadOnlyDictionary<string, int> ownDeckCounts,
            int enemyHandCount,
            int enemyDeckCount)
        {
            var handAtoms = new CardAtom[handCards.Count];
            double handCostSum = 0;
            for (int i = 0; i < handCards.Count; i++)
            {
                var (cid, cost) = handCards[i];
                int printed = GetPrintedCost(cid, cost);
                handCostSum += Math.Min(10, cost);
                handAtoms[i] = new CardAtom(cid, Math.Min(15, cost) / 10.0, Math.Clamp(printed - cost, -5, 10) / 5.0, cost <= 1 ? 1.0 : 0.0);
            }

            int ownDeckCount = 0;
            var ownDeckAtoms = ownDeckCounts.Where(kv => kv.Value > 0)
                .OrderBy(kv => kv.Key, StringComparer.Ordinal)
                .Select(kv => { ownDeckCount += kv.Value; return new CountAtom(kv.Key, kv.Value); })
                .ToArray();

            var d64 = new double[64];
            d64[0] = 1.0;
            d64[1] = 0.0; // Strict Turn=0 marker for unified post-mulligan state
            d64[2] = 3.0; d64[3] = 3.0;
            d64[16] = handCards.Count;
            d64[17] = enemyHandCount;
            d64[18] = handCostSum / 10.0;
            d64[19] = 0.2; d64[20] = 0.2;
            d64[21] = Math.Min(30, ownDeckCount) / 10.0;
            d64[22] = Math.Min(30, enemyDeckCount) / 10.0;
            d64[33] = hasCoin ? 0.0 : 1.0;
            d64[36] = 3.0; d64[37] = 3.0;
            d64[38] = -1.0;

            int ownClsIdx = Array.IndexOf(AllElevenClasses, ownClass);
            int oppClsIdx = Array.IndexOf(AllElevenClasses, oppClass);
            if (ownClsIdx >= 0) d64[42 + ownClsIdx] = 1.0;
            if (oppClsIdx >= 0) d64[53 + oppClsIdx] = 1.0;

            return new MetaSample(seat, ownDeckLabel, oppDeckLabel, 0,
                d64, handAtoms, [], [], ownDeckAtoms, []);
        }

        public IReadOnlyList<int> ChooseMulligan(
            MulliganCard[] offered,
            bool hasCoin,
            IReadOnlyList<string> deckCardIds,
            CardClass ownClass,
            CardClass oppClass,
            int seed,
            int drawsPerMask = 16,
            Func<string, bool, double> mullBonus = null)
        {
            V5PathGuard.OnV5Entry("MetaSearchEnsemble.ChooseMulligan");
            return ChooseMulliganWith(PredictLogit, offered, hasCoin, deckCardIds, ownClass, oppClass, seed, drawsPerMask, mullBonus);
        }

        internal static IReadOnlyList<int> ChooseMulliganWith(Func<MetaSample, double> predict,
            MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask, Func<string, bool, double> mullBonus,
            Func<MetaSample[], float[]> predictBatch = null)
        {
            var toggleable = offered.Where(c => c.CardId != "GAME_005").OrderBy(c => c.EntityId).ToArray();
            if (toggleable.Length == 0) return Array.Empty<int>();

            var forcedIds = new HashSet<int>(
                toggleable.Where(c => QuestValue.IsQuest(c.CardId))
                    .GroupBy(c => c.CardId)
                    .Select(g => g.First().EntityId));
            var free = toggleable.Where(c => !forcedIds.Contains(c.EntityId)).ToArray();
            if (free.Length == 0)
                return Array.AsReadOnly(toggleable.Where(c => forcedIds.Contains(c.EntityId)).Select(c => c.EntityId).ToArray());

            var pool = new List<string>(deckCardIds);
            foreach (var c in toggleable) pool.Remove(c.CardId);

            var forcedCards = toggleable.Where(c => forcedIds.Contains(c.EntityId)).ToArray();
            var bestKeep = Array.Empty<int>();
            double bestScore = double.NegativeInfinity;
            int totalMasks = 1 << free.Length;
            var workPool = new string[pool.Count];
            var batch = predictBatch == null ? null : new MetaSample[checked(totalMasks * drawsPerMask)];
            var keeps = predictBatch == null ? null : new List<MulliganCard>[totalMasks];

            void Consider(List<MulliganCard> kept, double scoreSum)
            {
                double avg = scoreSum / drawsPerMask;
                if (mullBonus != null)
                    foreach (var kc in kept) avg += mullBonus(kc.CardId, hasCoin);
                if (avg > bestScore)
                {
                    bestScore = avg;
                    bestKeep = kept.Select(c => c.EntityId).OrderBy(id => id).ToArray();
                }
            }

            for (int mask = 0; mask < totalMasks; mask++)
            {
                var kept = new List<MulliganCard>(forcedCards.Length + free.Length);
                var rejected = new List<MulliganCard>(free.Length);
                kept.AddRange(forcedCards);
                for (int i = 0; i < free.Length; i++)
                    if ((mask & (1 << i)) != 0) kept.Add(free[i]);
                    else rejected.Add(free[i]);

                int numReplace = Math.Min(workPool.Length, rejected.Count);
                bool drawTurn1 = !hasCoin && workPool.Length > 0;
                var rng = new Random(unchecked(seed ^ (mask * 7919 + 17)));
                double scoreSum = 0;

                for (int d = 0; d < drawsPerMask; d++)
                {
                    pool.CopyTo(workPool);
                    for (int k = 0; k < numReplace; k++)
                    {
                        int j = k + rng.Next(workPool.Length - k);
                        (workPool[k], workPool[j]) = (workPool[j], workPool[k]);
                    }

                    var handCards = new List<(string Id, int Cost)>(toggleable.Length + (hasCoin || drawTurn1 ? 1 : 0));
                    foreach (var kc in kept) handCards.Add((kc.CardId, kc.Cost));
                    // Return swapped-out entities only after sampling all replacements.
                    for (int k = 0; k < numReplace; k++)
                    {
                        handCards.Add((workPool[k], GetPrintedCost(workPool[k], 3)));
                        workPool[k] = rejected[k].CardId;
                    }
                    for (int k = numReplace; k < rejected.Count; k++)
                        handCards.Add((rejected[k].CardId, rejected[k].Cost));

                    int turn1Index = drawTurn1 ? rng.Next(workPool.Length) : -1;
                    if (drawTurn1)
                    {
                        var id = workPool[turn1Index];
                        handCards.Add((id, GetPrintedCost(id, 3)));
                    }
                    if (hasCoin) handCards.Add(("GAME_005", 0));

                    var remCounts = new Dictionary<string, int>(32, StringComparer.Ordinal);
                    for (int k = 0; k < workPool.Length; k++)
                        if (k != turn1Index)
                            remCounts[workPool[k]] = remCounts.GetValueOrDefault(workPool[k]) + 1;

                    var sample = BuildTurn0MetaSample(
                        hasCoin ? 2 : 1, "", "", hasCoin, ownClass, oppClass,
                        handCards, remCounts, hasCoin ? 4 : 5, 26);
                    if (batch == null) scoreSum += predict(sample);
                    else batch[mask * drawsPerMask + d] = sample;
                }

                if (keeps == null) Consider(kept, scoreSum);
                else keeps[mask] = kept;
            }

            if (batch != null)
            {
                var values = predictBatch(batch);
                if (values.Length != batch.Length)
                    throw new InvalidDataException("Mulligan evaluation returned the wrong number of values.");
                for (int mask = 0; mask < totalMasks; mask++)
                {
                    double scoreSum = 0;
                    for (int d = 0; d < drawsPerMask; d++) scoreSum += values[mask * drawsPerMask + d];
                    Consider(keeps[mask], scoreSum);
                }
            }

            return Array.AsReadOnly(bestKeep);
        }

        public (
            Func<FairPlayer, FairPlayer, int, IReadOnlyDictionary<string, int>, IReadOnlyList<FairCard>, IReadOnlyList<string>, double, bool, double> SearchHook,
            Func<FairBotState, FairFacts, DeckPlanEvaluator, string[], BrainOptions, double> ReplyHook
        ) CreateHooks(double hMix, double nnScale, string replyMode, Func<IReadOnlyList<string>> ownPublicPlayedProvider = null)
        {
            V5PathGuard.OnV5Entry("MetaSearchEnsemble.CreateHooks");
            return CreateHooksWith(PredictLogit, PredictLogitWithFreqDeck, hMix, nnScale, replyMode, ownPublicPlayedProvider);
        }

        internal static (
            Func<FairPlayer, FairPlayer, int, IReadOnlyDictionary<string, int>, IReadOnlyList<FairCard>, IReadOnlyList<string>, double, bool, double> SearchHook,
            Func<FairBotState, FairFacts, DeckPlanEvaluator, string[], BrainOptions, double> ReplyHook
        ) CreateHooksWith(
            Func<FairPlayer, FairPlayer, int, IReadOnlyDictionary<string, int>, IReadOnlyList<FairCard>, IReadOnlyList<string>, double> predict,
            Func<FairPlayer, FairPlayer, int, IReadOnlyList<CardFrequency>, IReadOnlyList<FairCard>, IReadOnlyList<string>, double> predictWithFreqDeck,
            double hMix, double nnScale, string replyMode, Func<IReadOnlyList<string>> ownPublicPlayedProvider)
        {
            Func<FairPlayer, FairPlayer, int, IReadOnlyDictionary<string, int>, IReadOnlyList<FairCard>, IReadOnlyList<string>, double, bool, double> searchHook =
                (own, enemy, turn, deck, hand, oppPlayed, handcraftedValue, reversed) =>
                {
                    if (reversed && replyMode == "off") return handcraftedValue;
                    double v = predict(own, enemy, turn, deck, hand, oppPlayed);
                    return hMix * handcraftedValue + nnScale * v;
                };

            Func<FairBotState, FairFacts, DeckPlanEvaluator, string[], BrainOptions, double> replyHook = null;
            if (string.Equals(replyMode, "sym", StringComparison.OrdinalIgnoreCase))
            {
                replyHook = (oppState, ourLeafFacts, evaluator, oppPlayed, brain) =>
                {
                    var sf = oppState.Facts;
                    var opp = sf.Own;
                    var us = sf.Opponent;
                    if (opp.PlayState == PlayState.WON || us.PlayState == PlayState.LOST) return 1000000;
                    if (opp.PlayState == PlayState.LOST || us.PlayState == PlayState.WON) return -1000000;
                    if (opp.PlayState == PlayState.TIED) return -100;

                    var deckTable = (brain == null || brain.ReplyPrior != ReplyPrior.Class)
                        ? DeckInference.Table(opp.Class, oppPlayed, brain)
                        : CardFrequencies.ForOrEmpty(opp.Class);
                    var ownPublic = ownPublicPlayedProvider?.Invoke() ?? Array.Empty<string>();
                    double vOpp = predictWithFreqDeck(opp, us, sf.Turn, deckTable, opp.Hand, ownPublic);

                    if (hMix == 0.0) return nnScale * vOpp;

                    double hOpp;
                    var prev = DeckPlanEvaluator.NeuralSearchOverride;
                    DeckPlanEvaluator.NeuralSearchOverride = null;
                    try
                    {
                        hOpp = -evaluator.ReplyValue(sf, ourLeafFacts, oppState.ForReplyHand(ourLeafFacts));
                    }
                    finally
                    {
                        DeckPlanEvaluator.NeuralSearchOverride = prev;
                    }
                    return hMix * hOpp + nnScale * vOpp;
                };
            }

            return (searchHook, replyHook);
        }
    }

    // meta-verify <modelSpec> <verify-samples.jsonl> <verify-refs.json>
    public static int MetaVerify(string[] args)
    {
        if (args.Length < 3)
        {
            Console.Error.WriteLine("Usage: Experiment meta-verify <modelSpec> <verify-samples.jsonl> <verify-refs.json>");
            return 2;
        }
        var ens = MetaSearchEnsemble.Load(args[0]);
        var refs = JsonSerializer.Deserialize<double[]>(File.ReadAllText(args[2]));
        var samples = File.ReadLines(args[1]).Select(l => JsonSerializer.Deserialize<MetaSample>(l)).ToArray();
        if (samples.Length != refs.Length)
            throw new InvalidDataException($"Length mismatch: samples={samples.Length}, refs={refs.Length}");

        double maxErr = 0;
        for (int i = 0; i < samples.Length; i++)
        {
            double pred = ens.PredictLogit(samples[i]);
            double err = Math.Abs(pred - refs[i]);
            if (err > maxErr) maxErr = err;
        }

        // Benchmark 10,000 calls using real FairFacts snapshots
        var meta = ExperimentMeta.Load("black-empire");
        var decks = LabReadDecks("all", meta, "standard-decks-top50.json");
        InstallPool(decks);
        var brain = new BrainOptions(replyPrior: ReplyPrior.Inferred, inferenceFloor: 0.15,
            excludedDecks: LocalDecks.PlayerCoreStarterDecks.Select(d => d.Id));
        var pilot = BuildCleanGolden(decks[0], brain);
        var game = CreateGame(decks[0], decks[1], 1, 4500000, meta);
        while (game.State != State.COMPLETE && game.Step == Step.BEGIN_MULLIGAN)
        {
            var legal = Legal(game, 0);
            Apply(game, GoldenMulliganTask(game, legal[0].Controller.PlayerId, decks[0], pilot, legal));
        }
        var fair = pilot.Options.FairViewFactory(game, 1, 4500000, LabDeckStyles.StyleFor(LabArchetype(decks[0])));
        var f = fair.Facts;
        var dummyPlayed = new[] { "CORE_EX1_606" };
        double sink = 0;
        for (int i = 0; i < 200; i++) sink += ens.PredictLogit(f.Own, f.Opponent, f.Turn, f.OwnDeckKnowledge, f.Own.Hand, dummyPlayed);

        var sw = Stopwatch.StartNew();
        const int benchN = 10000;
        for (int i = 0; i < benchN; i++)
            sink += ens.PredictLogit(f.Own, f.Opponent, f.Turn, f.OwnDeckKnowledge, f.Own.Hand, dummyPlayed);
        sw.Stop();
        double usPerCall = sw.Elapsed.TotalMilliseconds * 1000.0 / benchN;

        Console.WriteLine(JsonSerializer.Serialize(new
        {
            Count = samples.Length,
            MaxAbsError = maxErr,
            UsPerCall = Math.Round(usPerCall, 3),
            BenchSink = Math.Round(sink, 4)
        }));
        return maxErr < 1e-4 ? 0 : 1;
    }

    // mull-test <modelSpec> [decks=standard-decks-top50.json]
    public static int MullTest(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: Experiment mull-test <modelSpec> [decks=standard-decks-top50.json]");
            return 2;
        }
        var ens = MetaSearchEnsemble.Load(args[0]);
        var meta = ExperimentMeta.Load("black-empire");
        string decksFile = args.Length >= 2 ? args[1] : "standard-decks-top50.json";
        var decks = LabReadDecks("all", meta, decksFile);
        int[] indices = [0, 33, 1, 3, 5]; // 防战, 蛋战, 艾雅贼, 法术萨（Mug）, 快攻德

        foreach (int idx in indices)
        {
            var d = decks[idx];
            var cards = d.Main.Take(4).Select((c, k) => new MulliganCard(k + 1, c.Id, c.Cost)).ToArray();
            if (d.Label == "防战")
            {
                var q = d.Main.FirstOrDefault(c => c.Id == "TLC_602");
                var exp = d.Main.Where(c => c.Id != "TLC_602").OrderByDescending(c => c.Cost).Take(2).ToArray();
                var cheap = d.Main.Where(c => c.Id != "TLC_602" && c.Cost <= 2).Take(1).ToArray();
                var custom = (q != null ? new[] { q }.Concat(exp).Concat(cheap) : exp.Concat(cheap)).Take(4)
                    .Select((c, k) => new MulliganCard(k + 1, c.Id, c.Cost)).ToArray();
                cards = custom;
            }
            var sw = Stopwatch.StartNew();
            var keepIds = ens.ChooseMulligan(cards, hasCoin: true, d.Main.Select(c => c.Id).ToArray(),
                d.Hero.Class, CardClass.HUNTER, seed: 4500000 + idx);
            sw.Stop();
            var keptCards = cards.Where(c => keepIds.Contains(c.EntityId)).Select(c => $"{c.CardId}({c.Cost})").ToArray();
            var offCards = cards.Select(c => $"{c.CardId}({c.Cost})").ToArray();
            Console.WriteLine($"{d.Label,-8} ms={sw.Elapsed.TotalMilliseconds,5:F2} offered=[{string.Join(",", offCards)}] kept=[{string.Join(",", keptCards)}]");
            if (d.Label == "防战" && !cards.Any(c => c.CardId == "TLC_602" && keepIds.Contains(c.EntityId)))
                throw new InvalidDataException("防战 failed to keep TLC_602 quest!");
        }
        return 0;
    }
}
