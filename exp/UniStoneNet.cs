using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;
using SabberStoneCore.Enums;
using static TurnValueExperiment.MetaTransformerNet;

internal static partial class TurnValueExperiment
{
    internal sealed class UniStoneNet
    {
        private const int ActionSize = 12;
        private const int StackFloatLimit = 4096;
        private const int HandZone = 1, OwnBoardZone = 2, EnemyBoardZone = 3, OwnEffectZone = 4, EnemyEffectZone = 5;

        public double AnchorSlope { get; set; }
        public double AnchorBias { get; set; }
        public double Blend { get; set; } = 0.6;
        public int EmbDim { get; set; } = 32;
        public int DModel { get; set; } = 64;
        public int NHeads { get; set; } = 4;
        public int FfnDim { get; set; } = 128;
        public int FastH1 { get; set; } = 128;
        public int FastH2 { get; set; } = 64;
        public int PolicyHidden { get; set; } = 64;
        public int BoardAttrDim { get; set; } = 14;
        public int EffectAttrDim { get; set; } = 7;
        public int GlobalRulesDim { get; set; } = 12;
        public float LnEps { get; set; } = 1e-5f;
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
        public float[] FastLnGamma { get; set; }
        public float[] FastLnBeta { get; set; }
        public float[] FastFc1W { get; set; }
        public float[] FastFc1B { get; set; }
        public float[] FastFc2W { get; set; }
        public float[] FastFc2B { get; set; }
        public float[] FastValW { get; set; }
        [JsonRequired] public float FastValB { get; set; }
        public float[] OppReplyW { get; set; }
        [JsonRequired] public float OppReplyB { get; set; }
        public float[] ClsProjW { get; set; }
        public float[] ClsProjB { get; set; }
        public float[] TokProjW { get; set; }
        public float[] TokProjB { get; set; }
        public float[] ZoneEmb { get; set; }
        public TransformerBlockWeights[] Blocks { get; set; }
        public float[] LnOutGamma { get; set; }
        public float[] LnOutBeta { get; set; }
        public float[] DeepValW { get; set; }
        [JsonRequired] public float DeepValB { get; set; }
        public float[] PolActW { get; set; }
        public float[] PolActB { get; set; }
        public float[] PolHead1W { get; set; }
        public float[] PolHead1B { get; set; }
        public float[] PolHead2W { get; set; }
        [JsonRequired] public float PolHead2B { get; set; }

        private int DenseSize => 79 + GlobalRulesDim;
        private int FastDenseSize => 64 + GlobalRulesDim;
        private int FastInputSize => FastDenseSize + 10 * EmbDim;
        private int EffectKindCount => EffectAttrDim - 2;

        internal void Validate(string path)
        {
            void Check(float[] values, int length, string name)
            {
                if (values == null || values.Length != length || Array.Exists(values, v => !float.IsFinite(v)))
                    throw new InvalidDataException($"{path}: {name} must contain {length} finite weights.");
            }

            if (EmbDim <= 0 || DModel <= 0 || NHeads <= 0 || DModel % NHeads != 0 || FfnDim <= 0
                || FastH1 <= 0 || FastH2 <= 0 || PolicyHidden <= 0 || !float.IsFinite(LnEps) || LnEps <= 0f)
                throw new InvalidDataException($"{path}: unsupported UniStone dimensions or LayerNorm epsilon.");
            if (BoardAttrDim is not (14 or 20) || EffectAttrDim is not (7 or 10) || GlobalRulesDim is not (12 or 20))
                throw new InvalidDataException($"{path}: unsupported UniStone feature dimensions.");
            if (Vocab == null || !Vocab.TryGetValue("<UNK>", out int unk) || unk != 0
                || Vocab.Values.Any(id => (uint)id >= (uint)Vocab.Count)
                || Vocab.Values.Distinct().Count() != Vocab.Count)
                throw new InvalidDataException($"{path}: Vocab must contain contiguous unique IDs with <UNK> at zero.");
            if (!double.IsFinite(AnchorSlope) || !double.IsFinite(AnchorBias) || !double.IsFinite(Blend)
                || !float.IsFinite(FastValB) || !float.IsFinite(OppReplyB)
                || !float.IsFinite(DeepValB) || !float.IsFinite(PolHead2B))
                throw new InvalidDataException($"{path}: non-finite scalar model parameter.");

            Check(CardEmb, Vocab.Count * EmbDim, nameof(CardEmb));
            Check(DenseMean, DenseSize, nameof(DenseMean));
            Check(DenseStd, DenseSize, nameof(DenseStd));
            Check(HandAttrW, EmbDim * 9, nameof(HandAttrW));
            Check(HandAttrB, EmbDim, nameof(HandAttrB));
            Check(BoardAttrW, EmbDim * BoardAttrDim, nameof(BoardAttrW));
            Check(BoardAttrB, EmbDim, nameof(BoardAttrB));
            Check(EffectAttrW, EmbDim * EffectAttrDim, nameof(EffectAttrW));
            Check(EffectAttrB, EmbDim, nameof(EffectAttrB));
            Check(FastLnGamma, FastInputSize, nameof(FastLnGamma));
            Check(FastLnBeta, FastInputSize, nameof(FastLnBeta));
            Check(FastFc1W, FastH1 * FastInputSize, nameof(FastFc1W));
            Check(FastFc1B, FastH1, nameof(FastFc1B));
            Check(FastFc2W, FastH2 * FastH1, nameof(FastFc2W));
            Check(FastFc2B, FastH2, nameof(FastFc2B));
            Check(FastValW, FastH2, nameof(FastValW));
            Check(OppReplyW, FastH2, nameof(OppReplyW));
            Check(ClsProjW, DModel * (DenseSize + 2 * EmbDim), nameof(ClsProjW));
            Check(ClsProjB, DModel, nameof(ClsProjB));
            Check(TokProjW, DModel * EmbDim, nameof(TokProjW));
            Check(TokProjB, DModel, nameof(TokProjB));
            Check(ZoneEmb, 6 * DModel, nameof(ZoneEmb));
            Check(LnOutGamma, DModel, nameof(LnOutGamma));
            Check(LnOutBeta, DModel, nameof(LnOutBeta));
            Check(DeepValW, DModel, nameof(DeepValW));
            Check(PolActW, PolicyHidden * (ActionSize + 2 * DModel), nameof(PolActW));
            Check(PolActB, PolicyHidden, nameof(PolActB));
            Check(PolHead1W, PolicyHidden * (DModel + PolicyHidden), nameof(PolHead1W));
            Check(PolHead1B, PolicyHidden, nameof(PolHead1B));
            Check(PolHead2W, PolicyHidden, nameof(PolHead2W));
            if (DenseStd.Any(v => v <= 0f))
                throw new InvalidDataException($"{path}: DenseStd must be positive.");
            if (Blocks is not { Length: > 0 })
                throw new InvalidDataException($"{path}: expected at least one transformer block.");
            for (int i = 0; i < Blocks.Length; i++)
            {
                var b = Blocks[i] ?? throw new InvalidDataException($"{path}: missing transformer block {i}.");
                Check(b.Ln1Gamma, DModel, $"Blocks[{i}].Ln1Gamma");
                Check(b.Ln1Beta, DModel, $"Blocks[{i}].Ln1Beta");
                Check(b.QkvW, 3 * DModel * DModel, $"Blocks[{i}].QkvW");
                Check(b.QkvB, 3 * DModel, $"Blocks[{i}].QkvB");
                Check(b.OutW, DModel * DModel, $"Blocks[{i}].OutW");
                Check(b.OutB, DModel, $"Blocks[{i}].OutB");
                Check(b.Ln2Gamma, DModel, $"Blocks[{i}].Ln2Gamma");
                Check(b.Ln2Beta, DModel, $"Blocks[{i}].Ln2Beta");
                Check(b.Ffn1W, FfnDim * DModel, $"Blocks[{i}].Ffn1W");
                Check(b.Ffn1B, FfnDim, $"Blocks[{i}].Ffn1B");
                Check(b.Ffn2W, DModel * FfnDim, $"Blocks[{i}].Ffn2W");
                Check(b.Ffn2B, DModel, $"Blocks[{i}].Ffn2B");
            }
        }

        private ReadOnlySpan<float> Embedding(string id) =>
            CardEmb.AsSpan((id != null && Vocab.TryGetValue(id, out int idx) ? idx : 0) * EmbDim, EmbDim);

        private void Project(string id, ReadOnlySpan<float> attrs, float[] weights, float[] bias, Span<float> output)
        {
            var embedding = Embedding(id);
            for (int i = 0; i < output.Length; i++)
            {
                float value = embedding[i] + bias[i];
                int offset = i * attrs.Length;
                for (int a = 0; a < attrs.Length; a++) value += weights[offset + a] * attrs[a];
                output[i] = value;
            }
        }

        private void EncodeHand(CardAtom card, Span<float> attrs, Span<float> output)
        {
            attrs[0] = (float)card.Cost;
            attrs[1] = (float)card.CostDelta;
            attrs[2] = (float)card.Playable;
            attrs[3] = (float)card.ScriptData1Log;
            attrs[4] = (float)card.HasScriptData1;
            attrs[5] = (float)card.HandStatBoost;
            attrs[6] = (float)card.HandKeywordScore;
            attrs[7] = (float)card.HasAttachedOrStored;
            attrs[8] = (float)card.HandStatsTotal;
            Project(card.Id, attrs, HandAttrW, HandAttrB, output);
        }

        private void EncodeBoard(BoardAtom card, Span<float> attrs, Span<float> output)
        {
            FillBoardAtomAttributes(card, attrs);
            Project(card.Id, attrs, BoardAttrW, BoardAttrB, output);
        }

        private void EncodeEffect(EffectAtom effect, Span<float> attrs, Span<float> output)
        {
            int kinds = EffectKindCount;
            for (int i = 0; i < kinds; i++) attrs[i] = effect.Kind == i ? 1f : 0f;
            attrs[kinds] = (float)Math.Clamp(effect.Val1, -10.0, 10.0);
            attrs[kinds + 1] = (float)Math.Clamp(effect.Val2, -10.0, 10.0);
            Project(effect.Id, attrs, EffectAttrW, EffectAttrB, output);
        }

        private float Normalize(float value, int index) => (value - DenseMean[index]) / DenseStd[index];

        private void FillDense(MetaSample sample, Span<float> dense)
        {
            for (int i = 0; i < 64; i++) dense[i] = Math.Clamp((float)sample.Dense64[i], -50f, 50f);
            dense[64] = Math.Clamp((float)(sample.ReplyScore / 100.0), -6f, 6f);
            dense[65] = Math.Clamp((float)((sample.ReplyScore - sample.BestReplyScore) / 100.0), -6f, 6f);
            dense[66] = Math.Clamp(sample.SafeCount / 10f, -50f, 50f);
            var temporal = sample.Temporal12;
            for (int i = 0; i < 12; i++)
                dense[67 + i] = temporal is { Length: >= 12 } ? Math.Clamp((float)temporal[i], -10f, 10f) : 0f;
            if (GlobalRulesDim == 20)
                MetaSearchNet.FillGlobalRules20(sample, dense[79..]);
            else
                MetaSearchNet.FillGlobalRules12(sample, dense[79..]);
            for (int i = 0; i < DenseSize; i++) dense[i] = Normalize(dense[i], i);
        }

        private void AddEmbedding(string id, float count, Span<float> output)
        {
            var embedding = Embedding(id);
            for (int i = 0; i < output.Length; i++) output[i] += count * embedding[i];
        }

        private void PoolCounts(CountAtom[] items, Span<float> output)
        {
            if (items == null) return;
            int count = 0;
            foreach (var item in items)
            {
                if (item.Count <= 0) continue;
                AddEmbedding(item.Id, item.Count, output);
                count += item.Count;
            }
            if (count > 0) Scale(output, 1f / count);
        }

        private static void Scale(Span<float> output, float factor)
        {
            for (int i = 0; i < output.Length; i++) output[i] *= factor;
        }

        private static void Accumulate(ReadOnlySpan<float> vector, Span<float> sum, Span<float> max, int count)
        {
            for (int i = 0; i < sum.Length; i++) sum[i] += vector[i];
            if (count == 0) vector.CopyTo(max);
            else for (int i = 0; i < max.Length; i++) max[i] = MathF.Max(max[i], vector[i]);
        }

        private void PoolEffects(EffectAtom[] effects, Span<float> output)
        {
            if (effects == null || effects.Length == 0) return;
            Span<float> attrs = stackalloc float[EffectAttrDim];
            Span<float> vector = EmbDim <= StackFloatLimit ? stackalloc float[EmbDim] : new float[EmbDim];
            int count = 0;
            foreach (var effect in effects)
            {
                if (effect.Kind >= EffectKindCount) continue;
                EncodeEffect(effect, attrs, vector);
                for (int i = 0; i < output.Length; i++) output[i] += vector[i];
                count++;
            }
            if (count > 0) Scale(output, 1f / count);
        }

        private void PoolHand(CardAtom[] hand, Span<float> output)
        {
            if (hand == null || hand.Length == 0) return;
            Span<float> attrs = stackalloc float[9];
            Span<float> vector = EmbDim <= StackFloatLimit ? stackalloc float[EmbDim] : new float[EmbDim];
            var sum = output[..EmbDim];
            var max = output[EmbDim..];
            for (int i = 0; i < hand.Length; i++)
            {
                EncodeHand(hand[i], attrs, vector);
                Accumulate(vector, sum, max, i);
            }
            Scale(sum, 1f / hand.Length);
        }

        private void PoolHand(FairPlayer own, IReadOnlyList<FairCard> hand, Span<float> output)
        {
            Span<float> attrs = stackalloc float[9];
            Span<float> vector = EmbDim <= StackFloatLimit ? stackalloc float[EmbDim] : new float[EmbDim];
            var sum = output[..EmbDim];
            var max = output[EmbDim..];
            int count = 0;
            for (int i = 0; i < hand.Count; i++)
            {
                var card = hand[i];
                if (card.Unknown || string.IsNullOrEmpty(card.CardId)) continue;
                FillLiveHandAttributes(card, own.Mana, attrs);
                Project(card.CardId, attrs, HandAttrW, HandAttrB, vector);
                Accumulate(vector, sum, max, count++);
            }
            if (count > 0) Scale(sum, 1f / count);
        }

        private void PoolBoard(BoardAtom[] board, Span<float> output)
        {
            if (board == null || board.Length == 0) return;
            Span<float> attrs = stackalloc float[BoardAttrDim];
            Span<float> vector = EmbDim <= StackFloatLimit ? stackalloc float[EmbDim] : new float[EmbDim];
            var sum = output[..EmbDim];
            var max = output[EmbDim..];
            for (int i = 0; i < board.Length; i++)
            {
                EncodeBoard(board[i], attrs, vector);
                Accumulate(vector, sum, max, i);
            }
            Scale(sum, 1f / MathF.Sqrt(board.Length));
        }

        private void PoolBoard(FairPlayer player, Span<float> output)
        {
            Span<float> attrs = stackalloc float[BoardAttrDim];
            Span<float> vector = EmbDim <= StackFloatLimit ? stackalloc float[EmbDim] : new float[EmbDim];
            var sum = output[..EmbDim];
            var max = output[EmbDim..];
            int count = 0;
            var board = player.Board;
            var locations = player.Locations;
            for (int i = 0; i < board.Count + locations.Count; i++)
            {
                bool location = i >= board.Count;
                var card = location ? locations[i - board.Count] : board[i];
                if (card.Unknown || string.IsNullOrEmpty(card.CardId)) continue;
                FillLiveBoardAttributes(card, location, attrs);
                Project(card.CardId, attrs, BoardAttrW, BoardAttrB, vector);
                Accumulate(vector, sum, max, count++);
            }
            if (count > 0) Scale(sum, 1f / MathF.Sqrt(count));
        }

        private static void LinearRelu(ReadOnlySpan<float> input, float[] weights, float[] bias, Span<float> output)
        {
            Linear(input, weights, bias, output, input.Length, output.Length);
            for (int i = 0; i < output.Length; i++) output[i] = MathF.Max(0f, output[i]);
        }

        private void FastHidden(Span<float> input, Span<float> hidden)
        {
            LayerNorm(input, input, FastLnGamma, FastLnBeta, LnEps);
            Span<float> first = FastH1 <= StackFloatLimit ? stackalloc float[FastH1] : new float[FastH1];
            LinearRelu(input, FastFc1W, FastFc1B, first);
            LinearRelu(first, FastFc2W, FastFc2B, hidden);
        }

        private void FastSampleHidden(MetaSample sample, Span<float> hidden)
        {
            Span<float> dense = stackalloc float[DenseSize];
            FillDense(sample, dense);
            Span<float> input = FastInputSize <= StackFloatLimit ? stackalloc float[FastInputSize] : new float[FastInputSize];
            input.Clear();
            dense[..64].CopyTo(input);
            dense[79..].CopyTo(input[64..]);
            int d = EmbDim;
            var pooled = input[FastDenseSize..];
            PoolHand(sample.Hand, pooled[..(2 * d)]);
            PoolBoard(sample.OwnBoard, pooled.Slice(2 * d, 2 * d));
            PoolBoard(sample.EnemyBoard, pooled.Slice(4 * d, 2 * d));
            PoolEffects(sample.OwnEffects, pooled.Slice(6 * d, d));
            PoolEffects(sample.EnemyEffects, pooled.Slice(7 * d, d));
            PoolCounts(sample.OwnDeck, pooled.Slice(8 * d, d));
            PoolCounts(sample.OppPlayed, pooled.Slice(9 * d, d));

            FastHidden(input, hidden);
        }

        public float FastPredict(MetaSample sample)
        {
            Span<float> hidden = FastH2 <= StackFloatLimit ? stackalloc float[FastH2] : new float[FastH2];
            FastSampleHidden(sample, hidden);
            return FastValB + DotSimd(FastValW, hidden);
        }

        public (float Value, float OppReply) FastPredictWithReply(MetaSample sample)
        {
            Span<float> hidden = FastH2 <= StackFloatLimit ? stackalloc float[FastH2] : new float[FastH2];
            FastSampleHidden(sample, hidden);
            return (FastValB + DotSimd(FastValW, hidden), OppReplyB + DotSimd(OppReplyW, hidden));
        }

        private void FastLiveHidden(FairPlayer own, FairPlayer enemy, int turn,
            IReadOnlyDictionary<string, int> ownDeck, IReadOnlyList<FairCard> hand,
            IReadOnlyList<string> oppPlayed, Span<float> hidden, IReadOnlyList<CardFrequency> deckTable = null)
        {
            Span<float> input = FastInputSize <= StackFloatLimit ? stackalloc float[FastInputSize] : new float[FastInputSize];
            input.Clear();
            MetaSearchNet.FillDense64(own, enemy, turn, hand, input[..64]);
            for (int i = 0; i < 64; i++) input[i] = Normalize(Math.Clamp(input[i], -50f, 50f), i);
            Span<double> rules = stackalloc double[GlobalRulesDim];
            if (GlobalRulesDim == 20)
                MetaSearchNet.FillLiveGlobalRules20(own, enemy, rules);
            else
                MetaSearchNet.FillLiveGlobalRules12(own, enemy, rules);
            for (int i = 0; i < rules.Length; i++) input[64 + i] = Normalize((float)rules[i], 79 + i);

            int d = EmbDim;
            var pooled = input[FastDenseSize..];
            PoolHand(own, hand, pooled[..(2 * d)]);
            PoolBoard(own, pooled.Slice(2 * d, 2 * d));
            PoolBoard(enemy, pooled.Slice(4 * d, 2 * d));
            bool extendedEffects = EffectAttrDim == 10;
            PoolEffects(MetaSearchNet.BuildEffectAtoms(own, extendedEffects), pooled.Slice(6 * d, d));
            PoolEffects(MetaSearchNet.BuildEffectAtoms(enemy, extendedEffects), pooled.Slice(7 * d, d));

            var deckMean = pooled.Slice(8 * d, d);
            int deckCount = 0;
            if (ownDeck != null)
            {
                foreach (var entry in ownDeck)
                {
                    if (entry.Value <= 0) continue;
                    AddEmbedding(entry.Key, entry.Value, deckMean);
                    deckCount += entry.Value;
                }
            }
            if (deckCount > 0) Scale(deckMean, 1f / deckCount);
            if (deckTable != null)
            {
                double total = 0;
                for (int i = 0; i < deckTable.Count; i++)
                {
                    var entry = deckTable[i];
                    if (entry.Weight <= 0) continue;
                    AddEmbedding(entry.CardId, (float)entry.Weight, deckMean);
                    total += entry.Weight;
                }
                if (total > 0) Scale(deckMean, (float)(1 / total));
            }
            var playedMean = pooled.Slice(9 * d, d);
            if (oppPlayed != null && oppPlayed.Count > 0)
            {
                for (int i = 0; i < oppPlayed.Count; i++) AddEmbedding(oppPlayed[i], 1, playedMean);
                Scale(playedMean, 1f / oppPlayed.Count);
            }
            FastHidden(input, hidden);
        }

        public float FastPredict(FairPlayer own, FairPlayer enemy, int turn,
            IReadOnlyDictionary<string, int> ownDeck, IReadOnlyList<FairCard> hand, IReadOnlyList<string> oppPlayed)
        {
            Span<float> hidden = FastH2 <= StackFloatLimit ? stackalloc float[FastH2] : new float[FastH2];
            FastLiveHidden(own, enemy, turn, ownDeck, hand, oppPlayed, hidden);
            return FastValB + DotSimd(FastValW, hidden);
        }

        internal float FastPredictWithFreqDeck(FairPlayer own, FairPlayer enemy, int turn,
            IReadOnlyList<CardFrequency> deckTable, IReadOnlyList<FairCard> hand, IReadOnlyList<string> oppPlayed)
        {
            Span<float> hidden = FastH2 <= StackFloatLimit ? stackalloc float[FastH2] : new float[FastH2];
            FastLiveHidden(own, enemy, turn, null, hand, oppPlayed, hidden, deckTable);
            return FastValB + DotSimd(FastValW, hidden);
        }

        private static void FillLiveHandAttributes(FairCard card, int mana, Span<float> attrs)
        {
            var def = TryCard(card.CardId);
            var (scriptLog, hasScript) = HandScriptDataFeatures(card);
            var (boost, keywords, attached, stats) = HandDynamicFeatures(card, def);
            attrs[0] = (float)(Math.Min(15, card.Cost) / 10.0);
            attrs[1] = (float)(Math.Clamp((def?.Cost ?? card.Cost) - card.Cost, -5, 10) / 5.0);
            attrs[2] = card.Cost <= mana ? 1f : 0f;
            attrs[3] = (float)scriptLog;
            attrs[4] = (float)hasScript;
            attrs[5] = (float)boost;
            attrs[6] = (float)keywords;
            attrs[7] = (float)attached;
            attrs[8] = (float)stats;
        }

        private static void FillLiveBoardAttributes(FairCard card, bool location, Span<float> attrs)
        {
            if (location)
            {
                attrs.Clear();
                attrs[1] = (float)(card.Durability / 5.0);
                attrs[6] = 1f;
                attrs[13] = (float)LocationEffectThreat(card);
                if (attrs.Length == 20) attrs[15] = attrs[1];
                return;
            }
            var extra = MinionExtraFeatures(card);
            attrs[0] = (float)(Math.Min(30, card.Attack) / 10.0);
            attrs[1] = (float)(Math.Min(30, card.Health) / 10.0);
            attrs[2] = card.Taunt ? 1f : 0f;
            attrs[3] = card.DivineShield ? 1f : 0f;
            attrs[4] = card.Frozen ? 1f : 0f;
            attrs[5] = DeckPlanEvaluator.Deathrattle(card) ? 1f : 0f;
            attrs[6] = 0f;
            attrs[7] = (float)extra.Lifesteal;
            attrs[8] = (float)extra.Poisonous;
            attrs[9] = (float)extra.Reborn;
            attrs[10] = (float)extra.Windfury;
            attrs[11] = (float)extra.ElusiveStealth;
            attrs[12] = (float)extra.DeathVal;
            attrs[13] = (float)extra.EffectThreat;
            if (attrs.Length == 20)
            {
                var combat = MinionCombatFeatures(card);
                attrs[14] = (float)combat.Damaged;
                attrs[15] = (float)combat.MaxHp;
                attrs[16] = (float)combat.CanAttack;
                attrs[17] = (float)combat.Dormant;
                attrs[18] = (float)combat.Silenced;
                attrs[19] = (float)combat.Immune;
            }
        }

        private readonly record struct Token(int Zone, string CardId);
        internal readonly record struct PolicyAction(int Type, string Source, string Target, bool HasTarget, int ChooseOne);

        private static int TokenCount(MetaSample s) =>
            1 + (s.Hand?.Length ?? 0) + (s.OwnBoard?.Length ?? 0) + (s.EnemyBoard?.Length ?? 0)
              + (s.OwnEffects?.Length ?? 0) + (s.EnemyEffects?.Length ?? 0);

        private void ProjectToken(ReadOnlySpan<float> input, float[] weights, float[] bias,
            int zone, Span<float> token)
        {
            Linear(input, weights, bias, token, input.Length, DModel);
            var zoneEmbedding = ZoneEmb.AsSpan(zone * DModel, DModel);
            for (int i = 0; i < token.Length; i++) token[i] += zoneEmbedding[i];
        }

        private void AddToken(string id, int zone, ReadOnlySpan<float> embedding,
            Span<float> output, Span<Token> tokens, ref int index)
        {
            ProjectToken(embedding, TokProjW, TokProjB, zone, output.Slice(index * DModel, DModel));
            if (!tokens.IsEmpty) tokens[index] = new Token(zone, id);
            index++;
        }

        private int DeepForward(MetaSample sample, Span<float> output, Span<Token> tokens = default)
        {
            int d = EmbDim, dm = DModel;
            int clsInputSize = DenseSize + 2 * d;
            Span<float> clsInput = clsInputSize <= StackFloatLimit ? stackalloc float[clsInputSize] : new float[clsInputSize];
            FillDense(sample, clsInput[..DenseSize]);
            clsInput[DenseSize..].Clear();
            PoolCounts(sample.OwnDeck, clsInput.Slice(DenseSize, d));
            PoolCounts(sample.OppPlayed, clsInput[(DenseSize + d)..]);
            ProjectToken(clsInput, ClsProjW, ClsProjB, 0, output[..dm]);

            int index = 1;
            Span<float> vector = d <= StackFloatLimit ? stackalloc float[d] : new float[d];
            Span<float> attrs = stackalloc float[Math.Max(BoardAttrDim, EffectAttrDim)];
            foreach (var card in sample.Hand ?? [])
            {
                EncodeHand(card, attrs[..9], vector);
                AddToken(card.Id, HandZone, vector, output, tokens, ref index);
            }
            for (int zone = OwnBoardZone; zone <= EnemyBoardZone; zone++)
            {
                foreach (var card in (zone == OwnBoardZone ? sample.OwnBoard : sample.EnemyBoard) ?? [])
                {
                    EncodeBoard(card, attrs[..BoardAttrDim], vector);
                    AddToken(card.Id, zone, vector, output, tokens, ref index);
                }
            }
            for (int zone = OwnEffectZone; zone <= EnemyEffectZone; zone++)
            {
                foreach (var effect in (zone == OwnEffectZone ? sample.OwnEffects : sample.EnemyEffects) ?? [])
                {
                    if (effect.Kind >= EffectKindCount) continue;
                    EncodeEffect(effect, attrs[..EffectAttrDim], vector);
                    AddToken(effect.Id, zone, vector, output, tokens, ref index);
                }
            }

            RunTransformerBlocks(output[..(index * dm)], index, dm, NHeads, FfnDim, LnEps, Blocks, gelu: true);
            for (int t = 0; t < index; t++)
            {
                var token = output.Slice(t * dm, dm);
                LayerNorm(token, token, LnOutGamma, LnOutBeta, LnEps);
            }
            return index;
        }

        public float DeepPredictResidual(MetaSample sample)
        {
            int size = TokenCount(sample) * DModel;
            Span<float> output = size <= StackFloatLimit ? stackalloc float[size] : new float[size];
            DeepForward(sample, output);
            return DeepValB + DotSimd(DeepValW, output[..DModel]);
        }

        public double ScoreFinalist(MetaSample sample, double blend)
        {
            if (double.IsNaN(blend)) blend = Blend;
            double anchor = Math.Clamp(sample.ReplyScore / 100.0, -6.0, 6.0);
            return AnchorBias + AnchorSlope * anchor + blend * DeepPredictResidual(sample);
        }

        private static int ActionTypeIndex(string type) => type switch
        {
            "PLAY_CARD" => 0,
            "ATTACK" or "MINION_ATTACK" => 1,
            "HERO_ATTACK" => 2,
            "HERO_POWER" => 3,
            "CHOOSE" => 4,
            "END_TURN" => 5,
            "ACTIVATE_OLD_GOD" => 6,
            "TRADE" or "TRADE_CARD" => 7,
            "LOCATION" or "USE_LOCATION" => 8,
            _ => 9,
        };

        private void WriteContext(string id, ReadOnlySpan<int> zones, ReadOnlySpan<Token> tokens,
            ReadOnlySpan<float> output, Span<float> context)
        {
            if (string.IsNullOrEmpty(id))
            {
                context.Clear();
                return;
            }
            foreach (int zone in zones)
            {
                for (int i = 1; i < tokens.Length; i++)
                {
                    if (tokens[i].Zone != zone || !string.Equals(id, tokens[i].CardId, StringComparison.Ordinal)) continue;
                    output.Slice(i * DModel, DModel).CopyTo(context);
                    return;
                }
            }
            Linear(Embedding(id), TokProjW, TokProjB, context, EmbDim, DModel);
        }

        internal static PolicyAction[] ResolveActions(FairBotState state, IReadOnlyList<BotAction> actions)
        {
            var resolved = ActionDeltaNet.ResolveActions(state, actions);
            var result = new PolicyAction[actions.Count];
            for (int i = 0; i < actions.Count; i++)
            {
                var action = actions[i];
                var ids = resolved[i];
                bool hasTarget = action.Target != 0 || !string.IsNullOrEmpty(ids.TargetId);
                result[i] = new PolicyAction(ActionTypeIndex(action.Type.ToString()), ids.SourceId, ids.TargetId,
                    hasTarget, action.ChooseOne);
            }
            return result;
        }

        public double[] ScoreActions(MetaSample rootSample)
        {
            var entries = rootSample.MctsPolicy;
            if (entries == null || entries.Length == 0) return [];
            var actions = new PolicyAction[entries.Length];
            for (int i = 0; i < entries.Length; i++)
            {
                var p = entries[i];
                actions[i] = new PolicyAction(ActionTypeIndex(p.ActionType), p.SourceCardId, p.TargetCardId,
                    !string.IsNullOrEmpty(p.TargetCardId), p.ChooseOne);
            }
            return ScoreActions(rootSample, actions);
        }

        public double[] ScoreActions(FairBotState state, IReadOnlyList<BotAction> actions, IReadOnlyList<string> oppPlayed)
        {
            if (actions.Count == 0) return [];
            return ScoreActions(ExtractMetaSample(state, oppPlayed, state.Facts.Own.PlayerId, "", ""),
                ResolveActions(state, actions));
        }

        internal double[] ScoreActions(MetaSample root, PolicyAction[] actions)
        {
            if (actions.Length == 0) return [];
            int dm = DModel;
            var tokens = new Token[TokenCount(root)];
            int size = tokens.Length * dm;
            Span<float> output = size <= StackFloatLimit ? stackalloc float[size] : new float[size];
            int tokenCount = DeepForward(root, output, tokens);
            var activeTokens = tokens.AsSpan(0, tokenCount);

            int featuresSize = ActionSize + 2 * dm;
            Span<float> features = featuresSize <= StackFloatLimit ? stackalloc float[featuresSize] : new float[featuresSize];
            int combinedSize = dm + PolicyHidden;
            Span<float> combined = combinedSize <= StackFloatLimit ? stackalloc float[combinedSize] : new float[combinedSize];
            Span<float> hidden = PolicyHidden <= StackFloatLimit ? stackalloc float[PolicyHidden] : new float[PolicyHidden];
            Span<int> srcZones = stackalloc int[] { HandZone, OwnBoardZone, OwnEffectZone };
            Span<int> tgtZones = stackalloc int[] { EnemyBoardZone, OwnBoardZone, HandZone, EnemyEffectZone };
            output[..dm].CopyTo(combined);
            var scores = new double[actions.Length];
            for (int i = 0; i < actions.Length; i++)
            {
                var a = actions[i];
                features[..ActionSize].Clear();
                features[a.Type] = 1f;
                features[10] = a.HasTarget ? 1f : 0f;
                features[11] = a.ChooseOne >= 0 ? (a.ChooseOne + 1f) / 4f : 0f;
                WriteContext(a.Source, srcZones, activeTokens, output, features.Slice(ActionSize, dm));
                WriteContext(a.Target, tgtZones, activeTokens, output, features[(ActionSize + dm)..]);
                LinearRelu(features, PolActW, PolActB, combined[dm..]);
                LinearRelu(combined, PolHead1W, PolHead1B, hidden);
                scores[i] = PolHead2B + DotSimd(PolHead2W, hidden);
            }
            return scores;
        }
    }

    internal sealed class UniStoneEnsemble
    {
        private readonly UniStoneNet[] nets;

        private UniStoneEnsemble(UniStoneNet[] nets) => this.nets = nets;

        internal static UniStoneEnsemble ForPlanVerification()
        {
            static float[] Ones(int length) => Enumerable.Repeat(1f, length).ToArray();
            var net = new UniStoneNet
            {
                EmbDim = 1, DModel = 2, NHeads = 1, FfnDim = 2, FastH1 = 2, FastH2 = 2, PolicyHidden = 2,
                Vocab = new() { ["<UNK>"] = 0 }, CardEmb = [0],
                DenseMean = new float[91], DenseStd = Ones(91),
                HandAttrW = new float[9], HandAttrB = [0], BoardAttrW = new float[14], BoardAttrB = [0],
                EffectAttrW = new float[7], EffectAttrB = [0],
                FastLnGamma = Ones(86), FastLnBeta = new float[86],
                FastFc1W = new float[172], FastFc1B = [0.2f, -0.1f],
                FastFc2W = [0.25f, 0, 0, 0.25f], FastFc2B = [0, 0], FastValW = [0.1f, -0.1f], FastValB = 0.2f,
                OppReplyW = [0, 0], OppReplyB = 0.1f,
                ClsProjW = new float[186], ClsProjB = [0.1f, -0.1f],
                TokProjW = [0, 0], TokProjB = [0, 0], ZoneEmb = new float[12],
                Blocks = [new()
                {
                    Ln1Gamma = Ones(2), Ln1Beta = [0, 0], QkvW = new float[12], QkvB = new float[6],
                    OutW = new float[4], OutB = [0, 0], Ln2Gamma = Ones(2), Ln2Beta = [0, 0],
                    Ffn1W = new float[4], Ffn1B = [0, 0], Ffn2W = new float[4], Ffn2B = [0, 0]
                }],
                LnOutGamma = Ones(2), LnOutBeta = [0, 0], DeepValW = [0.1f, -0.1f], DeepValB = 0.2f,
                PolActW = new float[32], PolActB = [0, 0], PolHead1W = new float[8], PolHead1B = [0, 0],
                PolHead2W = [0, 0]
            };
            net.Validate("v63 plan verification fixture");
            return new UniStoneEnsemble([net]);
        }

        public static UniStoneEnsemble Load(string spec)
        {
            var paths = spec.Split('|', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            if (paths.Length == 0) throw new ArgumentException("Empty UniStone model spec.", nameof(spec));
            var models = paths.Select(path =>
            {
                var net = JsonSerializer.Deserialize<UniStoneNet>(File.ReadAllText(path))
                    ?? throw new InvalidDataException($"{path}: empty UniStone model.");
                net.Validate(path);
                return net;
            }).ToArray();
            return new UniStoneEnsemble(models);
        }

        public (double Value, double OppReply) FastPredictWithReply(MetaSample sample)
        {
            double value = 0, reply = 0;
            foreach (var net in nets)
            {
                var prediction = net.FastPredictWithReply(sample);
                value += prediction.Value;
                reply += prediction.OppReply;
            }
            return (value / nets.Length, reply / nets.Length);
        }

        public double FastPredict(MetaSample sample)
        {
            double sum = 0;
            foreach (var net in nets) sum += net.FastPredict(sample);
            return sum / nets.Length;
        }

        public double FastPredict(FairPlayer own, FairPlayer enemy, int turn,
            IReadOnlyDictionary<string, int> ownDeck, IReadOnlyList<FairCard> hand, IReadOnlyList<string> oppPlayed)
        {
            double sum = 0;
            foreach (var net in nets) sum += net.FastPredict(own, enemy, turn, ownDeck, hand, oppPlayed);
            return sum / nets.Length;
        }

        private double FastPredictWithFreqDeck(FairPlayer own, FairPlayer enemy, int turn,
            IReadOnlyList<CardFrequency> deckTable, IReadOnlyList<FairCard> hand, IReadOnlyList<string> oppPlayed)
        {
            double sum = 0;
            foreach (var net in nets) sum += net.FastPredictWithFreqDeck(own, enemy, turn, deckTable, hand, oppPlayed);
            return sum / nets.Length;
        }

        public double DeepPredictResidual(MetaSample sample)
        {
            double sum = 0;
            foreach (var net in nets) sum += net.DeepPredictResidual(sample);
            return sum / nets.Length;
        }

        public double ScoreFinalist(MetaSample sample, double blend)
        {
            double sum = 0;
            foreach (var net in nets) sum += net.ScoreFinalist(sample, blend);
            return sum / nets.Length;
        }

        private double[] AveragePolicy(Func<UniStoneNet, double[]> score)
        {
            var result = score(nets[0]);
            if (nets.Length == 1) return result;
            for (int i = 1; i < nets.Length; i++)
            {
                var next = score(nets[i]);
                for (int j = 0; j < result.Length; j++) result[j] += next[j];
            }
            for (int j = 0; j < result.Length; j++) result[j] /= nets.Length;
            return result;
        }

        public double[] ScoreActions(MetaSample root) => AveragePolicy(net => net.ScoreActions(root));

        public double[] ScoreActions(FairBotState state, IReadOnlyList<BotAction> actions, IReadOnlyList<string> oppPlayed)
        {
            if (actions.Count == 0) return [];
            var resolved = UniStoneNet.ResolveActions(state, actions);
            var root = ExtractMetaSample(state, oppPlayed, state.Facts.Own.PlayerId, "", "");
            return AveragePolicy(net => net.ScoreActions(root, resolved));
        }

        public (
            Func<FairPlayer, FairPlayer, int, IReadOnlyDictionary<string, int>, IReadOnlyList<FairCard>, IReadOnlyList<string>, double, bool, double> SearchHook,
            Func<FairBotState, FairFacts, DeckPlanEvaluator, string[], BrainOptions, double> ReplyHook
        ) CreateHooks(double hMix, double nnScale, string replyMode, Func<IReadOnlyList<string>> ownPublicPlayedProvider = null)
            => MetaSearchEnsemble.CreateHooksWith(FastPredict, FastPredictWithFreqDeck, hMix, nnScale, replyMode, ownPublicPlayedProvider);

        public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask = 16,
            Func<string, bool, double> mullBonus = null)
            => MetaSearchEnsemble.ChooseMulliganWith(FastPredict, offered, hasCoin,
                deckCardIds, ownClass, oppClass, seed, drawsPerMask, mullBonus);
    }

    private sealed class UniStoneVerificationRefs
    {
        public double[] Fast { get; set; }
        public double[] OppReply { get; set; }
        [JsonPropertyName("opp_reply")] public double[] OppReplySnakeCase { get; set; }
        public double[] Deep { get; set; }
        public double[][] Policy { get; set; }
    }

    public static int UniStoneVerify(string[] args)
    {
        if (args.Length != 4)
        {
            Console.Error.WriteLine("Usage: Experiment unistone-verify <model.json> <verify-eot.jsonl> <verify-root.jsonl> <verify-s0-refs.json>");
            return 2;
        }

        static MetaSample[] ReadSamples(string path) => File.ReadLines(path)
            .Where(line => !string.IsNullOrWhiteSpace(line))
            .Select(line => JsonSerializer.Deserialize<MetaSample>(line)
                ?? throw new InvalidDataException($"{path}: null verification sample.")).ToArray();

        static double Error(double actual, double expected)
        {
            double error = Math.Abs(actual - expected);
            return double.IsFinite(error) ? error : double.MaxValue;
        }

        var ensemble = UniStoneEnsemble.Load(args[0]);
        var eot = ReadSamples(args[1]);
        var roots = ReadSamples(args[2]);
        var refs = JsonSerializer.Deserialize<UniStoneVerificationRefs>(File.ReadAllText(args[3]),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true });
        var replyRefs = refs?.OppReply ?? refs?.OppReplySnakeCase;
        if (refs == null || eot.Length == 0 || roots.Length == 0 || refs.Fast?.Length != eot.Length
            || replyRefs?.Length != eot.Length || refs.Deep?.Length != eot.Length || refs.Policy?.Length != roots.Length)
            throw new InvalidDataException("Provide Fast, OppReply, and Deep arrays for EOT samples and a Policy array of action logits for each root.");

        double fastMaxErr = 0, oppReplyMaxErr = 0, deepMaxErr = 0, policyMaxErr = 0;
        for (int i = 0; i < eot.Length; i++)
        {
            var (value, reply) = ensemble.FastPredictWithReply(eot[i]);
            fastMaxErr = Math.Max(fastMaxErr, Error(value, refs.Fast[i]));
            oppReplyMaxErr = Math.Max(oppReplyMaxErr, Error(reply, replyRefs[i]));
            deepMaxErr = Math.Max(deepMaxErr, Error(ensemble.DeepPredictResidual(eot[i]), refs.Deep[i]));
        }

        int actions = 0;
        for (int i = 0; i < roots.Length; i++)
        {
            var scores = ensemble.ScoreActions(roots[i]);
            if (scores.Length == 0 || scores.Length != refs.Policy[i]?.Length)
                throw new InvalidDataException($"Reference action count mismatch at root {i}.");
            actions += scores.Length;
            for (int j = 0; j < scores.Length; j++)
                policyMaxErr = Math.Max(policyMaxErr, Error(scores[j], refs.Policy[i][j]));
        }

        // Benchmark the live search overload and the sample-based deep and policy paths.
        var meta = ExperimentMeta.Load("black-empire");
        const string deckFile = "standard-decks-top50.json";
        var decks = LabReadDecks("all", meta, File.Exists(deckFile) ? deckFile : Path.Combine("exp", deckFile));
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
        var facts = pilot.Options.FairViewFactory(game, 1, 4500000, LabDeckStyles.StyleFor(LabArchetype(decks[0]))).Facts;
        var played = Array.Empty<string>();
        for (int i = 0; i < 200; i++)
            ensemble.FastPredict(facts.Own, facts.Opponent, facts.Turn, facts.OwnDeckKnowledge, facts.Own.Hand, played);

        const int fastN = 10000, deepN = 200, policyN = 200;
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < fastN; i++)
            ensemble.FastPredict(facts.Own, facts.Opponent, facts.Turn, facts.OwnDeckKnowledge, facts.Own.Hand, played);
        double fastUs = sw.Elapsed.TotalMicroseconds / fastN;
        sw.Restart();
        for (int i = 0; i < deepN; i++) ensemble.DeepPredictResidual(eot[i % eot.Length]);
        double deepMs = sw.Elapsed.TotalMilliseconds / deepN;
        int timedActions = 0;
        sw.Restart();
        for (int i = 0; i < policyN; i++) timedActions += ensemble.ScoreActions(roots[i % roots.Length]).Length;
        double policyUs = sw.Elapsed.TotalMicroseconds / timedActions;

        Console.WriteLine(JsonSerializer.Serialize(new
        {
            FastMaxErr = fastMaxErr, FastUs = fastUs, OppReplyMaxErr = oppReplyMaxErr,
            DeepMaxErr = deepMaxErr, DeepMs = deepMs, Actions = actions,
            PolicyMaxErr = policyMaxErr, PolicyUs = policyUs,
        }));
        return Math.Max(Math.Max(fastMaxErr, oppReplyMaxErr), Math.Max(deepMaxErr, policyMaxErr)) < 1e-4 ? 0 : 1;
    }
}
