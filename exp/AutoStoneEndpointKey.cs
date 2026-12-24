using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using System.Globalization;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private sealed class EndpointCardInterner
    {
        private static int nextEpoch;
        [ThreadStatic] private static EndpointCardInterner spare;
        internal int Epoch { get; private set; }
        internal readonly int[] MaskedSlots = new int[20];
        private readonly Dictionary<byte[], int> content = new(new BytesComparer());
        private readonly Dictionary<byte[], int> tagContent = new(new BytesComparer());
        private readonly Dictionary<byte[], int> decks = new(new BytesComparer());
        private readonly Dictionary<int[], int> packedDecks = new(ReferenceEqualityComparer.Instance);

        internal static EndpointCardInterner Rent()
        {
            var value = spare ?? new EndpointCardInterner();
            spare = null;
            // FairCard and FairTags survive turns and hold epoch-stamped IDs.
            value.Epoch = Interlocked.Increment(ref nextEpoch);
            return value;
        }

        internal void Release()
        {
            if (!FairBotState.FastPath || content.Count > 1024) return;
            content.Clear();
            tagContent.Clear();
            decks.Clear();
            packedDecks.Clear();
            Array.Clear(MaskedSlots);
            spare = this;
        }

        internal int Intern(ReadOnlySpan<byte> bytes) => Intern(content, bytes);
        internal int InternTags(ReadOnlySpan<byte> bytes) => Intern(tagContent, bytes);
        internal int InternDeck(ReadOnlySpan<byte> bytes) => Intern(decks, bytes);
        internal int InternDeck(int[] encoding)
        {
            ref int id = ref CollectionsMarshal.GetValueRefOrAddDefault(packedDecks, encoding, out bool exists);
            if (!exists) id = InternDeck(MemoryMarshal.AsBytes(encoding.AsSpan()));
            return id;
        }

        private static int Intern(Dictionary<byte[], int> table, ReadOnlySpan<byte> bytes)
        {
            var lookup = table.GetAlternateLookup<ReadOnlySpan<byte>>();
            int id = table.Count + 1;
            return lookup.TryAdd(bytes, id) ? id : lookup[bytes];
        }

        private sealed class BytesComparer : IAlternateEqualityComparer<ReadOnlySpan<byte>, byte[]>,
            IEqualityComparer<byte[]>
        {
            public bool Equals(byte[] left, byte[] right) => left.AsSpan().SequenceEqual(right);
            public bool Equals(ReadOnlySpan<byte> left, byte[] right) => left.SequenceEqual(right);
            public int GetHashCode(byte[] bytes) => GetHashCode(bytes.AsSpan());
            public int GetHashCode(ReadOnlySpan<byte> bytes)
            {
                var hash = new HashCode();
                hash.AddBytes(bytes);
                return hash.ToHashCode();
            }
            public byte[] Create(ReadOnlySpan<byte> bytes) => bytes.ToArray();
        }
    }

    private sealed class EndpointKeyWriter
    {
        [ThreadStatic] private static EndpointKeyWriter reusable;
        private static readonly ConcurrentDictionary<string, int> Strings = new(StringComparer.Ordinal);
        private static int lastString;
        private byte[] buffer = new byte[4096];
        private byte[] compact = new byte[4096];
        private int length;
        private FairCard[] sorted = new FairCard[16];
        private readonly List<string> deckKeys = [];
        private readonly List<int> rewardKeys = [];
        private readonly List<(int Host, int Card, int Creator)> effects = [];
        private readonly SabberStoneCore.Model.Entities.Controller.OptionBuffer options = new();
        private EndpointCardInterner cards;

        internal static AutoEndpointKey Encode(FairBotState state, int world, EndpointCardInterner cards = null)
        {
            var writer = reusable ?? new EndpointKeyWriter();
            reusable = null;
            try
            {
                writer.length = 0;
                writer.cards = cards;
                writer.WriteState(state);
                return new AutoEndpointKey(cards == null ? writer.buffer.AsSpan(0, writer.length).ToArray()
                    : writer.PackWords(), world);
            }
            finally
            {
                if (writer.options.Count != 0 || FairBotState.FastPath) writer.options.Release();
                writer.cards = null;
                reusable = writer;
            }
        }

        private byte[] PackWords()
        {
            // Endpoint writes are 32-bit aligned. Word encoding is reversible and leaves
            // card and tag interning on their existing fixed-width inputs.
            if (compact.Length < length + length / sizeof(int))
                compact = new byte[length + length / sizeof(int)];
            int end = 0;
            for (int i = 0; i < length; i += sizeof(int))
            {
                uint value = BinaryPrimitives.ReadUInt32LittleEndian(buffer.AsSpan(i, sizeof(int)));
                while (value >= 0x80)
                {
                    compact[end++] = (byte)(value | 0x80);
                    value >>= 7;
                }
                compact[end++] = (byte)value;
            }
            return compact.AsSpan(0, end).ToArray();
        }

        private Span<byte> Reserve(int size)
        {
            int end = length + size;
            if (end > buffer.Length) Array.Resize(ref buffer, Math.Max(end, buffer.Length * 2));
            var span = buffer.AsSpan(length, size);
            length = end;
            return span;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void Int(int value)
        {
            if ((uint)length > (uint)(buffer.Length - sizeof(int))) Grow();
            BinaryPrimitives.WriteInt32LittleEndian(buffer.AsSpan(length, sizeof(int)), value);
            length += sizeof(int);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private void Grow() => Array.Resize(ref buffer, buffer.Length * 2);
        private void Double(double value) => BinaryPrimitives.WriteInt64LittleEndian(Reserve(sizeof(long)),
            value == 0 ? 0 : double.IsNaN(value) ? BitConverter.DoubleToInt64Bits(double.NaN) : BitConverter.DoubleToInt64Bits(value));
        private void String(string value) => Int(string.IsNullOrEmpty(value) ? 0 :
            Strings.GetOrAdd(value, static _ => Interlocked.Increment(ref lastString)));

        private void WriteState(FairBotState state)
        {
            var facts = state.Facts;
            Int(facts.Turn); Int(facts.CurrentPlayerId); Int(facts.DistinctFriendlyCharactersDamagedThisTurn);
            Int(facts.OpponentSecretCount);
            Player(facts.Own);
            Player(facts.Opponent);
            var deck = facts.OwnDeckKnowledge;
            Int(deck.Count);
            if (deck.Count != 0)
            {
                if (state.OwnDeckEncoding is { } encoding && BitConverter.IsLittleEndian)
                {
                    if (cards != null) Int(cards.InternDeck(encoding));
                    else MemoryMarshal.AsBytes(encoding.AsSpan()).CopyTo(Reserve(encoding.Length * sizeof(int)));
                }
                else
                {
                    int deckStart = length;
                    if (state.OwnDeckKnowledgeIsSorted)
                    {
                        foreach (var pair in deck)
                        {
                            Int(SabberStoneCore.Model.Card.InternCardId(pair.Key));
                            Int(pair.Value);
                        }
                    }
                    else
                    {
                        deckKeys.Clear();
                        deckKeys.AddRange(deck.Keys);
                        deckKeys.Sort(StringComparer.Ordinal);
                        foreach (string key in deckKeys)
                        {
                            Int(SabberStoneCore.Model.Card.InternCardId(key));
                            Int(deck[key]);
                        }
                    }
                    if (cards != null)
                    {
                        int id = cards.InternDeck(buffer.AsSpan(deckStart, length - deckStart));
                        length = deckStart;
                        Int(id);
                    }
                }
            }
            if (FairBotState.FastPath)
            {
                state.CollectOwnVisibleEffects(effects);
                Int(effects.Count);
                foreach (var effect in effects)
                {
                    Int(effect.Host); Int(effect.Card); Int(effect.Creator);
                }
            }
            else String(state.OwnVisibleEffectsKey());
            if (state.RewindKeep is { } rewind)
            {
                Int(1);
                WriteAction(rewind.Type, rewind.Source, rewind.Target, rewind.ChooseOne, rewind.Position);
                var choices = rewind.ChoicesText.AsSpan();
                Int(choices.IsEmpty ? 0 : 1 + choices.Count(','));
                while (!choices.IsEmpty)
                {
                    int comma = choices.IndexOf(',');
                    Int(int.Parse(comma < 0 ? choices : choices[..comma], CultureInfo.InvariantCulture));
                    choices = comma < 0 ? default : choices[(comma + 1)..];
                }
            }
            else if (state.CanExpand)
            {
                var player = state.FingerprintGame.CurrentPlayer;
                var tasks = FairBotState.FastPath ? player.OptionsInto(options) : player.Options();
                tasks.Sort(CompareActions);
                Int(tasks.Count);
                foreach (var action in tasks)
                {
                    WriteAction(action.PlayerTaskType, BotAction.TaskSource(action), BotAction.TaskTarget(action),
                        action.ChooseOne, (action as PlayCardTask)?.ZonePosition ?? -1);
                    var choices = (action as ChooseTask)?.Choices;
                    Int(choices?.Count ?? 0);
                    if (choices != null)
                        for (int i = 0; i < choices.Count; i++) Int(choices[i]);
                }
            }
            else Int(0);

            var weapon = Seat(state.FingerprintGame, facts.Own.PlayerId).Hero.Weapon;
            Int(weapon == null ? 0 : PayloadRules.WeaponSpellDbfId(weapon));
            var hand = facts.Own.Hand;
            Int(hand.Count);
            for (int i = 0; i < hand.Count; i++)
            {
                var card = hand[i];
                Int(card.CardInternId);
                Int(card.Cost);
                Int(card.ScriptData1);
            }
        }

        private void WriteAction(PlayerTaskType type, int source, int target, int choice, int position)
        {
            Int((int)type); Int(source); Int(target); Int(choice); Int(position);
        }

        private static int CompareActions(PlayerTask x, PlayerTask y)
        {
            int order = ((int)x.PlayerTaskType).CompareTo((int)y.PlayerTaskType);
            if (order != 0) return order;
            order = BotAction.TaskSource(x).CompareTo(BotAction.TaskSource(y));
            if (order != 0) return order;
            order = BotAction.TaskTarget(x).CompareTo(BotAction.TaskTarget(y));
            if (order != 0) return order;
            order = x.ChooseOne.CompareTo(y.ChooseOne);
            if (order != 0) return order;
            order = ((x as PlayCardTask)?.ZonePosition ?? -1).CompareTo((y as PlayCardTask)?.ZonePosition ?? -1);
            if (order != 0) return order;
            var left = (x as ChooseTask)?.Choices;
            var right = (y as ChooseTask)?.Choices;
            int count = left?.Count ?? 0;
            order = count.CompareTo(right?.Count ?? 0);
            for (int i = 0; order == 0 && i < count; i++) order = left[i].CompareTo(right[i]);
            return order;
        }

        private void Player(FairPlayer player)
        {
            Int(player.PlayerId); Int(player.Mana); Int(player.BaseMana); Int(player.DeckCount); Int((int)player.PlayState);
            Int(player.OverloadOwed); Int(player.OverloadLocked);
            Int(player.SecretEntityIds.Count);
            foreach (int id in player.SecretEntityIds) Int(id);
            Int(player.PendingQuestRewards.Count);
            foreach (string reward in player.PendingQuestRewards) String(reward);
            Int(player.OpaqueQuestRewards.Count);
            if (player.OpaqueQuestRewards.Count != 0)
            {
                rewardKeys.Clear();
                rewardKeys.AddRange(player.OpaqueQuestRewards.Keys);
                rewardKeys.Sort();
                foreach (int id in rewardKeys)
                {
                    Int(id);
                    String(player.OpaqueQuestRewards[id]);
                }
            }
            sorted[0] = player.Hero;
            sorted[1] = player.HeroPower;
            sorted[2] = player.Weapon;
            WriteSorted(player.Weapon == null ? 2 : 3);
            Zone(player.Board); Zone(player.Hand); Zone(player.Locations);
            Zone(player.Auras); Zone(player.Secrets); Zone(player.Quests); Zone(player.QuestEffects);
        }

        private void Zone(IReadOnlyList<FairCard> cards)
        {
            if (cards.Count > sorted.Length) Array.Resize(ref sorted, cards.Count);
            int count = 0;
            for (int i = 0; i < cards.Count; i++)
                if (cards[i] is { } card) sorted[count++] = card;
            WriteSorted(count);
        }

        private void WriteSorted(int count)
        {
            for (int i = 1; i < count; i++)
            {
                var card = sorted[i];
                int j = i;
                while (j > 0 && sorted[j - 1].EntityId > card.EntityId)
                {
                    sorted[j] = sorted[j - 1];
                    j--;
                }
                sorted[j] = card;
            }
            Int(count);
            for (int i = 0; i < count; i++) Card(sorted[i]);
            Array.Clear(sorted, 0, count);
        }

        private void Card(FairCard card)
        {
            if (cards == null) { WriteCard(card); return; }
            int id;
            if (card.EndpointSharedSlot >= 0)
            {
                ref int slot = ref cards.MaskedSlots[card.EndpointSharedSlot];
                if (slot == 0) slot = InternCard(card);
                id = slot;
            }
            else
            {
                long stamp = Volatile.Read(ref card.EndpointInternStamp);
                if ((int)(stamp >> 32) == cards.Epoch) id = (int)stamp;
                else
                {
                    id = InternCard(card);
                    Volatile.Write(ref card.EndpointInternStamp, ((long)cards.Epoch << 32) | (uint)id);
                }
            }
            Int(id);
        }

        private int InternCard(FairCard card)
        {
            int start = length;
            WriteCard(card);
            int id = cards.Intern(buffer.AsSpan(start, length - start));
            length = start;
            return id;
        }

        private void WriteCard(FairCard card)
        {
            Int(card.EntityId); Int(card.CardInternId); Int(card.Position); Int(card.Cost);
            Int(card.Attack); Int(card.Health); Int(card.Armor); Int(card.Durability);
            Int(card.AttackLimit); Int(card.AttacksThisTurn);
            bool hasDeath = card.DeathValue.Any || card.RebornValue.Any;
            bool hasDeathKey = card.HasAttachedEffects && card.Death != null;
            Int(Bit(card.Taunt, 0) | Bit(card.DivineShield, 1) | Bit(card.Frozen, 2) |
                Bit(card.Exhausted, 3) | Bit(card.CantAttack, 4) | Bit(card.CantAttackHeroes, 5) |
                Bit(card.Untouchable, 6) | Bit(card.Stealth, 7) | Bit(card.Immune, 8) | Bit(card.RushOnly, 9) |
                Bit(card.GeneratedQuest, 10) | Bit(hasDeath, 11) | Bit(hasDeathKey, 12) | Bit(card.Held != null, 13));
            if (hasDeath)
            {
                Death(card.DeathValue); Death(card.RebornValue); Death(card.RebornDeathValue);
            }
            if (hasDeathKey) String(card.Death.Key);
            if (card.Held != null)
            {
                Int(card.Held.Count);
                foreach (string held in card.Held) String(held);
            }
            var tags = (FairTags)card.Tags;
            if (cards == null) { WriteTags(tags); return; }
            if (tags.Count == 0) { Int(0); return; }
            if (card.EndpointSharedSlot >= 0)
            {
                int tagStart = length;
                WriteTags(tags);
                int tagId = cards.InternTags(buffer.AsSpan(tagStart, length - tagStart));
                length = tagStart;
                Int(tagId);
                return;
            }
            long stamp = Volatile.Read(ref tags.EndpointInternStamp);
            if ((int)(stamp >> 32) == cards.Epoch) { Int((int)stamp); return; }
            int start = length;
            WriteTags(tags);
            int id = cards.InternTags(buffer.AsSpan(start, length - start));
            length = start;
            Volatile.Write(ref tags.EndpointInternStamp, ((long)cards.Epoch << 32) | (uint)id);
            Int(id);
        }

        private void WriteTags(FairTags tags)
        {
            Int(tags.Count);
            int bytes = tags.Count * sizeof(int);
            MemoryMarshal.AsBytes(tags.RawKeys.AsSpan(0, tags.Count)).CopyTo(Reserve(bytes));
            MemoryMarshal.AsBytes(tags.RawValues.AsSpan(0, tags.Count)).CopyTo(Reserve(bytes));
        }

        private static int Bit(bool value, int shift) => value ? 1 << shift : 0;

        private void Death(FairDeathValue value)
        {
            Double(value.Bodies); Double(value.Attack); Double(value.Health); Double(value.Cost);
            Double(value.Taunt); Double(value.Shield); Double(value.Cards); Double(value.OpponentCards);
            Double(value.Other);
        }
    }
}
