using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;

namespace SabberStoneCore.Model.Entities
{
	/// <summary>
	/// A collection of <see cref="IPlayable"/>/<see cref="int"/> id pairs of a <see cref="Game"/> instance.
	/// Implements <see cref="IDictionary"/>.
	/// </summary>
	[DebuggerDisplay("Count = {_count}")]
	public class EntityList : IDictionary<int, IPlayable>
	{
		private IPlayable[] _list;
		private int _count;
		[NonSerialized] private Game _lazyGame;
		[NonSerialized] private ulong _cloneCandidatesLow, _cloneCandidatesHigh;
		[NonSerialized] private bool _cloneCandidatesReady;
		// A search fork borrows one frozen table. Its replacements are sorted by ID,
		// indexed by rank in two bit masks. Forks copy only these occupied slots,
		// so reads never have to walk a parent chain. Dense/snapshot users flatten.
		[NonSerialized] private bool _sharedTable;
		[NonSerialized] private IPlayable[] _changes;
		[NonSerialized] private ulong _changedLow, _changedHigh;

		public IPlayable this[int id]
		{
			get
			{
				if (id >= _list.Length)
					throw new ArgumentOutOfRangeException();
				IPlayable value = At(id);
				if (value == null)
					throw new KeyNotFoundException();

				return value;
			}
			set
			{
				if (id >= _list.Length) Grow(id);

				var current = RawAt(id);
				if (_sharedTable && ReferenceEquals(current, value)) return;
				if (current == null)
					_count++;
				else if (current is Entity previous && !ReferenceEquals(previous, value) &&
					ReferenceEquals(previous.Game?.IdEntityDic, this))
					previous.InvalidateZoneDormancy();

				Write(id, value);
				UpdateCloneCandidate(id, value);
			}
		}

		internal EntityList(int length)
		{
			_list = length == 0 ? Array.Empty<IPlayable>() : new IPlayable[length];
			_cloneCandidatesReady = true;
		}

		internal void BorrowAll(EntityList source, Game game, int nextId, bool sparse)
		{
			if (sparse && source._list.Length >= 48 && nextId <= 128 && source.ChangeCount <= 24)
			{
				_sharedTable = source._sharedTable = true;
				_list = source._list;
				_changedLow = source._changedLow;
				_changedHigh = source._changedHigh;
				int count = ChangeCount;
				_changes = new IPlayable[Math.Max(12, count + 4)];
				if (count != 0) Array.Copy(source._changes, _changes, count);
			}
			else
			{
				int used = Math.Min(nextId, source._list.Length);
				for (int id = source._list.Length - 1; id >= used; id--)
					if (source.RawAt(id) != null) { used = id + 1; break; }
				_list = new IPlayable[Math.Max(used + 4, source._count + 4)];
				Array.Copy(source._list, _list, used);
				source.CopyChanges(_list);
			}
			_count = source._count;
			_lazyGame = game;
			_cloneCandidatesReady = source._cloneCandidatesReady;
			_cloneCandidatesLow = source._cloneCandidatesLow;
			_cloneCandidatesHigh = source._cloneCandidatesHigh;
		}

		[MethodImpl(MethodImplOptions.AggressiveInlining)]
		private static int PopCount(ulong bits)
		{
#if NET10_0_OR_GREATER
			return System.Numerics.BitOperations.PopCount(bits);
#else
			int count = 0;
			for (; bits != 0; bits &= bits - 1) count++;
			return count;
#endif
		}

		private int ChangeCount => PopCount(_changedLow) + PopCount(_changedHigh);

		[MethodImpl(MethodImplOptions.AggressiveInlining)]
		private int Rank(int id, ulong bit) => id < 64 ? PopCount(_changedLow & (bit - 1))
			: PopCount(_changedLow) + PopCount(_changedHigh & (bit - 1));

		private void Write(int id, IPlayable value)
		{
			if (!_sharedTable) { _list[id] = value; return; }
			if ((uint)id >= 128 || _changes == null)
			{
				// Even a frozen parent can materialize a borrowed slot on a read.
				DetachTable();
				_list[id] = value;
				return;
			}
			ulong bit = 1UL << id;
			ref ulong mask = ref (id < 64 ? ref _changedLow : ref _changedHigh);
			int index = Rank(id, bit);
			if ((mask & bit) == 0)
			{
				int count = ChangeCount;
				if (count == _changes.Length)
				{
					if (count >= 24) { DetachTable(); _list[id] = value; return; }
					Array.Resize(ref _changes, 24);
				}
				if (count != index) Array.Copy(_changes, index, _changes, index + 1, count - index);
				mask |= bit;
			}
			_changes[index] = value;
		}

		private void CopyChanges(IPlayable[] table)
		{
			if (_changes == null) return;
			for (int i = 0, j = 0; i < Math.Min(128, table.Length); i++)
				if (((i < 64 ? _changedLow : _changedHigh) & (1UL << i)) != 0) table[i] = _changes[j++];
		}

		private void DetachTable(int capacity = 0)
		{
			var table = new IPlayable[Math.Max(capacity, _list.Length)];
			Array.Copy(_list, table, _list.Length);
			CopyChanges(table);
			_list = table;
			_changes = null;
			_sharedTable = false;
			_changedLow = _changedHigh = 0;
		}

		private void Grow(int id)
		{
			int length = _list.Length;
			int capacity;
			if (_lazyGame != null)
				capacity = Math.Max(id + 5, length + Math.Max(16, length / 4));
			else
			{
				capacity = Math.Max(4, length * 2);
				while (id >= capacity) capacity <<= 1;
			}
			if (_sharedTable) DetachTable(capacity);
			else Array.Resize(ref _list, capacity);
		}

		internal void GetCloneCandidates(out ulong low, out ulong high)
		{
			if (!_cloneCandidatesReady)
			{
				_cloneCandidatesReady = true;
				for (int i = 0; i < Math.Min(128, _list.Length); i++) UpdateCloneCandidate(i, RawAt(i));
			}
			low = _cloneCandidatesLow;
			high = _cloneCandidatesHigh;
		}

		internal void NoteZoneChanged(IPlayable entity)
		{
			int id = entity.Id;
			if ((uint)id < (uint)Math.Min(128, _list.Length) && ReferenceEquals(RawAt(id), entity))
				UpdateCloneCandidate(id, entity);
		}

		private void UpdateCloneCandidate(int id, IPlayable entity)
		{
			if ((uint)id >= 128 || !_cloneCandidatesReady) return;
			ref ulong candidates = ref (id < 64 ? ref _cloneCandidatesLow : ref _cloneCandidatesHigh);
			ulong bit = 1UL << (id & 63);
			if (entity == null || entity.Zone?.Type is Enums.Zone.DECK or Enums.Zone.HAND or Enums.Zone.GRAVEYARD or Enums.Zone.SETASIDE)
				candidates &= ~bit;
			else candidates |= bit;
		}

		public void Add(int key, IPlayable value)
		{
			if (_list.Length <= key) Grow(key);

			if (RawAt(key) != null)
				throw new ArgumentException();
			Write(key, value);
			_count++;
			UpdateCloneCandidate(key, value);
		}

        internal ReadOnlySpan<IPlayable> Entries { get { Materialize(); return _list; } }

        // Raw slot access (null = absent) for scans that would otherwise copy Values.
        internal int Capacity => _list.Length;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal IPlayable RawAt(int id)
        {
            ulong bit = 1UL << id;
            return (uint)id < 128 && ((id < 64 ? _changedLow : _changedHigh) & bit) != 0
                ? _changes[Rank(id, bit)] : _list[id];
        }
        internal IPlayable LocalAt(int id)
        {
            var entity = (uint)id < (uint)_list.Length ? RawAt(id) : null;
            return _lazyGame == null || entity?.Game == _lazyGame ? entity : null;
        }

        internal IPlayable At(int id)
        {
            var entity = RawAt(id);
            return _lazyGame == null || entity == null || entity.Game == _lazyGame
                ? entity : _lazyGame.MaterializeLazyEntity(entity);
        }

        internal void Borrow(Game game, IPlayable entity)
        {
            _lazyGame = game;
            this[entity.Id] = entity;
        }

        internal void Materialize()
        {
            if (_changes != null) DetachTable(Count + 4);
            if (_lazyGame == null) return;
            for (int id = 0; id < _list.Length; id++) At(id);
            _lazyGame = null;
        }

		public ReadOnlySpan<IPlayable> GetSpan()
		{
			Materialize();
			return new ReadOnlySpan<IPlayable>(_list, 0, Count + 4);
		}

		#region IDictionary
		public bool ContainsKey(int key)
		{
			return _list.Length > key && RawAt(key) != null;
		}

		public bool Remove(int key)
		{
			if (RawAt(key) == null) return false;
			Write(key, null);
			UpdateCloneCandidate(key, null);
			return true;
		}

		public bool TryGetValue(int key, out IPlayable value)
		{
			// Like the indexer: an id outside the list (a client-only display actor) is absent, not an error.
			if ((uint)key >= (uint)_list.Length) { value = null; return false; }
			value = At(key);
			return value != null;
		}

		[DebuggerBrowsable(DebuggerBrowsableState.Never)]
		public ICollection<int> Keys { get; }

		[DebuggerBrowsable(DebuggerBrowsableState.RootHidden)]
		public ICollection<IPlayable> Values
		{
			get
			{
				Materialize();
				var values = new IPlayable[_count];
				int i = 0;
				foreach (IPlayable item in _list)
				{
					if (item == null) continue;

					values[i++] = item;
				}
				return values;
			}
		}

		public IEnumerator<KeyValuePair<int, IPlayable>> GetEnumerator()
		{
			Materialize();
			var list = _list;
			for (int i = 0; i < list.Length; i++)
				if (list[i] != null)
					yield return new KeyValuePair<int, IPlayable>(i, list[i]);
		}

		IEnumerator IEnumerable.GetEnumerator()
		{
			return GetEnumerator();
		}

		public void Add(KeyValuePair<int, IPlayable> item)
		{
			Add(item.Key, item.Value);
		}

		public void Clear()
		{
			if (_sharedTable) DetachTable();
			var list = _list;
			for (int i = 0; i < list.Length; i++)
				list[i] = null;
			_cloneCandidatesLow = _cloneCandidatesHigh = 0;
		}

		public bool Contains(KeyValuePair<int, IPlayable> item)
		{
			return RawAt(item.Key) != null;
		}

		public void CopyTo(KeyValuePair<int, IPlayable>[] array, int arrayIndex)
		{
			throw new NotImplementedException();
		}

		public bool Remove(KeyValuePair<int, IPlayable> item)
		{
			return Remove(item.Key);
		}

		[DebuggerBrowsable(DebuggerBrowsableState.Never)]
		public int Count => _count;
		[DebuggerBrowsable(DebuggerBrowsableState.Never)]
		public bool IsReadOnly => false;
		#endregion
	}
}
