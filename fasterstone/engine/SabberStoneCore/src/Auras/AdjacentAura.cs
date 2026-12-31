using System.Collections.Generic;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Model.Zones;
// ReSharper disable ObjectCreationAsStatement

namespace SabberStoneCore.Auras
{
	public class AdjacentAura : IAura
	{
		private Minion _left;
		private Minion _right;
		private bool _toBeRemoved;

		private readonly IEffect[] _effects;
        private readonly GameTag? _attackAmountTag;
		private readonly Minion _owner; 
		private readonly BoardZone _board;
		private readonly bool _history;

		public readonly Card EnchantmentCard;

		IPlayable IAura.Owner => _owner;
		public bool BoardChanged { get; set; }


		public AdjacentAura(params IEffect[] effects)
		{
			_effects = effects;
		}

		/// <summary>Snapshot a source-owned attack magnitude when the aura activates.</summary>
        public AdjacentAura(GameTag attackAmountTag) { _attackAmountTag = attackAmountTag; }

        public AdjacentAura(string enchantmentId)
		{
			EnchantmentCard = Cards.FromId(enchantmentId);
			//_effects = EnchantmentCard.Power.Enchant.Effects;
		}

		private AdjacentAura(AdjacentAura prototype, Minion owner, bool cloning) : this()
		{
			EnchantmentCard = prototype.EnchantmentCard;
			_attackAmountTag = prototype._attackAmountTag;
            _effects = _attackAmountTag.HasValue && !cloning
                ? new IEffect[] { Effects.Attack_N(owner[_attackAmountTag.Value]) }
                : prototype._effects ?? EnchantmentCard.Power.Enchant.Effects;
			_owner = owner;
			_history = owner.Game.History;
			owner.OngoingEffect = this;
			owner.Game.AddAura(this);
			_board = owner.Controller.BoardZone;
			_board.AdjacentAuras.Add(this);

			if (cloning)
			{
				// A search clone may be taken between board removal and the next aura pass.
				_toBeRemoved = prototype._toBeRemoved;
				BoardChanged = prototype.BoardChanged;
				if (prototype._left != null)
					_left = (Minion)owner.Game.IdEntityDic[prototype._left.Id];
				if (prototype._right != null)
					_right = (Minion)owner.Game.IdEntityDic[prototype._right.Id];
			}
		}

		public void Update()
		{
			int pos = _owner.ZonePosition;
			// ZonePosition survives a move out of play. Only a live physical slot owns neighbours.
			if (_toBeRemoved || _owner.Zone != _board || (uint)pos >= (uint)_board.SlotCount ||
				!ReferenceEquals(_board.GetSlot(pos), _owner))
			{
				if (_left != null)
					DeApply(_left);
				if (_right != null)
					DeApply(_right);
				_left = null;
				_right = null;
				_board.AdjacentAuras.Remove(this);
				if (_owner.OngoingEffect == this) _owner.OngoingEffect = null;
				_owner.Game.RemoveAura(this);
				return;
			}

			if (!BoardChanged) return;

			// Check left-side
			if (_left != null)
			{
				if (_left.Zone?.Type != Zone.PLAY || _left.ZonePosition != pos - 1)
				{
					DeApply(_left);
					_left = null;
				}
			}
			if (_left == null && pos > 0)
			{
				Minion left = (_board.HasLocations ? _board.GetSlot(pos - 1) as Minion : _board[pos - 1]);
				if (left != null && !left.Untouchable)
				{
					Apply(left);
					_left = left;
				}
			}

			// Check right-side
			if (_right != null)
			{
				if (_right.Zone?.Type != Zone.PLAY || _right.ZonePosition != pos + 1)
				{
					DeApply(_right);
					_right = null;
				}
			}
			if (_right == null && pos < _board.SlotCount - 1)
			{
				Minion right = (_board.HasLocations ? _board.GetSlot(pos + 1) as Minion : _board[pos + 1]);
				if (right != null && !right.Untouchable)
				{
					Apply(right);
					_right = right;
				}
			}

			BoardChanged = false;
		}

		public void Remove()
		{
			_toBeRemoved = true;
		}

		public void Clone(IPlayable clone)
		{
			new AdjacentAura(this, (Minion) clone, true);
		}

		void IAura.Activate(IPlayable owner)
		{
			new AdjacentAura(this, (Minion) owner, false);
		}

        internal void DeApplyDormant(Minion minion)
        {
            if (_left == minion) { DeApply(minion); _left = null; }
            if (_right == minion) { DeApply(minion); _right = null; }
            BoardChanged = true;
        }

		private void Apply(Minion m)
		{
			for (int i = 0; i < _effects.Length; i++)
				_effects[i].ApplyAuraTo(m, _owner.Id);

			if (EnchantmentCard != null && _history)
			{
				Enchantment.GetInstance(m.Controller, _owner, m, in EnchantmentCard);
				for (int i = 0; i < _effects.Length; i++)
					_owner.Game.PowerHistory.Add(
						PowerHistoryBuilder.TagChange(_owner.Id, _effects[i].Tag, _owner[_effects[i].Tag]));
			}
		}

		private void DeApply(Minion m)
		{
			for (int i = 0; i < _effects.Length; i++)
				_effects[i].RemoveAuraFrom(m, _owner.Id);

			if (EnchantmentCard != null && (_history || EnchantmentCard.Power.Trigger != null))
			{
				int cardId = EnchantmentCard.AssetId;
				List<Enchantment> enchantments = m.AppliedEnchantments;
				for (int i = enchantments.Count - 1; i >= 0; i--)
					if (enchantments[i].Creator == _owner && enchantments[i].Card.AssetId == cardId)
					{
						enchantments.RemoveAt(i);
						break;
					}

				if (_history)
					for (int i = 0; i < _effects.Length; i++)
						_owner.Game.PowerHistory.Add(
							PowerHistoryBuilder.TagChange(_owner.Id, _effects[i].Tag, _owner[_effects[i].Tag]));
			}
		}

		public override string ToString()
		{
			return $"[AdjAura:{_owner}]";
		}
	}
}
