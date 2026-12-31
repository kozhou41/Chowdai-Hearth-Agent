using System;
using System.Linq;
using SabberStoneCore.Enums;
using SabberStoneCore.Model.Entities;

namespace SabberStoneCore.Model
{
	public partial class Game
	{
		public HistoryFacts HistoryFacts { get; private set; }
		[NonSerialized] private HistoryRecorder _facts;
		internal HistoryRecorder Facts => _facts ?? (_facts=new HistoryRecorder(this));
		internal void UseFairHistoryProjection(HistoryFacts projection)
		{
			HistoryFacts = projection;
			_displayZonesReady = false;
			NoteMutation();
		}
		/// <summary>Replace only the simulation clone root; masking is not gameplay.</summary>
		public void ProjectHistoryForFairView(int ownerId, System.Collections.Generic.IReadOnlyCollection<int> publiclyKnownHand = null)
		{
			if(ownerId!=Player1.PlayerId && ownerId!=Player2.PlayerId) throw new ArgumentOutOfRangeException(nameof(ownerId));
			UseFairHistoryProjection(HistoryFacts.ProjectForFairView(this, ownerId, publiclyKnownHand));
		}
	}
	// The only gameplay writer. Scopes are invocation-local, never cloned or hydrated.
	internal sealed partial class HistoryRecorder
	{
		private readonly Game _game;
		private HistoryFacts Store=>_game.HistoryFacts;
		internal bool ImportingLiveSnapshot { get; set; }
		private int Active=>ImportingLiveSnapshot ? 0 : _game.CurrentPlayer?.Id ?? 0;
		private long Seq=>Store.Sequence;
		private int Turn=>ImportingLiveSnapshot ? 0 : _game.Turn;
		private int _playing, _otherBoardEntry, _handEntity, _moving, _turnStartDraw;
		private HistoryBoardIdentity _movedBoard;
		private bool _playBoardPending;
		private int _choiceOffers;
        internal bool CreatingChoiceOffers => _choiceOffers != 0;
		private HistoryHandEntryKind _handKind;
        private Zone _handFrom;
		private ShuffleScope _shuffle;
		private CastScope _cast;
		internal HistoryRecorder(Game game) { _game=game; }
		/// <summary>Entity of the hand play in flight (0 outside a play); its own play fact is already recorded.</summary>
		internal int PlayingEntity => _playing;
		private bool? Original(IPlayable e)=>Store.Origin(e.Id,e.Controller.Id);
		internal void EntityCreated(Card card) { if(_choiceOffers==0) Store.Enroll(card); }
		internal void AdmitDefinition(Card card) => Store.Enroll(card);
		internal Cleanup ChoiceOffers()
		{ _choiceOffers++; return new Cleanup(this, Cleanup.ChoiceOffers); }
		internal void TurnStarted() => TurnStarted(Turn, _game.CurrentPlayer);
		internal void TurnStarted(int turn, Controller c)
		{
			Store.CurrentTurn=turn;
			var opposing=c.Opponent;
			Store.Append(new TurnStartedFact(Seq,turn,c.Id,Store.Query.TurnsTaken(c.Id)+1,c.Hero.Health,c.Hero.BaseHealth,c.Hero.Armor,
				c.HandZone.Count,c.DeckZone.Count,c.BoardZone.Count,opposing.Hero.Health,opposing.Hero.Armor,c.BaseMana,opposing.BaseMana));
		}
		internal void LiveBoardPlay(Minion minion, int turn, Controller player)
		{
			var board=Store.Board(minion.Id);
			if(board==null || board.PlayId!=0) return;
			int controller=player.Id;
			long playId=Seq;
			// The snapshot knows the play and its live incarnation, but not what it cost.
			Store.Append(new ManaSpentFact(playId,turn,controller,controller,minion.Id,0,0,HistoryPaymentKind.Play,playId));
			Store.Append(new CardPlayedFact(Seq,turn,controller,controller,minion.Id,Store.Definition(minion.Card),minion.Card,
				Store.Origin(minion.Id,controller),playId,0));
			Store.SetBoard(minion.Id,new HistoryBoardIdentity(board.Incarnation,playId,turn));
		}
		internal void LiveCardPlay(Card card, int turn, Controller player)
		{
			int controller=player.Id;
			long playId=Seq;
			Store.Append(new ManaSpentFact(playId,turn,controller,controller,0,0,0,HistoryPaymentKind.Play,playId));
			Store.Append(new CardPlayedFact(Seq,turn,controller,controller,0,Store.Definition(card),card,null,playId,0));
		}
		internal Cleanup TurnStartDraw()
		{ _turnStartDraw++;return new Cleanup(this, Cleanup.TurnStartDraw); }
		internal Cleanup Play(IPlayable e)
		{
			if(_paymentPlay==0) throw new InvalidOperationException("Missing history play payment annotation.");
			int old=_playing; bool pending=_playBoardPending; _playing=e.Id; _playBoardPending=true;
			var history = e.Controller.PlayHistory;
			var play = history[history.Count - 1];
			var definition = Store.Definition(Actions.ObjectiveRules.PlayDefinition(e));
			Store.Append(new CardPlayedFact(Seq,Turn,e.Controller.Id,Active,e.Id,definition,e.Card,Original(e),_paymentPlay,e[GameTag.TAG_LAST_KNOWN_COST_IN_HAND],play.HandPosition,play.HandCount));
			return new Cleanup(this, Cleanup.Play, old, pending ? 1 : 0);
		}
		internal IDisposable ControlTransfer(Minion entity,IEntity source)
		{
			int oldEntity=_moving; var oldBoard=_movedBoard;
			int from=entity.Controller.Id;var moved=Store.Board(entity.Id);
			_moving=entity.Id; _movedBoard=Store.Board(entity.Id); _otherBoardEntry++;
			return new Cleanup(()=>{
				var current=Store.Board(entity.Id);
				if(moved!=null && current!=null && from!=entity.Controller.Id)
				{
					var actual=source??_executingSource;long cast=CastId(actual as IPlayable);
					Store.Append(new ControlChangedFact(Seq,Turn,entity.Controller.Id,Active,entity.Id,moved.Incarnation,current.Incarnation,from,entity.Controller.Id,
						actual?.Id??0,actual?.Controller?.Id??0,cast,_game.Resolution.Current.SequenceId));
				}
				_moving=oldEntity;_movedBoard=oldBoard;_otherBoardEntry--;
			});
		}
		internal void BoardEntered(Minion e,bool summon=true)
		{
			long incarnation=Store.NextIncarnation++;
			var play=_playing==e.Id && _playBoardPending ? Store.Query.LatestPlay(e.Id) : null;
			if(play!=null) _playBoardPending=false;
			var previous=_moving==e.Id?_movedBoard:null;
			Store.SetBoard(e.Id,new HistoryBoardIdentity(incarnation,play?.PlayId??previous?.PlayId??0,play?.Turn??previous?.PlayedTurn??0));
			if(summon && _otherBoardEntry==0)
            {
				Store.Append(new MinionSummonedFact(Seq,Turn,e.Controller.Id,Active,e.Id,Store.Definition(e.Card),e.Card,Original(e),incarnation,play?.PlayId??0));
                Actions.OldGodRules.RecordSummon(e);
            }
            RecordRebirth(e);
		}
		internal void BoardLeft(Minion e)
		{
			var board=Store.Board(e.Id);if(board==null) return;
			if(_moving!=e.Id)
			{
				var source=_executingSource;Store.Append(new MinionLeftPlayFact(Seq,Turn,e.Controller.Id,Active,e.Id,board.Incarnation,source?.Id??0,
					source?.Controller?.Id??0,CastId(source as IPlayable),_game.Resolution.Current.SequenceId,HistoryBoardLeaveReason.Other));
			}
			Store.RemoveBoard(e.Id);
		}
		internal void Died(Minion e, int costAtDeath)
		{
			var board=Store.Board(e.Id) ?? throw new InvalidOperationException($"Missing history board-entry annotation: {e.Card.Id} entity={e.Id} zone={e.Zone?.Type} turn={Turn}.");
			Store.Append(new MinionDiedFact(Seq,Turn,e.Controller.Id,Active,e.Id,Store.Definition(e.Card),e.Card,Original(e),board.Incarnation,board.PlayId,board.PlayedTurn,e.Card.Name=="Treant",costAtDeath,
				e.HistoryDeathSourceId,e.HistoryDeathSourceControllerId,e.PendingHistoryDeathCause,e.HistoryDeathCastId,e.HistoryDeathResolutionId,e.HistoryDeathDamageSequence));
			Store.RemoveBoard(e.Id);e.ClearHistoryDeathCause();
		}

		internal void LiveMinionDeath(Minion minion)
		{
			int controller = minion.Controller.Id;
			Store.Append(new MinionDiedFact(Seq, Turn, controller, Active, minion.Id, Store.Definition(minion.Card),
				minion.Card, Original(minion), Store.NextIncarnation++, 0, 0, minion.Card.Name == "Treant",
				Math.Max(0, minion.Card.Cost), 0, 0, HistoryDeathCause.LiveSnapshot, 0, 0, 0));
		}
		internal Cleanup HandEntry(IPlayable e,HistoryHandEntryKind kind,Zone from=Zone.INVALID)
		{
			int old=_handEntity; var oldKind=_handKind; var oldFrom=_handFrom; _handEntity=e.Id;
			_handKind=_turnStartDraw!=0 && kind==HistoryHandEntryKind.Draw?HistoryHandEntryKind.TurnStartDraw:kind; _handFrom=from;
			return new Cleanup(this, Cleanup.HandEntry, old, (int)oldKind, oldFrom);
		}
        internal HistoryHandEntryKind HandEntryKind(IPlayable e) =>
            _handEntity==e.Id ? _handKind : Store.WasInitial(e.Id) || Store.Query.HandEntries().Any(f=>f.EntityId==e.Id) || Store.Query.Summons().Any(f=>f.EntityId==e.Id)
				|| Store.Query.Casts().Any(f=>f.EntityId==e.Id) || Store.Query.Events<ShuffleOperationFact>().Any(f=>f.EntityId==e.Id)
				? HistoryHandEntryKind.Other : HistoryHandEntryKind.Generated;
		internal void HandEntered(IPlayable e,Zone from=Zone.INVALID)
		{
            var kind = HandEntryKind(e);
			Store.Append(new HandEnteredFact(Seq,Turn,e.Controller.Id,Active,e.Id,kind,_executingSource?.Id ?? 0,_handEntity==e.Id && _handFrom!=Zone.INVALID ? _handFrom : from));
			RecordTransfer(e);
		}
		internal ShuffleScope Shuffle(int controllerId)
		{ var scope=new ShuffleScope(this,_shuffle,controllerId); _shuffle=scope; return scope; }
		internal IDisposable EnsureShuffle(int controllerId) => _shuffle==null ? Shuffle(controllerId) : null;
		internal void RequireShuffle() { if(_shuffle==null) throw new InvalidOperationException("Missing history shuffle producer annotation."); }
		internal void Shuffled(IPlayable e)
		{
			var scope=_shuffle ?? throw new InvalidOperationException("Missing history shuffle producer annotation.");
			if(scope.ControllerId==0) return;
			bool first=scope.Id==0;
			if(first) scope.Id=Store.NextOperation++;
			Store.Append(new ShuffleOperationFact(Seq,Turn,scope.ControllerId,Active,scope.Id,e.Id,e.Controller.Id,first));
		}
		internal Cleanup SuspendShuffle()
		{ var old=_shuffle; _shuffle=null; return new Cleanup(this, Cleanup.Shuffle, shuffle: old); }
		internal void MarkDiscover(Choice choice) { choice.HistoryDiscoverId=Store.NextOperation++; }
		internal void MarkDiscover(Controller controller)
		{
			var choice=controller.Choice;
			while(choice.NextChoice!=null) choice=choice.NextChoice;
			MarkDiscover(choice);
		}
		internal void Discover(Choice choice,int selected)
		{
			if(choice.HistoryDiscoverId==0 || Actions.DiscoverRealRules.IsRefresh(choice,selected)) return;
			// A fair-view simulation can pick a hidden deck offer (e.g. Tracking); its definition is unknowable.
			var definitions=Store.IsProjected && _game.IdEntityDic[selected] is Unknown ? null : new[]{Store.Definition(_game.IdEntityDic[selected].Card)};
			Store.Append(new DiscoverCompletedFact(Seq,Turn,choice.Controller.Id,Active,choice.HistoryDiscoverId,new[]{selected},definitions));
			choice.HistoryDiscoverId=0;
            if (_game.EmitPowerHistory) _game.PowerHistory.Add(Kettle.PowerHistoryBuilder.TagChange(choice.Controller.Id, Actions.DiscoverRealRules.CompletionEvent, 1));
		}
		internal void DiscoverAll(int controllerId,Card[] selected)
        {
            Store.Append(new DiscoverCompletedFact(Seq,Turn,controllerId,Active,Store.NextOperation++,Array.Empty<int>(),selected.Select(Store.Definition).ToArray(),true));
            if (_game.History) _game.PowerHistory.Add(Kettle.PowerHistoryBuilder.TagChange(controllerId, Actions.DiscoverRealRules.CompletionEvent, 1));
        }
		internal CastScope Cast(Spell e,HistoryCastKind kind,bool claimBody=false)
		{
			if(claimBody && _cast!=null && _cast.Entity.Id==e.Id && _cast.AllowBodyClaim && !_cast.BodyClaimed && !_cast.Finished)
			{ _cast.BodyClaimed=true; return new CastScope(this,_cast); }
			if(kind==HistoryCastKind.LiveSnapshot || !Enum.IsDefined(typeof(HistoryCastKind),kind))
				throw new ArgumentOutOfRangeException(nameof(kind));
			var scope=new CastScope(this,_cast,e,kind,Store.NextCast++); scope.BodyClaimed=claimBody; _cast=scope;
			RecordCast(scope,HistoryCastOutcome.Started); return scope;
		}
		private void RecordCast(CastScope cast,HistoryCastOutcome outcome)
		{ var e=cast.Entity; Store.Append(new SpellCastFact(Seq,Turn,cast.ControllerId,Active,e.Id,cast.Definition,cast.Card,cast.Original,cast.Id,cast.Kind,outcome)); }
		internal sealed class ShuffleScope:IDisposable
		{
			private readonly HistoryRecorder _owner; private readonly ShuffleScope _previous;
			internal readonly int ControllerId; internal long Id;
			internal ShuffleScope(HistoryRecorder owner,ShuffleScope previous,int controller) { _owner=owner;_previous=previous;ControllerId=controller; }
			public void Dispose()=>_owner._shuffle=_previous;
		}
		internal sealed class CastScope:IDisposable
		{
			private readonly HistoryRecorder _owner; private readonly CastScope _previous,_borrowed;
			internal readonly Spell Entity; internal readonly Card Card; internal readonly HistoryDefinition Definition;
			internal readonly bool? Original; internal readonly HistoryCastKind Kind; internal readonly long Id;
			internal readonly int ControllerId;

            private readonly Actions.AuraSpellRules.CastWitness _auraWitness;
			internal bool BodyClaimed,Finished,AllowBodyClaim;
            internal CastScope Previous=>_previous;
			internal CastScope(HistoryRecorder owner,CastScope borrowed) { _owner=owner;_borrowed=borrowed; }
			internal CastScope(HistoryRecorder owner,CastScope previous,Spell e,HistoryCastKind kind,long id)
			{ _owner=owner;_previous=previous;Entity=e;Card=e.Card;ControllerId=e.Controller.Id;Definition=owner.Store.Definition(e.Card);Original=owner.Original(e);Kind=kind;Id=id;
                _auraWitness=Actions.AuraSpellRules.BeginCast(e,kind); }
			internal void Complete(HistoryCastOutcome outcome=HistoryCastOutcome.Completed)
			{ if(_borrowed!=null) return; if(Finished) return; _owner.RecordCast(this,outcome);Finished=true;
                if(outcome==HistoryCastOutcome.Completed) Actions.AuraSpellRules.CompleteCast(Entity,_auraWitness); }
			public void Dispose() { if(_borrowed!=null) return; _owner._cast=_previous; }
		}
		internal readonly struct Cleanup : IDisposable
		{
			internal const byte ChoiceOffers = 1, TurnStartDraw = 2, Play = 3, HandEntry = 4, Shuffle = 5;
			internal const byte Executing = 6, SuppressHealth = 7, Fatigue = 8, PlayPayment = 9, PlayerAttack = 10;
			private readonly Action _cleanup;
			[NonSerialized] private readonly HistoryRecorder _owner;
			[NonSerialized] private readonly byte _kind;
			[NonSerialized] private readonly int _entity, _previous;
			[NonSerialized] private readonly Zone _zone;
			[NonSerialized] private readonly ShuffleScope _shuffle;
			[NonSerialized] private readonly IEntity _previousSource;
			[NonSerialized] private readonly long _previousPlay;

			internal Cleanup(Action cleanup) { _cleanup = cleanup; }
			internal Cleanup(HistoryRecorder owner, byte kind, int entity = 0, int previous = 0,
				Zone zone = Zone.INVALID, ShuffleScope shuffle = null, IEntity previousSource = null, long previousPlay = 0)
			{
				_owner = owner; _kind = kind; _entity = entity; _previous = previous; _zone = zone; _shuffle = shuffle;
				_previousSource = previousSource; _previousPlay = previousPlay;
			}

			public void Dispose()
			{
				switch (_kind)
				{
					case ChoiceOffers: _owner._choiceOffers--; break;
					case TurnStartDraw: _owner._turnStartDraw--; break;
					case Play: _owner._playing = _entity; _owner._playBoardPending = _previous != 0; break;
					case HandEntry: _owner._handEntity = _entity; _owner._handKind = (HistoryHandEntryKind)_previous; _owner._handFrom = _zone; break;
					case Shuffle: _owner._shuffle = _shuffle; break;
					case Executing: _owner._executingSource = _previousSource; break;
					case SuppressHealth: _owner._healthMutation--; break;
					case Fatigue: _owner._fatigue = _previous != 0; break;
					case PlayPayment: _owner._paymentEntity = _entity; _owner._paymentPlay = _previousPlay; break;
					case PlayerAttack: _owner._playerAttack = _previous != 0; break;
					default: _cleanup?.Invoke(); break;
				}
			}
		}
	}
	internal sealed class HistoryBoardIdentity
	{
		internal readonly long Incarnation,PlayId; internal readonly int PlayedTurn;
		internal HistoryBoardIdentity(long incarnation,long playId,int playedTurn) { Incarnation=incarnation;PlayId=playId;PlayedTurn=playedTurn; }
	}
}
