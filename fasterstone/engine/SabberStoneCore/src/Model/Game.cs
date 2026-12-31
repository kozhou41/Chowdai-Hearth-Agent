#region copyright
// SabberStone, Hearthstone Simulator in C# .NET Core
// Copyright (C) 2017-2019 SabberStone Team, darkfriend77 & rnilva
//
// SabberStone is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License.
// SabberStone is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
#endregion
using SabberStoneCore.Actions;
using SabberStoneCore.Config;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Model.Rewind;
using SabberStoneCore.Model.Zones;
//using SabberStoneCore.Splits;
using SabberStoneCore.Tasks;
using SabberStoneCore.Tasks.PlayerTasks;
using System;
using SabberStoneCore.Model.Events;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using SabberStoneCore.Auras;
using SabberStoneCore.Triggers;

// TODO check if event should be removed
// TODO ... spellbender phase ??? and spell text ? wtf .. did you forget them???
// TODO [DS1_188] Gladiator's Longbow, check should be on IMMUNE_WHILE_ATTACKING
// TODO cleanup the Enchant class
// TODO refactor and cleanup SelfCondition & RelaCondition class
namespace SabberStoneCore.Model
{
	/// <summary>
	/// Signature used for passing tag update information around.
	/// </summary>
	/// <param name="sender">The sender, which is probably an entity.</param>
	/// <param name="t">The gametag which changed.</param>
	/// <param name="oldValue">The old value.</param>
	/// <param name="newValue">The new value.</param>
	public delegate void EntityChangedEventHandler(object sender, GameTag t, int oldValue, int newValue);

	/// <summary>
	/// The state machine which processes the given input and generates results which can be interpreted 
	/// to create a new set of inputs.
	/// 
	/// This is THE MOST IMPORTANT type, since it provides a simple interface for handling/processing 
	/// game data.
	/// </summary>
	/// <seealso cref="Entity" />
	public partial class Game : Entity
	{
		/// <summary>
		/// The entityID of the game itself is always 1.
		/// </summary>
		public const int GAME_ENTITYID = 1;

		/// <summary>
		/// The maximum minions that are allowed on the board.
		/// </summary>
		public const int MAX_MINIONS_ON_BOARD = 7;

		private GameConfig _gameConfig;

		private Controller _currentPlayer;

		/// <summary>
		/// List of activated auras.
		/// </summary>
		public readonly List<IAura> Auras;
		internal void AddAura(IAura aura)
		{
			Auras.Add(aura);
			NoteMutation();
		}

		internal void RemoveAura(IAura aura)
		{
			if (Auras.Remove(aura)) NoteMutation();
		}

		internal void RemoveAuraAt(int index)
		{
			Auras.RemoveAt(index);
			NoteMutation();
		}

		public readonly List<(int entityId, IEffect effect)> OneTurnEffects;
        internal Model.Costs.CostRuleState CostState;

		/// <summary>
		/// Temporal container to store Enchantment entities of One_Turn_effects.
		/// </summary>
		public readonly List<Enchantment> OneTurnEffectEnchantments;

		/// <summary>
		/// List of activated triggers that should be validated in advance.
		/// </summary>
		public readonly List<Trigger> Triggers;
		internal void AddTrigger(Trigger trigger)
		{
			Triggers.Add(trigger);
			NoteMutation();
		}

		internal void RemoveTrigger(Trigger trigger)
		{
			if (Triggers.Remove(trigger)) NoteMutation();
		}

		/// <summary>
		/// List of Minions that ready to be destroyed and to be removed from the BoardZone.
		/// </summary>
		public readonly List<Minion> DeadMinions = new List<Minion>();
        public readonly List<BoardObject> DeadBoardObjects = new List<BoardObject>();

		/// <summary>
		/// List of Minions summoned in current event.
		/// </summary>
		public readonly List<Minion> SummonedMinions = new List<Minion>();

		/// <summary>
		/// List of entity ids of Minions in the state of 'AttackableByRush'.
		/// </summary>
		public readonly List<int> RushMinions = new List<int>();

		/// <summary>
		/// List of entity ids of 'Ghostly' entities created by Echo ability.
		/// </summary>
		public readonly List<int> GhostlyCards = new List<int>();

		/// <summary>
		/// Gets or sets the index value for identifying the N-th clone of a game. (0-indexed)
		/// </summary>
		/// <value>The index of the clone.</value>
		public string CloneIndex { get; set; } = "[0]";

		/// <summary>
		/// Gets or sets the index of the next clone.<seealso cref="CloneIndex"/>
		/// </summary>
		/// <value>The index of the next clone.</value>
		public int NextCloneIndex { get; set; } = 1;
		[field: NonSerialized]
		public OfflinePoolManifest OfflinePools { get; private set; }

		internal void RestoreOfflinePools(OfflinePoolManifest manifest) => OfflinePools = manifest;
		internal bool LegacyPoolReplay => _gameConfig.LegacyPoolReplay;
		internal bool UnversionedRandomPoolReplay => _gameConfig.UnversionedRandomPoolReplay;
		internal bool LegacyBoardTransformAgeReplay => _gameConfig.LegacyBoardTransformAgeReplay;
		/// <summary>The match's random pool policy (see <see cref="GameConfig.PoolFormat"/>).</summary>
		public GenerationFormat PoolFormat => _gameConfig.PoolFormat;

		internal Util.DeepCloneableRandom Random { get; set; }

		/// <summary>
		/// Root seed used at construction; exact clones retain it and simulations use their derived seed.
		/// Legacy reset clones and later SetRandomSeed calls require their RNG state/reseed commands for replay.
		/// </summary>
		public long Seed { get; }

		public void SetRandomSeed(long seed) => Random.SetSeed(seed);
		public void Reseed(int seed) => SetRandomSeed(seed);

		///// <summary>
		///// Gets or sets the list of splitted (and fully resolved) games, derived from this game.
		///// The values hold the derived game instances and split meta information.
		///// </summary>
		///// <value><see cref="SplitNode"/></value>
		//public List<SplitNode> FinalSplits { get; set; }

		///// <summary>
		///// Gets or sets the list of splitted, but unresolved, game instances.
		///// These instances are derived from the current game instance but their TaskQueue
		///// still needs to process.
		///// </summary>
		///// <value><see cref="Game"/></value>
		//public List<Game> Splits { get; set; } = new List<Game>();

		/// <summary>
		/// Occurs when a TAG on an entity, which is hooked onto this game, changes.
		/// </summary>
		public event EntityChangedEventHandler EntityChangedEvent;

		/// <summary>Occurs when a random event was processed by this game.</summary>
		public event EventHandler<bool> RandomHappenedEvent;

		/// <summary>
		/// Gets the game event manager. This object delegates the state machine of
		/// the game.
		/// </summary>
		/// <value>The game event manager.</value>
		public GameEventManager GamesEventManager { get; }

		/// <summary>
		/// Holds all the controllers (== players) which are attached to this game.
		/// </summary>
		private readonly Controller[] _players = new Controller[2];

		/// <summary>
		/// Player with the first turn, alias Player 1.
		/// </summary>
		/// <value><see cref="Controller"/></value>
		public Controller Player1
		{
			get => _players[0];
			protected set => _players[0] = value;
		}

		/// <summary>
		/// Player starting at the second turn, alias Player 2.
		/// </summary>
		/// <value><see cref="Controller"/></value>
		public Controller Player2
		{
			get => _players[1];
			protected set => _players[1] = value;
		}

		/// <summary>
		/// Gets the format type of this game.
		/// </summary>
		/// <value><see cref="FormatType"/></value>
		public FormatType FormatType => _gameConfig.FormatType;

		///// <summary>Gets a value indicating whether this <see cref="Game"/> is intended to split.
		///// When TRUE, the game WILL SPLIT ITSELF when <see cref="Splits"/> contains games derived
		///// from this one with different random outcomes.
		///// </summary>
		///// <value><c>true</c> if splitting is intended; otherwise, <c>false</c>.</value>
		//public bool Splitting => _gameConfig.Splitting;

		/// <summary>Gets a value indicating whether this <see cref="Game"/> records debug logs.
		/// When TRUE, detailed information each process step will be saved in <see cref="Logs"/>
		/// in a form of <see cref="LogEntry"/>.
		/// </summary>
		public bool Logging => _gameConfig.Logging;

		/// <summary>Gets or sets the power history container. 
		/// This object facilitates building POWER blocks to send to the hearthstone client.
		/// </summary>
		/// <value><see cref="Kettle.PowerHistory"/></value>
		public PowerHistory PowerHistory { get; private set; }

		/// <summary>Gets a value indicating whether this <see cref="Game"/> has Power History 
		/// building enabled.
		/// </summary>
		/// <value><c>true</c> if history building is enabled; otherwise, <c>false</c>.</value>
		public bool History => _gameConfig.History;

		/// <summary>Immutable compatibility selection for this game.</summary>
		[field: NonSerialized] // Serialized explicitly by the versioned snapshot header.
		public bool EnableCorpses { get; private set; }

		/// <summary>
		/// Gets the task queue.
		/// </summary>
		/// <value>The task queue.</value>
		/// <autogeneratedoc />
		public readonly TaskQueue TaskQueue;

        public ResolutionScheduler Resolution { get; private set; }

		public readonly TriggerManager TriggerManager = new TriggerManager();

		internal EventMetaData CurrentEventData { get; set; }

		private int _idIndex = 4;
		/// <summary>Gets the next entity identifier.</summary>
		/// <value>The next entity id.</value>
		public int NextId => _idIndex++;

		private int _oopIndex;
		/// <summary>Gets the next order of play index.</summary>
		/// <value>The next oop index.</value>
		public int NextOop => _oopIndex++;

		/// <summary>Ovewrites the internal index (multiple) values.
		/// This method is relevant when cloning games.
		/// </summary>
		/// <param name="id">The nex entity ID.</param>
		/// <param name="oop">The next OOP index.</param>
		public void SetIndexer(int id, int oop)
		{
			_idIndex = id;
			_oopIndex = oop;
		}

		///// <summary>
		///// Gets the dictionary containing all generated entities for this game.
		///// </summary>
		///// <value><see cref="IPlayable"/></value>
		public EntityList IdEntityDic { get; private set; }

		/// <summary>
		/// Gets the dictionary containing all generated choice sets for this game.
		/// </summary>
		/// <value><see cref="PowerEntityChoices"/></value>
		public Dictionary<int, PowerEntityChoices> EntityChoicesMap
		{
			get => History ? field ??= new Dictionary<int, PowerEntityChoices>() : field;
			private set;
		}

		/// <summary>
		/// Gets all the dictionary containing all generated option sets for this game.
		/// </summary>
		/// <value><see cref="PowerAllOptions"/></value>
		public Dictionary<int, PowerAllOptions> AllOptionsMap
		{
			get => History ? field ??= new Dictionary<int, PowerAllOptions>() : field;
			private set;
		}

		/// <summary>
		/// Gets or sets the collection of log entries.
		/// </summary>
		/// <value><see cref="LogEntry"/></value>
		public Queue<LogEntry> Logs { get; }

		/// <summary>Initializes a new instance of the <see cref="Game"/> class.</summary>
		/// <param name="gameConfig">The game configuration.</param>
		/// <param name="setupHeroes"></param>
		public Game(GameConfig gameConfig, bool setupHeroes = true)
			: base(null, Card.CardGame, new EntityData
			{
				[GameTag.ENTITY_ID] = GAME_ENTITYID,
				[GameTag.ZONE] = (int)Enums.Zone.PLAY,
				[GameTag.CARDTYPE] = (int)CardType.GAME
			})
		{
			Seed = gameConfig.RandomSeed ?? CreateSeed();
			HistoryFacts = new HistoryFacts();
			CostState = new Model.Costs.CostRuleState();
			Resolution = new ResolutionScheduler();
			Random = new Util.DeepCloneableRandom(Seed);
			IdEntityDic = new EntityList(75);
			_gameConfig = gameConfig;
			EnableCorpses = gameConfig.EnableCorpses;
			Game = this;
			Auras = new List<IAura>();
			_ruleFlagsReady = true;
			Triggers = new List<Trigger>();
			GamesEventManager = GameEventManager.Attach(this);

			bool history = gameConfig.History;
			if (gameConfig.Logging)
			{
				_logging = true;
				Logs = new Queue<LogEntry>();
			}

			if (history)
			{
				_history = true;
				EntityChoicesMap = new Dictionary<int, PowerEntityChoices>();
				AllOptionsMap = new Dictionary<int, PowerAllOptions>();
				PowerHistory = new PowerHistory();
				PowerHistory.TrackRandomDraws(() => Random.DrawCount);
			}

			EntityData p1Dict = history
				? new EntityData(64)
				{
					//[GameTag.HERO_ENTITY] = heroId,
					[GameTag.MAXHANDSIZE] = Controller.MaxHandSize,
					[GameTag.STARTHANDSIZE] = 4,
					[GameTag.PLAYER_ID] = 1,
					[GameTag.TEAM_ID] = 1,
					[GameTag.ZONE] = (int) SabberStoneCore.Enums.Zone.PLAY,
					[GameTag.CONTROLLER] = 1,
					[GameTag.MAXRESOURCES] = Controller.MaxResources,
					[GameTag.CARDTYPE] = (int) CardType.PLAYER
				}
				: new EntityData(64)
				{
					{GameTag.MAXRESOURCES, 10},
					{GameTag.MAXHANDSIZE, 10}
				};
			EntityData p2Dict = history
				? new EntityData(64)
				{
					//[GameTag.HERO_ENTITY] = heroId,
					[GameTag.MAXHANDSIZE] = 10,
					[GameTag.STARTHANDSIZE] = 4,
					[GameTag.PLAYER_ID] = 2,
					[GameTag.TEAM_ID] = 2,
					[GameTag.ZONE] = (int) SabberStoneCore.Enums.Zone.PLAY,
					[GameTag.CONTROLLER] = 2,
					[GameTag.MAXRESOURCES] = 10,
					[GameTag.CARDTYPE] = (int) CardType.PLAYER
				}
				: new EntityData(64)
				{
					{GameTag.MAXRESOURCES, 10},
					{GameTag.MAXHANDSIZE, 10}
				};
			_players[0] = new Controller(this, gameConfig.Player1Name, 1, 2, p1Dict);
			_players[1] = new Controller(this, gameConfig.Player2Name, 2, 3, p2Dict);

			// add power history create game
			if (history) PowerHistory.Add(PowerHistoryBuilder.CreateGame(this, _players));

			if (setupHeroes)
			{
				_players[0].AddHeroAndPower(gameConfig.Player1HeroCard ?? Cards.HeroCard(gameConfig.Player1HeroClass));
				_players[0].BaseClass = _players[0].HeroClass;

				_players[1].AddHeroAndPower(gameConfig.Player2HeroCard ?? Cards.HeroCard(gameConfig.Player2HeroClass));
				_players[1].BaseClass = _players[1].HeroClass;
			}

			TaskQueue = new TaskQueue(this);

			OneTurnEffects = new List<(int, IEffect)>();
			OneTurnEffectEnchantments = new List<Enchantment>();

			if (!gameConfig.Shuffle && !gameConfig.DrawWithRandom)
			{
				gameConfig.Player1Deck?.Reverse();
				gameConfig.Player2Deck?.Reverse();
			}

			// setting up the decks ...
			gameConfig.Player1Deck?.ForEach(p =>
			{
				Player1.AddDeckCard(p);
				FromCard(Player1, p, null, Player1.DeckZone);
			});
			gameConfig.Player2Deck?.ForEach(p =>
			{
				Player2.AddDeckCard(p);
				FromCard(Player2, p, null, Player2.DeckZone);
			});
            DeckbuildingRules.Bind(Player1, gameConfig.Player1Sideboards, gameConfig.FormatType);
            DeckbuildingRules.Bind(Player2, gameConfig.Player2Sideboards, gameConfig.FormatType);
			if (gameConfig.DrawWithRandom)
			{
				gameConfig.Shuffle = false;
				_players[0].DeckZone.DrawWithRandom = true;
				_players[1].DeckZone.DrawWithRandom = true;
			}
		}

		/// <summary> A copy constructor. </summary>
		private Game(Game game, bool logging, bool resetRandomSeed, bool history, long? derivedSeed = null, bool suppressPowerHistory = false, bool lazyDormant = false, bool fastPath = false) : base(null, game)
		{
            game.Resolution.RequireQuiescent();
			Game = this;
			BindRuleTags();
			_ruleFlags = game.RuleFlags;
			_ruleFlagsReady = true;
			_cloningRuleCards = true;

			if (logging)
			{
				_logging = true;
				Logs = new Queue<LogEntry>();	// Logs are not cloned.
			}

			if (history || game.History)
			{
				PowerHistory = suppressPowerHistory ? Kettle.PowerHistory.Suppressed : new PowerHistory(history, game.PowerHistory);
				if (history && !suppressPowerHistory)
				{
					EntityChoicesMap = new Dictionary<int, PowerEntityChoices>();
					AllOptionsMap = new Dictionary<int, PowerAllOptions>();
				}
			}

			Auras = new List<IAura>(game.Auras.Count);
			Triggers = new List<Trigger>(game.Triggers.Count);
			OneTurnEffects = new List<(int entityId, IEffect effect)>(game.OneTurnEffects);
            CostState = game.CostState.Clone();
			OneTurnEffectEnchantments = new List<Enchantment>(game.OneTurnEffectEnchantments.Count);
			RushMinions.AddRange(game.RushMinions);
			GhostlyCards.AddRange(game.GhostlyCards);
			
			GamesEventManager = GameEventManager.Attach(this);

			OfflinePools = game.OfflinePools;
			EnableCorpses = game.EnableCorpses;
			// History also controls entity/tag materialization; only suppress the output.
			var config = game._gameConfig;
			if (config.Logging != logging || config.History != game.History || config.EnableCorpses != EnableCorpses)
			{
				config = config.Clone();
				config.EnableCorpses = EnableCorpses;
				config.Logging = logging;
				config.History = game.History;
			}
			_gameConfig = config;

			CloneIndex = game.CloneIndex;
			NextCloneIndex = game.NextCloneIndex;
			_nextDecisionId = game._nextDecisionId;
			_optionsDecisionId = game._optionsDecisionId;
            SpellCompletion = game.SpellCompletion?.Clone();
            RewindDisabled = derivedSeed.HasValue || game.RewindDisabled;
            Rewind = RewindDisabled ? null : game.Rewind?.Clone();
            ClearWeapons = game.ClearWeapons == null ? null : new List<int>(game.ClearWeapons);

			Seed = derivedSeed ?? game.Seed;
			Random = derivedSeed.HasValue ? new Util.DeepCloneableRandom(derivedSeed.Value) :
				resetRandomSeed ? new Util.DeepCloneableRandom() : game.Random.Clone();

			FastSimulation = fastPath && !history && suppressPowerHistory && lazyDormant;
			HistoryFacts = game.HistoryFacts.Fork();
			// Suspended simulation recipes and choices refer to actors by ID.
			CloningLazyDormant = lazyDormant &&
				(suppressPowerHistory || game.Player1.Choice == null && game.Player2.Choice == null &&
					!game.Resolution.HasSuspendedEffect && game.SpellCompletion == null) && !game.HasPendingDeaths &&
				game.SummonedMinions.Count == 0 && game._rebornMinions.Count == 0 &&
				!game.HasStaleSetasideSlots(game.Player1) && !game.HasStaleSetasideSlots(game.Player2);
			IdEntityDic = new EntityList(CloningLazyDormant ? 0 : lazyDormant ? game.IdEntityDic.Capacity : game.IdEntityDic.Count);
			if (CloningLazyDormant)
			{
				game._hasLazyChildren = true;
				IdEntityDic.BorrowAll(game.IdEntityDic, this, game._idIndex, FastSimulation);
				foreach (var effect in game.OneTurnEffects)
					(_eagerEntities ??= new HashSet<int>()).Add(effect.entityId);
			}
			Player1 = game.Player1.Clone(this);
			Player2 = game.Player2.Clone(this);
			if (game._currentPlayer != null)
				CurrentPlayer = game.CurrentPlayer.Id == 2 ? _players[0] : _players[1];

			// Removed enchantments and other detached entities still belong to the registry.
			var sourceEntities = game.IdEntityDic;
			if (CloningLazyDormant)
			{
				sourceEntities.GetCloneCandidates(out ulong low, out ulong high);
				for (; low != 0; low &= low - 1) CloneDetached(sourceEntities, FirstSetBit(low));
				for (; high != 0; high &= high - 1) CloneDetached(sourceEntities, 64 + FirstSetBit(high));
				for (int id = 128, n = sourceEntities.Capacity; id < n; id++) CloneDetached(sourceEntities, id);
			}
			else
			{
				for (int id = 0, n = sourceEntities.Capacity; id < n; id++) CloneDetached(sourceEntities, id);
			}

			// IsOneTurnActive survives removal; snapshot the actual pending list, including its order.
			OneTurnEffectEnchantments.Clear();
			foreach (Enchantment enchantment in game.OneTurnEffectEnchantments)
				OneTurnEffectEnchantments.Add((Enchantment)IdEntityDic[enchantment.Id]);

            if (Generic.HasDecisionPlay(game.Player1) || Generic.HasDecisionPlay(game.Player2) || game.SpellCompletion != null)
            {
                foreach (var minion in game.DeadMinions) DeadMinions.Add((Minion)IdEntityDic[minion.Id]);
                foreach (var minion in game.SummonedMinions) SummonedMinions.Add((Minion)IdEntityDic[minion.Id]);
            }

			foreach (BoardObject location in game.DeadBoardObjects)
                DeadBoardObjects.Add((BoardObject)IdEntityDic[location.Id]);
			CycleBudgetExhausted = game.CycleBudgetExhausted;

			// Preserve registry order when restoring enchantment triggers.
			if (CloningLazyDormant)
			{
				if (_cloneReferenceIds is { } references)
				{
					references.Sort();
					foreach (int id in references) ResolveCloneReferences(sourceEntities, id);
					_cloneReferenceIds = null;
					if (references.Capacity <= 128)
					{
						references.Clear();
						_cloneReferenceScratch = references;
					}
				}
			}
			else
				for (int id = 0, n = IdEntityDic.Capacity; id < n; id++) ResolveCloneReferences(sourceEntities, id);

			// Clone auras lastly
			foreach (IAura aura in game.Auras)
			{
				aura.Clone(IdEntityDic[aura.Owner.Id]);
			}

			RestoreCloneSubscriptions(game);
			Resolution = game.Resolution.CloneBoundary();
            if (derivedSeed.HasValue && game.Rewind?.Stage == RewindStage.Offered)
                ControllerById(game.Rewind.ControllerId).Choice = null;

			TaskQueue = new TaskQueue(this, lazy: suppressPowerHistory);

			SetIndexer(game._idIndex, game._oopIndex);
			_cloningRuleCards = false;
			CloningLazyDormant = false;
			_eagerEntities = null;
			_mutationStamp = game._mutationStamp;
			_lastDisplayStamp = derivedSeed.HasValue ? 0 : game._lastDisplayStamp;
			_lastDisplayHistoryCount = game._lastDisplayHistoryCount;
		}

		private static int FirstSetBit(ulong bits)
		{
#if NET10_0_OR_GREATER
			return System.Numerics.BitOperations.TrailingZeroCount(bits);
#else
			int index = 0;
			while ((bits & 1) == 0) { index++; bits >>= 1; }
			return index;
#endif
		}

		private void CloneDetached(EntityList source, int id)
		{
			var entity = source.RawAt(id);
			if (entity == null || IdEntityDic.LocalAt(id) != null) return;
			if (CloningLazyDormant)
			{
				if (entity is HeroPower power && CanBorrowHeroPower(power) &&
					ControllerById(entity.Controller.Id).Hero.ReadHeroPower()?.Id == id) return;
				var type = entity.Zone?.Type ?? Enums.Zone.INVALID;
				if ((type is Enums.Zone.INVALID or Enums.Zone.DECK or Enums.Zone.HAND or Enums.Zone.GRAVEYARD or Enums.Zone.SETASIDE)
					&& CanBorrowDormant(entity, type)) return;
			}
			entity.Clone(ControllerById(entity.Controller.Id));
		}

		private void ResolveCloneReferences(EntityList source, int id)
		{
			var entity = IdEntityDic.LocalAt(id);
			if (entity == null) return;
			if (entity is Enchantment enchantment) enchantment.ResolveCloneReferences((Enchantment)source.At(id));
			var branches = entity.ChooseOnePlayables;
			if (branches == null) return;
			for (int i = 0; i < branches.Length; i++) branches[i] = IdEntityDic[branches[i].Id];
		}

		[NonSerialized] internal bool _hasLazyChildren;
		[field: NonSerialized] internal bool FastSimulation { get; private set; }
		[field: NonSerialized] internal bool CloningLazyDormant { get; private set; }
		[NonSerialized] private HashSet<int> _eagerEntities;
		[NonSerialized] private List<int> _cloneReferenceIds;
		[ThreadStatic] private static List<int> _cloneReferenceScratch;
		internal void NoteCloneReference(int id)
		{
			if (!CloningLazyDormant) return;
			if (_cloneReferenceIds == null)
			{
				_cloneReferenceIds = _cloneReferenceScratch ?? new List<int>(4);
				_cloneReferenceScratch = null;
			}
			_cloneReferenceIds.Add(id);
		}
		internal bool HasEagerCloneEntities => _eagerEntities != null;

		private bool HasStaleSetasideSlots(Controller player)
		{
			// A promoted offer can leave a stale slot even when the registry
			// still points to the same actor in its new zone.
			var zone = player.SetasideZone;
			for (int i = 0; i < zone.Count; i++)
			{
				var entity = zone.ReadSlot(i);
				if (entity.Zone?.Type != Enums.Zone.SETASIDE || !ReferenceEquals(IdEntityDic.RawAt(entity.Id), entity)) return true;
			}
			return false;
		}

		internal bool CanBorrowDormant(IPlayable entity, Enums.Zone zone) =>
			entity is not Enchantment && (zone != Enums.Zone.HAND || entity.AuraEffects == null) &&
			(zone == Enums.Zone.INVALID ? entity.Zone == null :
				entity.Zone is Zone<IPlayable> storage && storage.Type == zone &&
				ReferenceEquals(storage.Controller, entity.Controller)) &&
			entity.ActivatedTrigger == null && entity.OngoingEffect == null &&
			(entity.AppliedEnchantments?.Count ?? 0) == 0 && entity.ChooseOnePlayables == null &&
			(entity is not Character character ||
				character.Game.FastSimulation && !character.Game.HasCharacterRegistrationHistory() ||
				!character.Events.HasRegistrationHistory) &&
			_eagerEntities?.Contains(entity.Id) != true;

		internal bool CanBorrowHeroPower(HeroPower power) =>
			!EmitPowerHistory && power.Zone == null && !power.IsPassiveHeroPower && power.AuraEffects == null &&
			power._costOverlay == null && CanBorrowDormant(power, Enums.Zone.INVALID);

		internal IPlayable MaterializeLazyEntity(IPlayable original)
		{
			var controller = ControllerById(original.Controller.Id);
			var copy = original.Clone(controller);
			if (original is HeroPower && controller.Hero.ReadHeroPower()?.Id == original.Id)
				controller.Hero.SetHeroPowerOnClone((HeroPower)copy);
			Zone<IPlayable> zone = original.Zone?.Type switch
			{
				Enums.Zone.DECK => controller.DeckZone,
				Enums.Zone.GRAVEYARD => controller.GraveyardZone,
				Enums.Zone.SETASIDE => controller.SetasideZone,
				Enums.Zone.HAND => controller.HandZone,
				_ => null
			};
			if (zone != null)
			{
				int index = zone.InstallLazySlot(original, copy);
				((Entity)copy).SetZoneOnClone(zone);
				if (zone.Type == Enums.Zone.HAND && copy.ZonePosition != index) copy.ZonePosition = index;
			}
			return copy;
		}

		internal void MaterializeLazyState()
		{
			IdEntityDic.Materialize();
			if (FastSimulation)
				foreach (var entity in IdEntityDic.Entries)
					if (entity is Character character) _ = character.Events;
			Player1.DeckZone.NormalizeSnapshotSlots();
			Player2.DeckZone.NormalizeSnapshotSlots();
		}

		internal void RequireMutableSimulation()
		{
			if (_hasLazyChildren) throw new InvalidOperationException("A game with lazy children cannot process actions.");
		}

		// Zero is reserved for snapshots, which restore fields without running constructors.
		[NonSerialized] private byte _characterSubscriptions = 1;
		internal void NoteCharacterSubscriptions() => _characterSubscriptions = 2;
		private bool HasCharacterRegistrationHistory()
		{
			if (_characterSubscriptions == 0)
			{
				_characterSubscriptions = 1;
				foreach (var entity in IdEntityDic.Entries)
					if (entity is Character character && character.Events.HasRegistrationHistory)
					{
						_characterSubscriptions = 2;
						break;
					}
			}
			return _characterSubscriptions == 2;
		}

		[ThreadStatic] private static Dictionary<object, object> _cloneSubscriptionScratch;

		private void RestoreCloneSubscriptions(Game source)
		{
			bool characters = source.HasCharacterRegistrationHistory();
			if (!characters && !source.TriggerManager.Events.HasAnySubscriptions && source.Triggers.Count == 0)
			{
				if (source.TriggerManager.Events.HasRegistrationHistory)
					TriggerManager.RestoreCloneSubscriptions(source.TriggerManager, null, this);
				return;
			}
			var copies = _cloneSubscriptionScratch ?? new Dictionary<object, object>();
			_cloneSubscriptionScratch = null;
			try
			{
				RestoreCloneSubscriptionMap(source, characters, copies);
			}
			finally
			{
				if (copies.Count <= 256)
				{
					copies.Clear();
					_cloneSubscriptionScratch = copies;
				}
			}
		}

		private void RestoreCloneSubscriptionMap(Game source, bool characters, Dictionary<object, object> copies)
		{
			void Map(object original, object copy)
			{
				if (original == null || copy == null) return;
				copies[original] = copy;
				if (original is MultiTrigger triggers && copy is MultiTrigger clonedTriggers)
					for (int i = 0; i < triggers.Count; i++) Map(triggers[i], clonedTriggers[i]);
				if (original is MultiAura auras && copy is MultiAura clonedAuras)
					for (int i = 0; i < auras.Count; i++) Map(auras[i], clonedAuras[i]);
			}
			var entities = source.IdEntityDic;
			for (int id = 0, n = entities.Capacity; id < n; id++)
				if (entities.RawAt(id)?.ActivatedTrigger is Trigger trigger)
					Map(trigger, IdEntityDic.At(id).ActivatedTrigger);
			for (int i = 0; i < source.Auras.Count; i++) Map(source.Auras[i], Auras[i]);
			// Ancillary triggers are registered independently of ActivatedTrigger.
			foreach (Trigger trigger in source.Triggers)
				if (!copies.ContainsKey(trigger)) Map(trigger, trigger.Clone(this));
			TriggerManager.RestoreCloneSubscriptions(source.TriggerManager, copies, this);
			if (characters)
			{
				NoteCharacterSubscriptions();
			for (int id = 0, n = entities.Capacity; id < n; id++)
				if (entities.RawAt(id) is Character character &&
					(character.Events.HasRegistrationHistory || IdEntityDic.LocalAt(id) is Character clone && clone.Events.HasRegistrationHistory))
					((Character)IdEntityDic.At(id)).RestoreCloneSubscriptions(character, copies);
			}
			Triggers.Clear();
			foreach (Trigger trigger in source.Triggers)
				if (copies.TryGetValue(trigger, out object copy)) Triggers.Add((Trigger)copy);
		}

		/// <summary>Method which is called when an entity wants to notify that one of it's tags changed value.</summary>
		/// <param name="entity">The entity which has changed.</param>
		/// <param name="t">The game tag which value changed.</param>
		/// <param name="oldValue">The old value.</param>
		/// <param name="newValue">The new value.</param>
		protected internal virtual void OnEntityChanged(Entity entity, GameTag t, int oldValue, int newValue)
		{
			EntityChangedEvent?.Invoke(entity, t, oldValue, newValue);
		}

		/// <summary>Call this method to invode the <see cref="RandomHappenedEvent"/>.</summary>
		/// <param name="isHappened">TODO</param>
		protected internal virtual void OnRandomHappened(bool isHappened)
		{
			RandomHappenedEvent?.Invoke(this, isHappened);
		}

		/// <summary>
		/// Gets the controller for the provided entityID.
		/// </summary>
		/// <param name="entityID">The entityID.</param>
		/// <returns></returns>
		public Controller ControllerById(int entityID)
		{
			//return _players.First(p => p.Id == entityID);
			return entityID == 2 ? _players[0] : _players[1];
		}

		/// <summary>Process the specified task.
		/// The game will execute the desired task and all effects coupled either
		/// directly or indirectly in synchronous manner.
		/// 
		/// Call <see cref="Controller.Options(Boolean)"/> on the <see cref="CurrentPlayer"/> 
		/// instance for tasks which are accepted as arguments.
		/// After this method returns, check <see cref="Controller.Options(Boolean)"/>
		/// again until only <see cref="EndTurnTask"/> remains, which will
		/// start the turn of <see cref="CurrentOpponent"/>. 
		/// </summary>
		/// <param name="gameTask">The game task to execute.</param>
		internal long OptionsDecisionId => _optionsDecisionId;

        internal bool ResolvingPlayerAction => _snapshotOperationDepth != 0;
        [NonSerialized] private bool _interruptedAction;

        public bool Process(PlayerTask gameTask)
        {
            if (AutonomousTurnRules.IsActive(this) && !(gameTask is ConcedeTask)) return false;
            bool result = Process(gameTask, preserveHistory: false);
            if (result) AutonomousTurnRules.Run(this);
            return result;
        }

        internal bool ProcessAutonomous(PlayerTask task) => Process(task, preserveHistory: true);

        private bool Process(PlayerTask gameTask, bool preserveHistory)
        {
            RequireMutableSimulation();
            if (gameTask is ConcedeTask) Resolution.RequireQuiescent();
            if (Rewind?.Stage == RewindStage.Offered && !(gameTask is ConcedeTask))
            {
                bool answered = gameTask is ChooseTask choose && RewindRules.Answer(this, choose);
                if (answered) SettleTerminalState();
                return answered;
            }
            if (gameTask is ActivateOldGodTask godActivation &&
                (godActivation.Game != this || godActivation.DecisionId != _optionsDecisionId ||
                 !(godActivation.Source is Minion god) || !OldGodRules.CanActivate(godActivation.Controller, god))) return false;
            if (gameTask is ActivateLocationTask activation &&
                (activation.Game != this || activation.DecisionId != _optionsDecisionId ||
                 !LocationRules.CanActivate(activation.Controller, activation.Source, activation.ActionTarget))) return false;
			if (Resolution.HasSuspendedEffect && !(gameTask is ConcedeTask)) return false;
            if (SpellCompletion != null && !(gameTask is ChooseTask) && !(gameTask is ConcedeTask)) return false;
            // Rewind can settle summons left pending (after a choice) before its snapshot; keep that history with this action.
            bool prepareRewind = RewindRules.WouldBegin(this, gameTask) && !IsSnapshotBoundary;
            if (prepareRewind && !RewindRules.IsLegalTask(this, gameTask)) return false;
            bool preparedHistory = !preserveHistory && prepareRewind;
            if (preparedHistory) PowerHistory?.ClearLast();
            bool beganRewind = RewindRules.TryBegin(this, gameTask, out bool settled);
            if (settled && (State != State.RUNNING || Player1.Choice != null || Player2.Choice != null ||
                Resolution.HasSuspendedEffect || SpellCompletion != null || !RewindRules.IsLegalTask(this, gameTask)))
            {
                _optionsDecisionId = NextDecisionId;
                SettleTerminalState();
                RefreshHistoryDisplays();
                return true;
            }
            bool result;
			_snapshotOperationDepth++;
			try
			{
                result = ProcessCore(gameTask, preserveHistory || preparedHistory);
                if (result)
                {
                    if (TaskQueue.IsQuiescent) _interruptedAction = false;
                    RefreshHistoryDisplays();
                }
                else if (beganRewind) Rewind = null;
			}
            catch { _interruptedAction = true; throw; }
			finally { _snapshotOperationDepth--; }
            if (_snapshotOperationDepth == 0)
            {
                DrawReplacementRules.DeliverBacklog(Player1);
                DrawReplacementRules.DeliverBacklog(Player2);
                RewindRules.TrySettle(this);
            }
            return result;
		}

		private bool ProcessCore(PlayerTask gameTask, bool preserveHistory)
		{
			_optionsDecisionId = NextDecisionId;
			//// start with no splits ...
			//Splits = new List<Game>();

			Log(LogLevel.INFO, BlockType.PLAY, "Game", !Logging ? "" : gameTask.FullPrint());

			// clear last power history
			if (!preserveHistory) PowerHistory?.ClearLast();

			// make sure that we only use task for this game ...
			if (gameTask.Game != this)
			{
				gameTask.Game = this;
				gameTask.Controller = ControllerById(gameTask.Controller.Id);
				if (gameTask.HasSource)
					gameTask.Source = IdEntityDic[gameTask.Source.Id];
				if (gameTask.HasTarget)
					gameTask.ActionTarget = IdEntityDic[gameTask.ActionTarget.Id];
			}
			using var historyAction = Facts.BeginPlayerAction(gameTask, !preserveHistory);
			bool result;
			try { result = gameTask.Process(); historyAction.Finish(result); }
			catch { historyAction.Abort(); throw; }
            Actions.AutoPlayRules.CompleteTurn(this);

            CheckDeadHeroes();
            SettleTerminalState();
            // A failed action can leave its queue stranded. A human concession still has a real terminal outcome;
            // keep the queue untouched and record only that outcome, with no further action or achievement execution.
            if (_interruptedAction && gameTask is ConcedeTask && gameTask.Controller == Player1 && State == State.COMPLETE
                && Resolution.IsQuiescent && !TaskQueue.IsQuiescent)
                Facts.Terminal();

			// add power and buff tag changes
			//if (false)
			//{
			//	OldEnchants.ForEach(p =>
			//		p.Effects.Keys.ToList().ForEach(t =>
			//			IdEntityDic.Values.ToList().ForEach(o =>
			//				PowerHistory.Add(PowerHistoryBuilder.TagChange(o.Id, t, o[t])))));

			//	foreach (Controller controller in _players)
			//	{
			//		controller.Hero.OldEnchants.ForEach(p =>
			//			p.Effects.Keys.ToList().ForEach(t =>
			//				PowerHistory.Add(PowerHistoryBuilder.TagChange(Game.CurrentPlayer.Hero.Id, t, Game.CurrentPlayer.Hero[t]))));

			//		//CurrentPlayer.Hero.Weapon?.Enchants.ForEach(p => p.IsEnabled());
			//		//CurrentPlayer.Hero.Weapon?.Triggers.ForEach(p => p.IsEnabled());
			//		//CurrentOpponent.Hero.Weapon?.Enchants.ForEach(p => p.IsEnabled());
			//		//CurrentOpponent.Hero.Weapon?.Triggers.ForEach(p => p.IsEnabled());

			//		controller.ControlledZones.Where(z => z != null).ToList().ForEach(z =>
			//			z.Enchants.ForEach(p =>
			//				p.Effects.Keys.ToList().ForEach(t =>
			//					z.GetAll.ForEach(o =>
			//						PowerHistory.Add(PowerHistoryBuilder.TagChange(o.Id, t, o[t]))))));

			//	}

			//	Characters.ForEach(c =>
			//		c.OldEnchants.ForEach(p =>
			//			p.Effects.Keys.ToList().ForEach(t =>
			//				PowerHistory.Add(PowerHistoryBuilder.TagChange(c.Id, t, c[t])))));
			//}

			//if (Splitting)
			//{
			//	List<SplitNode> finalSplits = SplitNode.GetSolutions(this, 10, 10000);
			//	Dump("Split", $"found {finalSplits.Count} final splits of {finalSplits.Sum(p => p.SameState)}!");
			//	finalSplits.GroupBy(p => p.SameState)
			//		.Select(i => new { Word = i.Key, Count = i.Count() })
			//		.ToList().ForEach(p => Dump("Split", $" {p.Count},  with {p.Word} same states"));
			//	Dump("Split", $"Finalsplits ordered by probability:");
			//	finalSplits.OrderByDescending(p => p.Probability).ToList()
			//		.ForEach(p => Dump("Split", $"{finalSplits.IndexOf(p)}. {p.Probability.ToString("0.00%")} "));
			//	FinalSplits = finalSplits;
			//}

			return result;
		}

        private void SettleTerminalState()
        {
            if (State != State.COMPLETE) return;
            // Presentation must end even when an interrupted action leaves the task queue stranded.
            foreach (var player in _players)
                // Hero tag 4717 keeps the persistent deck-portal visual of Godfrey the Betrayer running in the
                // client. Clear it on both heroes when the match ends so the portal does not outlive the game.
                if (player.Hero[(GameTag)4717] != 0) player.Hero[(GameTag)4717] = 0;
            // FinalGameOver can run inside spell text or a death phase; settle after those scopes unwind.
            if (!Resolution.IsQuiescent || !TaskQueue.IsQuiescent) return;
            var spell = SpellCompletion == null ? null : (Spell)IdEntityDic[SpellCompletion.SourceId];
            if (spell != null)
            {
                Actions.Generic.CloseDecisionSpellPower(this);
                if (EmitPowerHistory) PowerHistory.Add(PowerHistoryBuilder.BlockEnd());
            }
            if (Resolution.HasSuspendedEffect) Resolution.CancelSuspendedEffect(this);
            SpellCompletion = null;
            Player1.Choice = null; Player2.Choice = null;
            CurrentEventData = null;
            // Abandon choices, not damage/deaths already committed by the resolving text.
            if (spell != null || DeadMinions.Count != 0 || DeadBoardObjects.Count != 0 || ClearWeapons != null || SummonedMinions.Count != 0)
                DeathProcessingAndAuraUpdate();
            if (Resolution.HasSuspendedEffect) Resolution.CancelSuspendedEffect(this);
            Actions.Generic.CancelDecisionPlay(Player1); Actions.Generic.CancelDecisionPlay(Player2);
            Player1.Choice = null; Player2.Choice = null;
            CurrentEventData = null;
            Rewind = null;
            if (spell != null && !spell.IsSecret && !spell.IsQuest && spell.Zone != spell.Controller.GraveyardZone)
                spell.Controller.GraveyardZone.Add(spell);
            Facts.Terminal();
        }

        internal void CheckDeadHeroes()
        {
            Actions.CorpseRules.ResurrectHeroes(this);
			// check dead heroes here again (TODO)
			if (State != State.COMPLETE)
			{
				if (Player1.Hero.ToBeDestroyed)
				{
					if (Player2.Hero.ToBeDestroyed)
					{
						Player1.PlayState = PlayState.TIED;
						Player2.PlayState = PlayState.TIED;
					}
					else
						Player1.PlayState = PlayState.LOSING;

					NextStep = Step.FINAL_WRAPUP;
				}
				else if (Player2.Hero.ToBeDestroyed)
				{
					Player2.PlayState = PlayState.LOSING;

					NextStep = Step.FINAL_WRAPUP;
				}
			}
        }

		#region STATE_MACHINE

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING.
		/// First player is determined here.
		/// For true <paramref name="stopBeforeShuffling"/> the order of cards in decks
		/// and the first hands of both players are determined too.
		/// </summary>
		/// <param name="stopBeforeShuffling">true if you want to start shuffling
		/// and drawing cards later.</param>
		public void StartGame(bool stopBeforeShuffling = false)
		{
			if (OfflinePools == null)
			{
				OfflinePools = _gameConfig.ReplayPools ?? OfflinePoolManifest.Installed;
				// Filling consumes RNG; pin first, preserving player 1/player 2/start draw order.
				if (_gameConfig.FillDecks)
				{
					Player1.DeckZone.Fill(_gameConfig.FillDecksPredictably ? GameConfig.UnPredictableCardIDs : null);
					Player2.DeckZone.Fill(_gameConfig.FillDecksPredictably ? GameConfig.UnPredictableCardIDs : null);
				}
			}
			Log(LogLevel.INFO, BlockType.PLAY, "Game", !Logging ? "" : "Starting new game now!");

			// set gamestats
			State = State.RUNNING;
			_players.ToList().ForEach(p => p.PlayState = PlayState.PLAYING);

			// starting mulligan draw block
			PowerHistoryBlockStart opening = null;
			if (EmitPowerHistory)
				PowerHistory.Add(opening = PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, Id, "", -1, 0, effectIndex: -1));

			// getting first player
			FirstPlayer = _gameConfig.StartPlayer < 0
				? _players[Random.Next(0, 2)]
				: _players[_gameConfig.StartPlayer - 1];
			FirstPlayer = CardSets.Client.Sets.AyaLotusKingpin.FirstPlayer(this, FirstPlayer);
			CurrentPlayer = FirstPlayer;

			Log(LogLevel.INFO, BlockType.PLAY, "Game", !Logging ? "" : $"Starting Player is {CurrentPlayer.Name}.");

			// first turn
			Turn = 1;

			HistoryFacts.FreezeInitial(this);
            Actions.PayloadRules.CaptureTracking(this);
            // PowerHistory is null when History is off; opening is set only when it is on.
            int preparedFull = opening != null ? PowerHistory.Full.Count : 0, preparedLast = opening != null ? PowerHistory.Last.Count : 0;
            CardSets.Client.Sets.AzalinaSoulsever.PrepareDecks(this);
            DeckbuildingRules.Prepare(this);
            // Deckbuilding cards (Azalina's copies, Beatrix's sideboard copies) are starting deck cards: the client must create
            // them with the game, before the opening block, or a copy dealt into the opening hand shows face up at the deck.
            if (opening != null) PowerHistory.HoistOpeningDeckEntities(opening, preparedFull, preparedLast);

			// Capture restrictions before any opening card leaves its deck.
			StartOfGameRules.Capture(this);
			TriggerManager.OnGameStartTrigger();

			if (stopBeforeShuffling)
				return;

			// set next step
			NextStep = Step.BEGIN_FIRST;
		}

        public void BeginLiveSnapshotHistory()
        {
            // Discard the dummy opening. Installing the snapshot populates the ledger's turn-zero preamble.
            HistoryFacts = new HistoryFacts();
            HistoryFacts.FreezeInitial(this);
            Facts.ImportingLiveSnapshot = true;
        }

        public void SyncLiveTurnHistory(bool ownGainedArmorThisTurn = false,
            IReadOnlyList<Minion> opponentLastTurnPlayedMinions = null,
            IReadOnlyList<string> ownLastTurnPlayedCards = null,
            IReadOnlyList<string> opponentLastTurnOtherPlayedCards = null,
            Card earlierOwnOldGod = null)
        {
            Facts.ImportingLiveSnapshot = false;
            if (Turn >= 2 && earlierOwnOldGod != null)
                Facts.LiveCardPlay(earlierOwnOldGod, Math.Max(0, Turn - 3), CurrentPlayer);
            if (Turn >= 3)
            {
                int ownPrevTurn = Turn - 2;
                Facts.TurnStarted(ownPrevTurn, CurrentPlayer);
                CurrentPlayer.NumElementalsPlayedLastTurn = 0;
                foreach (var card in ImplementedCards(ownLastTurnPlayedCards))
                {
                    Facts.LiveCardPlay(card, ownPrevTurn, CurrentPlayer);
                    if (card.IsRace(Race.ELEMENTAL))
                        CurrentPlayer.NumElementalsPlayedLastTurn++;
                }
            }
            if (Turn >= 2)
            {
                int oppPrevTurn = Turn - 1;
                var opponent = CurrentPlayer.Opponent;
                Facts.TurnStarted(oppPrevTurn, opponent);
                if (opponentLastTurnPlayedMinions != null)
                    foreach (var minion in opponentLastTurnPlayedMinions)
                        Facts.LiveBoardPlay(minion, oppPrevTurn, opponent);
                foreach (var card in ImplementedCards(opponentLastTurnOtherPlayedCards))
                    Facts.LiveCardPlay(card, oppPrevTurn, opponent);
            }
            Facts.TurnStarted();
            if (ownGainedArmorThisTurn) Facts.ArmorGained(CurrentPlayer.Hero, 1);

            static IEnumerable<Card> ImplementedCards(IReadOnlyList<string> ids)
            {
                if (ids == null) yield break;
                foreach (var id in ids)
                {
                    if (string.IsNullOrWhiteSpace(id)) continue;
                    Card card;
                    try { card = Cards.FromId(id); }
                    catch (KeyNotFoundException) { continue; }
                    catch (ArgumentException) { continue; }
                    if (card?.Implemented == true) yield return card;
                }
            }
        }

        public void SyncLivePlayedRafaams(Controller controller, IReadOnlyList<string> cardIds)
        {
            if (cardIds == null || cardIds.Count == 0) return;
            var bundle = FabledRules.Bundle("TIME_005");
            var missing = new HashSet<string>(cardIds.Where(id => bundle.Contains(id)), StringComparer.Ordinal);
            if (missing.Count == 0) return;
            foreach (var play in HistoryFacts.Query.Plays())
                if (play.ControllerId == controller.Id && play.DefinitionKnown)
                    missing.Remove(play.Definition.ReadDefinition().Id);

            // Progress has no timestamp; keep inferred plays outside the two-turn frequency window.
            foreach (var id in missing)
                Facts.LiveCardPlay(Cards.FromId(id), Math.Max(0, Turn - 3), controller);
        }

        public void SyncLiveHandCost(IPlayable entity, int liveCost)
        {
            int diff = liveCost - entity.Cost;
            if (diff < 0) Enchants.Effects.ReduceCost(-diff).ApplyTo(entity);
            else if (diff > 0) Enchants.Effects.AddCost(diff).ApplyTo(entity);
        }

        public void SyncLiveMinionReadiness(Minion minion, bool exhausted, int numTurnsInPlay, int attacksThisTurn)
        {
            minion.NumAttacksThisTurn = Math.Max(0, attacksThisTurn);
            bool playedThisTurn = numTurnsInPlay <= 1;
            if (playedThisTurn)
            {
                minion.BoardEntryTurn = Turn;
                if (minion.IsRush && !minion.HasCharge && !exhausted)
                {
                    minion.AttackableByRush = true;
                    RushMinions.Add(minion.Id);
                }
                else
                {
                    minion.AttackableByRush = false;
                    RushMinions.Remove(minion.Id);
                }
            }
            else
            {
                minion.BoardEntryTurn = Math.Max(0, Turn - 1);
                minion.AttackableByRush = false;
                RushMinions.Remove(minion.Id);
            }
            bool summoningSick = numTurnsInPlay <= 0 && !minion.IsRush && !minion.HasCharge;
            minion.IsExhausted = exhausted || summoningSick;
        }

        public void SyncLiveSeteshCountdown(int turnsLeft)
        {
            if (turnsLeft <= 0) return;
            Card enchCard;
            try { enchCard = Cards.FromId("BE_557e2"); }
            catch (KeyNotFoundException) { return; }
            catch (ArgumentException) { return; }
            if (enchCard != null && enchCard.Implemented)
                SabberStoneCore.Actions.Generic.AddEnchantmentBlock(this, enchCard, Player1.Hero, Player1, turnsLeft);
        }

        public void SyncLiveGlobalProgress(Controller controller, int heraldProgress, int heraldProfile,
            int imbueLevel, int corpsesSpent, int heroPortal, int spellsPlayed, IReadOnlyList<int> spellSchools,
            int drSummons, IReadOnlyList<string> deadMinions)
        {
            if (heraldProgress > 0) controller[HeraldRules.Progress] = Math.Min(heraldProgress, 32);
            if (heraldProfile > 0) controller[HeraldRules.Profile] = heraldProfile;
            if (imbueLevel > 0) controller[GameTag.IMBUE] = Math.Min(imbueLevel, 32);
            if (corpsesSpent > 0) controller[GameTag.CORPSES_SPENT_THIS_GAME] = Math.Min(corpsesSpent, 512);
            if (heroPortal != 0 && controller.Hero != null) controller.Hero[(GameTag)4717] = heroPortal;
            if (drSummons > 0) controller[(GameTag)32702] = Math.Min(drSummons, 128);

            // These totals carry no spell identity or within-turn timing.
            int turn = Math.Max(0, Turn - 1);
            int seen = 0, recorded = 0;
            if (spellSchools != null)
                foreach (int school in spellSchools)
                {
                    if (school < 1 || school > 7 || (seen & (1 << school)) != 0) continue;
                    seen |= 1 << school;
                    RecordSpell(school);
                    recorded++;
                }
            for (int total = Math.Min(spellsPlayed, 64); recorded < total; recorded++)
                RecordSpell(0);
            SyncLiveDeadMinions(controller, deadMinions);

            void RecordSpell(int school) =>
                HistoryFacts.Append(new SpellCastFact(HistoryFacts.Sequence, turn, controller.Id, school));
        }

        public void SyncLiveOwnDeadMinions(IReadOnlyList<string> cardIds) => SyncLiveDeadMinions(Player1, cardIds);

        private void SyncLiveDeadMinions(Controller controller, IReadOnlyList<string> cardIds)
        {
            if (cardIds == null || cardIds.Count == 0) return;
            foreach (var cid in cardIds)
            {
                if (string.IsNullOrEmpty(cid)) continue;
                Card card;
                try { card = Cards.FromId(cid); }
                catch (KeyNotFoundException) { continue; }
                catch (ArgumentException) { continue; }
                if (card == null || !card.Implemented || card.Type != CardType.MINION) continue;
                var ent = Entity.FromCard(controller, card,
                    new Dictionary<GameTag, int> { [GameTag.ZONE] = (int)Enums.Zone.GRAVEYARD },
                    controller.GraveyardZone);
                if (ent is Minion minion)
                    Facts.LiveMinionDeath(minion);
            }
        }

        public void SyncLiveHandManaSpent(IReadOnlyList<(IPlayable Entity, int ManaSpent)> items)
        {
            if (items == null || items.Count == 0) return;
            var ordered = items.OrderByDescending(item => item.ManaSpent).ToArray();
            for (int i = 0; i < ordered.Length; i++)
            {
                var (entity, manaSpent) = ordered[i];
                if (entity == null || entity.Controller == null) continue;
                var latestResidence = HistoryFacts.Query.LatestResidence(entity.Id, Enums.Zone.HAND);
                if (latestResidence?.Entered == true)
                    Facts.Residence(entity, Enums.Zone.HAND, entered: false);
                Facts.Residence(entity, Enums.Zone.HAND, entered: true);
                int nextSpent = i + 1 < ordered.Length ? ordered[i + 1].ManaSpent : 0;
                int delta = manaSpent - nextSpent;
                if (delta > 0)
                    Facts.Paid(entity.Controller, entity, delta, action: HistoryPaymentKind.Other);
            }
        }

        public void SyncLiveOldGodState(Minion minion, IReadOnlyList<string> usedAbilities, int activationsThisTurn)
        {
            if (minion == null) return;
            var catalog = SabberStoneCore.Actions.OldGodRules.Catalog(minion.Card.Id);
            if (catalog.Length == 0) return;
            int mask = 0;
            if (usedAbilities != null)
            {
                foreach (var used in usedAbilities)
                {
                    int idx = Array.IndexOf(catalog, used);
                    if (idx < 0 && minion.Card.Id == "BE_013")
                    {
                        string alias = used == "BE_013t3" ? "BE_013t6" : used == "BE_013t6" ? "BE_013t3" : null;
                        if (alias != null) idx = Array.IndexOf(catalog, alias);
                    }
                    if (idx >= 0) mask |= 1 << idx;
                }
            }
            minion[(GameTag)32700] = mask;
            if (activationsThisTurn >= 1)
            {
                minion[(GameTag)32701] = Turn + 1;
                if (activationsThisTurn >= 2)
                {
                    minion.NumAttacksThisTurn = Math.Max(1, minion.NumAttacksThisTurn);
                    minion.IsExhausted = true;
                }
            }
        }

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = BEGIN_FIRST
		/// </summary>
		public void BeginFirst()
		{
			Log(LogLevel.VERBOSE, BlockType.PLAY, "Game", !Logging ? "" : $"Begin First.");

			// set next step
			NextStep = Step.BEGIN_SHUFFLE;
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = BEGIN_SHUFFLE
		/// </summary>
		public void BeginShuffle()
		{
			Log(LogLevel.VERBOSE, BlockType.PLAY, "Game", !Logging ? "" : $"Begin Shuffle.");

			if (_gameConfig.Shuffle)
			{
				Player1.DeckZone.Shuffle();
				Player2.DeckZone.Shuffle();
			}

			// set next step
			NextStep = Step.BEGIN_DRAW;
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = BEGIN_DRAW
		/// </summary>
		public void BeginDraw()
		{
			Log(LogLevel.VERBOSE, BlockType.PLAY, "Game", !Logging ? "" : $"Begin Draw.");

			//FirstPlayer.NumCardsToDraw = 3;
			//FirstPlayer.Opponent.NumCardsToDraw = 4;

			// Self-removing Start of Game sources are never dealt; with nothing else left the slot stays empty.
			void Deal(Controller p) { if (!StartOfGameRules.OpeningBlocked(p)) Generic.Draw(p, StartOfGameRules.OpeningPick(p)); }

			_players.ToList().ForEach(p =>
			{
				// quest draw if there is
				// Tag 1192 marks a Sidequest; Sidequests are not part of this guaranteed Quest draw.
				IPlayable quest = p.DeckZone.FirstOrDefault(q => q is Spell spell && spell.IsQuest && spell.Card[(GameTag)1192] == 0);
				if (quest != null) Generic.Draw(p, quest); else Deal(p);
				Deal(p);
				Deal(p);

				if (p != FirstPlayer)
				{
					// 4th card for second player
					Deal(p);

					IPlayable coin = FromCard(FirstPlayer.Opponent, Cards.FromId("GAME_005"), new EntityData
					{
						[GameTag.ZONE] = (int)Enums.Zone.HAND,
						[GameTag.CARDTYPE] = (int)CardType.SPELL,
						[GameTag.CREATOR] = FirstPlayer.Opponent.PlayerId
					});
					Generic.AddHandPhase(FirstPlayer.Opponent, coin);
				}

				p.NumTurnsLeft = 1;
			});

			// TIMEOUT is the turn length in seconds; 75 is the default. If both decks hold Nozdormu the Eternal,
			// MainBegin sets it to 15 for both players once Start of Game has resolved.
			Player1.TimeOut = 75;
			Player2.TimeOut = 75;

			// ending mulligan draw block
			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockEnd());

			NextStep = _gameConfig.SkipMulligan ? Step.MAIN_BEGIN : Step.BEGIN_MULLIGAN;
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = BEGIN_MULLIGAN
		/// </summary>
		public void BeginMulligan()
		{
			Log(LogLevel.VERBOSE, BlockType.PLAY, "Game", !Logging ? "" : $"Begin Mulligan.");

            // Opening draws bypass AuraUpdate and Process; refresh before exposing either mulligan.
            RefreshHistoryDisplays();

			// starting mulligan draw block
			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, Id, "", -1, 0, effectIndex: -1));

			Player1.MulliganState = Mulligan.INPUT;
			Player2.MulliganState = Mulligan.INPUT;

			Generic.CreateChoice.Invoke(Player1, this, ChoiceType.MULLIGAN, ChoiceAction.HAND, Player1.HandZone.Select(p => p.Id).ToList());
			Generic.CreateChoice.Invoke(Player2, this, ChoiceType.MULLIGAN, ChoiceAction.HAND, Player2.HandZone.Select(p => p.Id).ToList());

			// ending mulligan draw block
			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockEnd());
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = MAIN_BEGIN
		/// </summary>
		public void MainBegin()
		{
			Log(LogLevel.VERBOSE, BlockType.PLAY, "Game", !Logging ? "" : $"Main Begin.");

			// and a coin
			//Generic.DrawCard(FirstPlayer.Opponent, Cards.FromId("GAME_005"));

			StartOfGameRules.Resolve(this);
			if (Player1[NativeTailRules.NozdormuEnabled] != 0) Player1.TimeOut = 15;
			if (Player2[NativeTailRules.NozdormuEnabled] != 0) Player2.TimeOut = 15;

			ProcessTasks();

            if (Player1.HandZone.Any(card => card.Card.Shatter != null)) ShatterRules.SettleOpening(Player1);
            if (Player2.HandZone.Any(card => card.Card.Shatter != null)) ShatterRules.SettleOpening(Player2);
            TurnQueueRules.CaptureOpening(this);
			NextStep = Step.MAIN_READY;
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = MAIN_READY
		/// </summary>
		public void MainReady()
		{
			Facts.TurnStarted();
            long extraTurnOperation=TurnQueueRules.ConsumeStarted(this);
            if(extraTurnOperation!=0) Facts.ExtraTurnStarted(extraTurnOperation);
			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, CurrentPlayer.Id, "", 1, 0, effectIndex: -1));


			for (int i = 0; i < 2; ++i)
			{
				Controller c = _players[i];

				foreach (var p in c.BoardZone)
				{
                    p[GameTag.NUM_TURNS_IN_PLAY]++;
					p.NumAttacksThisTurn = 0;
                    if (p[GameTag.DORMANT_AWAKENED_THIS_TURN] != 0) p[GameTag.DORMANT_AWAKENED_THIS_TURN] = 0;
				}

				//c.Hero.NumTurnsInPlay++;
				c.Hero.NumAttacksThisTurn = 0;

				c.NumCardsDrawnThisTurn = 0;
				c.NumCardsPlayedThisTurn = 0;
				c.NumMinionsPlayedThisTurn = 0;
				c.NumOptionsPlayedThisTurn = 0;
				c.NumFriendlyMinionsThatDiedThisTurn = 0;
				if (c.AmountHeroHealedThisTurn > 0)
					c.AmountHeroHealedThisTurn = 0;
			}
			

			CurrentPlayer.Hero.IsExhausted = false;
			if (CurrentPlayer.Hero.Weapon != null)
				CurrentPlayer.Hero.Weapon.IsExhausted = false;
			var current = CurrentPlayer;
			var primaryPower = current.Hero.ReadHeroPower();
			if (EmitPowerHistory || primaryPower.Game == this || primaryPower.IsExhausted ||
				primaryPower.NativeTags.TryGetValue(GameTag.EXHAUSTED, out int exhausted) == false || exhausted != 0)
				current.Hero.HeroPower.IsExhausted = false;
			if (current.SecondaryHeroPower is HeroPower secondaryPower && secondaryPower.Id != primaryPower.Id)
				secondaryPower.IsExhausted = false;
			foreach (var minion in CurrentPlayer.BoardZone) minion.IsExhausted = false;
            LocationRules.RefreshAtTurnStart(this);

			// De-activate combo buff
			CurrentPlayer.IsComboActive = false;

			var secrets = CurrentPlayer.SecretZone;
			for (int i = 0; i < secrets.Count; i++) secrets.ReadSlot(i).IsExhausted = true;

			CurrentPlayer.NumMinionsPlayerKilledThisTurn = 0;
			CurrentOpponent.NumMinionsPlayerKilledThisTurn = 0;
			CurrentPlayer.NumFriendlyMinionsThatAttackedThisTurn = 0;
			NumMinionsKilledThisTurn = 0;
			CurrentPlayer.HeroPowerActivationsThisTurn = 0;

			CurrentPlayer.NumElementalsPlayedLastTurn = CurrentPlayer.NumElementalsPlayedThisTurn;
			CurrentPlayer.NumElementalsPlayedThisTurn = 0;

            CardSets.Client.Sets.MugZee.Refresh(CurrentPlayer);
			MainRessources();

			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockEnd());

			// set next step
			NextStep = Step.MAIN_START_TRIGGERS;
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = MAIN_START_TRIGGERS
		/// </summary>
		public void MainStartTriggers()
		{
            if (!Actions.ObjectiveRules.Start(CurrentPlayer)) return;
			Actions.HandTimelineRules.ControllerStart(CurrentPlayer);
			//CurrentPlayer.TurnStart = true;

			//Game.TaskQueue.StartEvent();
			Actions.DormantRules.TickControllerStart(CurrentPlayer);
			foreach (Minion minion in CurrentPlayer.BoardZone.GetSpan())
                if (!Actions.DormantRules.HasState(minion)) minion.TickDormant();
			TriggerManager.OnTurnStartTrigger(CurrentPlayer);
			ProcessTasks();

			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, CurrentPlayer.Id, "", 8, 0, effectIndex: -1));

			DeathProcessingAndAuraUpdate();
			//Game.TaskQueue.EndEvent();
			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockEnd());

			// set next step
			//NextStep = Step.MAIN_RESOURCE;
			NextStep = Step.MAIN_START;
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = MAIN_RESOURCE
		/// </summary>
		public void MainRessources()
		{
			Controller c = CurrentPlayer;

			// adding manacrystal to next player
			Generic.ChangeManaCrystal.Invoke(c, 1, false);

			// clear used mana
			c.UsedMana = 0;

			// remove temp mana
			c.TemporaryMana = 0;

			// overload
			c.OverloadLocked = Math.Min(c.OverloadOwed, Math.Max(0, c.BaseMana));
			c.OverloadOwed = 0;
            TemporaryRules.ControllerStart(c);

			//// set next step
			//NextStep = Step.MAIN_DRAW;
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = MAIN_DRAW
		/// </summary>
		public void MainDraw()
		{
			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, CurrentPlayer.Id, "", 0, 0, effectIndex: -1)); // turn start effect

			//CurrentPlayer.NumCardsToDraw = 1;
			if (!Actions.DrawReplacementRules.TryReplaceNormalDraw(CurrentPlayer))
                using(Facts.TurnStartDraw()) Generic.Draw(CurrentPlayer);

			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockEnd());

			//// set next step
			//NextStep = Step.MAIN_START;
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = MAIN_START
		/// </summary>
		public void MainStart()
		{
			MainDraw();

			Log(LogLevel.INFO, BlockType.PLAY, "Game", !Logging ? "" : $"[T:{Turn}/R:{Turn / 2}] with CurrentPlayer {CurrentPlayer.Name} " +
					 $"[HP:{CurrentPlayer.Hero.Health}/M:{CurrentPlayer.RemainingMana}]");

			DeathProcessingAndAuraUpdate();

			NextStep = Step.MAIN_ACTION;
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = MAIN_END
		/// </summary>
		public void MainEnd()
		{
			Log(LogLevel.INFO, BlockType.PLAY, "Game", !Logging ? "" : $"End turn proccessed by player {CurrentPlayer}");

			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, CurrentPlayer.Id, "", 4, 0, effectIndex: -1));

			//CurrentPlayer.TurnStart = false;

			TaskQueue.StartEvent();
			// Freeze eligibility before ordinary end effects; resolve expiry at the shared boundary below.
            Actions.TemporaryRules.BeginControllerEnd(CurrentPlayer);
			TriggerManager.OnEndTurnTrigger(CurrentPlayer);
			ProcessTasks();
			TaskQueue.EndEvent();
			DeathProcessingAndAuraUpdate();
            Actions.CardStateBoundary.ControllerEnd(CurrentPlayer);
            Actions.AuraSpellRules.ExpireEnd(this);

			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockEnd());

			CurrentPlayer.SnapshotCardsPlayedThisTurn();
			CurrentPlayer.ClearCardsPlayedThisTurn();

			CurrentPlayer.Hero.DamageTakenThisTurn = 0;

			if (RushMinions.Count > 0)
			{
				RushMinions.ForEach(i => IdEntityDic[i][GameTag.ATTACKABLE_BY_RUSH] = 0);
				RushMinions.Clear();
			}

			// set next step
			//NextStep = Step.MAIN_NEXT;
			NextStep = Step.MAIN_CLEANUP;
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = MAIN_CLEANUP
		/// </summary>
		public void MainCleanUp()
		{
			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, CurrentPlayer.Id, "", 5, 0, effectIndex: -1));

			// Removing Ghostly cards
			if (GhostlyCards.Count > 0)
			{
				foreach (int id in GhostlyCards)
				{
					IPlayable entity = IdEntityDic[id];
					if (entity.Zone.Type != Enums.Zone.HAND) continue;
					entity.Controller.SetasideZone.Add(entity.Zone.Remove(entity));
				}

				GhostlyCards.Clear();
			}

			// Cost applications have one expiry owner; never enter the generic inverse list.
            Actions.CostRules.ExpireTurn(this, Turn);

			// Removing one-turn-effects
			if (OneTurnEffectEnchantments.Count > 0)
			{
				List<Enchantment> enchantments = OneTurnEffectEnchantments;
				for (int i = enchantments.Count - 1; i >= 0; --i)
					enchantments[i].Remove();	
			}
			if (OneTurnEffects.Count > 0)
			{
				foreach ((int id, IEffect eff) in OneTurnEffects)
					eff.RemoveFrom(IdEntityDic[id]);
				
				OneTurnEffects.Clear();
			}

			// After a player ends their turn (just before the next player's Start of
			// Turn Phase), un-Freeze all characters they control that are Frozen, 
			// don't have summoning sickness (or do have Charge) and have not attacked
			// that turn.
			CurrentPlayer.BoardZone.ForEach(m =>
			{
				if (m.IsFrozen && m.NumAttacksThisTurn == 0 && (!m.IsExhausted && !CardSets.Client.Sets.Isiset.FreezeGate(m) || OldGodRules.HasAbilities(m) && !m.Untouchable))
					m.IsFrozen = false;
			});

			if (CurrentPlayer.Hero.IsFrozen && CurrentPlayer.Hero.NumAttacksThisTurn == 0)
			{
				CurrentPlayer.Hero.IsFrozen = false;
			}

			// Exhausts weapon and secrets
			if (CurrentPlayer.Hero.Weapon != null)
				CurrentPlayer.Hero.Weapon.IsExhausted = true;
			CurrentPlayer.SecretZone.ForEach(p => p.IsExhausted = false);

			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockEnd());

			NextStep = Step.MAIN_NEXT;
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = MAIN_NEXT
		/// </summary>
		public void MainNext()
		{
			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, Id, "", -1, 0, effectIndex: -1));

			// Ordered segments take precedence over the legacy alternating/extra-turn fallback.
            var previous = CurrentPlayer;
            var scheduled = TurnQueueRules.Take(this,out long turnOperation);
            if (scheduled != null)
            {
                CurrentPlayer.NumTurnsLeft = 0;
                CurrentPlayer = scheduled;
                CurrentPlayer.NumTurnsLeft = 1;
            }
            else if (CurrentPlayer.NumTurnsLeft > 1)
			{
				//this[GameTag.EXTRA_TURNS_TAKEN_THIS_GAME]++;
				//CurrentPlayer[GameTag.EXTRA_TURNS_TAKEN_THIS_GAME]++;
				//this[GameTag.IS_CURRENT_TURN_AN_EXTRA_TURN] = 1;
				CurrentPlayer.NumTurnsLeft--;
				turnOperation=HistoryFacts.TakeCurrentExtraTurnOperation();
			}
			else if
				(CurrentOpponent.TemporusFlag)
			{
				//this[GameTag.EXTRA_TURNS_TAKEN_THIS_GAME]++;
				//CurrentOpponent[GameTag.EXTRA_TURNS_TAKEN_THIS_GAME]++;
				//this[GameTag.IS_CURRENT_TURN_AN_EXTRA_TURN] = 1;
				CurrentPlayer = CurrentOpponent;
				CurrentPlayer.NumTurnsLeft = 2;
				CurrentPlayer.TemporusFlag = false;
			}
			else
			{
				CurrentPlayer.NumTurnsLeft = 0;
				CurrentOpponent.NumTurnsLeft = 1;
				// set player for next turn ...
				CurrentPlayer = CurrentOpponent;
			}
            // An extra turn leaves CURRENT_PLAYER at 1, so no tag change is recorded; the client starts every turn
            // (TurnStartManager, end-turn button input) on CURRENT_PLAYER=1, so record it for the same player again.
            if (EmitPowerHistory && CurrentPlayer == previous)
                PowerHistory.Add(PowerHistoryBuilder.TagChange(CurrentPlayer.Id, GameTag.CURRENT_PLAYER, 1));

			// count next turn
			Turn += 1;
            if(turnOperation!=0) TurnQueueRules.MarkStarted(this,turnOperation);

			Log(LogLevel.INFO, BlockType.PLAY, "Game", !Logging ? "" : $"CurentPlayer {CurrentPlayer.Name}.");

			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockEnd());

			// set next step
			NextStep = Step.MAIN_READY;
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = FINAL_WRAPUP
		/// </summary>
		public void FinalWrapUp()
		{
			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockStart(BlockType.TRIGGER, Id, "", -1, 0, effectIndex: -1));

			foreach (Controller player in _players)
			{
				if (player.PlayState == PlayState.TIED)
				{
					player.Opponent.PlayState = PlayState.TIED;
					break;
				}

				if (player.PlayState != PlayState.LOSING && player.PlayState != PlayState.CONCEDED) continue;

				player.PlayState = PlayState.LOST;
				player.Opponent.PlayState = PlayState.WON;
			}

			if (EmitPowerHistory)
				PowerHistory.Add(PowerHistoryBuilder.BlockEnd());

			// set next step
			NextStep = Step.FINAL_GAMEOVER;
		}

		/// <summary>
		/// Part of the state machine.
		/// Runs when STATE = RUNNING &amp;&amp; NEXTSTEP = FINAL_GAMEOVER
		/// </summary>
		public void FinalGameOver()
		{
			State = State.COMPLETE;
            SettleTerminalState();
			if (Logging)
			{
				_players.ToList().ForEach(p =>
				{
					Log(LogLevel.INFO, BlockType.PLAY, "Game", !Logging ? "" : $"{p.Name} has {p.PlayState} the Game!");
				});
			}
		}
		#endregion

		internal List<int> ClearWeapons;
		private static readonly Func<Minion, int> GetOrderOfPlay = m => m.OrderOfPlay;
		private readonly List<Minion> _rebornMinions = new List<Minion>();
        // Only populated inside the existing non-snapshotable death/Reborn transaction.
        internal readonly Dictionary<int, DarkGifts.Rebirth> DarkGiftRebirths = new Dictionary<int, DarkGifts.Rebirth>();

		/// <summary>
		/// Move destroyed entities from <see cref="Zone.PLAY"/> <see cref="Zone{T}"/> into 
		/// <see cref="Zone.GRAVEYARD"/>
		/// <para></para>
		/// Death Creation Step (Death event is created but not resolved here)
		/// </summary>
		public void GraveYard()
		{
            using var resolution = Resolution.Enter(ResolutionKind.DeathCreation);
            if (!HasPendingDeaths && Resolution.Trace == null) return;
            // A later trigger can consume/transform a pending victim before death creation.
            DeadMinions.RemoveAll(minion => minion.Zone != minion.Controller.BoardZone);
            // Retail: damage alone leaves a minion mortally wounded only until this step; one lifted above 0 Health by a heal,
            // a Health buff or an aura survives. A Deathrattle heal comes after this step and cannot undo the death.
            DeadMinions.RemoveAll(minion => { bool rescued = minion.RescuedFromDamageWound; minion.SettleDamageWound(); return rescued; });
            Actions.DeathContextRules.CaptureBatch(this);
            Actions.PayloadRules.CaptureDeaths(this);
			if (ClearWeapons != null)
			{
				foreach (int weaponId in ClearWeapons.ToArray())
				{
					if (IdEntityDic.TryGetValue(weaponId, out var entity) && entity is Weapon weapon &&
					    weapon.Controller?.Hero?.Weapon == weapon)
						weapon.Controller.Hero.RemoveWeapon();
				}
				ClearWeapons = null;
			}

			if (this[Actions.CombatRules.PreparationDepth] > 0 && (DeadBoardObjects.Count > 0 || DeadMinions.Count > 0))
                this[Actions.CombatRules.DeathPasses]++;
            if (DeadBoardObjects.Count > 0) ResolveMixedBoardDeaths();

			if (DeadMinions.Count > 0)
			{
				if (EmitPowerHistory)
					PowerHistory.Add(PowerHistoryBuilder.BlockStart(BlockType.DEATHS, 1, "", 0, 0));

				DeadMinions.InsertionSort(GetOrderOfPlay);
				foreach (Minion minion in DeadMinions)
					minion.LastBoardPosition = minion.ZonePosition;
				int singleDeathCost = DeadMinions.Count == 1 ? DeadMinions[0].Cost : 0;
				var deathCosts = DeadMinions.Count == 1 ? null : DeadMinions.ToDictionary(m => m.Id, m => m.Cost);
				foreach (Minion minion in DeadMinions)
				{
					Log(LogLevel.INFO, BlockType.PLAY, "Game", !Logging ? "" : $"{minion} is Dead! Graveyard say 'Hello'!");
					Actions.CorpseRules.RecordDeath(minion);
					// Death event created
					Facts.Died(minion, deathCosts == null ? singleDeathCost : deathCosts[minion.Id]);
					TriggerManager.OnDeathTrigger(minion);
					bool reborn = minion[GameTag.REBORN] == 1 && minion[GameTag.HAS_BEEN_REBORN] == 0;

					minion.Zone.Remove(minion);

					if (minion.HasDeathrattle)
						minion.ActivateTask(PowerActivation.DEATHRATTLE);

					minion.Controller.GraveyardZone.Add(minion);
					minion.Controller.NumFriendlyMinionsThatDiedThisTurn++;
					CurrentPlayer.NumMinionsPlayerKilledThisTurn++;
					NumMinionsKilledThisTurn++;
					if (reborn)
						_rebornMinions.Add(minion);

					//minion.Damage = 0;
					//minion.IsExhausted = false;

					// should remove tags of dead cards for faster cloning
				}

				if (EmitPowerHistory)
					PowerHistory.Add(PowerHistoryBuilder.BlockEnd());

				DeadMinions.Clear();
			}

            if (Player1.Hero.ToBeDestroyed || Player2.Hero.ToBeDestroyed) Actions.CorpseRules.ResurrectHeroes(this);

			if (Player1.Hero.ToBeDestroyed)
			{
				// TODO: Temporary approach. Should change the whole structure.
				if (State == State.COMPLETE)
					return;

				if (Player2.Hero.ToBeDestroyed)
				{
					Player1.PlayState = PlayState.TIED;
					Player2.PlayState = PlayState.TIED;
				}
				else
					Player1.PlayState = PlayState.LOSING;

				NextStep = Step.FINAL_WRAPUP;
			}
			else if (Player2.Hero.ToBeDestroyed)
			{
				// TODO: Temporary approach. Should change the whole structure.
				if (State == State.COMPLETE)
					return;

				Player2.PlayState = PlayState.LOSING;

				if (State == State.COMPLETE)
					return;
				NextStep = Step.FINAL_WRAPUP;
			}
		}

		private void ResolveReborns()
		{
			foreach (Minion source in _rebornMinions)
			{
				Controller controller = source.Controller;
				if (controller.BoardZone.IsFull)
					continue;

				var minion = (Minion)Entity.FromCard(in controller, source.Card, new EntityData
				{
					[GameTag.DISPLAYED_CREATOR] = source.Id,
					[GameTag.REBORN] = 0,
					[GameTag.HAS_BEEN_REBORN] = 1
				});
				PayloadRules.CopyState(source, minion, resummon: true);
				if (DarkGiftRebirths.TryGetValue(source.Id, out var gifts))
                    DarkGifts.RestoreRebirth(minion, gifts, source);
                else minion.Damage = Math.Max(0, minion.BaseHealth - 1);
				int position = Math.Min(source.LastBoardPosition, controller.BoardZone.SlotCount);
				using (Facts.Rebirth(source,minion)) Generic.SummonBlock.Invoke(this, minion, position, source);
			}
			_rebornMinions.Clear();
            DarkGiftRebirths.Clear();
		}

		/// <summary>
		/// Update the auras on each zone (which can be influenced by entities from the 
		/// <see cref="Zone.PLAY"/> zone.
		/// </summary>
		public void AuraUpdate()
		{
            using var resolution = Resolution.Enter(ResolutionKind.AuraUpdate);
			List<IAura> auras = Auras;
			int auraCount = auras.Count, triggerCount = Triggers.Count;
			for (int i = auras.Count - 1; i >= 0; i--)
				auras[i].Update();
			if (auras.Count != auraCount || Triggers.Count != triggerCount) NoteMutation();

            if ((RuleFlags & RetainedRule) != 0) Actions.Generic.RefreshRetainedSpells(this);
            if ((_ruleFlags & IsisetRule) != 0) CardSets.Client.Sets.Isiset.Refresh(this);
            if ((_ruleFlags & DormantRule) != 0) Actions.DormantRules.CheckConditions(this);
            if ((_ruleFlags & IgnoreTauntRule) != 0) Actions.CombatRules.RefreshIgnoreTaunt(this);
            RefreshHistoryDisplays();
        }

        private const int RetainedRule = 1, IsisetRule = 2, DormantRule = 4, IgnoreTauntRule = 8,
            MugZeeRule = 16, GennRule = 32, PortalRule = 64, HandDisplayRule = 128, BoardDisplayRule = 256,
            WatfinRule = 512, ManaNumbersRule = 1024, DeferredSummonRule = 2048;
        [NonSerialized] private int _ruleFlags;
        [NonSerialized] private bool _ruleFlagsReady;
        [NonSerialized] private bool _cloningRuleCards;
        private int RuleFlags
        {
            get
            {
                if (!_ruleFlagsReady)
                {
                    foreach (var actor in IdEntityDic.Entries)
                    {
                        if (actor == null) continue;
                        NoteRuleCard(actor.Card);
                        if (actor is Entity entity) entity.BindRuleTags();
                    }
                    NoteRuleTag(GameTag.IGNORE_TAUNT, Player1[GameTag.IGNORE_TAUNT]);
                    NoteRuleTag(GameTag.IGNORE_TAUNT, Player2[GameTag.IGNORE_TAUNT]);
                    _ruleFlagsReady = true;
                }
                return _ruleFlags;
            }
        }

        internal bool HasWatfinRule => (RuleFlags & WatfinRule) != 0;
        internal bool HasDeferredSummon => (RuleFlags & DeferredSummonRule) != 0;

        internal void NoteRuleCard(Card card)
        {
            if (_cloningRuleCards || card == null) return;
            _ruleFlags |= card.Id switch
            {
                "TLC_241" => RetainedRule,
                "BE_254" => IsisetRule,
                "JAIL_800hp1" or "JAIL_800hp2" or "JAIL_800e" => MugZeeRule,
                "CATA_615" => GennRule,
                "EDR_445pt3" => PortalRule,
                "JAIL_EVENT_100" or "JAIL_EVENT_100t" => WatfinRule,
                _ => 0
            };
            if (card.Type == CardType.MINION)
            {
                if (card.Dormant?.AwakenCondition != null) _ruleFlags |= DormantRule;
                if (card[Actions.CombatRules.IgnoreTauntAura] != 0) _ruleFlags |= IgnoreTauntRule;
            }
            if (card[Actions.Generic.RetainedSupplier] != 0) _ruleFlags |= RetainedRule;
            if (card[(GameTag)4958] != 0) _ruleFlags |= ManaNumbersRule;
            if (card.HasHandHistoryDisplays) _ruleFlags |= HandDisplayRule;
            if (card.HasBoardHistoryDisplays) _ruleFlags |= BoardDisplayRule;
            if (card.HasHandHistoryDisplays || card.HasBoardHistoryDisplays || card.Id is "CATA_615" or "EDR_445pt3")
                _displayZonesReady = false;
        }

        internal void NoteRuleTag(GameTag tag, int value)
        {
            if (value == 0) return;
            if (tag == Actions.Generic.RetainedSupplier) _ruleFlags |= RetainedRule;
            else if (tag == Actions.CombatRules.IgnoreTauntAura || tag == GameTag.IGNORE_TAUNT) _ruleFlags |= IgnoreTauntRule;
            else if (tag == Actions.SwapRules.PendingSummon || tag == Actions.SwapRules.RefillActive)
                _ruleFlags |= DeferredSummonRule;
        }

        // Resolve hand-state transformations before publishing derived displays; no RNG.
        [NonSerialized] internal uint _mutationStamp = 1;
        [NonSerialized] internal int _simulationDeathDepth;
        [NonSerialized] private uint _lastDisplayStamp;
        [NonSerialized] private int _lastDisplayHistoryCount;
        [NonSerialized] private bool _displayZonesReady;
        [NonSerialized] private bool _displayZonesActive;

        internal void NoteDisplayStructure(IZone zone)
        {
            if (zone?.Type is Enums.Zone.HAND or Enums.Zone.DECK or Enums.Zone.PLAY)
                _displayZonesReady = false;
        }

        private bool HasActiveDisplays()
        {
            const int zoneRules = GennRule | PortalRule | HandDisplayRule | BoardDisplayRule | ManaNumbersRule;
            int rules = RuleFlags;
            if ((rules & MugZeeRule) != 0) return true;
            if ((rules & zoneRules) == 0) return false;
            if (!_displayZonesReady)
            {
                _displayZonesActive = HasDisplays(Player1, rules) | HasDisplays(Player2, rules);
                _displayZonesReady = true;
            }
            return _displayZonesActive;

            bool HasDisplays(Controller player, int rules)
            {
                var hand = player.HandZone;
                for (int i = 0; i < hand.Count; i++)
                {
                    var card = hand.ReadSlot(i);
                    if (card.Card.HasHandHistoryDisplays || Actions.CostRules.HasManaNumbers(card) ||
                        card.Card.Id is "CATA_615" or "EDR_445pt3") return true;
                }
                if ((rules & BoardDisplayRule) != 0)
                    foreach (var minion in player.BoardZone.GetSpan())
                        if (minion.Card.HasBoardHistoryDisplays) return true;
                if ((rules & PortalRule) != 0)
                    for (int i = 0; i < player.DeckZone.Count; i++)
                        if (player.DeckZone.ReadSlot(i).Card.Id == "EDR_445pt3") return true;
                return false;
            }
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        internal void NoteMutation()
        {
            unchecked { _mutationStamp++; }
        }

        internal void RefreshHistoryDisplays()
        {
            bool cacheable = Resolution.Trace == null;
            if (cacheable && !HasActiveDisplays()) return;
            int historyCount = HistoryFacts.Count;
            if (cacheable && _lastDisplayStamp != 0 && _lastDisplayStamp == _mutationStamp &&
                _lastDisplayHistoryCount == historyCount) return;
            uint before = _mutationStamp;
            RefreshHistoryDisplaysCore();
            _lastDisplayStamp = cacheable && _mutationStamp == before && HistoryFacts.Count == historyCount ? before : 0;
            _lastDisplayHistoryCount = historyCount;
        }


        private void RefreshHistoryDisplaysCore()
        {
            if ((RuleFlags & MugZeeRule) != 0)
            {
                CardSets.Client.Sets.MugZee.Refresh(Player1);
                CardSets.Client.Sets.MugZee.Refresh(Player2);
            }
            if ((_ruleFlags & GennRule) != 0)
            {
                CardSets.Client.Sets.GennCursedKing.Refresh(Player1);
                CardSets.Client.Sets.GennCursedKing.Refresh(Player2);
            }
            if ((_ruleFlags & PortalRule) != 0)
            {
                Actions.BasicHeroPowerRules.RefreshPortals(Player1);
                Actions.BasicHeroPowerRules.RefreshPortals(Player2);
            }
            if ((_ruleFlags & (HandDisplayRule | ManaNumbersRule)) != 0)
            {
                RefreshHand(Player1.HandZone);
                RefreshHand(Player2.HandZone);
            }
            if ((_ruleFlags & BoardDisplayRule) != 0)
            {
                foreach (var card in Player1.BoardZone)
                    if (card.Card.HasBoardHistoryDisplays) card.Card.UpdateBoardHistoryDisplays(card);
                foreach (var card in Player2.BoardZone)
                    if (card.Card.HasBoardHistoryDisplays) card.Card.UpdateBoardHistoryDisplays(card);
            }
            static void RefreshHand(HandZone hand)
            {
                bool needsPackets = hand.Game.EmitPowerHistory;
                for (int i = 0; i < hand.Count; i++)
                {
                    var card = hand.ReadSlot(i);
                    bool mana = Actions.CostRules.HasManaNumbers(card) && (needsPackets ||
                        !Actions.CostRules.ManaNumbersCurrent(card, hand.Controller));
                    bool text = card.Card.HasHandHistoryDisplays;
                    if (text || mana)
                        RefreshHandDisplay(hand[i]);
                }
            }
		}

        private static void RefreshHandDisplay(IPlayable card)
        {
            if (Actions.CostRules.HasManaNumbers(card)) Actions.CostRules.RefreshManaNumbers(card);
            if (card.Card.HasHandHistoryDisplays) card.Card.UpdateHistoryDisplays(card);
        }

        private bool HasPendingDeaths => DeadMinions.Count != 0 || DeadBoardObjects.Count != 0 || ClearWeapons != null ||
            Player1.Hero.ToBeDestroyed || Player2.Hero.ToBeDestroyed;

		/// <summary>
		/// Process enqueued tasks.
		/// </summary>
		internal void ProcessTasks()
		{
			TaskQueue queue = TaskQueue;
            if (Resolution.Trace == null && !queue.HasWorkToDrain)
            {
                Resolution.AdvanceEmptyFrames(1);
                return;
            }
            using var resolution = Resolution.Enter(ResolutionKind.TaskDrain);
			queue.ResumePendingTasks();
            queue.ObserveOrder();
			while (!queue.IsEmpty)
			{
				if (queue.Process() != TaskState.COMPLETE)
				{
					Log(LogLevel.INFO, BlockType.PLAY, "Game", !Logging ? "" : "Something really bad happend during proccessing, please analyze!");
				}
			}
		}

		/// <summary>
		/// Checks for entities which are pending to be destroyed and updated 
		/// active auras accordingly.
		/// </summary>
		public void DeathProcessingAndAuraUpdate()
		{
			// The outermost cleanup starts the cycle budget; nested cleanups spend from it.
			if (_cleanupDepth++ == 0 && !CycleBudgetExhausted) _cleanupCycles = 0;
			try { DeathProcessingSteps(); }
			finally { _cleanupDepth--; }
		}

		private void DeathProcessingSteps()
		{
            if (Resolution.Trace == null && PowerHistory?.CapturesPackets == false &&
                Auras.Count == 0 && (RuleFlags & (RetainedRule | IsisetRule | DormantRule | IgnoreTauntRule | DeferredSummonRule)) == 0 &&
                !HasActiveDisplays() && !HasPendingDeaths && SummonedMinions.Count == 0 &&
                TaskQueue.IsQuiescent && _rebornMinions.Count == 0 &&
                Player1.SecretZone.Count == 0 && Player2.SecretZone.Count == 0 &&
                this[Actions.DeathContextRules.PositionAnchor] == 0)
            {
                // Cleanup, two aura passes, and the three empty summon/death frames.
                Resolution.AdvanceEmptyFrames(6);
                return;
            }
            using var resolution = Resolution.Enter(ResolutionKind.Cleanup);
            using var deathContext = Actions.DeathContextRules.EnterDeaths(this);
			//Inter-Phase steps
			
            uint stampBefore = _mutationStamp;
            int historyBefore = HistoryFacts.Count;
			AuraUpdate();
            // Keep legacy resolution frames and their counters observable to snapshots.
            if (Resolution.Trace == null && !HasPendingDeaths && SummonedMinions.Count == 0 &&
                TaskQueue.IsQuiescent && _rebornMinions.Count == 0)
            {
                Resolution.AdvanceEmptyFrames(3);
                if (Actions.LifecycleRules.ContinueDeaths(this))
                {
                    DeathProcessingAndAuraUpdate();
                    AuraUpdate();
                }
                else if (Auras.Count == 0 && _mutationStamp == stampBefore &&
                    HistoryFacts.Count == historyBefore)
                {
                    Resolution.AdvanceEmptyFrames(1);
                }
                else AuraUpdate();
                Actions.Generic.ResolveDeferredSummons(this);
                return;
            }
			SummonResolutionStep();

			TaskQueue.StartEvent();
			do
			{
				// Each Death Phase with deaths to resolve spends one cycle.
				if ((DeadMinions.Count != 0 || DeadBoardObjects.Count != 0) && !SpendCleanupCycle()) break;
				IAura[] playAuras = null;
				int playAuraCount = 0;
				if (Auras.Count != 0 && (DeadMinions.Count != 0 || DeadBoardObjects.Count != 0 || ClearWeapons != null))
					foreach (var aura in Auras)
						if (aura.Owner.Zone?.Type == Enums.Zone.PLAY || aura.Owner == Player1.Hero.Weapon || aura.Owner == Player2.Hero.Weapon)
							(playAuras ??= new IAura[Auras.Count])[playAuraCount++] = aura;
				GraveYard();	// Death Creation Step
				// Flush only owners that left play; live auras keep their normal update timing.
				int removedCount = 0;
				for (int i = 0; i < playAuraCount; i++)
				{
					var aura = playAuras[i];
					if ((aura.Owner is Weapon ? aura.Owner != aura.Owner.Controller.Hero.Weapon
						: aura.Owner.Zone?.Type != Enums.Zone.PLAY) && Auras.Contains(aura))
						playAuras[removedCount++] = aura;
				}
				if (removedCount != 0)
				{
					using var auraRemoval = Resolution.Enter(ResolutionKind.AuraUpdate);
					for (int i = removedCount - 1; i >= 0; i--)
						playAuras[i].Update();
				}

				using (Resolution.Enter(ResolutionKind.DeathResolution))
                    ProcessTasks(); // Death Resolution Phase
				ResolveReborns();
				// The Death Phase ends: its Deathrattle and Reborn summons resolve before the next Death Creation Step.
				if (SummonedMinions.Count != 0)
				{
					if (TriggerManager.HasOnSummonTrigger) AuraUpdate();
					SummonResolutionStep();
				}
			} while (DeadMinions.Count != 0 || DeadBoardObjects.Count != 0);
			TaskQueue.EndEvent();
            if (Actions.LifecycleRules.ContinueDeaths(this)) DeathProcessingAndAuraUpdate();

			AuraUpdate();	// Aura Update (Other) step(Not implemented)
            Actions.Generic.ResolveDeferredSummons(this);
		}

		/// <summary>
		/// Death Phases plus Summon Resolution passes that one outermost cleanup may run, nested cleanups included.
		/// </summary>
		public const int MaxCleanupCycles = 1000;
		// Transient: a snapshot is taken only between cleanups.
		[NonSerialized] private int _cleanupDepth;
		[NonSerialized] private int _cleanupCycles;

		/// <summary>
		/// True once a cleanup ran out of <see cref="MaxCleanupCycles"/>: the game is over, and later cleanups resolve nothing.
		/// Runtime-only (never in a snapshot): it is only ever true on a finished game. Clone copies it so clones stay exact.
		/// </summary>
		[field: NonSerialized] public bool CycleBudgetExhausted { get; private set; }

		/// <summary>Called once, with a short reason, when a cleanup runs out of its cycle budget.</summary>
		[field: NonSerialized] public Action<string> CycleBudgetExhaustedDiagnostic { get; set; }

		// The rulebook repeats Death Phases "until no new Deaths occur" and states no limit, and no source says what retail
		// does when they never stop. So the death loop and the Summon Resolution Step share one budget per outermost cleanup.
		// Engine choice, not a rulebook rule: when it runs out the game ends in a draw (retail's turn limit also ends an
		// unbounded game in a draw), unless a hero already lost in this cleanup.
		private bool SpendCleanupCycle()
		{
			if (!CycleBudgetExhausted && ++_cleanupCycles <= MaxCleanupCycles) return true;
			DeadMinions.Clear();
			DeadBoardObjects.Clear();
			SummonedMinions.Clear();
			if (CycleBudgetExhausted) return false;
			CycleBudgetExhausted = true;
			string message = $"Cleanup cycle limit={MaxCleanupCycles}";
			Log(LogLevel.WARNING, BlockType.PLAY, "Game", !Logging ? "" : $"Cleanup stopped after {MaxCleanupCycles} Death Phases and Summon Resolution passes without settling; the game ends.");
			if (State != State.COMPLETE)
			{
				bool decided = Player1.PlayState == PlayState.LOSING || Player1.PlayState == PlayState.CONCEDED
					|| Player2.PlayState == PlayState.LOSING || Player2.PlayState == PlayState.CONCEDED;
				if (!decided)
				{
					Player1.PlayState = PlayState.TIED;
					Player2.PlayState = PlayState.TIED;
				}
				NextStep = Step.FINAL_WRAPUP;
			}
			try { CycleBudgetExhaustedDiagnostic?.Invoke(message); }
			catch { } // Diagnostic sinks cannot interrupt an authoritative action.
			return false;
		}

		// Summon Resolution Step: "whenever you summon" triggers for the summons of the Phase that just ended.
		// Each batch leaves the list before it fires: a reaction can reach a nested cleanup (an overdrawn IMPFERNAL!), which
		// must not fire the same summons again. Engine choice, not a rulebook rule (it does not cover summons made during
		// this step): summons made by the reactions resolve in another pass of the same step, so no summon event is left
		// pending when the action ends.
		private void SummonResolutionStep()
		{
			while (SummonedMinions.Count != 0)
			{
				if (!TriggerManager.HasOnSummonTrigger) { SummonedMinions.Clear(); return; }
				if (!SpendCleanupCycle()) return;
				var batch = SummonedMinions.ToArray();
				SummonedMinions.Clear();
				using var summonCatchUp = Resolution.Enter(ResolutionKind.SummonOn);
				TaskQueue.StartEvent();
				foreach (Minion minion in batch)
					TriggerManager.OnSummonTrigger(minion);
				ProcessTasks();
				TaskQueue.EndEvent();
			}
		}


		/// <summary>
		/// Performs a deep copy of this game instance and returns the result.
		/// </summary>
		/// <returns></returns>
		[Obsolete("Use CloneExact or CloneForSimulation")]
		public Game Clone(bool logging = false, bool resetRandomSeed = true, bool history = false)
		{
			return new Game(this, logging, resetRandomSeed, history);
		}

		/// <summary>Clones decision-boundary state and RNG without mutating the source.</summary>
		/// <param name="history">Retain future history entries. The source's history-dependent tag/entity
		/// semantics are always preserved; disabling capture may leave an empty history sink.</param>
		public Game CloneExact(bool history = false) => new Game(this, false, false, history);
		internal Game CloneExact(bool history, bool suppressPowerHistory, bool lazyDormant = false, bool fastPath = false) =>
			new Game(this, false, false, history, suppressPowerHistory: suppressPowerHistory, lazyDormant: lazyDormant, fastPath: fastPath);
		internal bool EmitPowerHistory => History && PowerHistory?.CapturesPackets == true;

		/// <summary>Clones this game with an independent, explicitly seeded RNG before cloning entities.</summary>
		public Game CloneForSimulation(long derivedSeed, bool history = false) =>
			new Game(this, false, false, history, derivedSeed);
		internal Game CloneForSimulation(long derivedSeed, bool history, bool suppressPowerHistory, bool lazyDormant = false, bool fastPath = false) =>
			new Game(this, false, false, history, derivedSeed, suppressPowerHistory, lazyDormant, fastPath);

		private static long CreateSeed()
		{
			var bytes = new byte[sizeof(long)];
			using (var entropy = System.Security.Cryptography.RandomNumberGenerator.Create())
				entropy.GetBytes(bytes);
			return BitConverter.ToInt64(bytes, 0);
		}

		/// <summary>Builds and stores a logentry, from the specified log message.</summary>
		/// <param name="level"><see cref="LogLevel"/></param>
		/// <param name="block"><see cref="BlockType"/></param>
		/// <param name="location">Rough string respresentation of where in the code the message came from.</param>
		/// <param name="text">The message itself.</param>
		public void Log(LogLevel level, BlockType block, string location, string text)
		{
			if (!_gameConfig.Logging)
				return;

			Logs.Enqueue(new LogEntry()
			{
				TimeStamp = DateTime.Now,
				Level = level,
				Location = location,
				BlockType = block,
				Text = text
			});
		}

#pragma warning disable CS1591 // Missing XML comment for publicly visible type or member

		public void Dump(string location, string text)
		{
			Logs.Enqueue(new LogEntry()
			{
				TimeStamp = DateTime.Now,
				Level = LogLevel.DUMP,
				Location = location,
				BlockType = BlockType.SCRIPT,
				Text = text
			});
		}

		public override string Hash(params GameTag[] ignore)
		{
			MaterializeLazyState();
			var str = new StringBuilder();
			str.Append(base.Hash(ignore));
			str.Append(Player1.Hash(ignore));
			str.Append(Player2.Hash(ignore));
			return str.ToString();
		}

		public string FullPrint()
		{
			MaterializeLazyState();
			var str = new StringBuilder();
			str.AppendLine(Player1.HandZone.FullPrint());
			str.AppendLine(Player1.Hero.FullPrint());
			str.AppendLine(Player1.BoardZone.FullPrint());
			str.AppendLine(Player2.BoardZone.FullPrint());
			str.AppendLine(Player2.Hero.FullPrint());
			str.AppendLine(Player2.HandZone.FullPrint());
			return str.ToString();
		}
		
#pragma warning restore CS1591 // Missing XML comment for publicly visible type or member
	}

	public partial class Game
	{
		/// <summary>
		/// Gets or sets the turn count.
		/// </summary>
		/// <value>The amount of player turns that happened in the game. When the game starts (after Mulligan),
		/// value will equal 1.</value>
		public int Turn
		{
			get { return this[GameTag.TURN]; }
			set { this[GameTag.TURN] = value; }
		}

		/// <summary>
		/// Gets or sets the game state.
		/// </summary>
		/// <value><see cref="State"/></value>
		public State State
		{
			get { return (State)this[GameTag.STATE]; }
			set { this[GameTag.STATE] = (int)value; }
		}

		/// <summary>
		/// Gets or sets the first card played this turn.
		/// </summary>
		/// <value>The entityID of the card.</value>
		public int FirstCardPlayedThisTurn
		{
			get { return this[GameTag.FIRST_CARD_PLAYED_THIS_TURN]; }
			set { this[GameTag.FIRST_CARD_PLAYED_THIS_TURN] = value; }
		}

		/// <summary>
		/// The controller which goes 'first'. This player's turn starts after Mulligan.
		/// </summary>
		/// <value><see cref="Controller"/></value>
		public Controller FirstPlayer
		{
			get => Player1[GameTag.FIRST_PLAYER] == 1 ? Player1 : Player2[GameTag.FIRST_PLAYER] == 1 ? Player2 : null;
			set => value[GameTag.FIRST_PLAYER] = 1;
		}

		/// <summary>
		/// Gets or sets the controller delegating the current turn.
		/// </summary>
		/// <value><see cref="Controller"/></value>
		public Controller CurrentPlayer
		{
			get => _currentPlayer;
			set
			{
				_currentPlayer = value;
				if (!History) return;
				value.Opponent[GameTag.CURRENT_PLAYER] = 0;
				value[GameTag.CURRENT_PLAYER] = 1;
			}
		}

		/// <summary>
		/// Gets the opponent controller of <see cref="CurrentPlayer"/>.
		/// </summary>
		/// <value><see cref="Controller"/></value>
		//public Controller CurrentOpponent
		//	=> Player1[GameTag.CURRENT_PLAYER] == 1 ? Player2 : Player2[GameTag.CURRENT_PLAYER] == 1 ? Player1 : null;
		public Controller CurrentOpponent => _currentPlayer == Player1 ? Player2 : Player1;

		/// <summary>
		/// Gets or sets the CURRENT step. These steps occur within <see cref="State.RUNNING"/> and
		/// indicate states which are used to process actions.
		/// </summary>
		/// <value><see cref="Step"/></value>
		public Step Step
		{
			get => (Step)_data[GameTag.STEP];
			set => this[GameTag.STEP] = (int)value;
		}

		/// <summary>
		/// Gets or sets the NEXT step. <seealso cref="Step"/>
		/// </summary>
		/// <value><see cref="Step"/></value>
		public Step NextStep
		{
			set
			{
				this[GameTag.NEXT_STEP] = (int)value;
				GamesEventManager.NextStepEvent(this, value);
			}
		}

		/// <summary>
		/// Gets or sets the number of killed minions for this turn.
		/// </summary>
		/// <value>The amount of killed minions.</value>
		public int NumMinionsKilledThisTurn
		{
			get
			{
				_data.TryGetValue(GameTag.NUM_MINIONS_KILLED_THIS_TURN, out int value);
				return value;
			}
			set { this[GameTag.NUM_MINIONS_KILLED_THIS_TURN] = value; }
		}

		/// <summary>
		/// The entityID of the character which wants to attack, by entering the
		/// next combat phase.
		/// </summary>
		public int ProposedAttacker
		{
			get
			{
				_data.TryGetValue(GameTag.PROPOSED_ATTACKER, out int value);
				return value;
			}
			set => this[GameTag.PROPOSED_ATTACKER] = value;
		}

		/// <summary>
		/// The entityID of the character which has to defend during the next
		/// combat phase.
		/// </summary>
		public int ProposedDefender
		{
			get
			{
				_data.TryGetValue(GameTag.PROPOSED_DEFENDER, out int value);
				return value;
			}
			set => this[GameTag.PROPOSED_DEFENDER] = value;
		}

		/// <summary>Gets the heroes.</summary>
		/// <value><see cref="Hero"/></value>
		public List<Hero> Heroes => new List<Hero> { Game.Player1.Hero, Game.Player2.Hero };

		/// <summary>Gets ALL minions (from both sides of the board).</summary>
		/// <value><see cref="Minion"/></value>
		public List<Minion> Minions
		{
			get
			{
				var list = new List<Minion>();
				list.AddRange(Game.Player1.BoardZone);
				list.AddRange(Game.Player2.BoardZone);
				return list;
			}
		}

		/// <summary>Gets ALL characters.</summary>
		/// <value><see cref="ICharacter"/></value>
		public List<ICharacter> Characters
		{
			get
			{
				var list = new List<ICharacter>();
				list.AddRange(Minions);
				list.AddRange(Heroes);
				return list;
			}
		}
	}
}
