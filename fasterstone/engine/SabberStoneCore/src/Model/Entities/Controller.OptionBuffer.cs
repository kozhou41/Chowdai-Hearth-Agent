using System;
using System.Collections.Generic;
using SabberStoneCore.Tasks.PlayerTasks;

namespace SabberStoneCore.Model.Entities
{
	public partial class Controller
	{
		/// <summary>
		/// Exclusive scratch for one search expansion. All task references, including
		/// those filtered out of the list, expire together at Release. Public Options
		/// continues to return independent tasks with unrestricted lifetimes.
		/// </summary>
		internal sealed class OptionBuffer : List<PlayerTask>
		{
			private struct Lane
			{
				internal List<PlayerTask> Tasks;
				internal int Used;
			}

			private readonly Lane[] _lanes = new Lane[(int)PlayerTaskType.PLAY_CARD + 1];
			private bool _leased;

			internal OptionBuffer() : base(20) { }

			internal void Begin()
			{
				if (_leased) throw new InvalidOperationException("Previous option lease has not been released.");
				_leased = true;
			}

			internal PlayerTask Rent(PlayerTaskType kind, Controller player, IPlayable source = null,
				IPlayable target = null, int chooseOne = 0, bool skip = false, int position = -1)
			{
				ref var lane = ref _lanes[(int)kind];
				var tasks = lane.Tasks ??= new List<PlayerTask>();
				if (lane.Used == tasks.Count)
				{
					PlayerTask fresh = kind switch
					{
						PlayerTaskType.END_TURN => EndTurnTask.Any(player),
						PlayerTaskType.PLAY_CARD => PlayCardTask.Any(player, source, target, position, chooseOne, skip),
						PlayerTaskType.HERO_POWER => HeroPowerTask.Any(player, (ICharacter)target, chooseOne, skip, source?.Id ?? 0),
						PlayerTaskType.MINION_ATTACK => MinionAttackTask.Any(player, source, (ICharacter)target, skip),
						PlayerTaskType.HERO_ATTACK => HeroAttackTask.Any(player, (ICharacter)target, skip),
						_ => throw new ArgumentOutOfRangeException(nameof(kind))
					};
					tasks.Add(fresh);
					lane.Used++;
					return fresh;
				}
				var task = tasks[lane.Used++];
				task.PlayerTaskType = kind;
				task.Game = player.Game;
				task.Controller = player;
				task.Source = source;
				task.ActionTarget = target;
				task.ChooseOne = chooseOne;
				task.SkipPrePhase = skip;
				if (task is PlayCardTask play) play.ZonePosition = position;
				return task;
			}

			// The common attack and spell targeting sets are at most two boards and two heroes.
			private readonly Minion[][] _enemies = new Minion[Game.MAX_MINIONS_ON_BOARD + 1][];
			private Minion[] _activeEnemies;
			internal Minion[] Enemies(int count) =>
				_activeEnemies = _enemies[count] ??= new Minion[count];
			internal readonly Character[] Targets = new Character[2 * Game.MAX_MINIONS_ON_BOARD + 2];
			internal bool UsedTargets;

			internal void Release()
			{
				Clear();
				for (int i = 0; i < _lanes.Length; i++)
				{
					ref var lane = ref _lanes[i];
					for (int j = 0; j < lane.Used; j++)
					{
						var task = lane.Tasks[j];
						task.Game = null;
						task.Controller = null;
						task.Source = task.ActionTarget = null;
					}
					lane.Used = 0;
				}
				if (_activeEnemies != null)
				{
					Array.Clear(_activeEnemies, 0, _activeEnemies.Length);
					_activeEnemies = null;
				}
				if (UsedTargets)
				{
					Array.Clear(Targets, 0, Targets.Length);
					UsedTargets = false;
				}
				_leased = false;
			}
		}
	}
}
