import pandas as pd

from nfl_picks.data.sync_week import (
	_fetch_api_ninjas,
	_score_value,
	_team_code,
)


GAME_KEYS = ["season", "week", "home_team", "away_team"]


def fetch_games(season):
	"""Fetch one NFL season from API Ninjas as game-history rows."""
	rows = []
	for game in _fetch_api_ninjas(season):
		home_team = _team_code(game.get("home_team"))
		away_team = _team_code(game.get("away_team"))
		if not home_team or not away_team:
			raise ValueError(
				"API Ninjas returned a game with an unrecognized home/away team."
			)

		start_time = game.get("start_time") or game.get("date")
		parsed_time = pd.to_datetime(start_time, errors="coerce", utc=True)
		week = pd.to_numeric(game.get("week"), errors="coerce")
		if pd.isna(week):
			raise ValueError("API Ninjas returned a game without a valid week.")
		home_score = _score_value(game, "home")
		away_score = _score_value(game, "away")
		game_id = game.get("game_id") or game.get("id")
		if not game_id:
			date_key = (
				parsed_time.strftime("%Y%m%d")
				if pd.notna(parsed_time)
				else str(season)
			)
			game_id = f"nfl-{date_key}-{away_team.lower()}-{home_team.lower()}"

		rows.append(
			{
				"game_id": str(game_id),
				"season": int(season),
				"game_type": game.get("game_type") or game.get("season_type") or "REG",
				"week": int(week),
				"gameday": (
					parsed_time.date().isoformat() if pd.notna(parsed_time) else None
				),
				"weekday": parsed_time.day_name() if pd.notna(parsed_time) else None,
				"gametime": parsed_time.strftime("%H:%M") if pd.notna(parsed_time) else None,
				"away_team": away_team,
				"away_score": away_score,
				"home_team": home_team,
				"home_score": home_score,
				"total": (
					home_score + away_score
					if home_score is not None and away_score is not None
					else None
				),
				"result": (
					home_score - away_score
					if home_score is not None and away_score is not None
					else None
				),
				"overtime": game.get("overtime"),
				"away_coach": game.get("away_coach"),
				"home_coach": game.get("home_coach"),
			}
		)
	return pd.DataFrame(rows)


def merge_games(existing, updates):
	"""Update fetched games while retaining history and existing game IDs."""
	if existing.empty:
		return updates
	for name, data in (("existing", existing), ("updates", updates)):
		missing = [column for column in GAME_KEYS if column not in data]
		if missing:
			raise ValueError(f"{name} games are missing merge keys: {', '.join(missing)}")

	existing_games = existing.set_index(GAME_KEYS)
	updated_games = updates.set_index(GAME_KEYS)
	if existing_games.index.has_duplicates or updated_games.index.has_duplicates:
		raise ValueError("Games must contain at most one row per season/week/matchup.")
	merged = updated_games.combine_first(existing_games)
	if "game_id" in existing_games and "game_id" in merged:
		existing_ids = existing_games["game_id"].dropna()
		merged.loc[existing_ids.index, "game_id"] = existing_ids
	return merged.reset_index()
