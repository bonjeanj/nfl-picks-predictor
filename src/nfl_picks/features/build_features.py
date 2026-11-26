from collections import defaultdict

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
	"spread_line",
	"total_line",
	"home_implied_probability",
	"away_implied_probability",
	"elo_difference",
	"home_coach_win_rate",
	"away_coach_win_rate",
	"home_coach_games",
	"away_coach_games",
	"home_coach_tier",
	"away_coach_tier",
	"coach_tier_difference",
	"temperature",
	"wind",
	"precipitation",
	"is_dome",
	"home_travel_miles",
	"away_travel_miles",
]


def _implied_probability(odds):
	if pd.isna(odds) or odds == 0:
		return None
	odds = float(odds)
	if odds < 0:
		return -odds / (-odds + 100)
	return 100 / (odds + 100)


def _numeric(value):
	value = pd.to_numeric(value, errors="coerce")
	return float(value) if pd.notna(value) else float("nan")


def _numeric_from(game, *columns):
	for column in columns:
		if column in game and pd.notna(game[column]):
			return _numeric(game[column])
	return float("nan")


def _distance_miles(origin, destination):
	if any(pd.isna(value) for value in (*origin, *destination)):
		return float("nan")
	lat1, lon1, lat2, lon2 = map(float, (*origin, *destination))
	lat1, lat2 = np.radians([lat1, lat2])
	delta_lat = lat2 - lat1
	delta_lon = np.radians(lon2 - lon1)
	a = np.sin(delta_lat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
	return float(3958.8 * 2 * np.arcsin(np.sqrt(a)))


def _location(team, team_locations):
	if not team_locations or team not in team_locations:
		return (float("nan"), float("nan"))
	location = team_locations[team]
	if isinstance(location, dict):
		return (_numeric(location.get("latitude")), _numeric(location.get("longitude")))
	return (_numeric(location[0]), _numeric(location[1]))


def _coach_tier(game, side, coach_tiers):
	column = f"{side}_coach_tier"
	if column in game and pd.notna(game[column]):
		return _numeric(game[column])
	coach = game.get(f"{side}_coach")
	if pd.isna(coach) or not coach_tiers:
		return float("nan")
	return _numeric(coach_tiers.get(coach))


def build_features(games, coach_tiers=None, team_locations=None):
	"""Build pregame features in chronological order without using current results."""
	coach_tiers = coach_tiers or {}
	team_locations = team_locations or {}
	ordered = games.copy()
	if "gameday" in ordered:
		ordered["_sort_date"] = pd.to_datetime(ordered["gameday"], errors="coerce")
		sort_columns = ["_sort_date", *(column for column in ("season", "week") if column in ordered)]
		ordered = ordered.sort_values(sort_columns, kind="stable")
	elif {"season", "week"}.issubset(ordered.columns):
		ordered = ordered.sort_values(["season", "week"], kind="stable")

	team_elo = defaultdict(lambda: 1500.0)
	coach_wins = defaultdict(float)
	coach_games = defaultdict(int)
	feature_rows = {}

	for index, game in ordered.iterrows():
		home_team = game.get("home_team")
		away_team = game.get("away_team")
		home_coach = game.get("home_coach")
		away_coach = game.get("away_coach")
		home_coach = home_coach if pd.notna(home_coach) else None
		away_coach = away_coach if pd.notna(away_coach) else None
		home_odds = _implied_probability(game.get("home_moneyline"))
		away_odds = _implied_probability(game.get("away_moneyline"))
		both_odds = home_odds is not None and away_odds is not None
		if both_odds:
			odds_total = home_odds + away_odds
		home_tier = _coach_tier(game, "home", coach_tiers)
		away_tier = _coach_tier(game, "away", coach_tiers)

		home_location = _location(home_team, team_locations)
		away_location = _location(away_team, team_locations)
		venue_latitude = game.get("venue_latitude")
		venue_longitude = game.get("venue_longitude")
		if pd.isna(venue_latitude):
			venue_latitude = home_location[0]
		if pd.isna(venue_longitude):
			venue_longitude = home_location[1]
		venue_location = (_numeric(venue_latitude), _numeric(venue_longitude))
		roof = str(game.get("roof", "")).strip().lower()

		feature_rows[index] = {
			"spread_line": _numeric(game.get("spread_line")),
			"total_line": _numeric(game.get("total_line")),
			"home_implied_probability": home_odds / odds_total if both_odds else 0.5,
			"away_implied_probability": away_odds / odds_total if both_odds else 0.5,
			"elo_difference": team_elo[home_team] - team_elo[away_team],
			"home_coach_win_rate": (
				coach_wins[home_coach] / coach_games[home_coach]
				if home_coach and coach_games[home_coach]
				else 0.5
			),
			"away_coach_win_rate": (
				coach_wins[away_coach] / coach_games[away_coach]
				if away_coach and coach_games[away_coach]
				else 0.5
			),
			"home_coach_games": coach_games[home_coach] if home_coach else 0,
			"away_coach_games": coach_games[away_coach] if away_coach else 0,
			"home_coach_tier": home_tier,
			"away_coach_tier": away_tier,
			"coach_tier_difference": away_tier - home_tier,
			"temperature": _numeric_from(game, "temperature", "temp"),
			"wind": _numeric(game.get("wind")),
			"precipitation": _numeric_from(game, "precipitation", "precip"),
			"is_dome": float(any(value in roof for value in ("dome", "closed", "indoor"))),
			"home_travel_miles": _distance_miles(home_location, venue_location),
			"away_travel_miles": _distance_miles(away_location, venue_location),
		}

		home_score = game.get("home_score")
		away_score = game.get("away_score")
		if pd.notna(home_score) and pd.notna(away_score) and pd.notna(home_team) and pd.notna(away_team):
			home_win = float(home_score > away_score)
			expected_home = 1 / (1 + 10 ** ((team_elo[away_team] - team_elo[home_team]) / 400))
			team_elo[home_team] += 20 * (home_win - expected_home)
			team_elo[away_team] += 20 * ((1 - home_win) - (1 - expected_home))
			for coach, result in ((home_coach, home_win), (away_coach, 1 - home_win)):
				if coach:
					coach_wins[coach] += result
					coach_games[coach] += 1

	return pd.DataFrame.from_dict(feature_rows, orient="index").reindex(games.index)[FEATURE_COLUMNS]
