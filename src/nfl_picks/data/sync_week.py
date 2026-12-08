from datetime import datetime, timezone
from statistics import median
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from nfl_picks.config import (
	API_NINJAS_API_KEY,
	GAME_CONTEXT_PATH,
	PREGAME_GAMES_PATH,
	PREDICTIONS_PATH,
	RESULTS_PATH,
	THE_ODDS_API_KEY,
)
from nfl_picks.data.parse_email import normalize_team
from nfl_picks.features.build_features import FEATURE_COLUMNS

API_NINJAS_GAMES_URL = "https://api.api-ninjas.com/v1/americanfootballgames"
ODDS_URL = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/odds"
ESPN_SCOREBOARD_URL = (
	"https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
)
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

PREGAME_COLUMNS = [
	"snapshot_id",
	"game_id",
	"season",
	"week",
	"commence_time",
	"home_team",
	"away_team",
	"home_team_name",
	"away_team_name",
	"home_coach",
	"away_coach",
	"home_coach_tier",
	"away_coach_tier",
	"venue",
	"venue_city",
	"venue_state",
	"roof",
	"spread_line",
	"total_line",
	"home_moneyline",
	"away_moneyline",
	"temperature",
	"weather_condition",
	"wind",
	"precipitation",
	"weather_source",
	"odds_source",
	"snapshot_at",
]
PREDICTION_COLUMNS = [
	"prediction_id",
	"snapshot_id",
	"game_id",
	"season",
	"week",
	"predicted_at",
	"home_team",
	"away_team",
	"home_coach",
	"away_coach",
	"model_feature_columns",
	"home_win_probability",
	"away_win_probability",
	"pick",
	"confidence",
	"model_path",
	"home_team_bias",
	"away_team_bias",
	"home_coach_bias",
	"away_coach_bias",
	*FEATURE_COLUMNS,
]
RESULT_COLUMNS = [
	"game_id",
	"season",
	"week",
	"home_team",
	"away_team",
	"home_score",
	"away_score",
	"actual_winner",
	"status",
	"result_updated_at",
]


def _get_json(url, *, params=None, headers=None):
	response = requests.get(url, params=params, headers=headers, timeout=30)
	response.raise_for_status()
	return response.json()


def _team_code(value):
	if isinstance(value, dict):
		value = value.get("abbreviation") or value.get("name")
	try:
		return normalize_team(str(value))
	except ValueError:
		return None


def _team_name(value):
	if isinstance(value, dict):
		return value.get("name") or value.get("abbreviation")
	return value


def _key_or_error(value, name):
	if not value or value.startswith("replace_with_"):
		raise ValueError(f"{name} is missing. Set it in the repository-root .env file.")
	return value


def _fetch_api_ninjas(season, week=None):
	key = _key_or_error(API_NINJAS_API_KEY, "API_NINJAS_API_KEY")
	headers = {"X-Api-Key": key}
	offset = 0
	season_games = []
	while True:
		page = _get_json(
			API_NINJAS_GAMES_URL,
			params={"season": season, "offset": offset},
			headers=headers,
		)
		if not isinstance(page, list):
			raise ValueError("API Ninjas returned an unexpected NFL games response.")
		season_games.extend(
			game
			for game in page
			if week is None
			or pd.to_numeric(game.get("week"), errors="coerce") == week
		)
		if len(page) < 50:
			break
		offset += len(page)
	if not season_games:
		period = f", week {week}" if week is not None else ""
		raise ValueError(f"API Ninjas returned no games for season {season}{period}.")
	return season_games


def _fetch_odds():
	key = _key_or_error(THE_ODDS_API_KEY, "THE_ODDS_API_KEY")
	data = _get_json(
		ODDS_URL,
		params={
			"regions": "us",
			"markets": "h2h,spreads,totals",
			"oddsFormat": "american",
		},
		headers={"x-api-key": key},
	)
	if not isinstance(data, list):
		raise ValueError("The Odds API returned an unexpected NFL odds response.")
	return data


def _fetch_espn_week(season, week):
	data = _get_json(
		ESPN_SCOREBOARD_URL,
		params={"week": week, "seasontype": 2, "dates": season, "limit": 100},
	)
	return data.get("events", [])


def _espn_games(events):
	games = {}
	for event in events:
		competition = event.get("competitions", [{}])[0]
		competitors = competition.get("competitors", [])
		home = next((team for team in competitors if team.get("homeAway") == "home"), None)
		away = next((team for team in competitors if team.get("homeAway") == "away"), None)
		if not home or not away:
			continue
		home_code = _team_code(home.get("team", {}).get("abbreviation"))
		away_code = _team_code(away.get("team", {}).get("abbreviation"))
		if not home_code or not away_code:
			continue
		venue = competition.get("venue", {})
		weather = event.get("weather") or {}
		games[(away_code, home_code)] = {
			"commence_time": event.get("date"),
			"venue": venue.get("fullName"),
			"venue_city": venue.get("address", {}).get("city"),
			"venue_state": venue.get("address", {}).get("state"),
			"roof": "indoor" if venue.get("indoor") else None,
			"temperature": weather.get("temperature"),
			"weather_condition": weather.get("displayValue")
			or weather.get("conditionId"),
			"weather_source": "ESPN",
		}
	return games


def _fetch_weather_forecasts(games):
	forecasts = {}
	locations = {}
	for matchup, game in games.items():
		city = game.get("venue_city")
		state = game.get("venue_state")
		commence_time = game.get("commence_time")
		if not city or not state or not commence_time:
			continue
		location_key = (city, state)
		if location_key not in locations:
			geocoding = _get_json(
				GEOCODING_URL,
				params={
					"name": f"{city}, {state}",
					"count": 1,
					"language": "en",
					"format": "json",
				},
			)
			results = geocoding.get("results", [])
			locations[location_key] = results[0] if results else None
		location = locations[location_key]
		if not location:
			continue

		timezone = ZoneInfo(location.get("timezone", "UTC"))
		local_kickoff = datetime.fromisoformat(
			commence_time.replace("Z", "+00:00")
		).astimezone(timezone)
		if local_kickoff <= datetime.now(timezone):
			continue
		local_date = local_kickoff.date().isoformat()
		forecast = _get_json(
			WEATHER_URL,
			params={
				"latitude": location["latitude"],
				"longitude": location["longitude"],
				"hourly": "temperature_2m,wind_speed_10m,precipitation",
				"start_date": local_date,
				"end_date": local_date,
				"temperature_unit": "fahrenheit",
				"wind_speed_unit": "mph",
				"precipitation_unit": "inch",
				"timezone": location.get("timezone", "auto"),
			},
		)
		target_hour = local_kickoff.strftime("%Y-%m-%dT%H:00")
		hourly = forecast.get("hourly", {})
		times = hourly.get("time", [])
		if not times:
			continue
		index = min(
			range(len(times)),
			key=lambda item: abs(
				datetime.fromisoformat(times[item]).replace(tzinfo=timezone)
				- local_kickoff
			),
		)
		forecasts[matchup] = {
			"temperature": _at(hourly, "temperature_2m", index),
			"wind": _at(hourly, "wind_speed_10m", index),
			"precipitation": _at(hourly, "precipitation", index),
			"weather_source": "Open-Meteo",
			"weather_time": target_hour,
		}
	return forecasts


def _at(hourly, key, index):
	values = hourly.get(key, [])
	return values[index] if index < len(values) else None


def _market_values(event, market_key, team_code=None):
	values = []
	for bookmaker in event.get("bookmakers", []):
		for market in bookmaker.get("markets", []):
			if market.get("key") != market_key:
				continue
			for outcome in market.get("outcomes", []):
				if team_code and _team_code(outcome.get("name")) != team_code:
					continue
				value = outcome.get("price") if market_key == "h2h" else outcome.get("point")
				if value is not None:
					values.append(float(value))
	return median(values) if values else None


def _odds_by_matchup(events):
	indexed = {}
	for event in events:
		home_code = _team_code(event.get("home_team"))
		away_code = _team_code(event.get("away_team"))
		if not home_code or not away_code:
			continue
		indexed[(away_code, home_code)] = {
			"home_moneyline": _market_values(event, "h2h", home_code),
			"away_moneyline": _market_values(event, "h2h", away_code),
			"spread_line": _market_values(event, "spreads", home_code),
			"total_line": _market_values(event, "totals"),
		}
	return indexed


def _load_game_context():
	if not GAME_CONTEXT_PATH.exists():
		return {}
	context = pd.read_csv(GAME_CONTEXT_PATH)
	keys = ["season", "week", "home_team", "away_team"]
	missing = [column for column in keys if column not in context.columns]
	if missing:
		raise ValueError(
			f"{GAME_CONTEXT_PATH} is missing required columns: {', '.join(missing)}"
		)
	if context.duplicated(keys).any():
		raise ValueError(f"{GAME_CONTEXT_PATH} has duplicate game keys.")
	return {
		(
			int(row["season"]),
			int(row["week"]),
			_team_code(row["home_team"]),
			_team_code(row["away_team"]),
		): row
		for _, row in context.iterrows()
	}


def _score_value(game, side):
	value = game.get(f"{side}_score")
	try:
		return float(value) if value is not None and pd.notna(value) else None
	except (TypeError, ValueError):
		return None


def _present(value):
	return value is not None and pd.notna(value) and str(value).strip() != ""


def _first_present(*values):
	return next((value for value in values if _present(value)), None)


def _upsert_csv(path, rows, columns, keys):
	path.parent.mkdir(parents=True, exist_ok=True)
	existing = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=columns)
	missing = [column for column in keys if column not in existing.columns]
	if missing:
		raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
	incoming = pd.DataFrame(rows, columns=columns)
	combined = pd.concat([existing, incoming], ignore_index=True)
	combined = combined.drop_duplicates(subset=keys, keep="last")
	combined.to_csv(path, index=False)


def _append_csv(path, rows, columns):
	path.parent.mkdir(parents=True, exist_ok=True)
	existing = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=columns)
	missing_keys = [
		column
		for column in ("snapshot_id", "game_id", "season", "week")
		if column not in existing
	]
	if missing_keys and not existing.empty:
		raise ValueError(
			f"{path} is missing required columns: {', '.join(missing_keys)}"
		)
	extra_columns = [column for column in existing if column not in columns]
	existing = existing.reindex(columns=[*columns, *extra_columns])
	incoming = pd.DataFrame(rows, columns=columns)
	pd.concat([existing, incoming], ignore_index=True).to_csv(path, index=False)


def ensure_output_files():
	for path, columns in (
		(PREGAME_GAMES_PATH, PREGAME_COLUMNS),
		(PREDICTIONS_PATH, PREDICTION_COLUMNS),
		(RESULTS_PATH, RESULT_COLUMNS),
	):
		if not path.exists():
			path.parent.mkdir(parents=True, exist_ok=True)
			pd.DataFrame(columns=columns).to_csv(path, index=False)


def append_predictions(rows):
	PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
	existing = (
		pd.read_csv(PREDICTIONS_PATH)
		if PREDICTIONS_PATH.exists()
		else pd.DataFrame(columns=PREDICTION_COLUMNS)
	)
	missing_keys = [
		column
		for column in ("prediction_id", "game_id", "season", "week", "predicted_at")
		if column not in existing
	]
	if missing_keys and not existing.empty:
		raise ValueError(
			f"{PREDICTIONS_PATH} is missing required columns: "
			f"{', '.join(missing_keys)}"
		)
	extra_columns = [column for column in existing if column not in PREDICTION_COLUMNS]
	existing = existing.reindex(columns=[*PREDICTION_COLUMNS, *extra_columns])
	incoming = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
	pd.concat([existing, incoming], ignore_index=True).to_csv(
		PREDICTIONS_PATH, index=False
	)


def fetch_week_data(season, week):
	"""Fetch one week's pregame snapshot and completed results into separate CSVs."""
	nfl_games = _fetch_api_ninjas(season, week)
	odds = _odds_by_matchup(_fetch_odds())
	weather = _espn_games(_fetch_espn_week(season, week))
	open_meteo = _fetch_weather_forecasts(weather)
	context = _load_game_context()
	snapshot_at = datetime.now(timezone.utc).isoformat()
	snapshot_id = f"{season}-{week}-{snapshot_at}"
	pregame_rows = []
	result_rows = []

	for game in nfl_games:
		home_code = _team_code(game.get("home_team"))
		away_code = _team_code(game.get("away_team"))
		if not home_code or not away_code:
			raise ValueError(
				"API Ninjas returned a game with an unrecognized home/away team."
			)
		game_key = (away_code, home_code)
		game_id = str(
			game.get("id")
			or game.get("game_id")
			or f"{season}-{week}-{away_code}-{home_code}"
		)
		espn = weather.get(game_key, {})
		forecast = open_meteo.get(game_key, {})
		market = odds.get(game_key, {})
		game_context = context.get((season, week, home_code, away_code), {})
		home_coach = _first_present(
			game.get("home_coach"), game_context.get("home_coach")
		)
		away_coach = _first_present(
			game.get("away_coach"), game_context.get("away_coach")
		)
		status = str(game.get("status", "")).lower()
		home_score = _score_value(game, "home")
		away_score = _score_value(game, "away")

		pregame_rows.append(
			{
				"snapshot_id": snapshot_id,
				"game_id": game_id,
				"season": season,
				"week": week,
				"commence_time": game.get("start_time") or espn.get("commence_time"),
				"home_team": home_code,
				"away_team": away_code,
				"home_team_name": _team_name(game.get("home_team")),
				"away_team_name": _team_name(game.get("away_team")),
				"home_coach": home_coach,
				"away_coach": away_coach,
				"home_coach_tier": _first_present(
					game_context.get("home_coach_tier")
				),
				"away_coach_tier": _first_present(
					game_context.get("away_coach_tier")
				),
				"venue": _first_present(
					game_context.get("venue"),
					(game.get("venue") or {}).get("name")
					if isinstance(game.get("venue"), dict)
					else game.get("venue"),
					espn.get("venue"),
				),
				"venue_city": _first_present(
					(game.get("venue") or {}).get("city")
					if isinstance(game.get("venue"), dict)
					else None,
					espn.get("venue_city"),
				),
				"venue_state": _first_present(
					(game.get("venue") or {}).get("state")
					if isinstance(game.get("venue"), dict)
					else None,
					espn.get("venue_state"),
				),
				"roof": _first_present(game_context.get("roof"), espn.get("roof")),
				"spread_line": market.get("spread_line"),
				"total_line": market.get("total_line"),
				"home_moneyline": market.get("home_moneyline"),
				"away_moneyline": market.get("away_moneyline"),
				"temperature": _first_present(
					forecast.get("temperature"), espn.get("temperature")
				),
				"weather_condition": espn.get("weather_condition"),
				"wind": _first_present(forecast.get("wind"), game_context.get("wind")),
				"precipitation": _first_present(
					forecast.get("precipitation"),
					game_context.get("precipitation"),
				),
				"weather_source": _first_present(
					forecast.get("weather_source"), espn.get("weather_source")
				),
				"odds_source": "The Odds API",
				"snapshot_at": snapshot_at,
			}
		)

		if home_score is not None and away_score is not None and (
			"final" in status or "completed" in status or game.get("status") == "final"
		):
			result_rows.append(
				{
					"game_id": game_id,
					"season": season,
					"week": week,
					"home_team": home_code,
					"away_team": away_code,
					"home_score": home_score,
					"away_score": away_score,
					"actual_winner": (
						home_code
						if home_score > away_score
						else away_code
						if away_score > home_score
						else "TIE"
					),
					"status": game.get("status"),
					"result_updated_at": snapshot_at,
				}
			)

	_append_csv(PREGAME_GAMES_PATH, pregame_rows, PREGAME_COLUMNS)
	if result_rows:
		_upsert_csv(RESULTS_PATH, result_rows, RESULT_COLUMNS, ["game_id"])
	ensure_output_files()
	missing = {
		"coach": sum(
			not (_present(row["home_coach"]) and _present(row["away_coach"]))
			for row in pregame_rows
		),
		"betting lines": sum(
			not all(
				_present(row[column])
				for column in (
					"spread_line",
					"total_line",
					"home_moneyline",
					"away_moneyline",
				)
			)
			for row in pregame_rows
		),
		"weather": sum(
			not all(
				_present(row[column])
				for column in ("temperature", "wind", "precipitation")
			)
			for row in pregame_rows
		),
	}
	return len(pregame_rows), len(result_rows), missing
