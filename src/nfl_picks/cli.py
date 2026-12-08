import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import requests
import typer

from nfl_picks.config import (
	BIAS_PATH,
	COACH_TIERS_PATH,
	EMAIL_HISTORY_PATH,
	GAME_CONTEXT_PATH,
	GAMES_PATH,
	MODEL_PATH,
	PREGAME_GAMES_PATH,
	TEAM_LOCATIONS_PATH,
	PREDICTIONS_PATH,
	WEEKLY_PICKS_PATH,
	WEEKLY_STANDINGS_PATH,
)
from nfl_picks.data.fetch_games import fetch_games, merge_games
from nfl_picks.data.email_history import store_email_submission
from nfl_picks.data.parse_email import normalize_team, parse_email
from nfl_picks.data.sync_week import (
	append_predictions,
	fetch_week_data,
)
from nfl_picks.features.build_features import FEATURE_COLUMNS, build_features
from nfl_picks.models.predict import predict
from nfl_picks.models.train import train_model

app = typer.Typer()

GAME_KEYS = ["season", "week", "home_team", "away_team"]


def _merge_game_context(games):
	if GAME_CONTEXT_PATH.exists():
		context = pd.read_csv(GAME_CONTEXT_PATH)
		missing_keys = [key for key in GAME_KEYS if key not in context.columns]
		if missing_keys:
			raise typer.BadParameter(
				f"{GAME_CONTEXT_PATH} is missing required columns: {', '.join(missing_keys)}"
			)
		if context.duplicated(GAME_KEYS).any():
			raise typer.BadParameter(
				f"{GAME_CONTEXT_PATH} must contain at most one row per game."
			)
		games = games.merge(
			context,
			on=GAME_KEYS,
			how="left",
			suffixes=("", "_context"),
			validate="one_to_one",
		)
		for column in context.columns.difference(GAME_KEYS):
			context_column = f"{column}_context"
			if context_column in games:
				games[column] = games[context_column].combine_first(games[column])
				games = games.drop(columns=context_column)
	return games


def _load_games(path):
	if path.exists():
		games = pd.read_csv(path)
	else:
		games = fetch_games(_current_nfl_season())
	games = _merge_game_context(games)
	return games.reset_index(drop=True)


def _current_nfl_season():
	today = datetime.now()
	return today.year if today.month >= 8 else today.year - 1


def _load_mapping(path, key_column, value_columns):
	if not path.exists():
		return {}
	data = pd.read_csv(path)
	required = [key_column, *value_columns]
	missing = [column for column in required if column not in data.columns]
	if missing:
		raise typer.BadParameter(
			f"{path} is missing required columns: {', '.join(missing)}"
		)
	if data[key_column].duplicated().any():
		raise typer.BadParameter(f"{path} must have unique {key_column} values.")
	if len(value_columns) == 1:
		return data.set_index(key_column)[value_columns[0]].to_dict()
	return data.set_index(key_column)[value_columns].to_dict(orient="index")


def _load_biases(path):
	if not path.exists():
		return {}, {}
	with path.open(encoding="utf-8") as file:
		values = json.load(file)
	return values.get("teams", {}), values.get("coaches", {})


def _game_team_code(team):
	try:
		return normalize_team(str(team))
	except ValueError:
		return None


@app.command()
def fetch():
	"""Fetch the latest NFL season from API Ninjas and preserve game history."""
	GAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
	existing = pd.read_csv(GAMES_PATH) if GAMES_PATH.exists() else pd.DataFrame()
	season_values = (
		pd.to_numeric(existing.get("season"), errors="coerce")
		if "season" in existing
		else pd.Series(dtype=float)
	)
	season = (
		int(season_values.max())
		if season_values.notna().any()
		else _current_nfl_season()
	)
	try:
		updates = fetch_games(season)
		games = merge_games(existing, updates)
	except (ValueError, requests.RequestException) as error:
		raise typer.BadParameter(str(error)) from error
	games.to_csv(GAMES_PATH, index=False)
	typer.echo(
		f"Saved {len(games)} total games to {GAMES_PATH}; "
		f"refreshed {len(updates)} games for season {season}."
	)


@app.command()
def fetch_week(
	season: int = typer.Option(..., help="NFL season year."),
	week: int = typer.Option(..., help="NFL week to fetch."),
):
	"""Fetch one week's NFL inputs, odds, weather, and any completed results."""
	try:
		game_count, result_count, missing = fetch_week_data(season, week)
	except (ValueError, requests.RequestException) as error:
		raise typer.BadParameter(str(error)) from error
	typer.echo(
		f"Saved {game_count} pregame rows to {PREGAME_GAMES_PATH}; "
		f"updated {result_count} results in data/results.csv. "
		f"Predictions will be written to {PREDICTIONS_PATH} after prediction."
	)
	for field, count in missing.items():
		if count:
			typer.echo(
				f"Warning: {field} missing for {count} of {game_count} games; "
				"review the pregame CSV before predicting.",
				err=True,
			)


@app.command()
def train():
	"""Train the winner model using available historical games and betting lines."""
	games = _load_games(GAMES_PATH)
	coach_tiers = _load_mapping(COACH_TIERS_PATH, "coach", ["tier"])
	team_locations = _load_mapping(
		TEAM_LOCATIONS_PATH, "team", ["latitude", "longitude"]
	)
	features = build_features(games, coach_tiers, team_locations)
	completed = games["home_score"].notna() & games["away_score"].notna()
	targets = (games.loc[completed, "home_score"] > games.loc[completed, "away_score"]).astype(int)
	if targets.nunique() < 2:
		raise typer.BadParameter("Training data must include wins and losses for the home team.")

	MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
	model = train_model(features.loc[completed, FEATURE_COLUMNS], targets)
	joblib.dump({"model": model, "feature_columns": FEATURE_COLUMNS}, MODEL_PATH)
	typer.echo(f"Trained on {len(targets)} completed games; model saved to {MODEL_PATH}")


@app.command()
def predict_week(week: int = typer.Option(..., help="NFL week to predict."), season: int = typer.Option(None, help="Season year; defaults to the latest in the data.")):
	"""Pick winners for scheduled matchups in a given week."""
	if not MODEL_PATH.exists():
		raise typer.BadParameter("No trained model found. Run `nfl-picks train` first.")

	games = _load_games(GAMES_PATH)
	current_season = season if season is not None else int(games["season"].max())
	pregame = pd.read_csv(PREGAME_GAMES_PATH) if PREGAME_GAMES_PATH.exists() else None
	has_week_snapshot = False
	if pregame is not None:
		pregame = pregame[
			(pd.to_numeric(pregame["season"], errors="coerce") == current_season)
			& (pd.to_numeric(pregame["week"], errors="coerce") == week)
		]
		if not pregame.empty:
			has_week_snapshot = True
			pregame = pregame.sort_values("snapshot_at").drop_duplicates(
				"game_id", keep="last"
			)
			kickoff = pd.to_datetime(
				pregame["commence_time"], errors="coerce", utc=True
			)
			pregame = pregame[kickoff > pd.Timestamp.now(tz="UTC")]
	if has_week_snapshot:
		upcoming = _merge_game_context(pregame.copy().reset_index(drop=True))
		if not upcoming.empty:
			upcoming["gameday"] = upcoming["commence_time"]
			upcoming["home_score"] = float("nan")
			upcoming["away_score"] = float("nan")
			model_games = pd.concat([games, upcoming], ignore_index=True, sort=False)
			upcoming_indices = model_games.index[-len(upcoming) :]
		else:
			model_games = games
			upcoming_indices = []
	else:
		upcoming = games[
			(games["season"] == current_season)
			& (games["week"] == week)
			& games["home_score"].isna()
			& games["away_score"].isna()
		]
		model_games = games
		upcoming_indices = upcoming.index
	if upcoming.empty:
		typer.echo(f"No unplayed matchups found for {current_season}, week {week}.")
		raise typer.Exit()

	coach_tiers = _load_mapping(COACH_TIERS_PATH, "coach", ["tier"])
	team_locations = _load_mapping(
		TEAM_LOCATIONS_PATH, "team", ["latitude", "longitude"]
	)
	features = build_features(model_games, coach_tiers, team_locations).loc[
		upcoming_indices
	]
	upcoming.index = upcoming_indices
	artifact = joblib.load(MODEL_PATH)
	team_biases, coach_biases = _load_biases(BIAS_PATH)
	probabilities = predict(
		artifact["model"],
		features[artifact["feature_columns"]],
		upcoming,
		team_biases,
		coach_biases,
	)
	predicted_at = datetime.now(timezone.utc).isoformat()
	prediction_rows = []
	model_feature_columns = artifact["feature_columns"]
	model_feature_columns_json = json.dumps(model_feature_columns)
	for (_, matchup), probability in zip(upcoming.iterrows(), probabilities):
		winner = matchup["home_team"] if probability >= 0.5 else matchup["away_team"]
		confidence = probability if probability >= 0.5 else 1 - probability
		game_id = matchup.get("game_id") or (
			f"{current_season}-{week}-{matchup['away_team']}-{matchup['home_team']}"
		)
		feature_values = features.loc[matchup.name]
		prediction_row = {
			"prediction_id": f"{game_id}:{predicted_at}",
			"snapshot_id": matchup.get("snapshot_id"),
			"game_id": game_id,
			"season": current_season,
			"week": week,
			"predicted_at": predicted_at,
			"home_team": matchup.get("home_team"),
			"away_team": matchup.get("away_team"),
			"home_coach": matchup.get("home_coach"),
			"away_coach": matchup.get("away_coach"),
			"model_feature_columns": model_feature_columns_json,
			"home_team_bias": team_biases.get(matchup.get("home_team"), 0.0),
			"away_team_bias": team_biases.get(matchup.get("away_team"), 0.0),
			"home_coach_bias": coach_biases.get(matchup.get("home_coach"), 0.0),
			"away_coach_bias": coach_biases.get(matchup.get("away_coach"), 0.0),
			"home_win_probability": float(probability),
			"away_win_probability": float(1 - probability),
			"pick": winner,
			"confidence": float(confidence),
			"model_path": str(MODEL_PATH),
		}
		prediction_row.update(
			{column: feature_values.get(column) for column in FEATURE_COLUMNS}
		)
		prediction_rows.append(prediction_row)
		typer.echo(
			f"{matchup['away_team']} at {matchup['home_team']}: {winner} ({confidence:.1%})"
		)
	try:
		append_predictions(prediction_rows)
	except ValueError as error:
		raise typer.BadParameter(str(error)) from error
	typer.echo(f"Saved predictions and confidence to {PREDICTIONS_PATH}")


@app.command()
def reply(
	season: int = typer.Option(..., help="NFL season year for the emailed matchups."),
	week: int = typer.Option(..., help="NFL week represented by the emailed matchups."),
	email_file: Path = typer.Option(
		None,
		"--email-file",
		exists=True,
		file_okay=True,
		dir_okay=False,
		readable=True,
		help="Text file containing the full email. Reads pasted text from stdin if omitted.",
	),
):
	"""Create an email reply with model picks and save this week's email history."""
	if not MODEL_PATH.exists():
		raise typer.BadParameter("No trained model found. Run `nfl-picks train` first.")
	if email_file:
		email_text = email_file.read_text(encoding="utf-8")
	else:
		if sys.stdin.isatty():
			typer.echo(
				"Paste the full email, then press Ctrl-D to finish.",
				err=True,
			)
		email_text = sys.stdin.read()
	if not email_text.strip():
		raise typer.BadParameter("The supplied email is empty.")
	try:
		parsed_email = parse_email(email_text)
	except ValueError as error:
		raise typer.BadParameter(str(error)) from error

	games = _load_games(GAMES_PATH)
	season_games = games[
		(pd.to_numeric(games["season"], errors="coerce") == season)
		& (pd.to_numeric(games["week"], errors="coerce") == week)
	]
	selected_rows = []
	for matchup in parsed_email["matchups"]:
		candidates = season_games[
			season_games["away_team"].map(_game_team_code).eq(matchup["away_team"])
			& season_games["home_team"].map(_game_team_code).eq(matchup["home_team"])
		]
		if len(candidates) != 1:
			raise typer.BadParameter(
				f"Could not uniquely match {matchup['away_name']} at "
				f"{matchup['home_name']} to {season} week {week} in "
				f"{GAMES_PATH}. Refresh the schedule with `nfl-picks fetch` "
				"and check the season/week."
			)
		game = candidates.iloc[0]
		if pd.notna(game["home_score"]) or pd.notna(game["away_score"]):
			raise typer.BadParameter(
				f"{matchup['away_name']} at {matchup['home_name']} is already "
				"marked as played; reply predictions require unplayed games."
			)
		selected_rows.append(game.name)

	upcoming = games.loc[selected_rows]
	coach_tiers = _load_mapping(COACH_TIERS_PATH, "coach", ["tier"])
	team_locations = _load_mapping(
		TEAM_LOCATIONS_PATH, "team", ["latitude", "longitude"]
	)
	features = build_features(games, coach_tiers, team_locations).loc[upcoming.index]
	artifact = joblib.load(MODEL_PATH)
	team_biases, coach_biases = _load_biases(BIAS_PATH)
	probabilities = predict(
		artifact["model"],
		features[artifact["feature_columns"]],
		upcoming,
		team_biases,
		coach_biases,
	)

	prediction_rows = []
	for matchup, (_, game), home_probability in zip(
		parsed_email["matchups"], upcoming.iterrows(), probabilities
	):
		pick = (
			matchup["home_name"]
			if home_probability >= 0.5
			else matchup["away_name"]
		)
		pick_probability = (
			home_probability if home_probability >= 0.5 else 1 - home_probability
		)
		prediction_rows.append(
			(matchup, home_probability, pick, pick_probability)
		)

	try:
		store_email_submission(
			season,
			week,
			email_text,
			parsed_email,
			prediction_rows,
			EMAIL_HISTORY_PATH,
			WEEKLY_PICKS_PATH,
			WEEKLY_STANDINGS_PATH,
		)
	except ValueError as error:
		raise typer.BadParameter(str(error)) from error
	typer.echo(f"Thanks, Sam! Here are my picks for Week {week} ({season}):\n")
	for matchup, _, pick, pick_probability in prediction_rows:
		slot = f"{matchup['slot']} — " if matchup["slot"] else ""
		typer.echo(
			f"{slot}{matchup['away_name']} at {matchup['home_name']}: "
			f"{pick} ({pick_probability:.1%})"
		)
	typer.echo(
		"\nSaved the original email, picks, and parsed standings under data/.",
		err=True,
	)


if __name__ == "__main__":
	app()
