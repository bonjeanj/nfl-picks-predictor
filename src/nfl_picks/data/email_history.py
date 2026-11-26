from datetime import datetime, timezone

import pandas as pd


def _append_rows(path, rows):
	path.parent.mkdir(parents=True, exist_ok=True)
	existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
	pd.concat([existing, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False)


def _upsert_rows(path, rows, key_columns):
	path.parent.mkdir(parents=True, exist_ok=True)
	incoming = pd.DataFrame(rows)
	if path.exists():
		existing = pd.read_csv(path)
		missing = [column for column in (*key_columns, *incoming.columns) if column not in existing]
		if missing:
			raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
		combined = pd.concat([existing, incoming], ignore_index=True)
	else:
		combined = incoming
	combined = combined.drop_duplicates(subset=key_columns, keep="last")
	combined.to_csv(path, index=False)


def store_email_submission(
	season,
	week,
	email_text,
	parsed_email,
	predictions,
	email_history_path,
	weekly_picks_path,
	weekly_standings_path,
):
	"""Persist the source email, its standings, and the week's latest predictions."""
	created_at = datetime.now(timezone.utc).isoformat()
	_append_rows(
		email_history_path,
		[
			{
				"season": season,
				"week": week,
				"received_at": created_at,
				"raw_email": email_text,
			}
		],
	)

	pick_rows = [
		{
			"season": season,
			"week": week,
			"created_at": created_at,
			"slot": matchup["slot"],
			"away_name": matchup["away_name"],
			"home_name": matchup["home_name"],
			"away_team": matchup["away_team"],
			"home_team": matchup["home_team"],
			"home_win_probability": float(home_probability),
			"pick": pick,
			"pick_probability": float(pick_probability),
		}
		for matchup, home_probability, pick, pick_probability in predictions
	]
	_upsert_rows(
		weekly_picks_path,
		pick_rows,
		["season", "week", "away_team", "home_team"],
	)

	standings_rows = [
		{
			"season": season,
			"matchup_week": week,
			"standings_week": standing["standing_week"],
			"standing_type": standing["standing_type"],
			"rank": standing["rank"],
			"player": standing["player"],
			"wins": standing["wins"],
			"losses": standing["losses"],
			"win_percent": standing["win_percent"],
			"weeks_won": standing["weeks_won"],
			"created_at": created_at,
		}
		for standing in parsed_email["standings"]
	]
	if standings_rows:
		_upsert_rows(
			weekly_standings_path,
			standings_rows,
			[
				"season",
				"matchup_week",
				"standings_week",
				"standing_type",
				"player",
			],
		)
