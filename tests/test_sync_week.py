import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from nfl_picks.data import sync_week


class SyncWeekTests(unittest.TestCase):
	def test_prediction_append_migrates_existing_rows_to_feature_snapshot_schema(self):
		with tempfile.TemporaryDirectory() as directory:
			path = Path(directory) / "predictions.csv"
			path.write_text(
				"prediction_id,snapshot_id,game_id,season,week,predicted_at,"
				"home_win_probability,away_win_probability,pick,confidence,model_path\n"
				"old-prediction,old-snapshot,old-game,2025,1,2025-09-01,"
				"0.6,0.4,HOME,0.6,models/nfl_model.joblib\n",
				encoding="utf-8",
			)
			with patch.object(sync_week, "PREDICTIONS_PATH", path):
				sync_week.append_predictions(
					[
						{
							"prediction_id": "new-prediction",
							"snapshot_id": "new-snapshot",
							"game_id": "new-game",
							"season": 2026,
							"week": 12,
							"predicted_at": "2026-11-26T12:00:00Z",
							"spread_line": -3.5,
						}
					]
				)

			predictions = pd.read_csv(path)
		self.assertEqual(len(predictions), 2)
		self.assertTrue(pd.isna(predictions.loc[0, "spread_line"]))
		self.assertEqual(predictions.loc[1, "spread_line"], -3.5)

	def test_uses_api_ninjas_american_football_games_endpoint(self):
		game = {"week": 12, "game_id": "game-1"}
		with (
			patch.object(sync_week, "API_NINJAS_API_KEY", "test-key"),
			patch.object(
				sync_week,
				"_get_json",
				side_effect=[[game, *([{"week": 1}] * 49)], [{"week": 13}]],
			) as get_json,
		):
			result = sync_week._fetch_api_ninjas(2026, 12)

		self.assertEqual(result, [game])
		self.assertEqual(get_json.call_count, 2)
		self.assertEqual(
			get_json.call_args_list[0].kwargs,
			{
				"params": {"season": 2026, "offset": 0},
				"headers": {"X-Api-Key": "test-key"},
			},
		)
		self.assertEqual(
			get_json.call_args_list[1].kwargs["params"],
			{"season": 2026, "offset": 50},
		)

	def test_writes_pregame_predictions_and_results_separately(self):
		nfl_games = [
			{
				"game_id": "scheduled-game",
				"home_team": {
					"name": "Detroit Lions",
					"abbreviation": "DET",
				},
				"away_team": {
					"name": "Chicago Bears",
					"abbreviation": "CHI",
				},
				"start_time": "2026-11-26T18:00:00Z",
				"venue": {
					"name": "Ford Field",
					"city": "Detroit",
					"state": "MI",
				},
				"status": "scheduled",
				"home_coach": "Home Coach",
				"away_coach": "Away Coach",
			},
			{
				"game_id": "final-game",
				"home_team": {
					"name": "Los Angeles Rams",
					"abbreviation": "LA",
				},
				"away_team": {
					"name": "Green Bay Packers",
					"abbreviation": "GB",
				},
				"start_time": "2026-11-26T01:00:00Z",
				"status": "final",
				"home_score": 24,
				"away_score": 20,
			},
		]
		odds = [
			{
				"home_team": "Detroit Lions",
				"away_team": "Chicago Bears",
				"bookmakers": [
					{
						"markets": [
							{
								"key": "h2h",
								"outcomes": [
									{"name": "Detroit Lions", "price": -155},
									{"name": "Chicago Bears", "price": 135},
								],
							},
							{
								"key": "spreads",
								"outcomes": [
									{"name": "Detroit Lions", "point": -3.5},
									{"name": "Chicago Bears", "point": 3.5},
								],
							},
							{
								"key": "totals",
								"outcomes": [
									{"name": "Over", "point": 44.5},
									{"name": "Under", "point": 44.5},
								],
							},
						]
					}
				],
			}
		]
		espn_events = [
			{
				"date": "2026-11-26T18:00:00Z",
				"weather": {
					"temperature": 41,
					"displayValue": "Light rain",
				},
				"competitions": [
					{
						"venue": {"fullName": "Ford Field", "indoor": True},
						"competitors": [
							{
								"homeAway": "home",
								"team": {"abbreviation": "DET"},
							},
							{
								"homeAway": "away",
								"team": {"abbreviation": "CHI"},
							},
						],
					}
				],
			}
		]

		with tempfile.TemporaryDirectory() as directory:
			root = Path(directory)
			paths = {
				"PREGAME_GAMES_PATH": root / "pregame_games.csv",
				"PREDICTIONS_PATH": root / "predictions.csv",
				"RESULTS_PATH": root / "results.csv",
				"GAME_CONTEXT_PATH": root / "game_context.csv",
			}
			pd.DataFrame(
				[
					{
						"season": 2026,
						"week": 12,
						"home_team": "DET",
						"away_team": "CHI",
						"home_coach_tier": 2,
						"away_coach_tier": 3,
					}
				]
			).to_csv(paths["GAME_CONTEXT_PATH"], index=False)
			with (
				patch.multiple(sync_week, **paths),
				patch.object(sync_week, "_fetch_api_ninjas", return_value=nfl_games),
				patch.object(sync_week, "_fetch_odds", return_value=odds),
				patch.object(sync_week, "_fetch_espn_week", return_value=espn_events),
			):
				game_count, result_count, missing = sync_week.fetch_week_data(2026, 12)
				sync_week.fetch_week_data(2026, 12)

			pregame = pd.read_csv(paths["PREGAME_GAMES_PATH"])
			predictions = pd.read_csv(paths["PREDICTIONS_PATH"])
			results = pd.read_csv(paths["RESULTS_PATH"])
			self.assertEqual((game_count, result_count), (2, 1))
			self.assertEqual(missing["coach"], 1)
			self.assertEqual(len(pregame), 4)
			self.assertEqual(pregame["snapshot_id"].nunique(), 2)
			self.assertEqual(len(predictions), 0)
			self.assertEqual(len(results), 1)
			self.assertEqual(pregame.loc[0, "home_team"], "DET")
			self.assertEqual(pregame.loc[0, "home_coach"], "Home Coach")
			self.assertEqual(pregame.loc[0, "home_coach_tier"], 2)
			self.assertEqual(pregame.loc[0, "away_coach_tier"], 3)
			self.assertEqual(pregame.loc[0, "spread_line"], -3.5)
			self.assertEqual(pregame.loc[0, "home_moneyline"], -155)
			self.assertEqual(pregame.loc[0, "temperature"], 41)
			self.assertNotIn("home_score", pregame.columns)
			self.assertEqual(results.loc[0, "actual_winner"], "LA")


if __name__ == "__main__":
	unittest.main()
