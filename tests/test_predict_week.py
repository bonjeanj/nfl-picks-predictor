import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from nfl_picks import cli
from nfl_picks.features.build_features import FEATURE_COLUMNS


class PredictWeekSnapshotTests(unittest.TestCase):
	def test_saves_exact_features_and_weekly_tier_overrides(self):
		history = pd.DataFrame(
			[
				{
					"season": 2026,
					"week": 11,
					"gameday": "2026-11-20",
					"home_team": "HOME",
					"away_team": "AWAY",
					"home_coach": "Home Coach",
					"away_coach": "Away Coach",
					"home_score": 24,
					"away_score": 10,
				}
			]
		)
		pregame_row = {
			"snapshot_id": "week12-snapshot",
			"game_id": "week12-game",
			"season": 2026,
			"week": 12,
			"commence_time": "2099-01-01T18:00:00Z",
			"snapshot_at": "2026-11-26T12:00:00Z",
			"home_team": "HOME",
			"away_team": "AWAY",
			"home_coach": "Home Coach",
			"away_coach": "Away Coach",
			"spread_line": -2.5,
			"total_line": 44.5,
			"home_moneyline": -130,
			"away_moneyline": 110,
			"temperature": 42,
			"wind": 8,
			"precipitation": 0.1,
			"roof": "outdoor",
		}

		with tempfile.TemporaryDirectory() as directory:
			root = Path(directory)
			pregame_path = root / "pregame_games.csv"
			pd.DataFrame([pregame_row]).to_csv(pregame_path, index=False)
			context_path = root / "game_context.csv"
			pd.DataFrame(
				[
					{
						"season": 2026,
						"week": 12,
						"home_team": "HOME",
						"away_team": "AWAY",
						"home_coach_tier": 9,
						"away_coach_tier": 4,
					}
				]
			).to_csv(context_path, index=False)
			tiers_path = root / "coach_tiers.csv"
			pd.DataFrame(
				[
					{"coach": "Home Coach", "tier": 1},
					{"coach": "Away Coach", "tier": 2},
				]
			).to_csv(tiers_path, index=False)
			model_path = root / "model.joblib"
			model_path.touch()
			prediction_path = root / "predictions.csv"
			saved_rows = []
			with (
				patch.object(cli, "MODEL_PATH", model_path),
				patch.object(cli, "PREGAME_GAMES_PATH", pregame_path),
				patch.object(cli, "GAME_CONTEXT_PATH", context_path),
				patch.object(cli, "COACH_TIERS_PATH", tiers_path),
				patch.object(cli, "TEAM_LOCATIONS_PATH", root / "team_locations.csv"),
				patch.object(cli, "PREDICTIONS_PATH", prediction_path),
				patch.object(cli, "_load_games", return_value=history),
				patch.object(
					cli.joblib,
					"load",
					return_value={
						"model": object(),
						"feature_columns": FEATURE_COLUMNS,
					},
				),
				patch.object(cli, "predict", return_value=np.array([0.7])),
				patch.object(
					cli,
					"_load_biases",
					return_value=(
						{"HOME": 0.2, "AWAY": -0.1},
						{"Home Coach": 0.3, "Away Coach": 0.05},
					),
				),
				patch.object(
					cli, "append_predictions", side_effect=saved_rows.extend
				),
			):
				result = CliRunner().invoke(
					cli.app,
					["predict-week", "--season", "2026", "--week", "12"],
				)

		self.assertEqual(result.exit_code, 0, result.output)
		self.assertEqual(len(saved_rows), 1)
		row = saved_rows[0]
		self.assertEqual(row["snapshot_id"], "week12-snapshot")
		self.assertEqual(row["home_coach_tier"], 9)
		self.assertEqual(row["away_coach_tier"], 4)
		self.assertEqual(row["spread_line"], -2.5)
		self.assertEqual(row["home_team_bias"], 0.2)
		self.assertEqual(row["away_coach_bias"], 0.05)
		self.assertEqual(json.loads(row["model_feature_columns"]), FEATURE_COLUMNS)


if __name__ == "__main__":
	unittest.main()
