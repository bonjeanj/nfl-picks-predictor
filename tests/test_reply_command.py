import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from nfl_picks import cli
from nfl_picks.features.build_features import FEATURE_COLUMNS


class FixedModel:
	def predict_proba(self, features):
		return np.tile([0.25, 0.75], (len(features), 1))


class ReplyCommandTests(unittest.TestCase):
	def test_generates_reply_and_writes_csv_history(self):
		games = pd.DataFrame(
			[
				{
					"season": 2025,
					"week": 12,
					"home_team": "LA",
					"away_team": "GB",
					"home_score": np.nan,
					"away_score": np.nan,
					"home_moneyline": -150,
					"away_moneyline": 130,
				}
			]
		)
		email = "We8 _____ Packers @ Rams _____\nWeek 11 Wins Losses Percent\n1 Sam 9 4 69%"

		with tempfile.TemporaryDirectory() as directory:
			root = Path(directory)
			email_file = root / "week.txt"
			email_file.write_text(email, encoding="utf-8")
			model_file = root / "model.joblib"
			model_file.touch()
			history_paths = [
				root / "email_history.csv",
				root / "weekly_picks.csv",
				root / "weekly_standings.csv",
			]
			with (
				patch.object(cli, "MODEL_PATH", model_file),
				patch.object(cli, "EMAIL_HISTORY_PATH", history_paths[0]),
				patch.object(cli, "WEEKLY_PICKS_PATH", history_paths[1]),
				patch.object(cli, "WEEKLY_STANDINGS_PATH", history_paths[2]),
				patch.object(cli, "_load_games", return_value=games),
				patch.object(cli, "_load_mapping", return_value={}),
				patch.object(cli, "_load_biases", return_value=({}, {})),
				patch.object(
					cli.joblib,
					"load",
					return_value={"model": FixedModel(), "feature_columns": FEATURE_COLUMNS},
				),
			):
				result = CliRunner().invoke(
					cli.app,
					[
						"reply",
						"--season",
						"2025",
						"--week",
						"12",
						"--email-file",
						str(email_file),
					],
				)

			self.assertEqual(result.exit_code, 0, result.output)
			self.assertIn("Packers at Rams: Rams (75.0%)", result.output)
			self.assertEqual(pd.read_csv(history_paths[0]).loc[0, "raw_email"], email)
			self.assertEqual(pd.read_csv(history_paths[1]).loc[0, "pick"], "Rams")
			self.assertEqual(pd.read_csv(history_paths[2]).loc[0, "standings_week"], 11)


if __name__ == "__main__":
	unittest.main()
