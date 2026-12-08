import unittest
from unittest.mock import patch

import pandas as pd

from nfl_picks.data import fetch_games


class FetchGamesTests(unittest.TestCase):
	def test_maps_api_ninjas_games_to_history_rows(self):
		api_game = {
			"game_id": "api-game-id",
			"week": 14,
			"home_team": {"name": "Detroit Lions", "abbreviation": "DET"},
			"away_team": {"name": "Green Bay Packers", "abbreviation": "GB"},
			"home_score": 28,
			"away_score": 24,
			"start_time": "2026-12-10T01:15:00Z",
			"status": "final",
		}
		with patch.object(fetch_games, "_fetch_api_ninjas", return_value=[api_game]):
			games = fetch_games.fetch_games(2026)

		self.assertEqual(len(games), 1)
		self.assertEqual(games.loc[0, "game_id"], "api-game-id")
		self.assertEqual(games.loc[0, "season"], 2026)
		self.assertEqual(games.loc[0, "week"], 14)
		self.assertEqual(games.loc[0, "home_team"], "DET")
		self.assertEqual(games.loc[0, "away_team"], "GB")
		self.assertEqual(games.loc[0, "home_score"], 28)
		self.assertEqual(games.loc[0, "away_score"], 24)
		self.assertEqual(games.loc[0, "result"], 4)

	def test_merge_updates_matches_and_preserves_older_history(self):
		existing = pd.DataFrame(
			[
				{
					"game_id": "old-id",
					"season": 2025,
					"week": 1,
					"home_team": "BUF",
					"away_team": "NYJ",
					"home_score": 20,
					"away_score": 10,
					"spread_line": -3.5,
				}
				,
				{
					"game_id": "previous-game-id",
					"season": 2026,
					"week": 14,
					"home_team": "DET",
					"away_team": "GB",
					"home_score": None,
					"away_score": None,
					"spread_line": -2.5,
				},
			]
		)
		updates = pd.DataFrame(
			[
				{
					"game_id": "new-game-id",
					"season": 2026,
					"week": 14,
					"home_team": "DET",
					"away_team": "GB",
					"home_score": 28,
					"away_score": 24,
				}
			]
		)

		merged = fetch_games.merge_games(existing, updates)

		self.assertEqual(len(merged), 2)
		old_game = merged[merged["season"] == 2025].iloc[0]
		updated_game = merged[merged["season"] == 2026].iloc[0]
		self.assertEqual(old_game["game_id"], "old-id")
		self.assertEqual(old_game["spread_line"], -3.5)
		self.assertEqual(updated_game["game_id"], "previous-game-id")
		self.assertEqual(updated_game["home_score"], 28)
		self.assertEqual(updated_game["away_score"], 24)
		self.assertEqual(updated_game["spread_line"], -2.5)


if __name__ == "__main__":
	unittest.main()