import tempfile
import unittest
from pathlib import Path

import pandas as pd

from nfl_picks.data.email_history import store_email_submission
from nfl_picks.data.parse_email import parse_email


EMAIL = """Good Luck and Happy Thanksgiving
Sam

We8\t_____\tPackers\t @ \tRams\t_____
Th12\t_____\tBears\t @ \tLions\t_____
Th3\t_____\tEagles\t @ \tCowboys\t_____
Th7\t_____\tChiefs\t @ \tBills\t_____
Fr2\t_____\tBroncos\t @ \tSteelers\t_____
Su12\t_____\tSaints\t @ \tBengals\t_____
Su12\t_____\tTitans\t @ \tJaguars\t_____
Su12\t_____\tGiants\t @ \tColts\t_____
Su12\t_____\tRavens\t @ \tTexans\t_____
Su12\t_____\tJets\t @ \tDolphins\t_____
Su12\t_____\tFalcons\t @ \tVikings\t_____
Su3\t_____\tPatriots\t @ \tChargers\t_____
Su3\t_____\tCommanders\t @ \tCardinals\t_____
Su3\t_____\tSeahawks\t @ \tNiners\t_____
Su7\t_____\tRaiders\t @ \tBrowns\t_____
Mo7\t_____\tPanthers\t @ \tBuccaneers\t_____

Week 11 Wins Losses Percent Overall Wins Losses Percent Weeks Won
1 Danny 10 3 77% 1 Peggy 112 50 69% 4
2 Justin 10 3 77% 2 Ray 110 52 68% 3
3 Brandon 10 3 77% 3 Sam 109 53 67% 2
4 Ray 9 4 69% 4 Patty 108 54 67% 1
5 Kyle 9 4 69% 5 Danny 106 56 65% 4
6 Corey 9 4 69% 6 Dave 105 57 65% 3
7 Peggy 9 4 69% 7 Kevin 104 58 64% 1
8 Patty 9 4 69% 8 Ed 102 60 63% 0
9 Kevin 9 4 69% 9 Brandon 102 60 63% 1
10 Sam 9 4 69% 10 Kyle 98 64 60% 1
11 Jon 8 5 62% 11 Justin 98 64 60% 1
12 Morgan 8 5 62% 12 Jeremy 97 65 60% 0
13 Jeremy 8 5 62% 13 Morgan 96 66 59% 1
14 Dave 8 5 62% 14 Jon 95 67 59% 0
15 Ed 8 5 62% 15 Corey 94 68 58% 1
16 Debbie 7 6 54% 16 Jessie 90 72 56% 0
17 Jessie 5 8 38% 17 John 82 80 51% 1
18 John 3 10 23% 18 Debbie 77 85 48% 0
"""


class ParseEmailTests(unittest.TestCase):
	def test_parses_matchups_and_side_by_side_standings(self):
		parsed = parse_email(EMAIL)

		self.assertEqual(len(parsed["matchups"]), 16)
		self.assertEqual(parsed["matchups"][0]["slot"], "We8")
		self.assertEqual(parsed["matchups"][0]["away_team"], "GB")
		self.assertEqual(parsed["matchups"][0]["home_team"], "LA")
		self.assertEqual(parsed["matchups"][13]["away_team"], "SEA")
		self.assertEqual(parsed["matchups"][13]["home_team"], "SF")
		self.assertEqual(parsed["standings_week"], 11)
		self.assertEqual(len(parsed["standings"]), 36)
		self.assertEqual(parsed["standings"][0]["standing_type"], "weekly")
		self.assertEqual(parsed["standings"][1]["standing_type"], "overall")
		self.assertEqual(parsed["standings"][1]["player"], "Peggy")
		self.assertEqual(parsed["standings"][1]["weeks_won"], 4)

	def test_rejects_email_without_matchups(self):
		with self.assertRaisesRegex(ValueError, "No recognizable NFL matchups"):
			parse_email("Good luck!\nSam")

	def test_stores_past_email_and_replaces_latest_picks_for_same_week(self):
		parsed = parse_email(EMAIL)
		matchup = parsed["matchups"][0]
		predictions = [(matchup, 0.6, "Packers", 0.6)]

		with tempfile.TemporaryDirectory() as directory:
			root = Path(directory)
			paths = [root / name for name in ("emails.csv", "picks.csv", "standings.csv")]
			store_email_submission(
				2025, 12, EMAIL, parsed, predictions, *paths
			)
			predictions = [(matchup, 0.65, "Packers", 0.65)]
			store_email_submission(
				2025, 12, EMAIL, parsed, predictions, *paths
			)

			self.assertEqual(len(pd.read_csv(paths[0])), 2)
			self.assertEqual(len(pd.read_csv(paths[1])), 1)
			self.assertAlmostEqual(
				pd.read_csv(paths[1]).loc[0, "home_win_probability"], 0.65
			)
			self.assertEqual(len(pd.read_csv(paths[2])), 36)


if __name__ == "__main__":
	unittest.main()
