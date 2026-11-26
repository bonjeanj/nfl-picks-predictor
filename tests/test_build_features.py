import unittest

import numpy as np
import pandas as pd

from nfl_picks.features.build_features import FEATURE_COLUMNS, build_features


class BuildFeaturesTests(unittest.TestCase):
	def test_includes_pregame_context_and_travel_features(self):
		games = pd.DataFrame(
			[
				{
					"season": 2025,
					"week": 1,
					"home_team": "BUF",
					"away_team": "MIA",
					"home_coach": "Coach A",
					"away_coach": "Coach B",
					"home_score": 20,
					"away_score": 17,
					"home_moneyline": -150,
					"away_moneyline": 130,
					"spread_line": -3.5,
					"total_line": 43.5,
					"temp": 48,
					"wind": 12,
					"precipitation": 0.1,
					"roof": "outdoor",
				},
				{
					"season": 2025,
					"week": 2,
					"home_team": "MIA",
					"away_team": "BUF",
					"home_coach": "Coach B",
					"away_coach": "Coach A",
					"home_score": np.nan,
					"away_score": np.nan,
					"home_moneyline": 110,
					"away_moneyline": -120,
					"temperature": 82,
					"wind": 4,
					"roof": "closed dome",
				},
			]
		)
		locations = {
			"BUF": {"latitude": 42.7738, "longitude": -78.7870},
			"MIA": {"latitude": 25.9580, "longitude": -80.2389},
		}

		features = build_features(
			games,
			coach_tiers={"Coach A": 1, "Coach B": 3},
			team_locations=locations,
		)

		self.assertEqual(list(features.columns), FEATURE_COLUMNS)
		self.assertAlmostEqual(features.loc[0, "home_implied_probability"], 0.58, places=3)
		self.assertEqual(features.loc[0, "home_coach_tier"], 1)
		self.assertEqual(features.loc[0, "away_coach_tier"], 3)
		self.assertEqual(features.loc[0, "coach_tier_difference"], 2)
		self.assertEqual(features.loc[0, "temperature"], 48)
		self.assertEqual(features.loc[0, "precipitation"], 0.1)
		self.assertEqual(features.loc[0, "is_dome"], 0)
		self.assertGreater(features.loc[0, "away_travel_miles"], 1000)
		self.assertEqual(features.loc[1, "home_travel_miles"], 0)
		self.assertEqual(features.loc[1, "is_dome"], 1)
		self.assertTrue(np.isnan(features.loc[1, "precipitation"]))

	def test_per_game_tier_overrides_lookup_and_unknown_inputs_stay_missing(self):
		games = pd.DataFrame(
			[
				{
					"season": 2025,
					"week": 1,
					"home_team": "BUF",
					"away_team": "MIA",
					"home_coach": "Coach A",
					"away_coach": "Coach B",
					"home_coach_tier": 2,
					"away_coach_tier": 4,
				}
			]
		)

		features = build_features(games, coach_tiers={"Coach A": 1, "Coach B": 3})

		self.assertEqual(features.loc[0, "home_coach_tier"], 2)
		self.assertEqual(features.loc[0, "away_coach_tier"], 4)
		self.assertTrue(np.isnan(features.loc[0, "away_travel_miles"]))
		self.assertTrue(np.isnan(features.loc[0, "temperature"]))


if __name__ == "__main__":
	unittest.main()
