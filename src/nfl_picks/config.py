import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA = ROOT / "data"
GAMES_PATH = DATA / "games.csv"
GAME_CONTEXT_PATH = DATA / "game_context.csv"
COACH_TIERS_PATH = DATA / "coach_tiers.csv"
TEAM_LOCATIONS_PATH = DATA / "team_locations.csv"
EMAIL_HISTORY_PATH = DATA / "email_history.csv"
WEEKLY_PICKS_PATH = DATA / "weekly_picks.csv"
WEEKLY_STANDINGS_PATH = DATA / "weekly_standings.csv"
PREGAME_GAMES_PATH = DATA / "pregame_games.csv"
PREDICTIONS_PATH = DATA / "predictions.csv"
RESULTS_PATH = DATA / "results.csv"
MODEL_PATH = ROOT / "models" / "nfl_model.joblib"
BIAS_PATH = ROOT / "config" / "personal_biases.json"
API_NINJAS_API_KEY = os.getenv("API_NINJAS_API_KEY")
THE_ODDS_API_KEY = os.getenv("THE_ODDS_API_KEY")
