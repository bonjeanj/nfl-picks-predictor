# NFL Picks

Train a model to predict the home team's win probability for each NFL game. The feature pipeline combines historical team Elo and coach records with betting lines, coach tiers, game-day weather, and estimated team travel.

## Install and run

Requires Python 3.11 or newer.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
nfl-picks fetch
nfl-picks train
nfl-picks predict-week --week 10
```

`fetch` uses `API_NINJAS_API_KEY` to refresh the latest season in `data/games.csv` while preserving older seasons used for training. `train` saves the model to `models/nfl_model.joblib`; `predict-week` predicts unplayed games for the latest season in the data. Use `--season YEAR` to select a season.

For API credentials, copy `.env.example` to `.env` in the repository root and fill in rotated keys. `.env` is git-ignored and loaded automatically; never commit or paste real keys into chat.

## Weekly input, prediction, and result files

Fetch one week with the local API keys:

```sh
nfl-picks fetch
nfl-picks train
nfl-picks fetch-week --season 2026 --week 12
nfl-picks predict-week --season 2026 --week 12
```

`fetch-week` gets NFL schedule/results from API Ninjas, betting markets from The Odds API, and game-day forecasts from ESPN/Open-Meteo. It appends a timestamped pregame snapshot to `data/pregame_games.csv` without scores, creates/updates `data/results.csv` for games already final, and ensures `data/predictions.csv` exists. `fetch` refreshes the latest season from API Ninjas while retaining older game history for training; `predict-week` predicts only games whose kickoff time has not passed and appends the model's pick, home/away probabilities, confidence, and input snapshot ID to `data/predictions.csv`. Prediction requires an existing trained model.

Pregame snapshots keep a history of each fetch; predictions use the latest snapshot per game. Each prediction row also records the exact model feature values, selected feature columns, coach/team names, and applied biases, alongside the `snapshot_id`. This preserves the values used even if you later change coach tiers or other inputs. Coaches are taken from the NFL response when available, otherwise from matching `home_coach`/`away_coach` fields in `data/game_context.csv`. Weather uses the venue forecast; `game_context.csv` can supply wind and precipitation if the feed has no values. Review the saved pregame file for missing fields before relying on a prediction. The pregame, prediction, and result CSVs are git-ignored and remain local.

Run the focused feature tests with:

```sh
python -m unittest discover -s tests
```

## Create a reply to the weekly email

Save the whole message as a plain-text file, then pass the season and the game week explicitly. The `Week 11` standings in an email can refer to the prior week's results, so it is not used to guess the week of the matchups.

```sh
nfl-picks reply --season 2025 --week 12 --email-file data/week-12-email.txt
```

The command resolves common team names and nicknames (including `Niners`), matches the listed games to that season/week in `data/games.csv`, runs the trained model, and prints copyable reply text with each pick and its confidence. It does not send email. You can paste the message into standard input instead of using a file:

```sh
nfl-picks reply --season 2025 --week 12
```

When pasting interactively, press `Ctrl-D` after the final line.

The command stores the original email in `data/email_history.csv`, the current predictions in `data/weekly_picks.csv`, and parsed weekly/overall standings in `data/weekly_standings.csv`. Re-running a week preserves each submitted email while updating that week's picks and standings. These local history files are git-ignored; historical game results remain in `data/games.csv`.

## Training inputs

The downloaded game file supplies results, teams, and available betting lines. The model uses `spread_line`, `total_line`, and `home_moneyline`/`away_moneyline` when available. Moneylines are converted to normalized implied probabilities. Missing moneylines get a neutral 50% probability; missing weather, coach tier, or location inputs remain missing for the model rather than being treated as real measurements.

Add optional files under `data/` to provide data that is not present in the game download:

### `game_context.csv`

One row per game, keyed by `season,week,home_team,away_team`. This file can supply coach names, weather, or neutral-site coordinates; matching context values take precedence over values in `games.csv`.

```csv
season,week,home_team,away_team,home_coach,away_coach,home_coach_tier,away_coach_tier,temperature,wind,precipitation,venue_latitude,venue_longitude
2025,10,BUF,MIA,Sean McDermott,Mike McDaniel,1,2,48,12,0.0,42.7738,-78.7870
```

Weather fields are pregame measurements or forecasts: `temperature` (Fahrenheit), `wind` (mph), and `precipitation` (inches). The builder also recognizes nflverse's `temp` field and a `precip` alias. A roof value containing `dome`, `closed`, or `indoor` sets `is_dome`. Do not include postgame weather observations if the goal is to simulate predictions made before kickoff.

### `coach_tiers.csv`

A tier rank for each coach. Smaller numeric values represent a stronger tier. The current file ranks coaches by their team's 2026 regular-season win percentage through Week 11; coaches with the same percentage share a tier. Coach names and game records come from the public [nflverse games dataset](https://github.com/nflverse/nfldata/blob/master/data/games.csv), which includes `home_coach` and `away_coach`. API Ninjas' games/teams endpoints do not provide head coach names. Refresh these tiers as the season progresses. Historical rankings should reflect what was known at prediction time to avoid look-ahead bias.

```csv
coach,tier
Sean McDermott,1
Mike McDaniel,2
```

For rankings that change by season or week, put `home_coach_tier` and `away_coach_tier` on the matching game row in `game_context.csv`; those per-game values take precedence over this static lookup. `predict-week` applies the matching context at prediction time and saves the resolved tiers in that prediction's feature snapshot. Historical rankings should reflect what was known at prediction time to avoid look-ahead bias.

### `team_locations.csv`

Approximate stadium coordinates used to estimate travel distance. Distances are great-circle miles from each team's stadium to the game venue. For a usual home game, the venue defaults to the home team's stadium; set `venue_latitude` and `venue_longitude` in `game_context.csv` for neutral-site games.

```csv
team,latitude,longitude
BUF,42.7738,-78.7870
MIA,25.9580,-80.2389
```

The feature set includes each team's coach tier, pregame coach win rate and experience, home/away betting probabilities and lines, team Elo difference, weather, dome indicator, and home/away travel miles. Coach names in game data must match `coach_tiers.csv` exactly. You can also edit `data/games.csv` directly when a provider's data is incomplete.

## Personal preferences

Create `config/personal_biases.json` to add small post-model log-odds adjustments for teams or coaches:

```json
{
  "teams": {
    "BUF": 0.2,
    "NE": -0.1
  },
  "coaches": {
    "Example Coach": 0.15
  }
}
```

Positive values favor the team or coach; negative values count against them. These are personal overrides, not learned model weights.
