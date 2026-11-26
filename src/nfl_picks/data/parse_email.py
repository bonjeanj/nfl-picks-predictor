import re

TEAM_CODES = {
	"ari": "ARI",
	"atl": "ATL",
	"bal": "BAL",
	"buf": "BUF",
	"car": "CAR",
	"chi": "CHI",
	"cin": "CIN",
	"cle": "CLE",
	"dal": "DAL",
	"den": "DEN",
	"det": "DET",
	"gb": "GB",
	"hou": "HOU",
	"ind": "IND",
	"jax": "JAX",
	"jac": "JAX",
	"kc": "KC",
	"lac": "LAC",
	"lar": "LA",
	"la": "LA",
	"lv": "LV",
	"lvr": "LV",
	"oak": "LV",
	"sd": "LAC",
	"stl": "LA",
	"mia": "MIA",
	"min": "MIN",
	"ne": "NE",
	"no": "NO",
	"nyg": "NYG",
	"nyj": "NYJ",
	"phi": "PHI",
	"pit": "PIT",
	"sea": "SEA",
	"sf": "SF",
	"tb": "TB",
	"ten": "TEN",
	"was": "WAS",
	"wsh": "WAS",
	"wft": "WAS",
}

TEAM_ALIASES = {
	"Arizona Cardinals": ("cardinals", "arizona"),
	"Atlanta Falcons": ("falcons", "atlanta"),
	"Baltimore Ravens": ("ravens", "baltimore"),
	"Buffalo Bills": ("bills", "buffalo"),
	"Carolina Panthers": ("panthers", "carolina"),
	"Chicago Bears": ("bears", "chicago"),
	"Cincinnati Bengals": ("bengals", "cincinnati"),
	"Cleveland Browns": ("browns", "cleveland"),
	"Dallas Cowboys": ("cowboys", "dallas"),
	"Denver Broncos": ("broncos", "denver"),
	"Detroit Lions": ("lions", "detroit"),
	"Green Bay Packers": ("packers", "green bay"),
	"Houston Texans": ("texans", "houston"),
	"Indianapolis Colts": ("colts", "indianapolis"),
	"Jacksonville Jaguars": ("jaguars", "jags", "jacksonville"),
	"Kansas City Chiefs": ("chiefs", "kansas city"),
	"Los Angeles Chargers": ("chargers", "la chargers", "san diego chargers"),
	"Los Angeles Rams": ("rams", "la rams", "st louis rams"),
	"Las Vegas Raiders": ("raiders", "vegas"),
	"Miami Dolphins": ("dolphins", "miami"),
	"Minnesota Vikings": ("vikings", "minnesota"),
	"New England Patriots": ("patriots", "new england"),
	"New Orleans Saints": ("saints", "new orleans"),
	"New York Giants": ("giants", "ny giants"),
	"New York Jets": ("jets", "ny jets"),
	"Philadelphia Eagles": ("eagles", "philadelphia"),
	"Pittsburgh Steelers": ("steelers", "pittsburgh"),
	"Seattle Seahawks": ("seahawks", "seattle"),
	"San Francisco 49ers": ("49ers", "niners", "san francisco"),
	"Tampa Bay Buccaneers": ("buccaneers", "buccs", "bucs", "tampa bay"),
	"Tennessee Titans": ("titans", "tennessee"),
	"Washington Commanders": (
		"commanders",
		"washington",
		"redskins",
		"football team",
	),
}

_TEAM_NAME_CODES = {
	"Arizona Cardinals": "ARI",
	"Atlanta Falcons": "ATL",
	"Baltimore Ravens": "BAL",
	"Buffalo Bills": "BUF",
	"Carolina Panthers": "CAR",
	"Chicago Bears": "CHI",
	"Cincinnati Bengals": "CIN",
	"Cleveland Browns": "CLE",
	"Dallas Cowboys": "DAL",
	"Denver Broncos": "DEN",
	"Detroit Lions": "DET",
	"Green Bay Packers": "GB",
	"Houston Texans": "HOU",
	"Indianapolis Colts": "IND",
	"Jacksonville Jaguars": "JAX",
	"Kansas City Chiefs": "KC",
	"Los Angeles Chargers": "LAC",
	"Los Angeles Rams": "LA",
	"Las Vegas Raiders": "LV",
	"Miami Dolphins": "MIA",
	"Minnesota Vikings": "MIN",
	"New England Patriots": "NE",
	"New Orleans Saints": "NO",
	"New York Giants": "NYG",
	"New York Jets": "NYJ",
	"Philadelphia Eagles": "PHI",
	"Pittsburgh Steelers": "PIT",
	"Seattle Seahawks": "SEA",
	"San Francisco 49ers": "SF",
	"Tampa Bay Buccaneers": "TB",
	"Tennessee Titans": "TEN",
	"Washington Commanders": "WAS",
}

_NAME_TO_CODE = {}
for _alias, _code in TEAM_CODES.items():
	_NAME_TO_CODE[re.sub(r"[^a-z0-9]", "", _alias)] = _code
for _team_name, _aliases in TEAM_ALIASES.items():
	_code = _TEAM_NAME_CODES[_team_name]
	for _alias in (_team_name, *_aliases):
		_NAME_TO_CODE[re.sub(r"[^a-z0-9]", "", _alias.casefold())] = _code

_DAY_TIME = re.compile(r"^\s*(?:Mo|Tu|We|Th|Fr|Sa|Su)\s*\d{1,2}\b", re.IGNORECASE)
_SLOT_PREFIX = re.compile(r"^\s*((?:Mo|Tu|We|Th|Fr|Sa|Su)\s*\d{1,2})\s*_+\s*", re.IGNORECASE)
_STANDING = re.compile(
	r"(?<!\S)(\d+)\s+([A-Za-z][A-Za-z .'-]*?)\s+(\d+)\s+(\d+)\s+(\d{1,3})%"
)


def normalize_team(name):
	"""Resolve a common team name, nickname, or abbreviation to a data code."""
	key = re.sub(r"[^a-z0-9]", "", name.casefold())
	if key not in _NAME_TO_CODE:
		raise ValueError(f"Unknown NFL team name: {name!r}")
	return _NAME_TO_CODE[key]


def parse_email(email_text):
	"""Extract game matchups and the weekly/overall standings from a pool email."""
	matchups = []
	standings = []
	standing_week = None

	for line in email_text.splitlines():
		week_match = re.search(r"\bWeek\s+(\d+)\b", line, re.IGNORECASE)
		if week_match and standing_week is None:
			standing_week = int(week_match.group(1))

		if "@" in line:
			left, right = line.split("@", 1)
			slot_match = _SLOT_PREFIX.match(left)
			has_schedule_marker = bool(slot_match or "_" in line)
			if slot_match:
				slot = re.sub(r"\s+", "", slot_match.group(1))
				left = left[slot_match.end() :]
			else:
				slot = ""
			away_name = left.strip(" \t_")
			home_name = right.strip(" \t_")
			try:
				away_team = normalize_team(away_name)
				home_team = normalize_team(home_name)
			except ValueError:
				if has_schedule_marker or _DAY_TIME.match(left):
					raise
			else:
				matchups.append(
					{
						"slot": slot,
						"away_name": away_name,
						"home_name": home_name,
						"away_team": away_team,
						"home_team": home_team,
					}
				)

		matches = list(_STANDING.finditer(line))
		for index, match in enumerate(matches):
			weeks_won = None
			tail_end = matches[index + 1].start() if index + 1 < len(matches) else len(line)
			tail = line[match.end() : tail_end]
			trailing_number = re.fullmatch(r"\s*(\d+)\s*", tail)
			if trailing_number:
				weeks_won = int(trailing_number.group(1))
			standings.append(
				{
					"standing_type": "weekly" if index == 0 else "overall",
					"standing_week": standing_week if index == 0 else None,
					"rank": int(match.group(1)),
					"player": match.group(2).strip(),
					"wins": int(match.group(3)),
					"losses": int(match.group(4)),
					"win_percent": int(match.group(5)),
					"weeks_won": weeks_won,
				}
			)

	if not matchups:
		raise ValueError("No recognizable NFL matchups found in the email.")
	if len({(game["away_team"], game["home_team"]) for game in matchups}) != len(matchups):
		raise ValueError("The email contains a duplicate matchup.")
	return {
		"matchups": matchups,
		"standings": standings,
		"standings_week": standing_week,
	}
