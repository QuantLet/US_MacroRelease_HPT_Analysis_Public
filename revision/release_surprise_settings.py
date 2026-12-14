"""Editable inputs and analysis settings for the release-surprise supplement."""

from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
EVENT_DATA_DIR = PROJECT_DIR.parent / "workflow" / "Event_data"
RELEASE_DATA_DIR = PROJECT_DIR / "Release_surprise_data"
RESULTS_DIR = PROJECT_DIR / "output" / "release_surprise"

# File names, timestamp fields, and release metadata.
VENUE_FILES = {
    "EUREX": ("economic_event_reactions_100ms.pickle", "t3a"),
    "CME": ("ism_reactions_CME.pickle", "ExecID"),
}
SERIES = {
    "ISM MANUFACTURING": ("PMI_Manufacturing.txt", "NAPMPMI Index", "index points"),
    "ISM SERVICES": ("PMI_Service.txt", "NAPMNMI Index", "index points"),
    "NFP": ("NFP.txt", "NFP TCH Index", "thousands of jobs"),
    "FOMC": ("FOMC.txt", "FDTR Index", "percentage points"),
}
PMI = ("ISM MANUFACTURING", "ISM SERVICES")
EUREX_PERIOD_START = "2021-01-01"
TREASURIES = {"ZT", "ZF", "ZN", "TN", "ZB", "UB"}
CME_EQUITY = {"ES", "NQ", "RTY", "YM"}

# Fixed scientific windows in microseconds. The reviewer regressions use 10 and 200 µs.
WINDOWS = (5, 10, 20, 100, 200, 1000, 10000, 100000)
PROFIT_WINDOWS = (10, 50, 100, 200, 500, 1000, 100000)
SHIFTS_US = (-5, -1, 1, 5)
TIMESTAMP_STRESS_US = (-1000, -100, -5, -1, 0, 1, 5, 100, 1000)
TIMESTAMP_JITTER_US = (5, 100, 1000)
FAST_THRESHOLDS_US = (2, 5, 9, 10, 20, 50, 100, 200)
TIMING_BANDS_US = ((0, 10), (10, 200), (200, 1000), (1000, 10000),
                   (10000, 30000), (30000, 100000), (200, 100000))
PRE_BANDS_US = ((0, 10000), (10000, 50000), (50000, 100000))
EUREX_EQUITY = {"FESX", "FESB", "FDAX", "FDXM", "FDXS", "FSMI", "FXXP"}
EUREX_GOVT = {"FGBL", "FGBM", "FGBS", "FGBX", "FOAT", "FBTP", "FBTS"}
CAPTURE_NS = 100_000_000

# Grouping and display coverage. Rerun the supplement if you change these bins.
GROUPS = ("Small", "Middle", "Large")
BOOTSTRAP_DRAWS = 3000
SURPRISE_BIN_STARTS = (0, .25, .5, .75, 1, 1.5)
CURVE_QUANTILES = (.05, .95)
BLS_ARCHIVE = "https://www.bls.gov/bls/news-release/empsit.htm"
ISM_CALENDAR = "https://www.ismworld.org/supply-management-news-and-reports/reports/rob-report-calendar"

# Exact dates from the BLS archive links for reference months April 2019
# through September 2025. The September 2025 release was delayed to November.
NFP_ARCHIVE_DATES = """
11202025 09052025 08012025 07032025 06062025 05022025 04042025 03072025 02072025 01102025 12062024 11012024
10042024 09062024 08022024 07052024 06072024 05032024 04052024 03082024 02022024 01052024 12082023 11032023
10062023 09012023 08042023 07072023 06022023 05052023 04072023 03102023 02032023 01062023 12022022 11042022
10072022 09022022 08052022 07082022 06032022 05062022 04012022 03042022 02042022 01072022 12032021 11052021
10082021 09032021 08062021 07022021 06042021 05072021 04022021 03052021 02052021 01082021 12042020 11062020
10022020 09042020 08072020 07022020 06052020 05082020 04032020 03062020 02072020 01102020 12062019 11012019
10042019 09062019 08022019 07052019 06072019 05032019
""".split()
