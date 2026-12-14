"""Generate manuscript tables from the Draft 3 analysis outputs."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DEST = HERE.parents[1] / "Final_Submission" / "Draft3_tables"
VENUE = {"CME": "CME", "EUREX": "Eurex", "both": "Both"}
SCOPE = {"all": "All", "equity": "Equity index", "government_bond": "Government bond"}
SERIES = {"ISM MANUFACTURING": "Manufacturing", "ISM SERVICES": "Services", "NFP": "NFP", "FOMC": "FOMC"}
OFFSETS = ("-1 minute", "+1 minute", "-1 day", "+1 day", "+7 days")


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def integer(value):
    return f"{int(value):,}"


def bounds(value, low, high, digits=2):
    if pd.isna(value):
        return r"\textemdash"
    result = f"{value:.{digits}f}"
    if pd.notna(low) and pd.notna(high):
        result += rf"\ [{low:.{digits}f}, {high:.{digits}f}]"
    return rf"\({result}\)"


def effect(row, digits=2):
    return bounds(row.effect, row.ci_low, row.ci_high, digits)


def estimate(row, digits=2):
    return bounds(row.estimate, row.ci_low, row.ci_high, digits)


def row_line(row):
    return " & ".join(map(str, row)) + r" \\" + "\n"


def make(name, caption, alignment, headings, rows, note, *, long=False, placement="htbp"):
    heading = "\\toprule\n" + row_line(headings) + "\\midrule\n"
    body = "".join(row_line(row) for row in rows)
    top = rf"\caption{{{caption}}}\label{{tab:{name.replace('_', '-')}}}"
    if long:
        source = (f"{{\\footnotesize\\setlength{{\\tabcolsep}}{{3.5pt}}\n"
                  f"\\begin{{longtable}}{{{alignment}}}\n{top}\\\\\n{heading}"
                  f"\\endfirsthead\n\\multicolumn{{{len(headings)}}}{{l}}{{\\textit{{Table~\\thetable{{}} (continued)}}}}\\\\\n"
                  f"{heading}\\endhead\n\\bottomrule\n"
                  f"\\multicolumn{{{len(headings)}}}{{@{{}}c@{{}}}}{{\\makebox[0pt][c]{{"
                  f"\\parbox{{\\linewidth}}{{\\tabnote{{{note}}}}}}}}}\\\\\n"
                  f"\\endlastfoot\n{body}\\end{{longtable}}\n}}\n")
    else:
        source = (f"\\begin{{table}}[{placement}]\n\\centering\\small\\setlength{{\\tabcolsep}}{{4pt}}\n{top}\n"
                  f"\\begin{{adjustbox}}{{max width=\\linewidth}}\n"
                  f"\\begin{{tabular}}{{{alignment}}}\n{heading}{body}\\bottomrule\n\\end{{tabular}}\n"
                  f"\\end{{adjustbox}}\n\\tabnote{{{note}}}\n\\end{{table}}\n")
    (DEST / f"{name}.tex").write_text(source)


def activity():
    data = read("arrival_scan")
    rows = []
    for venue, period, label in (("CME", "all", "Full period"),
                                 ("EUREX", "all", "Full period"),
                                 ("EUREX", "before 2021", "Before 2021"),
                                 ("EUREX", "from 2021", "From 2021")):
        group = data.loc[data["sample"].eq(f"{venue}: {period}")].set_index("region")
        fixed = group.loc["focal"]
        comparison = group.loc[group.maximizing.ne("fixed")]
        rows.append([VENUE[venue], label, fixed.eligible_dates, integer(fixed.executions),
                     rf"{fixed.dates_with_execution} ({100*fixed.dates_with_execution/fixed.eligible_dates:.0f}\%)",
                     int(group.loc["mirrored", "executions"]), int(group.loc["next", "executions"]),
                     int(comparison.executions.max()), int(comparison.dates_with_execution.max())])
    make("arrival_scan", "Execution counts and active dates in the first ten microseconds after ISM releases", "llrrrrrrr",
         ["Venue", "Period", "Dates", "Records", "Active dates", "Mirror", "Next", "Max records", "Max dates"], rows,
         r"On common ISM Manufacturing and Services dates in 2019--2025, Records counts executions in \((0,10\,\us]\) after the scheduled release. Active gives dates with at least one such execution and their share of covered dates. Mirror and Next count executions in the preceding and following ten microseconds. The last two columns maximize records and active dates separately over all ten-microsecond windows within 100 ms on either side of release that do not overlap the focal interval.")
    mirror_labels = {"0–10 us":r"\(0\)--\(10\,\us\)", "0–100 us":r"\(0\)--\(100\,\us\)",
                     "1000–10000 us":r"\(1\)--\(10\,\ms\)"}
    rows = [[VENUE[r.venue], mirror_labels[r.window], r.pre_dates, r.post_dates,
             integer(r.pre_records), integer(r.post_records)] for r in read("mirrored").itertuples()
            if r.window in mirror_labels]
    make("mirrored", "Trading before and after the scheduled release on common ISM dates", "llrrrr",
         ["Venue", "Absolute delay", "Pre dates", "Post dates", "Pre records", "Post records"], rows,
         r"Pre and Post count executions at the indicated absolute distance before and after the scheduled ISM release. A date is active if it has at least one execution in that window. Each venue has the same 142 covered dates. The 1--10 ms comparison excludes the millisecond closest to release.")
    rows = []
    for (year, series), block in read("annual").groupby(["year", "release"]):
        block = block.set_index("venue")
        rows.append([year, SERIES[series], block.at["CME", "dates"], block.at["CME", "active"],
                     block.at["CME", "records"], block.at["EUREX", "active"], block.at["EUREX", "records"]])
    make("annual", "Annual recurrence in the first ten microseconds", "llrrrrr",
         ["Year", "ISM series", "Common dates", "CME active", "CME records", "Eurex active", "Eurex records"], rows,
         r"Common dates are scheduled releases observed at both venues. Active counts dates with at least one execution in \((0,10\,\us]\) after release. Records counts all executions in that interval, so several records can come from one active date.")
    rows = [(VENUE[r.venue], SERIES[r.release], r.releases, r.matched, r.nonzero,
             f"{r.count_10us}/{r.active_10us}", integer(r.count_100us), integer(r.count_1ms),
             f"{integer(r.count_100ms)}/{r.active_100ms}", f"{r.notional_m:.1f}")
            for r in read("release_levels").itertuples()]
    make("families", "Execution activity across release families", "llrrrrrrrr",
         ["Venue", "Release", "Covered", "Matched", "Nonzero", r"\(10\,\us\)", r"\(100\,\us\)",
          r"\(1\,\ms\)", r"\(100\,\ms\)", "Notional"], rows,
         r"Covered counts scheduled releases in the venue sample. Matched counts releases with verified survey surprises, and Nonzero counts surprises different from zero. Horizon columns cumulate executions after release. At ten microseconds and 100 milliseconds, the number after the slash counts active dates. Notional is the mean per covered release in the first 100 ms, including zeros, in USD millions at CME and EUR millions at Eurex. Manufacturing and Services are the two ISM series, NFP is nonfarm payrolls, and FOMC is the Federal Open Market Committee rate decision.")

    families = read("release_levels")
    rows = [[VENUE[r.venue], SERIES[r.release], r.releases, r.marked_dates,
             f"{r.mean_markout_bps:.2f}"] for r in families.itertuples()]
    make("family_markouts","Gross execution markouts across release families","llrrr",
         ["Venue", "Series", "Covered", "Marked", "Mean gross markout (bp)"], rows,
         r"For executions in the first 100 ms after each release, the gross ten-second markout equals 10,000 times total signed monetary markout divided by marked notional in the venue currency (USD at CME and EUR at Eurex). Positive values favor the aggressor. Marked counts dates with a usable mark. The reported mean weights those dates equally.")
    comparisons = read("release_comparisons")
    comparisons = comparisons.loc[comparisons["sample"].isin(["NFP", "FOMC"])
                                   & comparisons.formula.str.endswith(" + abs_surprise_sd")
                                   & comparisons.outcome.isin(["count_100ms", "notional_m_100ms",
                                                               "markout_bps_100ms"])]
    rows = []
    for (venue, release), group in comparisons.groupby(["venue", "sample"], sort=False):
        counts = group.set_index("outcome").loc["count_100ms"]
        notional = group.set_index("outcome").loc["notional_m_100ms"]
        marks = group.set_index("outcome").loc["markout_bps_100ms"]
        rows.append([VENUE[venue], release, counts.events_used, effect(counts, 1),
                     effect(notional, 1), marks.events_used, effect(marks, 2)])
    make("family_adjusted", "Execution outcomes for payroll and policy releases relative to ISM", "llrrrrr",
         ["Venue", "Series", "Releases", r"Count (\%)", r"Notional (\%)", "Marked", "Markout (bp)"], rows,
         "Each row compares the indicated release series with both ISM series at the same venue in the positive 100 ms window. PPML estimates expected counts and native-currency notional levels, with zeros retained. The linear markout model uses releases with eligible marks. All estimates control for year and absolute standardized surprise. Brackets give 95 percent intervals clustered by calendar date.")


def calendar():
    scans = read("arrival_scan")
    periods = {"all": "Full period", "before 2021": "Before 2021", "from 2021": "From 2021"}
    rows = []
    for r in read("calendar_recurrence").itertuples():
        rows.append([periods[r.period], r.release_dates, f"{r.release_records}/{r.release_active}",
                     r.paired_dates, f"{r.paired_release_records}/{r.paired_release_active}",
                     r.control_anchors, r.zero_control_anchors, f"{r.control_records}/{r.control_active}"])
    make("placebo", "First-ten-microsecond executions at Eurex releases and calendar controls", "lrrrrrrr",
         ["Period", "Common dates", "Release", "Matched dates", "Matched release", "Anchors", "Zero-trade anchors", "Controls"], rows,
         r"Controls shift the scheduled ISM release by one minute or one day in either direction, or by seven days forward. Release, Matched release, and Controls give executions/active release dates in \((0,10\,\us]\) after the respective anchor. Release includes all 142 common dates. Matched dates have at least one screened calendar anchor. Controls pool every such anchor, and each original release date counts once for recurrence. Zero-trade anchors are observed captures with no executions in the focal interval. Two common release dates have no shifted captures and enter only the release columns.")

    rows = []
    data = scans.set_index(["sample", "region", "maximizing"])
    for period, label in periods.items():
        for offset in OFFSETS:
            sample = f"{offset}: common {period}"
            release = data.loc[(f"Release {sample}", "focal", "fixed")]
            control = data.loc[(sample, "focal", "fixed")]
            rows.append([label, offset, int(control.eligible_dates),
                         f"{int(release.executions)}/{int(release.dates_with_execution)}",
                         f"{int(control.executions)}/{int(control.dates_with_execution)}",
                         data.at[(sample, "whole scan", "trades"), "executions"],
                         data.at[(sample, "whole scan", "dates"), "dates_with_execution"]])
    make("calendar_maxima","Offset-specific Eurex calendar comparisons on common ISM dates","llrrrrr",
         ["Period", "Offset", "Pairs", "Release", "Control", "Max records", "Max dates"], rows,
         r"Offset measures calendar time from the scheduled release. Release and Control give records/active dates in \((0,10\,\us]\) on the same pairs. Pairs include observed zeros. For each offset the scan moves a ten-microsecond window across the full two-sided control capture. The record and date maxima can occur in different windows.")
    pairs = read("control_pairs")
    post = pairs.loc[pairs.cohort.eq("offset-specific") & pairs.actual_slice.eq("100ms")
                     & pairs.control_slice.eq("100ms")]
    rows = []
    for offset in OFFSETS:
        cells = post.loc[post.offset.eq(offset)].set_index("unit")
        count = cells.loc["count"]
        notional = cells.loc["notional_m"]
        marks = cells.loc["markout_bps"]
        rows.append([offset,count.dates_used,estimate(count),estimate(notional),marks.dates_used,estimate(marks)])
    make("calendar_economics", "Post-anchor execution outcomes net of Eurex calendar controls", "lrrrrr",
         ["Offset","Pairs","Records",r"EUR millions","Mark pairs","Markout (bp)"],rows,
         r"For each ISM date, subtract the outcome in the 100 ms after the shifted anchor from the outcome in the 100 ms after release. Cells report the mean paired difference and its 95 percent date-bootstrap interval. Counts and EUR notional include observed zeros. Gross ten-second markout is measured in basis points on dates with marks at both anchors.")
    rows = []
    pre = pairs.loc[pairs.actual_slice.eq("pre") & pairs.unit.isin(["count", "notional_m"])]
    for (cohort, offset), block in pre.groupby(["cohort", "offset"], sort=False):
        if cohort == "five-way later common":
            continue
        values = block.set_index(["control_slice", "unit"])
        rows.append(["Own pairs" if cohort == "offset-specific" else "Shared",
                     offset, int(values.dates_used.iloc[0]),
                     *[estimate(values.loc[(slice_, unit)]) for unit in ("count", "notional_m")
                       for slice_ in ("pre", "100ms")]])
    make("calendar_pre", "Executions before the ISM release net of Eurex calendar controls", "llrrrrr",
         ["Cohort", "Offset", "Dates", "Count vs. pre", "Count vs. post",
          "EURm vs. pre", "EURm vs. post"], rows,
         "Each cell subtracts the mean execution count or euro-denominated notional in the 100 ms before or after a shifted anchor from the mean in the 100 ms before release. Own pairs are screened separately by offset. Shared uses the 88 five-way dates. Means include zeros. Brackets give 95 percent paired date-bootstrap intervals.")


def surprise():
    outcomes = {
        "notional_m_100us": r"Expected notional (\%)",
        "markout_bps_100us": "Gross markout (bp)",
        "arrival_10us": r"Arrival by \(10\,\us\) (pp)",
        "log_capped": r"Geometric capped delay (\%)",
    }
    data = read("surprise_primary").set_index(["venue", "outcome"])
    rows = []
    for metric, label in outcomes.items():
        cell = [label]
        for venue in ("CME", "EUREX"):
            r = data.loc[(venue, metric)]
            cell.extend([effect(r), f"{r.events_used}", (r"$<0.001$" if r.holm_p < .001 else f"{r.holm_p:.3f}")])
        rows.append(cell)
    make("surprise", "Execution outcomes and the magnitude of the ISM surprise", "lrrrrrr",
         ["Outcome", "CME", r"\(n\)", r"Holm \(p\)", "Eurex", r"\(n\)", r"Holm \(p\)"], rows,
         r"Each estimate is the association with a one-standard-deviation increase in distance from consensus, controlling for ISM series and year. Arrival is measured in percentage points (pp). Expected native-currency notional and gross ten-second markout use entries by \(100\,\us\). First-execution delay is capped at 100 ms, including releases with no execution. Each \(n\) counts releases in that fit. Brackets give 95 percent date-clustered intervals. Holm adjusts the eight primary \(p\)-values. All 14 Eurex releases in 2019 have zero early notional and drop out of that fit.")
    rows = []
    for key, block in read("surprise_bins").groupby("bin", sort=False):
        counts = block.pivot(index="measure", columns="venue", values="n")
        rows.append([key.replace("–","--").replace("≥",r"\(\geq\)"),
                     *[int(counts.at[m,v]) for v in ("CME","EUREX")
                       for m in ("arrival_10us","notional_m_100us","markout_bps_100us")]])
    make("surprise_bins", "Number of announcements in each surprise bin", "lrrrrrr",
         ["SD range", "CME arrival", "CME value", "CME marks", "Eurex arrival", "Eurex value", "Eurex marks"],
         rows, r"Bins measure the absolute ISM surprise in standard deviations of the signed surprise for that series. Each bin includes its lower bound. Arrival by \(10\,\us\) and notional by \(100\,\us\) include covered releases with zero executions. The markout requires an entry by \(100\,\us\) with a usable ten-second price.")
    checks = read("surprise_robustness")
    keep = checks.loc[checks.scope.eq("all") & checks.outcome.isin(["notional_m_100us","markout_bps_100us",
                        "complete_bps_100us","notional_m_1ms","markout_bps_1ms"])]
    rows = []
    for r in keep.itertuples():
        label = SERIES.get(r.sample, r.sample)
        if r.sample == "asymmetric slopes":
            label = f"{r.term.capitalize()} surprise"
        label = label.replace("100 retained reaction records", "At least 100 reaction records")
        window = r"\(1\,\ms\)" if r.outcome.endswith("_1ms") else r"\(100\,\us\)"
        rows.append([VENUE[r.venue], label, window, "Notional" if "notional" in r.outcome else "Markout",
                     r.events_used, effect(r)])
    make("surprise_checks", "ISM surprise coefficients across samples, currencies, and entry windows", "lllrrr",
         ["Venue", "Sample or specification", "Window", "Outcome", "Releases", r"Effect and 95\% interval"],
         rows, r"Each slope measures a one-standard-deviation increase in ISM surprise magnitude. Notional effects are percentage changes in expected notional (Poisson pseudo-maximum likelihood). Gross ten-second markout slopes are in basis points on dates with usable marks. Positive and negative slopes come from one regression with separate terms on the two sides of consensus. Brackets give 95 percent date-clustered intervals.", long=True)
    rows = []
    for (venue, shift), block in read("clock_shifts").groupby(["venue","shift_us"]):
        if shift not in (-1000,-100,0,100,1000):
            continue
        by = block.set_index("outcome")
        rows.append([VENUE[venue], shift,
                     *[cell for outcome in ("arrival_10us","notional_m_100us","markout_bps_100us")
                       for cell in (effect(by.loc[outcome],1), by.at[outcome,"events_used"])]])
    make("clock_shifts","Surprise coefficients when the scheduled release time is shifted","lrrrrrrr",
         ["Venue", r"Shift (\us)", "Arrival (pp)", r"\(n\)", r"Notional (\%)", r"\(n\)",
          "Markout (bp)", r"\(n\)"], rows,
         r"For each shift, remeasure outcomes on the 142 common ISM dates. A positive shift moves the origin later. Slopes give the association with a one-standard-deviation increase in absolute surprise for arrival by \(10\,\us\), expected notional by \(100\,\us\), and gross ten-second markout on those early entries. Each \(n\) counts eligible observations after outcome-specific exclusions. A dash indicates insufficient coverage or variation. Brackets give 95 percent date-clustered intervals.")


def direction():
    data = read("direction")
    period_split = data["sample"].isin(["common before 2021", "common from 2021",
                                        "before 2021", "from 2021"])
    duplicate_cme = data.venue.eq("CME") & data["sample"].eq("venue ISM")
    data = data.loc[(~period_split | data.venue.eq("EUREX")) & ~duplicate_cme]
    labels = {"common ISM":"Full common", "common before 2021":"Before 2021",
              "common from 2021":"From 2021", "venue ISM":"Venue ISM",
              "all":"Full common", "before 2021":"Before 2021", "from 2021":"From 2021"}
    rows = []
    for r in data.loc[data.stratum.eq("all")].itertuples():
        rows.append([VENUE[r.venue], labels.get(r.sample,r.sample), r.covered, r.matched, r.eligible_dates,
                     r.all_active, r.active_dates, r.matching_direction,
                     bounds(100*r.share,100*r.ci_low,100*r.ci_high,1)])
    make("direction","Early government-bond flow and the sign implied by surprise","llrrrrrrr",
         ["Venue", "Panel", "Covered", "Matched", "Nonzero", "Active", "Eligible", "Agree", r"Percent [95\% CI]"],
         rows, r"Covered counts scheduled releases, Matched counts verified surprises, and Nonzero excludes surprises equal to zero. Active counts dates with a government-bond execution in \((0,10\,\us]\). Eligible dates satisfy both the active and nonzero criteria. Agree counts net aggressive selling after an above-consensus reading or net buying after a below-consensus reading, measured by notional. Percent is Agree divided by Eligible, with a 95 percent Wilson interval. Both requires activity and agreement at each venue. A dash indicates zero eligible dates.")
    rows = []
    for r in data.loc[data["sample"].str.startswith("common") & data.stratum.ne("all")].itertuples():
        rows.append([VENUE[r.venue], labels[r.sample], SERIES.get(r.stratum,r.stratum.capitalize()),
                     r.eligible_dates,r.active_dates,r.matching_direction,
                     bounds(100*r.share,100*r.ci_low,100*r.ci_high,1)])
    make("direction_strata","Early flow by ISM series, period, and surprise sign","lllrrrr",
         ["Venue","Period","Stratum","Nonzero","Active","Agree",r"Percent [95\% CI]"],rows,
         r"Each row counts common ISM dates in its stratum. Nonzero requires a nonzero matched surprise. Active also requires a government-bond execution in \((0,10\,\us]\). Agreement means net selling by aggressive notional after an above-consensus reading or net buying after a below-consensus reading. Percent is Agree divided by Active, with a 95 percent Wilson interval. Series and sign give separate breakdowns of the same dates.",long=True)
    signed = read("signed_flow")
    signed = signed.loc[~signed.active_only & signed.outcome.eq("imbalance_pp")
                        & (signed.period.eq("all") | signed.venue.eq("EUREX"))]
    panels = [("CME", "all", "CME, full period"), ("EUREX", "all", "Eurex, full period"),
              ("EUREX", "from 2021", "Eurex, from 2021")]
    headings = [r"Delay (\us)", r"Shift (\us)"]
    for venue, period, label in panels:
        counts = signed.loc[signed.venue.eq(venue) & signed.period.eq(period), "events_used"].unique()
        n, = counts
        headings.append(f"{label} ({n})")
    rows = []
    for (window, shift), block in signed.groupby(["window", "shift_us"], sort=False):
        estimates = block.set_index(["venue", "period"])
        limits = window.strip("()").replace(", ", "--")
        rows.append([limits, shift, *[effect(estimates.loc[venue, period]) for venue, period, _ in panels]])
    make("signed_reg", "Signed surprise slopes for government-bond flow", "lrrrr", headings, rows,
         r"The outcome is aggressive buy minus sell notional as a percentage of total aggressive government-bond notional, with zero assigned to inactive dates. Cells give the signed standardized surprise coefficient in percentage points, controlling for absolute surprise, ISM series, and year. Delay is measured from the shifted origin. A positive shift moves the origin later. Headings give release counts. Brackets give 95 percent date-clustered intervals.")


def economics():
    econ = read("entry_markouts")
    rows = []
    for r in econ.loc[econ.window.isin(["100us","late"])].itertuples():
        rows.append([VENUE[r.venue],SCOPE[r.scope],"Early" if r.window=="100us" else "Later",
                     integer(r.records),r.marked_dates,r.complete_dates,f"{r.notional_m:.1f}",
                     bounds(r.pooled_bps,r.pooled_ci_low,r.pooled_ci_high)])
    make("markouts","Gross ten-second returns by entry window on common ISM dates","lllrrrrr",
         ["Venue","Group","Entry","Records","Marked","Complete","Notional",r"Pooled bp [95\% CI]"],rows,
         r"Early entries occur in \((0,100\,\us]\) and later entries in \((100\,\us,100\,\ms]\). Records counts executions in all selected currencies. Financial columns use USD trades at CME and EUR trades at Eurex. Marked counts dates with at least one usable ten-second mark. Complete requires marks on all eligible entries that date. Notional averages millions per release over all 142 dates, including zeros. Pooled markout is 10,000 times aggregate gross signed markout divided by aggregate marked notional. Positive values favor the aggressor. Intervals resample release dates.")
    rows = []
    for r in read("surprise_groups").loc[lambda d: d.outcome.isin(["notional_m_100us","markout_bps_100us"])].itertuples():
        rows.append([VENUE.get(r.venue,r.venue),SCOPE[r.scope],"Notional" if r.outcome.startswith("notional") else "Markout",
                     r.events_used,effect(r)])
    make("group_surprise","Surprise slopes in matched futures groups","lllrr",
         ["Venue","Group","Outcome","Releases",r"Effect and 95\% interval"],rows,
         r"Effects are per one-standard-deviation increase in absolute ISM surprise on common release dates, controlling for year and series. Expected notional by \(100\,\us\) is measured in percent, and gross ten-second markout on those entries in basis points. The paired regression uses the within-date CME-minus-Eurex markout and requires marks at both venues. Brackets give 95 percent date-clustered intervals.")
    selected = read("paired_outcomes").loc[lambda d:d.comparison.eq("CME minus Eurex")].dropna(subset="estimate")
    metrics = {"markout_bps_100us":"Early markout (bp)", "markout_bps_late":"Later markout (bp)",
               "count_100us":"Count, 100 microseconds", "count_100ms":"Count, 100 milliseconds",
               "arrival_10us":"Arrival, 10 microseconds (pp)", "delay_10us":"First delay (microseconds)",
               "notional_m_100us":"Notional by 100 microseconds (EURm)", "notional_m_100ms":"Notional by 100 ms (EURm)"}
    rows = [[SCOPE[r.scope],metrics[r.outcome],r.dates_used,estimate(r)] for r in selected.itertuples()]
    make("group_pairs","Date-paired CME-minus-Eurex execution outcomes","llrr",
         ["Group","Outcome","Paired dates",r"Difference and 95\% interval"],rows,
         r"Each estimate averages within-date CME-minus-Eurex differences on common ISM releases. Arrival is the percentage-point difference in the share of dates active by \(10\,\us\). First delay requires both venues to be active by that cutoff. Early and later gross ten-second markouts use entries in \((0,100\,\us]\) and \((100\,\us,100\,\ms]\), respectively, with marks at both venues. Monetary differences use EUR-equivalent millions. Brackets give 95 percent paired date-bootstrap intervals.",long=True)
    if (RESULTS / "event_panel.csv.gz").exists():
        panel = pd.read_csv(RESULTS / "event_panel.csv.gz", low_memory=False)
        groups = panel.loc[panel.common & panel.release.isin(["ISM MANUFACTURING", "ISM SERVICES"])
                           & panel.scope.ne("all") & panel.money.eq("native")]
        rows = []
        for (venue, group), frame in groups.groupby(["venue", "scope"]):
            rows.append([VENUE[venue], SCOPE[group], int(frame.count_10us.gt(0).sum()),
                         integer(frame.count_10us.sum()), integer(frame.count_100us.sum()),
                         integer(frame.count_100ms.sum()), f"{frame.notional_m_100us.mean():.1f}",
                         f"{frame.notional_m_100ms.mean():.1f}"])
    else:
        rows = [[VENUE[r.venue], SCOPE[r.scope], r.active, integer(r.count_10us),
                 integer(r.count_100us), integer(r.count_100ms), f"{r.notional_100us:.1f}",
                 f"{r.notional_100ms:.1f}"] for r in read("group_levels").itertuples()]
    make("group_levels", "Execution activity in matched futures groups", "llrrrrrr",
         ["Venue", "Group", r"Active dates \(10\,\us\)", r"Records \(10\,\us\)",
          r"Records \(100\,\us\)", r"Records \(100\,\ms\)", r"Value \(100\,\us\)",
          r"Value \(100\,\ms\)"], rows,
         "Each row uses the same 142 common ISM dates. Records include every selected currency. Value is mean executed notional per release in USD millions at CME and EUR millions at Eurex. A release without a trade contributes zero.")
    continuation = read("price_continuation")
    rows = []
    for r in continuation.itertuples():
        rows.append([VENUE[r.venue],SCOPE.get(r.scope,"Both"),r.early_end_us,r.initial_price_anchor,
                     f"{r.train_dates}/{r.train_contract_rows}",f"{r.test_dates}/{r.test_contract_rows}",
                     bounds(r.oos_r2_pct,r.oos_r2_ci_low_pct,r.oos_r2_ci_high_pct,1)])
    make("continuation","Chronological linear executed-price continuation","llrlrrr",
         ["Venue","Scope",r"Early (\us)","Anchor","Train","Test",r"Test \(R^2\) (\%)"],rows,
         r"Train and Test report distinct release dates/contract observations through 2020 and from 2021, respectively. Early measures the cutoff in microseconds. The target is the price change from the first to last eligible execution after the cutoff through 100 ms. Positive test scores give the percentage reduction in date-weighted mean squared error relative to the training group-mean forecast. Brackets give 95 percent test-date bootstrap intervals. A dash indicates insufficient date coverage or price variation.",long=True)
    rows = []
    for r in continuation.loc[continuation.venue.eq("CME")
                              & continuation.scope.eq("both groups") & continuation.status.eq("ok")].itertuples():
        rows.append([r.early_end_us, r.initial_price_anchor,
                     bounds(r.train_slope, r.train_slope_ci_low, r.train_slope_ci_high, 3),
                     bounds(r.holdout_association, r.holdout_slope_ci_low, r.holdout_slope_ci_high, 3),
                     f"{r.model_rmse_bp:.2f}", f"{r.baseline_rmse_bp:.2f}"])
    make("continuation_fit", "Early price changes and subsequent CME returns through 100 milliseconds",
         "rlrrrr", [r"Early (\us)", "Anchor", "Training slope", "Test association",
                    "Fit RMSE", "Mean RMSE"], rows,
         r"Slopes give the later price change through 100 ms in basis points per basis point of early price change, with product-group intercepts and equal total weight per release. The training fit uses dates through 2020. Test association is a separate descriptive slope from 2021 onward. Brackets give 95 percent date-clustered intervals. Test root mean squared errors (bp) compare the frozen linear forecast with the training group-mean forecast.", placement="H")


def late():
    data = read("late_contrasts")
    rows = []
    for r in read("late_search").itertuples():
        group = {"Equity-index futures": "Equity index", "Government-bond futures": "Government bond",
                 "All selected futures": "All"}[r.group]
        rows.append([group, "Count" if r.metric == "executions" else "EURm",
                     "Ordered" if r.design.startswith("all") else "Adjacent",
                     r.peak_window_ms.replace("–", "--"), f"{r.p_adjusted_within_profile:.4f}",
                     f"{r.p_adjusted_across_group_outcomes:.4f}"
                     if pd.notna(r.p_adjusted_across_group_outcomes) else r"\textemdash"])
    make("late_search", "Search-adjusted tests of the later Eurex concentration", "lllrrr",
         ["Group", "Outcome", "Flanks", "Selected interval (ms)", "Within profile", "Joint"],
         rows, r"On 142 common ISM dates, the search selects the central interval with the largest minimum studentized contrast against its two flanks. Ordered allows gaps between windows. Adjacent requires contiguous flanks. Count is executions and EURm is EUR-equivalent millions per release per millisecond. Within-profile bootstrap p-values allow for interval selection. Joint p-values also account for both outcomes and both product groups. The pooled group lies outside that joint test.")
    base = data.loc[(data.comparison.isin(["central minus flanks","marked","all windows marked","CME minus Eurex"]))
                    & (data.unit.eq("counts") | (data.unit.eq("native") & data.metric.ne("notional_excess_m"))
                       | (data.unit.eq("EUR equivalent") & data.metric.eq("notional_excess_m")))]
    rows = []
    for r in base.itertuples():
        unit = "Records" if r.unit=="counts" else ("EUR millions" if r.unit=="EUR equivalent" else "bp")
        item = ("All cells marked" if r.comparison=="all windows marked" else
                "Central markout" if r.metric=="center_markout_bps" else
                "Center minus flanks")
        rows.append([VENUE.get(r.venue,"CME -- Eurex"),SCOPE[r.scope],item,unit,r.dates_used,estimate(r)])
    make("late_fixed","Execution activity and gross markouts in the 37--47 ms window","llllrr",
         ["Venue","Group","Outcome","Unit","Dates",r"Estimate [95\% CI]"],rows,
         r"The fixed excess subtracts the mean of the 27--37 and 47--57 ms flanks from the 37--47 ms center. Counts and EUR-equivalent notional include zeros. For gross ten-second markouts (bp), the flank return pools marked notional within date. All cells marked requires marks in all three windows. Central markout uses the center alone. CME minus Eurex pairs the venue estimates on the same dates. Brackets give 95 percent date-bootstrap intervals.",long=True)
    rows = []
    for (offset, panel), block in data.loc[data.comparison.isin(["offset-specific","five-way common"])
                    & data.scope.eq("equity")].groupby(["offset","comparison"],sort=False):
        d = block.set_index(["unit","metric"])
        cnt = d.loc[("counts","count_excess")]
        value = d.loc[("EUR equivalent","notional_excess_m")]
        marks = d.loc[("native","center_markout_bps")]
        rows.append([offset,panel,cnt.dates_used,estimate(cnt),estimate(value),marks.dates_used])
    make("late_controls","Eurex equity fixed-window excess net of calendar controls","llrrrr",
         ["Offset","Panel","Dates","Count difference","EUR millions difference","Mark pairs"],rows,
         r"Excess is the 37--47 ms outcome minus the average of the 27--37 and 47--57 ms outcomes. Each estimate averages release excess minus shifted-anchor excess on matched dates, including zeros. Notional is in EUR-equivalent millions. The shared sample has eligible controls at all five offsets. Mark pairs counts dates with usable central-window EUR marks at both anchors. Brackets give 95 percent paired date-bootstrap intervals.")

    rows = []
    subset = data.loc[data.comparison.eq("offset-specific") & data.unit.eq("native")
                      & data.metric.eq("center_markout_bps")]
    for offset in OFFSETS:
        block = subset.loc[subset.offset.eq(offset)].set_index("scope")
        rows.append([offset, *[cell for scope in ("equity","government_bond") for cell in
                     (block.at[scope,"dates_used"],estimate(block.loc[scope]))]])
    make("late_control_marks","Central-window gross markouts versus shifted anchors","lrrrr",
         ["Offset","Equity pairs","Equity (bp)","Bond pairs","Bond (bp)"],rows,
         r"Each estimate is the average release-minus-control difference in gross ten-second markout for Eurex entries 37--47 ms after the respective anchor, in basis points. Pairs counts dates with usable EUR marks at both anchors. Brackets give 95 percent paired date-bootstrap intervals when at least ten dates qualify.")


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    activity()
    calendar()
    surprise()
    direction()
    economics()
    late()


if __name__ == "__main__":
    main()
