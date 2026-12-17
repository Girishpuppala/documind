"""Personal OPT / STEM OPT / cap-gap timeline for F-1 students.

Dates are worked out by code, not by a language model: models are unreliable at date
arithmetic, and a wrong deadline here could cost someone their status. Every rule below is
quoted from the USCIS Policy Manual (Volume 2, Part F, Chapter 5), with its page number in the
PDF, so each date on the timeline shows exactly where its rule comes from.
"""

from __future__ import annotations

import calendar
from dataclasses import asdict, dataclass
from datetime import date, timedelta

SECTION = "Volume 2 › Part F › Chapter 5 - Practical Training"

# (page, exact quote) for each rule, copied from the manual's text.
RULES: dict[str, tuple[int, str]] = {
    "opt_window": (479, "A student may apply for post-completion OPT no earlier than 90 days prior to the "
                        "student’s program end date and no later than 60 days after the student’s program end-date."),
    "dso_30": (479, "Within this 150-day window, the student must file a properly completed application no more "
                    "than 30 days after the student’s DSO enters the OPT recommendation into SEVIS."),
    "start_60": (471, "A student may not request a start date that is more than 60 days after the student’s "
                      "program end date."),
    "within_14": (471, "A student must complete all practical training within a 14-month period following the "
                       "completion of study."),
    "twelve_months": (471, "An F-1 student may be authorized up to 12 months of practical training"),
    "unemployment_90": (471, "An F-1 student may not accrue an aggregate of more than 90 days of unemployment "
                             "during the period of post-completion OPT."),
    "unemployment_150": (472, "An F-1 student approved for STEM OPT may not accrue an aggregate of more than 150 "
                              "days of unemployment during a total OPT period."),
    "grace_60": (471, "An F-1 student who has completed an authorized period of post-completion OPT may remain in "
                      "F-1 status for 60 days beyond the EAD expiration date."),
    "stem_window": (479, "A student may apply for a 24-month STEM OPT extension up to 90 days before the "
                         "expiration of the student’s current post-completion OPT EAD and no more than 60 days "
                         "after their DSO enters the STEM OPT recommendation into SEVIS."),
    "stem_start": (476, "The STEM OPT extension begins the day after the initial post-completion OPT expires, not on "
                        "the date of adjudication, and ends 24 months thereafter"),
    "cap_gap": (480, "The “cap-gap” period starts when an F-1 student’s status and employment authorization expires "
                     "and, unless terminated, ends on October 1, the start date of the H-1B cap-subject petition "
                     "filed on their behalf."),
    "cap_gap_unemployment": (481, "Unemployment during the cap-gap automatic extension counts toward the 90-day "
                                  "(post- completion OPT) or 150-day (for STEM OPT extension) cumulative maximum "
                                  "allowed unemployment."),
}


@dataclass
class Milestone:
    key: str
    title: str
    date: str  # ISO date; for a window, the first day
    end: str | None  # for a window, the last day
    detail: str
    page: int
    quote: str
    section: str = SECTION
    estimated: bool = False  # based on an assumed date (e.g. a full 12 months of OPT from the start date)
    status: str = ""  # "past", "now" (today falls in the window), "upcoming"
    days_away: int | None = None  # from today to the date (or to the end, for a window you're in)


def add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def opt_timeline(program_end: date, *, stem: bool = False, opt_start: date | None = None,
                 opt_end: date | None = None, dso_recommendation: date | None = None,
                 h1b_start_year: int | None = None, today: date | None = None) -> list[Milestone]:
    """Every OPT date that follows from the person's own dates, in date order."""
    today = today or date.today()
    out: list[Milestone] = []

    def add(key: str, title: str, start: date, detail: str, end: date | None = None, estimated: bool = False):
        page, quote = RULES[key]
        out.append(Milestone(key, title, start.isoformat(), end.isoformat() if end else None, detail, page, quote,
                             estimated=estimated))

    add("opt_window", "Apply for post-completion OPT", program_end - timedelta(days=90),
        "File Form I-765 between 90 days before and 60 days after your program end date.",
        end=program_end + timedelta(days=60))
    if dso_recommendation:
        add("dso_30", "Deadline after your DSO's recommendation", dso_recommendation + timedelta(days=30),
            "File within 30 days of the date your DSO entered the OPT recommendation in SEVIS (and still inside "
            "the window above).")
    add("start_60", "Latest OPT start date you can request", program_end + timedelta(days=60),
        "Your requested OPT start date can't be more than 60 days after your program end date.")
    limit_14 = add_months(program_end, 14)
    add("within_14", "All post-completion OPT must be done by", limit_14,
        "Practical training has to be completed within 14 months after you finish your studies.")

    # When OPT ends: the EAD end date if known, otherwise a full 12 months from the start (estimated).
    estimated = opt_end is None
    if opt_end is None and opt_start is not None:
        opt_end = min(add_months(opt_start, 12) - timedelta(days=1), limit_14)
    if opt_end is not None:
        add("twelve_months", "Post-completion OPT ends", opt_end,
            "Up to 12 months of OPT. " + ("Estimated as 12 months from your start date; use the end date on your "
                                         "EAD once you have it." if estimated else "The end date on your EAD."),
            estimated=estimated)
        add("unemployment_90" if not stem else "unemployment_150",
            "Unemployment limit starts counting", opt_start or opt_end,
            "From the start of OPT: no more than 90 days of unemployment in total during post-completion OPT."
            if not stem else "From the start of OPT: no more than 150 days of unemployment in total across "
                             "post-completion OPT and the STEM extension.")

    last_ead_end = opt_end
    if stem and opt_end is not None:
        stem_start = opt_end + timedelta(days=1)
        stem_end = add_months(stem_start, 24) - timedelta(days=1)
        add("stem_window", "Apply for the STEM OPT extension", opt_end - timedelta(days=90),
            "File up to 90 days before your post-completion OPT EAD expires (and within 60 days of your DSO's "
            "STEM recommendation).", end=opt_end, estimated=estimated)
        add("stem_start", "STEM OPT extension: 24 months", stem_start,
            "Starts the day after post-completion OPT ends, whenever it's approved, and runs for 24 months.",
            end=stem_end, estimated=estimated)
        last_ead_end = stem_end

    if last_ead_end is not None:
        add("grace_60", "Grace period ends", last_ead_end + timedelta(days=60),
            "You may stay in F-1 status for 60 days after your last EAD expires, to prepare to leave, change "
            "status, transfer or start a new program.", estimated=estimated)

    if h1b_start_year and last_ead_end is not None:
        oct1 = date(h1b_start_year, 10, 1)
        if last_ead_end < oct1:
            add("cap_gap", "Cap-gap: status and work authorization extended to", oct1,
                f"If your employer timely filed an H-1B cap petition for October 1, {h1b_start_year} while you were in "
                f"status, your F-1 status and OPT work authorization are extended until that date. Unemployment "
                f"during the cap-gap still counts toward your limit.", estimated=estimated)

    for m in out:
        if m.key.startswith("unemployment"):  # a rule that applies from that date, not a deadline
            m.status = "past" if date.fromisoformat(m.date) < today else "upcoming"
            m.days_away = None
            continue
        start = date.fromisoformat(m.date)
        end = date.fromisoformat(m.end) if m.end else None
        if end and start <= today <= end:
            m.status, m.days_away = "now", (end - today).days
        elif (end or start) < today:
            m.status, m.days_away = "past", ((end or start) - today).days
        else:
            m.status, m.days_away = "upcoming", (start - today).days
    out.sort(key=lambda m: (m.date, m.key))
    return out


def as_dicts(milestones: list[Milestone]) -> list[dict]:
    return [asdict(m) for m in milestones]
