"""Explicit OTC research session windows, keyed by decision time, with local DST."""
import pandas as pd

# Research conventions, NOT official exchange/broker opening hours or holiday calendars.
DEFINITIONS = {
    'asia_tokyo': {'timezone': 'Asia/Tokyo', 'start_hour': 9, 'end_hour': 18},
    'europe_frankfurt': {'timezone': 'Europe/Berlin', 'start_hour': 8, 'end_hour': 17},
    'london': {'timezone': 'Europe/London', 'start_hour': 8, 'end_hour': 17},
    'new_york': {'timezone': 'America/New_York', 'start_hour': 8, 'end_hour': 17},
}
BASE_FLAGS = [f'session_{name}' for name in DEFINITIONS]
REPORT_FLAGS = BASE_FLAGS + ['session_europe_union', 'session_asia_london_overlap',
                             'session_frankfurt_london_overlap', 'session_london_ny_overlap']


def session_features(index):
    index = pd.DatetimeIndex(index)
    if index.tz is None:
        raise ValueError('Session timestamps must be timezone-aware')
    data = pd.DataFrame(index=index)
    for name, definition in DEFINITIONS.items():
        local = index.tz_convert(definition['timezone'])
        minutes = local.hour*60 + local.minute
        start, end = definition['start_hour']*60, definition['end_hour']*60
        active = (local.dayofweek < 5) & (minutes >= start) & (minutes < end)
        prefix = 'session_' + name
        data[prefix] = active.astype(int)
        data[prefix+'_elapsed_fraction'] = ((minutes-start)/(end-start)).where(active, 0.)
        data[prefix+'_first_hour'] = (active & (minutes < start+60)).astype(int)
        data[prefix+'_last_hour'] = (active & (minutes >= end-60)).astype(int)
    data['session_europe_union'] = ((data.session_europe_frankfurt==1) | (data.session_london==1)).astype(int)
    data['session_asia_london_overlap'] = data.session_asia_tokyo*data.session_london
    data['session_frankfurt_london_overlap'] = data.session_europe_frankfurt*data.session_london
    data['session_london_ny_overlap'] = data.session_london*data.session_new_york
    return data


def session_regimes(data):
    """Exactly one combination per decision row; sums match total test population."""
    return data[BASE_FLAGS].apply(lambda row: '+'.join(name.removeprefix('session_')
        for name in BASE_FLAGS if row[name]==1) or 'outside_defined_sessions', axis=1)


def report_specification():
    return {'windows': DEFINITIONS, 'start_inclusive_end_exclusive': True,
            'timestamp_semantics': 'Decision timestamp: completed H1 end / next H1 start',
            'europe_union': 'Frankfurt OR London; overlapping flags are intentional',
            'independent_session_counts_are_not_additive': True,
            'regime_counts_are_mutually_exclusive': True,
            'weekday_filter': 'Monday-Friday in each session local timezone; no local holiday calendar',
            'frankfurt_proxy': 'Europe/Berlin used for Frankfurt; research window, not Xetra hours'}
