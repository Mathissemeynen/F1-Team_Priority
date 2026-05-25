"""
scripts/track_aliases.py

Canonical track name mapping.
Multiple RaceNames that refer to the same physical circuit are mapped
to a single canonical name for aggregation purposes (pit loss, SC probability).
The canonical name is the most recent/common FastF1 name for that track.
"""

# Maps any alias -> canonical name
TRACK_ALIASES = {
    # Imola
    'Emilia-Romagna Grand Prix':   'Emilia Romagna Grand Prix',
    'Emilia Romagna Grand Prix':   'Emilia Romagna Grand Prix',

    # Brazil / São Paulo
    'Brazilian Grand Prix':        'São Paulo Grand Prix',
    'São Paulo Grand Prix':        'São Paulo Grand Prix',

    # Mexico
    'Mexican Grand Prix':          'Mexico City Grand Prix',
    'Mexico City Grand Prix':      'Mexico City Grand Prix',

    # Austria (Styrian GP was same track as Austrian GP)
    'Styrian Grand Prix':          'Austrian Grand Prix',
    'Austrian Grand Prix':         'Austrian Grand Prix',

    # Bahrain (Sakhir GP was same track, outer layout)
    # Outer layout has different pit loss/SC profile so keep separate
    'Bahrain Grand Prix':          'Bahrain Grand Prix',
    'Sakhir Grand Prix':           'Sakhir Grand Prix',

    # Silverstone (70th Anniversary same track as British GP)
    '70th Anniversary Grand Prix': 'British Grand Prix',
    'British Grand Prix':          'British Grand Prix',

    # Barcelona (same track 2018-2025, Madrid from 2026)
    'Spanish Grand Prix':          'Spanish Grand Prix',
    'Barcelona-Catalunya Grand Prix': 'Spanish Grand Prix',

    # Nürburgring / Eifel - unique circuit, keep as is
    'Eifel Grand Prix':            'Eifel Grand Prix',

    # All other circuits: identity mapping not needed,
    # unmapped names are kept as-is by the normalise function.
}

def normalise(race_name: str) -> str:
    """Return the canonical track name for aggregation."""
    return TRACK_ALIASES.get(race_name, race_name)
