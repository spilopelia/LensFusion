"""Display-only full SLACS lens names from verified catalogue metadata.

The literature reference table supplies 37 names; SLACS0841 comes from
`data/metadata/slacs_gold_physical_redshifts.txt`.  Never infer a suffix
from an internal system ID.  These labels do not alter saved identities.
"""

SLACS_DISPLAY_NAMES = {
    'slacs0008': 'J0008-0004',
    'slacs0029': 'J0029-0055',
    'slacs0157': 'J0157-0056',
    'slacs0216': 'J0216-0813',
    'slacs0252': 'J0252+0039',
    'slacs0330': 'J0330-0020',
    'slacs0728': 'J0728+3835',
    'slacs0737': 'J0737+3216',
    'slacs0822': 'J0822+2652',
    'slacs0841': 'J0841+3824',  # Verified in data/metadata/slacs_gold_physical_redshifts.txt
    'slacs0903': 'J0903+4116',
    'slacs0912': 'J0912+0029',
    'slacs0936': 'J0936+0913',
    'slacs0946': 'J0946+1006',
    'slacs0956': 'J0956+5100',
    'slacs0959': 'J0959+0410',
    'slacs1020': 'J1020+1122',
    'slacs1023': 'J1023+4230',
    'slacs1029': 'J1029+0420',
    'slacs1032': 'J1032+5322',
    'slacs1142': 'J1142+1001',
    'slacs1143': 'J1143-0144',
    'slacs1205': 'J1205+4910',
    'slacs1213': 'J1213+6708',
    'slacs1218': 'J1218+0830',
    'slacs1250': 'J1250+0523',
    'slacs1402': 'J1402+6321',
    'slacs1420': 'J1420+6019',
    'slacs1430': 'J1430+4105',
    'slacs1432': 'J1432+6317',
    'slacs1451': 'J1451-0239',
    'slacs1525': 'J1525+3327',
    'slacs1627': 'J1627-0053',
    'slacs1630': 'J1630+4520',
    'slacs2238': 'J2238-0754',
    'slacs2300': 'J2300+0022',
    'slacs2303': 'J2303+1422',
    'slacs2341': 'J2341+0000',
}


def slacs_display_name(system_id):
    """Return the catalogue J-name or reject an unverified presentation ID."""
    key = str(system_id).lower()
    try:
        return SLACS_DISPLAY_NAMES[key]
    except KeyError as exc:
        raise ValueError(f"No verified full SLACS display name for {system_id!r}") from exc
