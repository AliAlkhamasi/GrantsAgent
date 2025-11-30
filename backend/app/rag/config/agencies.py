"""
Agency Configuration

Maps domain hints to database source values and provides
agency detection functionality.
"""

from typing import Optional


# Domain to source mapping
DOMAIN_TO_SOURCE = {
    "vinnova.se": "vinnova",
    "forte.se": "forte",
    "formas.se": "formas",
    "vr.se": "vr",
    "energimyndigheten.se": "energimyndigheten",
    "ec.europa.eu": "horizon",
    "strategiska.se": "ssf",
    "energiforsk.se": "energiforsk",
    "infrasweden.nu": "infrasweden",
    "msb.se": "msb",
    "tillvaxtverket.se": "tillvaxtverket",
}

# Alias mapping (agency names -> source)
DOMAIN_ALIASES = {
    "vinnova": "vinnova",
    "forte": "forte",
    "formas": "formas",
    "vr": "vr",
    "vetenskapsrådet": "vr",
    "energimyndigheten": "energimyndigheten",
    "horizon": "horizon",
    "horizon europe": "horizon",
    "ssf": "ssf",
    "energiforsk": "energiforsk",
    "infrasweden": "infrasweden",
    "msb": "msb",
    "tillvaxtverket": "tillvaxtverket",
    "tillväxtverket": "tillvaxtverket",
}

# Agency display names
AGENCY_NAMES = {
    "vinnova": "Vinnova",
    "forte": "Forte",
    "formas": "Formas",
    "vr": "Vetenskapsrådet",
    "energimyndigheten": "Energimyndigheten",
    "horizon": "Horizon Europe",
    "ssf": "Stiftelsen för Strategisk Forskning",
    "energiforsk": "Energiforsk",
    "infrasweden": "InfraSweden",
    "msb": "Myndigheten för samhällsskydd och beredskap",
    "tillvaxtverket": "Tillväxtverket",
}


def map_domain_to_source(domain_hint: Optional[str]) -> Optional[str]:
    """
    Mappar domain hint till source-värde i DB.
    
    Args:
        domain_hint: Domain or agency name (e.g., "vinnova.se", "vinnova", "Vetenskapsrådet")
        
    Returns:
        Database source value (e.g., "vinnova", "vr") or None if not found
        
    Examples:
        >>> map_domain_to_source("vinnova.se")
        'vinnova'
        >>> map_domain_to_source("Vetenskapsrådet")
        'vr'
        >>> map_domain_to_source(None)
        None
    """
    if not domain_hint:
        return None
    
    d = domain_hint.lower()
    
    # Try exact domain match first
    if d in DOMAIN_TO_SOURCE:
        return DOMAIN_TO_SOURCE[d]
    
    # Try alias match
    if d in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[d]
    
    return None


def detect_agency_from_domain(domain_hint: Optional[str]) -> str:
    """
    Detekterar agency display name från domain hint.
    
    Args:
        domain_hint: Domain or agency identifier
        
    Returns:
        Display name of agency or default "Vinnova"
        
    Examples:
        >>> detect_agency_from_domain("vinnova.se")
        'Vinnova'
        >>> detect_agency_from_domain(None)
        'Vinnova'
    """
    if not domain_hint:
        return "Vinnova"
    
    d = domain_hint.lower()
    
    if "vinnova" in d:
        return "Vinnova"
    if "formas" in d:
        return "Formas"
    if "energimyndigheten" in d:
        return "Energimyndigheten"
    if "horizon" in d or "ec.europa" in d:
        return "Horizon Europe"
    if "vr.se" in d or "vetenskapsrådet" in d:
        return "Vetenskapsrådet"
    if "forte" in d:
        return "Forte"
    if "tillvaxtverket" in d or "tillväxtverket" in d:
        return "Tillväxtverket"
    
    return "Vinnova"