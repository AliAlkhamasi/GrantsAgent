import re

AGENCY_HINTS = [
    (r"\bmsb\b|myndigheten för samhällsskydd", "msb.se"),
    (r"\benergimyndigheten\b", "energimyndigheten.se"),
    (r"\benergiforsk\b", "energiforsk.se"),
    (r"\b(infra\s?sweden|infrasweden)\b", "infrasweden.nu"),
    (r"\bssf\b|strategiska forsk", "strategiska.se"),
    (r"\bvetenskapsrådet\b|\bvr\b", "vr.se"),
    (r"\bhorizon\b|\beu\b", "ec.europa.eu"),
    (r"\bvinnova\b", "vinnova.se"),
    (r"\bforte\b", "forte.se"),  
    (r"\bformas\b", "formas.se"),  
    (r"\btillväxtverket\b", "tillvaxtverket.se"),  
]

def detect_domain_hint(q: str) -> str | None:
    """ Returnerar en trolig myndighetsdomän baserat på nyckelorden i frågan.
     exemepel hur ansöker jag om stöd hos vinnova? -> vinnova.se """
    
    q_lower = q.lower()
    for pattern, domain in AGENCY_HINTS:
        if re.search(pattern, q_lower):
            return domain
    return None