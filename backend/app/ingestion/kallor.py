"""
kallor.py
=========================
Innehåller alla start-URL:er (källor) för GrantsBot.
Uppdelade efter organisation för tydlighet.
"""

# ---------- VINNOVA ----------
VINNOVA_URLS = [
    "https://www.vinnova.se/sok-finansiering/",
    "https://www.vinnova.se/sok-finansiering/hitta-finansiering/",
    "https://www.vinnova.se/sok-finansiering/sa-har-gar-det-till/",
    "https://www.vinnova.se/m/horisont-europa/soka-finansiering/",
    "https://www.vinnova.se/sok-finansiering/sa-har-fyller-du-i-ansokan/",
    "https://www.vinnova.se/globalassets/huvudsajt/sok-finansiering/regler-och-villkor/dokument/svenska/allmanna-villkor-2025---flera-projektparter.pdf",
    "https://www.vinnova.se/globalassets/huvudsajt/sok-finansiering/regler-och-villkor/dokument/svenska/allmanna-villkor-2025---en-projektpart.pdf",
]

# ---------- ENERGIMYNDIGHETEN ----------
ENERGIMYNDIGHETEN_URLS = [
    "https://www.energimyndigheten.se/utlysningar/",
    "https://www.energimyndigheten.se/forskning-och-innovation/sok-stod-och-redovisa/soka-stod/?currentTab=0",
    "https://www.energimyndigheten.se/forskning-och-innovation/finansiering/",
    "https://www.energimyndigheten.se/forskning-och-innovation/redovisa-stod/",
]

# ---------- HORIZON EUROPE / EU ----------
HORIZON_URLS = [
    # Sök utlysningar (behåll en dynamisk länk)
    "https://ec.europa.eu/info/funding-tenders/opportunities/portal/screen/opportunities/topic-search",

    # Konto, registrering och roller
    "https://webgate.ec.europa.eu/funding-tenders-opportunities/display/OM/EU%2BLogin",
    "https://webgate.ec.europa.eu/funding-tenders-opportunities/pages/viewpage.action?pageId=1867802",  # Participant Register (PIC)
    "https://webgate.ec.europa.eu/funding-tenders-opportunities/display/OM/Roles%2Band%2Baccess%2Brights",

    # Ansökningsflödet (Part A/B, inlämning)
    "https://webgate.ec.europa.eu/funding-tenders-opportunities/spaces/OM/pages/1867927/Submit%2Ba%2Bproposal%2B%E2%80%94%2BElectronic%2BSubmission%2BSystem",
    "https://webgate.ec.europa.eu/funding-tenders-opportunities/display/IT/Submit%2Ba%2Bproposal",

    # Regelverk och call-villkor
    "https://research-and-innovation.ec.europa.eu/funding/funding-opportunities/funding-programmes-and-open-calls/horizon-europe/horizon-europe-work-programmes_en",
    "https://research-and-innovation.ec.europa.eu/document/download/9d9a75d4-6da8-4902-95c4-34a4de01ebe5_en",  # General Annexes 2025 (PDF)
    "https://ec.europa.eu/info/funding-tenders/opportunities/docs/2021-2027/horizon/agr-contr/unit-mga_he_v1.1_en.pdf",  # Model Grant Agreement (PDF)
    "https://ec.europa.eu/info/funding-tenders/opportunities/docs/2021-2027/common/guidance/aga_v1.0_en.pdf",  # Annotated Grant Agreement (PDF)

    # Budget/personalkostnader
    "https://ec.europa.eu/info/funding-tenders/opportunities/docs/2021-2027/horizon/guidance/personnel-unit-cost-procedure_he_en.pdf",

    # Centrala tvärkrav
    "https://research-and-innovation.ec.europa.eu/strategy/strategy-research-and-innovation/democracy-and-rights/gender-equality-research-and-innovation_en",  # GEP-kravet
    "https://rea.ec.europa.eu/open-science_en",  # Open Science (DMP, publicering)
    "https://webgate.ec.europa.eu/funding-tenders-opportunities/display/OM/Special%2Bprocedures%3A%2BEthics%2Breview%2C%2Bsecurity%2Bscrutiny%2C%2BOwnership%2Bcontrol%2Bcheck"  # Etik
]

# ---------- FORTE ----------
FORTE_URLS = [
    "https://forte.se/sok-finansiering/utlysningar/",
    "https://forte.se/sok-finansiering/bidragsbeslut/",
]

# ---------- SSF (Stiftelsen för Strategisk Forskning) ----------
SSF_URLS = [
    "https://strategiska.se/utlysningar/",
]

# ---------- VETENSKAPSRÅDET (VR) ----------
VR_URLS = [
    "https://www.vr.se/soka-finansiering/utlysningar-och-beslut.html",
    "https://www.vr.se/soka-finansiering/utlysningar-och-beslut/utlysningar-som-rss-flode.html",
]

# ---------- MSB (Myndigheten för samhällsskydd och beredskap) ----------
MSB_URLS = [
    "https://www.msb.se/sv/om-msb/forskning/guider-och-mallar/guide-till-e-tjansten-for-forskningsansokan--utlysning-kunskapsoversikter/",
    "https://www.msb.se/contentassets/05c1db23e3e34a4b89fd21acd7b9e1d0/sa-har-ansoker-du-om-forskningsmedel-msb-kunskapsoversikter.docx.pdf",
    "https://www.ncc-se.se/siteassets/utlysningar/utlysning-av-utvecklingsbidrag-2025-06-17.pdf",
    "https://www.msb.se/sv/om-msb/forskning/utlysningar/tidigare-utlysningar/forskningsmiljoer-inom-omradet-forsorjningsberedskap/"
]

# ---------- ENERGIFORSK ----------
ENERGIFORSK_URLS = [
    "https://energiforsk.se/utlysningar/",   # Fungerar
    "https://energiforsk.se/utlysningar/utlysning-av-forskningsmedel-i-programmet-underhall-av-elnat/",
    "https://energiforsk.se/media/31817/utlysning-elnatens-hallbara-teknikutveckling-och-digitalisering-2210026.pdf"  # Byt till rätt sektion
]

# ---------- PRODUKTION2030 ----------
PRODUKTION2030_URLS = [
    "https://produktion2030.se/utlysningar/",
    "https://produktion2030.se/om-oss/",
]

# ---------- INFRASWEDEN ----------
INFRASWEDEN_URLS = [
    "https://infrasweden.nu/finansiering/",
    "https://infrasweden.nu/finansiering/arlig-projektutlysning/",
    "https://infrasweden.nu/projekt/projektstod/",
    "https://infrasweden.nu/english/",
    "https://www.vinnova.se/e/strategiska-innovationsprogrammet-infrasweden2030/",
    "https://infrasweden.nu/finansiering/arlig-projektutlysning/"
]

# ---------- KOMBINERAD LISTA ----------
ALL_URLS = (
    VINNOVA_URLS
    + ENERGIMYNDIGHETEN_URLS
    + HORIZON_URLS
    + FORTE_URLS
    + SSF_URLS
    + VR_URLS
    + MSB_URLS
    + ENERGIFORSK_URLS
    + PRODUKTION2030_URLS
    + INFRASWEDEN_URLS
)