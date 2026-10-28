"""The 39-phone ARPAbet set of the LibriSpeech MFA alignments and its articulatory classes.

Places follow Ladefoged's chart of English consonants (/r/ = alveolar approximant,
/w/ = labial-velar). Vowels have no place of articulation (PLACE = None).
"""
PHONES = ["AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F", "G",
          "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
          "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH"]
VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}

MANNERS = ["stop", "affricate", "fricative", "nasal", "liquid", "glide", "vowel"]
MANNER = {**{p: "stop" for p in ["P", "B", "T", "D", "K", "G"]},
          **{p: "affricate" for p in ["CH", "JH"]},
          **{p: "fricative" for p in ["F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH"]},
          **{p: "nasal" for p in ["M", "N", "NG"]},
          **{p: "liquid" for p in ["L", "R"]},
          **{p: "glide" for p in ["W", "Y"]},
          **{p: "vowel" for p in VOWELS}}

PLACES = ["bilabial", "labiodental", "dental", "alveolar", "postalveolar", "palatal", "velar",
          "labial-velar", "glottal"]
PLACE = {**{p: "bilabial" for p in ["P", "B", "M"]},
         **{p: "labiodental" for p in ["F", "V"]},
         **{p: "dental" for p in ["TH", "DH"]},
         **{p: "alveolar" for p in ["T", "D", "S", "Z", "N", "L", "R"]},
         **{p: "postalveolar" for p in ["SH", "ZH", "CH", "JH"]},
         "Y": "palatal",
         **{p: "velar" for p in ["K", "G", "NG"]},
         "W": "labial-velar",
         "HH": "glottal",
         **{p: None for p in VOWELS}}

VOICELESS = {"P", "T", "K", "F", "TH", "S", "SH", "CH", "HH"}

assert len(PHONES) == 39 and set(MANNER) == set(PHONES) == set(PLACE)
