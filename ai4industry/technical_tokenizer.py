"""Opt-in technical lexical normalization; preserve range, polarity and identifiers."""
import re,unicodedata
PAT=re.compile(r"(?<![\w.])[-+]\d+(?:\.\d+)?(?:[a-zωμ]+)?|[^\W_]+(?:[-.][^\W_]+)*",re.UNICODE)
def tokenize_v2(text):
    s=unicodedata.normalize('NFC',text).casefold().translate(str.maketrans({'–':'-','—':'-','−':'-','µ':'μ'}))
    s=re.sub(r'(?<=\d),(?=\d)', '.',s).replace('/',' ')
    return PAT.findall(s)
