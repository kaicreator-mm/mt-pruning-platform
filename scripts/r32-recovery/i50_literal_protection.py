"""Source-only literal protection, exploratory translation mechanism; fail closed."""
import re
DIG='0-9၀-၉'
LITERAL=re.compile(rf'(?<![A-Za-z{DIG}])(?:[A-Z]{{1,8}}-)?[{DIG}]+(?:[.,:/-][{DIG}]+)*(?![A-Za-z{DIG}])')
MARK=re.compile(r'\[\[N([1-9][0-9]*)\]\]')
RESIDUE=re.compile(r'\[\[|\]\]|\[\s*[Nn]\s*[0-9]+')
MY_ASCII=str.maketrans('၀၁၂၃၄၅၆၇၈၉','0123456789')
def protect(source):
    if not isinstance(source,str) or RESIDUE.search(source): raise ValueError('marker collision or invalid source')
    values=[]
    def sub(m):
        values.append(m.group());return f'[[N{len(values)}]]'
    return LITERAL.sub(sub,source),values

def restore(raw, values, direction):
    """Only accept exact ordered markers; no guess, reorder, or partial restore."""
    if direction not in ('zh-my','my-zh'):raise ValueError('direction')
    if not values:return raw if not RESIDUE.search(raw) else None
    expected=list(range(1,len(values)+1))
    if [int(m.group(1)) for m in MARK.finditer(raw)]!=expected:return None
    if RESIDUE.search(MARK.sub('',raw)):return None
    return MARK.sub(lambda m:values[int(m.group(1))-1].translate(MY_ASCII) if direction=='my-zh' else values[int(m.group(1))-1],raw)
