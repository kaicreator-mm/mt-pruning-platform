"""I51: narrow source-only extension for explicit Chinese clock/duration and transport IDs."""
import re
from i50_literal_protection import LITERAL, RESIDUE, restore
NUM='零一二两三四五六七八九十'
D={c:i for i,c in enumerate('零一二三四五六七八九')};D['两']=2
def number(s):
    if s in D:return D[s]
    if len(s)==2 and s[0]=='零' and s[1] in D:return D[s[1]]
    if s.count('十')==1:
        a,b=s.split('十')
        if a in ('','一','二','三','四','五','六','七','八','九') and b in ('','一','二','三','四','五','六','七','八','九'):
            return (D[a] if a else 1)*10+(D[b] if b else 0)
    raise ValueError(s)
# The time-of-day anchor excludes ordinary 一点 ('a little').
CLOCK=re.compile(rf'(凌晨|早上|上午|中午|下午|傍晚|晚上|清晨|夜间|夜里)([{NUM}]{{1,3}})点(?:(半)|([{NUM}]{{1,3}})分)?(?![{NUM}分刻半])')
DURATION=re.compile(rf'(保质期为|有效期为|为期|时长为)([{NUM}]{{1,3}})(个月|年)(?!级|代|龄)')
TRANSPORT=re.compile(r'(?<![A-Za-z0-9])[A-Z]{1,3}[0-9]{2,6}(?=(?:航班|次列车|次高铁|次动车))')
def protect(source,direction):
    if not isinstance(source,str) or RESIDUE.search(source):raise ValueError('marker collision or invalid source')
    if direction not in ('zh-my','my-zh'):raise ValueError('direction')
    # Normalize only independently recognizable temporal values; leave time units and daypart.
    normalized=source
    if direction=='zh-my':
        def clock(m):
            try:h=number(m[2]); minute=number(m[4]) if m[4] else None
            except ValueError:return m[0]
            if not 1<=h<=12 or (minute is not None and not 0<=minute<=59):return m[0]
            return m[1]+str(h)+'点'+('半' if m[3] else str(minute)+'分' if minute is not None else '')
        def duration(m):
            try:n=number(m[2])
            except ValueError:return m[0]
            return m[1]+str(n)+m[3] if 1<=n<=99 else m[0]
        normalized=DURATION.sub(duration,CLOCK.sub(clock,source))
    spans=[(m.start(),m.end(),m.group(),'literal') for m in LITERAL.finditer(normalized)]
    if direction=='zh-my':spans.extend((m.start(),m.end(),m.group(),'transport') for m in TRANSPORT.finditer(normalized))
    spans.sort(); out=[]; vals=[]; pos=0
    for a,b,value,kind in spans:
        if a<pos:raise ValueError('overlap')
        out.extend((normalized[pos:a],f'[[N{len(vals)+1}]]')); vals.append(value);pos=b
    out.append(normalized[pos:])
    return ''.join(out),vals,normalized
