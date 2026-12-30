"""Append matched G08 trials without editing the running M01-M06 manifest."""
from pathlib import Path
import subprocess,sys
root=Path.home()/'.cache/mt-pruning'
src=root/'r466-v1'
dst=root/'r466-tail-v1'
assert not dst.exists()
subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],cwd=src,check=True)
s=(root/'prep466.py').read_text()
import hashlib
assert hashlib.sha256(s.encode()).hexdigest()=='9a22101cbd349056c7c4d5bf0b68fcbcfe71a2f2743075e3c1439bf94504ded2'
s=s.replace("dst=src.parent/'r466-v1'","dst=src.parent/'r466-tail-v1'")
s=s[:s.index("tasks={'M01'")]+"""for item in ('start.sh','cpu.sh','recover.py'):
 patch(item,'r466','r466tail')
patch('worker.py',"parent=C/'r465-v1'","parent=C/'r466-v1'")
p=Path('worker.py');w=p.read_text()
p.write_text(w[:w.index("save(ROOT/'status.json'")]+'''save(ROOT/'status.json',dict(phase='waiting_parent',after='M06 terminal',queued=time.time()))
while not (parent/'status.json').exists() or read(parent/'status.json')['phase']!='screen_finished':time.sleep(10)
check(all((parent/n/'done.json').exists() or (parent/n/'error.json').exists() for n in read(parent/'manifest.json')['tasks']),'incomplete parent')
'''+w[w.index("subprocess.run(['sha256sum'"):])
patch('scoring.py',"{'M02':['M01']","{'M08':['M07'],'M02':['M01']")
p=Path('mt466-recover.service');u=p.read_text().replace('/r466-v1','/r466-tail-v1').replace('R46.6','R46.6 G08 extension')
p.write_text(u)
tasks={'M07':['G08',False,False,False],'M08':['G08',True,False,False]}
"""+s[s.index("teacher='a753"):]
s=s.replace("test=False,after='G08 done'","test=False,after='M06 terminal'")
exec(compile(s,'prepare-tail','exec'))
