set -eu
test -f build.done
mkdir -p refs
ln -sfn "$PWD/../r465-v1/G08/quick" refs/G08
ln -sfn "$PWD/../r467-v1/D00" refs/D00
python3 -m py_compile worker.py audit.py adapt.py control.py
python3 - <<'PY'
from plan import *
q=read(ROOT/'queue.json')
for n in q['automatic']:
 j=ROOT/n
 verify(j/'pilot/plan.json',(j/'ready').read_text().strip())
 t=read(j/'pilot/plan.json')
 assert t['steps']==q['steps'][n] and t['snapshots']==list(range(800,t['steps'],800))
 verify(j/'fit_tokens.jsonl',t['tokens_sha256'])
 verify(j/'pilot/reviewed_augmented.json',t['arms'][ARM]['schedule_sha256'])
 assert t['recipe']['clip']==4
for n in ['D00','G08']:
 assert len(lines(ROOT/'refs'/n/'scores/scores.jsonl'))==100
PY
sha256sum *.py queue.json manifest.json pool.json Q*/ready Q*/pilot/plan.json > SHA256SUMS
install -m 644 mt469@.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now mt469@{gpu,cpu,audit}.service
