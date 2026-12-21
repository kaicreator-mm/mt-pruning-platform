"""R39-DENSE-R1: what every node of the batch shares. Torch-free; writes only through write_new.

A receipt is written once (exclusive create, fsync) and never overwritten: a node that runs again
writes another named file and leaves the first as it is. Receipts hold hashes, counts and
references; raw text, token ids and model state stay in the cache of the host that produced them.

The near-duplicate rule is the one of R7 (scripts/r38_r7/textutil.py): NFKC and casefold,
punctuation, separators and controls removed, then character trigram Jaccard >= 0.80.
"""
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
REPO = SCRIPTS.parent
for _p in (HERE, SCRIPTS / 'r38_r7'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import textutil  # noqa: E402  the R7 normalization and near-duplicate rule

LABEL = 'MT_PRUNING_R39_DENSE_SPECIALIZATION_R1'
BATCH = 'R39-DENSE-R1'
DOCS = REPO / 'docs' / 'research' / 'r39-specialization'
RESULTS = DOCS / 'results'
PLAN = DOCS / 'task-dag.json'
INCREMENTS = DOCS / 'task-dag-increments.json'            # the registered increments of the frozen plan, if any
CANDIDATES = ('F01', 'F02', 'E02', 'K02', 'K03', 'L02')      # the nodes X01 selects among, as version 1.0 names them
INVENTORY = REPO / 'docs' / 'research' / 'r39-data' / 'inventory.json'
WAVE01 = DOCS / 'wave01-snapshot.json'
TERMINAL = ('PASS', 'COMPLETE_NEGATIVE', 'BLOCKED', 'FAILED_TECHNICAL', 'SKIPPED_CONDITION')
DIRECTIONS = ('zh-my', 'my-zh')
NEAR_DUPLICATE_JACCARD = textutil.NEAR_DUPLICATE_JACCARD

# Plane 2 ranges need the eight-digit escape: \u20000 would read as \u2000 followed by a literal 0.
HAN = re.compile('[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002a6df\U0002a700-\U0002ebef'
                 '\U00030000-\U0003134f]')
MYANMAR = re.compile('[\u1000-\u109f\uaa60-\uaa7f\ua9e0-\ua9ff]')
# Code points of the Myanmar block that Unicode Burmese prose leaves to other scripts of the
# family (Shan, Kayah, Khamti letters and digits); Zawgyi maps ordinary Burmese glyphs onto them.
ZAWGYI_RANGE = re.compile('[\u1050-\u109f]')
LATIN = re.compile('[A-Za-z]')
ASCII_DIGITS = re.compile('[0-9]')
DIGIT_TRANSLATION = {ord(c): str(n) for n, c in enumerate('\u1040\u1041\u1042\u1043\u1044\u1045\u1046\u1047\u1048\u1049')}
FULLWIDTH_DIGITS = {ord(c): str(n) for n, c in enumerate('\uff10\uff11\uff12\uff13\uff14\uff15\uff16\uff17\uff18\uff19')}
SENTENCE_END = '。！？!?．.…။'

FACT_KEYS = ('qualified_data', 'model18_ready', 'model7_ready', 'teacher_available', 'usable18',
             'usable7', 'paired_fit', 'new_candidate', 'teacher_source_reviewed', 'teacher30b_ready',
             'multi_teacher_rule')


# ---- bytes, files, receipts -----------------------------------------------------------------------------------

def sha(data):
    data = data if isinstance(data, bytes) else data.encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def text_sha(text):
    return sha(text)


def canonical(value):
    """One bytes form for one value: sorted keys, no spacing beyond the separators, UTF-8."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def code_sha(name):
    """sha256 of a source file of the repository, with line endings as committed (LF)."""
    return sha(Path(name).read_bytes().replace(b'\r\n', b'\n'))


def code_sha256(names):
    return {name: code_sha(HERE / name) for name in sorted(names)}


def read_json(path):
    return json.loads(Path(path).read_bytes().decode('utf-8'))


def read_jsonl(path):
    """Every non-empty line is one JSON object; anything else stops the reader."""
    rows = []
    for number, line in enumerate(Path(path).read_bytes().decode('utf-8').split('\n'), 1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError('%s:%d is not a JSON object' % (path, number))
        rows.append(row)
    return rows


def write_new(path, value):
    """Create a file once with the canonical bytes of a JSON value; an existing file is an error."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = value if isinstance(value, bytes) else canonical(value) + b'\n'
    with path.open('xb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return hashlib.sha256(data).hexdigest()


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def current_receipt(node, results=None):
    """The receipt of a node that counts: of results/<node>/receipt*.json the one recorded last, not counting a
    receipt that says of itself that it is not the primary reading of the node (primary false: the receipt of a
    second plan of the node, read beside the first). A node that runs again writes another name and leaves what
    came before as it is. (value, path, sha256), or three Nones."""
    newest = None
    for path in sorted((Path(results) if results else RESULTS).joinpath(node).glob('receipt*.json')):
        value = read_json(path)
        if value.get('node') != node:
            raise RuntimeError('receipt node mismatch: %s' % path)
        if value.get('primary') is False:
            continue
        if newest is None or (value.get('recorded_at', ''), path.name) > (newest[0].get('recorded_at', ''), newest[1].name):
            newest = (value, path)
    return (newest[0], newest[1], sha256_file(newest[1])) if newest else (None, None, None)


def write_receipt(node, value, tag='run', results=None):
    """A receipt under a name of its own, once: receipt.json when the node has none yet, otherwise
    receipt-<tag>-<sha12>.json over the content, so that a rerun never covers what came before."""
    folder = (Path(results) if results else RESULTS) / node
    if not (folder / 'receipt.json').exists():
        return write_new(folder / 'receipt.json', value)
    return write_new(folder / ('receipt-%s-%s.json' % (tag, sha(canonical(value))[:12])), value)


def host_facts():
    return {'hostname': socket.gethostname(), 'system': platform.system(), 'release': platform.release(),
            'python': platform.python_version(), 'machine': platform.machine()}


def git(*args):
    out = subprocess.run(['git', '-C', str(REPO)] + list(args), capture_output=True, text=True, encoding='utf-8')
    if out.returncode != 0:
        raise RuntimeError('git %s: %s' % (' '.join(args), out.stderr.strip()))
    return out.stdout.strip()


# ---- the Task DAG --------------------------------------------------------------------------------------------

def file_sha256(path):
    """The SHA256 of a text file as the repository holds it on every platform: line ends as LF."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def registered_increments():
    """The increments registered in task-dag-increments.json: the frozen task-dag.json is not touched."""
    return read_json(INCREMENTS).get('increments', []) if INCREMENTS.is_file() else []


def load_plan():
    """The Task DAG as the tools read it: version 1.0 and, after them, the nodes of every registered increment
    (task-dag-increments.json, each a file hashed at its registration). The nodes of version 1.0 and their
    dependencies are not rewritten: an increment adds nodes, conditions and edges, and nothing else."""
    plan = read_json(PLAN)
    for step in registered_increments():
        path = PLAN.with_name(step['file'])
        if file_sha256(path) != step['sha256']:
            raise RuntimeError('the increment %s is not the file its registration hashed' % step['id'])
        delta = read_json(path)
        known = {n['id'] for n in plan['nodes']}
        added = [n['id'] for n in delta['nodes']]
        if (delta['id'] != step['id'] or known & set(added) or len(set(added)) != len(added)
                or len(added) != delta['node_count'] or len(added) != step['node_count']):
            raise RuntimeError('the increment %s names a node twice or counts its nodes wrong' % step['id'])
        plan['nodes'] = plan['nodes'] + [dict(n) for n in delta['nodes']]
        plan['conditions'] = dict(plan['conditions'], **delta['conditions'])
        edges = sum(len(n['after_terminal']) for n in delta['nodes'])
        for target, parents in delta.get('extra_edges', {}).items():
            node = next(n for n in plan['nodes'] if n['id'] == target)
            node['after_terminal'] = list(node['after_terminal']) + [k for k in parents if k not in node['after_terminal']]
            edges += len(parents)
        if edges != delta['edge_count'] or edges != step['edge_count']:
            raise RuntimeError('the increment %s counts its dependencies wrong' % step['id'])
        plan.setdefault('increments_read', []).append(step['id'])
    known = {n['id'] for n in plan['nodes']}
    if any(set(n['after_terminal']) - known for n in plan['nodes']):
        raise RuntimeError('a node depends on a node the Task DAG does not hold')
    return plan


def candidates():
    """The nodes X01 selects among: those of version 1.0 and every node of an increment marked a candidate."""
    return CANDIDATES + tuple(n['id'] for n in load_plan()['nodes'] if n.get('candidate'))


def node(node_id, plan=None):
    return next(n for n in (plan or load_plan())['nodes'] if n['id'] == node_id)


def order(plan=None):
    """The nodes in a topological order of after_terminal (stable: the order of the file)."""
    plan = plan or load_plan()
    by_id = {n['id']: n for n in plan['nodes']}
    done, pending = [], [n['id'] for n in plan['nodes']]
    while pending:
        ready = [k for k in pending if all(d in done for d in by_id[k]['after_terminal'])]
        if not ready:
            raise ValueError('the dependency graph has a cycle')
        done.append(ready[0])
        pending.remove(ready[0])
    return done


def route(node_dict, states, facts):
    """WAIT, RUN or SKIPPED_CONDITION for one node, the rule of docs/.../check_dag.py."""
    deps = node_dict['after_terminal']
    if not all(states.get(d) in TERMINAL for d in deps):
        return 'WAIT'
    passed = lambda k: states.get(k) == 'PASS'                     # noqa: E731
    ok = {
        'always': True,
        'all_pass': all(passed(k) for k in deps),
        'data': facts['qualified_data'] and any(passed(k) for k in ('D01', 'D02')),
        'model18': passed('P02') and facts['model18_ready'],
        'model7': passed('P02') and facts['model7_ready'],
        'teacher': passed('D03') and passed('P01') and facts['teacher_available'],
        'teacher_pack': passed('D03') and facts['teacher_source_reviewed'],
        'teacher30b': passed('K01A') and facts['teacher30b_ready'],
        'teachers_compared': any(passed(k) for k in ('K01B', 'K01C', 'K01D')),
        'kd_gemini': passed('K01E') and passed('K01B') and facts['usable18'],
        'kd_30b': passed('K01E') and passed('K01C') and facts['usable18'],
        'kd_multi': passed('K01E') and facts['multi_teacher_rule'] and facts['usable18'],
        'kd_reference': passed('K01A') and facts['usable18'],
        'kd_7b': passed('K01D') and facts['usable18'],
        'loop_best': passed('L01') and passed('L02') and passed('K01E'),
        'kd18': passed('K01') and facts['usable18'],
        'kd7': passed('K01') and facts['usable7'],
        'engram': passed('E01') and facts['usable18'],
        'loop': passed('D03') and facts['usable18'] and facts['paired_fit'],
        'loop_train': passed('L01'),
        'select': facts['new_candidate'] and any(passed(k) for k in candidates()),
    }
    return 'RUN' if ok[node_dict['run_if']] else 'SKIPPED_CONDITION'


def simulate(plan, outcomes, **facts):
    """The state every node ends in when the nodes named in `outcomes` end as given (default PASS)."""
    f = dict.fromkeys(FACT_KEYS, True)
    f.update(facts)
    states = {}
    for key in order(plan):
        decision = route(next(n for n in plan['nodes'] if n['id'] == key), states, f)
        if decision == 'WAIT':
            raise ValueError('%s waited inside a topological order' % key)
        states[key] = outcomes.get(key, 'PASS') if decision == 'RUN' else decision
    return states


# ---- text checks ----------------------------------------------------------------------------------------------

def script_counts(text):
    return {'han': len(HAN.findall(text)), 'my': len(MYANMAR.findall(text)), 'latin': len(LATIN.findall(text))}


def digit_multiset(text):
    """The digits of a text as ASCII, Myanmar and fullwidth digits included."""
    return Counter(ASCII_DIGITS.findall(text.translate(DIGIT_TRANSLATION).translate(FULLWIDTH_DIGITS)))


def zawgyi_marker(text):
    """A cheap marker, not a classifier: a letter of the script-specific range of the Myanmar block.

    Unicode Burmese prose does not use U+1050-U+109F (Shan, Kayah, Khamti letters and digits);
    Zawgyi maps ordinary Burmese glyphs onto code points there. A text without the marker can
    still be Zawgyi, so the marker is reported as a flag and never as a pass of encoding.
    """
    return bool(ZAWGYI_RANGE.search(text))


def control_or_space_problem(text):
    """Leading or trailing space, a doubled space, a line break, a tab or a control character."""
    return text != text.strip() or '  ' in text or '\n' in text or '\r' in text or '\t' in text \
        or any(unicodedata.category(c) in ('Cc', 'Cf') for c in text)


def pair_checks(source, target, direction):
    """Mechanical checks of one translation pair. Fails are listed first; flags are information.

    Nothing here decides fidelity: a pair without a fail is not thereby a correct translation.
    """
    fails, flags = [], []
    if not source or not target:
        return ['empty_side'], flags
    if control_or_space_problem(source) or control_or_space_problem(target):
        fails.append('whitespace_or_control')
    if source == target:
        fails.append('same_text')
    zh, my = (source, target) if direction == 'zh-my' else (target, source)
    zh_counts, my_counts = script_counts(zh), script_counts(my)
    if not zh_counts['han']:
        fails.append('no_han_on_zh_side')
    if not my_counts['my']:
        fails.append('no_myanmar_on_my_side')
    if zh_counts['my']:
        flags.append('myanmar_letters_on_zh_side')
    if my_counts['han']:
        flags.append('han_on_myanmar_side')
    if zawgyi_marker(my):
        flags.append('zawgyi_marker')
    source_digits, target_digits = digit_multiset(source), digit_multiset(target)
    if source_digits and target_digits:
        if source_digits != target_digits:
            flags.append('digit_multiset_differs')
    elif source_digits or target_digits:
        flags.append('digits_on_one_side_only')
    if not target.rstrip().endswith(tuple(SENTENCE_END)):
        flags.append('no_sentence_end')
    # Burmese runs several characters per Chinese one; the bands hold 99 percent of the FT pairs of both directions
    low, high = (1.2, 12.0) if direction == 'zh-my' else (0.08, 1.5)
    ratio = len(target) / max(1, len(source))
    if ratio < low or ratio > high:
        flags.append('length_ratio_outlier')
    return fails, flags


class NearIndex:
    """Exact and near-duplicate lookup under the R7 rule, exact in result and cheap on large sets.

    A text A is a near-duplicate of B when the Jaccard of their trigram sets is at least t, which
    needs at least a fraction t of the trigrams of A to be in B (c >= t(|A|+|B|)/(1+t) and c <= min
    give c >= t|A|). So at most (1-t)|A| trigrams of A are outside B, and among any (1-t)|A|+1
    trigrams of A at least one is in B: probing the (1-t)|A|+1 trigrams of A that have the shortest
    posting lists finds every near-duplicate, and only those candidates are scored. A common
    trigram (a Burmese sentence ending, a Chinese function word) has a posting list as long as the
    set; the probes avoid it unless the text has nothing rarer.
    """

    def __init__(self, entries, threshold=NEAR_DUPLICATE_JACCARD):
        self.threshold = threshold
        self.grams, self.posting = {}, defaultdict(list)
        for label, text in sorted(set(entries)):
            grams = textutil.trigrams(text)
            self.grams[label] = grams
            for gram in grams:
                self.posting[gram].append(label)

    def matches(self, normalized):
        """Labels whose text is the same as or a near-duplicate of the normalized text."""
        grams = textutil.trigrams(normalized)
        if not grams:
            return sorted((label for label, size in self.grams.items() if not size), key=str)
        keep = int((1 - self.threshold) * len(grams)) + 1
        probes = sorted(grams, key=lambda gram: len(self.posting.get(gram, ())))[:keep]
        candidates = set()
        for gram in probes:
            candidates.update(self.posting.get(gram, ()))
        found = []
        for label in candidates:
            common_ = len(grams & self.grams[label])          # the true intersection, not what the probes saw
            if common_ / (len(grams) + len(self.grams[label]) - common_) >= self.threshold:
                found.append(label)
        return sorted(found, key=str)


def load_receipt(path):
    return read_json(path)
