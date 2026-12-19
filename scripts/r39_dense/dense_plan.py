"""R39-D01: the frozen plan of the dense reference comparison. Torch-free; loads nothing.

Owner direction of 2026-12-19: the pruning line finishes R38-R8 and stops; the retained K64
candidate is then compared with the official dense Hy-MT3-1.8B and Hy-MT3-7B on zh-my and my-zh.
This module holds what is fixed before any dense output exists: the arms and the content hashes
of their files, the two panels, the existing native outputs that are reused as references, the
native runtime, the prompt and decoding rules, the cap rule, the metrics and the reading rule.

Raw text and token ids exist only on the V100; this module names files and hashes.
"""
import hashlib
import json
import mmap
import struct

LABEL = 'MT_PRUNING_R39_D01_DENSE_REFERENCE_COMPARISON'
SCOPE = 'R39_D01_REFERENCE_COMPARISON_NOT_A_GATE_NOT_INDEPENDENT_QUALITY'
DIRECTIONS = ('zh-my', 'my-zh')
PANELS = ('native200', 'dev192')

ROOT = '/home/cc/.cache/mt-pruning'
MODELS = ROOT + '/r39-d01-dense-models'
PROMPTS = ROOT + '/r39-d01-prompts-v%d'
OPS = '/home/cc/mt-ops/r39-d01'

# The dense arms: official GGUF files of the Tencent repositories at a pinned revision. The
# tokenizer files come from the original repositories of the same models. sha256 is the LFS oid
# Hugging Face lists for the file; tokenizer files are pinned by git blob id in TOKENIZER_PINS.
# `gguf` is what the file header must say (read before any dense output): the architecture, the
# token count the server loads (the vocabulary of the protocol bound), the start and end token,
# and that the server adds no token of its own around a prompt.
ARMS = {
    'D18Q8': {
        'meaning': 'HUNYUAN_MT3_1_8B_Q8_0_OFFICIAL_GGUF',
        'repo': 'tencent/Hy-MT3-1.8B-GGUF', 'revision': '02969629feae5b30a9c084179517a5de188f8862',
        'model': 'gguf/Hy-MT3-1.8B-Q8_0.gguf', 'model_sha256':
        '03e246991a57d31fe01ac203331e032eabd327ffd0098e570411b811f6119af8', 'model_bytes': 1908528448,
        'tokenizer': 'tok/hy-mt3-1.8b', 'tokenizer_repo': 'tencent/Hy-MT3-1.8B',
        'tokenizer_revision': '3e6f986e50bc409f31168973183bf653b236174d',
        'eos': 120020, 'bos': 120000,
        'gguf': {'general.architecture': 'hunyuan-dense', 'tokenizer.ggml.tokens': 120818,
                 'tokenizer.ggml.add_bos_token': False, 'tokenizer.ggml.add_eos_token': False,
                 'tokenizer.ggml.bos_token_id': 120000, 'tokenizer.ggml.eos_token_id': 120020}},
    'D7Q8': {
        'meaning': 'HUNYUAN_MT3_7B_Q8_0_OFFICIAL_GGUF',
        'repo': 'tencent/Hy-MT3-7B-GGUF', 'revision': '4447cb3fa166b0a9b7219fe942a7fa979ac46423',
        'model': 'gguf/Hy-MT3-7B-Q8_0.gguf', 'model_sha256':
        'f116ef733c802630375183ba5f6c8f92506f2d354ed708f5b2b9efb7cf621849', 'model_bytes': 8725748608,
        'tokenizer': 'tok/hy-mt3-7b', 'tokenizer_repo': 'tencent/Hy-MT3-7B',
        'tokenizer_revision': '769b1a2c00af445807aa1b623a43f21549b9feae',
        'eos': 127960, 'bos': 127958,
        'gguf': {'general.architecture': 'hunyuan-dense', 'tokenizer.ggml.tokens': 128167,
                 'tokenizer.ggml.add_bos_token': False, 'tokenizer.ggml.add_eos_token': False,
                 'tokenizer.ggml.bos_token_id': 127958, 'tokenizer.ggml.eos_token_id': 127960}},
    'D7Q4': {
        'meaning': 'HUNYUAN_MT3_7B_Q4_K_M_OFFICIAL_GGUF',
        'repo': 'tencent/Hy-MT3-7B-GGUF', 'revision': '4447cb3fa166b0a9b7219fe942a7fa979ac46423',
        'model': 'gguf/Hy-MT3-7B-Q4_K_M.gguf', 'model_sha256':
        'e08a5098918c6615e1a84fbe714637237bfdc832e17761bdde4bb65878eb17c9', 'model_bytes': 5145531232,
        'tokenizer': 'tok/hy-mt3-7b', 'tokenizer_repo': 'tencent/Hy-MT3-7B',
        'tokenizer_revision': '769b1a2c00af445807aa1b623a43f21549b9feae',
        'eos': 127960, 'bos': 127958,
        'gguf': {'general.architecture': 'hunyuan-dense', 'tokenizer.ggml.tokens': 128167,
                 'tokenizer.ggml.add_bos_token': False, 'tokenizer.ggml.add_eos_token': False,
                 'tokenizer.ggml.bos_token_id': 127958, 'tokenizer.ggml.eos_token_id': 127960}},
}
TOKENIZER_FILES = ('chat_template.jinja', 'config.json', 'generation_config.json',
                   'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json')
# What Hugging Face lists for each tokenizer file: sha256 for an LFS file, otherwise the git blob id.
TOKENIZER_PINS = {
    'hy-mt3-1.8b': {
        'chat_template.jinja': (654, None, '11f06996e3fdef5fc75a350af36dc9862e34cbde'),
        'config.json': (1348, None, 'c6e85db0902c91fc5d78d14a756f30930308197d'),
        'generation_config.json': (221, None, '47115bfcd78eb620a3292f6cbbe5db76df0326ce'),
        'special_tokens_map.json': (488, None, 'ede21e29cb7086f12a84eca01cda0a448e368772'),
        'tokenizer.json': (9527287, None, 'bc8fca20a7f6dbb3c6a6d9e814c6efc999ec80fe'),
        'tokenizer_config.json': (165815, None, '04a620eef4b09f76d35f8a6f4ac331d96f01eee2')},
    'hy-mt3-7b': {
        'chat_template.jinja': (662, None, 'cfa52f550c16e3be14adcf73aa87454840365af2'),
        'config.json': (1349, None, '33721a59fe602c4f126fd8e8c93a6598da3657ca'),
        'generation_config.json': (217, None, '6029032f51d6ae962d02e6e291144c1a512ddf94'),
        'special_tokens_map.json': (431, None, '69616c3ce4f112e9b3b7e24bc0b3cfb6e8a85ad0'),
        'tokenizer.json': (16388221, '4185389a69284fdd3ebf737c6120bbeee36cbed9763151fa5bac5986a39e05d4',
                           '1f6d711bdc6fb6d74e9330d8f4f3bfe028f68122'),
        'tokenizer_config.json': (37763, None, '35aaca5bec41602707a6a10c46faa419ddb2b6ab')}}
# The pinned snapshot whose tokenizer built the K128/K64 prompts of both panels.
HY_SNAPSHOT = ROOT + '/hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'

# The arms that already ran natively on both panels and are reused, never rerun.
REFERENCES = {
    'T0': {'meaning': 'ORIGINAL_K128_NATIVE', 'model_bytes': 18236702240,
           'dev192': ('r38-r7-a03-native-t0-v3/T0/records.json',
                      '7bbed39bb46ac4115915ea6235df331b62f417f32e1b5c9f7d5c26a2be2e973d'),
           'native200': ('r30-wide-fd600-v1/result.json',
                         '1ab698faf34b089aed3358c3eb25fa211a3c5bf6ab9c1b386a32b61fc52e5ef7', 'K128q4')},
    'N0': {'meaning': 'K64_FUSION_BASE_NATIVE', 'model_bytes': 11294002976,
           'dev192': ('r38-r7-b03-native-v3/N0/records.json',
                      'a7e94e1eb34119b31312729d7402977443cc05745961d89b48aea155211ffae5'),
           'native200': ('r32-anchor-fusion-native200-v1/result.json',
                         '4d811e9d39d701db5ecb786b6ac545a398ae12459262f255a110eba10086ef74', 'fusion')},
    'T1': {'meaning': 'EXISTING_K96_SWAP8_NATIVE', 'model_bytes': 13933995680,
           'dev192': ('r38-r7-a03-native-t1-v3/T1/records.json',
                      'd95ae6b00ee9d44671ddf15580bb2ffd1e462d458ca914620e139e656bda8814'),
           'native200': ('r30-wide-fd600-v1/result.json',
                         '1ab698faf34b089aed3358c3eb25fa211a3c5bf6ab9c1b386a32b61fc52e5ef7', 'K96_swap8_q4')},
}
RETAINED = 'N0'      # the retained K64 candidate: the S0 file under the native flex runtime
TEACHER = 'T0'

PANEL_FILES = {
    'native200': ('r31-k64-small-v1/flores-zhmy200.json',
                  '2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63'),
    'dev192': ('r38-r7-a03-panels-v1/panels.json',
               '9fe3ca0e0f3f4ea874bd3058023f9597d157ab1ba8cbba7788a56352f8a0091a'),
}

# The native runtime of every K64 native measurement (T1, N0 and the native200 Fusion run).
RUNTIME = {
    'binary': 'r28-flex/build/bin/llama-server',
    'binary_sha256': '5cb0f99a3dd420ef804ce570c76a2e47226497a66f49ec6a3a123753577855cf',
    'libraries': 'r28-flex/build/bin',
    'libraries_sha256': {
        'libllama-server-impl.so': '70daf677dfc2238b9df2b841d1eb6fe541ee86634557b6887cf444fc680719de',
        'libggml-cuda.so.1.1.0': 'a6f737ab6b63d7bb608ddc38517b72fc480801f7fedecbe4d607c78f656e956e',
        'libggml-cpu.so.1.1.0': 'cb4671be500c2c3d80a149f9b08d4334dc4e960e61dcfe669803576b2ff0231f',
        'libggml-base.so.1.1.0': 'f5f23cb9ffd543a2b2571c6a038bf9d279f0a2eb8d0b0008d2e210406dad87bd',
        'libllama.so.1.1.0': '8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110',
        'libllama-common.so.1.1.0': '577b2ac3228862d5901954a6f5df2c8cea2bc279baf58dacfdb3993e0db1c706',
        'libggml.so.1.1.0': '04394e0d8c41c345ba0e2df493fcd8d8bd19acf42cfba334b781e6ad51a81072',
        'libmtmd.so': '177d487a4ecd885aa3d2048d275fef4c867e1073c89bffb07eae7ec914df9fed'},
    'protocol': '/opt/mt-pruning/r27-direct-dev156-v1/r21-native-greedy-completion.py',
    'protocol_sha256': 'f1e766db6df1335185ea37f531f4d0fc1f22fca8069d0faa60d32a3a6be383b4'}

CONTEXT, MAX_PREDICT = 2048, 640
MIN_CAP, HEADROOM, MAX_CAP = 64, 48, 384     # the cap rule of the 192-row panel
NATIVE200_CAP = MAX_PREDICT                  # every native200 arm ran with n_predict 640

# The numbers the references must reproduce before any dense arm is read (the analysis refuses
# otherwise), each with the statistic its run published: on native200 the corpus-level chrF++ of
# a direction (chrf_pp in the result files: the per-sentence match statistics summed), on the
# development panel the mean of the per-sentence chrF++.
ANCHORS = {
    'native200': {'T0': {'zh-my': 40.069283, 'my-zh': 22.135310},
                  'N0': {'zh-my': 37.11044949691679, 'my-zh': 19.43251940126127}},
    'dev192': {'T0': {'zh-my': 34.027427, 'my-zh': 22.034231},
               'N0': {'zh-my': 32.325487, 'my-zh': 21.553436}}}
ANCHOR_TOLERANCE = 1e-5

RULES = {
    'question': 'on the same zh-my and my-zh rows, with one prompt rule and greedy decoding, how do the '
                'official dense Hy-MT3-1.8B and Hy-MT3-7B compare with the retained K64 candidate and '
                'the original K128',
    'prompt': 'the Default Translation prompt of the model card as mtpruning.corpus.build_prompt writes it '
              '(Chinese prompt for a Chinese source, English otherwise; the source in backticks), rendered '
              'with the chat template of the model under test and sent as a token-id array; nothing is added '
              'around the template text (the official GGUF files declare add_bos_token false and the tokenizer '
              'adds none), as the K128/K64 prompts were rendered; for each row the K128/K64 prompt of the '
              'panel must be reproduced from the same source text before a dense prompt is accepted',
    'decoding': 'the frozen native greedy protocol (temperature 0, top-k 1, top-p 1, seed 0, prefix cache off, '
                'no penalty), with the vocabulary bound and the end token of the model under test',
    'cap': 'native200: 640 for every arm as in the earlier runs; dev192: never below the cap the K128/K64 arms '
           'had on the row and never below the reference in the dense tokenizer plus 48 tokens',
    'runtime': 'the pinned flex llama.cpp server of the K64 native runs, every layer on the GPU, one server '
               'per batch, one no-replay batch per arm',
    'metrics': 'two readings of chrF++ through the project implementation (char 6 word 2 beta 2), per panel and '
               'direction: the corpus-level score of the direction (the per-sentence match statistics summed: the '
               'statistic the native200 results publish) and the mean of the per-sentence scores (the statistic '
               'the development panel publishes); end-of-generation and cap counts, digit-multiset flags; paired '
               'deltas of every dense arm against N0 and T0: of the per-sentence scores with improved, worsened '
               'and same counts and a 1000-resample bootstrap over families (native200: the 100 FLORES lines; '
               'dev192: the row families), and of the corpus-level score with a 2000-resample paired bootstrap '
               'over rows (seed 42, the resamples and the seed of the project bootstrap); decode speed, prefill '
               'time and GPU memory',
    'semantic': 'on SCREEN-64 the authored classes correct, minor and major of the dense outputs, against the '
                'classes T0 and N0 already carry; one author, the class definitions of R7',
    'reading': 'a descriptive comparison. No model is adopted, no gate of the pruning line is applied or '
               'relaxed, and nothing here is an independent qualification: the panels are exposed '
               'development sets',
    'not_done': 'no training, no fine-tuning, no new data; no protected set (#13 FINAL_NEW, F01, holdout) is '
                'read; no model file of the pruning line is changed'}

PHASES = ('smoke', 'native')
LEASES = {'smoke': (30, 1500), 'native': (150, 8400)}


def batch_name(phase, arm, version):
    return 'r39-d01-%s-%s-v%d' % (phase, arm.lower(), version)


def dense_cap(panel_cap, reference_tokens, prompt_tokens):
    """The cap of one dense row (RULES['cap']). The context bounds it."""
    cap = min(MAX_PREDICT, max(panel_cap, min(MAX_CAP, max(MIN_CAP, reference_tokens + HEADROOM))))
    if prompt_tokens + cap > CONTEXT:
        cap = CONTEXT - prompt_tokens
    if not 1 <= cap <= MAX_PREDICT:
        raise ValueError('a dense row leaves no room to generate')
    return cap


def smoke_rows(rows):
    """The smoke rows: per panel and direction the row with the fewest prompt tokens, by key on a tie."""
    chosen = []
    for panel in PANELS:
        for direction in DIRECTIONS:
            subset = [row for row in rows if row['panel'] == panel and row['direction'] == direction]
            if subset:
                chosen.append(min(subset, key=lambda row: (row['prompt_tokens'], row['key'])))
    return chosen


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def hash_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def verified(path, expected):
    """A file exists and has the planned content hash."""
    try:
        actual = sha256_file(path)
    except OSError as error:
        raise RuntimeError('missing input %s (%s)' % (path, error))
    if actual != expected:
        raise RuntimeError('input drift: %s has %s, the plan names %s' % (path, actual, expected))
    return {'path': path, 'sha256': actual}


def arm_paths(arm):
    """Absolute paths of one arm's files."""
    spec = ARMS[arm]
    return {'model': '%s/%s' % (MODELS, spec['model']),
            'tokenizer': '%s/%s' % (MODELS, spec['tokenizer'])}


def vocabulary(arm):
    """The vocabulary of one dense model as the server loads it: the token count of its GGUF file
    (the tokenizer library may hold one id fewer than the model)."""
    return ARMS[arm]['gguf']['tokenizer.ggml.tokens']


GGUF_SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 10: 'Q', 11: 'q', 12: 'd'}


def _gguf_value(buf, pos, kind):
    """One metadata value of a GGUF v3 header at pos: (value, the position after it)."""
    if kind == 8:
        (size,) = struct.unpack_from('<Q', buf, pos)
        return bytes(buf[pos + 8:pos + 8 + size]).decode('utf-8'), pos + 8 + size
    if kind == 9:
        element, pos = _gguf_value(buf, pos, 4)
        (count,) = struct.unpack_from('<Q', buf, pos)
        pos += 8
        items = []
        for _ in range(count):
            item, pos = _gguf_value(buf, pos, element)
            items.append(item)
        return items, pos
    if kind == 7:
        return struct.unpack_from('<B', buf, pos)[0] != 0, pos + 1
    return struct.unpack_from('<' + GGUF_SCALARS[kind], buf, pos)[0], pos + struct.calcsize(GGUF_SCALARS[kind])


def gguf_metadata(path):
    """The metadata of a GGUF v3 file as a dict; the header only, no tensor is read. The value of
    tokenizer.ggml.tokens is its length."""
    with open(path, 'rb') as handle:
        buf = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if bytes(buf[:4]) != b'GGUF':
                raise RuntimeError('not a GGUF file: %s' % path)
            version, = struct.unpack_from('<I', buf, 4)
            if version != 3:
                raise RuntimeError('GGUF version %d is not read: %s' % (version, path))
            count, = struct.unpack_from('<Q', buf, 16)
            out, pos = {}, 24
            for _ in range(count):
                key, pos = _gguf_value(buf, pos, 8)
                kind, = struct.unpack_from('<I', buf, pos)
                out[key], pos = _gguf_value(buf, pos + 4, kind)
        finally:
            buf.close()
    if isinstance(out.get('tokenizer.ggml.tokens'), list):
        out['tokenizer.ggml.tokens'] = len(out['tokenizer.ggml.tokens'])
    return out


def reference_rows_native200(result, model):
    """The per-row chrF++ of one model on native200 as the earlier result file stores it."""
    scores = {}
    for direction in DIRECTIONS:
        scores.update(result['directions'][direction][model]['sentence_scores'])
    return scores


def write_new_json(path, value):
    """Write a JSON document once; an existing file is never replaced."""
    with open(path, 'x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=1)
        handle.write('\n')


def read_json(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)
