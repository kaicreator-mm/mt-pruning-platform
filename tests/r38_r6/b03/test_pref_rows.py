import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/b01', 'scripts/r38_r6/b03', 'tests/r38_r5/b01'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import pref_rows
import stage_rows

DIRECTIONS = ('my-zh', 'zh-my')


def dev_rows():
    """Toy development rows, as the toy R5 panel holds them (torch-free here)."""
    rows = {'probe': [], 'generation': []}
    for role, count in (('probe', 32), ('generation', 16)):
        for index in range(count):
            row = {'ids': [1, 4, 5, 7, 3, 4, 5, 4], 'start': 3,
                   'direction': DIRECTIONS[index % 2], 'group': 'probe-%d' % (index // 2),
                   'token_record_sha256': '%s-token-%d' % (role, index)}
            if role == 'generation':
                row.update(ids=row['ids'][:3], generation_cap=2, reference='toy')
            rows[role].append(row)
    return rows


def pref_panel(count=16):
    """A toy B03 panel: `count` chosen rows with real digests, half per direction, each with
    a twin whose last target token differs; development rows apart from the training prompts."""
    panel = dev_rows()
    train, rejected, pairs = [], {}, []
    for index in range(count):
        direction = DIRECTIONS[index % 2]
        last = 8 + index % 8
        ids = [2, 4, 6, 7, 3, 4, 5 + index // 8, last]
        row = {'ids': ids, 'start': 3, 'direction': direction, 'group': 'train-%d' % index,
               'pool': 'normal_translation', 'origin': 'ALT_REFERENCE',
               'token_record_sha256': stage_rows.digest_ids(ids)}
        twin = {'ids': ids[:-1] + [8 + (last - 7) % 8], 'start': 3, 'direction': direction,
                'group': 'CORRUPTED_train-%d' % index, 'pool': 'normal_translation',
                'origin': 'CORRUPTED_REFERENCE', 'source_record_sha256': row['token_record_sha256'],
                'shared_prefix_with_reference': 5, 'rejected_text_sha256': 'f' * 64,
                'pair': {'semantic_difference': 'number', 'error_severity': 'major', 'edit': 'x', 'characters': 1}}
        twin['token_record_sha256'] = stage_rows.digest_ids(twin['ids'])
        pair = {'chosen': row['token_record_sha256'], 'rejected': twin['token_record_sha256'],
                'direction': direction, 'pool': 'normal_translation', 'semantic_difference': 'number',
                'error_severity': 'major', 'edit': 'last_digit_moved', 'chosen_tokens': 5,
                'rejected_tokens': 5, 'shared_prefix_with_reference': 5}
        train.append(row)
        rejected[row['token_record_sha256']] = twin
        pairs.append(pair)
    return {'rows': {'train': train, 'rejected': rejected, 'probe': panel['probe'],
                     'generation': panel['generation']},
            'pairs': pairs, 'layers': [3, 8, 15, 31], 'b03': {'pairs': count}}


class PanelTests(unittest.TestCase):
    def test_a_well_formed_panel_validates(self):
        pref_rows.validate_panel(pref_panel())

    def test_every_chosen_row_needs_its_own_twin(self):
        def broken(change):
            panel = pref_panel()
            change(panel)
            return panel

        def first(panel):
            return panel['rows']['train'][0]['token_record_sha256']

        cases = [
            (lambda p: p['rows']['rejected'].pop(first(p)), 'every chosen row has one twin'),
            (lambda p: p['rows']['rejected'].__setitem__(
                first(p), dict(p['rows']['rejected'][first(p)], ids=p['rows']['train'][0]['ids'])),
             'not a chosen row with its twin'),
            (lambda p: p['pairs'][2].update(error_severity='minor'), 'not a chosen row with its twin'),
            (lambda p: p['pairs'][3].update(chosen_tokens=4), 'not a chosen row with its twin'),
            (lambda p: p['pairs'][4].update(rejected='0' * 64), 'not a chosen row with its twin'),
            (lambda p: p['rows']['rejected'][first(p)].update(origin='ALT_REFERENCE'),
             'not a chosen row with its twin'),
            (lambda p: p['rows']['rejected'][first(p)]['ids'].__setitem__(0, 9), 'not a chosen row with its twin'),
            (lambda p: p['rows']['train'].append(dict(p['rows']['train'][0])), 'listed twice'),
            (lambda p: p['rows']['generation'][0].update(ids=[2, 4, 6], start=3),
             'development row is among the training prompts'),
            (lambda p: p['rows'].pop('rejected'), 'fixed roles required')]
        for change, message in cases:
            with self.assertRaisesRegex(ValueError, message):
                pref_rows.validate_panel(broken(change))
        pref_rows.validate_panel(pref_panel())     # the untouched panel still passes

    def test_build_keeps_stage_order_and_the_stage_identity(self):
        panel = pref_panel(6)
        teacher = dict(panel['rows']['train'][0], origin='K128_TEACHER_TOKENS')
        stage = {'rows': {'train': [teacher] + panel['rows']['train']}}
        built = pref_rows.build(stage, 'a' * 64, {'rows': dev_rows(), 'layers': [3, 8, 15, 31]}, panel['pairs'],
                                panel['rows']['rejected'], {'pairs': 6}, 'b' * 64)
        self.assertEqual([r['token_record_sha256'] for r in built['rows']['train']],
                         [p['chosen'] for p in panel['pairs']])
        self.assertEqual(built['b03'], {'pairs': 6, 'lexicon_sha256': 'b' * 64, 'stage_panel_sha256': 'a' * 64})
        self.assertEqual(sorted(built['rows']['rejected']), sorted(p['chosen'] for p in panel['pairs']))
        self.assertEqual(built['rows']['generation'], dev_rows()['generation'])
        pref_rows.validate_panel(built)
        with self.assertRaisesRegex(ValueError, 'one per chosen row'):
            pref_rows.build(stage, 'a' * 64, {'rows': dev_rows(), 'layers': [3, 8, 15, 31]}, panel['pairs'][:-1],
                            panel['rows']['rejected'], {'pairs': 6}, 'b' * 64)


class ScheduleTests(unittest.TestCase):
    def test_every_arm_spends_512_passes_and_draws_every_pair_about_equally(self):
        panel = pref_panel()
        for arm, per_update in (('ce', 4), ('margin', 2), ('dpo', 2)):
            updates = pref_rows.schedule(panel, arm)
            self.assertEqual(pref_rows.schedule(panel, arm), updates)
            summary = pref_rows.schedule_summary(updates)
            self.assertEqual((summary['updates'], summary['samples'], summary['passes']),
                             (128, 128 * per_update, 512))
            self.assertEqual(summary['max_pair_repeats'], 128 * per_update // 2 // 8)
            self.assertEqual(summary['directions'], {'my-zh': 128 * per_update // 2, 'zh-my': 128 * per_update // 2})
            for update in updates:
                self.assertEqual(len(update), per_update)
                self.assertEqual(sum(chosen['direction'] == 'my-zh' for chosen, _, _ in update), per_update // 2)
                self.assertEqual(all((twin is None) == (arm == 'ce') for _, twin, _ in update), True)
        with self.assertRaisesRegex(ValueError, 'unknown arm'):
            pref_rows.schedule(panel, 'teacher')
        one_direction = pref_panel(2)
        one_direction['pairs'] = one_direction['pairs'][:1]
        with self.assertRaisesRegex(ValueError, 'no pair'):
            pref_rows.schedule(one_direction, 'ce')

    def test_the_schedule_is_checked_before_anything_runs(self):
        panel = pref_panel()
        config = {'initial_optimizer_steps': 128, 'gradient_accumulation': 4}
        good = pref_rows.schedule(panel, 'ce')
        pref_rows.validate_schedule(good, panel, 'ce', config)
        with self.assertRaisesRegex(ValueError, 'updates of the arm'):
            pref_rows.validate_schedule(good[:-1], panel, 'ce', config)
        with self.assertRaisesRegex(ValueError, 'same number of samples'):
            pref_rows.validate_schedule(good[:-1] + [good[-1][:3]], panel, 'ce', config)
        uneven = [list(update) for update in good]
        uneven[0] = [uneven[0][0], uneven[0][0], uneven[0][2], uneven[0][2]]      # two rows of one direction
        with self.assertRaisesRegex(ValueError, 'half of its samples'):
            pref_rows.validate_schedule(uneven, panel, 'ce', config)
        with_carried_twin = [[(chosen, panel['rows']['rejected'][pair['chosen']], pair)
                              for chosen, _, pair in update] for update in good]
        with self.assertRaisesRegex(ValueError, 'carries no twin'):
            pref_rows.validate_schedule(with_carried_twin, panel, 'ce', config)
        pairs = pref_rows.schedule(panel, 'dpo')
        without_twin = [[(chosen, None, pair) for chosen, _, pair in update] for update in pairs]
        with self.assertRaisesRegex(ValueError, 'twin of its pair'):
            pref_rows.validate_schedule(without_twin, panel, 'dpo', config)
        other_twin = [[(chosen, panel['rows']['rejected'][panel['pairs'][(index + 1) % 16]['chosen']], pair)
                      for index, (chosen, _, pair) in enumerate(update)] for update in pairs]
        with self.assertRaisesRegex(ValueError, 'twin of its pair'):
            pref_rows.validate_schedule(other_twin, panel, 'dpo', config)

    def test_the_category_counts_follow_the_pairs(self):
        panel = pref_panel()
        for index, pair in enumerate(panel['pairs']):
            pair['semantic_difference'] = ('number', 'negation', 'omission')[index % 3]
        summary = pref_rows.schedule_summary(pref_rows.schedule(panel, 'margin'))
        self.assertEqual(summary['categories'], {'negation': 80, 'number': 96, 'omission': 80})


if __name__ == '__main__':
    unittest.main()
