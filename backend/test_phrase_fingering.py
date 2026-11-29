import unittest

from phrase_fingering import TUNINGS, assign_phrase
from tab_text_generator import TabTextGenerator


def event(pitch, time=0, duration=1):
    return dict(midi=pitch, time=time, duration=duration)


class PhraseTests(unittest.TestCase):
    def test_reserves_low_string_for_upcoming_low_e(self):
        notes = [event(45), event(40, 0.2)]
        positions, warnings = assign_phrase(notes)
        self.assertEqual(warnings, [])
        self.assertEqual([(p['string'], p['fret']) for p in positions], [(4, 0), (5, 0)])

    def test_chord_preserves_pitch_and_distinct_strings(self):
        notes = [event(p) for p in (40, 47, 52, 56, 59, 64)]
        positions, warnings = assign_phrase(notes)
        self.assertEqual(warnings, [])
        self.assertEqual(len({p['string'] for p in positions}), 6)
        for p in positions:
            self.assertEqual(TUNINGS['standard'][p['string']] + p['fret'], p['midi'])

    def test_tuning_and_capo(self):
        self.assertEqual(len(assign_phrase([event(38)])[1]), 1)
        for capo in [0, 2, 5]:
            positions, warnings = assign_phrase([event(38 + capo)], 'drop-d', capo)
            self.assertEqual(warnings, [])
            self.assertEqual((positions[0]['string'], positions[0]['fret']), (5, 0))
            text = TabTextGenerator().generate_text_tab(positions, dict(tuning='drop-d', capo=capo))
            self.assertIn('D|0', text)
            if capo:
                self.assertIn(f'Capo {capo}', text)

    def test_impossible_and_released_notes(self):
        positions, warnings = assign_phrase([event(40), event(40, 0.1), event(40, 1)])
        self.assertEqual(len(positions), 2)
        self.assertEqual(len(warnings), 1)
        self.assertEqual(positions[-1]['time'], 1)

    def test_frequency_only_and_invalid_inputs(self):
        notes = [dict(time=0, duration=1, frequency=440), dict(time=1, duration=1)]
        positions, warnings = assign_phrase(notes)
        p = positions[0]
        self.assertEqual(TUNINGS['standard'][p['string']] + p['fret'], 69)
        self.assertEqual(warnings[0]['index'], 1)
        self.assertEqual(assign_phrase([]), ([], []))
        with self.assertRaises(ValueError):
            assign_phrase([], capo=25)
