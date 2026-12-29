import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from panoexchange.data.case import load_case

ROOT = Path(__file__).resolve().parents[2]

class ExampleTests(unittest.TestCase):
    def test_input_integrity_and_relocation(self):
        for name in ('carla_night', 'carla_3agent', 'carla_4agent'):
            source = ROOT / 'examples' / name
            checks = json.loads((source / 'checksums.json').read_text())
            for rel, expected in checks.items():
                self.assertEqual(hashlib.sha256((source / rel).read_bytes()).hexdigest(), expected)
            with tempfile.TemporaryDirectory() as tmp:
                destination = Path(tmp) / name
                shutil.copytree(source, destination, ignore=shutil.ignore_patterns('reference'))
                record = load_case(destination / 'case.json')
                self.assertEqual(record['sample_id'], name)
                names=set('abcd'[:record['num_agents']])|{'pano'}
                self.assertEqual(set(record['prompts']), names)
                for key in names-{'pano'}:
                    self.assertTrue(Path(record['streams'][key]['video']).is_relative_to(destination))
                self.assertNotIn('video', record['streams']['pano'])
                self.assertEqual(len(record['streams']['pano']['c2w']), 77)

    def test_no_machine_paths_in_public_inputs(self):
        for name in ('carla_night', 'carla_3agent', 'carla_4agent'):
            for p in (ROOT / 'examples' / name).glob('*.json'):
                for forbidden in ('/mnt/', '/root/', 'api_key', 'api-key', 'request_id'):
                    self.assertNotIn(forbidden, p.read_text())

    def test_cameras_reference_cannot_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'case.json'
            p.write_text(json.dumps({'cameras_file':'../cameras.json'}))
            with self.assertRaises(ValueError):load_case(p)

if __name__=='__main__':unittest.main()
