import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('research_reuse', Path(__file__).resolve().parents[1] / 'src/research_reuse.py')
reuse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reuse)

class ResearchReuseTests(unittest.TestCase):
    def test_identity_and_archive_validation(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d)
            (r/'cache/histdata').mkdir(parents=True)
            archive = r/'cache/histdata/XAUUSD-202601.zip'
            archive.write_bytes(b'fixture')
            (r/'src').mkdir()
            code = r/'src/model.py'
            code.write_text('v1')
            (r/'requirements.txt').write_text('pandas')
            m = dict(files=[dict(month='2026-01', sha256_zip=reuse.digest(archive))],
                     history=dict(window=dict(start_utc='a', end_utc='b')), warmup=dict(start_utc='w'))
            key = reuse.fingerprint(r,m)
            m['generated_at_utc'] = 'later'
            self.assertEqual(key,reuse.fingerprint(r,m))
            m['history']['window']['end_utc']='c'
            self.assertNotEqual(key,reuse.fingerprint(r,m))
            m['history']['window']['end_utc']='b'
            code.write_text('v2')
            self.assertNotEqual(key,reuse.fingerprint(r,m))
            archive.write_bytes(b'corrupt')
            with self.assertRaises(RuntimeError): reuse.fingerprint(r,m)

    def test_restore_requires_complete_intact_matching_results(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d); c=r/'cache'; o=r/'output'
            (c/'files/model').mkdir(parents=True)
            p=c/'files/model/report.json';p.write_text('{}')
            self.assertFalse(reuse.restore(c,o,'key'))
            (c/'complete.json').write_text(json.dumps(dict(fingerprint='key',files={'model/report.json':reuse.digest(p)})))
            self.assertFalse(reuse.restore(c,o,'other'))
            self.assertTrue(reuse.restore(c,o,'key'))
            self.assertEqual((o/'model/report.json').read_text(),'{}')
            p.write_text('corrupt')
            self.assertFalse(reuse.restore(c,o,'key'))

if __name__=='__main__': unittest.main()
