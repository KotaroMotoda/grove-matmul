import numpy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, Mock


class SimpleColab(unittest.TestCase):
    def run_form(self, book, choice):
        nb = json.loads(Path(__file__).with_name(book+'.ja.ipynb').read_text())
        cell, = [c for c in nb['cells'] if c['cell_type']=='code']
        self.assertEqual(cell['metadata']['cellView'], 'form')
        code = ''.join(cell['source'])
        self.assertEqual(code.count('#@param'),1)
        options = json.loads(code.split('#@param ')[1].splitlines()[0])
        self.assertIn(choice, options)
        if book=='Device':
            self.assertNotIn('GROVE', options)
            self.assertNotIn('pi3_client', code)
        screen = Mock()
        screen.HTML.side_effect = str
        scope = {}
        with patch.dict(sys.modules, {'IPython.display':screen, 'cupy':None}):
            exec(code.replace(code.splitlines()[1], 'TARGET = '+repr(choice)),scope)
        return scope['results'], str(screen.display.call_args)

    def test_cpu(self):
        for book in ('Device','Live'):
            rows, html = self.run_form(book,'CPU')
            self.assertEqual(rows[0][0],'CPU')
            self.assertEqual(rows[0][3],31)
            self.assertGreater(rows[0][1],0)
            self.assertIn('32,000',html)

    def test_types_without_setup(self):
        rows, html = self.run_form('Device','NumPyの型比較')
        self.assertEqual({r[0] for r in rows},{'INT32','FP32'})
        self.assertIn('倍',html)

    def test_missing_gpu(self):
        self.assertEqual(self.run_form('Device','GPU')[0],[])
        rows, _ = self.run_form('Device','CPUとGPU')
        self.assertEqual([r[0] for r in rows],['CPU'])
