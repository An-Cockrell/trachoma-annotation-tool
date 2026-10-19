"""Regression tests using only temporary synthetic images and grading records."""
import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import annotation_tool as tool


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.original = (tool.CWD, tool.ANNOTATIONS_DIR, tool.IMAGES_OUT_DIR, tool.MASKS_OUT_DIR)
        self.state = tool.STATE.copy()
        tool.CWD = str(self.root)
        tool.STATE.clear()
        tool.STATE.update(ready=False, grader='TEST')
        self.folder = self.root / 'synthetic'
        self.folder.mkdir()
        self.images = []
        for name in ('001_R_1.jpg', '001_R_2.jpg', '002_R_1.jpg'):
            path = self.folder / name
            Image.new('RGB', (32, 24), 'gray').save(path)
            self.images.append(str(path))
        self.client = tool.app.test_client()
        self.assertEqual(self.client.post('/load_folder', json={'folder': str(self.folder)}).status_code, 200)

    def tearDown(self):
        tool.CWD, tool.ANNOTATIONS_DIR, tool.IMAGES_OUT_DIR, tool.MASKS_OUT_DIR = self.original
        tool.STATE.clear()
        tool.STATE.update(self.state)
        self.temp.cleanup()

    def post(self, route, **data):
        data.setdefault('context', tool.state_context())
        return self.client.post(route, json=data)

    def rows(self, name):
        with open(os.path.join(tool.ANNOTATIONS_DIR, name), newline='') as f:
            return list(csv.DictReader(f))

    def test_legacy_header_and_extra_column(self):
        path = Path(tool.ANNOTATIONS_DIR) / tool.keep_csv_name()
        path.write_text('image_path,mask_path,legacy\nold.jpg,old.png,preserved\n')
        tool.append_row(tool.keep_csv_name(), 'new.jpg', 'new.png', 2)
        rows = self.rows(tool.keep_csv_name())
        self.assertEqual(rows[0]['legacy'], 'preserved')
        self.assertEqual(rows[1]['image_path'], 'new.jpg')
        self.assertEqual(rows[1]['grader'], 'TEST')
        self.assertEqual(rows[1]['follicle_count'], '2')

    def test_stale_requests_rejected_and_variants_cached(self):
        old = tool.state_context()
        with patch.object(tool, 'compute_filter_variants', wraps=tool.compute_filter_variants) as compute:
            self.assertEqual(self.post('/select_photo', index=1).status_code, 200)
            self.assertEqual(self.post('/select_photo', index=0).status_code, 200)
            self.assertEqual(compute.call_count, 1)
        response = self.post('/mask_edit', context=old, action='add', x=10, y=10, r=2)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(np.count_nonzero(tool.STATE['current_mask']), 0)

    def test_save_review_restores_draft_and_final_paths(self):
        self.assertEqual(self.post('/decide', action='keep', tf=False, confidence=3).status_code, 200)
        grades = self.rows(tool.eye_grades_csv_name())
        self.assertNotIn('.save_', grades[0]['mask_paths'])
        self.assertTrue(all(os.path.isfile(p) for p in grades[0]['mask_paths'].split('|')))
        self.post('/mask_edit', action='add', x=10, y=10, r=2)
        draft = tool.STATE['current_mask'].copy()
        form = dict(decision='keep', tf=None, confidence=None, notes='draft note', ti=False)
        self.assertEqual(self.post('/review_last', form=form).status_code, 200)
        self.assertEqual(self.post('/decide', action='discard').status_code, 200)
        np.testing.assert_array_equal(tool.STATE['current_mask'], draft)
        current = self.client.get('/current').get_json()
        self.assertEqual(current['review_form'], form)
        self.assertEqual(len(self.rows(tool.eye_grades_csv_name())), 1)
        self.assertEqual(self.rows(tool.keep_csv_name()), [])
        self.assertEqual(len(self.rows(tool.discard_csv_name())), 2)

    def test_failed_revision_preserves_previous_files(self):
        self.post('/decide', action='keep', tf=False, confidence=3)
        self.post('/review_last')
        before = {p: p.read_bytes() for p in Path(tool.ANNOTATIONS_DIR).rglob('*') if p.is_file()}
        with patch.object(tool, 'append_eye_grades_row', side_effect=OSError('synthetic failure')):
            response = self.post('/decide', action='discard')
        self.assertEqual(response.status_code, 500)
        self.assertTrue(tool.STATE['reviewing'])
        self.assertEqual({p: p.read_bytes() for p in before}, before)
        self.assertEqual(self.post('/decide', action='discard').status_code, 200)

    def test_commit_failure_rolls_back(self):
        self.post('/decide', action='keep', tf=False, confidence=3)
        self.post('/review_last')
        before = {p: p.read_bytes() for p in Path(tool.ANNOTATIONS_DIR).rglob('*') if p.is_file()}
        replace = os.replace
        def fail_commit(src, dest):
            if str(dest) == os.path.join(tool.CWD, 'annotations', 'synt_annotations', tool.discard_csv_name()):
                raise OSError('synthetic commit failure')
            return replace(src, dest)
        with patch.object(tool.os, 'replace', side_effect=fail_commit):
            self.assertEqual(self.post('/decide', action='discard').status_code, 500)
        self.assertEqual({p: p.read_bytes() for p in before}, before)
        self.assertFalse((Path(tool.ANNOTATIONS_DIR) / tool.discard_csv_name()).exists())

    def test_collision_rejected(self):
        Image.new('RGB', (32, 24)).save(self.folder / '001_R_1.png')
        response = self.client.post('/load_folder', json={'folder': str(self.folder)})
        self.assertEqual(response.status_code, 400)
        self.assertIn('Duplicate', response.get_json()['error'])

    def test_collision_with_existing_export_rejected(self):
        self.post('/decide', action='keep', tf=False, confidence=3)
        other = self.root / 'synthetic_other'
        other.mkdir()
        Image.new('RGB', (32, 24)).save(other / '001_R_1.jpg')
        response = self.client.post('/load_folder', json={'folder': str(other)})
        self.assertEqual(response.status_code, 400)
        self.assertIn('existing export', response.get_json()['error'])

    def test_next_image_failure_does_not_duplicate_saved_grade(self):
        with patch.object(tool, 'load_current', side_effect=OSError('synthetic bad next image')):
            self.assertEqual(self.post('/decide', action='discard').status_code, 200)
        self.assertEqual(self.post('/decide', action='discard').status_code, 409)
        self.assertEqual(len(self.rows(tool.eye_grades_csv_name())), 1)


if __name__ == '__main__':
    unittest.main()
