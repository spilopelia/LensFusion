"""Paper mapping validates saved producer products; never reclassifies errors."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from utils.mock_qc_paper_export import (QC_PAPER_FIGURES, file_sha256,
    ordered_publication_qc_tables, export_publication_qc_for_manuscript)


class PaperQCExport(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'qc'
        self.destination = Path(self.temp.name)/'paper'
        for ext in ('png', 'pdf'):
            (self.root/ext).mkdir(parents=True)
        # Create in the opposite order; filenames/iteration must not assign figures.
        for spec in reversed(QC_PAPER_FIGURES):
            stem = 'mock_qc_' + spec['stem'] + '_000'
            files = {}
            for ext in ('png', 'pdf'):
                path = self.root/ext/(stem+'.'+ext)
                path.write_bytes((stem+ext).encode())
                files[ext] = dict(path=f'{ext}/{stem}.{ext}', sha256=file_sha256(path))
            rows = []
            for number, group in enumerate(spec['subgroups'], 1):
                code = 7 if group=='ranked' else int(group)
                rows.append(dict(figure=stem+'.png', row=number, subgroup=group,
                    sample_id=100+code, selected_run=3, criteria_code=code,
                    er_pass=bool(code&4), hlr_pass=bool(code&2), fragmentation_pass=bool(code&1)))
            caption = dict(title=spec['title'], groups={g:{} for g in spec['subgroups']},
                           figure_files=files, rows=rows)
            self.write_rows(stem, caption)

    def write_rows(self, stem, caption):
        (self.root/(stem+'.caption.json')).write_text(json.dumps(caption))
        with (self.root/(stem+'.selection.tsv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(caption['rows'][0]), delimiter='\t')
            writer.writeheader(); writer.writerows(caption['rows'])

    def test_semantic_order_and_exact_paper_filenames(self):
        self.assertEqual([p.name for p in ordered_publication_qc_tables(self.root)],
            [f'mock_qc_{stem}_000.selection.tsv' for stem in
             ('ranked','category_06','category_04','category_02','category_00')])
        before = {p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        path = export_publication_qc_for_manuscript(self.root, self.destination)
        figures = json.loads(path.read_text())['figures']
        expected = [('D4','mock5000_qc_joint_scalar_recovery.pdf',{6,7}),
                    ('D5','mock5000_qc_source_size_mismatch.pdf',{4,5}),
                    ('D6','mock5000_qc_einstein_radius_mismatch.pdf',{2,3}),
                    ('D7','mock5000_qc_joint_scalar_mismatch.pdf',{0,1})]
        for record, (number, filename, codes) in zip(figures[1:], expected):
            self.assertEqual(record['draft_figure'], number)
            self.assertEqual(record['target_pdf'], filename)
            self.assertEqual({row['criteria_code'] for row in record['rows']}, codes)
            self.assertEqual((self.destination/filename).read_bytes(), Path(record['source_pdf']).read_bytes())
        for source, data in before.items():
            self.assertEqual(source.read_bytes(), data)

    def test_swapped_pdf_fails_before_any_export(self):
        first = self.root/'pdf/mock_qc_category_00_000.pdf'
        first.write_bytes((self.root/'pdf/mock_qc_category_06_000.pdf').read_bytes())
        with self.assertRaisesRegex(ValueError, 'pdf file differs'):
            export_publication_qc_for_manuscript(self.root, self.destination)
        self.assertFalse(self.destination.exists())

    def test_consistent_sidecars_with_wrong_category_still_fail(self):
        stem = 'mock_qc_category_06_000'
        caption = json.loads((self.root/(stem+'.caption.json')).read_text())
        row = caption['rows'][0]
        row.update(criteria_code=1, er_pass=False, hlr_pass=False, fragmentation_pass=True)
        self.write_rows(stem, caption)
        with self.assertRaisesRegex(ValueError, 'wrong category'):
            export_publication_qc_for_manuscript(self.root, self.destination)

    def test_table_disagreement_and_missing_hashes_fail(self):
        stem = 'mock_qc_category_04_000'
        table = self.root/(stem+'.selection.tsv')
        table.write_text(table.read_text().replace('True', 'False', 1))
        with self.assertRaisesRegex(ValueError, 'table/caption disagreement'):
            export_publication_qc_for_manuscript(self.root, self.destination)
        caption = json.loads((self.root/(stem+'.caption.json')).read_text())
        del caption['figure_files']
        self.write_rows(stem, caption)
        with self.assertRaisesRegex(ValueError, 'regenerate publication QC'):
            export_publication_qc_for_manuscript(self.root, self.destination)

    def test_extra_pages_are_not_silently_dropped(self):
        (self.root/'mock_qc_category_00_001.caption.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'exactly page 000'):
            export_publication_qc_for_manuscript(self.root, self.destination)
        self.assertFalse(self.destination.exists())


if __name__ == '__main__':
    unittest.main()
