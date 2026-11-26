"""Explicit, validated manuscript mapping for the existing publication galleries."""
import csv
import hashlib
import json
from pathlib import Path
import shutil


# Narrative order is explicit: never infer it from category filename sorting.
# Groups are canonical criterion codes, not new classifications of rounded errors.
QC_PAPER_FIGURES = (
    dict(stem='ranked', title='Mock reconstructions across the image-fit ranking',
         subgroups=('ranked',), target='mock5000_ranked_reconstruction_gallery.pdf', draft_figure='3'),
    dict(stem='category_06', title='Mock recovery: Einstein radius and source size recovered',
         subgroups=('7', '6'), target='mock5000_qc_joint_scalar_recovery.pdf', draft_figure='D4'),
    dict(stem='category_04', title='Mock recovery: Source-size mismatch',
         subgroups=('5', '4'), target='mock5000_qc_source_size_mismatch.pdf', draft_figure='D5'),
    dict(stem='category_02', title='Mock recovery: Einstein-radius mismatch',
         subgroups=('3', '2'), target='mock5000_qc_einstein_radius_mismatch.pdf', draft_figure='D6'),
    dict(stem='category_00', title='Mock recovery: Einstein-radius and source-size mismatch',
         subgroups=('1', '0'), target='mock5000_qc_joint_scalar_mismatch.pdf', draft_figure='D7'),
)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ordered_publication_qc_tables(qc_root):
    """Preview existing pages in the same semantic order used for paper export."""
    root = Path(qc_root)
    return [p for spec in QC_PAPER_FIGURES
            for p in sorted(root.glob(f'mock_qc_{spec["stem"]}_*.selection.tsv'))]


def _csv_matches(value, expected):
    if expected is None:
        return value == ''
    if isinstance(expected, bool):
        return value == str(expected)
    if isinstance(expected, (int, float)):
        try:
            return float(value) == expected
        except ValueError:
            return False
    return value == str(expected)


def validate_publication_qc_page(qc_root, spec):
    """Check the PDF/PNG identity and canonical row semantics before copying."""
    root = Path(qc_root)
    stem = 'mock_qc_' + spec['stem'] + '_000'
    pages = sorted(root.glob('mock_qc_' + spec['stem'] + '_*.caption.json'))
    if pages != [root / (stem + '.caption.json')]:
        raise ValueError(f'{spec["stem"]}: manuscript mapping requires exactly page 000; '
                         'use the six-row publication layout and regenerate QC')
    caption = pages[0]
    table = root / (stem + '.selection.tsv')
    meta = json.loads(caption.read_text())
    if meta['title'] != spec['title'] or set(meta['groups']) != set(spec['subgroups']):
        raise ValueError(f'{stem}: title/category metadata disagrees with paper mapping')
    files = meta.get('figure_files')
    if files is None:
        raise ValueError(f'{stem}: missing figure hashes; regenerate publication QC once')
    for ext in ('png', 'pdf'):
        relative = f'{ext}/{stem}.{ext}'
        if files[ext]['path'] != relative or file_sha256(root / relative) != files[ext]['sha256']:
            raise ValueError(f'{stem}: {ext} file differs from its generated caption record')
    with table.open(newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        records = list(reader)
        fields = reader.fieldnames
    if not records or len(records) != len(meta['rows']):
        raise ValueError(f'{stem}: selection table/caption row count mismatch')
    previous_group = -1
    for number, (record, row) in enumerate(zip(records, meta['rows']), 1):
        if set(fields) != set(row) or any(not _csv_matches(record[k], row[k]) for k in row):
            raise ValueError(f'{stem}: selection table/caption disagreement at row {number}')
        if row['figure'] != stem + '.png' or row['row'] != number:
            raise ValueError(f'{stem}: incorrect row/figure identity')
        subgroup = str(row['subgroup'])
        if subgroup not in spec['subgroups']:
            raise ValueError(f'{stem}: unexpected subgroup {subgroup}')
        group_index = spec['subgroups'].index(subgroup)
        if group_index < previous_group:
            raise ValueError(f'{stem}: fragmentation-pass/fail blocks are out of order')
        previous_group = group_index
        code = row['criteria_code']
        if row['sample_id'] is None:
            if any(row[k] is not None for k in ('selected_run', 'criteria_code', 'er_pass', 'hlr_pass', 'fragmentation_pass')):
                raise ValueError(f'{stem}: nonempty identity/flags in empty row {number}')
            continue
        if not isinstance(code, int) or code not in range(-1, 8):
            raise ValueError(f'{stem}: invalid criteria code')
        flags = [None]*3 if code < 0 else [bool(code & bit) for bit in (4, 2, 1)]
        if [row[k] for k in ('er_pass', 'hlr_pass', 'fragmentation_pass')] != flags:
            raise ValueError(f'{stem}: pass flags disagree with canonical code')
        if subgroup != 'ranked' and code != int(subgroup):
            raise ValueError(f'{stem}: reconstruction belongs to the wrong category')
    return dict(spec, source_pdf=root / 'pdf' / (stem + '.pdf'),
                source_caption=caption, source_table=table, rows=meta['rows'])


def export_publication_qc_for_manuscript(qc_root, output_dir):
    """Validate every mapping before writing aliases; never alter source products."""
    root, destination = Path(qc_root).resolve(), Path(output_dir).resolve()
    if destination == root or root in destination.parents:
        raise ValueError('Choose a paper export directory outside report/qc')
    pages = [validate_publication_qc_page(root, spec) for spec in QC_PAPER_FIGURES]
    destination.mkdir(parents=True, exist_ok=True)
    figures = []
    for page in pages:
        target = Path(page['target'])
        copies = [(page['source_pdf'], target),
                  (page['source_caption'], target.with_suffix('.caption.json')),
                  (page['source_table'], target.with_suffix('.selection.tsv'))]
        outputs = []
        for source, relative in copies:
            shutil.copyfile(source, destination / relative)
            outputs.append(dict(path=str(relative), sha256=file_sha256(destination / relative)))
        figures.append(dict(draft_figure=page['draft_figure'], title=page['title'],
            source_pdf=str(page['source_pdf']), target_pdf=str(target),
            subgroups=list(page['subgroups']), rows=page['rows'], files=outputs))
    manifest = destination / 'mock_qc_figure_manifest.json'
    manifest.write_text(json.dumps(dict(schema_version=1, source_root=str(root),
        selection_preserved=True, figures=figures), indent=2, allow_nan=False) + '\n')
    return manifest


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True, help='Existing report/qc directory')
    parser.add_argument('--output-root', type=Path, required=True, help='Manuscript figure destination')
    args = parser.parse_args()
    print(export_publication_qc_for_manuscript(args.input_root, args.output_root))
