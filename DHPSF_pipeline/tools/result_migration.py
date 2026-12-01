"""Stage coordinate conversions, retain originals and resume interrupted publication."""
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from filelock import FileLock
from scipy.io import loadmat

from result_io import (COORDINATE_PENDING, analysis_output_lock, atomic_output, content_sha256, declared_movies, file_version,
                       replace_output, require_localizations_ready, result_publish_lock)


def _input_versions(folder):
    top_names = {'calibration.npz', 'summary.json', 'validation.json', 'track_motion_summary.json',
                 'run_info.json', 'z_convention.json', 'drift_reference.json'}
    suffixes = ('_payload.mat', '_localizations.mat', '_localizations.csv', '_rejected.csv', '_payload.csv',
                '_drift.csv', '_track_motion.csv', '_motion_states.csv')
    inputs = [p for p in folder.iterdir() if p.name in top_names or p.name.endswith(suffixes)]
    inputs.extend(p for p in (folder/'exports').glob('*') if p.suffix in ('.mat', '.csv'))
    return {p: file_version(p) for p in inputs if p.is_file()}


def _publish(folder, scratch):
    pending = folder/COORDINATE_PENDING
    if not pending.is_dir():
        return
    for name, signature in json.loads((pending/'manifest.json').read_text(encoding='utf-8')).items():
        rel = Path(name)
        dest, staged = (folder/rel).resolve(), (pending/rel).resolve()
        if rel.is_absolute() or '..' in rel.parts or not dest.is_relative_to(folder) or not staged.is_relative_to(pending):
            raise ValueError(f'Invalid path in coordinate migration: {name}')
        if staged.is_file():
            if file_version(staged) != tuple(signature):
                raise RuntimeError(f'Staged coordinate output changed: {name}')
            replace_output(staged, dest)
        elif not dest.is_file() or file_version(dest) != tuple(signature):
            raise RuntimeError(f'Cannot verify the already-published coordinate output: {name}')
    # Removing the journal is the last visible change, including after a crash at the last file.
    pending.rename(Path(tempfile.mkdtemp(dir=scratch))/'published')


class Migration:
    def __init__(self, folder, backup, scratch):
        self.folder, self.backup = folder, folder/backup
        self.dry = scratch is None
        self.stage = None if self.dry else scratch/'outputs'
        self.scratch, self.changed = scratch, []
        self.preserve = []
        self.versions = None if self.dry else _input_versions(folder)
        manifest = folder/'run_info.json'
        self.movies = declared_movies(json.loads(manifest.read_text(encoding='utf-8-sig'))) if manifest.is_file() else None

    def movie_files(self, suffix):
        if self.movies is None:
            return sorted(self.folder.glob('*'+suffix))
        paths = [self.folder/(name+suffix) for name in self.movies]
        return [path for path in paths if path.is_file()]

    def source(self, path):
        # Older versions could stop halfway through a conversion. Their per-file backups
        # supply the original values needed to finish such a run without transforming twice.
        saved = self.backup/path.relative_to(self.folder)
        return saved if saved.is_file() else path

    def output(self, path):
        name = path.relative_to(self.folder)
        if str(name) not in self.changed:
            self.changed.append(str(name))
        if self.dry:
            return None
        target = self.stage/name
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def json(self, path, data):
        output = self.output(path)
        if output:
            output.write_text(json.dumps(data, indent=2), encoding='utf-8')  # preserve NaNs in historical summaries

    def commit(self, marker, data, *, repair=False):
        if self.dry:
            return
        self.update_motion_sources()
        data['files'] = list(dict.fromkeys([*data.get('files', []), *(n for n in self.changed if n != marker)]))
        self.json(self.folder/marker, data)
        with result_publish_lock(self.folder):
            if _input_versions(self.folder) != self.versions:
                raise RuntimeError('Result files changed during conversion; rerun using the updated files.')
            self._publish_changes(marker, repair)

    def update_motion_sources(self):
        report = self.folder/'track_motion_summary.json'
        if not report.is_file():
            return
        source = self.stage/report.name if report.name in self.changed else report
        reports = json.loads(source.read_text(encoding='utf-8-sig'))
        updated = False
        for movie, entry in reports.items():
            if not isinstance(entry, dict):
                continue
            tables = entry.get('table_sha256') or {}
            for name, record, key in [(f'{movie}_localizations.csv', entry, 'source_sha256'),
                                      (f'{movie}_motion_states.csv', tables, f'{movie}_motion_states.csv'),
                                      (f'{movie}_track_motion.csv', tables, f'{movie}_track_motion.csv')]:
                if name in self.changed and record.get(key):
                    before, after = self.source(self.folder/name), self.stage/name
                    if record[key] == content_sha256(before, file_version(before)):
                        record[key] = content_sha256(after, file_version(after))
                        updated = True
        if updated:
            self.json(report, reports)

    def _publish_changes(self, marker, repair):
        for name in dict.fromkeys([*self.changed, *self.preserve]):
            original = self.folder/name
            if original.is_file():
                dest = self.backup/name
                if not dest.exists() and not (repair and name == marker):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with atomic_output(dest) as handle, original.open('rb') as source:
                        shutil.copyfileobj(source, handle)
                    shutil.copystat(original, dest)
                # A coordinate transformation preserves the age relationship of the optical
                # and motion outputs, which the Explorer uses to determine motion freshness.
                if name != marker and name in self.changed:
                    shutil.copystat(original, self.stage/name)
        signatures = {name: file_version(self.stage/name) for name in self.changed}
        (self.stage/'manifest.json').write_text(json.dumps(signatures), encoding='utf-8')
        self.stage.rename(self.folder/COORDINATE_PENDING)
        _publish(self.folder, self.scratch)

    def native_tables(self, matlab, pipeline_dir, names=None):
        """Rebuild existing table files from staged payloads. Keep outstanding names for a later run."""
        names = list(names) if names is not None else [p.name for p in self.movie_files('_localizations.mat')]
        if not names:
            return names
        if any(Path(n).name != n or not n.endswith('_localizations.mat') for n in names):
            raise ValueError('Invalid native localization table name in the conversion record')
        self.preserve.extend(names)  # save the original even when MATLAB regeneration will be deferred
        if self.dry:
            return names
        if not matlab:
            print(f'{self.folder}: {len(names)} native MATLAB table(s) await regeneration; rerun with MATLAB available.')
            return names
        build = self.scratch/'matlab'
        build.mkdir()
        missing = []
        for name in names:
            payload = name.removesuffix('_localizations.mat')+'_payload.mat'
            source = self.stage/payload
            if not source.is_file():
                source = self.folder/payload
            if not source.is_file():
                missing.append(name)
                continue
            shutil.copy2(source, build/payload)
        if len(missing) < len(names):
            quote = lambda path: str(path).replace("'", "''")
            code = f"addpath('{quote(pipeline_dir)}'); export_tables('{quote(build)}');"
            subprocess.run([matlab, '-batch', code], check=True, timeout=900)
            for name in names:
                if name not in missing:
                    (build/name).replace(self.output(self.folder/name))
        if missing:
            print('Native tables awaiting matching payloads: '+', '.join(missing))
        return missing


@contextmanager
def migration(folder, backup, dry):
    folder = Path(folder).resolve(strict=True)
    def check_run():
        path = folder/'run_info.json'
        require_localizations_ready(folder, json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {})
    if dry:
        check_run()
        yield Migration(folder, backup, None)
        return
    with analysis_output_lock(folder, resume_conversion=True), FileLock(str(folder/'.coordinate-migration.lock')), tempfile.TemporaryDirectory(dir=folder) as temp:
        scratch = Path(temp)
        if (folder/COORDINATE_PENDING).is_dir():
            with result_publish_lock(folder):
                _publish(folder, scratch)
        check_run()
        yield Migration(folder, backup, scratch)


def repair_native_tables(tx, marker, matlab, pipeline_dir):
    path = tx.folder/marker
    if not path.is_file():
        return
    data = json.loads(path.read_text(encoding='utf-8'))
    todo = data.get('native_tables_pending', [])
    if todo:
        pending = tx.native_tables(matlab, pipeline_dir, todo)
        if pending != todo:
            data['native_tables_pending'] = pending
            # Keep the history of the numerical conversion when finishing the optional tables.
            tx.commit(marker, data, repair=True)


def export_metadata(path):
    """Read only the provenance fields of a track or deformation export."""
    if not path.is_file():
        return {}, None, None
    data = loadmat(path, variable_names=['export_info_json', 'movie', 'pixel_size_um'])
    info = json.loads(str(data['export_info_json'].item())) if 'export_info_json' in data else {}
    movie = str(data['movie'].item()) if 'movie' in data else None
    pixel = float(data['pixel_size_um'].item()) if 'pixel_size_um' in data else None
    return info, movie, pixel
