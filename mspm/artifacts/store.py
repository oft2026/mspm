"""Immutable artifact objects, transactional aliases and typed dependency edges."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import tempfile
import uuid


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if hasattr(value, "item"):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported manifest type {type(value).__name__}")


def canonical_json(value):
    return json.dumps(json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ArtifactStore:
    kinds = {"market", "feature", "binding", "release", "eam", "signal", "dataset", "sam", "backtest",
             "inference_series"}
    inference_edges = {"generated_with", "constructed_from", "trained_on", "validated_on",
                       "evaluated_on", "evaluated_with"}

    def __init__(self, root="artifacts", readonly=False):
        self.root = Path(root).resolve()
        self.objects = self.root / "objects"
        self.readonly = readonly
        if readonly:
            if not (self.root / "registry.sqlite3").is_file():
                raise FileNotFoundError(self.root / "registry.sqlite3")
            return
        self.objects.mkdir(parents=True, exist_ok=True)
        (self.root / ".staging").mkdir(exist_ok=True)
        with self._db() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS schema_version(version INTEGER PRIMARY KEY);
            INSERT OR IGNORE INTO schema_version VALUES(1);
            CREATE TABLE IF NOT EXISTS artifacts(
              id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL,
              manifest TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS dependencies(
              child TEXT REFERENCES artifacts(id), parent TEXT REFERENCES artifacts(id),
              relation TEXT NOT NULL, PRIMARY KEY(child,parent,relation));
            CREATE TABLE IF NOT EXISTS aliases(
              kind TEXT, name TEXT, artifact_id TEXT REFERENCES artifacts(id),
              PRIMARY KEY(kind,name));
            CREATE TABLE IF NOT EXISTS runs(
              id TEXT PRIMARY KEY, event TEXT, metadata TEXT, created_at TEXT);
            ''')
            if db.execute("SELECT version FROM schema_version").fetchall() != [(1,)]:
                raise ValueError("Unsupported artifact registry schema")

    @contextmanager
    def _db(self):
        path = self.root / "registry.sqlite3"
        db = (sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)
              if self.readonly else sqlite3.connect(path, timeout=30))
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def register(self, kind, name, files, metadata, dependencies=()):
        if self.readonly:
            raise PermissionError("Read-only artifact registry")
        if kind not in self.kinds or not name or not files:
            raise ValueError("Artifact needs a known kind, logical name and payload")
        parents = sorted([{"id": p, "relation": r} for p, r in dependencies],
                         key=lambda d: (d["id"], d["relation"]))
        for parent in parents:
            self.get(parent["id"])
        with tempfile.TemporaryDirectory(dir=self.root / ".staging") as staging:
            staging = Path(staging)
            digests = {}
            for name_in_object, source in files.items():
                if Path(name_in_object).name != name_in_object or name_in_object == "manifest.json":
                    raise ValueError("Artifact payload names must be flat file names")
                target = staging / name_in_object
                shutil.copyfile(source, target)
                digests[name_in_object] = file_digest(target)
            manifest = {"schema": 1, "kind": kind, "name": name, "files": digests,
                        "metadata": json_value(metadata), "dependencies": parents}
            encoded = canonical_json(manifest)
            artifact_id = kind + "_" + hashlib.sha256(encoded.encode()).hexdigest()
            (staging / "manifest.json").write_text(encoded + "\n")
            destination = self.objects / artifact_id
            if destination.exists():
                # An idempotent publication must never overwrite an existing object.
                if (destination / "manifest.json").read_text().strip() != encoded:
                    raise ValueError("Artifact identifier collision or corrupt manifest")
                for filename, digest in digests.items():
                    if file_digest(destination / filename) != digest:
                        raise ValueError("Existing artifact payload is corrupt")
            else:
                staging.rename(destination)
                staging.mkdir()  # leave TemporaryDirectory a directory to clean
            created = datetime.now(timezone.utc).isoformat()
            with self._db() as db:
                db.execute("INSERT OR IGNORE INTO artifacts VALUES(?,?,?,?,?)",
                           (artifact_id, kind, name, encoded, created))
                for parent in parents:
                    db.execute("INSERT OR IGNORE INTO dependencies VALUES(?,?,?)",
                               (artifact_id, parent["id"], parent["relation"]))
        return artifact_id

    def get(self, artifact_id, verify=True):
        with self._db() as db:
            row = db.execute("SELECT manifest FROM artifacts WHERE id=?", (artifact_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown artifact {artifact_id}")
        manifest = json.loads(row[0])
        if verify:
            encoded = canonical_json(manifest)
            expected = manifest["kind"] + "_" + hashlib.sha256(encoded.encode()).hexdigest()
            folder = self.objects / artifact_id
            if expected != artifact_id or (folder / "manifest.json").read_text().strip() != encoded:
                raise ValueError("Artifact manifest integrity failure")
            for filename, digest in manifest["files"].items():
                if file_digest(folder / filename) != digest:
                    raise ValueError(f"Artifact payload integrity failure: {artifact_id}/{filename}")
        return dict(manifest, id=artifact_id)

    def path(self, artifact_id, filename):
        manifest = self.get(artifact_id)
        if filename not in manifest["files"]:
            raise KeyError(filename)
        return self.objects / artifact_id / filename

    def active(self, kind, name, required=True):
        with self._db() as db:
            row = db.execute("SELECT artifact_id FROM aliases WHERE kind=? AND name=?", (kind, name)).fetchone()
        if row is None:
            if required:
                raise KeyError(f"No active {kind} for {name}")
            return None
        self.get(row[0])
        return row[0]

    def promote(self, artifact_id):
        manifest = self.get(artifact_id)
        # Check every pinned ancestor before publishing an active pointer.
        for node in self.ancestors(artifact_id):
            self.get(node)
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO aliases VALUES(?,?,?)",
                       (manifest["kind"], manifest["name"], artifact_id))
            db.execute("INSERT INTO runs VALUES(?,?,?,?)", (str(uuid.uuid4()), "promote",
                       canonical_json({"artifact_id": artifact_id}), datetime.now(timezone.utc).isoformat()))

    def list(self, kind=None, active_only=False):
        with self._db() as db:
            if active_only:
                rows = db.execute("SELECT kind,name,artifact_id FROM aliases ORDER BY kind,name").fetchall()
            else:
                rows = db.execute("SELECT kind,name,id FROM artifacts ORDER BY created_at,id").fetchall()
        return [{"kind": k, "name": n, "id": i} for k,n,i in rows if kind is None or k == kind]

    def ancestors(self, artifact_id, inference_only=False):
        visited = set()
        def walk(node):
            if node in visited:
                return
            visited.add(node)
            for dependency in self.get(node)["dependencies"]:
                if not inference_only or dependency["relation"] in self.inference_edges:
                    walk(dependency["id"])
        walk(artifact_id)
        return visited

    def stale_reasons(self, artifact_id):
        reasons = []
        for node in sorted(self.ancestors(artifact_id, inference_only=True)):
            manifest = self.get(node)
            if manifest["kind"] != "eam":
                continue
            current = self.active("eam", manifest["name"], required=False)
            if current and current != node:
                latest = self.get(current)
                if latest["metadata"].get("inference_signature", current) != manifest["metadata"].get("inference_signature", node):
                    reasons.append({"asset": manifest["name"], "pinned": node, "active": current})
        return reasons

    def impact(self, eam_name, candidate=None):
        candidate = candidate or self.active("eam", eam_name)
        replacement = self.get(candidate)
        if replacement["kind"] != "eam" or replacement["name"] != eam_name:
            raise ValueError("Replacement must be an EAM of the same asset")
        dependents = []
        affected = []
        for selected in self.list(active_only=True):
            if selected["kind"] not in {"signal", "dataset", "sam", "backtest"}:
                continue
            matched = []
            for node in self.ancestors(selected["id"], inference_only=True):
                manifest = self.get(node)
                if manifest["kind"] == "eam" and manifest["name"] == eam_name:
                    matched.append((node, manifest))
            if matched:
                dependents.append(selected)
                if any(
                    node != candidate
                    and manifest["metadata"].get("inference_signature", node)
                    != replacement["metadata"].get("inference_signature", candidate)
                    for node, manifest in matched
                ):
                    affected.append(selected)
        order = {"signal":0,"dataset":1,"sam":2,"backtest":3}
        dependents.sort(key=lambda x:(order[x["kind"]],x["name"]))
        affected.sort(key=lambda x:(order[x["kind"]],x["name"]))
        return {"eam": eam_name, "candidate": candidate, "dependents": dependents, "affected": affected,
                "historical_artifacts_remain_valid": True}

    def import_from(self, source, artifact_id):
        """Copy an immutable ancestor closure without changing either store's aliases."""
        item = source.get(artifact_id)
        try:
            self.get(artifact_id)
            return artifact_id
        except KeyError:
            pass
        for parent in item['dependencies']:
            self.import_from(source,parent['id'])
        result = self.register(item['kind'],item['name'],
            {name:source.path(artifact_id,name) for name in item['files']},item['metadata'],
            [(d['id'],d['relation']) for d in item['dependencies']])
        if result != artifact_id:
            raise ValueError("Import changed immutable identity")
        return result

    def publish_release(self, name, artifact_ids, expected_aliases=None):
        """Verify all pinned objects before atomically switching the entire bundle."""
        selected = {}
        for artifact_id in artifact_ids:
            item = self.get(artifact_id)
            slot = (item['kind'],item['name'])
            if slot in selected and selected[slot]['id']!=artifact_id:
                raise ValueError("Release contains duplicate logical slots")
            selected[slot] = item
            for ancestor in self.ancestors(artifact_id):
                self.get(ancestor)
        snapshot = {(r['kind'],r['name']):r['id'] for r in self.list(active_only=True)}
        prospective = {slot:self.get(artifact_id) for slot,artifact_id in snapshot.items()}
        prospective.update(selected)
        for kind,logical_name in selected:
            if (kind=='sam' and ('backtest',logical_name) not in selected
                    and snapshot.get((kind,logical_name))!=selected[(kind,logical_name)]['id']):
                prospective.pop(('backtest',logical_name),None)
        for (kind,logical_name),item in prospective.items():
            if kind=='sam':
                dataset_id = item['metadata']['dataset_id']
                chosen = prospective.get(('dataset',logical_name))
                if chosen is None or chosen['id']!=dataset_id:
                    raise ValueError("SAM release must include its exact dataset")
                from mspm.data.dataset import PortfolioDataset
                ds = PortfolioDataset.load(self.path(dataset_id, 'dataset.npz'))
                if item['metadata'].get('tickers') and list(item['metadata']['tickers']) != ds.tickers:
                    raise ValueError("SAM tickers do not match dataset tickers")
            if kind in {'sam','dataset','signal','backtest'}:
                if kind=='backtest' and item['metadata'].get('model_id')!=prospective.get(('sam',logical_name),{}).get('id'):
                    raise ValueError('Backtest release must match the selected SAM')
                for ancestor in self.ancestors(item['id'],inference_only=True):
                    parent = self.get(ancestor)
                    if parent['kind']=='eam':
                        replacement = selected.get(('eam',parent['name']))
                        chosen_id = replacement['id'] if replacement else self.active('eam',parent['name'])
                        if chosen_id != ancestor:
                            raise ValueError("Release mixes incompatible EAM versions")
        payload = {'artifacts':sorted(artifact_ids)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'release.json'
            path.write_text(canonical_json(payload))
            release_id = self.register('release',name,{'release.json':path},payload,
                                       [(a,'contains') for a in sorted(set(artifact_ids))])
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            current = {(kind,logical_name):artifact_id for kind,logical_name,artifact_id
                       in db.execute('SELECT kind,name,artifact_id FROM aliases')}
            if current!=snapshot:
                raise ValueError('Active aliases changed while preparing release')
            for slot,expected in (expected_aliases or {}).items():
                row = db.execute('SELECT artifact_id FROM aliases WHERE kind=? AND name=?',slot).fetchone()
                if (row[0] if row else None)!=expected:
                    raise ValueError("Active aliases changed while preparing release")
            for (kind,logical_name),item in selected.items():
                db.execute('INSERT OR REPLACE INTO aliases VALUES(?,?,?)',(kind,logical_name,item['id']))
                if (kind=='sam' and ('backtest',logical_name) not in selected
                        and snapshot.get((kind,logical_name))!=item['id']):
                    db.execute("DELETE FROM aliases WHERE kind='backtest' AND name=?",(logical_name,))
            db.execute('INSERT OR REPLACE INTO aliases VALUES(?,?,?)',('release',name,release_id))
            db.execute('INSERT INTO runs VALUES(?,?,?,?)',(str(uuid.uuid4()),'release',
                canonical_json({'release_id':release_id}),datetime.now(timezone.utc).isoformat()))
        return release_id
