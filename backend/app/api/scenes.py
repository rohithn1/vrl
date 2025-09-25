from __future__ import annotations

from flask import Blueprint, jsonify, request, current_app
import os
import uuid
import json
from typing import List, Dict

bp = Blueprint("scenes", __name__)


def _custom_cache_dir() -> str:
    # Put custom cache under project root / custom_scenes_cache
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "custom_scenes_cache"))
    os.makedirs(base, exist_ok=True)
    return base


def _safe_join(base: str, rel_path: str) -> str:
    # Normalize and prevent escaping the base directory
    rel_norm = os.path.normpath(rel_path).lstrip(os.sep)
    dest = os.path.abspath(os.path.join(base, rel_norm))
    if not dest.startswith(os.path.abspath(base) + os.sep) and dest != os.path.abspath(base):
        raise ValueError("unsafe path")
    return dest


@bp.get("/scenes")
def list_scenes():  # type: ignore[func-returns-value]
    """List available scene XML files discovered in the repo's mujoco_menagerie."""
    engine = current_app.config["engine"]
    return jsonify(engine.list_scenes())


@bp.post("/scenes/select")
def select_scene():  # type: ignore[func-returns-value]
    """Swap the current scene to the provided path.

    Expects JSON body: { "path": "/abs/path/to/scene.xml" }
    """
    engine = current_app.config["engine"]
    data = request.get_json(silent=True) or {}
    path = data.get("path")
    if not isinstance(path, str):
        return {"ok": False, "error": "missing path"}, 400
    ok = engine.set_scene(path)
    return ({"ok": True} if ok else ({"ok": False, "error": "failed to load scene"}, 400))


@bp.get("/custom_scenes")
def list_custom_scenes():  # type: ignore[func-returns-value]
    """List all cached custom scenes' XMLs under CUSTOM SCENES group."""
    root = _custom_cache_dir()
    results: List[Dict[str, str]] = []
    try:
        for folder in sorted(os.listdir(root)):
            base_dir = os.path.join(root, folder)
            if not os.path.isdir(base_dir):
                continue
            for dirpath, _dirs, files in os.walk(base_dir):
                for fname in files:
                    if fname.lower().endswith('.xml'):
                        full = os.path.join(dirpath, fname)
                        label_rel = os.path.relpath(full, base_dir)
                        results.append({"label": f"{folder}/{label_rel}", "path": full})
    except Exception:
        pass
    # Sort for stability
    results.sort(key=lambda x: x["label"].lower())
    return jsonify(results)


@bp.post("/scenes/custom/upload")
def upload_custom_scene_folder():  # type: ignore[func-returns-value]
    """Upload a directory (provided as multiple files with webkitRelativePath) and cache it.

    Expects multipart/form-data with fields:
      - files: multiple file parts
      - manifest: JSON { "relativePaths": ["dir/file.ext", ...] } in same order as files
    Returns: { ok, id, base_dir, xmls: [ {label, path} ] }
    """
    files = request.files.getlist('files')
    manifest_raw = request.form.get('manifest')
    if not files or not manifest_raw:
        return {"ok": False, "error": "missing files or manifest"}, 400
    try:
        manifest = json.loads(manifest_raw)
        rel_paths: List[str] = manifest.get('relativePaths') or []
    except Exception:
        return {"ok": False, "error": "invalid manifest"}, 400
    if len(rel_paths) != len(files):
        return {"ok": False, "error": "files and manifest length mismatch"}, 400

    # Determine a stable root name from first relative path's top directory
    try:
        top_seg = (rel_paths[0].split('/') or [rel_paths[0]])[0] or 'custom'
    except Exception:
        top_seg = 'custom'
    custom_id = f"{top_seg}-{uuid.uuid4().hex[:8]}"
    base_dir = _safe_join(_custom_cache_dir(), custom_id)
    os.makedirs(base_dir, exist_ok=True)

    # Save all files preserving relative paths
    for f, rel in zip(files, rel_paths):
        try:
            dest_path = _safe_join(base_dir, rel)
        except ValueError:
            continue
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        f.save(dest_path)

    # Find xmls
    xmls: List[Dict[str, str]] = []
    for dirpath, _dirs, files_in_dir in os.walk(base_dir):
        for fname in files_in_dir:
            if fname.lower().endswith('.xml'):
                full = os.path.join(dirpath, fname)
                label_rel = os.path.relpath(full, base_dir)
                xmls.append({"label": label_rel, "path": full})
    xmls.sort(key=lambda x: x["label"].lower())
    if not xmls:
        return {"ok": False, "error": "no xml files found in uploaded folder"}, 400

    return jsonify({"ok": True, "id": custom_id, "base_dir": base_dir, "xmls": xmls}) 