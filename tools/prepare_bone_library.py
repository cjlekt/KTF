"""Build KAF's offline LOD data from unchanged BodyParts3D 4.0 OBJ elements."""
import argparse
import hashlib
import json
import io
from zipfile import ZipFile
from pathlib import Path
import struct

import fast_simplification as qem
import numpy as np
import trimesh

ATTRIBUTION = "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International"
BONES = {
    "humerus": ("left humerus", (0.32, 0.095), (160, 88)),
    "scapula": ("left scapula", (0.20, 0.045), (210, 105)),
    "clavicle": ("left clavicle", (0.42, 0.13), (120, 64)),
    "rib_cage": (None, (0.30, 0.075), (92, 40)),
}


def read_component(file, expected):
    return decode_component(file.read_bytes(), expected, file.name)


def decode_component(data, expected, label):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Hash mismatch: {label}")
    mesh = trimesh.load(io.BytesIO(data), file_type="obj", force="mesh", process=False)
    # Official axes: +X left, +Y posterior, +Z superior, millimetres.
    vertices = mesh.vertices[:, [0, 2, 1]] * (0.001, 0.001, -0.001)
    result = trimesh.Trimesh(vertices, mesh.faces, process=False)
    result.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=10)
    result.remove_unreferenced_vertices()
    if not result.is_winding_consistent:
        trimesh.repair.fix_winding(result)
    if result.is_watertight and result.volume < 0:
        result.invert()
    if not np.all(result.area_faces > 1e-14):
        raise ValueError(f"Degenerate source triangle: {label}")
    return result


def near(mesh, samples):
    answer = []
    for chunk in np.array_split(samples, max(1, (len(samples) + 399) // 400)):
        answer.append(mesh.nearest.on_surface(chunk)[1])
    return np.concatenate(answer)


def measured(original, candidate, samples, seed):
    p, _ = trimesh.sample.sample_surface(original, samples, seed=seed)
    q, _ = trimesh.sample.sample_surface(candidate, samples, seed=seed + 1)
    d = np.concatenate((near(candidate, p), near(original, q)))
    return d


def simplify(original, ratio, floor, lod):
    n = len(original.faces)
    target = min(n, max(floor, round(n * ratio)))
    for candidate_target in sorted(set(min(n, round(target * f)) for f in (1, 1.4, 2, 3, 10))):
        if candidate_target >= n:
            return original.copy()
        p, t = qem.simplify(
            np.asarray(original.vertices).copy(), np.asarray(original.faces, dtype=np.int32).copy(),
            target_count=candidate_target, agg=5, preserve_border=True,
        )
        test = trimesh.Trimesh(p, t, process=False)
        if not len(test.faces) or not test.is_winding_consistent or np.any(test.area_faces < 1e-14):
            continue
        if original.is_watertight != test.is_watertight or original.euler_number != test.euler_number:
            continue
        if original.is_watertight and (test.volume <= 0 or abs(test.volume / original.volume - 1) > (0.03 if lod == 1 else 0.08)):
            continue
        errors = measured(original, test, 560, 917)
        allowed = (0.0009, 0.0025) if lod == 1 else (0.0020, 0.0050)
        if np.percentile(errors, 95) <= allowed[0] and np.max(errors) <= allowed[1]:
            return test
    return original.copy()


def merge_quads(mesh):
    """Merge near-coplanar convex pairs, retaining their original render diagonal."""
    adj = mesh.face_adjacency
    normals = mesh.face_normals
    dot = (normals[adj[:, 0]] * normals[adj[:, 1]]).sum(axis=1)
    candidates = []
    for i in np.flatnonzero(dot > np.cos(np.radians(24))):
        f, g = adj[i]
        a, b = mesh.face_adjacency_edges[i]
        first, second = mesh.faces[f], mesh.faces[g]
        u = int(first[~np.isin(first, [a, b])][0])
        v = int(second[~np.isin(second, [a, b])][0])
        if first[(np.flatnonzero(first == a)[0] + 1) % 3] == b:
            a, b = b, a
        quad = [a, u, b, v]
        p = mesh.vertices[quad]
        segments = np.roll(p, -1, axis=0) - p
        lens = np.linalg.norm(segments, axis=1)
        if max(lens) > 4 * min(lens):
            continue
        dirs = segments / lens[:, None]
        corners = np.cross(dirs, np.roll(dirs, -1, axis=0)) @ (normals[f] + normals[g])
        if np.min(corners) < 0.64:
            continue
        skew = np.max(np.abs(np.sum(dirs * np.roll(dirs, -1, axis=0), axis=1)))
        candidates.append((float(skew + 0.5 * (1 - dot[i])), int(f), int(g), quad))
    used = np.zeros(len(mesh.faces), dtype=bool)
    quads = []
    for _, f, g, quad in sorted(candidates):
        if not used[f] and not used[g]:
            used[[f, g]] = True
            quads.append(quad)
    return np.asarray(quads, dtype="<u4").reshape(-1, 4), mesh.faces[~used].astype("<u4")


def point_at(vertices, coordinate, low, high):
    lo, hi = np.quantile(vertices[:, coordinate], (low, high))
    return np.mean(vertices[(vertices[:, coordinate] >= lo) & (vertices[:, coordinate] <= hi)], axis=0)


def landmarks(kind, p, source_parts, origin):
    def item(name, center, label, mate):
        return dict(name=name, center=center.tolist(), surface=label, connects=mate)
    if kind == "humerus":
        return [item("Головка", point_at(p, 1, .95, .99), "Проксимальный ориентир", "Лопатка"),
                item("Локоть", point_at(p, 1, .01, .06), "Дистальный ориентир", "Предплечье")]
    if kind == "scapula":
        lateral = p[p[:, 0] > np.quantile(p[:, 0], .84)]
        return [item("Суставная впадина", point_at(lateral, 1, .15, .55), "Латеральная область", "Головка"),
                item("Акромион", point_at(lateral, 1, .85, .99), "Верхняя область", "Ключица")]
    if kind == "clavicle":
        return [item("Грудинный конец", point_at(p, 0, 0, .05), "Медиальная область", "Грудина"),
                item("Акромиальный конец", point_at(p, 0, .95, 1), "Латеральная область", "Акромион")]
    manubrium = source_parts["FMA7486"].vertices - origin
    upper = manubrium[manubrium[:, 1] > np.quantile(manubrium[:, 1], 0.65)]
    return [item("Левая грудинная опора", point_at(upper, 0, .84, 1), "Рукоятка грудины", "Левая ключица"),
            item("Правая грудинная опора", point_at(upper, 0, 0, .16), "Рукоятка грудины", "Правая ключица")]


def pack(output, path, vertices, deviation, quads, triangles):
    with (output / path).open("wb") as file:
        file.write(struct.pack("<8sIII", b"KAFLOD2\0", len(vertices), len(quads), len(triangles)))
        for array in (vertices.astype("<f4"), deviation.astype("<f4"), quads, triangles):
            file.write(array.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Official ZIP or directory of extracted FMA-labelled OBJ files")
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    index = json.loads(args.index.read_text(encoding="utf-8-sig"))
    if args.source.is_file():
        with ZipFile(args.source) as archive:
            all_parts = {label: decode_component(archive.read(item["archive_member"]), item["sha256"], label)
                         for label, item in sorted(index["parts"].items())}
    else:
        all_parts = {label: read_component(args.source / (label + ".obj"), item["sha256"])
                     for label, item in sorted(index["parts"].items())}
    meta = dict(source=index["url"], archive_etag=index["archive_etag"], attribution=ATTRIBUTION,
                axis_conversion="millimetres (X,Y,Z) to metres (X,Z,-Y)", groups={},
                preparation={"fast-simplification": qem.__version__, "trimesh":trimesh.__version__,
                             "numpy":np.__version__, "deviation":"bilateral area-weighted nearest-triangle samples per component"})
    for group, (name, ratios, floors) in BONES.items():
        labels = [label for label, item in index["parts"].items()
                  if (item["name"] == name if name else not item["name"].endswith(("humerus","scapula","clavicle")))]
        labels = sorted(labels)
        if not labels or (group == "rib_cage" and len(labels) < 39):
            raise ValueError(f"Missing anatomy in {group}")
        originals = [all_parts[label] for label in labels]
        original = trimesh.util.concatenate(originals)
        origin = original.bounds.mean(axis=0)
        if group == "rib_cage":
            origin[0] = 0.0
        meta["groups"][group] = record = dict(offset=origin.tolist(), source_parts=labels,
            landmarks=landmarks(group, original.vertices - origin, all_parts, origin), levels=[])
        for lod in range(3):
            p, q, t, deviations, distances, qualities = [], [], [], [], [], []
            base = 0
            area = volume = 0.0
            watertight = 0
            for part, source in enumerate(originals):
                mesh = source if lod == 0 else simplify(source, ratios[lod-1], floors[lod-1], lod)
                quads, tris = merge_quads(mesh) if lod else (
                    np.empty((0,4),dtype="<u4"), mesh.faces.astype("<u4"))
                p.append(mesh.vertices - origin)
                q.append(quads + base)
                t.append(tris + base)
                base += len(mesh.vertices)
                deviations.append(np.zeros(len(mesh.vertices)) if lod == 0 else near(source, mesh.vertices))
                if lod:
                    samples = max(80, int(16000 * source.area / original.area))
                    distances.append(measured(source,mesh,samples,23057+part*2))
                e = mesh.edges_unique_length[mesh.edges_unique_inverse].reshape(-1,3)
                qualities.append(4*np.sqrt(3)*mesh.area_faces/np.square(e).sum(axis=1))
                area += mesh.area
                if mesh.is_watertight:
                    watertight += 1
                    volume += mesh.volume
            vertices, deviation, quads, tris = map(np.concatenate,(p,deviations,q,t))
            filename = f"{group}-{lod}.kafmesh"
            pack(args.output, filename, vertices, deviation, quads, tris)
            d = np.concatenate(distances) * 1000 if lod else np.zeros(1)
            quality = np.concatenate(qualities)
            record["levels"].append(dict(file=filename,vertices=len(vertices),quads=len(quads),
                triangle_faces=len(tris),triangles=len(tris)+2*len(quads),sample_count=len(d) if lod else 0,
                mean_mm=float(d.mean()),p95_mm=float(np.percentile(d,95)),max_sample_mm=float(d.max()),
                max_vertex_mm=float(deviation.max()*1000),area_m2=float(area),sum_closed_volume_m3=float(volume),
                closed_components=watertight,source_components=len(originals),
                tri_quality_p05=float(np.percentile(quality,5)),tri_quality_median=float(np.median(quality))))
            print(group, lod, record["levels"][-1], flush=True)
    (args.output / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    (args.output / "source-index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
