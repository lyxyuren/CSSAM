"""Lossless, ordered TXT-to-CSSAM-RefCOCO conversion; no model execution."""
import argparse
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path, PurePosixPath

FILES = {
    "merged_train_trimmed.txt": ("train", "refs(unc).json"),
    "merged_val_trimmed.txt": ("val", "refs(unc).json"),
    **{f"M{i}_val_trimmed.txt": ("val", f"refs(M{i}_val).json") for i in range(1, 4)},
    **{f"M3_L{i}_val_trimmed.txt": ("val", f"refs(M3_L{i}_val).json") for i in range(1, 6)},
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def unbrace(value):
    value = value.strip()
    return value[1:-1] if value.startswith("{") and value.endswith("}") else value


def read_rows(path):
    """Mirror the original five-column parser, retaining the source bytes as text."""
    content = Path(path).read_bytes()
    rows = []
    for line_no, line in enumerate(content.decode("utf-8-sig").splitlines(keepends=True), 1):
        raw = line.rstrip("\r\n")
        ending = line[len(raw):]
        columns = raw.strip().split("\t")
        if len(columns) != 5:
            raise ValueError(f"{path}:{line_no}: expected exactly five tab-separated fields")
        values = [unbrace(c) for c in columns]
        if any(not v for v in values):
            raise ValueError(f"{path}:{line_no}: empty field")
        if values[3] != values[3].strip():
            raise ValueError(f"{path}:{line_no}: JSON loader would strip query whitespace")
        rows.append({"values": values, "source_line": line_no, "source_raw_line": raw,
                     "source_line_ending": ending})
    return rows


@lru_cache(maxsize=None)
def asset_path(root, prefix, relative):
    path = PurePosixPath(relative.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in relative:
        raise ValueError(f"Unsafe relative asset path: {relative}")
    # Pure absolute-path normalization avoids expensive per-component Windows
    # realpath lookups. Assets are copied as regular files into a fresh package.
    base = Path(os.path.abspath(Path(root) / prefix))
    result = Path(os.path.abspath(base.joinpath(*path.parts)))
    if os.path.commonpath([os.path.normcase(str(base)), os.path.normcase(str(result))]) != os.path.normcase(str(base)) or not result.is_file():
        raise FileNotFoundError(result)
    return result


def dump(path, payload):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def convert(txt_dir, data_root, output_dir):
    from PIL import Image
    txt_dir, data_root, output_dir = map(Path, (txt_dir, data_root, output_dir))
    if output_dir.exists():
        raise FileExistsError(f"Use a NEW output directory: {output_dir}")
    all_rows = {name: read_rows(txt_dir / name) for name in FILES}
    image_ids, ann_ids, images, annotations = {}, {}, [], []
    refs_by_file, source_manifest = {}, []
    ref_id = 0
    for name, rows in all_rows.items():
        split, refs_name = FILES[name]
        refs = refs_by_file.setdefault(refs_name, [])
        for row in rows:
            dataset, split_by, img, text, mask = row["values"]
            if img not in image_ids:
                image_path = asset_path(data_root, "images", img)
                with Image.open(image_path) as image:
                    width, height = image.size
                image_id = image_ids[img] = len(images) + 1
                images.append({"id": image_id, "file_name": img, "width": width, "height": height})
            key = (img, mask)
            if key not in ann_ids:
                asset_path(data_root, "masked", mask)
                ann_id = ann_ids[key] = len(annotations) + 1
                annotations.append({"id": ann_id, "image_id": image_ids[img],
                                    "category_id": 1, "mask_path": mask})
            ref_id += 1
            refs.append({"ref_id": ref_id, "image_id": image_ids[img], "ann_id": ann_ids[key],
                         "category_id": 1, "split": split, "dataset": dataset, "split_by": split_by,
                         "sent_ids": [ref_id], "sentences": [{"sent_id": ref_id, "raw": text}],
                         "source_txt": name, "source_line": row["source_line"],
                         "source_raw_line": row["source_raw_line"],
                         "source_line_ending": row["source_line_ending"]})
        triples = [(r["values"][2], r["values"][3], r["values"][4]) for r in rows]
        source_manifest.append({"txt": name, "refs": refs_name, "split": split,
                                "rows": len(rows), "unique_triples": len(set(triples)),
                                "source_sha256": sha256(txt_dir / name)})
    output_dir.mkdir(parents=True)
    dump(output_dir / "instances.json", {
        "info": {"format": "CSSAM RefCOCO-style with external binary masks",
                 "source": "The ten accompanying TXT manifests; each row is preserved in order",
                 "mask_rule": "gt_positive: foreground is any positive mask value",
                 "category_note": "category_id=1 is a generic referred region, not an object class"},
        "images": images, "annotations": annotations,
        "categories": [{"id": 1, "name": "referred_region"}]})
    for name, refs in refs_by_file.items():
        dump(output_dir / name, refs)
    # Independent round-trip through serialized JSON, including original line endings.
    stored = json.loads((output_dir / "instances.json").read_text(encoding="utf-8"))
    im = {i["id"]: i for i in stored["images"]}
    an = {a["id"]: a for a in stored["annotations"]}
    for source in source_manifest:
        refs = json.loads((output_dir / source["refs"]).read_text(encoding="utf-8"))
        refs = [r for r in refs if r["source_txt"] == source["txt"]]
        recovered = []
        for original, ref in zip(all_rows[source["txt"]], refs):
            assert ref["source_line"] == original["source_line"]
            recovered.append((im[ref["image_id"]]["file_name"], ref["sentences"][0]["raw"],
                              an[ref["ann_id"]]["mask_path"]))
        expected = [(r["values"][2], r["values"][3], r["values"][4]) for r in all_rows[source["txt"]]]
        assert recovered == expected, source["txt"]
        raw = "".join(r["source_raw_line"] + r["source_line_ending"] for r in refs).encode("utf-8")
        original_bytes = (txt_dir / source["txt"]).read_bytes()
        if original_bytes.startswith(b"\xef\xbb\xbf"):
            raw = b"\xef\xbb\xbf" + raw
        assert raw == original_bytes, source["txt"]
    manifest = {"schema_version": 1, "image_count": len(images), "mask_annotation_count": len(annotations),
                "sources": source_manifest, "ordered_triples_match": True,
                "source_txt_byte_roundtrip": True, "deduplicated_query_rows": False}
    dump(output_dir / "conversion_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--txt-dir", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True, help="Must not already exist")
    args = parser.parse_args()
    print(json.dumps(convert(args.txt_dir, args.data_root, args.output_dir), ensure_ascii=False, indent=2))
