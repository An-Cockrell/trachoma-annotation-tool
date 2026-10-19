#!/usr/bin/env python3

"""

Annotation tool for drawing follicle masks from scratch.



Run from any directory. Open http://localhost:8080



Creates ./annotations/images/, ./annotations/masks/, and grader-specific CSV files

in the current working directory on startup.



Controls:

  v         — view mode (default): click to zoom, drag to pan/re-center

  a         — add mode: click+drag to draw a follicle circle

  c         — caliper: draw a line to set reticule diameter to 0.022 × its length

  e         — erase mode: click a blob to erase it; drag a box to erase all inside

  g         — toggle mask overlay on/off

  k         — keep  (saves image + drawn mask + grading form to annotations/)

  d         — discard

"""



import os

import io

import csv
import random
import tempfile
import uuid
from contextlib import contextmanager

import shutil

import threading

import re

import webbrowser



import cv2 as cv

import numpy as np

from PIL import Image, ImageOps

from flask import Flask, g, jsonify, request, send_file



CWD             = os.getcwd()

ANNOTATIONS_DIR = os.path.join(CWD, "annotations")  # updated when an image folder is selected

IMAGES_OUT_DIR  = os.path.join(ANNOTATIONS_DIR, "images")

MASKS_OUT_DIR   = os.path.join(ANNOTATIONS_DIR, "masks")

KEEP_CSV        = "keep.csv"

DISCARD_CSV     = "discard.csv"

GRADES_CSV      = "grades.csv"            # legacy photo-level file; no longer written

EYE_GRADES_CSV  = "eye_grades.csv"        # one row per eye review

CSV_HEADER      = ["grader", "image_path", "mask_path", "follicle_count"]

EYE_GRADES_HEADER = [

    "grader", "eye_id", "side", "decision", "image_count", "image_paths", "mask_paths",

    "tf", "confidence", "notes", "ti", "ti_confidence",
    "annotated_filename", "follicle_count",

]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))



def find_reference_image(stem):

    """Find a reference image beside the script or in the launch directory.



    Matching is case-insensitive and accepts common JPEG/PNG extensions so the

    exemplars still load when the script is launched from a different folder.

    """

    search_dirs = []

    for directory in (SCRIPT_DIR, CWD):

        if directory not in search_dirs:

            search_dirs.append(directory)



    allowed_exts = {".jpg", ".jpeg", ".png"}

    stem_lower = stem.lower()



    for directory in search_dirs:

        try:

            for fname in os.listdir(directory):

                base, ext = os.path.splitext(fname)

                if base.lower() == stem_lower and ext.lower() in allowed_exts:

                    candidate = os.path.join(directory, fname)

                    if os.path.isfile(candidate):

                        return candidate

        except OSError:

            pass



    return None



REF_IMAGES = {

    "sticker-22": find_reference_image("sticker-22"),

    "21":         find_reference_image("21"),

}



app   = Flask(__name__)

STATE = {"ready": False, "grader": ""}



STATE_LOCK = threading.RLock()


@app.before_request
def lock_state():
    STATE_LOCK.acquire()
    g.state_locked = True
    if request.method == "POST" and request.path in {"/mask_edit", "/decide", "/select_photo", "/review_last"}:
        expected = (request.get_json(silent=True) or {}).get("context")
        if expected != state_context():
            return jsonify({"error": "The active photo changed. Reload before continuing."}), 409


@app.teardown_request
def unlock_state(error):
    if g.pop("state_locked", False):
        STATE_LOCK.release()


def state_context():
    return [STATE.get("generation"), STATE.get("idx"), STATE.get("photo_idx"), STATE.get("current_image")]


@contextmanager
def staged_save(image_paths):
    """Stage outputs, then replace them with rollback on ordinary I/O failures."""
    global ANNOTATIONS_DIR, IMAGES_OUT_DIR, MASKS_OUT_DIR
    original = ANNOTATIONS_DIR, IMAGES_OUT_DIR, MASKS_OUT_DIR
    with tempfile.TemporaryDirectory(prefix=".save_", dir=original[0]) as stage:
        destinations = [os.path.join(original[0], name) for name in
                        (keep_csv_name(), discard_csv_name(), eye_grades_csv_name())]
        destinations += [os.path.join(original[1], os.path.basename(p)) for p in image_paths]
        destinations += [os.path.join(original[2], mask_output_name(os.path.basename(p))) for p in image_paths]
        pairs = [(dest, os.path.join(stage, os.path.relpath(dest, original[0]))) for dest in destinations]
        for dest, temp in pairs:
            os.makedirs(os.path.dirname(temp), exist_ok=True)
            if os.path.isfile(dest):
                shutil.copy2(dest, temp)
        ANNOTATIONS_DIR, IMAGES_OUT_DIR, MASKS_OUT_DIR = stage, os.path.join(stage, "images"), os.path.join(stage, "masks")
        try:
            yield original
        finally:
            ANNOTATIONS_DIR, IMAGES_OUT_DIR, MASKS_OUT_DIR = original
        backups = []
        try:
            for number, (dest, temp) in enumerate(pairs):
                if not os.path.isfile(temp):
                    continue
                backup = os.path.join(stage, f"backup_{number}") if os.path.exists(dest) else None
                if backup:
                    shutil.copy2(dest, backup)
                backups.append((dest, backup))
                os.replace(temp, dest)
        except Exception:
            for dest, backup in reversed(backups):
                if backup:
                    os.replace(backup, dest)
                elif os.path.exists(dest):
                    os.unlink(dest)
            raise


def sanitize_grader_initials(initials):

    initials = re.sub(r"[^A-Za-z0-9]+", "", (initials or "").strip().upper())

    return initials[:12]





def current_grader():

    return sanitize_grader_initials(STATE.get("grader", ""))





def grader_filename(base_name, grader=None):

    grader = sanitize_grader_initials(current_grader() if grader is None else grader)

    if not grader:

        return base_name

    stem, ext = os.path.splitext(base_name)

    return f"{stem}_{grader}{ext}"





def keep_csv_name():

    return grader_filename(KEEP_CSV)





def discard_csv_name():

    return grader_filename(DISCARD_CSV)





def eye_grades_csv_name():

    return grader_filename(EYE_GRADES_CSV)





def mask_output_name(image_name, grader=None):

    grader = sanitize_grader_initials(current_grader() if grader is None else grader)

    stem = os.path.splitext(image_name)[0]

    return f"{stem}_{grader}.png" if grader else f"{stem}.png"





# ---------------------------

# Image filter constants

# ---------------------------

CLAHE_BLOCK    = 319    # CLAHE tile size in pixels

CLAHE_SLOPE    = 2.0    # CLAHE clip limit

MIN_LEVEL      = 0      # levels input min (0–255)

MAX_LEVEL      = 255    # levels input max (0–255)

UNSHARP_RADIUS = 1.0    # unsharp mask gaussian radius

UNSHARP_AMOUNT = 0.35   # unsharp mask blend amount





# ---------------------------

# Image processing filters

# ---------------------------

def apply_levels_u8(img_u8: np.ndarray, in_min: int, in_max: int) -> np.ndarray:

    img = img_u8.astype(np.float32)

    img = (img - in_min) * (255.0 / max(1.0, (in_max - in_min)))

    img = np.clip(img, 0, 255).astype(np.uint8)

    return img





def unsharp_mask_filter(img_u8: np.ndarray, radius: float = 1.0, amount: float = 0.35) -> np.ndarray:

    blur  = cv.GaussianBlur(img_u8, ksize=(0, 0), sigmaX=radius, sigmaY=radius)

    sharp = cv.addWeighted(img_u8, 1.0 + amount, blur, -amount, 0)

    return sharp





def clahe_lab(img_rgb_u8: np.ndarray, tile_size_px: int = 319, clip_limit: float = 2.0) -> np.ndarray:

    h, w    = img_rgb_u8.shape[:2]

    tiles_x = max(2, int(round(w / max(1, tile_size_px))))

    tiles_y = max(2, int(round(h / max(1, tile_size_px))))

    lab     = cv.cvtColor(img_rgb_u8, cv.COLOR_RGB2LAB)

    l, a, b = cv.split(lab)

    clahe   = cv.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tiles_x, tiles_y))

    l2      = clahe.apply(l)

    lab2    = cv.merge([l2, a, b])

    return cv.cvtColor(lab2, cv.COLOR_LAB2RGB)





def sharpen_pipeline(img_rgb_u8: np.ndarray) -> np.ndarray:

    out   = clahe_lab(img_rgb_u8, tile_size_px=CLAHE_BLOCK, clip_limit=CLAHE_SLOPE)

    chans = cv.split(out)

    chans = [apply_levels_u8(c, MIN_LEVEL, MAX_LEVEL) for c in chans]

    out   = cv.merge(chans)

    return unsharp_mask_filter(out, radius=UNSHARP_RADIUS, amount=UNSHARP_AMOUNT)





def grayscale_green_pipeline(img_rgb_u8: np.ndarray) -> np.ndarray:

    rgb = sharpen_pipeline(img_rgb_u8)

    return np.ascontiguousarray(rgb[:, :, 1])  # green channel





def saturation_heatmap_pipeline(img_rgb_u8: np.ndarray) -> np.ndarray:

    hsv     = cv.cvtColor(img_rgb_u8, cv.COLOR_RGB2HSV)

    s_inv   = 255 - hsv[:, :, 1]                          # invert: low-sat (white) → bright

    heatmap = cv.applyColorMap(s_inv, cv.COLORMAP_HOT)    # BGR heatmap

    return cv.cvtColor(heatmap, cv.COLOR_BGR2RGB)





def rgb_to_jpeg_bytes(rgb_u8: np.ndarray) -> bytes:

    bgr = cv.cvtColor(rgb_u8, cv.COLOR_RGB2BGR)

    _, buf = cv.imencode('.jpg', bgr, [cv.IMWRITE_JPEG_QUALITY, 92])

    return buf.tobytes()





def gray_to_jpeg_bytes(gray_u8: np.ndarray) -> bytes:

    gray_u8 = np.ascontiguousarray(gray_u8)

    _, buf  = cv.imencode('.jpg', gray_u8, [cv.IMWRITE_JPEG_QUALITY, 92])

    return buf.tobytes()





def compute_filter_variants(img_path: str) -> dict:

    with Image.open(img_path) as im:

        im     = ImageOps.exif_transpose(im)   # bake in EXIF rotation so canvas coords match

        img_np = np.array(im.convert('RGB'))

    sharp = sharpen_pipeline(img_np)

    gray  = np.ascontiguousarray(sharp[:, :, 1])

    sat   = saturation_heatmap_pipeline(img_np)

    return {

        "original":        rgb_to_jpeg_bytes(img_np),

        "sharpen":         rgb_to_jpeg_bytes(sharp),

        "grayscale_green": gray_to_jpeg_bytes(gray),

        "sat_heatmap":     rgb_to_jpeg_bytes(sat),

    }





# ── Setup ──────────────────────────────────────────────────────────────────────



def set_annotation_output_folder(image_folder):
    """Use first four characters of image folder basename for task-specific output.

    Output stays beneath ./annotations/ in the launch directory. For instance,
    /photos/Amhara2026 -> ./annotations/Amha_annotations/.
    """
    global ANNOTATIONS_DIR, IMAGES_OUT_DIR, MASKS_OUT_DIR
    folder_name = os.path.basename(os.path.normpath(os.path.abspath(image_folder)))
    if not folder_name:
        raise ValueError("Cannot determine the image folder name")
    output_name = f"{folder_name[:4]}_annotations"
    ANNOTATIONS_DIR = os.path.join(CWD, "annotations", output_name)
    IMAGES_OUT_DIR = os.path.join(ANNOTATIONS_DIR, "images")
    MASKS_OUT_DIR = os.path.join(ANNOTATIONS_DIR, "masks")
    ensure_output_dirs()
    print(f"Annotations output: {ANNOTATIONS_DIR}", flush=True)


def ensure_output_dirs():

    os.makedirs(IMAGES_OUT_DIR, exist_ok=True)

    os.makedirs(MASKS_OUT_DIR,  exist_ok=True)





# ── CSV helpers ────────────────────────────────────────────────────────────────



def load_seen():

    seen = set()

    for fname in (keep_csv_name(), discard_csv_name()):

        fpath = os.path.join(ANNOTATIONS_DIR, fname)

        if os.path.exists(fpath):

            with open(fpath, newline="") as f:

                for row in csv.DictReader(f):

                    seen.add(row["image_path"])

    return seen





def count_follicles(mask):
    """Count distinct drawn regions in the final mask (8-connected)."""
    if mask is None:
        return 0
    return int(cv.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)[0] - 1)


def ensure_csv_columns(fpath, required_columns):
    """Upgrade an older CSV header without losing existing grading rows."""
    if not os.path.exists(fpath) or os.path.getsize(fpath) == 0:
        return
    with open(fpath, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        old_columns = reader.fieldnames or []
        if all(column in old_columns for column in required_columns):
            return
        rows = list(reader)
    columns = old_columns + [column for column in required_columns if column not in old_columns]
    fd, temp_path = tempfile.mkstemp(prefix=".grading_", suffix=".csv", dir=os.path.dirname(fpath))
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_path, fpath)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def append_row(csv_name, image_path, mask_path, follicle_count=None):
    grader = current_grader()
    fpath = os.path.join(ANNOTATIONS_DIR, csv_name)
    ensure_csv_columns(fpath, CSV_HEADER)
    new_file = not os.path.exists(fpath) or os.path.getsize(fpath) == 0
    columns = CSV_HEADER
    if not new_file:
        with open(fpath, newline="", encoding="utf-8-sig") as f:
            columns = next(csv.reader(f))
    with open(fpath, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new_file:
            w.writeheader()
        w.writerow({"grader": grader, "image_path": image_path,
                    "mask_path": mask_path or "",
                    "follicle_count": "" if follicle_count is None else follicle_count})


def append_eye_grades_row(eye_id, side, decision, image_paths, mask_paths,
                          tf=None, confidence=None, notes="", ti=None, ti_confidence=None,
                          follicle_counts=None):
    """Write one patient row including filenames and per-image follicle counts.

    Existing records are retained without attempting to recover historical counts.
    """
    grader = current_grader()
    fpath = os.path.join(ANNOTATIONS_DIR, eye_grades_csv_name())
    annotated = [(os.path.basename(path), int(count))
                 for path, count in (follicle_counts or {}).items() if int(count) > 0]
    row = {
        "grader": grader,
        "eye_id": eye_id,
        "side": side or "",
        "decision": decision,
        "image_count": len(image_paths),
        "image_paths": "|".join(image_paths),
        "mask_paths": "|".join(mask_paths),
        "tf": "" if tf is None else ("true" if tf else "false"),
        "confidence": "" if confidence is None else str(confidence),
        "notes": notes or "",
        "ti": "" if ti is None else ("true" if ti else "false"),
        "ti_confidence": "" if ti_confidence is None else str(ti_confidence),
        "annotated_filename": "|".join(name for name, _ in annotated),
        "follicle_count": "|".join(str(count) for _, count in annotated),
    }

    ensure_csv_columns(fpath, EYE_GRADES_HEADER)
    new_file = not os.path.exists(fpath) or os.path.getsize(fpath) == 0
    columns = EYE_GRADES_HEADER
    if not new_file:
        with open(fpath, newline="", encoding="utf-8-sig") as f:
            columns = next(csv.reader(f))
    with open(fpath, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return row


def load_reviewed_eye_keys():

    """Return internal eye keys already reviewed by this eye-level version."""

    reviewed = set()

    fpath = os.path.join(ANNOTATIONS_DIR, eye_grades_csv_name())

    if os.path.exists(fpath):

        with open(fpath, newline="") as f:

            for row in csv.DictReader(f):

                eye_id = (row.get("eye_id") or "").strip()

                side   = (row.get("side") or "").strip().upper()

                if eye_id:

                    reviewed.add((eye_id, side))

    return reviewed





# ── Image helpers ──────────────────────────────────────────────────────────────



def natural_key(text):

    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", text)]





def load_images_from_folder(image_folder):

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

    images = []

    for fname in sorted(os.listdir(image_folder), key=natural_key):

        if os.path.splitext(fname)[1].lower() not in exts:

            continue

        images.append(os.path.join(image_folder, fname))

    return images





def load_images_from_txt(txt_path):

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

    images = []

    with open(txt_path) as f:

        for line in f:

            p = line.strip()

            if not p or p.startswith("#"):

                continue

            if os.path.splitext(p)[1].lower() not in exts:

                continue

            if os.path.isfile(p):

                images.append(p)

    return images





def load_images_from_csv(csv_path, image_folder):
    """Select images using a two-column patient ID / filename CSV.

    Both columns are required. Patient IDs are preserved as strings (including
    leading zeroes). All listed photos for an ID form one grading group;
    laterality is not inferred from filenames or saved for CSV selections.
    Returns (images, missing, unique_requested, patient_ids_by_path).
    """
    folder_images = load_images_from_folder(image_folder)
    by_name = {}
    by_stem = {}
    for path in folder_images:
        name = os.path.basename(path)
        by_name.setdefault(name.casefold(), []).append(path)
        by_stem.setdefault(os.path.splitext(name)[0].casefold(), []).append(path)

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as file:
        sample = file.read(8192)
        file.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = [row for row in csv.reader(file, dialect)
                if any(cell.strip() for cell in row)]

    if not rows:
        raise ValueError("The CSV is empty.")
    header = [re.sub(r"[^a-z0-9]", "", col.strip().casefold()) for col in rows[0]]
    id_columns = ("patientid", "subjectid", "participantid", "patient", "subject", "id")
    file_columns = ("filename", "imagefilename", "imagefile", "imagepath",
                    "filepath", "file", "image", "photo", "path")
    id_idx = next((header.index(key) for key in id_columns if key in header), None)
    file_idx = next((header.index(key) for key in file_columns if key in header), None)
    if id_idx is None or file_idx is None or id_idx == file_idx:
        raise ValueError("CSV must have headers for patient ID and filename "
                         "(for example: patient_id,filename).")

    images, missing, patient_ids = [], [], {}
    requested = set()
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) <= max(id_idx, file_idx):
            raise ValueError(f"Row {line_number} is missing a patient ID or filename.")
        patient_id = row[id_idx].strip()
        raw = row[file_idx].strip().strip('"').replace("\\", "/")
        if not patient_id or not raw:
            raise ValueError(f"Row {line_number} has an empty patient ID or filename.")
        name = raw.rsplit("/", 1)[-1]
        key = name.casefold()
        if key in requested:
            # Detect conflicting IDs, even for repeated filename entries.
            matches = by_name.get(key, [])
            if len(matches) == 1 and matches[0] in patient_ids and patient_ids[matches[0]] != patient_id:
                raise ValueError(f"Filename {name} is assigned to different patient IDs.")
            continue
        requested.add(key)
        candidates = by_name.get(key, [])
        if not candidates and not os.path.splitext(name)[1]:
            candidates = by_stem.get(key, [])
        if len(candidates) > 1:
            raise ValueError(f"Ambiguous filename in image folder: {name}")
        if not candidates:
            missing.append(name)
            continue
        path = candidates[0]
        if path in patient_ids and patient_ids[path] != patient_id:
            raise ValueError(f"Image {name} is assigned to different patient IDs.")
        patient_ids[path] = patient_id
        images.append(path)
    return images, missing, len(requested), patient_ids


def infer_eye_identity(img_path):

    """

    Infer eye grouping from filename. Recognizes short and long side markers, e.g.:

      1234567890_R_1.jpg

      1234567890_R_2-a.jpg

      1234567890_RIGHT_1-c.jpg

      1234567890_L_1.jpg

      1234567890_LEFT_2.jpg



    R and RIGHT are normalized to side "R"; L and LEFT to "L".

    Anything after the image sequence number (for example "-c") is ignored

    for eye grouping. Thus ID_R_1 and ID_RIGHT_1-c belong to the same eye

    when their subject ID is the same.



    Returns (eye_id, side). If no recognizable eye-side marker is found, the

    image is intentionally treated as its own one-photo eye so unrelated files

    are never merged.

    """

    stem = os.path.splitext(os.path.basename(img_path))[0]



    # Match a side marker near the end of the filename, optionally followed by

    # a numeric image sequence and any suffix such as "-c" or "_alt".

    m = re.match(

        r"^(.*?)[_\-\s]+(RIGHT|LEFT|R|L)(?:[_\-\s]+(\d+)(?:[-_].*)?)?$",

        stem,

        flags=re.IGNORECASE,

    )



    if m:

        subject = m.group(1).rstrip("_- ")

        side_token = m.group(2).upper()

        side = "R" if side_token in {"R", "RIGHT"} else "L"

        return f"{subject}_{side}", side



    return stem, ""





def group_images_by_eye(images, patient_ids=None):
    patient_ids = patient_ids or {}

    groups = []

    index = {}

    for path in images:

        if path in patient_ids:
            # CSV mode: one right eye per patient, identified ONLY by CSV ID.
            # Ignore any apparent laterality or ID encoded in the filename.
            eye_id = patient_ids[path]
            side = ""
        else:
            # Existing folder/.txt workflows retain filename-based eye grouping.
            eye_id, side = infer_eye_identity(path)

        # Keep directory in the internal key so identical names in different

        # folders do not get merged when loading a .txt list.

        internal_key = (os.path.normcase(os.path.abspath(os.path.dirname(path))), eye_id, side)

        if internal_key not in index:

            index[internal_key] = len(groups)

            groups.append({

                "eye_id": eye_id,

                "side": side,

                "review_key": (eye_id, side),

                "images": [],

            })

        groups[index[internal_key]]["images"].append(path)

    for g in groups:

        g["images"].sort(key=lambda p: natural_key(os.path.basename(p)))

    return groups





def blank_mask_for_image(img_path):

    with Image.open(img_path) as im:

        im = ImageOps.exif_transpose(im)

        W, H = im.size

    return np.zeros((H, W), dtype=np.uint8)





def load_current_photo(s, photo_idx=None):

    group = s["queue"][s["idx"]]

    if photo_idx is None:

        photo_idx = s.get("photo_idx", 0)

    photo_idx = max(0, min(int(photo_idx), len(group["images"]) - 1))

    img_path = group["images"][photo_idx]



    cache = s.setdefault("variant_cache", {})
    if img_path not in cache:
        cache[img_path] = compute_filter_variants(img_path)

    s["generation"] = uuid.uuid4().hex
    s["photo_idx"] = photo_idx

    s["current_image"] = img_path

    if img_path not in s["current_masks"]:

        s["current_masks"][img_path] = blank_mask_for_image(img_path)

    s["current_mask"] = s["current_masks"][img_path]

    s["current_variants"] = cache[img_path]





def load_current(s):

    """Initialize the current eye and load its first photo."""

    s.pop("load_error", None)
    s["variant_cache"] = {}
    s["photo_idx"] = 0

    s["current_masks"] = {}

    s["current_mask"] = None

    s["current_image"] = None

    s["current_variants"] = None

    load_current_photo(s, 0)





def mask_to_rgba_png_bytes(mask_u8):

    H, W = mask_u8.shape

    rgba = np.zeros((H, W, 4), dtype=np.uint8)

    rgba[mask_u8 > 0] = [255, 50, 50, 140]

    buf = io.BytesIO()

    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")

    buf.seek(0)

    return buf





# ── HTML ───────────────────────────────────────────────────────────────────────



HTML = """\\

<!DOCTYPE html>

<html>

<head>

<meta charset="utf-8">

<title>Annotation Tool</title>

<style>

  * { box-sizing: border-box; }

  body { font-family: sans-serif; background: #1a1a1a; color: #eee;

         text-align: center; margin: 0; padding: 20px; user-select: none; }



  /* ── Loader ── */

  #loader { max-width: 520px; margin: 80px auto; }

  #loader h2 { font-size: 1.8em; margin-bottom: 6px; }

  #loader p  { color: #aaa; margin-bottom: 20px; }

  #folder-path { font-size: .85em; color: #888; background: #252525;

                 padding: 8px 14px; border-radius: 4px; margin-bottom: 6px;

                 word-break: break-all; min-height: 34px; }

  #manual-entry { display: none; margin: 10px 0; }

  #manual-entry input { width: 100%; padding: 8px 10px; background: #252525;

                        color: #eee; border: 1px solid #444; border-radius: 4px;

                        font-size: .9em; margin-bottom: 6px; }

  #load-error  { color: #f44336; margin: 8px 0; font-size: .9em; min-height: 1.2em; }

  #folder-stats { color: #4CAF50; margin-top: 10px; font-size: .9em; }



  /* ── Annotator top bar ── */

  #change-folder { font-size: .75em; color: #555; cursor: pointer;

                   text-decoration: underline; margin-bottom: 8px;

                   display: inline-block; }

  #change-folder:hover { color: #888; }

  #info  { font-size: .9em; color: #aaa; margin-bottom: 4px; }

  #fname { font-size: 1em;  color: #ccc; margin-bottom: 8px; word-break: break-all; }

  #status { margin-bottom: 10px; font-size: .9em;

            display: flex; gap: 20px; justify-content: center; align-items: center; }

  .badge        { padding: 2px 10px; border-radius: 4px; font-weight: bold; }

  .badge-erase  { background: #c0392b; color: #fff; }

  .badge-add    { background: #27ae60; color: #fff; }

  .badge-view   { background: #7f8c8d; color: #fff; }

  .badge-on     { background: #2980b9; color: #fff; }

  .badge-off    { background: #555;    color: #aaa; }



  /* ── Main row: canvas + grade panel ── */

  #main-row { display: flex; gap: 20px; justify-content: center; align-items: flex-start; }

  #canvas-col { display: flex; flex-direction: column; align-items: center; }

  #canvas-viewport {

    overflow: auto;

    max-width: 700px;

    max-height: 700px;

    border: 2px solid #444;

    background: #111;

  }

  canvas { display: block; cursor: cell; }

  #btns  { margin-top: 14px; display: flex; gap: 30px; justify-content: center; }



  /* ── Same-eye photo carousel ── */

  #carousel-wrap { width: min(700px, 100%); margin-top: 12px; }

  #carousel-title { font-size: .75em; color: #777; margin-bottom: 7px; }

  #carousel-row { display: flex; align-items: center; gap: 8px; }

  #carousel { display: flex; gap: 8px; overflow-x: auto; padding: 4px 2px 8px; flex: 1; }

  .thumb-btn { padding: 0; background: transparent; border: 2px solid #444; border-radius: 5px;

               flex: 0 0 auto; overflow: hidden; width: 92px; height: 72px; }

  .thumb-btn.active { border-color: #4CAF50; }

  .thumb-btn img { width: 100%; height: 100%; object-fit: cover; display: block; }

  .carousel-nav { padding: 8px 11px; background: #444; color: #ddd; flex: 0 0 auto; }

  .carousel-nav:disabled { opacity: .35; cursor: default; }



  /* ── Reference panel (left) ── */

  #ref-panel {

    width: 230px;

    flex-shrink: 0;

    display: flex;

    flex-direction: column;

    gap: 8px;

    align-items: stretch;

  }

  #ref-panel-label {

    font-size: .72em;

    color: #666;

    text-transform: uppercase;

    letter-spacing: 1.2px;

    text-align: center;

    border-bottom: 1px solid #333;

    padding-bottom: 8px;

    margin-bottom: 2px;

  }

  .ref-img {

    width: 100%;

    display: block;

    border: 1px solid #3a3a3a;

    border-radius: 4px;

    cursor: zoom-in;

    -webkit-user-drag: none;

  }



  /* ── Reference zoom overlay ── */

  #ref-zoom-overlay {

    position: fixed;

    inset: 0;

    background: rgba(0,0,0,0.78);

    display: flex;

    align-items: center;

    justify-content: center;

    z-index: 50;

    pointer-events: none;

  }

  #ref-zoom-img {

    object-fit: contain;

    border: 2px solid #555;

    border-radius: 4px;

    display: block;

  }



  /* ── Grade panel ── */

  #grade-panel {

    background: #252525;

    border: 1px solid #3a3a3a;

    border-radius: 8px;

    padding: 18px 20px;

    width: 230px;

    flex-shrink: 0;

    text-align: left;

  }

  #grade-panel h3 {

    margin: 0 0 14px 0;

    font-size: .8em;

    color: #777;

    text-transform: uppercase;

    letter-spacing: 1.2px;

    text-align: center;

    border-bottom: 1px solid #333;

    padding-bottom: 10px;

  }

  .form-section { margin-bottom: 16px; }

  .form-label {

    font-size: .72em;

    color: #666;

    text-transform: uppercase;

    letter-spacing: .6px;

    margin-bottom: 8px;

  }

  .form-label .req { color: #c0392b; margin-left: 2px; }

  .radio-col { display: flex; flex-direction: column; gap: 7px; }

  .radio-row { display: flex; flex-direction: row; gap: 16px; flex-wrap: wrap; }

  .radio-col label, .radio-row label, .check-label {

    display: flex; align-items: center; gap: 7px;

    cursor: pointer; font-size: .9em; color: #ccc;

  }

  .radio-col input[type="radio"],

  .radio-row input[type="radio"],

  .check-label input[type="checkbox"] {

    accent-color: #4CAF50;

    cursor: pointer;

    width: 14px; height: 14px;

    flex-shrink: 0;

  }

  #notes-input {

    width: 100%;

    background: #1a1a1a;

    border: 1px solid #3a3a3a;

    border-radius: 4px;

    color: #ccc;

    padding: 7px 9px;

    font-size: .85em;

    resize: vertical;

    min-height: 68px;

    font-family: sans-serif;

    user-select: text;

  }

  #notes-input:focus { outline: none; border-color: #555; }

  .form-hint { font-size: .7em; color: #484848; margin-top: 12px; text-align: center; }



  /* ── Keys / done ── */

  #keys  { margin-top: 16px; display: flex; gap: 14px; justify-content: center;

           flex-wrap: wrap; }

  .key-item { display: inline-flex; align-items: center; gap: 5px;

              font-size: .78em; color: #666; }

  kbd { background: #2a2a2a; border: 1px solid #555; border-bottom: 2px solid #444;

        border-radius: 3px; padding: 1px 7px; font-family: monospace;

        font-size: .95em; color: #999; }

  #done  { font-size: 1.4em; margin-top: 40px; color: #4CAF50; display: none; }

  #done-sub { font-size: .75em; color: #666; margin-top: 8px; }



  /* ── Confirm modal ── */

  #confirm-modal { position: fixed; inset: 0; background: rgba(0,0,0,0.65);

                   display: flex; align-items: center; justify-content: center;

                   z-index: 100; }

  #confirm-box   { background: #252525; border: 1px solid #555; border-radius: 10px;

                   padding: 36px 48px; text-align: center; min-width: 300px; }

  #confirm-msg   { font-size: 1.25em; margin-bottom: 8px; color: #eee; }

  #confirm-sub   { font-size: .8em; color: #666; margin-bottom: 28px; }

  #confirm-btns  { display: flex; gap: 16px; justify-content: center; }

  #confirm-back  { background: #444; color: #ccc; }

  #confirm-ok    { color: #fff; }



  .tf-count-label { font-size: .96em; font-weight: 700; transition: color .15s ease; }

  /* ── Grader modal ── */

  #grader-modal { position: fixed; inset: 0; background: rgba(0,0,0,0.72);

                  display: flex; align-items: center; justify-content: center; z-index: 200; }

  #grader-box { background: #252525; border: 1px solid #555; border-radius: 10px;

                padding: 28px 30px; width: min(92vw, 430px); text-align: center; }

  #grader-title { font-size: 1.25em; color: #eee; margin-bottom: 8px; }

  #grader-sub { font-size: .85em; color: #888; margin-bottom: 16px; line-height: 1.4; }

  #grader-input { width: 100%; padding: 10px 12px; background: #1a1a1a; color: #eee;

                  border: 1px solid #444; border-radius: 6px; font-size: 1.05em;

                  text-align: center; text-transform: uppercase; letter-spacing: 1px; }

  #grader-input:focus { outline: none; border-color: #666; }

  #grader-error { color: #f44336; min-height: 1.2em; font-size: .85em; margin: 10px 0 14px; }

  #grader-display { color: #777; margin: 2px 0 12px; font-size: .82em; }



  /* ── Shared buttons ── */

  button { padding: 10px 36px; font-size: 1em; font-weight: bold;

           border: none; border-radius: 6px; cursor: pointer; }

  button:hover { opacity: .85; }

  #bkeep              { background: #4CAF50; color: #fff; }

  #bkeep:disabled     { background: #2a3d2a; color: #4a5e4a; cursor: not-allowed; opacity: 1; }

  #bkeep:disabled:hover { opacity: 1; }

  #bdisc     { background: #f44336; color: #fff; }

  .btn-blue  { background: #2980b9; color: #fff; }

  .btn-grey  { background: #444;    color: #ccc; }

</style>

</head>

<body>



<!-- ════════════════ GRADER MODAL ════════════════ -->

<div id="grader-modal">

  <div id="grader-box">

    <div id="grader-title">Enter grader initials</div>

    <div id="grader-sub">These initials will be appended to this session's CSV filenames and saved mask filenames.</div>

    <input id="grader-input" type="text" maxlength="12" autocomplete="off" spellcheck="false" placeholder="e.g. CB">

    <div id="grader-error"></div>

    <button class="btn-blue" onclick="submitGrader()">Continue</button>

  </div>

</div>



<!-- ════════════════ LOADER ════════════════ -->

<div id="loader">

  <h2>Annotation Tool</h2>

  <p>Select a folder of images to begin annotating follicles.</p>

  <div id="grader-display">Grader: not set</div>



  <div id="folder-path">No folder selected</div>

  <div id="load-error"></div>



  <div style="display:flex; gap:10px; justify-content:center; flex-wrap:wrap; margin-bottom:10px;">

    <button class="btn-blue" onclick="browseFolder()">Load from folder</button>

    <button class="btn-blue" onclick="browseTxtFile()">Load from .txt file</button>
    <button class="btn-blue" onclick="browseCsvFile()">Load subset from CSV</button>

    <button class="btn-grey" onclick="toggleManual()">Enter path manually</button>

  </div>



  <div id="manual-entry">

    <input id="manual-path" type="text" placeholder="/path/to/folder, /path/to/list.txt, or /path/to/list.csv"

           onkeydown="if(event.key==='Enter') loadManual(document.getElementById('manual-path').value)">

    <button class="btn-blue"

            onclick="loadManual(document.getElementById('manual-path').value)">Go</button>

  </div>



  <div id="folder-stats"></div>

</div>



<!-- ════════════════ ANNOTATOR ════════════════ -->

<div id="annotator" style="display:none">

  <span id="change-folder" onclick="showLoader()">▲ Change Folder</span>

  <div id="info">Loading…</div>

  <div id="fname"></div>

  <div id="status">

    <span>Mode: <span id="mode-badge" class="badge badge-add">ADD</span></span>

    <button type="button" onclick="setEditMode('caliper')">Caliper (c)</button>
    <span id="caliper-status">Caliper: draw a line; reticule diameter = 0.022 × length</span>

    <span>Mask: <span id="mask-badge" class="badge badge-on">ON</span></span>

    <span>Filter: <span id="filter-badge" class="badge badge-off">ORIGINAL</span></span>

    <span>Zoom: <span id="zoom-badge" class="badge badge-off">100%</span></span>

    <span>Grader: <span id="grader-badge" class="badge badge-off">--</span></span>

  </div>



  <!-- Main row: ref panel | canvas | grade panel -->

  <div id="main-row">

    <div id="ref-panel">

      <div id="ref-panel-label">Reference</div>

      <img class="ref-img" id="ref-sticker22" src="/ref_img/sticker-22" draggable="false" alt="sticker-22">

      <img class="ref-img" id="ref-21"        src="/ref_img/21"         draggable="false" alt="21">

    </div>



    <div id="canvas-col">

      <div id="canvas-viewport">

        <canvas id="c"></canvas>

      </div>

      <div id="carousel-wrap">

        <div id="carousel-title">Photos from this eye</div>

        <div id="carousel-row">

          <button class="carousel-nav" id="prev-photo" type="button">◀</button>

          <div id="carousel"></div>

          <button class="carousel-nav" id="next-photo" type="button">▶</button>

        </div>

      </div>

      <div id="btns">

        <button id="bdisc" onclick="promptDecide('discard')">Discard (d)</button>

        <button id="bkeep" onclick="promptDecide('keep')" disabled>Keep (k)</button>
        <button id="breview" class="btn-grey" onclick="reviewLastPatient()" style="padding:10px 16px;">Review Last Patient</button>

      </div>

    </div>



    <div id="grade-panel">

      <h3>Grading</h3>



      <!-- TF — mandatory -->

      <div class="form-section">

        <div class="form-label">TF Grade <span class="req">*</span></div>

        <div class="radio-col">

          <label><input type="radio" name="tf" value="true"> <span id="tf-grade-label" class="tf-count-label" style="color:#f44336">TF</span></label>

          <label><input type="radio" name="tf" value="false"> <span id="no-tf-grade-label" class="tf-count-label" style="color:#4CAF50">No TF</span></label>

        </div>

        <div id="follicle-live" style="margin-top:12px; padding:10px 8px; background:#1a1a1a; border:1px solid #3a3a3a; border-radius:5px; color:#a8dfa9; font-size:.86em; line-height:1.5;">Follicles: 0 in this photo | 0 in this eye</div>

      </div>



      <!-- Confidence — mandatory -->

      <div class="form-section">

        <div class="form-label">Confidence (0–3) <span class="req">*</span></div>

        <div class="radio-row">

          <label><input type="radio" name="confidence" value="0"> 0</label>

          <label><input type="radio" name="confidence" value="1"> 1</label>

          <label><input type="radio" name="confidence" value="2"> 2</label>

          <label><input type="radio" name="confidence" value="3"> 3</label>

        </div>

      </div>



      <!-- Notes — optional -->

      <div class="form-section">

        <div class="form-label">Notes</div>

        <textarea id="notes-input" placeholder="Optional notes…"></textarea>

      </div>



      <!-- TI — optional -->

      <div class="form-section">

        <div class="form-label">TI</div>

        <label class="check-label">

          <input type="checkbox" id="ti-check"> TI present

        </label>

      </div>



      <!-- TI confidence — optional -->

      <div class="form-section">

        <div class="form-label">TI Confidence (0–3)</div>

        <div class="radio-row">

          <label><input type="radio" name="ti_confidence" value="0"> 0</label>

          <label><input type="radio" name="ti_confidence" value="1"> 1</label>

          <label><input type="radio" name="ti_confidence" value="2"> 2</label>

          <label><input type="radio" name="ti_confidence" value="3"> 3</label>

        </div>

      </div>



      <div class="form-hint">* required to keep</div>

    </div>

  </div><!-- /main-row -->



  <div id="keys">

    <span class="key-item"><kbd>v</kbd> view / pan</span>

    <span class="key-item"><kbd>a</kbd> add follicle</span>
    <span class="key-item"><kbd>c</kbd> calibrate reticule diameter</span>

    <span class="key-item"><kbd>e</kbd> erase mode</span>

    <span class="key-item"><kbd>g</kbd> toggle mask</span>

    <span class="key-item"><kbd>k</kbd> keep</span>

    <span class="key-item"><kbd>d</kbd> discard</span>

    <span class="key-item"><kbd>1</kbd> original</span>

    <span class="key-item"><kbd>2</kbd> sharpen</span>

    <span class="key-item"><kbd>3</kbd> gray-green</span>

    <span class="key-item"><kbd>4</kbd> sat-map</span>

    <span class="key-item"><kbd>[</kbd>/<kbd>]</kbd> previous/next photo</span>

  </div>

  <button id="review-done" class="btn-grey" onclick="reviewLastPatient()" style="display:none;margin:14px auto;">Review Last Patient</button>
  <div id="done">

    <div id="done-msg"></div>

    <div id="done-sub">

      <span style="cursor:pointer;text-decoration:underline;color:#888"

            onclick="showLoader()">Load a different folder</span>

    </div>

  </div>

</div>



<!-- ════════════════ REF ZOOM OVERLAY ════════════════ -->

<div id="ref-zoom-overlay" style="display:none">

  <img id="ref-zoom-img" draggable="false" alt="">

</div>



<!-- ════════════════ CONFIRM MODAL ════════════════ -->

<div id="confirm-modal" style="display:none">

  <div id="confirm-box">

    <div id="confirm-msg"></div>

    <div id="confirm-sub"><kbd>Enter</kbd> confirm    <kbd>Esc</kbd> go back</div>

    <div id="confirm-btns">

      <button id="confirm-back" onclick="closeConfirm()">Go back</button>

      <button id="confirm-ok"   onclick="confirmDecide()">Confirm</button>

    </div>

  </div>

</div>



<script>

const canvas   = document.getElementById('c');

const ctx      = canvas.getContext('2d');

const viewport = document.getElementById('canvas-viewport');



let baseImg         = null;

let maskImg         = null;

let showMask        = true;

let editMode        = 'view';

let dragStart          = null;

let addDragClientStart = null;

let deleteBoxAnchor    = null;

let viewPanAnchor      = null;

let pending            = false;
let activeContext = null;
const calipers = new Map();
let caliperStart = null;
let reticulePos = null;

function caliperKey() {
  return JSON.stringify(activeContext && [activeContext[0], activeContext[3]]);
}

function calibratedRadius() {
  const line = calipers.get(caliperKey());
  return line ? Math.hypot(line.end.x - line.start.x, line.end.y - line.start.y) * 0.022 / 2 : null;
}

function setEditMode(mode) {
  dragStart = addDragClientStart = deleteBoxAnchor = viewPanAnchor = caliperStart = reticulePos = null;
  editMode = mode;
  updateModeUI();
  redraw();
}


const DRAG_THRESHOLD   = 5;



const ZOOM_LEVELS = [1.0, 1.5, 2.0, 2.5];

let zoomIndex = 0;

let baseDisplayWidth  = 0;

let baseDisplayHeight = 0;



let currentFilter  = 'original';

let filterVariants = {};

let eyeImages      = [];

let activePhotoIdx = 0;

let currentGrader  = "";



function setGraderUI(grader) {

  currentGrader = grader || '';

  document.getElementById('grader-display').textContent = 'Grader: ' + (currentGrader || 'not set');

  document.getElementById('grader-badge').textContent = currentGrader || '--';

  document.getElementById('grader-badge').className = currentGrader ? 'badge badge-on' : 'badge badge-off';

}



async function submitGrader() {

  const input = document.getElementById('grader-input');

  const errorEl = document.getElementById('grader-error');

  errorEl.textContent = '';



  try {

    const response = await fetch('/set_grader', {

      method: 'POST',

      headers: { 'Content-Type': 'application/json' },

      body: JSON.stringify({ grader: input.value }),

    });

    const res = await response.json();

    if (!response.ok || res.error) {

      errorEl.textContent = res.error || 'Could not save grader initials.';

      return;

    }

    setGraderUI(res.grader);

    input.value = res.grader;

    document.getElementById('grader-modal').style.display = 'none';

  } catch (err) {

    console.error(err);

    errorEl.textContent = 'Could not communicate with the Python server.';

  }

}



document.addEventListener('DOMContentLoaded', () => {

  const input = document.getElementById('grader-input');

  input.addEventListener('keydown', e => {

    if (e.key === 'Enter') {

      e.preventDefault();

      submitGrader();

    }

  });

  setTimeout(() => input.focus(), 0);

});



// ── Form validation ───────────────────────────────────────────────────────────



function getTFValue() {

  const el = document.querySelector('input[name="tf"]:checked');

  return el ? el.value : null;

}



function getConfidenceValue() {

  const el = document.querySelector('input[name="confidence"]:checked');

  return el ? el.value : null;

}



function validateForm() {

  const ok = getTFValue() !== null && getConfidenceValue() !== null;

  document.getElementById('bkeep').disabled = !ok;

}



function resetForm() {

  document.querySelectorAll('input[name="tf"]').forEach(r => { r.checked = false; });

  document.querySelectorAll('input[name="confidence"]').forEach(r => { r.checked = false; });

  document.getElementById('notes-input').value = '';

  document.getElementById('ti-check').checked  = false;

  document.querySelectorAll('input[name="ti_confidence"]').forEach(r => { r.checked = false; });

  validateForm();

}



document.querySelectorAll('input[name="tf"], input[name="confidence"]').forEach(r => {

  r.addEventListener('change', validateForm);

});



// ── Reference image zoom ──────────────────────────────────────────────────────



function showRefZoom(img) {

  const rect    = canvas.getBoundingClientRect();

  const w       = rect.width  || 700;

  const h       = rect.height || 700;

  const overlay = document.getElementById('ref-zoom-overlay');

  const zoomImg = document.getElementById('ref-zoom-img');

  zoomImg.src          = img.src;

  zoomImg.style.width  = w + 'px';

  zoomImg.style.height = h + 'px';

  overlay.style.display = 'flex';

}



function hideRefZoom() {

  document.getElementById('ref-zoom-overlay').style.display = 'none';

}



document.querySelectorAll('.ref-img').forEach(img => {

  img.addEventListener('mousedown', e => {

    e.preventDefault();

    showRefZoom(img);

    function onUp() {

      hideRefZoom();

      document.removeEventListener('mouseup', onUp);

    }

    document.addEventListener('mouseup', onUp);

  });

});



// ── Loader ───────────────────────────────────────────────────────────────────



function setError(msg) {

  document.getElementById('load-error').textContent = msg || '';

}



function toggleManual() {

  const el = document.getElementById('manual-entry');

  el.style.display = el.style.display === 'none' ? 'block' : 'none';

}



async function browseFolder() {

  setError('');

  const res = await fetch('/browse').then(r => r.json());

  if (!res.folder) {

    if (res.error) {

      setError('Native browser unavailable: ' + res.error);

      document.getElementById('manual-entry').style.display = 'block';

    }

    return;

  }

  await loadFolder(res.folder);

}



async function browseTxtFile() {

  setError('');

  const res = await fetch('/browse_file').then(r => r.json());

  if (!res.path) {

    if (res.error) {

      setError('Native browser unavailable: ' + res.error);

      document.getElementById('manual-entry').style.display = 'block';

    }

    return;

  }

  await loadTxt(res.path);

}



function loadManual(val) {

  if (!val || !val.trim()) { setError('No path specified.'); return; }

  if (val.trim().toLowerCase().endsWith('.txt')) {

    loadTxt(val.trim());

  } else {

    loadFolder(val.trim());

  }

}



async function browseCsvFile() {
  setError('');
  const res = await fetch('/browse_csv').then(r => r.json());
  if (!res.path) {
    if (res.error) setError('Native file browser unavailable: ' + res.error);
    return;
  }
  await loadCsv(res.path);
}

async function loadCsv(csvPath) {
  if (!csvPath || !csvPath.trim()) { setError('No CSV selected.'); return; }
  setError('');
  // CSV provides patient IDs plus image filenames; choose the image folder.
  const res = await fetch('/browse').then(r => r.json());
  if (!res.folder) {
    if (res.error) setError('Folder picker unavailable: ' + res.error);
    return;
  }
  document.getElementById('folder-path').textContent = res.folder + ' (filtered by ' + csvPath + ')';
  try {
    const response = await fetch('/load_csv', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({path: csvPath, folder: res.folder}),
    });
    const result = await response.json();
    if (!response.ok || result.error) {
      setError(result.error || 'Unable to load CSV');
      return;
    }
    startAnnotating(res.folder, result);
    if (result.missing_count) {
      const example = result.missing_examples.join(', ');
      window.alert(`${result.matched} images matched. ${result.missing_count} CSV filenames were not found in the chosen folder.` +
                   (example ? `\nExamples: ${example}` : ''));
    }
  } catch (err) {
    console.error(err);
    setError('Unable to load the CSV: ' + err);
  }
}

async function loadFolder(folder) {

  if (!folder || !folder.trim()) { setError('No folder specified.'); return; }

  setError('');

  document.getElementById('folder-path').textContent = folder;



  try {

    const response = await fetch('/load_folder', {

      method:  'POST',

      headers: { 'Content-Type': 'application/json' },

      body:    JSON.stringify({ folder: folder.trim() }),

    });



    const text = await response.text();

    let res;

    try {

      res = JSON.parse(text);

    } catch (err) {

      console.error('Server response:', text);

      setError('Python encountered an error while loading the folder. Check Terminal for details.');

      return;

    }



    if (!response.ok || res.error) {

      setError(res.error || 'Unable to load folder.');

      return;

    }

    startAnnotating(folder, res);

  } catch (err) {

    console.error(err);

    setError('Could not communicate with the Python server: ' + err);

  }

}



async function loadTxt(path) {

  if (!path || !path.trim()) { setError('No file specified.'); return; }

  setError('');

  document.getElementById('folder-path').textContent = path;



  try {

    const response = await fetch('/load_txt', {

      method:  'POST',

      headers: { 'Content-Type': 'application/json' },

      body:    JSON.stringify({ path: path.trim() }),

    });



    const text = await response.text();

    let res;

    try {

      res = JSON.parse(text);

    } catch (err) {

      console.error('Server response:', text);

      setError('Python encountered an error while loading the image list. Check Terminal for details.');

      return;

    }



    if (!response.ok || res.error) {

      setError(res.error || 'Unable to load image list.');

      return;

    }

    startAnnotating(path, res);

  } catch (err) {

    console.error(err);

    setError('Could not communicate with the Python server: ' + err);

  }

}



async function startAnnotating(label, res) {
  pending = true;
  try {

  document.getElementById('folder-stats').textContent =

    res.total_images + ' images in ' + res.total + ' eyes  |  ' +

    res.seen  + ' eyes already reviewed  |  ' +

    res.remaining + ' eyes remaining';



  document.getElementById('loader').style.display    = 'none';

  document.getElementById('annotator').style.display = 'block';

  document.getElementById('done').style.display      = 'none';
  updateReviewButton(false);

  canvas.style.display = 'block';

  document.getElementById('btns').style.display      = 'flex';

  document.getElementById('grade-panel').style.display = 'block';

  await load();
  } finally { pending = false; }
}



function updateReviewButton(enabled) {
  const main = document.getElementById('breview');
  const done = document.getElementById('review-done');
  if (main) main.disabled = !enabled;
  // The end-of-queue review button is controlled by load().
}

function readForm() {
  const ti = document.querySelector('input[name="ti_confidence"]:checked');
  return {decision:'keep', tf:getTFValue() === null ? null : getTFValue() === 'true',
    confidence:getConfidenceValue(), notes:document.getElementById('notes-input').value,
    ti:document.getElementById('ti-check').checked, ti_confidence:ti ? ti.value : null};
}

async function reviewLastPatient() {
  if (pending) return;
  pending = true;
  try {


  const response = await fetch('/review_last', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({context:activeContext, form:readForm()})});
  const result = await response.json();
  if (!response.ok || result.error) {
    alert(result.error || 'Unable to review last patient.');
    return;
  }
  document.getElementById('done').style.display = 'none';
  document.getElementById('btns').style.display = 'flex';
  canvas.style.display = 'block';
  await load();

  } catch (error) {
    canvas.style.display = 'none';
    activeContext = null;
    alert('Unable to complete the operation. Reload the image selection before continuing. ' + error);
  } finally { pending = false; }
}

function showLoader() {

  document.getElementById('annotator').style.display = 'none';

  document.getElementById('loader').style.display    = 'block';

  document.getElementById('folder-stats').textContent = '';

  setError('');

}



// ── Utilities ────────────────────────────────────────────────────────────────



async function loadBlobImage(blob) {
  const url = URL.createObjectURL(blob);
  try { return await loadImg(url); }
  finally { URL.revokeObjectURL(url); }
}

function loadImg(src) {

  return new Promise((res, rej) => {

    const i = new Image();

    i.onload  = () => res(i);

    i.onerror = rej;

    i.src     = src;

  });

}



function clientToImage(e) {

  const rect   = canvas.getBoundingClientRect();

  const scaleX = canvas.width  / rect.width;

  const scaleY = canvas.height / rect.height;

  return {

    x: Math.round((e.clientX - rect.left) * scaleX),

    y: Math.round((e.clientY - rect.top)  * scaleY),

  };

}



function redraw(circlePreview, boxPreview, linePreview) {

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (baseImg) ctx.drawImage(baseImg, 0, 0);

  if (showMask && maskImg) ctx.drawImage(maskImg, 0, 0);

  const radius = calibratedRadius();
  document.getElementById('caliper-status').textContent = radius === null
    ? 'Caliper: draw a line; reticule diameter = 0.022 × length'
    : `Reticule diameter: ${(radius * 2).toFixed(2)} image px (0.022 × caliper)`;
  const line = linePreview || (editMode === 'caliper' && calipers.get(caliperKey()));
  if (line) {
    ctx.beginPath();
    ctx.moveTo(line.start.x, line.start.y);
    ctx.lineTo(line.end.x, line.end.y);
    ctx.strokeStyle = '#00ffff';
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  if (!circlePreview && editMode === 'add' && reticulePos && radius !== null) {
    ctx.beginPath();
    ctx.arc(reticulePos.x, reticulePos.y, radius, 0, Math.PI * 2);
    ctx.strokeStyle = '#00ffff';
    ctx.lineWidth = 1;
    ctx.stroke();
  }
  if (circlePreview) {

    const { x, y, r } = circlePreview;

    ctx.beginPath();

    ctx.arc(x, y, Math.max(1, r), 0, Math.PI * 2);

    ctx.fillStyle   = 'rgba(255, 255, 0, 0.35)';

    ctx.fill();

    ctx.strokeStyle = 'rgba(255, 220, 0, 0.9)';

    ctx.lineWidth   = 2;

    ctx.stroke();

  }

  if (boxPreview) {

    const { x0, y0, x1, y1 } = boxPreview;

    ctx.fillStyle   = 'rgba(255, 80, 80, 0.15)';

    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);

    ctx.strokeStyle = 'rgba(255, 80, 80, 0.9)';

    ctx.lineWidth   = 2;

    ctx.setLineDash([6, 3]);

    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);

    ctx.setLineDash([]);

  }

}



function updateModeUI() {

  const badge = document.getElementById('mode-badge');

  if (editMode === 'caliper') {
    badge.textContent = 'CALIPER';
    badge.className = 'badge badge-view';
    canvas.style.cursor = 'crosshair';
  } else if (editMode === 'delete') {

    badge.textContent   = 'ERASE';

    badge.className     = 'badge badge-erase';

    canvas.style.cursor = 'crosshair';

  } else if (editMode === 'add') {

    badge.textContent   = 'ADD';

    badge.className     = 'badge badge-add';

    canvas.style.cursor = 'cell';

  } else {

    badge.textContent   = 'VIEW';

    badge.className     = 'badge badge-view';

    canvas.style.cursor = ZOOM_LEVELS[zoomIndex] > 1 ? 'grab' : 'default';

  }

}



function updateMaskUI() {

  const badge = document.getElementById('mask-badge');

  badge.textContent = showMask ? 'ON' : 'OFF';

  badge.className   = showMask ? 'badge badge-on' : 'badge badge-off';

}



function updateFilterUI() {

  const badge  = document.getElementById('filter-badge');

  const labels = { original: 'ORIGINAL', sharpen: 'SHARPEN', grayscale_green: 'GRAY-G', sat_heatmap: 'SAT-MAP' };

  badge.textContent = labels[currentFilter] || currentFilter.toUpperCase();

  badge.className   = currentFilter === 'original' ? 'badge badge-off' : 'badge badge-on';

}



function updateZoomUI() {

  const pct = Math.round(ZOOM_LEVELS[zoomIndex] * 100);

  const badge = document.getElementById('zoom-badge');

  badge.textContent = pct + '%';

  badge.className = zoomIndex === 0 ? 'badge badge-off' : 'badge badge-on';

}



function applyZoom() {

  const factor = ZOOM_LEVELS[zoomIndex];

  canvas.style.width  = Math.round(baseDisplayWidth  * factor) + 'px';

  canvas.style.height = Math.round(baseDisplayHeight * factor) + 'px';

  updateZoomUI();

  updateModeUI();

}



function resetZoom() {

  zoomIndex = 0;

  if (baseDisplayWidth > 0 && baseDisplayHeight > 0) applyZoom();

  viewport.scrollLeft = 0;

  viewport.scrollTop  = 0;

}



function cycleZoom(clientX, clientY) {

  const oldRect = canvas.getBoundingClientRect();

  const imageXFraction = oldRect.width  > 0 ? (clientX - oldRect.left) / oldRect.width  : 0.5;

  const imageYFraction = oldRect.height > 0 ? (clientY - oldRect.top)  / oldRect.height : 0.5;



  zoomIndex = (zoomIndex + 1) % ZOOM_LEVELS.length;

  applyZoom();



  // Keep the clicked region near the center of the viewport after zooming.

  const newDisplayW = baseDisplayWidth  * ZOOM_LEVELS[zoomIndex];

  const newDisplayH = baseDisplayHeight * ZOOM_LEVELS[zoomIndex];

  viewport.scrollLeft = Math.max(0, imageXFraction * newDisplayW - viewport.clientWidth  / 2);

  viewport.scrollTop  = Math.max(0, imageYFraction * newDisplayH - viewport.clientHeight / 2);

}



function setFilter(f) {

  if (!filterVariants[f]) return;

  currentFilter = f;

  baseImg       = filterVariants[f];

  updateFilterUI();

  redraw();

}



// ── Same-eye photo carousel ──────────────────────────────────────────────────



function renderCarousel(images, activeIdx) {

  eyeImages = images || [];

  activePhotoIdx = activeIdx || 0;

  const strip = document.getElementById('carousel');

  strip.innerHTML = '';



  eyeImages.forEach((item, i) => {

    const btn = document.createElement('button');

    btn.type = 'button';

    btn.className = 'thumb-btn' + (i === activePhotoIdx ? ' active' : '');

    btn.title = item.filename;



    const img = document.createElement('img');

    img.src = '/thumbnail?i=' + i + '&t=' + Date.now();

    img.alt = item.filename;

    btn.appendChild(img);

    btn.addEventListener('click', () => selectPhoto(i));

    strip.appendChild(btn);

  });

  updateCarouselNav();

}



function updateCarouselNav() {

  document.getElementById('prev-photo').disabled = activePhotoIdx <= 0;

  document.getElementById('next-photo').disabled = activePhotoIdx >= eyeImages.length - 1;

  document.querySelectorAll('.thumb-btn').forEach((b, i) => {

    b.classList.toggle('active', i === activePhotoIdx);

  });

}



async function selectPhoto(i) {
  if (pending) return;
  pending = true;
  try {


  if (i < 0 || i >= eyeImages.length || i === activePhotoIdx) return;

  const resp = await fetch('/select_photo', {

    method: 'POST',

    headers: { 'Content-Type': 'application/json' },

    body: JSON.stringify({ index: i, context: activeContext }),

  });

  if (!resp.ok) {

    alert(await resp.text());

    return;

  }

  activeContext = (await resp.json()).context;
  activePhotoIdx = i;

  updateCarouselNav();

  document.getElementById('fname').textContent = eyeImages[i].filename;

  currentFilter = 'original';

  updateFilterUI();

  await loadPhotoAssets(true);  // preserve current zoom while moving within the same eye


  } catch (error) {
    canvas.style.display = 'none';
    activeContext = null;
    alert('Unable to complete the operation. Reload the image selection before continuing. ' + error);
  } finally { pending = false; }
}



document.getElementById('prev-photo').addEventListener('click', () => selectPhoto(activePhotoIdx - 1));

document.getElementById('next-photo').addEventListener('click', () => selectPhoto(activePhotoIdx + 1));



// ── Data fetching ─────────────────────────────────────────────────────────────



async function fetchMask() {

  const resp = await fetch('/mask_png?t=' + Date.now());

  if (!resp.ok) return null;

  return loadBlobImage(await resp.blob());

}



async function loadPhotoAssets(preserveZoom = false) {

  dragStart = addDragClientStart = deleteBoxAnchor = viewPanAnchor = caliperStart = reticulePos = null;
  const savedZoomIndex = zoomIndex;

  const savedScrollLeft = viewport.scrollLeft;

  const savedScrollTop  = viewport.scrollTop;



  const t = Date.now();

  const [imgOrig, imgSharp, imgGray, imgSat, msk] = await Promise.all([

    loadImg('/image_variant?f=original&t='        + t),

    loadImg('/image_variant?f=sharpen&t='         + t),

    loadImg('/image_variant?f=grayscale_green&t=' + t),

    loadImg('/image_variant?f=sat_heatmap&t='     + t),

    fetchMask(),

  ]);

  filterVariants = { original: imgOrig, sharpen: imgSharp, grayscale_green: imgGray, sat_heatmap: imgSat };

  baseImg       = filterVariants[currentFilter];

  maskImg       = msk;

  canvas.width  = imgOrig.naturalWidth;

  canvas.height = imgOrig.naturalHeight;



  // Match the old 700 x 700 maximum display size at 100% zoom.

  const fitScale = Math.min(1, 700 / imgOrig.naturalWidth, 700 / imgOrig.naturalHeight);

  baseDisplayWidth  = Math.round(imgOrig.naturalWidth  * fitScale);

  baseDisplayHeight = Math.round(imgOrig.naturalHeight * fitScale);

  viewport.style.width  = baseDisplayWidth + 'px';

  viewport.style.height = baseDisplayHeight + 'px';

  canvas.style.display = 'block';



  if (preserveZoom) {

    zoomIndex = Math.max(0, Math.min(savedZoomIndex, ZOOM_LEVELS.length - 1));

    applyZoom();

    viewport.scrollLeft = savedScrollLeft;

    viewport.scrollTop  = savedScrollTop;

  } else {

    resetZoom();

  }



  redraw();
  await refreshFollicleCount();

}



async function load() {

  const d = await fetch('/current').then(r => r.json());
  if (d.error) { alert(d.error); return; }
  activeContext = d.context;

  updateReviewButton(!!d.can_review);
  if (d.done) {

    canvas.style.display = 'none';

    viewport.style.display = 'none';

    document.getElementById('carousel-wrap').style.display = 'none';

    document.getElementById('btns').style.display        = 'none';

    document.getElementById('grade-panel').style.display = 'none';

    document.getElementById('done').style.display        = 'block';
    document.getElementById('review-done').style.display = d.can_review ? 'block' : 'none';

    document.getElementById('done-msg').textContent      = d.message;

    document.getElementById('info').textContent          = '';

    return;

  }



  viewport.style.display = 'block';

  document.getElementById('carousel-wrap').style.display = 'block';

  document.getElementById('grade-panel').style.display = 'block';

  document.getElementById('info').textContent =

    d.reviewed + ' / ' + d.total + ' eyes reviewed  |  ' + d.remaining + ' remaining  |  ' +

    d.images.length + ' photos in this eye';

  if (d.grader) setGraderUI(d.grader);

  document.getElementById('fname').textContent = d.filename;



  // Reset mode, filter, and grading form once per new eye.

  editMode      = 'view';

  currentFilter = 'original';

  updateModeUI();

  updateMaskUI();

  updateFilterUI();

  resetForm();
  if (d.review_form) {
    const f = d.review_form;
    if (f.decision === 'keep') {
      const tf = document.querySelector(`input[name="tf"][value="${f.tf ? 'true' : 'false'}"]`);
      if (tf && f.tf !== null) tf.checked = true;
      const confidence = document.querySelector(`input[name="confidence"][value="${f.confidence}"]`);
      if (confidence) confidence.checked = true;
      document.getElementById('notes-input').value = f.notes || '';
      document.getElementById('ti-check').checked = !!f.ti;
      if (f.ti_confidence !== null && f.ti_confidence !== undefined) {
        const ti = document.querySelector(`input[name="ti_confidence"][value="${f.ti_confidence}"]`);
        if (ti) ti.checked = true;
      }
    }
    validateForm();
  }
  liveEyeFollicleCount = 0;
  updateTFLabelColors(0);



  renderCarousel(d.images, d.photo_index);

  await loadPhotoAssets();

}





function updateTFLabelColors(count) {
  const n = Number(count) || 0;
  const tfLabel = document.getElementById('tf-grade-label');
  const noTfLabel = document.getElementById('no-tf-grade-label');
  if (tfLabel) tfLabel.style.color = n >= 5 ? '#4CAF50' : '#f44336';
  if (noTfLabel) noTfLabel.style.color = n >= 5 ? '#f44336' : '#4CAF50';
}

let liveEyeFollicleCount = 0;

async function refreshFollicleCount() {
  const res = await fetch('/follicle_counts?t=' + Date.now());
  if (!res.ok) return;
  const counts = await res.json();
  liveEyeFollicleCount = counts.eye_count;
  updateTFLabelColors(liveEyeFollicleCount);
  document.getElementById('follicle-live').textContent =
    `Follicles: ${counts.photo_count} in this photo | ${counts.eye_count} in this eye`;
}


async function applyEdit(body) {

  if (pending) return;

  pending = true;

  try {

    const resp = await fetch('/mask_edit', {

      method:  'POST',

      headers: { 'Content-Type': 'application/json' },

      body:    JSON.stringify({...body, context: activeContext}),

    });

    if (!resp.ok) return;

    maskImg = await loadBlobImage(await resp.blob());

    redraw();
    await refreshFollicleCount();

  } finally {

    pending = false;

  }

}



let pendingAction = null;



async function promptDecide(action) {

  // Block keep if mandatory grading fields are not filled

  if (pending || (action === 'keep' && document.getElementById('bkeep').disabled)) return;
  if (action === 'keep') await refreshFollicleCount();

  pendingAction = action;

  const msg = document.getElementById('confirm-msg');

  const btn = document.getElementById('confirm-ok');

  if (action === 'keep') {

    const isTF = getTFValue() === 'true';
    const inconsistent = (isTF && liveEyeFollicleCount < 5) || (!isTF && liveEyeFollicleCount >= 5);
    msg.textContent = inconsistent
      ? `Check grade: ${isTF ? 'TF' : 'No TF'} selected, but ${liveEyeFollicleCount} follicles annotated across this eye. Keep this grade?`
      : 'Keep this eye?';
    document.getElementById('confirm-sub').textContent = inconsistent
      ? 'The five-follicle threshold does not match your grade. Confirm to save anyway, or go back to revise.'
      : 'Enter confirm     Esc go back';

    btn.style.background = inconsistent ? '#f44336' : '#4CAF50';

  } else {

    msg.textContent      = 'Discard this eye?';
    document.getElementById('confirm-sub').textContent = 'Enter confirm     Esc go back';

    btn.style.background = '#f44336';

  }

  document.getElementById('confirm-modal').style.display = 'flex';

}



function closeConfirm() {

  document.getElementById('confirm-modal').style.display = 'none';

  pendingAction = null;

}



function confirmDecide() {

  if (!pendingAction) return;

  const action = pendingAction;

  closeConfirm();

  decide(action);

}



async function decide(action) {
  if (pending) return;
  pending = true;
  try {


  dragStart       = null;

  deleteBoxAnchor = null;

  const body = { action };

  if (action === 'keep') {

    body.tf         = getTFValue() === 'true';

    body.confidence = parseInt(getConfidenceValue(), 10);

    body.notes      = document.getElementById('notes-input').value.trim();

    body.ti         = document.getElementById('ti-check').checked;

    const tiConfEl  = document.querySelector('input[name="ti_confidence"]:checked');

    body.ti_confidence = tiConfEl ? parseInt(tiConfEl.value, 10) : null;

  }

  const response = await fetch('/decide', {

    method:  'POST',

    headers: { 'Content-Type': 'application/json' },

    body:    JSON.stringify({...body, context: activeContext}),

  });

  if (!response.ok) {
    alert('Could not save grading: ' + (await response.text()));
    return;
  }
  await load();


  } catch (error) {
    canvas.style.display = 'none';
    activeContext = null;
    alert('Unable to complete the operation. Reload the image selection before continuing. ' + error);
  } finally { pending = false; }
}



// ── Canvas mouse events ───────────────────────────────────────────────────────



canvas.addEventListener('mousedown', e => {

  if (e.button !== 0) return;

  const pos = clientToImage(e);

  if (pending || !baseImg) return;
  if (editMode === 'caliper') {
    caliperStart = pos;
  } else if (editMode === 'add') {

    dragStart = pos;

    addDragClientStart = { clientX: e.clientX, clientY: e.clientY };

  } else if (editMode === 'delete') {

    deleteBoxAnchor = { clientX: e.clientX, clientY: e.clientY, imgPos: pos };

  } else {

    viewPanAnchor = {

      clientX: e.clientX,

      clientY: e.clientY,

      scrollLeft: viewport.scrollLeft,

      scrollTop: viewport.scrollTop,

    };

    canvas.style.cursor = ZOOM_LEVELS[zoomIndex] > 1 ? 'grabbing' : 'default';

  }

});



canvas.addEventListener('mousemove', e => {

  if (editMode === 'caliper' && caliperStart) {
    redraw(null, null, {start: caliperStart, end: clientToImage(e)});
  } else if (editMode === 'add' && !dragStart) {
    reticulePos = clientToImage(e);
    redraw();
  } else if (editMode === 'add' && dragStart) {

    const pos = clientToImage(e);

    const r   = Math.round(Math.hypot(pos.x - dragStart.x, pos.y - dragStart.y));

    redraw({ x: dragStart.x, y: dragStart.y, r }, null);

  } else if (editMode === 'delete' && deleteBoxAnchor) {

    const dx = e.clientX - deleteBoxAnchor.clientX;

    const dy = e.clientY - deleteBoxAnchor.clientY;

    if (Math.hypot(dx, dy) > DRAG_THRESHOLD) {

      const pos = clientToImage(e);

      const a   = deleteBoxAnchor.imgPos;

      redraw(null, {

        x0: Math.min(a.x, pos.x), y0: Math.min(a.y, pos.y),

        x1: Math.max(a.x, pos.x), y1: Math.max(a.y, pos.y),

      });

    }

  } else if (editMode === 'view' && viewPanAnchor) {

    const dx = e.clientX - viewPanAnchor.clientX;

    const dy = e.clientY - viewPanAnchor.clientY;

    viewport.scrollLeft = viewPanAnchor.scrollLeft - dx;

    viewport.scrollTop  = viewPanAnchor.scrollTop - dy;

  }

});



canvas.addEventListener('mouseup', e => {

  if (e.button !== 0) return;
  if (editMode === 'caliper' && caliperStart) {
    const end = clientToImage(e);
    if (Math.hypot(end.x - caliperStart.x, end.y - caliperStart.y) > 0) {
      calipers.set(caliperKey(), {start: caliperStart, end});
      setEditMode('add');
      reticulePos = end;
    }
    caliperStart = null;
    redraw();
  } else if (editMode === 'add' && dragStart) {

    const pos = clientToImage(e);
    const isClick = addDragClientStart && Math.hypot(e.clientX - addDragClientStart.clientX, e.clientY - addDragClientStart.clientY) <= DRAG_THRESHOLD;
    const radius = calibratedRadius();
    const r = isClick && radius !== null ? Math.max(1, Math.round(radius))
      : Math.round(Math.hypot(pos.x - dragStart.x, pos.y - dragStart.y));

    const cx  = dragStart.x;

    const cy  = dragStart.y;

    dragStart = null;

    addDragClientStart = null;



    if (r > 0) {

      applyEdit({ action: 'add', x: cx, y: cy, r });

    } else {

      redraw();

    }

  } else if (editMode === 'delete' && deleteBoxAnchor) {

    const dx     = e.clientX - deleteBoxAnchor.clientX;

    const dy     = e.clientY - deleteBoxAnchor.clientY;

    const anchor = deleteBoxAnchor;

    deleteBoxAnchor = null;

    if (Math.hypot(dx, dy) > DRAG_THRESHOLD) {

      const pos = clientToImage(e);

      const a   = anchor.imgPos;

      applyEdit({

        action: 'delete_box',

        x0: Math.min(a.x, pos.x), y0: Math.min(a.y, pos.y),

        x1: Math.max(a.x, pos.x), y1: Math.max(a.y, pos.y),

      });

    } else {

      applyEdit({ action: 'delete', x: anchor.imgPos.x, y: anchor.imgPos.y });

    }

  } else if (editMode === 'view' && viewPanAnchor) {

    const dx = e.clientX - viewPanAnchor.clientX;

    const dy = e.clientY - viewPanAnchor.clientY;

    const moved = Math.hypot(dx, dy) > DRAG_THRESHOLD;

    viewPanAnchor = null;

    updateModeUI();

    if (!moved) {

      // A click zooms 100% -> 150% -> 200% -> 250% -> 100%.

      cycleZoom(e.clientX, e.clientY);

    }

  }

});



canvas.addEventListener('mouseleave', () => {
  caliperStart = reticulePos = null;
  redraw();

  if (dragStart) {

    dragStart = null;

    addDragClientStart = null;

    redraw();

  }

  if (deleteBoxAnchor) {

    deleteBoxAnchor = null;

    redraw();

  }

  if (viewPanAnchor) {

    viewPanAnchor = null;

    updateModeUI();

  }

});



// ── Keyboard events ───────────────────────────────────────────────────────────



document.addEventListener('keydown', e => {

  if (document.getElementById('confirm-modal').style.display !== 'none') {

    if (e.key === 'Enter')  { e.preventDefault(); confirmDecide(); }

    if (e.key === 'Escape') { closeConfirm(); }

    return;

  }

  if (['INPUT', 'TEXTAREA'].includes(e.target.tagName)) return;

  if (document.getElementById('annotator').style.display === 'none') return;

  switch (e.key) {

    case 'g':

      showMask = !showMask;

      updateMaskUI();

      redraw();

      break;

    case 'c': setEditMode('caliper'); break;
    case 'Escape': setEditMode('view'); break;
    case 'e': setEditMode('delete'); break;

    case 'a': setEditMode('add'); break;

    case 'v': setEditMode('view'); break;

    case 'k': promptDecide('keep');    break;   // blocked internally if form incomplete

    case 'd': promptDecide('discard'); break;

    case '1': setFilter('original');         break;

    case '2': setFilter('sharpen');          break;

    case '3': setFilter('grayscale_green');  break;

    case '4': setFilter('sat_heatmap');      break;

    case 'ArrowLeft':

      e.preventDefault();

      selectPhoto(activePhotoIdx - 1);

      break;

    case 'ArrowRight':

      e.preventDefault();

      selectPhoto(activePhotoIdx + 1);

      break;

    case '[': selectPhoto(activePhotoIdx - 1);  break;

    case ']': selectPhoto(activePhotoIdx + 1);  break;

  }

});

</script>

</body>

</html>

"""





# ── Flask routes ───────────────────────────────────────────────────────────────



@app.route("/")

def index():

    return HTML





@app.route("/browse")

def browse():

    """Open the native macOS folder chooser without Tkinter.



    Tkinter dialogs can block a single-threaded Flask server on macOS.

    AppleScript gives us the native Finder dialog and returns a POSIX path.

    """

    try:

        import subprocess



        result = subprocess.run(

            [

                "osascript",

                "-e",

                'POSIX path of (choose folder with prompt "Select Image Folder")',

            ],

            capture_output=True,

            text=True,

        )



        if result.returncode != 0:

            # AppleScript returns a non-zero exit code when the user cancels.

            return jsonify({"folder": "", "error": None})



        return jsonify({"folder": result.stdout.strip(), "error": None})

    except Exception as exc:

        return jsonify({"folder": "", "error": str(exc)})





@app.route("/browse_file")

def browse_file():

    """Open the native macOS file chooser for a .txt image list."""

    try:

        import subprocess



        script = (

            'POSIX path of (choose file with prompt "Select image-list .txt file" '

            'of type {"txt"})'

        )

        result = subprocess.run(

            ["osascript", "-e", script],

            capture_output=True,

            text=True,

        )



        if result.returncode != 0:

            return jsonify({"path": "", "error": None})



        return jsonify({"path": result.stdout.strip(), "error": None})

    except Exception as exc:

        return jsonify({"path": "", "error": str(exc)})





@app.route("/set_grader", methods=["POST"])

def set_grader():

    data = request.get_json(silent=True) or {}

    grader = sanitize_grader_initials(data.get("grader", ""))

    if not grader:

        return jsonify({"error": "Please enter grader initials (letters and/or numbers)."}), 400

    STATE["grader"] = grader

    return jsonify({

        "grader": grader,

        "keep_csv": keep_csv_name(),

        "discard_csv": discard_csv_name(),

        "eye_grades_csv": eye_grades_csv_name(),

    })





@app.route("/browse_csv")
def browse_csv():
    """Choose a CSV file with the native macOS file picker."""
    try:
        import subprocess
        script = ('POSIX path of (choose file with prompt '
                  '"Select CSV listing images to grade" of type {"csv"})')
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if result.returncode != 0:
            return jsonify({"path": "", "error": None})
        return jsonify({"path": result.stdout.strip(), "error": None})
    except Exception as exc:
        return jsonify({"path": "", "error": str(exc)})


@app.route("/load_csv", methods=["POST"])
def load_csv():
    if not current_grader():
        return jsonify({"error": "Please enter grader initials first."}), 400
    data = request.get_json(silent=True) or {}
    csv_path = data.get("path", "").strip()
    folder = data.get("folder", "").strip()
    if not os.path.isfile(csv_path) or not csv_path.lower().endswith(".csv"):
        return jsonify({"error": "Select an existing .csv file."}), 400
    if not os.path.isdir(folder):
        return jsonify({"error": "Select an existing image folder."}), 400
    try:
        images, missing, requested, patient_ids = load_images_from_csv(csv_path, folder)
    except (ValueError, UnicodeError, csv.Error, OSError) as exc:
        return jsonify({"error": f"Unable to read image selection CSV: {exc}"}), 400
    if not images:
        return jsonify({"error": f"No CSV filenames matched images in the selected folder ({len(missing)} unmatched)."}), 400
    result = initialize_eye_queue(images, folder, patient_ids=patient_ids, randomize_patients=True)
    # Preserve errors/status codes from initialize_eye_queue.
    if isinstance(result, tuple):
        return result
    payload = result.get_json()
    payload.update({"requested": requested, "matched": len(images),
                    "missing_count": len(missing), "missing_examples": missing[:8]})
    return jsonify(payload)


@app.route("/load_txt", methods=["POST"])

def load_txt():

    if not current_grader():

        return jsonify({"error": "Please enter grader initials first."}), 400

    txt_path = request.get_json().get("path", "").strip()

    if not os.path.isfile(txt_path):

        return jsonify({"error": f"File not found: {txt_path}"}), 400

    if not txt_path.lower().endswith(".txt"):

        return jsonify({"error": "Expected a .txt file."}), 400



    images = load_images_from_txt(txt_path)

    if not images:

        return jsonify({"error": "No valid image paths found in that file."}), 400

    return initialize_eye_queue(images, os.path.dirname(os.path.abspath(images[0])))





def check_existing_output_collisions(images, groups, source_folder):
    """Reject reuse of an existing export name for a different source image."""
    folder_name = os.path.basename(os.path.normpath(os.path.abspath(source_folder)))
    output = os.path.join(CWD, "annotations", f"{folder_name[:4]}_annotations")
    if not os.path.isdir(output):
        return
    names = {os.path.basename(p).casefold(): os.path.abspath(p) for p in images}
    masks = {mask_output_name(os.path.basename(p)).casefold(): os.path.abspath(p) for p in images}
    identities = {g['review_key']: {os.path.abspath(os.path.dirname(p)) for p in g['images']} for g in groups}
    for entry in os.scandir(output):
        if not entry.is_file() or not entry.name.lower().endswith('.csv'):
            continue
        with open(entry.path, newline='', encoding='utf-8-sig') as file:
            for row in csv.DictReader(file):
                paths = (row.get('image_paths') or row.get('image_path') or '').split('|')
                for path in filter(None, paths):
                    path = os.path.abspath(path)
                    name = os.path.basename(path).casefold()
                    mask = mask_output_name(os.path.basename(path)).casefold()
                    if (name in names and names[name] != path) or (mask in masks and masks[mask] != path):
                        raise ValueError("An existing export uses the same filename for a different source image.")
                key = (row.get('eye_id'), (row.get('side') or '').upper())
                if key in identities and any(os.path.abspath(os.path.dirname(p)) not in identities[key] for p in paths if p):
                    raise ValueError("An existing review identity belongs to a different source folder.")


def initialize_eye_queue(images, source_folder, patient_ids=None, randomize_patients=False):

    groups = group_images_by_eye(images, patient_ids=patient_ids)
    for names in ([os.path.basename(p).casefold() for p in images],
                  [mask_output_name(os.path.basename(p)).casefold() for p in images],
                  [g["review_key"] for g in groups]):
        if len(names) != len(set(names)):
            return jsonify({"error": "Duplicate export filenames or review identities. Select images with unique names and identities."}), 400
    try:
        check_existing_output_collisions(images, groups, source_folder)
    except (ValueError, OSError, csv.Error) as exc:
        return jsonify({"error": str(exc)}), 400
    set_annotation_output_folder(source_folder)

    reviewed = load_reviewed_eye_keys()

    queue = [g for g in groups if g["review_key"] not in reviewed]

    # Shuffle patient groups once when loading a CSV, not individual photos.
    # Each patient's photos remain together, in filename order, in the carousel.
    if randomize_patients:
        random.shuffle(queue)



    STATE.update({

        "ready":            True,
        "load_error":       None,
        "resume_form":      None,
        "generation":       uuid.uuid4().hex,
        "last_saved":       None,
        "reviewing":        False,

        "image_folder":     source_folder,

        "queue":            queue,

        "total":            len(groups),

        "total_images":     len(images),

        "seen_count":       len(groups) - len(queue),

        "idx":              0,

        "photo_idx":        0,

        "current_masks":    {},

        "current_mask":     None,

        "current_image":    None,

        "current_variants": None,

    })



    if queue:

        try:

            load_current(STATE)

        except Exception as exc:

            import traceback

            traceback.print_exc()

            STATE["ready"] = False

            return jsonify({

                "error": (

                    "Could not load/process the first eye: "

                    f"{queue[0]['eye_id']}: {type(exc).__name__}: {exc}"

                )

            }), 500



    return jsonify({

        "total":        len(groups),

        "total_images": len(images),

        "seen":         len(groups) - len(queue),

        "remaining":    len(queue),

    })





@app.route("/load_folder", methods=["POST"])

def load_folder():

    if not current_grader():

        return jsonify({"error": "Please enter grader initials first."}), 400

    folder = request.get_json().get("folder", "").strip()

    if not os.path.isdir(folder):

        return jsonify({"error": f"Not a valid directory: {folder}"}), 400



    images = load_images_from_folder(folder)

    if not images:

        return jsonify({"error": "No images found in that folder."}), 400

    return initialize_eye_queue(images, folder)





@app.route("/current")

def current():

    s = STATE

    if not s.get("ready"):

        return jsonify({"done": False, "not_loaded": True})

    if s.get("load_error"):
        return jsonify({"error": s["load_error"]}), 500

    idx   = s["idx"]

    queue = s["queue"]

    if idx >= len(queue):

        return jsonify({"context": state_context(), "done": True, "message": f"All {s['total']} eyes reviewed!", "can_review": bool(s.get("last_saved"))})



    group = queue[idx]

    pidx = s.get("photo_idx", 0)

    img_path = group["images"][pidx]

    return jsonify({

        "context": state_context(),
        "done":        False,
        "can_review": bool(s.get("last_saved")) and not s.get("reviewing", False),
        "review_form": s["last_saved"]["form"] if s.get("reviewing") and s.get("last_saved") else s.pop("resume_form", None),

        "eye_id":      group["eye_id"],

        "side":        group["side"],

        "filename":    os.path.basename(img_path),

        "photo_index": pidx,

        "images":      [{"index": i, "filename": os.path.basename(p)} for i, p in enumerate(group["images"])],

        "reviewed":    s["seen_count"] + idx,

        "remaining":   len(queue) - idx,

        "total":       s["total"],

        "grader":      current_grader(),

    })





@app.route("/file")

def serve_file():

    path = request.args.get("p", "")

    if not os.path.isfile(path):

        return "not found", 404

    return send_file(path)





@app.route("/ref_img/<name>")

def ref_img(name):

    path = REF_IMAGES.get(name)

    if not path or not os.path.isfile(path):

        print(f"Reference image not found: {name!r}. Searched SCRIPT_DIR={SCRIPT_DIR!r} and CWD={CWD!r}")

        return "not found", 404

    return send_file(path)





@app.route("/thumbnail")

def thumbnail():

    s = STATE

    if not s.get("ready") or s["idx"] >= len(s["queue"]):

        return "not found", 404

    try:

        i = int(request.args.get("i", "0"))

    except ValueError:

        return "bad index", 400

    group = s["queue"][s["idx"]]

    if i < 0 or i >= len(group["images"]):

        return "bad index", 400

    with Image.open(group["images"][i]) as im:

        im = ImageOps.exif_transpose(im).convert("RGB")

        im.thumbnail((220, 160))

        buf = io.BytesIO()

        im.save(buf, format="JPEG", quality=82)

        buf.seek(0)

    return send_file(buf, mimetype="image/jpeg")





@app.route("/select_photo", methods=["POST"])

def select_photo():

    s = STATE

    if not s.get("ready") or s["idx"] >= len(s["queue"]):

        return jsonify({"error": "No active eye."}), 400

    try:

        i = int(request.get_json().get("index", 0))

        group = s["queue"][s["idx"]]

        if i < 0 or i >= len(group["images"]):

            return jsonify({"error": "Photo index out of range."}), 400

        load_current_photo(s, i)

        return jsonify({"status": "ok", "index": i, "filename": os.path.basename(s["current_image"]), "context": state_context()})

    except Exception as exc:

        import traceback

        traceback.print_exc()

        return jsonify({"error": f"Could not load photo: {type(exc).__name__}: {exc}"}), 500





@app.route("/image_variant")

def image_variant():

    f        = request.args.get("f", "original")

    variants = STATE.get("current_variants")

    if not variants or f not in variants:

        return "not found", 404

    return send_file(io.BytesIO(variants[f]), mimetype="image/jpeg")





@app.route("/mask_png")

def mask_png():

    mask = STATE.get("current_mask")

    if mask is None:

        return "no mask", 404

    return send_file(mask_to_rgba_png_bytes(mask), mimetype="image/png")





def current_follicle_counts():
    """Live counts from current in-memory masks, including unsaved edits."""
    s = STATE
    masks = s.get("current_masks", {})
    current_path = s.get("current_image")
    group = s.get("queue", [])[s["idx"]] if s.get("ready") and s.get("idx", 0) < len(s.get("queue", [])) else None
    paths = group["images"] if group else []
    counts = {path: count_follicles(masks.get(path)) for path in paths}
    return {"photo_count": counts.get(current_path, 0), "eye_count": sum(counts.values())}


@app.route("/follicle_counts")
def follicle_counts_live():
    return jsonify(current_follicle_counts())


@app.route("/mask_edit", methods=["POST"])

def mask_edit():

    data   = request.get_json()

    action = data["action"]

    s      = STATE

    mask   = s.get("current_mask")

    if mask is None:

        return "no mask", 404



    mask = mask.copy()

    H, W = mask.shape



    if action == "delete":

        x, y = int(data["x"]), int(data["y"])

        if 0 <= y < H and 0 <= x < W and mask[y, x] > 0:

            _, labels = cv.connectedComponents(mask)

            label = int(labels[y, x])

            if label > 0:

                mask[labels == label] = 0



    elif action == "delete_box":

        x0 = max(0,     int(min(data["x0"], data["x1"])))

        y0 = max(0,     int(min(data["y0"], data["y1"])))

        x1 = min(W - 1, int(max(data["x0"], data["x1"])))

        y1 = min(H - 1, int(max(data["y0"], data["y1"])))

        _, labels = cv.connectedComponents(mask)

        box_labels = set(np.unique(labels[y0:y1 + 1, x0:x1 + 1])) - {0}

        for lbl in box_labels:

            mask[labels == lbl] = 0



    elif action == "add":

        cx = int(data["x"])

        cy = int(data["y"])

        r  = max(1, int(data.get("r", 10)))

        cv.circle(mask, (cx, cy), r, 1, -1)



    s["current_mask"] = mask

    if s.get("current_image"):

        s["current_masks"][s["current_image"]] = mask

    return send_file(mask_to_rgba_png_bytes(mask), mimetype="image/png")





def remove_old_decision_rows(csv_path, key_field, key_values):
    """Retain the newest matching row for each key; preserve other patients."""
    if not os.path.isfile(csv_path):
        return
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        rows = list(reader)
    if key_field not in columns:
        return
    seen = set()
    retained = []
    for row in reversed(rows):
        key = row.get(key_field, '')
        if key in key_values:
            if key in seen:
                continue
            seen.add(key)
        retained.append(row)
    retained.reverse()
    fd, temp_path = tempfile.mkstemp(prefix='.review_', suffix='.csv', dir=ANNOTATIONS_DIR)
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(retained)
        os.replace(temp_path, csv_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def remove_all_matching_rows(csv_path, key_field, key_values):
    """Remove obsolete opposite-decision image rows on review."""
    if not os.path.isfile(csv_path):
        return
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = [r for r in reader if r.get(key_field) not in key_values]
    if not fields or key_field not in fields:
        return
    fd, tmp = tempfile.mkstemp(prefix='.review_', suffix='.csv', dir=ANNOTATIONS_DIR)
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, csv_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


@app.route('/review_last', methods=['POST'])
def review_last():
    s = STATE
    prior = s.get('last_saved')
    if not s.get('ready') or prior is None:
        return jsonify({'error': 'No patient saved in this session to review.'}), 400
    if s.get('reviewing'):
        return jsonify({'error': 'Already reviewing the last patient.'}), 400
    s['review_draft'] = {key: s.get(key) for key in
                         ('photo_idx', 'current_image', 'current_mask', 'current_masks', 'current_variants', 'variant_cache', 'load_error')}
    s['review_draft_form'] = (request.get_json(silent=True) or {}).get('form')
    s['review_resume_idx'] = s['idx']
    s['idx'] = prior['index']
    load_current(s)
    s['current_masks'] = {p: m.copy() for p, m in prior['masks'].items()}
    current_image = s['current_image']
    if current_image in s['current_masks']:
        s['current_mask'] = s['current_masks'][current_image]
    s['reviewing'] = True
    return jsonify({'status': 'ok'})


@app.route("/decide", methods=["POST"])

def decide():

    data   = request.get_json()

    action = data.get("action")

    s      = STATE

    if s.get("load_error"):
        return jsonify({"error": s["load_error"]}), 409

    idx    = s["idx"]

    queue  = s["queue"]

    if idx >= len(queue):
        return jsonify({"status": "done"})



    group = queue[idx]

    image_paths = list(group["images"])

    mask_paths = []

    follicle_counts = {}

    grader = current_grader()
    is_revision = bool(s.get('reviewing'))
    prior = s.get('last_saved')
    if action not in ('keep', 'discard'):
        return jsonify({'error':'Invalid decision'}), 400
    record = {
        'index': idx,
        'form': {'decision': action, 'tf': data.get('tf', False),
                 'confidence': data.get('confidence', 0),
                 'notes': data.get('notes', ''), 'ti': data.get('ti', False),
                 'ti_confidence': data.get('ti_confidence')},
        'masks': {p: m.copy() for p, m in s.get('current_masks', {}).items()},
    }

    with staged_save(image_paths if action == "keep" else []) as final_dirs:
        # During a revision, delete the prior decision rows for this patient before
        # writing the replacement. Otherwise the grades and keep/discard CSVs duplicate it.
        if is_revision:
            previous_paths = list(queue[prior['index']]['images']) if prior else image_paths
            remove_all_matching_rows(
                os.path.join(ANNOTATIONS_DIR, eye_grades_csv_name()),
                'eye_id', {group['eye_id']})
            for decision_csv in (keep_csv_name(), discard_csv_name()):
                remove_all_matching_rows(os.path.join(ANNOTATIONS_DIR, decision_csv),
                                         'image_path', set(previous_paths))

        if action == "keep":

            for img_path in image_paths:

                image_name = os.path.basename(img_path)

                img_out = os.path.join(IMAGES_OUT_DIR, image_name)

                shutil.copy2(img_path, img_out)



                mask = s.get("current_masks", {}).get(img_path)

                if mask is None:

                    mask = blank_mask_for_image(img_path)

                n_follicles = count_follicles(mask)
                if n_follicles > 0:
                    follicle_counts[img_path] = n_follicles
                mask_name = mask_output_name(image_name, grader)

                mask_out = os.path.join(MASKS_OUT_DIR, mask_name)

                Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(mask_out)

                final_mask_out = os.path.join(final_dirs[2], mask_name)
                mask_paths.append(final_mask_out)

                append_row(keep_csv_name(), img_path, final_mask_out, follicle_count=n_follicles)



            saved_grade = append_eye_grades_row(

                eye_id         = group["eye_id"],

                side           = group["side"],

                decision       = "keep",

                image_paths    = image_paths,

                mask_paths     = mask_paths,

                tf             = data.get("tf", False),

                confidence     = data.get("confidence", 0),

                notes          = data.get("notes", ""),

                ti             = data.get("ti", False),

                ti_confidence  = data.get("ti_confidence", None),
                follicle_counts = follicle_counts,

            )

        else:

            for img_path in image_paths:

                append_row(discard_csv_name(), img_path, "")

            append_eye_grades_row(

                eye_id      = group["eye_id"],

                side        = group["side"],

                decision    = "discard",

                image_paths = image_paths,

                mask_paths  = [],

            )



    # Save the completed patient for immediate review. When editing the last
    # patient, resume at the position we left, not at the reviewed patient's index.
    s['last_saved'] = record
    if is_revision:
        s['idx'] = s.pop('review_resume_idx', idx + 1)
        s['reviewing'] = False
    else:
        s['idx'] += 1
    if is_revision:
        s.update(s.pop('review_draft', {}))
        s['resume_form'] = s.pop('review_draft_form', None)
    elif s['idx'] < len(queue):
        try:
            load_current(s)
        except Exception as exc:
            s["load_error"] = f"Previous grade saved, but the next eye could not load: {exc}"
            # The previous save succeeded; never report it as a failed save.
            s['current_mask'] = None
            s['current_variants'] = None



    return jsonify({"status": "ok", "grades_csv": os.path.join(ANNOTATIONS_DIR, eye_grades_csv_name()),
                    "annotated_filename": saved_grade["annotated_filename"] if action == "keep" else "",
                    "follicle_count": saved_grade["follicle_count"] if action == "keep" else ""})


# ── Entry point ────────────────────────────────────────────────────────────────



if __name__ == "__main__":

    print("Annotations output will be chosen from the loaded image folder")

    print("Open http://localhost:8080")

    threading.Timer(1.0, lambda: webbrowser.open("http://localhost:8080")).start()

    app.run(host="127.0.0.1", port=8080, debug=False, threaded=True)


