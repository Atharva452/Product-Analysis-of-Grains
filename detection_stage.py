
import os
import io
import json
from typing import Dict, Tuple, Optional, List
from PIL import Image, ImageEnhance, ImageDraw
import numpy as np
import fitz
import cv2


def compute_stroke_score(pil_crop: Image.Image) -> float:
    try:
        gray = cv2.cvtColor(np.array(pil_crop), cv2.COLOR_RGB2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edges = np.sqrt(sobelx ** 2 + sobely ** 2)
        edge_density = np.sum(edges > 50) / max(1, gray.shape[0] * gray.shape[1])
        return min(1.0, edge_density * 3.0)
    except:
        return 0.0


def page_to_image(pdf_path: str, page_no: int = 0, upsample: int = 3) -> Image.Image:
    doc = fitz.open(pdf_path)
    page = doc.load_page(page_no)
    mat = fitz.Matrix(upsample, upsample)
    pix = page.get_pixmap(matrix=mat)
    doc.close()
    return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")


def assign_roles_adaptive(boxes):
    """
    Dynamically assigns roles (HEADLINE, SUBHEADLINE, BODY) based on relative sizes
    found in the specific page context, rather than hardcoded thresholds.
    """
    if not boxes:
        return

    # 1. Get all unique heights
    heights = [b["bbox"][3] - b["bbox"][1] for b in boxes]
    if not heights:
        return

    # 2. Find distribution stats
    p90 = np.percentile(heights, 90)
    p50 = np.percentile(heights, 50)

    # 3. Assign roles based on percentiles (Relative sizing)
    # This handles pages where "Headline" might be 40px or 60px
    for box in boxes:
        h = box["bbox"][3] - box["bbox"][1]

        # If it's significantly larger than median, it's a header candidate
        if h >= p90 and h > 35:
            box["role"] = "HEADLINE"
            box["rank"] = 3
        elif h > p50 + 5 and h > 25:  # Slightly larger than body
            box["role"] = "SUBHEADLINE"
            box["rank"] = 2
        else:
            box["role"] = "BODY"
            box["rank"] = 1


def mark_ads_heuristics(boxes, page_width, page_height):
    """
    AGGRESSIVE Ad Detection (v6 - Safe Mode)
    Targeting ads but protecting news columns on the right.
    """
    ad_keywords = [
        "limited offer", "call now", "toll free", "khushkhabri", "dhamaka",
        "booking", "admission", "discount", "hurry", "sale", "flat off", "contact",
        "university", "coaching", "academy", "public school", "school",
        "jewellers", "jewelry", "shubh", "labh", "gold", "diamond",
        "masale", "spices", "goldie", "pashu", "aahar", "cattle",
        "happy new year", "nav varsh", "shubhkamnaye", "greetings",
        "properties", "residency", "infra", "homes", "villas",
        "mahotsav", "mahamahotsav", "samaroh", "trust", "tirth", "jain",
        "shri 1008", "ayurvedic", "roop mantra", "kesari", "oil", "hair"
    ]

    for box in boxes:
        box["is_ad"] = False

        x1, y1, x2, y2 = box["bbox"]
        w = x2 - x1
        h = y2 - y1
        text = box.get("raw_text", "").strip()
        text_lower = text.lower()

        # RULE 1: BOTTOM BANNER (High Confidence)
        if y1 > (page_height * 0.70):
            if w > (page_width * 0.40):
                box["is_ad"] = True
                box["layout_label"] = "AD_FOOTER"
                continue

        # RULE 2: RIGHT SIDEBAR (RESTRICTED)
        # Only mark as ad if it's on the edge AND looks non-textual or has ad keywords
        if x1 > (page_width * 0.90):
            # If text is very short, assume it's a page number or artifact
            if len(text) < 5:
                box["is_ad"] = True
                box["layout_label"] = "AD_RIGHT_EDGE"
                continue
            # Note: We REMOVED the blanket rule that deleted all text here.

        # RULE 3: GRAPHICAL BLOCKS
        # High edge density, low text length -> Likely an image/logo
        if len(text) < 20 and w > 50 and h > 50:
            if box.get("stroke_score", 0) > 0.5:
                box["is_ad"] = True
                box["layout_label"] = "AD_GRAPHIC"
                continue

        # RULE 4: KEYWORDS
        if len(text) < 150:
            if any(k in text_lower for k in ad_keywords):
                box["is_ad"] = True
                box["layout_label"] = "AD_KEYWORD"
                continue

    return boxes



def compute_adaptive_thresholds(boxes, page_width, page_height):
    """
    Compute thresholds dynamically based on page statistics.
    Uses 'Bounded Adaptivity' to adjust to the page while keeping safety limits.
    """
    # Fallback for empty/sparse pages
    default_thresholds = {
        "stop_gap": 40,
        "narrow_overlap": 0.50,
        "wide_overlap": 0.40,
        "narrow_col_width": page_width * 0.25,
        "stitch_gap_max": 80,
        "stitch_overlap": 0.70,
        "p50_gap": 20
    }

    if not boxes or len(boxes) < 10:
        return default_thresholds

    # 1. ANALYZE VERTICAL GAPS (The "Rhythm" of the page)
    boxes_sorted = sorted(boxes, key=lambda b: b["bbox"][1])
    vertical_gaps = []

    for i in range(len(boxes_sorted) - 1):
        curr = boxes_sorted[i]
        next_box = boxes_sorted[i + 1]

        curr_x = (curr["bbox"][0] + curr["bbox"][2]) / 2
        next_x = (next_box["bbox"][0] + next_box["bbox"][2]) / 2

        if abs(curr_x - next_x) < 50:  # Strictly in same column
            gap = next_box["bbox"][1] - curr["bbox"][3]
            if 10 < gap < 150:
                vertical_gaps.append(gap)

    if not vertical_gaps:
        return default_thresholds

    # Calculate Statistics
    p50_gap = np.percentile(vertical_gaps, 50)
    p80_gap = np.percentile(vertical_gaps, 80)
    p90_gap = np.percentile(vertical_gaps, 90)

    # ADAPTIVE SETTING 1: STOP GAP
    raw_stop = (p80_gap + p90_gap) / 2
    stop_gap = max(30, min(60, raw_stop))

    # ADAPTIVE SETTING 2: COLUMN DENSITY
    x_starts = sorted([b["bbox"][0] for b in boxes])
    unique_cols = 0
    if len(x_starts) > 0:
        last_x = x_starts[0]
        unique_cols = 1
        for x in x_starts[1:]:
            if x - last_x > 50:
                unique_cols += 1
                last_x = x

    if unique_cols >= 4:
        narrow_overlap = 0.50
        wide_overlap = 0.50
    elif unique_cols >= 3:
        narrow_overlap = 0.60
        wide_overlap = 0.45
    else:
        narrow_overlap = 0.50
        wide_overlap = 0.35

    # ADAPTIVE SETTING 3: STITCHING
    stitch_gap_max = max(50, min(100, p50_gap * 4))

    return {
        "stop_gap": stop_gap,
        "narrow_overlap": narrow_overlap,
        "wide_overlap": wide_overlap,
        "narrow_col_width": page_width * 0.25,
        "stitch_gap_max": stitch_gap_max,
        "stitch_overlap": 0.60,
        "p50_gap": p50_gap
    }


def cluster_boxes_into_articles(boxes, page_width, page_height):
    """
    FINAL: Fully Adaptive + Two-Pass Ad Filtering
    """
    if not boxes:
        return []

    print(f"[cluster] Starting Adaptive Clustering on {len(boxes)} boxes...")

    # 1. ASSIGN ROLES
    assign_roles_adaptive(boxes)

    # 2. MARK ADS (But keep them for now as blockers)
    boxes = mark_ads_heuristics(boxes, page_width, page_height)

    # 3. COMPUTE ADAPTIVE THRESHOLDS (Using non-ad boxes for stats)
    # We calculate stats based on text, but we cluster using EVERYTHING.
    valid_boxes_for_stats = [b for b in boxes if not b.get("is_ad")]
    T = compute_adaptive_thresholds(valid_boxes_for_stats, page_width, page_height)

    print(f"[cluster] Stats: P50 Gap={T['p50_gap']:.1f}px | Stop Gap={T['stop_gap']:.1f}px")

    # 4. BOTTOM-UP BLOCKING
    # Sort ALL boxes (including ads) to preserve layout order
    boxes.sort(key=lambda b: b["bbox"][1])

    blocks = []
    current_block = []

    for i, box in enumerate(boxes):
        if i == 0:
            current_block = [box]
            continue

        prev = current_block[-1]

        vertical_gap = box["bbox"][1] - prev["bbox"][3]
        horizontal_gap = abs(box["bbox"][0] - prev["bbox"][0])

        different_ranks = box["rank"] != prev["rank"]
        # CRITICAL: If one is Ad and other is Text, split them (Ad acts as wall)
        is_ad_boundary = box.get("is_ad") != prev.get("is_ad")

        if different_ranks or is_ad_boundary:
            blocks.append(current_block)
            current_block = [box]
            continue

        # Adaptive Glue: Use 1.8x the median gap
        # If the page has small font, this gap is small. If large font, gap is large.
        glue_threshold = max(20, T['p50_gap'] * 2.0)

        if vertical_gap < glue_threshold and horizontal_gap < 80:
            current_block.append(box)
        else:
            blocks.append(current_block)
            current_block = [box]

    if current_block: blocks.append(current_block)

    # 5. TOP-DOWN UMBRELLA (The Magnet)
    block_meta = []
    for idx, blk in enumerate(blocks):
        xs = [b["bbox"][0] for b in blk] + [b["bbox"][2] for b in blk]
        ys = [b["bbox"][1] for b in blk] + [b["bbox"][3] for b in blk]

        is_ad_block = any(b.get("is_ad") for b in blk)

        block_meta.append({
            "id": idx,
            "role": blk[0]["role"],
            "rank": blk[0]["rank"],
            "is_ad": is_ad_block,
            "x1": min(xs), "y1": min(ys), "x2": max(xs), "y2": max(ys),
            "boxes": blk,
            "assigned": False
        })

    block_meta.sort(key=lambda b: b["y1"])
    temp_articles = []

    for i, parent in enumerate(block_meta):
        if parent["assigned"]: continue

        if parent["is_ad"]:
            temp_articles.append(parent["boxes"])  # Keep ads separate
            parent["assigned"] = True
            continue

        if parent["rank"] == 1:  # Skip orphan bodies
            continue

        current_article = []
        current_article.extend(parent["boxes"])
        parent["assigned"] = True

        parent_x1 = parent["x1"]
        parent_x2 = parent["x2"]
        parent_y2 = parent["y2"]

        for j in range(i + 1, len(block_meta)):
            child = block_meta[j]
            if child["assigned"]: continue

            # STOP 1: Ad Block (Physical Barrier)
            if child["is_ad"]:
                overlap_x1 = max(parent_x1, child["x1"])
                overlap_x2 = min(parent_x2, child["x2"])
                if max(0, overlap_x2 - overlap_x1) > 20:
                    break

                    # STOP 2a: New Headline (Adaptive Check)
            if child["rank"] >= parent["rank"]:
                # If gap is larger than our calculated "Stop Gap", break.
                if (child["y1"] - parent_y2) > T['stop_gap']:
                    break
            # STOP 2b: CRITICAL FIX for "Car Sawaron"
            # If Parent is BODY (Rank 1) and Child is HEADER (Rank 2+),
            # Break immediately even if gap is small (just needs > 5px)
            # But only if we are actually currently processing a Body block
            if parent["rank"] == 1 and child["rank"] >= 2:
                if (child["y1"] - parent_y2) > 5: break

            # STOP 3: Massive White Space (Adaptive 3x)
            if (child["y1"] - parent_y2) > (T['stop_gap'] * 3):
                break
            # Note: Since we start articles with headers (rank>=2),
            # we need to check the *current tail* of the article.
            # But simpler: If child is a New Header (Rank 2+), be strict.
            if child["rank"] >= 2 and (child["y1"] - parent_y2) > 15:
                break

            # ALIGNMENT CHECK
            overlap_x1 = max(parent_x1, child["x1"])
            overlap_x2 = min(parent_x2, child["x2"])
            overlap = max(0, overlap_x2 - overlap_x1)

            child_width = child["x2"] - child["x1"]
            parent_width = parent_x2 - parent_x1

            # Select strictness based on column width
            if child_width < T['narrow_col_width']:
                req_overlap = T['narrow_overlap']
            else:
                req_overlap = T['wide_overlap']

            overlap_threshold = min(child_width, parent_width) * req_overlap
            is_horizontally_aligned = (overlap > overlap_threshold)
            vertical_dist = child["y1"] - parent_y2

            if is_horizontally_aligned and vertical_dist < 400:
                current_article.extend(child["boxes"])
                child["assigned"] = True
                parent_y2 = max(parent_y2, child["y2"])

        temp_articles.append(current_article)

    # Orphans
    for b in block_meta:
        if not b["assigned"]:
            temp_articles.append(b["boxes"])

    # 6. ADAPTIVE STITCHING
    temp_articles.sort(key=lambda art: min(b["bbox"][1] for b in art))
    stitched_articles = []

    if temp_articles:
        current_art = temp_articles[0]
        for i in range(1, len(temp_articles)):
            next_art = temp_articles[i]

            curr_is_ad = any(b.get("is_ad") for b in current_art)
            next_is_ad = any(b.get("is_ad") for b in next_art)

            if curr_is_ad or next_is_ad:
                stitched_articles.append(current_art)
                current_art = next_art
                continue

            curr_y2 = max(b["bbox"][3] for b in current_art)
            curr_x1 = min(b["bbox"][0] for b in current_art)
            curr_x2 = max(b["bbox"][2] for b in current_art)

            next_y1 = min(b["bbox"][1] for b in next_art)
            next_x1 = min(b["bbox"][0] for b in next_art)
            next_x2 = max(b["bbox"][2] for b in next_art)

            curr_ranks = {b.get("rank", 1) for b in current_art}
            has_header = (3 in curr_ranks) or (2 in curr_ranks)
            next_ranks = {b.get("rank", 1) for b in next_art}
            is_body_only = not ((3 in next_ranks) or (2 in next_ranks))

            vertical_gap = next_y1 - curr_y2

            overlap_x1 = max(curr_x1, next_x1)
            overlap_x2 = min(curr_x2, next_x2)
            overlap = max(0, overlap_x2 - overlap_x1)

            min_w = min(curr_x2 - curr_x1, next_x2 - next_x1)
            overlap_pct = overlap / min_w if min_w > 0 else 0

            aligned = overlap_pct > T['stitch_overlap']
            close_enough = -20 < vertical_gap < T['stitch_gap_max']

            if has_header and is_body_only and aligned and close_enough:
                current_art.extend(next_art)
            else:
                stitched_articles.append(current_art)
                current_art = next_art
        stitched_articles.append(current_art)
        temp_articles = stitched_articles

    # 7. FINAL CLEANUP (Remove Ads)
    final_articles_no_ads = []
    for article in temp_articles:
        clean_article = [b for b in article if not b.get("is_ad")]
        if clean_article:
            final_articles_no_ads.append(clean_article)

    print(f"[cluster] Final result: {len(final_articles_no_ads)} clean articles")
    return final_articles_no_ads


def attach_orphans_to_headlines(articles, page_width, page_height):
    """
    POST-PROCESSING: Attach orphan body/subheadline boxes to nearest headline above.

    Works column-wise, top-to-bottom:
    1. Find headlines (red boxes, rank 3)
    2. Check vertical space below headline
    3. Attach any orphan boxes (1-line articles) that align horizontally
    """
    if not articles:
        return articles

    print(f"\n[orphan_fix] Starting with {len(articles)} articles")

    # Separate articles into: VALID (has headline) vs ORPHANS (no headline)
    valid_articles = []
    orphan_articles = []

    for article in articles:
        # Check if article has a headline (rank 3 or rank 2)
        has_headline = any(box.get("rank", 1) >= 2 for box in article)

        if has_headline:
            valid_articles.append(article)
        else:
            # Orphan: only body text (rank 1)
            orphan_articles.append(article)

    print(f"[orphan_fix] Found {len(valid_articles)} valid articles, {len(orphan_articles)} orphans")

    if not orphan_articles:
        return articles  # Nothing to fix

    # Sort valid articles by top position (process top-to-bottom)
    valid_articles.sort(key=lambda art: min(b["bbox"][1] for b in art))

    # For each orphan, find the best headline to attach to
    merged_count = 0

    for orphan in orphan_articles:
        # Get orphan bounding box
        orphan_boxes = orphan
        orphan_x1 = min(b["bbox"][0] for b in orphan_boxes)
        orphan_x2 = max(b["bbox"][2] for b in orphan_boxes)
        orphan_y1 = min(b["bbox"][1] for b in orphan_boxes)
        orphan_y2 = max(b["bbox"][3] for b in orphan_boxes)
        orphan_center_x = (orphan_x1 + orphan_x2) / 2

        # Find nearest headline ABOVE this orphan
        best_match = None
        min_vertical_distance = float('inf')

        for valid_art in valid_articles:
            # Get valid article bounding box
            valid_x1 = min(b["bbox"][0] for b in valid_art)
            valid_x2 = max(b["bbox"][2] for b in valid_art)
            valid_y1 = min(b["bbox"][1] for b in valid_art)
            valid_y2 = max(b["bbox"][3] for b in valid_art)

            # Check if valid article is ABOVE orphan
            if valid_y2 > orphan_y1:
                continue  # Valid article is below orphan, skip

            # Calculate horizontal overlap
            overlap_x1 = max(valid_x1, orphan_x1)
            overlap_x2 = min(valid_x2, orphan_x2)
            overlap = max(0, overlap_x2 - overlap_x1)

            orphan_width = orphan_x2 - orphan_x1
            overlap_ratio = overlap / orphan_width if orphan_width > 0 else 0

            # Must have at least 30% horizontal overlap
            if overlap_ratio < 0.30:
                continue

            # Calculate vertical distance
            vertical_distance = orphan_y1 - valid_y2

            # Must be within reasonable distance (not too far)
            if vertical_distance > 300:
                continue

            # Check if this is a better match (closer vertically)
            if vertical_distance < min_vertical_distance:
                min_vertical_distance = vertical_distance
                best_match = valid_art

        # If found a match, merge orphan into that article
        if best_match:
            best_match.extend(orphan_boxes)
            merged_count += 1
            print(
                f"[orphan_fix] Merged orphan at y={orphan_y1} into article at y={min(b['bbox'][1] for b in best_match)}")

    print(f"[orphan_fix] Merged {merged_count}/{len(orphan_articles)} orphans")

    # Return only valid articles (orphans are now inside them)
    return valid_articles

def run_detection(
        pdf_path: str,
        page_no: int = 0,
        upsample: int = 3,
        min_confidence: float = 0.3,
        output_dir: str = "./output",
) -> Tuple[Optional[Dict], Optional[str]]:
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(pdf_path))[0]
    page_img_path = os.path.join(output_dir, f"page_{base}.png")
    detection_json = os.path.join(output_dir, "detection_raw.json")
    visual_png = os.path.join(output_dir, "detection_visual.png")

    # Load PDF page
    print(f"[det] Loading PDF page {page_no}...")
    img = page_to_image(pdf_path, page_no, upsample)
    w, h = img.size
    img.save(page_img_path)
    print(f"[det] Page size: {w} x {h}")

    raw_boxes = []

    print("[det] Using RecognitionPredictor (detection + OCR)...")
    try:
        from surya.foundation import FoundationPredictor
        from surya.recognition import RecognitionPredictor
        from surya.detection import DetectionPredictor

        foundation_rec = FoundationPredictor()
        recognition = RecognitionPredictor(foundation_rec)
        detection = DetectionPredictor()

        print("[det] Running recognition...")
        results = recognition([img], det_predictor=detection)

        if results and len(results) > 0:
            first_result = results[0]

            text_lines = []
            if hasattr(first_result, 'text_lines'):
                text_lines = first_result.text_lines
            elif hasattr(first_result, 'lines'):
                text_lines = first_result.lines

            print(f"[det] Found {len(text_lines)} text lines")

            for i, line in enumerate(text_lines):
                bbox = None
                if hasattr(line, 'bbox'):
                    bbox = [int(float(x)) for x in line.bbox]
                elif hasattr(line, 'polygon') and line.polygon:
                    pts = line.polygon
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    bbox = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]

                if not bbox:
                    continue

                text = ""
                if hasattr(line, 'text'):
                    text = line.text or ""

                conf = 1.0
                if hasattr(line, 'confidence'):
                    conf = float(line.confidence)

                if conf < min_confidence:
                    continue

                x1, y1, x2, y2 = bbox
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                stroke = 0.0
                try:
                    crop = img.crop((x1, y1, x2, y2))
                    stroke = compute_stroke_score(crop)
                except Exception as e:
                    pass

                raw_boxes.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf,
                    "stroke_score": stroke,
                    "raw_text": text,
                    "clean_text": text.strip(),
                    "layout_label": None
                })

        print(f"[det] Extracted {len(raw_boxes)} boxes with text")

    except Exception as e:
        print(f"[det] RecognitionPredictor failed: {e}")
        import traceback
        traceback.print_exc()

    print(f"[det] FINAL: {len(raw_boxes)} boxes detected")

    payload = {
        "page_width": w,
        "page_height": h,
        "source_pdf": pdf_path,
        "page_number": page_no,
        "detections": raw_boxes
    }

    with open(detection_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # Draw visualization
    draw_img = img.copy()
    draw = ImageDraw.Draw(draw_img)

    # STEP 1: Draw article containers (Grouped)
    articles = cluster_boxes_into_articles(raw_boxes, w, h)

    # STEP 1.5: Fix orphans (POST-PROCESSING)
    articles = attach_orphans_to_headlines(articles, w, h)

    for article in articles:
        x1s, y1s, x2s, y2s = zip(*[b["bbox"] for b in article])
        ax1, ay1 = min(x1s), min(y1s)
        ax2, ay2 = max(x2s), max(y2s)
        padding = 6

        draw.rectangle([ax1 - padding, ay1 - padding, ax2 + padding, ay2 + padding],
                       outline=(0, 0, 0), width=4)

    # STEP 2: Draw individual boxes (Colored by Rank)
    for rec in raw_boxes:
        x1, y1, x2, y2 = rec["bbox"]
        # Handle case where 'rank' might not be assigned if adaptive fails or box skipped
        # though adaptive assigns to all boxes in 'raw_boxes' list
        rank = rec.get("rank", 1)

        if rank == 3:
            color = (255, 0, 0)  # Headline (Red)
        elif rank == 2:
            color = (0, 180, 0)  # Subheadline (Green)
        else:
            color = (0, 0, 255)  # Body (Blue)

        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

    draw_img.save(visual_png)
    print(f"[det] Saved: {visual_png}")
    print(f"[det] Saved: {detection_json}")

    return payload, page_img_path


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--pdf", required=True)
    p.add_argument("--page", type=int, default=0)
    p.add_argument("--output", default="./output")
    args = p.parse_args()

    result, img_path = run_detection(args.pdf, args.page, output_dir=args.output)
    print(f"\nDetected {len(result['detections'])} boxes")

