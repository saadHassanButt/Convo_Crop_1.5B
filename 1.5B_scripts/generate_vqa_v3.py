"""
generate_vqa_v3.py
==================
Generates diverse, image-grounded VQA conversations for FastVLM/LLaVA finetuning
from a COCO-segmentation rice disease dataset.

Changes over v2:
  1. FIELD-LEVEL SEVERITY: Groups images into synthetic fields, computes aggregate
     field metrics, and generates Tier-B/C conversations that condition on
     "[Field Context: ...]" injected into the first human turn.
  2. IRREGULARIZED DISTRIBUTIONS: Severity distribution uses real annotation-driven
     computation (no balancing). Turn distribution uses a non-Gaussian, right-skewed
     distribution with controlled jitter.
  3. RESEARCH-BACKED THRESHOLDS: Field severity tiers and management advice use
     IRRI 0-9 scale thresholds and published action levels from MU Extension,
     UC IPM, Arkansas Extension, and Pakistan-specific survey data.

Usage:
  python generate_vqa_v3.py --dataset_root ./ds --out_dir ./vqa_data_v3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field as datafield
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


# =========================================================================
# 1. IMAGE FEATURES (unchanged core logic from v2)
# =========================================================================

@dataclass
class ImageFeatures:
    file_name: str
    disease: str
    lesion_count: int
    total_lesion_area: float
    total_lesion_area_pct: float
    severity: str
    primary_region: str
    spread_desc: str
    leaf_area_pct: float
    image_width: int
    image_height: int
    bbox_centers: List[Tuple[float, float]]


DISEASE_CATS = {"blast", "blight", "brownspot", "healthy"}
SKIP_CATS = {"NA", "leaf"}


def _region_label(cx: float, cy: float) -> str:
    lr = "left" if cx < 0.4 else ("right" if cx > 0.6 else "center")
    tb = "upper" if cy < 0.4 else ("lower" if cy > 0.6 else "middle")
    if lr == "center" and tb == "middle":
        return "center"
    if tb == "middle":
        return lr
    if lr == "center":
        return tb
    return f"{tb}-{lr}"


def _spread_description(centers: List[Tuple[float, float]]) -> str:
    if len(centers) <= 1:
        return "localized"
    xs = [c[0] for c in centers]
    ys = [c[1] for c in centers]
    x_range = max(xs) - min(xs)
    y_range = max(ys) - min(ys)
    if x_range > 0.5 or y_range > 0.5:
        return "scattered across the leaf"
    if x_range > 0.25 or y_range > 0.25:
        return "spread across a moderate area"
    return "clustered together"


def _bbox_area(bbox: List[float]) -> float:
    if len(bbox) != 4:
        return 0.0
    return max(0.0, bbox[2]) * max(0.0, bbox[3])


def _bbox_center_norm(bbox: List[float], w: float, h: float) -> Tuple[float, float]:
    cx = (bbox[0] + bbox[2] / 2) / max(w, 1)
    cy = (bbox[1] + bbox[3] / 2) / max(h, 1)
    return (min(1.0, cx), min(1.0, cy))


def compute_severity(disease: str, count: int, area_pct: float) -> str:
    """Compute leaf-level severity using IRRI-aligned thresholds.

    IRRI SES 0-9 scale for blast:
      0: no lesion
      1-2: small specks, <2% area (resistant)
      3-4: 2-10% area (moderately resistant)
      5-6: 11-25% area (moderately susceptible)
      7-9: 26-100% area (susceptible)

    We map: mild=0-4 (~<10%), moderate=5-6 (~10-25%), severe=7-9 (~>25%)
    For blast/brownspot, lesion count also factors in.
    For blight, area% is the primary metric (streaks, not discrete lesions).
    """
    if disease == "healthy":
        return "healthy"
    if disease == "blight":
        # IRRI BLB scale: 1=<1%, 3=1-5%, 5=6-25%, 7=26-50%, 9=51-100%
        if area_pct < 5:
            return "mild"
        if area_pct < 25:
            return "moderate"
        return "severe"
    # blast / brownspot
    # Use combined score: both count and area matter
    if area_pct < 4 and count <= 3:
        return "mild"
    if area_pct < 12 and count <= 8:
        return "moderate"
    return "severe"


def extract_features(
    img: Dict, anns: List[Dict], cat_map: Dict[int, str]
) -> ImageFeatures:
    iw = float(img.get("width", 432))
    ih = float(img.get("height", 432))
    img_area = max(iw * ih, 1.0)

    disease_anns = []
    leaf_area = 0.0
    disease_counter: Dict[str, float] = defaultdict(float)

    for a in anns:
        cat = cat_map.get(a["category_id"], "NA")
        if cat in SKIP_CATS:
            bb = a.get("bbox", [])
            if isinstance(bb, list) and len(bb) == 4:
                leaf_area += _bbox_area(bb)
            continue
        if cat not in DISEASE_CATS:
            continue
        bb = a.get("bbox", [])
        area = _bbox_area(bb) if (isinstance(bb, list) and len(bb) == 4) else float(a.get("area", 0))
        disease_counter[cat] += area
        if cat != "healthy":
            disease_anns.append(a)

    if disease_counter:
        disease = max(disease_counter, key=disease_counter.get)
    else:
        prefix = img.get("file_name", "").split("_")[0].lower()
        disease = prefix if prefix in DISEASE_CATS else "healthy"

    lesion_count = sum(
        1 for a in disease_anns
        if cat_map.get(a["category_id"], "") == disease
    )
    lesion_area = sum(
        _bbox_area(a.get("bbox", [])) if isinstance(a.get("bbox"), list) and len(a.get("bbox", [])) == 4
        else float(a.get("area", 0))
        for a in disease_anns
        if cat_map.get(a["category_id"], "") == disease
    )
    area_pct = min(100.0, 100.0 * lesion_area / img_area)

    centers = []
    for a in disease_anns:
        if cat_map.get(a["category_id"], "") != disease:
            continue
        bb = a.get("bbox")
        if isinstance(bb, list) and len(bb) == 4:
            centers.append(_bbox_center_norm(bb, iw, ih))

    if centers:
        avg_cx = sum(c[0] for c in centers) / len(centers)
        avg_cy = sum(c[1] for c in centers) / len(centers)
        primary_region = _region_label(avg_cx, avg_cy)
    else:
        primary_region = "across the leaf"

    sev = compute_severity(disease, lesion_count, area_pct)

    return ImageFeatures(
        file_name=img.get("file_name", ""),
        disease=disease,
        lesion_count=lesion_count,
        total_lesion_area=lesion_area,
        total_lesion_area_pct=round(area_pct, 1),
        severity=sev,
        primary_region=primary_region,
        spread_desc=_spread_description(centers),
        leaf_area_pct=round(min(100.0, 100.0 * leaf_area / img_area), 1),
        image_width=int(iw),
        image_height=int(ih),
        bbox_centers=centers,
    )


# =========================================================================
# 2. COCO LOADING
# =========================================================================

def load_coco(split_dir: Path) -> Tuple[List[Dict], Dict[int, List[Dict]], Dict[int, str]]:
    coco_path = split_dir / "_annotations.coco.json"
    with open(coco_path, encoding="utf-8") as f:
        coco = json.load(f)
    cat_map = {c["id"]: c["name"] for c in coco.get("categories", [])}
    images = coco.get("images", [])
    anns_by_img: Dict[int, List[Dict]] = defaultdict(list)
    for a in coco.get("annotations", []):
        anns_by_img[a["image_id"]].append(a)
    return images, anns_by_img, cat_map


# =========================================================================
# 3. FIELD-LEVEL SEVERITY SYSTEM
# =========================================================================

@dataclass
class SyntheticField:
    """Represents a synthetic field composed of multiple leaf images."""
    field_id: str
    disease: str
    images: List[ImageFeatures]
    # Computed field metrics
    total_samples: int = 0
    infected_count: int = 0
    incidence_pct: float = 0.0
    avg_severity_index: float = 0.0
    field_area_ha: float = 0.0
    estimated_infected_area_ha: float = 0.0
    field_severity_tier: str = "low"  # low / moderate / high / critical


# IRRI-aligned field severity thresholds
# Based on: IRRI SES, BLB economic threshold score >5 = >26% (Muralidharan et al. 2005),
# blast economic threshold ~2.7% PDLA (Korea Science), and practical extension
# guidelines from MU Extension, UC IPM, Arkansas Extension.
FIELD_SEVERITY_THRESHOLDS = {
    "blast": {
        # Blast: presence of leaf lesions triggers fungicide consideration
        # No formal numeric threshold exists (Arkansas Extension confirms this),
        # but field incidence drives the response intensity
        "low": {"max_incidence": 15, "max_severity_idx": 20},
        "moderate": {"max_incidence": 35, "max_severity_idx": 45},
        "high": {"max_incidence": 60, "max_severity_idx": 70},
        # above high = critical
    },
    "blight": {
        # BLB: IRRI score >5 (>25% leaf area) is economic threshold
        # Field incidence of 7-39% above threshold found in India surveys
        "low": {"max_incidence": 10, "max_severity_idx": 15},
        "moderate": {"max_incidence": 30, "max_severity_idx": 40},
        "high": {"max_incidence": 55, "max_severity_idx": 65},
    },
    "brownspot": {
        # Brown spot: soil nutrition-driven, Sheikhupura 84% prevalence in surveys
        # 42% severity -> 34% yield loss (Pakistan field trials)
        "low": {"max_incidence": 20, "max_severity_idx": 20},
        "moderate": {"max_incidence": 45, "max_severity_idx": 45},
        "high": {"max_incidence": 70, "max_severity_idx": 65},
    },
}

# Severity index mapping for computing field-level severity index
# Based on IRRI 0-9 scale: mild ~ score 3-4, moderate ~ 5-6, severe ~ 7-9
LEAF_SEVERITY_TO_INDEX = {
    "healthy": 0.0,
    "mild": 20.0,      # IRRI scale ~3-4, <10% leaf area
    "moderate": 50.0,   # IRRI scale ~5-6, 10-25% leaf area
    "severe": 85.0,     # IRRI scale ~7-9, 26-100% leaf area
}


def _classify_field_tier(disease: str, incidence_pct: float, severity_idx: float) -> str:
    """Classify field severity tier based on disease-specific thresholds."""
    thresholds = FIELD_SEVERITY_THRESHOLDS.get(disease, FIELD_SEVERITY_THRESHOLDS["blast"])
    for tier in ["low", "moderate", "high"]:
        t = thresholds[tier]
        if incidence_pct <= t["max_incidence"] and severity_idx <= t["max_severity_idx"]:
            return tier
    return "critical"


def build_synthetic_fields(
    features_list: List[ImageFeatures],
    rng: random.Random,
    min_field_size: int = 40,
    max_field_size: int = 160,
) -> List[SyntheticField]:
    """Group images into synthetic fields by disease, with varied sizes.

    Groups images of the same disease class into fields of randomized sizes
    (40-160 images). Healthy images are NOT grouped into fields since
    field severity is only relevant for diseased fields.
    """
    # Group by disease (skip healthy — no field severity needed)
    by_disease: Dict[str, List[ImageFeatures]] = defaultdict(list)
    for feat in features_list:
        if feat.disease != "healthy":
            by_disease[feat.disease].append(feat)

    fields: List[SyntheticField] = []
    field_counter = 0

    for disease, images in by_disease.items():
        rng.shuffle(images)
        idx = 0
        while idx < len(images):
            remaining = len(images) - idx
            # Upper bound cannot exceed what's left; lower must not exceed upper (e.g. when
            # remaining < min_field_size, use [remaining, remaining] instead of randint(40, 9)).
            upper = min(max_field_size, remaining)
            lower = min(min_field_size, upper)
            field_size = rng.randint(lower, upper)
            # Prefer at least 10 images per field when enough images remain; never exceed
            # remaining (old code used max(..., 10) which broke when remaining < 10).
            if remaining >= 10:
                field_size = max(field_size, 10)
            field_size = min(field_size, remaining)
            if idx + field_size > len(images):
                field_size = len(images) - idx
                if field_size < 10:
                    # Too few remaining, merge with last field
                    if fields and fields[-1].disease == disease:
                        fields[-1].images.extend(images[idx:])
                        break
                    else:
                        field_size = len(images) - idx

            field_images = images[idx:idx + field_size]
            field_counter += 1

            # Compute field metrics
            total = len(field_images)
            infected = sum(1 for f in field_images if f.severity != "healthy")
            incidence = 100.0 * infected / max(total, 1)

            # Severity index: average of per-leaf severity indices for infected leaves
            infected_indices = [
                LEAF_SEVERITY_TO_INDEX.get(f.severity, 0.0)
                for f in field_images if f.severity != "healthy"
            ]
            avg_sev_idx = sum(infected_indices) / max(len(infected_indices), 1)

            # Add realistic jitter to field metrics (±5-12%)
            incidence_jitter = rng.uniform(-0.08, 0.08) * incidence
            incidence = max(0, min(100, incidence + incidence_jitter))
            sev_jitter = rng.uniform(-0.06, 0.06) * avg_sev_idx
            avg_sev_idx = max(0, min(100, avg_sev_idx + sev_jitter))

            # Realistic field sizes for Punjab rice: 0.5 - 12 hectares
            field_area = round(rng.uniform(0.5, 12.0), 1)
            est_infected_area = round(field_area * incidence / 100.0, 2)

            tier = _classify_field_tier(disease, incidence, avg_sev_idx)

            sf = SyntheticField(
                field_id=f"field_{disease}_{field_counter:04d}",
                disease=disease,
                images=field_images,
                total_samples=total,
                infected_count=infected,
                incidence_pct=round(incidence, 1),
                avg_severity_index=round(avg_sev_idx, 1),
                field_area_ha=field_area,
                estimated_infected_area_ha=est_infected_area,
                field_severity_tier=tier,
            )
            fields.append(sf)
            idx += field_size

    return fields


def format_field_context(field: SyntheticField) -> str:
    """Format the field context string that gets injected into the first human turn.

    CRITICAL: This format must match exactly what the app produces via
    _format_context_summary() in inference.py. The model learns to recognize
    this structured prefix.
    """
    return (
        f"[Field Context: Disease: {DISEASE_DISPLAY[field.disease]}. "
        f"Field incidence: {field.incidence_pct}%. "
        f"Samples: {field.total_samples}. "
        f"Estimated infected area: {field.estimated_infected_area_ha} ha out of {field.field_area_ha} ha. "
        f"Field severity index: {field.avg_severity_index}%. "
        f"Field severity: {field.field_severity_tier}.]"
    )


# =========================================================================
# 3b. FIELD-LEVEL MANAGEMENT KNOWLEDGE BASE
# =========================================================================
# Research-backed responses differentiated by field severity tier.
# Sources: IRRI Knowledge Bank, MU Extension, UC IPM, Arkansas Extension,
# Pakistan surveys (Sialkot, Gujranwala, Sheikhupura), Tebuconazole field trials

FIELD_MANAGEMENT_FACTS = {
    "blast": {
        "low": [
            "With field incidence below 15%, this appears to be an isolated pocket of blast. Monitor the affected area closely and raise flood depth to at least 4 inches to suppress spore production. No field-wide fungicide spray is justified yet at this level.",
            "At this low field incidence, spot-treat affected patches rather than spraying the entire field. Focus on maintaining consistent 2-4 inch flood depth since that alone reduces blast pressure significantly.",
            "Low field-level blast incidence suggests the disease has not established field-wide. Continue scouting twice weekly, especially in shaded areas and field edges where blast starts. Avoid any additional nitrogen application until the situation stabilizes.",
            "The field survey shows blast is still localized. This is manageable with water management and vigilant scouting. Keep flood depth consistent and scout every 3-4 days, paying attention to lower canopy leaves.",
        ],
        "moderate": [
            "With field incidence in the moderate range, blast has established across multiple zones. Apply fungicide (Nativo 75 WP at 65 g/acre or Amistar Top 325 SC at 200 ml/acre) across the affected quadrants, not just the hotspots.",
            "At this level of field incidence, a single targeted fungicide application at late boot stage is economically justified. Time it 5-7 days before heading using local DD50 predictions or Zirat Nama advisories.",
            "Moderate field-level blast means the disease is no longer isolated. Apply fungicide to the entire affected zone at boot stage and plan a second application at 50-70% heading if conditions remain humid. Split any remaining nitrogen into smaller doses.",
            "The field survey indicates blast is spreading beyond initial hotspots. Stop any nitrogen application immediately. Apply recommended fungicide and plan for two applications: at late boot and again at 80-90% heading.",
        ],
        "high": [
            "High field incidence confirms a serious field-wide blast outbreak. Apply fungicide immediately across the entire field. Use Nativo 75 WP at 65 g/acre or alternating triazole-strobilurin chemistry to prevent resistance. Two applications are essential: now and again at 50-70% heading.",
            "With blast this widespread across the field, yield losses of 30-50% are realistic even with treatment. Apply fungicide to the entire field immediately and assess whether neck blast is developing. If panicles are already out and showing neck rot, focus resources on healthier sections.",
            "At this field severity level, full-field fungicide treatment is non-negotiable. Apply at late boot stage across the entire field. If heading has started, prioritize spray within 2 days of 50% heading. Monitor for neck blast since that is the real yield killer at this stage.",
            "Severe field-wide blast at this level requires immediate full-field intervention. Do not delay waiting for a better spray window. Apply fungicide now and plan a follow-up application. Begin planning resistant variety selection for next season since this field has established a strong inoculum base.",
        ],
        "critical": [
            "With blast incidence this high and severity index above 70%, the field is in crisis. Apply fungicide immediately to all standing crop. Assess whether the economic return of treatment justifies the cost given existing damage. If more than half the panicles show neck blast, salvaging this crop may not be viable.",
            "At critical field severity, yield losses of 60-80% are likely even with treatment. Apply fungicide to protect any remaining healthy panicles. Start planning immediately for next season: choose a blast-resistant variety, plan thiram seed treatment, incorporate all stubble after harvest, and reduce nitrogen rates.",
            "This is a field-level emergency. Yield losses approaching 70-80% are probable. Apply fungicide to protect remaining green tissue but be realistic about recovery. The priority now shifts to breaking the disease cycle: destroy infected stubble after harvest, do not save seed from this field, and switch to a resistant variety next season.",
        ],
    },
    "blight": {
        "low": [
            "With low field-level blight incidence, the bacterial infection is still contained. Focus on water management: prevent drainage from affected areas flowing to healthy sections. No bactericide spray is needed yet. Remember that ordinary fungicides do not work against bacteria.",
            "Low field incidence of blight suggests early detection. Limit water movement between paddies, maintain field sanitation, and scout every 3-4 days for expanding streaks. If you see kresek (rapid seedling wilting), escalate immediately.",
            "At this low field level, blight can be managed through cultural practices. Avoid walking through infected areas and then entering clean sections. Do not apply additional nitrogen. Coordinate with neighbours on water management.",
        ],
        "moderate": [
            "Moderate field-level blight means the bacteria have spread through multiple zones. Apply copper-based bactericide (copper sulfate or copper hydroxide) following label rates. Reduce nitrogen immediately and add potash to strengthen remaining plant tissue.",
            "With blight at this field severity, water management becomes critical. Separate inlets for infected and clean areas if possible. Apply copper-based bactericide across the affected zone. No more nitrogen until the situation stabilizes.",
            "At moderate field incidence, blight is establishing field-wide. Apply recommended bactericide and focus on preventing spread through irrigation water. In Punjab's basmati belt, this level of blight warrants immediate attention and can cause 20-40% yield loss if unchecked.",
        ],
        "high": [
            "High field incidence confirms a serious blight outbreak. Apply bactericide to the entire field immediately. Yield losses of 40-60% are realistic on susceptible basmati varieties at this severity level. Separate water drainage from clean downstream fields.",
            "At this field severity, blight has overwhelmed cultural management. Apply full-field bactericide treatment and plan for variety change next season. In Punjab, the highly virulent pathotype Pt-1 is widespread and can cause devastating losses on susceptible varieties.",
            "Severe field-wide blight requires immediate full-field bactericide application. Do not apply any additional nitrogen. If kresek is appearing in seedling areas, those sections face near-total loss. Focus bactericide on sections that still have viable green tissue.",
        ],
        "critical": [
            "At critical field severity, blight has caused extensive damage across the field. Apply bactericide to protect remaining tissue but yield losses of 50-75% are probable. This field has a severe bacterial inoculum load: plan for seed treatment, stubble removal, and resistant variety selection for next season.",
            "With blight this severe field-wide, the priority shifts from saving this crop to preventing next season's epidemic. Apply bactericide where viable tissue remains. After harvest, remove all infected stubble, treat seed with copper sulfate, and strongly consider varieties with Xa21 or xa13 resistance genes.",
        ],
    },
    "brownspot": {
        "low": [
            "Low field-level brown spot incidence points to localized soil nutrition issues. Get a soil test to identify potassium and silicon deficiencies. Targeted fertilizer correction in the affected patches is more cost-effective than field-wide fungicide at this level.",
            "At low field incidence, brown spot is telling you about soil fertility gaps rather than requiring chemical intervention. Apply potash to deficient areas and consider silicon amendments like rice husk ash. Scout the flag leaf area closely during heading.",
            "Low-level field brown spot is a nutrient signal. The pathogen takes advantage of stressed, nutrient-deficient plants. Get a soil test, address K and Si deficiency, and the disease pressure will drop on its own.",
        ],
        "moderate": [
            "Moderate field-level brown spot means soil nutrition issues are widespread. Apply balanced NPK with emphasis on potassium across the affected zones. If spots are approaching the flag leaf during heading, apply Tebuconazole 25.9% EC at recommended concentration to protect grain quality.",
            "At this field severity, brown spot is no longer just a few patches. Correct soil fertility field-wide: add potash and silicon amendments. If heading is approaching, a protective fungicide application with Tebuconazole is justified to protect the flag leaf and panicle.",
            "Moderate field incidence of brown spot indicates systemic soil fertility problems. Address the root cause with balanced fertilization before spending on fungicide. If the flag leaf is threatened during heading, then apply fungicide to protect grain fill.",
        ],
        "high": [
            "High field incidence of brown spot signals severe nutrient depletion across the field. Apply Tebuconazole 25.9% EC to protect remaining healthy tissue, especially around heading. But the real fix is soil rehabilitation: apply potassium, silicon, and organic matter before next season.",
            "With brown spot this widespread, yield losses of 30-40% are realistic. Apply fungicide to protect grain during heading, but understand that spraying without fixing soil nutrition is a temporary patch. Field trials in Punjab show 42% disease severity leads to about 34% yield loss.",
            "At this severity level, brown spot has overwhelmed the field. Apply protective fungicide for grain quality at heading. Plan aggressive soil rehabilitation for next season: incorporate farmyard manure, apply potassium and silicon, and consider switching from Super Basmati to more tolerant Basmati 386.",
        ],
        "critical": [
            "Critical field-level brown spot indicates exhausted soil with severe K and Si deficiency. Apply fungicide to salvage remaining grain quality but expect significant yield and quality losses. This field needs major soil rehabilitation: organic matter, balanced NPK, silicon amendments, and possibly a season of green manure crop before planting rice again.",
            "At critical severity, brown spot has devastated the field. Protect what grain remains with Tebuconazole application. For next season: do not use seed from this field, get a comprehensive soil test, apply silicon and potassium amendments, incorporate organic matter, and consider Basmati 386 which showed only 6.6% incidence vs Super Basmati's 82% in Punjab surveys.",
        ],
    },
}

FIELD_PREVENTION_FACTS = {
    "blast": {
        "low": [
            "With low field-level blast, focus on prevention: maintain flood depth, split nitrogen, and scout regularly. This level is manageable without chemical intervention if you stay vigilant.",
        ],
        "moderate": [
            "For moderate field blast, prevention must intensify: incorporate stubble after harvest, use thiram-treated certified seed next season, switch to a blast-resistant variety for this field, and plan nitrogen splits of 2-3 applications.",
        ],
        "high": [
            "After a high-severity field blast outbreak, next season requires a complete reset: resistant variety, thiram seed treatment, full stubble incorporation, nitrogen reduced by 20-30% from your current rate, and consistent 4-inch flood from mid-tillering onward.",
        ],
        "critical": [
            "After a critical field blast outbreak, this field's inoculum load is extreme. Consider: one season of an alternative crop to break the cycle, or at minimum a highly resistant variety with maximum cultural management — thiram seed, stubble burned or deeply incorporated, nitrogen cut significantly, and prophylactic fungicide at boot stage regardless.",
        ],
    },
    "blight": {
        "low": [
            "Low field blight can be prevented from escalating by maintaining clean water management and monitoring. Use copper sulfate seed treatment for next season and avoid excess nitrogen.",
        ],
        "moderate": [
            "After moderate field blight, next season's plan should include: certified seed treated with copper sulfate, reduced nitrogen rates, separate water inlets if possible, and consider varieties with BLB resistance genes.",
        ],
        "high": [
            "After high-severity field blight, the bacterial inoculum in this field is substantial. Critical for next season: switch to a variety with Xa21 or xa13 resistance, treat all seed, remove infected stubble, and do not share irrigation water with downstream fields.",
        ],
        "critical": [
            "After a critical field blight epidemic, aggressive intervention is needed next season: resistant variety mandatory, complete stubble removal, seed treatment, and coordinated water management with neighbouring fields. The 29 Xoo pathotypes identified in Punjab mean resistance gene stacking may be necessary.",
        ],
    },
    "brownspot": {
        "low": [
            "Low field brown spot is a warning about soil health. A soil test and targeted potassium and silicon application will address the root cause before it becomes a costly problem.",
        ],
        "moderate": [
            "After moderate field brown spot, invest in soil rehabilitation: organic matter incorporation, balanced NPK with extra potassium, silicon amendments, and consider switching to Basmati 386 or another tolerant variety for this field.",
        ],
        "high": [
            "After high-severity field brown spot, this soil is significantly depleted. For next season: comprehensive soil test, heavy organic matter application, potassium and silicon supplementation, certified seed (do not save seed from this crop), and a tolerant variety.",
        ],
        "critical": [
            "After critical field brown spot, consider whether this field needs a soil recovery season with a green manure crop. If planting rice: use Basmati 386 (6.6% incidence vs Super Basmati's 82%), apply heavy organic matter, correct all K/Si deficiencies, and use certified fungicide-treated seed.",
        ],
    },
}

# Research-backed cure/chemical treatment facts differentiated by field severity.
# Sources: Pakistan field trials (Okara, Gujranwala, Faisalabad), IRRI, PMC studies,
# Syngenta/Bayer labels, BigHaat, Indian/Pakistan extension recommendations.
# All dosages are per ACRE unless noted.
FIELD_CURE_FACTS = {
    "blast": {
        "low": [
            "At low field severity, chemical spray is not yet economically justified. Monitor closely and maintain 2-4 inch flood depth. If lesions start expanding, apply Nativo 75 WP (Tebuconazole 50% + Trifloxystrobin 25%) at 65 grams per acre dissolved in 100-120 litres of water as a preventive single spray at boot stage.",
            "With low field incidence, a single preventive application of Amistar Top 325 SC (Azoxystrobin 18.2% + Difenoconazole 11.4%) at 200 ml per acre in 100 litres of water at late boot stage is sufficient. No repeat spray is needed at this level.",
            "Low-level blast can be managed without heavy chemical input. If you want preventive protection, apply Tricyclazole 75 WP at 120 grams per acre in 150 litres of water as a single spray at boot stage. Note: do not use Tricyclazole on export basmati due to EU residue limits.",
        ],
        "moderate": [
            "At moderate field severity, apply Nativo 75 WP at 65 grams per acre in 100-120 litres of water. Two applications are recommended: first at late boot stage, second at 50-70% heading, spaced 7-10 days apart. Nativo showed the highest efficacy in Pakistan field trials with PDI reduced to 11.16%.",
            "For moderate blast, apply Amistar Top 325 SC at 200 ml per acre in 100 litres of water. Spray twice: once at boot stage and again at heading. Alternate with a different chemistry group on the second application to prevent resistance buildup.",
            "Moderate blast requires two spray applications. Use Tricyclazole 75 WP at 120 grams per acre in 150 litres of water at boot stage, followed by Nativo 75 WP at 65 grams per acre at 80-90% heading. This rotation between chemistry groups reduces resistance risk.",
        ],
        "high": [
            "At high field severity, immediate full-field spray is essential. Apply Nativo 75 WP at 65 grams per acre in 120 litres of water across the entire field now. Plan a second application within 7-10 days using Amistar Top 325 SC at 200 ml per acre to alternate chemistry groups. Two to three applications may be needed.",
            "High-severity blast demands aggressive treatment. Apply Amistar Top 325 SC at 200 ml per acre immediately, followed by Nativo 75 WP at 65 grams per acre after 7 days. If neck blast appears on panicles, a third application at dough stage may be justified. Dissolve in 120-150 litres of water per acre for full coverage.",
            "For high-severity blast outbreak, spray Tricyclazole 75 WP at 120 grams per acre in 150 litres of water immediately. Follow up with Nativo 75 WP at 65 grams per acre after 7-10 days. Ensure complete canopy coverage including lower leaves. Three applications at weekly intervals are justified at this severity level.",
        ],
        "critical": [
            "At critical field severity, apply Nativo 75 WP at 65 grams per acre immediately across all standing crop, dissolved in 120 litres of water. Follow with Amistar Top 325 SC at 200 ml per acre after 7 days. A third application of Tricyclazole 75 WP at 120 grams per acre may be needed if neck blast is advancing. Evaluate whether the remaining crop justifies the spray cost.",
            "Critical blast requires emergency full-field treatment. Start with Amistar Top 325 SC at 200 ml per acre in 120 litres of water today. Apply Nativo 75 WP at 65 grams per acre after 7 days. If more than 50% of panicles show neck rot, focus spray resources on the healthier sections of the field and plan aggressively for next season.",
        ],
    },
    "blight": {
        "low": [
            "At low field severity, chemical treatment is not yet needed for blight. Ordinary fungicides do NOT work against bacteria. If you want preventive protection, apply Copper Oxychloride 50 WP at 500 grams per acre dissolved in 200 litres of water. Reduce nitrogen application immediately.",
            "Low-level blight can be managed culturally. If symptoms expand, apply Copper Oxychloride 50 WP at 500 grams per acre combined with Streptomycin Sulphate at 15 grams per acre in 200 litres of water as a single preventive spray. Do not use ordinary fungicides as they are ineffective against bacteria.",
        ],
        "moderate": [
            "At moderate field severity, apply Copper Oxychloride 50 WP at 500 grams per acre combined with Streptomycin Sulphate at 15 grams per acre, dissolved in 200 litres of water. Two applications at 7-day intervals are recommended. Pakistan field trials at Gujranwala showed this combination reduced BLB incidence significantly.",
            "For moderate blight, spray Bordeaux mixture (2.5 kg copper sulphate + 2.5 kg quick lime in 300 litres of water per hectare, which is about 1 kg copper sulphate + 1 kg lime in 120 litres per acre) combined with Streptomycin at 15 grams per acre. Apply twice at weekly intervals. Stop all nitrogen application until disease stabilizes.",
            "Moderate BLB requires bactericide treatment. Apply Copper Oxychloride 50 WP at 500 grams per acre + Oxytetracycline at 30 grams per acre in 200 litres of water. Two sprays at 10-day intervals. Remember: ordinary fungicides like Nativo or Amistar Top will NOT work against bacterial blight.",
        ],
        "high": [
            "At high field severity, apply Copper Oxychloride 50 WP at 500 grams per acre + Streptomycin Sulphate at 15 grams per acre in 200 litres of water immediately across the entire field. Three applications at 7-day intervals are needed. Add potash at 25 kg per acre to strengthen remaining plant tissue against bacterial entry.",
            "High-severity blight demands immediate full-field bactericide. Apply Bordeaux mixture (1 kg copper sulphate + 1 kg lime in 120 litres per acre) combined with Streptomycin at 15 grams per acre. Spray three times at weekly intervals. Separate irrigation water from clean downstream fields immediately.",
        ],
        "critical": [
            "At critical field severity, apply the strongest available bactericide combination: Copper Oxychloride 50 WP at 500 grams per acre + Streptomycin Sulphate at 15 grams per acre + Oxytetracycline at 30 grams per acre in 200 litres of water. Spray the entire field immediately and repeat after 7 days. At this level, yield losses of 50-75% are likely even with treatment. Focus spray on sections with viable green tissue.",
            "Critical BLB is a field emergency. Apply Bordeaux mixture (1 kg copper sulphate + 1 kg lime in 120 litres per acre) combined with Streptomycin at 15 grams per acre across all standing crop immediately. Evaluate whether the treatment cost justifies the expected remaining yield. Plan for resistant variety, complete stubble removal, and copper sulphate seed treatment next season.",
        ],
    },
    "brownspot": {
        "low": [
            "At low field severity, chemical spray alone will not solve brown spot. The root cause is soil nutrition. Apply potassium (Muriate of Potash) at 25 kg per acre and get a soil test. If you want protective spray, apply Tebuconazole 25.9% EC (marketed as Folicur or Orius) at 200 ml per acre in 150 litres of water as a single spray.",
            "Low-level brown spot is a nutrition problem, not a spray problem. Fix soil potassium and silicon first. If spots threaten the flag leaf during heading, apply Propiconazole 25 EC (marketed as Tilt) at 200 ml per acre in 150 litres of water as a single protective spray.",
        ],
        "moderate": [
            "At moderate field severity, apply Tebuconazole 25.9% EC at 200 ml per acre in 150 litres of water. Two applications: first at boot stage, second at 50% heading. Simultaneously correct soil nutrition by applying Muriate of Potash at 25 kg per acre and rice husk ash for silicon. Spraying without fixing soil fertility is a temporary patch.",
            "For moderate brown spot, spray Propiconazole 25 EC (Tilt) at 200 ml per acre in 150 litres of water at boot stage, followed by Mancozeb 75 WP at 500 grams per acre at heading stage. Apply potassium fertilizer at 25 kg MOP per acre to address the underlying deficiency.",
            "Moderate brown spot needs both chemistry and nutrition. Apply Amistar Top 325 SC at 200 ml per acre in 100 litres of water at boot stage for dual-mode protection. Follow up with Tebuconazole 25.9% EC at 200 ml per acre at heading. Add potash and silicon amendments to the soil.",
        ],
        "high": [
            "At high field severity, apply Tebuconazole 25.9% EC at 200 ml per acre in 150 litres of water immediately, targeting the flag leaf and panicles. Two to three applications at 10-day intervals are justified. Simultaneously apply Muriate of Potash at 25-30 kg per acre. Field trials in Punjab show 42% disease severity causes about 34% yield loss, so treatment cost is justified.",
            "High-severity brown spot requires aggressive treatment. Spray Amistar Top 325 SC at 200 ml per acre immediately, followed by Tebuconazole 25.9% EC at 200 ml per acre after 10 days. Apply a third spray at dough stage if spots appear on grain heads. Fix soil nutrition urgently with potassium and silicon amendments.",
        ],
        "critical": [
            "At critical field severity, apply Tebuconazole 25.9% EC at 200 ml per acre across the entire field immediately. Follow with Propiconazole 25 EC at 200 ml per acre after 7 days. A third application of Mancozeb 75 WP at 500 grams per acre may protect remaining grain quality. However, at this severity level, yield losses of 40% or more are likely. The real priority is soil rehabilitation for next season: apply heavy organic matter, 30 kg MOP per acre, and silicon amendments.",
            "Critical brown spot means this soil is severely depleted. Spray Tebuconazole 25.9% EC at 200 ml per acre to salvage remaining grain, but plan aggressive soil correction for next season. Switch to Basmati 386 which showed only 6.6% incidence vs Super Basmati's 82% in Punjab surveys.",
        ],
    },
}


# =========================================================================
# 4. KNOWLEDGE BASE (facts from IRRI, CABI, Pakistani surveys)
#    — unchanged from v2 except minor additions
# =========================================================================

LESION_WORDS = {
    "blast": ["diamond-shaped lesion", "spindle-shaped spot", "elliptical mark", "eye-shaped lesion"],
    "blight": ["water-soaked streak", "bacterial streak", "yellowish stripe", "lengthwise lesion"],
    "brownspot": ["circular brown mark", "oval brown lesion", "sesame-seed-like speck", "round brown dot"],
    "healthy": [],
}

DISEASE_DISPLAY = {
    "blast": "rice blast",
    "blight": "bacterial leaf blight",
    "brownspot": "brown spot",
    "healthy": "healthy",
}

PATHOGEN = {
    "blast": "Magnaporthe oryzae (Pyricularia oryzae)",
    "blight": "Xanthomonas oryzae pv. oryzae",
    "brownspot": "Bipolaris oryzae (Cochliobolus miyabeanus)",
}

VISUAL_DESCRIPTION = {
    "blast": [
        "Diamond or spindle-shaped lesions with grey-white centers and dark reddish-brown borders",
        "Elliptical spots pointed at both ends, often with a grey center ringed by a darker margin",
        "Lesions shaped like small canoes or eyes with pale centers and dark edges",
    ],
    "blight": [
        "Long water-soaked streaks running along the leaf with wavy, irregular margins",
        "Yellowish to orange stripes starting near the leaf tip and progressing toward the base",
        "Pale green to yellow streaks with translucent halos at the advancing front",
    ],
    "brownspot": [
        "Circular to oval spots with light brown to grey centers and reddish-brown margins",
        "Small discrete brown dots scattered across the leaf surface, resembling sesame seeds",
        "Individual round spots with darker reddish-brown rings around grey-brown centers",
    ],
    "healthy": [
        "Uniformly green leaf surface with no visible spots, streaks, or discolouration",
        "Clean green tissue without any blast diamonds, blight streaks, or brown specks",
        "Even green colour throughout the leaf, free of disease symptoms",
    ],
}

YIELD_LOSS = {
    "blast": "10-30% globally, up to 80-100% in severe outbreaks",
    "blight": "6-75% depending on severity and variety",
    "brownspot": "about 5% on average in South Asia, up to 45% in severely infected fields",
}

FAVORABLE_CONDITIONS = {
    "blast": [
        "Cool to moderate temperatures around 25 degrees Celsius with humidity above 90%",
        "Prolonged dew periods and long leaf wetness, especially during cool nights",
        "Large day-night temperature differences that promote dew formation",
        "Excess nitrogen fertilization and high planting density",
        "Alternating drought and flooding cycles that stress plants",
    ],
    "blight": [
        "Warm temperatures between 25-34 degrees Celsius with humidity above 70%",
        "Strong winds and heavy rain that create wounds for bacterial entry",
        "Flooded lowland conditions where bacteria move freely in water",
        "High nitrogen and close planting",
        "Contaminated irrigation water from infected upstream fields",
    ],
    "brownspot": [
        "High relative humidity between 86-100% with temperatures of 20-30 degrees Celsius",
        "Prolonged leaf wetness from rain or heavy dew for 8-24 hours",
        "Low soil nutrients, especially potassium and silicon deficiency",
        "Poor soil fertility and nutrient-depleted soils",
        "Susceptible varieties under stress from poor management",
    ],
}

SPREAD_MECHANISM = {
    "blast": [
        "Wind-borne conidia that can travel 50-100 metres on a breeze",
        "Rain splash moving spores downward and sideways to neighbouring plants",
        "Infected seed and crop stubble serving as primary inoculum between seasons",
    ],
    "blight": [
        "Irrigation water carrying bacteria from infected to healthy fields",
        "Rain splash and wind spreading bacteria from plant to plant",
        "Contaminated tools, boots, and transplanting equipment",
        "Bacterial ooze entering through leaf hydathodes and wounds",
    ],
    "brownspot": [
        "Airborne spores from infected plants and crop residue",
        "Infected seed that can harbour the fungus for over four years",
        "Spores from volunteer rice and weed hosts in the field",
    ],
}

MANAGEMENT_FACTS = {
    "blast": [
        "Plant blast-resistant varieties suited to your area for the most cost-effective control",
        "Split nitrogen into 2-3 doses instead of one heavy application to keep leaves tougher",
        "Maintain consistent water depth of 2-4 inches from mid-tillering to reduce plant stress",
        "Use clean certified seed and avoid seed from blast-affected fields",
        "Remove or incorporate infected rice stubble after harvest to cut overwintering inoculum",
        "Apply recommended fungicide at boot stage and around 80-90% heading if threshold is reached",
        "Alternate strobilurins with triazoles to prevent fungicide resistance",
        "Avoid excess nitrogen once blast lesions appear since it softens tissue and worsens infection",
        "Time fungicide applications using Zirat Nama advisories and local extension guidance",
        "Avoid planting in heavily shaded spots that keep leaves wet longer",
    ],
    "blight": [
        "Plant resistant varieties adapted to your district for the most effective and low-cost control",
        "Avoid excess nitrogen and use split applications to reduce lush soft growth bacteria exploit",
        "Limit water movement from infected to healthy fields since bacteria travel in irrigation water",
        "Use certified seed treated with copper sulfate before planting to reduce seedborne inoculum",
        "Remove infected stubble and maintain field sanitation to cut bacterial carryover",
        "Apply copper-based bactericides when disease appears, following label rates and timing",
        "Avoid dense planting since adequate spacing reduces humidity and bacterial spread",
        "Add potash with the final nitrogen dose to strengthen cell walls against bacterial entry",
        "Consult your local plant protection officer before spraying any bactericide",
        "Ordinary fungicides do not work on bacteria; use bactericides recommended by extension",
    ],
    "brownspot": [
        "Improve soil fertility with balanced NPK and organic matter to address the root cause",
        "Apply silicon amendments like rice husk ash in silicon-deficient soils to toughen cell walls",
        "Use clean certified seed and avoid seed from fields with heavy brown spot",
        "Treat seed with hot water at 53-54 degrees for 10-12 minutes or use fungicide dressing",
        "Get a soil test before next season to identify potassium and silicon gaps",
        "Consider partially resistant varieties like Basmati 386 instead of highly susceptible Super Basmati",
        "Scout from tillering through ripening, paying attention to flag leaves during heading",
        "The most effective fungicide is Tebuconazole 25.9% EC at recommended concentration",
        "Remove infected crop residue after harvest since the fungus survives in stubble",
        "Fixing soil nutrition reduces brown spot more effectively than spraying fungicide alone",
    ],
    "healthy": [
        "Continue balanced NPK application following Zirat Nama or soil test recommendations",
        "Maintain steady shallow flooding of 2-3 inches to keep conditions stable",
        "Scout weekly during Kharif, checking at least 100 plants per visit",
        "Use certified seed and avoid mixing it with farm-saved lots of unknown disease history",
        "Rotate varieties every few seasons to prevent disease buildup in the soil",
        "Keep bunds and canals clean to reduce hidden sources of disease",
        "Split nitrogen into 2-3 doses to avoid soft tissue that invites blast and blight",
        "If neighbours report disease, increase your own scouting frequency",
    ],
}

PAKISTAN_FACTS = {
    "blast": [
        "Sialkot district recorded the highest blast severity in Punjab at 37.4% in surveys",
        "Narowal, Gujranwala, and Hafizabad are also high-risk districts for blast",
        "Leaf blast incidence in Punjab ranged from 5.3% to 15.7% across surveyed districts",
        "Neck blast incidence reached up to 18.2% in Sialkot during 2020 surveys",
        "Blast pressure peaks during cool humid Kharif nights in July through September",
        "Super Basmati, PS-2, KSK-434, and IRRI-9 were all found susceptible to blast",
        "Rice Research Institute Kala Shah Kaku recommends thiram seed treatment for blast-prone areas",
    ],
    "blight": [
        "Gujranwala, Sheikhupura, and Hafizabad have the highest blight incidence on basmati in Punjab",
        "Blight is more severe on basmati varieties than on coarse or IRRI varieties in Punjab",
        "29 Xoo pathotypes were identified across 19 major rice districts in Punjab",
        "The highly virulent pathotype Pt-1 is widespread across 12 districts in Punjab",
        "Non-basmati districts like Okara, Khanewal, and Bahawalpur showed minimal blight",
        "Blight severity increased during 2010-2013 in the basmati rice belt of Punjab",
    ],
    "brownspot": [
        "Sheikhupura showed the highest brown spot prevalence at 84% in Punjab surveys",
        "Lahore recorded 80% prevalence, Hafizabad 60%, and Faisalabad 53%",
        "Super Basmati showed 82% brown spot incidence in Sheikhupura and Lahore",
        "Basmati 386 showed only 6.6% incidence, making it a more tolerant option",
        "Peak brown spot incidence in Punjab occurs in October, driven by high humidity",
        "In 2020-21 surveys, Gujranwala (51%), Hafizabad (50%), and Narowal (47%) had highest incidence",
        "Disease severity of 42% leads to about 34% yield loss based on field trials",
    ],
    "healthy": [
        "Punjab grows over 70% of Pakistan rice, contributing billions to the economy annually",
        "Super Basmati adds Rs. 20-30 billion annually to Punjab economy despite disease susceptibility",
        "Zirat Nama published twice monthly gives district-level crop advisories",
        "Rice Research Institute Kala Shah Kaku publishes recommended variety lists annually",
    ],
}

SCOUTING_FACTS = {
    "blast": [
        "Walk a W pattern and check leaves at tillering and heading stages",
        "Check 10 plants at 10 spots, at least 100 plants per visit, for reliable blast assessment",
        "Act if more than 5-10% of plants show leaf lesions or if any neck blast appears",
        "Focus on the upper canopy once panicles emerge since neck blast is the yield killer",
        "Even one neck blast lesion on a panicle means that head may not fill properly",
        "Scout in the morning when dew makes fresh lesions easier to see",
    ],
    "blight": [
        "Scout from internode elongation through heading for blight symptoms",
        "Act if streaks spread rapidly after rain or more than 5-10% of leaves show advancing symptoms",
        "Watch for kresek in seedlings since entire seedlings wilting is emergency-level blight",
        "Cut a streaky leaf early morning to check for yellowish bacterial ooze at the cut end",
        "Coordinate with neighbours on water management to prevent bacterial spread through canals",
    ],
    "brownspot": [
        "Scout every few days during humid weeks to catch spots before they reach the flag leaf",
        "Brown spot starts on lower older leaves and moves upward through the canopy",
        "Act when brown spots appear on the flag leaf during heading since grain infection follows",
        "Count spots per leaf on 100 plants and consider treatment if average exceeds 2-3 per leaf",
        "Check grain heads at milking and dough stage for small dark spots on the glume",
        "Critical window is between booting and milking since panicle infection hurts grain fill",
    ],
    "healthy": [
        "Walk a W pattern weekly during Kharif checking at least 100 plants per visit",
        "Early blast appears as tiny grey specks, early blight as yellow streaks at tips, brown spot as small brown dots",
        "Increase scouting to twice weekly during monsoon weeks when disease pressure rises",
        "Do not just glance from the bund; walk in and check individual leaves up close",
        "Inspect the flag leaf carefully during heading since any spots there threaten grain quality",
    ],
}

MISTAKES_FACTS = {
    "blast": [
        "Do not apply extra nitrogen when blast lesions are present since it softens leaf tissue",
        "Do not save seed from blast-affected fields since the fungus survives on infected grain and straw",
        "Do not alternate between bone-dry and deep flooding since that stress pattern favours blast",
        "Do not spray the same fungicide group repeatedly since it builds resistance in the fungus",
        "Do not spray at half rate to save money since surviving spores build tolerance",
    ],
    "blight": [
        "Do not use ordinary fungicide for bacterial blight since it only works on fungi, not bacteria",
        "Do not let drainage from infected plots flow into your field since water is the highway for Xoo",
        "Do not push heavy nitrogen while blight is spreading since lush growth feeds the bacteria",
        "Do not wade through infected fields then enter your own since boots carry bacteria in water films",
        "Do not skip seed treatment to save money if blight was present last season",
    ],
    "brownspot": [
        "Do not spray fungicide without first fixing soil fertility since brown spot returns without nutrition",
        "Do not plant farm-saved seed from heavily spotted fields since the fungus rides along",
        "Do not keep planting the most susceptible variety in a hotspot field year after year",
        "Do not ignore potassium and silicon while only adding nitrogen since it worsens brown spot",
        "Do not leave soils nutrient-deficient and expect spraying alone to solve the problem",
    ],
}


# =========================================================================
# 5. QUESTION TEMPLATES (unchanged from v2)
# =========================================================================

TURN1_NEUTRAL = [
    "What disease is on this rice leaf?",
    "Examine this leaf and tell me what you see.",
    "What is wrong with this rice plant?",
    "Can you diagnose this rice leaf?",
    "Is this rice leaf healthy or diseased?",
    "What do you see on this leaf?",
    "Identify the disease on this leaf.",
    "I found this in my paddy field. What is the problem?",
    "I took this photo in my rice field. What disease is this?",
    "My rice leaves look like this. What is happening?",
    "Can you tell me what is affecting this leaf?",
    "What condition is this rice leaf in?",
    "Is there a disease on this leaf? If so, which one?",
    "What is the most likely diagnosis for this leaf?",
    "Give me the disease name for what you see here.",
    "Name the disease shown in this image.",
    "What type of infection is on this leaf?",
    "Is this a fungal or bacterial problem on this rice leaf?",
    "Is this blast, blight, brown spot, or something else?",
    "What is the health status of this rice leaf?",
    "This is from my field. Diagnose this plant.",
    "What is attacking my rice?",
    "My neighbour says this might be serious. What disease is it?",
    "Something is wrong with my rice. Can you identify it?",
    "Tell me straight: is this leaf sick or healthy?",
    "Before I buy any chemical, what disease is on this leaf?",
    "Quick check on this leaf: what am I dealing with?",
    "What rice disease does this photo show?",
    "I need a diagnosis for this rice leaf.",
    "Help me identify what is happening to this plant.",
    "Field sample here. What disease am I looking at?",
    "What is the disease shown in this photograph?",
    "Can you recognise this rice disease from the photo?",
    "What should I tell my extension officer this is?",
    "Photo from my field today. What do you see?",
    "Examine this image and identify any disease present.",
    "What is causing the damage on this leaf?",
    "Is this leaf clean or does it have a disease?",
    "I cannot visit the extension office. What disease is this from the photo alone?",
    "Assess this rice leaf and give me the diagnosis.",
    "Which of the major rice leaf diseases is this?",
    "My farm worker sent me this photo. What disease is it?",
    "This appeared after recent rain. What is the disease?",
    "First time grower here. What is wrong with this leaf?",
    "What rice disease matches the pattern on this leaf?",
    "Can you classify the disease on this leaf?",
    "What is affecting my crop based on this photo?",
    "I see damage on my rice. What is the diagnosis?",
    "Tell me what disease this leaf has.",
]

TURN1_PARAMETERIZED = [
    "I can see {n_marks} distinct marks on this leaf. What disease is this?",
    "There are about {n_marks} visible marks on this rice leaf. What is the disease?",
    "The damage covers roughly {area_pct:.0f}% of this leaf. What is causing it?",
    "About {area_pct:.0f}% of the leaf surface appears affected. What disease is this?",
    "The marks are {spread} on this leaf. What disease does this pattern indicate?",
    "I count {n_marks} marks that are {spread}. What rice disease is this?",
    "The damage is mainly in the {region} part of the leaf. What disease could this be?",
    "Looking at the {region} area of this leaf, I see damage. What is the disease?",
    "This leaf has {n_marks} marks in the {region} area. Can you diagnose it?",
    "Roughly {area_pct:.0f}% of the leaf is damaged, mostly in the {region}. What disease?",
    "I see {n_marks} marks covering {area_pct:.0f}% of this rice leaf. Identify the disease.",
    "The leaf has damage in the {region} area with {n_marks} visible marks. What is this?",
    "{n_marks} marks are visible, {spread}. Is this a serious disease?",
    "Damage affecting {area_pct:.0f}% of the leaf, {spread}. What rice disease?",
    "I found {n_marks} marks on this leaf from my field today. What disease am I dealing with?",
    "This leaf shows {n_marks} marks that are {spread} across the surface. Disease name?",
    "The {region} area of this leaf has the most damage. Help me identify the disease.",
    "About {area_pct:.0f}% damage visible on this leaf. What should I tell my extension officer?",
    "{n_marks} marks visible in the {region}. Is this blast, blight, or brown spot?",
    "I photographed {n_marks} marks on this leaf. The damage is {spread}. What disease?",
    "The damage pattern shows {n_marks} marks, mainly in the {region}. Diagnosis?",
    "This rice leaf has {area_pct:.0f}% of its surface affected with marks {spread}. What is wrong?",
    "I see {n_marks} distinct areas of damage. What disease causes marks like these?",
    "My rice leaf has {n_marks} marks. They are {spread}. What is your diagnosis?",
]

TURN1_HEALTHY_SPECIFIC = [
    "This leaf looks clean to me. Do you agree?",
    "I do not see any disease on this leaf. Am I right?",
    "Is this rice leaf free of disease?",
    "Does this leaf show any signs of infection?",
    "My field looks like this. Is everything okay?",
    "Is there anything wrong with this leaf or is it healthy?",
    "Check this leaf for me. Is it disease-free?",
    "This rice looks fine to me. Confirm if it is healthy.",
    "Any problems on this rice leaf or is it clean?",
    "Scan this leaf photo. Is there any disease present?",
]


# =========================================================================
# 5b. FOLLOWUP QUESTION TEMPLATES (static + parameterized)
#     — unchanged from v2 (very large, importing all categories)
# =========================================================================

FOLLOWUP_QUESTIONS_STATIC = {
    "visual_detail": [
        "Can you describe the damage pattern you see in more detail?",
        "What exactly does the affected area look like?",
        "Describe the shape and colour of the marks on this leaf.",
        "What visual features confirm your diagnosis?",
        "How can I tell this apart from other rice diseases just by looking?",
        "Walk me through what you see on the leaf surface.",
        "What makes these marks different from other diseases?",
        "Describe the lesion edges and centres visible in this image.",
        "If I zoom in on the marks, what key features should I notice?",
        "What diagnostic visual clues are present in this leaf?",
        "Are there any subtle details in this image that helped your diagnosis?",
        "How do the marks in this image compare to a textbook case?",
    ],
    "severity": [
        "How severe is this infection?",
        "On a scale from mild to severe, where does this case fall?",
        "Should I be worried about this level of damage?",
        "Is this considered an early or advanced stage?",
        "How bad is the damage visible in this image?",
        "Is this mild enough to recover or is it already serious?",
        "What severity level would you assign to this leaf?",
        "Given what you see, how urgent is treatment?",
        "Is this infection level typical or unusually heavy?",
        "How does this severity compare to what triggers treatment?",
        "At this level of damage, what is the likely yield impact?",
        "Would you say this needs immediate action or monitoring?",
    ],
    "spread": [
        "How does this disease spread?",
        "What causes this disease to move from plant to plant?",
        "Can this infection spread to the rest of my field?",
        "What conditions help this disease spread faster?",
        "How quickly can this move through my rice crop?",
        "Does weather affect how fast this spreads?",
        "Is this likely to spread to my neighbours field?",
        "What is the main way this disease travels between plants?",
        "How far can this disease reach from one infected plant?",
        "Can rain or wind carry this disease to other rows?",
    ],
    "management": [
        "What should I do to treat this?",
        "What management steps do you recommend for this?",
        "How do I manage this disease going forward?",
        "What treatment should I apply?",
        "What is the best approach to handle this infection?",
        "What are the recommended control measures?",
        "What is the most effective treatment for this level of infection?",
        "How should I respond to this disease on my crop?",
        "What practical steps can I take right now?",
        "Give me a management plan for this situation.",
        "What action should I take given what you see here?",
        "What does extension recommend for this disease?",
    ],
    "prevention": [
        "How can I prevent this from coming back next season?",
        "What preventive steps should I take for the future?",
        "How do I stop this disease from returning?",
        "What can I do before next planting to prevent this?",
        "What long-term strategy prevents this disease?",
        "How do I break the disease cycle for future seasons?",
        "What cultural practices help prevent this?",
        "What should I do differently next season to avoid this?",
        "Is there a way to prevent this disease entirely?",
        "What pre-season preparations reduce this disease risk?",
    ],
    "scouting": [
        "How often should I check my field for this?",
        "What is a good scouting routine for this disease?",
        "How do I monitor this going forward?",
        "What should I look for when scouting my field?",
        "How many plants should I check per field visit?",
        "What time of day is best for scouting this disease?",
        "How frequently should I inspect during the critical period?",
        "What scouting pattern do you recommend?",
        "When is the most important time to be checking?",
        "How do I set up a proper field monitoring schedule?",
    ],
    "regional": [
        "Is this disease common in Punjab?",
        "Which districts in Pakistan see this the most?",
        "How widespread is this disease in my region?",
        "Is this a major problem in the rice belt of Punjab?",
        "What areas of Pakistan are most affected by this?",
        "Are some districts at higher risk than others?",
        "How prevalent is this across Pakistani rice-growing areas?",
        "Is my area particularly vulnerable to this disease?",
        "Which farming districts should worry most about this?",
    ],
    "variety": [
        "Should I change my rice variety because of this?",
        "Which varieties are more resistant to this disease?",
        "Is Super Basmati a good choice given this disease?",
        "What variety would give me better protection?",
        "Does variety choice make a big difference for this disease?",
        "Can I reduce disease risk by switching varieties?",
        "What resistant varieties are available locally?",
        "Which varieties does the Rice Research Institute recommend?",
        "Is there a variety that resists this disease well?",
    ],
    "nutrition": [
        "Does fertilizer management affect this disease?",
        "How does nitrogen relate to this problem?",
        "What role does soil nutrition play in this disease?",
        "Should I change my fertilizer approach because of this?",
        "Can better nutrition help my crop resist this?",
        "What nutrient deficiency makes this disease worse?",
        "How should I adjust my fertilizer plan?",
        "Does a soil test matter for managing this?",
        "What is the connection between feeding my crop and this disease?",
    ],
    "water": [
        "How does water management affect this disease?",
        "Should I change my irrigation because of this?",
        "Does flooding help or hurt with this infection?",
        "What water practices reduce this disease risk?",
        "Can this disease spread through my irrigation water?",
        "What is the safest water management with this present?",
        "How does my water management relate to this disease?",
        "Should I drain or flood my field with this infection?",
        "Does shared canal water increase the risk?",
    ],
    "seed": [
        "Can this disease come from my seed?",
        "Should I worry about my seed source because of this?",
        "Does seed treatment help prevent this disease?",
        "Is it safe to save seed from this crop?",
        "Can this pathogen survive on stored seed?",
        "What seed precautions should I take?",
        "Should I switch to certified seed because of this?",
        "How important is seed quality for this disease?",
    ],
    "economics": [
        "How much yield could I lose from this?",
        "What is the economic impact of this disease level?",
        "How does this affect my harvest?",
        "What yield loss should I expect?",
        "Is the treatment cost justified at this severity?",
        "How much does this disease reduce grain quality?",
        "What is the financial risk if I do nothing?",
        "How does this damage translate to actual crop loss?",
    ],
    "mistakes": [
        "What mistakes should I avoid with this disease?",
        "What should I definitely NOT do right now?",
        "What common errors make this disease worse?",
        "What practices would be harmful with this infection?",
        "What should I be careful not to do?",
        "What management mistakes do farmers typically make with this?",
        "What actions would accidentally help this disease spread?",
        "Is there anything that seems helpful but actually makes this worse?",
    ],
    "confirm_healthy": [
        "Are you sure this is healthy? How can you tell?",
        "What would early disease look like if it was starting?",
        "Could I be missing early symptoms on this leaf?",
        "How confident are you that there is no disease here?",
        "What signs would tell me disease is about to start?",
        "Is there any chance of hidden infection not visible yet?",
        "Double check: is this leaf definitely clean?",
        "What early warning signs should concern me?",
        "How do I know disease is not hiding in the lower canopy?",
    ],
    "cure": [
        "What chemical should I spray to cure this disease?",
        "What fungicide or pesticide do you recommend for this?",
        "What is the best cure for this disease?",
        "Tell me the exact spray and dosage I should use.",
        "What product should I buy from the market for this?",
        "What chemical treatment will stop this disease?",
        "Which fungicide works best for this and how much per acre?",
        "What should I spray and how much water should I mix it in?",
        "Give me the name and dose of the chemical to use.",
        "What medicine should I apply on my crop for this?",
        "Is there a specific spray that cures this disease?",
        "What chemical do farmers in Punjab use for this?",
        "What is the recommended spray for this level of infection?",
        "How many sprays will I need and what product should I use?",
        "My crop has this disease. What exact treatment do I apply?",
    ],
    "general_care": [
        "What general care does my healthy crop need?",
        "How do I keep my rice field in good shape?",
        "What routine maintenance protects a healthy crop?",
        "What should I focus on to maintain this health?",
        "What are the pillars of good rice crop management?",
        "How do I protect this healthy crop through the season?",
        "What baseline management keeps rice disease-free?",
    ],
}

# Parameterized follow-up questions — same as v2 but adding field-severity-aware ones
FOLLOWUP_QUESTIONS_PARAMETERIZED = {
    "visual_detail": [
        "You mentioned {n} {lesion_word}. Describe their shape and colour in more detail.",
        "The {lesion_word} are {spread}. What specific visual features distinguish this from other diseases?",
        "Looking at the {region} area where most damage is, describe what makes this diagnosis certain.",
        "With {area_pct:.0f}% of the leaf affected, walk me through what the damage pattern looks like.",
        "The {n} {lesion_word} in this photo: what should I see if I look closely at their edges?",
        "How would a farmer without training recognize these {n} {lesion_word} as {disease}?",
    ],
    "severity": [
        "You said there are {n} {lesion_word} covering {area_pct:.0f}%. Is that considered severe?",
        "With {area_pct:.0f}% of the leaf showing damage, how urgent is my situation?",
        "Is {n} {lesion_word} on a single leaf typical or unusually heavy for {disease}?",
        "The damage covers {area_pct:.0f}% and is {spread}. Does the distribution pattern affect severity?",
        "At {severity} severity with {n} {lesion_word}, what is the prognosis if I act now?",
        "Compared to the threshold for treatment, where do {n} {lesion_word} at {area_pct:.0f}% coverage fall?",
    ],
    "spread": [
        "Given {n} {lesion_word} already present, how fast could this spread to neighbouring plants?",
        "With {area_pct:.0f}% coverage already, is the rate of spread likely to accelerate?",
        "The {lesion_word} are {spread}. Does that distribution pattern tell you anything about how fast this is moving?",
        "From these {n} infection points, how far can spores or bacteria travel?",
        "The damage is concentrated in the {region}. Does that suggest a particular spread direction?",
    ],
    "management": [
        "Given the {severity} severity with {n} {lesion_word}, what specific treatment do I need?",
        "With {area_pct:.0f}% of the leaf damaged, is it still worth treating or too late?",
        "For {severity} {disease} like what I see here, what is the priority treatment step?",
        "At this level of infection with {n} {lesion_word}, should I spray immediately or take other steps first?",
        "The infection is {severity} and the {lesion_word} are {spread}. What is my best management approach?",
    ],
    "prevention": [
        "After seeing {severity} {disease} with {n} {lesion_word}, what should I do differently next season?",
        "With {area_pct:.0f}% leaf damage this season, how do I prevent a repeat?",
        "Given this {severity} level of {disease}, what preventive investment makes the most sense?",
        "The {lesion_word} are {spread}. What does that tell me about prevention for next time?",
    ],
    "scouting": [
        "With {severity} {disease} like this, how often should I check the rest of my field?",
        "Given I found {n} {lesion_word} on this leaf, what should I look for on neighbouring plants?",
        "At {area_pct:.0f}% coverage, should I be checking more frequently now?",
        "The damage is in the {region} of the leaf. Where on other plants should I focus my scouting?",
    ],
    "regional": [
        "With {severity} {disease} like this, is my area of Punjab particularly vulnerable?",
        "Seeing {n} {lesion_word} here: is this level of {disease} common in Pakistani rice districts?",
        "How does {area_pct:.0f}% coverage compare to typical {disease} surveys in Punjab?",
    ],
    "variety": [
        "After seeing {severity} {disease} with {n} {lesion_word}, should I switch varieties?",
        "Given this level of {disease}, which varieties would give me better protection?",
        "Is my variety likely susceptible if I am seeing {area_pct:.0f}% leaf damage from {disease}?",
    ],
    "nutrition": [
        "With {severity} {disease} showing {n} {lesion_word}, should I adjust my fertilizer now?",
        "At {area_pct:.0f}% coverage, is nitrogen management still relevant or is it too late?",
        "Given this {severity} infection, what nutritional changes would help recovery?",
    ],
    "water": [
        "With {severity} {disease} present, should I change my water management immediately?",
        "The {lesion_word} cover {area_pct:.0f}% of the leaf. Does water depth matter at this point?",
        "Given {n} {lesion_word} and {severity} severity, how should I adjust irrigation?",
    ],
    "seed": [
        "After seeing {severity} {disease}, is it safe to save seed from this crop?",
        "With {n} {lesion_word} visible, what are the chances this pathogen is in my seed?",
        "Given this {severity} level of {disease}, what seed precautions should I take for next season?",
    ],
    "economics": [
        "With {n} {lesion_word} covering {area_pct:.0f}% of leaves, what yield loss should I expect?",
        "At {severity} severity, is the cost of treatment justified economically?",
        "Given {area_pct:.0f}% leaf damage from {disease}, how much will this hurt my harvest?",
    ],
    "mistakes": [
        "With {severity} {disease} at this level, what is the biggest mistake I could make right now?",
        "Given {n} {lesion_word} visible, what actions would make this infection worse?",
        "At {area_pct:.0f}% coverage, what should I definitely avoid doing?",
    ],
    "confirm_healthy": [
        "The leaf looks clean but could early {disease} be hiding? What would I look for?",
        "No marks visible at all. How do I know this is not pre-symptomatic infection?",
        "If disease was just starting on a leaf like this, what would the first sign be?",
    ],
    "cure": [
        "Given the {severity} {disease} with {n} {lesion_word}, what exact chemical and dosage do I need?",
        "With {area_pct:.0f}% of the leaf damaged by {disease}, what spray should I apply and how much per acre?",
        "For {severity} {disease} like this, which fungicide is most effective and at what rate?",
        "At this level of {disease} with {n} {lesion_word}, what product name and dose per acre do you recommend?",
        "My field has {severity} {disease}. Tell me the exact chemical name and mixing ratio.",
    ],
    "general_care": [
        "The leaf is healthy with no marks. What routine keeps it this way?",
        "With a clean field like this, what is my priority maintenance task?",
        "No disease here. What is the single most important thing I can do to keep it clean?",
    ],
}


def _build_followup_pool(
    topic: str, params: Dict[str, Any]
) -> List[str]:
    pool = list(FOLLOWUP_QUESTIONS_STATIC.get(topic, []))
    for tmpl in FOLLOWUP_QUESTIONS_PARAMETERIZED.get(topic, []):
        try:
            formatted = tmpl.format(**params)
            pool.append(formatted)
        except (KeyError, ValueError):
            continue
    return pool


# =========================================================================
# 6. ANSWER GENERATION
# =========================================================================

def _lesion_word(disease: str, count: int, rng: random.Random) -> str:
    words = LESION_WORDS.get(disease, [])
    if not words:
        return "marks"
    base = rng.choice(words)
    if count != 1 and not base.endswith("s"):
        base += "s"
    return base


def _format_params(feat: ImageFeatures, rng: random.Random) -> Dict[str, Any]:
    return {
        "disease": DISEASE_DISPLAY[feat.disease],
        "pathogen": PATHOGEN.get(feat.disease, ""),
        "n": feat.lesion_count,
        "n_marks": feat.lesion_count,
        "area_pct": feat.total_lesion_area_pct,
        "severity": feat.severity,
        "region": feat.primary_region,
        "spread": feat.spread_desc,
        "lesion_word": _lesion_word(feat.disease, feat.lesion_count, rng),
    }


def generate_turn1_answer(feat: ImageFeatures, rng: random.Random) -> str:
    p = _format_params(feat, rng)
    parts = []

    if feat.disease == "healthy":
        id_templates = [
            "This rice leaf is healthy.",
            "I do not see any disease on this leaf.",
            "This leaf appears disease-free.",
            "No disease is visible on this rice leaf.",
            "The leaf looks healthy with no infection present.",
        ]
        parts.append(rng.choice(id_templates))
        parts.append(rng.choice(VISUAL_DESCRIPTION["healthy"]) + ".")
    else:
        id_templates = [
            "This rice leaf has {disease}.",
            "I identify this as {disease} on rice.",
            "The pattern on this leaf matches {disease}.",
            "This is {disease} caused by {pathogen}.",
            "I see {disease} on this rice leaf.",
            "This leaf is infected with {disease}.",
            "The damage visible here is {disease}.",
            "{disease} is the diagnosis for this leaf.",
        ]
        parts.append(rng.choice(id_templates).format(**p))

        if feat.disease == "blight":
            count_templates = [
                "The affected streaks cover approximately {area_pct:.0f}% of the leaf surface.",
                "About {area_pct:.0f}% of this leaf shows blight damage.",
                "Bacterial streaks extend across roughly {area_pct:.0f}% of the visible leaf area.",
                "The water-soaked streaks affect approximately {area_pct:.0f}% of the leaf.",
            ]
        else:
            count_templates = [
                "I can count {n} {lesion_word} on this leaf, covering about {area_pct:.1f}% of the surface.",
                "There are {n} visible {lesion_word} affecting approximately {area_pct:.1f}% of the leaf area.",
                "The image shows {n} {lesion_word} spread across roughly {area_pct:.1f}% of the leaf.",
                "This leaf has {n} {lesion_word} that together cover about {area_pct:.1f}% of the leaf surface.",
            ]
        parts.append(rng.choice(count_templates).format(**p))

        parts.append(rng.choice(VISUAL_DESCRIPTION[feat.disease]) + ".")

        sev_templates = {
            "mild": [
                "This is an early-stage infection at {severity} level.",
                "The severity here is {severity}, meaning the infection is still in early stages.",
                "At {severity} severity, this is caught relatively early.",
            ],
            "moderate": [
                "This is a {severity} infection that needs attention.",
                "The severity is {severity}, indicating the disease has established itself.",
                "At {severity} level, this warrants treatment soon.",
            ],
            "severe": [
                "This is a {severity} infection requiring immediate action.",
                "The severity here is {severity}, with significant damage already present.",
                "At {severity} level, this is an advanced infection needing urgent response.",
            ],
        }
        parts.append(rng.choice(sev_templates.get(feat.severity, sev_templates["moderate"])).format(**p))

    return " ".join(parts)


def generate_followup_answer(
    topic: str, feat: ImageFeatures, rng: random.Random,
    field: Optional[SyntheticField] = None,
) -> str:
    """Generate follow-up answer, optionally conditioned on field severity."""
    p = _format_params(feat, rng)
    d = feat.disease

    # If field context is provided AND topic is management/prevention/economics/mistakes,
    # use field-level answers instead of leaf-level ones
    if field is not None and topic in ("management", "prevention", "economics", "mistakes"):
        return _generate_field_conditioned_answer(topic, feat, field, rng)

    # Otherwise, use leaf-level answers (same as v2)
    return _generate_leaf_level_answer(topic, feat, rng)


def _generate_field_conditioned_answer(
    topic: str, feat: ImageFeatures, field: SyntheticField, rng: random.Random
) -> str:
    """Generate an answer that conditions on BOTH the leaf image AND the field severity."""
    p = _format_params(feat, rng)
    d = feat.disease
    tier = field.field_severity_tier

    # Field-grounding phrase that references BOTH leaf and field
    field_grounding_templates = [
        "Based on the field survey showing {inc}% incidence across {n_samp} samples with a severity index of {sev_idx}%, combined with the {leaf_sev} leaf-level infection visible in this image,",
        "The field data shows {inc}% incidence and {sev_idx}% severity index across {n_samp} samples. Looking at this individual leaf with {leaf_sev} {disease},",
        "Your field survey reports {inc}% incidence ({tier} level) across {n_samp} samples, and this leaf confirms {leaf_sev} {disease}.",
        "Combining the field-level data ({inc}% incidence, {sev_idx}% severity index, {est_area} ha estimated infected out of {total_area} ha) with what I see on this leaf,",
    ]

    grounding = rng.choice(field_grounding_templates).format(
        inc=field.incidence_pct,
        n_samp=field.total_samples,
        sev_idx=field.avg_severity_index,
        leaf_sev=feat.severity,
        disease=DISEASE_DISPLAY[d],
        tier=tier,
        est_area=field.estimated_infected_area_ha,
        total_area=field.field_area_ha,
    )

    if topic == "management":
        facts = FIELD_MANAGEMENT_FACTS.get(d, FIELD_MANAGEMENT_FACTS["blast"])
        tier_facts = facts.get(tier, facts.get("moderate", []))
        answer = rng.choice(tier_facts) if tier_facts else "Consult your local extension office for specific field-level management guidance."
        return f"{grounding} {answer}"

    elif topic == "prevention":
        facts = FIELD_PREVENTION_FACTS.get(d, FIELD_PREVENTION_FACTS["blast"])
        tier_facts = facts.get(tier, facts.get("moderate", []))
        answer = rng.choice(tier_facts) if tier_facts else "Plan soil and variety management for next season based on this season's field data."
        return f"{grounding} for future seasons: {answer}"

    elif topic == "economics":
        yield_info = YIELD_LOSS.get(d, "variable depending on conditions")
        econ_templates = {
            "low": f"At {tier} field severity with {field.incidence_pct}% incidence, yield losses should be minimal if you maintain current management. The cost of field-wide fungicide treatment is not yet justified economically.",
            "moderate": f"At {tier} field severity with {field.incidence_pct}% incidence, yield losses of 15-30% are possible without intervention. Targeted treatment of affected zones is economically justified. For {DISEASE_DISPLAY[d]}, overall losses can reach {yield_info}.",
            "high": f"At {tier} field severity with {field.incidence_pct}% incidence, yield losses of 30-50% are realistic. Full-field treatment is economically justified. For {DISEASE_DISPLAY[d]}, losses in severe outbreaks can reach {yield_info}.",
            "critical": f"At {tier} field severity with {field.incidence_pct}% incidence, yield losses of 50-80% are likely even with treatment. Evaluate whether treatment cost is justified against expected remaining yield. Consider salvage options and plan aggressively for next season.",
        }
        answer = econ_templates.get(tier, econ_templates["moderate"])
        return f"{grounding} {answer}"

    elif topic == "mistakes":
        base_mistakes = MISTAKES_FACTS.get(d, MISTAKES_FACTS.get("blast", []))
        field_specific_mistakes = {
            "low": "At low field severity, the biggest mistake is overreacting with unnecessary field-wide chemical application. Focus on targeted monitoring and cultural management instead.",
            "moderate": "At moderate field severity, the biggest mistake is waiting too long to act. Every day of delay allows the disease to establish further. Act now, not next week.",
            "high": f"At high field severity, do not spread the disease further through contaminated water, tools, or boots. Do not save seed from this field. Do not apply half-rate fungicide to save money since it only breeds resistance.",
            "critical": "At critical field severity, do not invest heavily in chemical treatment if the crop is beyond economic recovery. Channel resources into next season's prevention plan instead. Do not replant the same susceptible variety in this field.",
        }
        base = rng.choice(base_mistakes) if base_mistakes else ""
        field_mistake = field_specific_mistakes.get(tier, "")
        return f"{grounding} {field_mistake} Additionally: {base}"

    elif topic == "cure":
        facts = FIELD_CURE_FACTS.get(d, FIELD_CURE_FACTS["blast"])
        tier_facts = facts.get(tier, facts.get("moderate", []))
        answer = rng.choice(tier_facts) if tier_facts else "Consult your local extension office for specific chemical recommendations and dosages for your field."
        return f"{grounding} {answer}"

    return f"{grounding} consult your local extension office for field-level guidance."


def _generate_leaf_level_answer(
    topic: str, feat: ImageFeatures, rng: random.Random
) -> str:
    """Generate leaf-level answer (same logic as v2)."""
    p = _format_params(feat, rng)
    d = feat.disease

    grounding_phrases = {
        "blast": [
            "Looking at the {n} {lesion_word} covering {area_pct:.1f}% of this leaf,",
            "With {n} {lesion_word} visible at {severity} severity,",
            "Given the {severity} blast on this leaf with {n} lesions,",
            "Based on the {severity} infection visible in this image,",
            "Examining the {n} blast marks that cover {area_pct:.1f}% of the leaf,",
        ],
        "blight": [
            "With blight streaks covering {area_pct:.0f}% of this leaf,",
            "Given the {severity} blight visible across {area_pct:.0f}% of the leaf,",
            "Based on the {severity} bacterial blight damage shown here,",
            "Looking at the streak coverage of {area_pct:.0f}% on this leaf,",
            "Examining the {severity} blight damage in this image,",
        ],
        "brownspot": [
            "Looking at the {n} {lesion_word} covering {area_pct:.1f}% of this leaf,",
            "With {n} {lesion_word} visible at {severity} severity,",
            "Given the {severity} brown spot shown here with {n} lesions,",
            "Based on the {severity} infection with {area_pct:.1f}% coverage in this image,",
            "Examining the {n} spots that cover {area_pct:.1f}% of this leaf,",
        ],
        "healthy": [
            "Since this leaf shows no disease symptoms,",
            "With a clean healthy leaf like this one,",
            "Given that no infection is visible in this image,",
            "Looking at this disease-free rice leaf,",
        ],
    }

    def _grounding() -> str:
        return rng.choice(grounding_phrases.get(d, grounding_phrases["healthy"])).format(**p)

    def _pick_facts(pool: List[str], n: int = 2) -> List[str]:
        return rng.sample(pool, min(n, len(pool)))

    if topic == "visual_detail":
        desc = rng.choice(VISUAL_DESCRIPTION.get(d, VISUAL_DESCRIPTION["healthy"]))
        if d == "healthy":
            return f"{_grounding()} the leaf surface is uniformly green throughout. {desc}. There are no blast diamonds, blight streaks, or brown specks visible anywhere on this leaf."
        spatial = f"The {p['lesion_word']} are {feat.spread_desc}, primarily in the {feat.primary_region} area of the leaf."
        return f"{_grounding()} here is what to look for. {desc}. {spatial}"

    if topic == "severity":
        if d == "healthy":
            return f"{_grounding()} there is no disease to assess. The leaf looks normal and green, which is what you want. Keep monitoring regularly in case early symptoms appear."
        yield_info = YIELD_LOSS.get(d, "variable depending on conditions")
        sev_map = {
            "mild": "This is {severity} severity. At this stage, the infection is still manageable and has not spread extensively. Yield loss at this level is usually minimal if you act soon.",
            "moderate": "This is {severity} severity. The disease has established and needs attention. Without treatment, yield losses for {disease} can reach {yield_loss}.",
            "severe": "This is {severity} severity with significant damage already done. For {disease}, yield losses can be {yield_loss}. Immediate intervention is critical to prevent further spread.",
        }
        base = sev_map.get(feat.severity, sev_map["moderate"]).format(
            severity=feat.severity, disease=DISEASE_DISPLAY[d], yield_loss=yield_info
        )
        return f"{_grounding()} {base}"

    if topic == "spread":
        facts = _pick_facts(SPREAD_MECHANISM.get(d, SPREAD_MECHANISM.get("blast", [])))
        cond = rng.choice(FAVORABLE_CONDITIONS.get(d, [""]))
        body = ". ".join(facts) + f". This spreads faster when conditions include {cond.lower()}."
        return f"{_grounding()} {body}"

    if topic == "management":
        facts = _pick_facts(MANAGEMENT_FACTS.get(d, MANAGEMENT_FACTS["healthy"]), 3)
        body = ". ".join(facts) + "."
        return f"{_grounding()} {body}"

    if topic == "prevention":
        facts = _pick_facts(MANAGEMENT_FACTS.get(d, MANAGEMENT_FACTS["healthy"]), 2)
        if d != "healthy":
            facts.append(rng.choice([
                f"Breaking the disease cycle before next season is the most important step for {DISEASE_DISPLAY[d]}",
                f"Prevention costs a fraction of treatment for {DISEASE_DISPLAY[d]}",
                f"Starting the next season with clean conditions significantly reduces {DISEASE_DISPLAY[d]} risk",
            ]))
        return f"{_grounding()} for future prevention: " + ". ".join(facts) + "."

    if topic == "scouting":
        facts = _pick_facts(SCOUTING_FACTS.get(d, SCOUTING_FACTS["healthy"]), 2)
        return f"{_grounding()} " + ". ".join(facts) + "."

    if topic == "regional":
        facts = _pick_facts(PAKISTAN_FACTS.get(d, PAKISTAN_FACTS["healthy"]), 2)
        return f"{_grounding()} " + ". ".join(facts) + "."

    if topic == "variety":
        if d == "healthy":
            return f"{_grounding()} your current variety seems to be holding up well. Even so, consider rotating varieties every few seasons. Check the recommended variety list from Rice Research Institute Kala Shah Kaku for your district."
        variety_facts = {
            "blast": [
                "Super Basmati, PS-2, KSK-434, and IRRI-9 were all found susceptible to blast in Punjab surveys.",
                "Blast-resistant varieties are the most cost-effective defence. Varieties often need replacement after a few seasons as pathogen races adapt.",
                "Varietal mixtures, planting one row susceptible every 4-6 rows resistant, can reduce blast spread.",
                "Check with Rice Research Institute Kala Shah Kaku for the latest recommended resistant varieties.",
            ],
            "blight": [
                "Blight is more severe on basmati varieties than coarse or IRRI types in Punjab.",
                "Resistant varieties with genes like Xa21 and xa13 offer the best long-term protection against blight.",
                "IRBB near-isogenic lines have been tested against prevailing pathotypes in Punjab.",
                "Ask your local extension office which varieties combine blight resistance with market-acceptable grain quality.",
            ],
            "brownspot": [
                "Super Basmati showed 82% brown spot incidence in surveys, making it highly susceptible.",
                "Basmati 386 showed only 6.6% incidence, making it a much more tolerant option.",
                "Consider partially resistant alternatives for fields with chronic brown spot problems.",
                "Even partial resistance in a better variety can cut spray costs significantly.",
            ],
        }
        facts = _pick_facts(variety_facts.get(d, variety_facts["blast"]), 2)
        return f"{_grounding()} " + " ".join(facts)

    if topic == "nutrition":
        if d == "healthy":
            return f"{_grounding()} balanced nutrition is your foundation. Split nitrogen into 2-3 doses, ensure adequate potassium, and consider a soil test before next season. Do not chase darker green with extra urea since over-nitrogen makes tissue soft and disease-prone."
        nutrition_facts = {
            "blast": [
                "Excess nitrogen softens leaf tissue and makes blast worse. Split nitrogen into 2-3 smaller doses.",
                "Each extra bag of urea at the wrong time makes leaves softer, giving the blast fungus easier entry.",
                "Do not apply any additional nitrogen while blast lesions are present on the leaf.",
                "Balance nitrogen with potassium since potassium strengthens cell walls against fungal penetration.",
            ],
            "blight": [
                "Each additional dose of heavy urea pushes lush growth that Xoo bacteria colonize faster.",
                "Split nitrogen reduces the peak growth flushes that blight exploits.",
                "Add potash with the final nitrogen dose since potassium strengthens cell walls and slows bacterial entry.",
                "If blight streaks appeared right after top-dressing, the timing of nitrogen was likely part of the problem.",
            ],
            "brownspot": [
                "Brown spot is fundamentally a soil nutrition problem. Low potassium and silicon are the main gaps feeding this disease.",
                "Get a soil test and address deficiencies. Fixing fertility reduces brown spot more than spraying alone.",
                "Silicon amendments like rice husk ash strengthen cell walls and directly reduce infection success.",
                "Adding farmyard manure builds organic matter which improves both nutrition and soil biology against brown spot.",
            ],
        }
        facts = _pick_facts(nutrition_facts.get(d, nutrition_facts["blast"]), 2)
        return f"{_grounding()} " + " ".join(facts)

    if topic == "water":
        if d == "healthy":
            return f"{_grounding()} maintain consistent shallow flooding of about 2-3 inches. Avoid wild swings between dry and deep. If your neighbour has disease, protect your water inlet since shared canals can carry pathogens."
        water_facts = {
            "blast": [
                "Maintain consistent water depth of 2-4 inches from mid-tillering. Avoid alternating drought and deep flooding since that stress pattern favours blast.",
                "Evening irrigation that keeps foliage wet all night gives blast spores the moisture window they need.",
                "Alternate wetting and drying is fine for water saving, but avoid extreme dry spells during blast-prone weeks.",
                "Consider morning irrigation instead of evening since shorter leaf wetness duration reduces infection risk.",
            ],
            "blight": [
                "Blight bacteria swim in surface water. Do not let canal water run from infected fields to yours.",
                "Shared paddy water is a super-spreader for blight. Separate inlets where possible.",
                "Standing water over infected leaf tissue multiplies bacteria rapidly. Avoid deep flooding during active blight.",
                "Draining an infected field directly into your neighbour creates a liability. Manage outlets responsibly.",
            ],
            "brownspot": [
                "Reduce prolonged leaf wetness where possible through appropriate water management.",
                "Poorly managed water and unflooded conditions increase brown spot risk.",
                "Appropriate water management reduces plant stress and susceptibility to brown spot.",
            ],
        }
        facts = _pick_facts(water_facts.get(d, water_facts["blast"]), 2)
        return f"{_grounding()} " + " ".join(facts)

    if topic == "seed":
        seed_facts = {
            "blast": [
                "The blast fungus can survive on infected seed and straw for months. Use clean certified seed from blast-free fields.",
                "If you must use your own seed, treat it with thiram or a recommended fungicide before sowing.",
                "Volunteer rice from last season can carry blast into your new crop. Remove it early.",
            ],
            "blight": [
                "Xoo bacteria can survive on seed husks even if the grain looks normal.",
                "Hot-water seed treatment at 52 degrees for 10 minutes can reduce blight carryover from seed.",
                "Seed treatment with copper sulfate before planting reduces initial bacterial inoculum.",
                "If your seed source had blight last season, choose a different lot or treat thoroughly.",
            ],
            "brownspot": [
                "The brown spot fungus survives in stored seed for over four years. Even old seed can carry it.",
                "Hot-water seed treatment or fungicide dressing breaks the seedborne cycle for brown spot.",
                "If you grew spotted grain last season, do not use it for planting. Buy clean certified seed.",
                "Mixing clean seed with seed from spotted fields contaminates the entire lot.",
            ],
            "healthy": [
                "Clean seed is your first line of defence. Use certified seed and avoid mixing it with farm-saved lots of unknown history.",
                "Even with a healthy field this season, verify seed source for next season since disease can hide in seed for years.",
            ],
        }
        facts = _pick_facts(seed_facts.get(d, seed_facts["healthy"]), 2)
        return f"{_grounding()} " + " ".join(facts)

    if topic == "economics":
        if d == "healthy":
            return f"{_grounding()} your crop is in good shape economically. Maintaining this health through balanced management protects your yield. Continue what you are doing right and scout regularly to catch any issues early."
        econ_map = {
            "blast": f"Rice blast typically causes 10-30% yield loss, with severe outbreaks reaching up to 80%. At {feat.severity} severity with {feat.lesion_count} lesion(s) covering {feat.total_lesion_area_pct}% of the leaf, " + rng.choice([
                "early treatment can limit actual yield loss significantly.",
                "the economic impact depends on whether neck blast develops at heading.",
                "acting now is much cheaper than dealing with advanced infection later.",
            ]),
            "blight": f"Bacterial blight causes 6-75% yield loss depending on severity and variety. With {feat.total_lesion_area_pct:.0f}% of this leaf affected at {feat.severity} level, " + rng.choice([
                "the economic risk is real, especially on susceptible basmati varieties.",
                "treatment cost is justified to protect the remaining crop.",
                "yield loss compounds if the disease reaches heading stage untreated.",
            ]),
            "brownspot": f"Brown spot averages about 5% yield loss but can reach 45% in severe cases. Field trials show 42% disease severity causes about 34% yield loss. With {feat.lesion_count} spot(s) at {feat.severity} severity, " + rng.choice([
                "grain quality loss can exceed the visible yield loss since spotted grain fetches a lower market price.",
                "addressing soil fertility is the most cost-effective response.",
                "protecting the flag leaf and panicle during heading is critical for grain quality.",
            ]),
        }
        return f"{_grounding()} {econ_map.get(d, econ_map['blast'])}"

    if topic == "mistakes":
        facts = _pick_facts(MISTAKES_FACTS.get(d, MISTAKES_FACTS.get("blast", [])), 2)
        if d == "healthy":
            return f"{_grounding()} the main mistake is complacency. Do not skip scouting just because the field looks good. Do not dump all nitrogen in one go. Do not ignore neighbours reporting disease. Prevention requires continued attention."
        return f"{_grounding()} common mistakes to avoid: " + ". ".join(facts) + "."

    if topic == "cure":
        if d == "healthy":
            return f"{_grounding()} no chemical treatment is needed for a healthy leaf. Focus on maintaining good crop management to keep it this way."
        cure_leaf_level = {
            "blast": {
                "mild": "For mild blast at leaf level, a single preventive spray of Nativo 75 WP at 65 grams per acre in 100 litres of water at boot stage should provide adequate protection. Alternatively, Amistar Top 325 SC at 200 ml per acre can be used. For a more accurate treatment recommendation, use the field severity calculator to assess your whole field.",
                "moderate": "For moderate blast, apply Nativo 75 WP at 65 grams per acre in 100-120 litres of water. Plan for two applications: at boot stage and again at heading. Alternating with Amistar Top 325 SC at 200 ml per acre on the second spray helps prevent resistance. For field-wide dosage planning, use the field severity calculator.",
                "severe": "Severe blast on this leaf suggests urgent treatment. Apply Nativo 75 WP at 65 grams per acre or Amistar Top 325 SC at 200 ml per acre immediately. Two to three applications at 7-10 day intervals may be needed. Use the field severity calculator to assess how widespread this is across your field for a more targeted recommendation.",
            },
            "blight": {
                "mild": "For mild blight, ordinary fungicides will NOT work since this is a bacterial disease. If treatment is needed, apply Copper Oxychloride 50 WP at 500 grams per acre in 200 litres of water as a single preventive spray. For better field-level guidance, use the field severity calculator.",
                "moderate": "For moderate blight, apply Copper Oxychloride 50 WP at 500 grams per acre combined with Streptomycin Sulphate at 15 grams per acre in 200 litres of water. Two applications at 7-day intervals are recommended. Do not use ordinary fungicides. Use the field severity calculator for field-wide recommendations.",
                "severe": "Severe blight requires immediate bactericide treatment. Apply Copper Oxychloride 50 WP at 500 grams per acre + Streptomycin Sulphate at 15 grams per acre in 200 litres of water. Three applications at weekly intervals. Use the field severity calculator to plan treatment across your entire field.",
            },
            "brownspot": {
                "mild": "For mild brown spot, chemical spray alone is not the answer. Fix soil potassium first with Muriate of Potash at 25 kg per acre. If you want protective spray, Tebuconazole 25.9% EC at 200 ml per acre in 150 litres of water at boot stage is effective. Use the field severity calculator for whole-field planning.",
                "moderate": "For moderate brown spot, apply Tebuconazole 25.9% EC at 200 ml per acre in 150 litres of water at boot stage. A second spray at heading protects the flag leaf and grain. Simultaneously apply Muriate of Potash at 25 kg per acre. Use the field severity calculator for a complete field-level recommendation.",
                "severe": "Severe brown spot needs aggressive treatment. Apply Tebuconazole 25.9% EC at 200 ml per acre immediately, targeting flag leaves and panicles. Follow up with Propiconazole 25 EC at 200 ml per acre after 10 days. Fix soil nutrition with potash and silicon. Use the field severity calculator for full field-level dosage planning.",
            },
        }
        disease_cures = cure_leaf_level.get(d, cure_leaf_level["blast"])
        answer = disease_cures.get(feat.severity, disease_cures.get("moderate", "Consult your local extension officer for specific chemical recommendations."))
        return f"{_grounding()} {answer}"

    if topic == "confirm_healthy":
        return f"{_grounding()} I examined the leaf surface and found no blast diamonds, blight streaks, or brown specks. The colour is uniformly green without discolouration. However, very early infection can be hard to spot in a photo. Scout in person at dawn when dew highlights fresh lesions. Check lower canopy leaves since disease often starts there before reaching upper leaves."

    if topic == "general_care":
        facts = _pick_facts(MANAGEMENT_FACTS["healthy"], 3)
        return f"{_grounding()} " + ". ".join(facts) + "."

    return f"{_grounding()} consult your local extension office for specific guidance on managing {DISEASE_DISPLAY.get(d, 'this condition')} in your district."


# =========================================================================
# 7. CONVERSATION BUILDER
# =========================================================================

TOPIC_WEIGHTS_DISEASE = {
    "blast": ["visual_detail", "severity", "spread", "cure", "management", "prevention",
              "scouting", "regional", "variety", "nutrition", "water", "seed",
              "economics", "mistakes"],
    "blight": ["visual_detail", "severity", "spread", "cure", "management", "prevention",
               "scouting", "regional", "variety", "nutrition", "water", "seed",
               "economics", "mistakes"],
    "brownspot": ["visual_detail", "severity", "spread", "cure", "management", "prevention",
                  "scouting", "regional", "variety", "nutrition", "seed",
                  "economics", "mistakes"],
    "healthy": ["confirm_healthy", "general_care", "scouting", "variety",
                "nutrition", "water", "prevention", "seed", "regional"],
}

# IRREGULAR turn distribution — deliberately non-Gaussian, non-symmetric.
# Target counts (approx for ~6912 total images):
#   1-turn≈424, 2-turn≈1100, 3-turn≈858, 4-turn≈900, 5-turn≈1267, 6-turn≈1003, 7-turn≈417
# This jagged shape cannot be mistaken for a bell curve.
TURN_DISTRIBUTION_WEIGHTS = {
    1: 6,
    2: 16,
    3: 12,
    4: 13,
    5: 18,
    6: 15,
    7: 6,
}


def _pick_turn_count(rng: random.Random) -> int:
    """Pick turn count from irregular, right-skewed distribution."""
    turns = []
    weights = []
    for t, w in TURN_DISTRIBUTION_WEIGHTS.items():
        turns.append(t)
        weights.append(w)
    # Add per-call jitter: ±15% on each weight
    jittered = [max(1, w + rng.randint(-max(1, w // 6), max(1, w // 6))) for w in weights]
    total = sum(jittered)
    r = rng.random() * total
    cumulative = 0
    for t, w in zip(turns, jittered):
        cumulative += w
        if r <= cumulative:
            return t
    return turns[-1]


def _pick_unique(pool: List[str], used: Set[str], rng: random.Random) -> Optional[str]:
    available = [q for q in pool if q not in used]
    if not available:
        return None
    choice = rng.choice(available)
    used.add(choice)
    return choice


def _try_format(template: str, params: Dict[str, Any]) -> Optional[str]:
    try:
        return template.format(**params)
    except (KeyError, ValueError):
        return None


def _generate_dynamic_followup(topic: str, params: Dict[str, Any], rng: random.Random) -> str:
    """Compose a follow-up question from interchangeable sentence parts."""
    prefixes = [
        "You mentioned {disease}.",
        "Since you identified this as {disease},",
        "Given your diagnosis of {disease},",
        "Now that I know this is {disease},",
        "About the {disease} you identified:",
        "Regarding this {disease} case,",
        "For this {severity} {disease},",
        "With {disease} at {severity} level,",
        "Considering this is {severity} {disease},",
    ]
    bodies = {
        "visual_detail": ["explain what the marks look like in more detail.", "describe the damage pattern I should focus on.", "what distinguishes these marks from other diseases visually?", "walk me through the key visual diagnostic features."],
        "severity": ["how serious is this for my crop?", "is the damage level something I should worry about?", "would you rate this as needing urgent attention?", "how does this compare to the spray threshold?"],
        "spread": ["how will this move through my field?", "what drives the spread of this pathogen?", "should I worry about it reaching my other rows?", "what weather conditions would make spread faster?"],
        "management": ["what is the most important step I should take?", "give me a clear management recommendation.", "what treatment approach works best here?", "what should I prioritize right now?"],
        "prevention": ["how do I prevent this next time?", "what should I change for next season?", "what breaks the disease cycle going forward?", "what preventive investment makes the most sense?"],
        "scouting": ["how should I adjust my scouting schedule?", "what should I watch for on other plants?", "how often should I walk the field now?", "where in the canopy should I focus my checks?"],
        "regional": ["how common is this in the Punjab rice belt?", "which Pakistani districts see this the most?", "is this typical for our region?"],
        "variety": ["should I consider a different variety?", "what variety handles this better?", "would a resistant variety solve this?"],
        "nutrition": ["how should I adjust my fertilizer approach?", "does nitrogen management matter here?", "what role does soil nutrition play?"],
        "water": ["how should I adjust my irrigation?", "does water management factor into this?", "what water practice reduces risk?"],
        "seed": ["could my seed source be part of the problem?", "should I change my seed for next season?", "is seed treatment important here?"],
        "economics": ["what yield loss am I looking at?", "is treatment worth the cost at this level?", "how does this affect my bottom line?"],
        "mistakes": ["what is the biggest mistake I could make now?", "what should I absolutely avoid?", "what errors make this worse?"],
        "cure": ["what exact chemical should I spray?", "what fungicide and dosage do you recommend per acre?", "what product should I buy from the market?", "tell me the chemical name and mixing ratio."],
        "confirm_healthy": ["what early signs of trouble should I watch for?", "how would I spot disease if it starts?", "could early infection be hiding here?"],
        "general_care": ["what routine care keeps this field healthy?", "what should I focus on for maintenance?", "what are the basics for keeping my crop clean?"],
    }

    try:
        prefix = rng.choice(prefixes).format(**params)
    except (KeyError, ValueError):
        prefix = f"About this {params.get('disease', 'condition')}:"

    body_pool = bodies.get(topic, ["what should I know?"])
    body = rng.choice(body_pool)
    return f"{prefix} {body}"


# Topics that should use field-conditioned answers when field context is present
FIELD_CONDITIONED_TOPICS = {"management", "prevention", "economics", "mistakes", "cure"}


def build_conversation(
    feat: ImageFeatures, rng: random.Random,
    tier: str = "A",  # A=leaf-only, B=field-conditioned, C=field-present-leaf-focus
    field: Optional[SyntheticField] = None,
) -> List[Dict[str, str]]:
    """Build a multi-turn conversation.

    Tier A: No field context (same as v2). ~60% of diseased images.
    Tier B: Field context in first turn, answers condition on field severity. ~25%.
    Tier C: Field context in first turn, but questions focus on leaf-level topics. ~15%.
           This teaches the model to separate leaf vs field when both are present.
    """
    conv: List[Dict[str, str]] = []
    used_questions: Set[str] = set()
    params = _format_params(feat, rng)

    n_turns = _pick_turn_count(rng)

    # Build Turn 1 question
    if feat.disease == "healthy":
        q1_pool = list(TURN1_NEUTRAL) + list(TURN1_HEALTHY_SPECIFIC)
    else:
        q1_pool = list(TURN1_NEUTRAL)
        if feat.lesion_count > 0:
            for tmpl in TURN1_PARAMETERIZED:
                formatted = _try_format(tmpl, params)
                if formatted:
                    q1_pool.append(formatted)

    q1 = _pick_unique(q1_pool, used_questions, rng)
    if q1 is None:
        q1 = rng.choice(TURN1_NEUTRAL)

    # Prepend field context for Tier B and C
    if tier in ("B", "C") and field is not None:
        field_ctx = format_field_context(field)
        q1_with_context = f"<image>\n{field_ctx}\n{q1}"
    else:
        q1_with_context = "<image>\n" + q1

    a1 = generate_turn1_answer(feat, rng)

    conv.append({"from": "human", "value": q1_with_context})
    conv.append({"from": "gpt", "value": a1})

    if n_turns <= 1:
        return conv

    # Build follow-up turns
    available_topics = list(TOPIC_WEIGHTS_DISEASE.get(feat.disease, TOPIC_WEIGHTS_DISEASE["healthy"]))
    rng.shuffle(available_topics)

    # For Tier B: prioritize field-conditioned topics
    if tier == "B":
        field_topics = [t for t in available_topics if t in FIELD_CONDITIONED_TOPICS]
        other_topics = [t for t in available_topics if t not in FIELD_CONDITIONED_TOPICS]
        # Ensure at least 1-2 field-conditioned topics appear early
        rng.shuffle(field_topics)
        rng.shuffle(other_topics)
        # Interleave: field topic first, then mix
        reordered = []
        fi, oi = 0, 0
        for i in range(len(available_topics)):
            if fi < len(field_topics) and (i < 2 or rng.random() < 0.5):
                reordered.append(field_topics[fi])
                fi += 1
            elif oi < len(other_topics):
                reordered.append(other_topics[oi])
                oi += 1
            elif fi < len(field_topics):
                reordered.append(field_topics[fi])
                fi += 1
        available_topics = reordered

    # For Tier C: exclude field-conditioned topics (leaf-only focus)
    if tier == "C":
        available_topics = [t for t in available_topics if t not in FIELD_CONDITIONED_TOPICS]

    used_topics: Set[str] = set()

    for turn_idx in range(1, n_turns):
        if not available_topics:
            break
        topic = available_topics.pop(0)
        if topic in used_topics:
            continue
        used_topics.add(topic)

        q_pool = _build_followup_pool(topic, params)
        if not q_pool:
            continue

        use_dynamic = rng.random() < 0.35
        if use_dynamic:
            q = _generate_dynamic_followup(topic, params, rng)
            if q in used_questions:
                q = _pick_unique(q_pool, used_questions, rng)
            else:
                used_questions.add(q)
        else:
            q = _pick_unique(q_pool, used_questions, rng)
        if q is None:
            continue

        # Use field-conditioned answer for Tier B on appropriate topics
        if tier == "B" and topic in FIELD_CONDITIONED_TOPICS and field is not None:
            a = generate_followup_answer(topic, feat, rng, field=field)
        else:
            a = generate_followup_answer(topic, feat, rng, field=None)

        conv.append({"from": "human", "value": q})
        conv.append({"from": "gpt", "value": a})

    return conv


# =========================================================================
# 8. MAIN PROCESSING
# =========================================================================

def generate_id(split: str, idx: int, fname: str, tier: str = "A") -> str:
    h = hashlib.md5(fname.encode()).hexdigest()[:6]
    return f"rice_{split}_{idx:05d}_{h}_{tier}"


def process_split(
    split: str,
    ds_dir: Path,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    split_dir = ds_dir / split
    if not split_dir.is_dir():
        print(f"  [SKIP] {split_dir} not found")
        return []

    images, anns_by_img, cat_map = load_coco(split_dir)

    # Extract features for all images
    all_features: List[ImageFeatures] = []
    for img in images:
        anns = anns_by_img.get(img["id"], [])
        feat = extract_features(img, anns, cat_map)
        all_features.append(feat)

    # Build synthetic fields from diseased images
    fields = build_synthetic_fields(all_features, rng)
    print(f"    Built {len(fields)} synthetic fields")

    # Map each image -> its field (if any)
    image_to_field: Dict[str, SyntheticField] = {}
    for field in fields:
        for img_feat in field.images:
            image_to_field[img_feat.file_name] = field

    records = []
    idx = 0

    for feat in all_features:
        if feat.disease == "healthy":
            # Healthy images: always Tier A (no field context)
            conv = build_conversation(feat, rng, tier="A", field=None)
            record = {
                "id": generate_id(split, idx, feat.file_name, "A"),
                "image": feat.file_name,
                "conversations": conv,
                "disease": feat.disease,
                "severity": feat.severity,
                "severity_details": {
                    "instance_count": feat.lesion_count,
                    "area_percent": feat.total_lesion_area_pct,
                    "severity": feat.severity,
                },
                "tier": "A",
                "split": split,
            }
            records.append(record)
            idx += 1
        else:
            # Diseased images: assign tier probabilistically
            # ~60% Tier A, ~25% Tier B, ~15% Tier C
            roll = rng.random()
            field = image_to_field.get(feat.file_name)

            if roll < 0.60 or field is None:
                tier = "A"
            elif roll < 0.85:
                tier = "B"
            else:
                tier = "C"

            conv = build_conversation(feat, rng, tier=tier, field=field)

            record = {
                "id": generate_id(split, idx, feat.file_name, tier),
                "image": feat.file_name,
                "conversations": conv,
                "disease": feat.disease,
                "severity": feat.severity,
                "severity_details": {
                    "instance_count": feat.lesion_count,
                    "area_percent": feat.total_lesion_area_pct,
                    "severity": feat.severity,
                },
                "tier": tier,
                "split": split,
            }

            # Add field metadata for Tier B/C
            if tier in ("B", "C") and field is not None:
                record["field_context"] = {
                    "field_id": field.field_id,
                    "field_incidence_pct": field.incidence_pct,
                    "field_severity_index": field.avg_severity_index,
                    "field_severity_tier": field.field_severity_tier,
                    "field_area_ha": field.field_area_ha,
                    "estimated_infected_area_ha": field.estimated_infected_area_ha,
                    "total_samples": field.total_samples,
                }

            records.append(record)
            idx += 1

    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate VQA v3 for FastVLM finetuning (with field severity)")
    ap.add_argument("--dataset_root", type=str, default="ds",
                     help="Root directory containing train/valid/test splits with COCO annotations")
    ap.add_argument("--out_dir", type=str, default="vqa_data_v3",
                     help="Output directory for VQA JSONL files")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds_dir = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_records = 0
    all_questions = []
    all_answers = []

    for i, split_name in enumerate(["train", "valid", "test"]):
        rng = random.Random(args.seed + i * 7919)
        records = process_split(split_name, ds_dir, rng)

        out_path = out_dir / f"{split_name}_vqa.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        n_qs = sum(1 for r in records for t in r["conversations"] if t["from"] == "human")
        n_as = sum(1 for r in records for t in r["conversations"] if t["from"] == "gpt")

        for r in records:
            for t in r["conversations"]:
                if t["from"] == "human":
                    all_questions.append(t["value"].replace("<image>\n", ""))
                else:
                    all_answers.append(t["value"])

        # Tier distribution
        tier_counts = defaultdict(int)
        for r in records:
            tier_counts[r.get("tier", "A")] += 1

        # Field severity tier distribution
        field_tier_counts = defaultdict(int)
        for r in records:
            fc = r.get("field_context", {})
            if fc:
                field_tier_counts[fc.get("field_severity_tier", "unknown")] += 1

        print(f"  {split_name}: {len(records)} conversations, {n_qs} questions, {n_as} answers -> {out_path}")
        print(f"    Tier distribution: {dict(tier_counts)}")
        if field_tier_counts:
            print(f"    Field severity tiers: {dict(field_tier_counts)}")
        total_records += len(records)

    # Summary statistics
    unique_q = len(set(all_questions))
    unique_a = len(set(all_answers))
    total_q = len(all_questions)
    total_a = len(all_answers)

    print(f"\n--- SUMMARY ---")
    print(f"Total conversations: {total_records}")
    print(f"Total questions: {total_q}, Unique: {unique_q} ({100*unique_q/max(total_q,1):.1f}%)")
    print(f"Total answers:   {total_a}, Unique: {unique_a} ({100*unique_a/max(total_a,1):.1f}%)")

    # Turn distribution
    turn_counts = defaultdict(int)
    for rec_path in [out_dir / f"{s}_vqa.jsonl" for s in ["train", "valid", "test"]]:
        if rec_path.exists():
            with open(rec_path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    n = len([t for t in r["conversations"] if t["from"] == "human"])
                    turn_counts[n] += 1
    print(f"Turn distribution: {dict(sorted(turn_counts.items()))}")

    # Severity distribution (from annotations, NOT balanced)
    severity_counts = defaultdict(lambda: defaultdict(int))
    for rec_path in [out_dir / f"{s}_vqa.jsonl" for s in ["train", "valid", "test"]]:
        if rec_path.exists():
            with open(rec_path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    severity_counts[r["disease"]][r["severity"]] += 1
    print(f"\nDisease x Severity:")
    for disease in ["blast", "blight", "brownspot", "healthy"]:
        row = severity_counts.get(disease, {})
        print(f"  {disease}: {dict(row)}")

    # <image> token check
    first_turns = []
    for rec_path in [out_dir / f"{s}_vqa.jsonl" for s in ["train", "valid", "test"]]:
        if rec_path.exists():
            with open(rec_path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r["conversations"]:
                        first_turns.append(r["conversations"][0]["value"])

    token_count = sum(1 for t in first_turns if t.startswith("<image>\n"))
    print(f"\n<image> token in first turn: {token_count}/{len(first_turns)} ({100*token_count/max(len(first_turns),1):.1f}%)")

    # Field context check
    field_ctx_count = sum(1 for t in first_turns if "[Field Context:" in t)
    print(f"Field context in first turn: {field_ctx_count}/{len(first_turns)} ({100*field_ctx_count/max(len(first_turns),1):.1f}%)")

    # Filler check
    filler_count = sum(
        1 for a in all_answers
        if re.match(r"^(Basically|Right|So|Look|Here is the thing|In simple terms|One thing to know|From experience|Bottom line|Honestly|The fact is|The key point is|What matters here is|Let me say this|As a rule|Worth knowing|Practically speaking|In practice|To be clear|The main idea is|In field terms|From what I see|What I can say is|To put it plainly|What you need to know is|Short answer),?\s", a)
    )
    print(f"Answers with filler openers: {filler_count}/{total_a} ({100*filler_count/max(total_a,1):.1f}%)")

    print("\nDone.")


if __name__ == "__main__":
    main()