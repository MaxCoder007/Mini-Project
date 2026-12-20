"""
Temporal Stabilization Engine for PPE Safety Decisions.

Addresses frame-level instability caused by occlusions and transient detections
using three coordinated layers:
1. IoU-based multi-object tracking for workers (`Person`) and fallback PPE boxes
   so brief occlusions preserve subject identity.
2. Sliding-window temporal confirmation (`min_confirmations` of `window_size`
   observations) per `(track_key, negative_class)` to reject isolated 1-2 frame flickers.
3. Per-track, per-class cooldown gating (`cooldown_frames`) so persistent
   violations emit clean, non-repetitive alerts while keeping tracks active.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Iterable, List, Optional, Set, Tuple


def _compute_iou(box_a: Iterable[float], box_b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _containment_ratio(inner_box: Iterable[float], outer_box: Iterable[float]) -> float:
    """Fraction of `inner_box` area overlapping `outer_box`."""
    ax1, ay1, ax2, ay2 = inner_box
    bx1, by1, bx2, by2 = outer_box
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_inner = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    return inter / area_inner if area_inner > 0.0 else 0.0


def _center_inside(inner_box: Iterable[float], outer_box: Iterable[float]) -> bool:
    ax1, ay1, ax2, ay2 = inner_box
    bx1, by1, bx2, by2 = outer_box
    cx = (ax1 + ax2) * 0.5
    cy = (ay1 + ay2) * 0.5
    return bx1 <= cx <= bx2 and by1 <= cy <= by2


def _spatial_similarity(box_a: Iterable[float], box_b: Iterable[float]) -> float:
    """Normalized closeness score (0..1) combining IoU and center-distance stability."""
    iou = _compute_iou(box_a, box_b)
    if iou >= 0.25:
        return iou
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    size_ratio = min(area_a, area_b) / max(area_a, area_b)
    if size_ratio < 0.40:
        return iou
    acx, acy = (ax1 + ax2) * 0.5, (ay1 + ay2) * 0.5
    bcx, bcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
    dist = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5
    diag = (((ax2 - ax1) ** 2 + (ay2 - ay1) ** 2) ** 0.5 + ((bx2 - bx1) ** 2 + (by2 - by1) ** 2) ** 0.5) * 0.5
    norm_dist = dist / max(1.0, diag)
    if norm_dist <= 0.45:
        return max(iou, 0.22 * (1.0 - norm_dist))
    return iou


@dataclass
class TrackState:
    track_id: int
    bbox: List[float]
    label: str
    missed_steps: int = 0


class PPETemporalManager:
    """
    Stateful per-stream PPE tracker, sliding-window temporal confirmer,
    and per-(track, violation_class) cooldown controller.
    """

    def __init__(
        self,
        window_size: int = 5,
        min_confirmations: int = 3,
        cooldown_frames: int = 120,
        iou_threshold: float = 0.20,
        max_lost_steps: int = 10,
    ):
        if min_confirmations > window_size:
            raise ValueError(
                f"min_confirmations ({min_confirmations}) cannot exceed window_size ({window_size})"
            )
        self.window_size = max(1, int(window_size))
        self.min_confirmations = max(1, int(min_confirmations))
        self.cooldown_frames = max(0, int(cooldown_frames))
        self.iou_threshold = float(iou_threshold)
        self.max_lost_steps = max(1, int(max_lost_steps))

        self._next_track_id = 1
        self._person_tracks: Dict[int, TrackState] = {}
        self._fallback_tracks: Dict[int, TrackState] = {}
        self._windows: Dict[Tuple[int, str], Deque[int]] = {}
        self._occluded_steps: Dict[Tuple[int, str], int] = {}
        self._last_alert_frame: Dict[Tuple[int, str], int] = {}
        self._spatial_cooldowns: List[Tuple[List[float], str, int]] = []
        self._step_counter = 0

        # Cumulative metrics for reporting & evaluation
        self.confirmed_event_count = 0
        self.suppressed_transient_count = 0
        self.suppressed_cooldown_count = 0

    def reset(self) -> None:
        self._next_track_id = 1
        self._person_tracks.clear()
        self._fallback_tracks.clear()
        self._windows.clear()
        self._occluded_steps.clear()
        self._last_alert_frame.clear()
        self._spatial_cooldowns.clear()
        self._step_counter = 0
        self.confirmed_event_count = 0
        self.suppressed_transient_count = 0
        self.suppressed_cooldown_count = 0

    def _match_tracks(
        self,
        detections: List[Dict[str, Any]],
        track_pool: Dict[int, TrackState],
        match_label: Optional[str] = None,
    ) -> Tuple[Dict[int, int], Set[int]]:
        """Greedy IoU matching between detections and an existing track pool."""
        for tr in track_pool.values():
            tr.missed_steps += 1

        candidates: List[Tuple[float, int, int]] = []
        for idx, det in enumerate(detections):
            for tid, tr in track_pool.items():
                if match_label is not None and tr.label != match_label:
                    continue
                iou = _spatial_similarity(det["bbox"], tr.bbox)
                if iou >= self.iou_threshold:
                    candidates.append((iou, idx, tid))

        candidates.sort(key=lambda item: item[0], reverse=True)
        used_det: Set[int] = set()
        used_tr: Set[int] = set()
        assigned: Dict[int, int] = {}

        for _, idx, tid in candidates:
            if idx in used_det or tid in used_tr:
                continue
            used_det.add(idx)
            used_tr.add(tid)
            assigned[idx] = tid
            track_pool[tid].bbox = list(detections[idx]["bbox"])
            track_pool[tid].missed_steps = 0

        for idx, det in enumerate(detections):
            if idx not in assigned:
                tid = self._next_track_id
                self._next_track_id += 1
                lbl = match_label if match_label is not None else str(det["class_name"])
                track_pool[tid] = TrackState(track_id=tid, bbox=list(det["bbox"]), label=lbl, missed_steps=0)
                assigned[idx] = tid
                used_tr.add(tid)

        expired = [tid for tid, tr in track_pool.items() if tr.missed_steps > self.max_lost_steps]
        for tid in expired:
            del track_pool[tid]

        return assigned, used_tr

    def _find_host_person(self, det_bbox: List[float], active_person_ids: Set[int]) -> Optional[int]:
        """Anchor a PPE detection box to a visible (or recently occluded) `Person` track."""
        best_tid: Optional[int] = None
        best_score = 0.0
        for tid in active_person_ids:
            tr = self._person_tracks.get(tid)
            if not tr:
                continue
            inside = _center_inside(det_bbox, tr.bbox)
            contain = _containment_ratio(det_bbox, tr.bbox)
            iou = _compute_iou(det_bbox, tr.bbox)
            if inside or contain >= 0.35 or iou >= 0.15:
                score = (1.0 if inside else 0.0) + contain + iou
                if score > best_score:
                    best_score = score
                    best_tid = tid
        if best_tid is not None:
            return best_tid
        # Check recently occluded person tracks so brief Person bbox dropouts keep the same worker track_id
        for tid, tr in self._person_tracks.items():
            if tid in active_person_ids or tr.missed_steps > self.max_lost_steps:
                continue
            inside = _center_inside(det_bbox, tr.bbox)
            contain = _containment_ratio(det_bbox, tr.bbox)
            iou = _compute_iou(det_bbox, tr.bbox)
            if inside or contain >= 0.35 or iou >= 0.15:
                score = (1.0 if inside else 0.0) + contain + iou
                if score > best_score:
                    best_score = score
                    best_tid = tid
        return best_tid

    def _is_in_spatial_cooldown(self, det_bbox: List[float], cls_low: str, frame_index: int) -> bool:
        """Catch same-spot repeats if a long occlusion reset a stationary worker's track ID."""
        self._spatial_cooldowns = [
            entry for entry in self._spatial_cooldowns if (frame_index - entry[2]) < self.cooldown_frames
        ]
        for zbox, zcls, _ in self._spatial_cooldowns:
            if zcls == cls_low and _spatial_similarity(det_bbox, zbox) >= 0.20:
                return True
        return False

    def update(
        self,
        raw_detections: List[Dict[str, Any]],
        negative_classes: Iterable[str],
        frame_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Process one frame of raw PPE detections through tracking, sliding-window
        temporal confirmation, and per-(track, class) cooldown rules.

        Returns a summary dictionary plus enriched per-detection dictionaries.
        """
        self._step_counter += 1
        f_idx = self._step_counter if frame_index is None else int(frame_index)
        neg_set = {c.lower().strip() for c in negative_classes}

        person_indices = [i for i, d in enumerate(raw_detections) if str(d["class_name"]).lower().strip() == "person"]
        person_dets = [raw_detections[i] for i in person_indices]
        person_assigned, active_person_ids = self._match_tracks(person_dets, self._person_tracks, match_label="person")

        person_det_to_tid = {person_indices[local_i]: tid for local_i, tid in person_assigned.items()}

        # Negative PPE items not enclosed inside a visible Person fall back to box tracking
        unhosted_neg_indices: List[int] = []
        det_track_ids: Dict[int, int] = dict(person_det_to_tid)
        for i, d in enumerate(raw_detections):
            if i in det_track_ids:
                continue
            host_tid = self._find_host_person(d["bbox"], active_person_ids)
            if host_tid is not None:
                det_track_ids[i] = host_tid
            elif str(d["class_name"]).lower().strip() in neg_set:
                unhosted_neg_indices.append(i)

        if unhosted_neg_indices:
            unhosted_dets = [raw_detections[i] for i in unhosted_neg_indices]
            fb_assigned, active_fb_ids = self._match_tracks(unhosted_dets, self._fallback_tracks)
            for local_i, tid in fb_assigned.items():
                det_track_ids[unhosted_neg_indices[local_i]] = tid
        else:
            # Still age fallback tracks gracefully during absences/occlusions
            _, active_fb_ids = self._match_tracks([], self._fallback_tracks)

        active_track_ids = active_person_ids | active_fb_ids

        # Identify which (track_id, class_name_lower) negative pairs were spotted on this frame
        present_neg_pairs: Dict[Tuple[int, str], str] = {}
        for i, d in enumerate(raw_detections):
            cls_name = str(d["class_name"])
            cls_low = cls_name.lower().strip()
            if cls_low in neg_set and i in det_track_ids:
                present_neg_pairs[(det_track_ids[i], cls_low)] = cls_name

        # Advance sliding windows cleanly:
        # - Present pair -> append 1
        # - Track visible without violation -> append 0 (decays flicker)
        # - Track completely occluded -> hold window without zeroing until max_lost_steps
        for pair in present_neg_pairs:
            win = self._windows.setdefault(pair, deque(maxlen=self.window_size))
            win.append(1)
            self._occluded_steps[pair] = 0

        existing_pairs = list(self._windows.keys())
        stale_pairs: List[Tuple[int, str]] = []
        for pair in existing_pairs:
            if pair in present_neg_pairs:
                continue
            tid, _ = pair
            if tid in active_track_ids:
                self._windows[pair].append(0)
                self._occluded_steps[pair] = 0
                if sum(self._windows[pair]) == 0 and len(self._windows[pair]) >= self.window_size:
                    stale_pairs.append(pair)
            else:
                missed = self._occluded_steps.get(pair, 0) + 1
                self._occluded_steps[pair] = missed
                if missed > self.max_lost_steps:
                    stale_pairs.append(pair)

        for pair in stale_pairs:
            self._windows.pop(pair, None)
            self._occluded_steps.pop(pair, None)

        # Evaluate per-detection temporal confirmation and per-(track, class) cooldown
        enriched: List[Dict[str, Any]] = []
        confirmed_hits: List[Dict[str, Any]] = []
        alert_hits: List[Dict[str, Any]] = []
        transient_hits: List[Dict[str, Any]] = []
        alerted_pairs_this_frame: Set[Tuple[int, str]] = set()
        # Check cooldown status per pair before mutating _last_alert_frame for duplicate boxes of same pair
        pair_alert_eligible: Dict[Tuple[int, str], bool] = {}

        for pair in present_neg_pairs:
            win = self._windows[pair]
            hits = sum(win)
            is_conf = hits >= self.min_confirmations
            last_f = self._last_alert_frame.get(pair)
            in_cd = last_f is not None and (f_idx - last_f) < self.cooldown_frames
            pair_alert_eligible[pair] = bool(is_conf and not in_cd)

        for i, d in enumerate(raw_detections):
            item = dict(d)
            tid = det_track_ids.get(i)
            item["track_id"] = tid
            cls_low = str(d["class_name"]).lower().strip()
            raw_is_neg = cls_low in neg_set

            if raw_is_neg and tid is not None:
                pair = (tid, cls_low)
                win = self._windows.get(pair, deque([1], maxlen=self.window_size))
                hits = sum(win)
                is_conf = hits >= self.min_confirmations
                last_f = self._last_alert_frame.get(pair)
                in_track_cd = last_f is not None and (f_idx - last_f) < self.cooldown_frames
                # Also check spatial cooldown against stationary worker zones when track is new
                anchor_box = self._person_tracks[tid].bbox if tid in self._person_tracks else item["bbox"]
                in_spatial_cd = is_conf and not in_track_cd and self._is_in_spatial_cooldown(anchor_box, cls_low, f_idx)
                in_cd = bool(in_track_cd or in_spatial_cd)
                should_alert = pair_alert_eligible.get(pair, False) and not in_cd and pair not in alerted_pairs_this_frame

                item["confirm_count"] = hits
                item["confirm_window"] = self.window_size
                item["min_confirmations"] = self.min_confirmations
                item["confirmed"] = is_conf
                item["in_cooldown"] = bool(is_conf and in_cd)
                item["should_alert"] = should_alert
                item["is_negative"] = is_conf

                if is_conf:
                    confirmed_hits.append(item)
                    if should_alert:
                        alert_hits.append(item)
                        alerted_pairs_this_frame.add(pair)
                        self._last_alert_frame[pair] = f_idx
                        self._spatial_cooldowns.append((list(anchor_box), cls_low, f_idx))
                        self.confirmed_event_count += 1
                    elif in_cd:
                        self.suppressed_cooldown_count += 1
                else:
                    transient_hits.append(item)
                    self.suppressed_transient_count += 1
            else:
                item["confirmed"] = False
                item["in_cooldown"] = False
                item["should_alert"] = False
                item["is_negative"] = False

            enriched.append(item)

        return {
            "frame_index": f_idx,
            "detections": enriched,
            "confirmed_hits": confirmed_hits,
            "alert_hits": alert_hits,
            "transient_hits": transient_hits,
            "active_tracks": len(active_track_ids),
            "stats": {
                "confirmed_events": self.confirmed_event_count,
                "suppressed_transient": self.suppressed_transient_count,
                "suppressed_cooldown": self.suppressed_cooldown_count,
                "active_tracks": len(active_track_ids),
            },
        }
