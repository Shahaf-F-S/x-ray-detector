"""Procedural human phantoms with tissue-level material assignment.

Geometry follows ICRP-style reference anatomy at the resolution that matters for a mm-scale
portal: a soft-tissue trunk ellipsoid containing lungs, a rib-cage shell, spine and pelvis; a head
with skull and brain; limbs as soft-tissue cylinders around cortical long bones. Segment lengths are
fractions of stature (Drillis-Contini / Winter anthropometry), adapted per body:

- the torso (hip to vertex) is sized so the body's seated height matches its sitting-height ratio
  (ANSUR II: about 0.52 of stature for adults, more for young children), and the legs take the rest;
- shoulder and hip breadth differ between the sexes and between bodies, girth scales width and depth,
  and a belly factor deepens the trunk.

Body frame: origin at the mid-point between the hip joints, x forward (face direction), y left,
z up for an upright trunk. Poses are absolute segment angles; each arm and leg has its own.
"""

from dataclasses import dataclass, replace
from enum import Enum
from typing import Final

import numpy as np

from xray_detector.geometry import Pose, Solid, box, cylinder_between, ellipsoid, rotation_from_euler
from xray_detector.physics.materials import Material
from xray_detector.scene.assets.catalog import HUMAN_FAMILY, asset_id, variant_rng
from xray_detector.scene.labels import ObjectKind
from xray_detector.scene.objects import AssetTemplate

REFERENCE_STATURE = 1.75
"""Stature [m] at which the absolute reference dimensions below are given."""
REFERENCE_SITTING_RATIO: Final = 0.52
"""Sitting height / stature of the reference anthropometry (ANSUR II adult mean)."""
HIP_JOINT_ABOVE_SEAT: Final = 0.08
"""Hip-joint centre above the compressed seat surface for a reference adult [m] (scaled with stature)."""
CHILD_SHARE: Final = 0.18
"""Share of catalogue bodies that are children (4 to 12 years)."""
CHILD_STATURE_M: Final = (0.98, 1.55)
ADULT_STATURE_M: Final = (1.45, 2.03)
"""Clip range of adult statures."""


class HumanPose(Enum):
    SEATED = "seated"
    CURLED = "curled"
    """Foetal position lying on one side (trunks, cargo areas)."""
    LYING = "lying"
    """Supine, straight (false floors)."""
    CROUCHED = "crouched"
    """Kneeling, trunk folded over the thighs."""


class Sex(Enum):
    FEMALE = "female"
    MALE = "male"


@dataclass(frozen=True, slots=True)
class BodyShape:
    asset_id: str
    stature: float
    girth: float
    """Width/depth scale relative to an average adult (body-mass proxy)."""
    is_child: bool
    sex: Sex = Sex.MALE
    sitting_ratio: float = REFERENCE_SITTING_RATIO
    """Seated height (seat to vertex, upright) / stature: long torso and short legs, or the reverse."""
    shoulder_breadth: float = 1.0
    """Shoulder (biacromial) breadth relative to the reference."""
    hip_breadth: float = 1.0
    abdomen: float = 1.0
    """Trunk depth factor of the belly (1 = flat)."""


@dataclass(frozen=True, slots=True)
class Anthropometry:
    """Segment dimensions as fractions of stature (lengths) or of stature x girth (radii)."""

    trunk_depth: float = 0.068
    trunk_width: float = 0.097
    trunk_half_height: float = 0.170
    trunk_center_above_hip: float = 0.130
    shoulder_above_hip: float = 0.270
    shoulder_half_span: float = 0.105
    hip_half_span: float = 0.050
    neck_length: float = 0.050
    neck_radius: float = 0.030
    upper_arm: float = 0.186
    upper_arm_radius: float = 0.026
    forearm: float = 0.146
    forearm_radius: float = 0.021
    thigh: float = 0.245
    thigh_radius: float = 0.043
    shank: float = 0.246
    shank_radius: float = 0.029
    foot_length: float = 0.152
    foot_height: float = 0.039
    bone_radius: float = 0.0075
    spine_radius: float = 0.010
    head_semi_axes: tuple[float, float, float] = (0.100, 0.078, 0.115)
    """Absolute [m] at reference stature; scaled with sqrt(stature ratio) (children have larger heads)."""
    skull_thickness: float = 0.007


ANTHROPOMETRY = Anthropometry()


@dataclass(frozen=True, slots=True)
class ArmAngles:
    """One arm [rad]; segment angles are measured from straight down towards +x (forward)."""

    upper: float
    fore: float
    abduction: float = 0.0
    """Upper arm swung away from the body (sideways)."""
    inward: float = 0.0
    """Forearm turned towards the body's mid-plane (hands on the lap)."""


@dataclass(frozen=True, slots=True)
class LegAngles:
    thigh: float
    shank: float
    spread: float = 0.0
    """Lateral offset of the knee [m] (legs apart)."""
    foot: float | None = None
    """Sole angle above horizontal (toes up); None keeps the foot at right angles to the shank (relaxed)."""


@dataclass(frozen=True, slots=True)
class PoseAngles:
    """Absolute segment angles [rad] of one body."""

    trunk_pitch: float
    """Forward lean of the trunk from vertical (negative = reclined)."""
    left_arm: ArmAngles
    right_arm: ArmAngles
    left_leg: LegAngles
    right_leg: LegAngles
    trunk_roll: float = 0.0
    """Sideways lean of the trunk towards the body's left (+y)."""
    head_yaw: float = 0.0
    """Head turned to the left."""
    head_pitch: float = 0.0
    """Head bent forward (looking down)."""


@dataclass(frozen=True, slots=True)
class SeatFit:
    """Seat geometry an occupant adapts to."""

    hip_above_floor: float
    is_driver: bool
    backrest_rad: float = np.deg2rad(22.0)
    """Backrest angle from vertical: the trunk leans against it."""
    outboard_side: float = 0.0
    """+1 when the door (armrest) is on the body's left, -1 on its right, 0 for a middle seat."""
    crowded: bool = False
    """Three abreast: arms are kept in (lap or phone), not on an armrest."""


class ArmRest(Enum):
    """Where a seated occupant's hand is."""

    WHEEL = "wheel"
    LAP = "lap"
    ARMREST = "armrest"
    PHONE = "phone"


SEATED_ARMS: Final = {
    ArmRest.WHEEL: ArmAngles(
        upper=np.deg2rad(35.0), fore=np.deg2rad(95.0), abduction=np.deg2rad(6.0), inward=np.deg2rad(6.0)
    ),
    ArmRest.LAP: ArmAngles(upper=np.deg2rad(12.0), fore=np.deg2rad(70.0), inward=np.deg2rad(18.0)),
    ArmRest.ARMREST: ArmAngles(upper=np.deg2rad(6.0), fore=np.deg2rad(82.0), abduction=np.deg2rad(12.0)),
    ArmRest.PHONE: ArmAngles(upper=np.deg2rad(22.0), fore=np.deg2rad(125.0), inward=np.deg2rad(22.0)),
}
"""Typical arm postures of a seated occupant (each drawn with a few degrees of natural variation)."""
PASSENGER_HAND_WEIGHTS: Final = {ArmRest.LAP: 0.55, ArmRest.ARMREST: 0.25, ArmRest.PHONE: 0.20}
DRIVER_BOTH_HANDS_ON_WHEEL: Final = 0.6


def sample_body_shape(variant: int) -> BodyShape:
    """Deterministic catalogue body `variant`: children and adults of both sexes and varied build."""
    rng = variant_rng(HUMAN_FAMILY, variant)
    sex = Sex.FEMALE if rng.random() < 0.5 else Sex.MALE
    female = sex == Sex.FEMALE

    if rng.random() < CHILD_SHARE:
        stature = float(rng.uniform(*CHILD_STATURE_M))
        youth = (CHILD_STATURE_M[1] - stature) / (CHILD_STATURE_M[1] - CHILD_STATURE_M[0])
        return BodyShape(
            asset_id=asset_id(HUMAN_FAMILY, variant),
            stature=stature,
            girth=float(rng.uniform(0.85, 1.05)),
            is_child=True,
            sex=sex,
            sitting_ratio=float(0.525 + 0.045 * youth + rng.normal(0.0, 0.008)),
            shoulder_breadth=float(rng.normal(1.0, 0.03)),
            hip_breadth=float(rng.normal(1.0, 0.03)),
            abdomen=float(np.clip(rng.normal(1.05, 0.06), 0.95, 1.25)),
        )

    stature = rng.normal(1.63, 0.065) if female else rng.normal(1.76, 0.07)
    girth = float(np.clip(rng.normal(1.0, 0.12), 0.80, 1.40))
    return BodyShape(
        asset_id=asset_id(HUMAN_FAMILY, variant),
        stature=float(np.clip(stature, *ADULT_STATURE_M)),
        girth=girth,
        is_child=False,
        sex=sex,
        sitting_ratio=float(np.clip(rng.normal(0.527 if female else 0.520, 0.012), 0.49, 0.56)),
        shoulder_breadth=float(np.clip(rng.normal(0.95 if female else 1.04, 0.04), 0.85, 1.18)),
        hip_breadth=float(np.clip(rng.normal(1.07 if female else 0.97, 0.05), 0.85, 1.22)),
        abdomen=float(np.clip(1.0 + 1.6 * max(girth - 0.95, 0.0) + rng.normal(0.0, 0.08), 0.9, 1.9)),
    )


def _jitter(rng: np.random.Generator, degrees: float) -> float:
    return float(np.deg2rad(rng.normal(0.0, degrees)))


def _varied_arm(base: ArmAngles, rng: np.random.Generator, degrees: float) -> ArmAngles:
    return ArmAngles(
        upper=base.upper + _jitter(rng, degrees),
        fore=base.fore + _jitter(rng, degrees),
        abduction=max(base.abduction + _jitter(rng, degrees / 2), 0.0),
        inward=base.inward + _jitter(rng, degrees / 2),
    )


def _seated_arms(seat: SeatFit | None, rng: np.random.Generator) -> tuple[ArmAngles, ArmAngles]:
    """(left, right) arm of a seated occupant: hands on the wheel, the lap, the door armrest or a phone."""
    postures = list(PASSENGER_HAND_WEIGHTS)
    weights = np.array([PASSENGER_HAND_WEIGHTS[p] for p in postures])
    hands = [postures[i] for i in rng.choice(len(postures), size=2, p=weights / weights.sum())]

    for index, side in enumerate((1.0, -1.0)):
        outboard = seat is not None and seat.outboard_side == side

        if hands[index] == ArmRest.ARMREST and (not outboard or seat.crowded):
            hands[index] = ArmRest.LAP

    if seat is not None and seat.is_driver:
        hands = [ArmRest.WHEEL, ArmRest.WHEEL]

        if rng.random() > DRIVER_BOTH_HANDS_ON_WHEEL:
            hands[int(rng.integers(2))] = ArmRest.LAP if rng.random() < 0.5 else ArmRest.ARMREST

    return _varied_arm(SEATED_ARMS[hands[0]], rng=rng, degrees=6.0), _varied_arm(
        SEATED_ARMS[hands[1]], rng=rng, degrees=6.0
    )


def _seated_leg(seat: SeatFit | None, shape: BodyShape | None, rng: np.random.Generator) -> LegAngles:
    thigh = np.deg2rad(95.0) + _jitter(rng, 3.5)
    return LegAngles(
        thigh=thigh,
        shank=_seated_shank_angle(thigh, seat=seat, shape=shape),
        spread=float(rng.uniform(0.0, 0.06)),
        foot=abs(_jitter(rng, 4.0)) if seat is not None else None,  # Soles flat on the footwell floor.
    )


def _varied_leg(base: LegAngles, rng: np.random.Generator, degrees: float) -> LegAngles:
    return replace(base, thigh=base.thigh + _jitter(rng, degrees), shank=base.shank + _jitter(rng, degrees))


def _symmetric(arm: ArmAngles, leg: LegAngles, rng: np.random.Generator, degrees: float) -> dict:
    """Left and right limbs around a pose's typical angles, each with its own variation."""
    return {
        "left_arm": _varied_arm(arm, rng=rng, degrees=degrees),
        "right_arm": _varied_arm(arm, rng=rng, degrees=degrees),
        "left_leg": _varied_leg(leg, rng=rng, degrees=degrees),
        "right_leg": _varied_leg(leg, rng=rng, degrees=degrees),
    }


def sample_pose_angles(
    pose: HumanPose, rng: np.random.Generator, seat: SeatFit | None = None, shape: BodyShape | None = None
) -> PoseAngles:
    """Joint angles for `pose` with natural variation; seated bodies lean on the backrest and keep their feet on
    the floor when they can."""
    deg = np.deg2rad

    match pose:
        case HumanPose.SEATED:
            backrest = seat.backrest_rad if seat is not None else deg(22.0)
            left_arm, right_arm = _seated_arms(seat, rng=rng)
            return PoseAngles(
                trunk_pitch=-backrest + _jitter(rng, 2.5),
                left_arm=left_arm,
                right_arm=right_arm,
                left_leg=_seated_leg(seat, shape=shape, rng=rng),
                right_leg=_seated_leg(seat, shape=shape, rng=rng),
                trunk_roll=_jitter(rng, 3.0),
                head_yaw=_jitter(rng, 15.0),
                head_pitch=deg(4.0) + _jitter(rng, 7.0),
            )
        case HumanPose.CURLED:
            limbs = _symmetric(
                ArmAngles(upper=deg(70.0), fore=deg(140.0)), leg=LegAngles(deg(110.0), deg(-20.0)), rng=rng, degrees=8.0
            )
            return PoseAngles(
                trunk_pitch=deg(35.0) + _jitter(rng, 8.0), head_pitch=deg(20.0) + _jitter(rng, 10.0), **limbs
            )
        case HumanPose.LYING:
            limbs = _symmetric(ArmAngles(upper=0.0, fore=deg(10.0)), leg=LegAngles(0.0, 0.0), rng=rng, degrees=5.0)
            return PoseAngles(trunk_pitch=_jitter(rng, 3.0), head_yaw=_jitter(rng, 20.0), **limbs)
        case HumanPose.CROUCHED:
            limbs = _symmetric(
                ArmAngles(upper=deg(40.0), fore=deg(80.0)), leg=LegAngles(deg(60.0), deg(-95.0)), rng=rng, degrees=6.0
            )
            return PoseAngles(
                trunk_pitch=deg(60.0) + _jitter(rng, 6.0), head_pitch=deg(15.0) + _jitter(rng, 8.0), **limbs
            )


def leg_scale(shape: BodyShape) -> float:
    """Leg length relative to the reference proportions (legs take what the torso leaves)."""
    return (1.0 - shape.sitting_ratio) / (1.0 - REFERENCE_SITTING_RATIO)


def _seated_shank_angle(thigh: float, seat: SeatFit | None, shape: BodyShape | None) -> float:
    if seat is None or shape is None:
        return np.deg2rad(10.0)

    a, legs = ANTHROPOMETRY, leg_scale(shape)
    knee_rise = -np.cos(thigh) * a.thigh * shape.stature * legs
    drop = seat.hip_above_floor + knee_rise - a.foot_height * shape.stature
    shank_length = a.shank * shape.stature * legs
    return float(np.arccos(np.clip(drop / shank_length, 0.2, 1.0)))


def seated_height(shape: BodyShape) -> float:
    """Seat-to-vertex height of the upright body [m] (its sitting height)."""
    return shape.sitting_ratio * shape.stature


_POSE_ORIENTATION = {
    HumanPose.SEATED: Pose(),
    HumanPose.CROUCHED: Pose(),
    HumanPose.CURLED: Pose.from_euler(roll=np.pi / 2),
    HumanPose.LYING: Pose.from_euler(pitch=np.pi / 2),
}


def build_human(
    shape: BodyShape, angles: PoseAngles, pose: HumanPose, rng: np.random.Generator, carry_items: bool = True
) -> AssetTemplate:
    """Assemble the phantom in the body frame, then apply the pose's global orientation."""
    builder = _HumanBuilder(shape, angles)
    solids = builder.build()

    if carry_items and not shape.is_child:
        solids += builder.carried_items(rng)

    orientation = _POSE_ORIENTATION[pose]
    return AssetTemplate(
        kind=ObjectKind.HUMAN, asset_id=shape.asset_id, solids=tuple(s.transformed(orientation) for s in solids)
    )


def _down_direction(angle: float) -> np.ndarray:
    """Unit vector at `angle` from straight down, rotated towards +x."""
    return np.array([np.sin(angle), 0.0, -np.cos(angle)])


def _swung(direction: np.ndarray, angle: float) -> np.ndarray:
    """`direction` turned about the x axis by `angle` (positive towards +y)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([direction[0], c * direction[1] - s * direction[2], s * direction[1] + c * direction[2]])


def _ellipsoid_exit(
    center: np.ndarray, semi_axes: np.ndarray, rotation: np.ndarray, origin: np.ndarray, direction: np.ndarray
) -> float:
    """Distance along `direction` from an interior point `origin` to the ellipsoid surface."""
    o = (origin - center) @ rotation / semi_axes
    d = direction @ rotation / semi_axes
    a, b, c = d @ d, o @ d, o @ o - 1.0
    return float((-b + np.sqrt(max(b * b - a * c, 0.0))) / a)


class _HumanBuilder:
    def __init__(self, shape: BodyShape, angles: PoseAngles) -> None:
        self.shape, self.angles, self.a = shape, angles, ANTHROPOMETRY
        self.h, self.g = shape.stature, shape.girth
        self.legs = leg_scale(shape)
        self.head_semi = np.array(self.a.head_semi_axes) * np.sqrt(self.h / REFERENCE_STATURE)
        self.torso = self._torso_scale()
        self.trunk_rotation = rotation_from_euler(pitch=angles.trunk_pitch, roll=-angles.trunk_roll)
        self.trunk_axis = self.trunk_rotation[:, 2]
        breadth = 0.5 * (shape.shoulder_breadth + shape.hip_breadth)
        self.trunk_semi = np.array(
            [
                self.a.trunk_depth * self.h * self.g * shape.abdomen,
                self.a.trunk_width * self.h * self.g * breadth,
                self.a.trunk_half_height * self.h * self.torso,
            ]
        )
        self.trunk_center = self.trunk_axis * self.a.trunk_center_above_hip * self.h * self.torso

    def _torso_scale(self) -> float:
        """Scale of the hip-to-neck lengths that puts the upright vertex at the body's seated height."""
        a = self.a
        hip_above_seat = HIP_JOINT_ABOVE_SEAT * self.h / REFERENCE_STATURE
        above_hip = seated_height(self.shape) - hip_above_seat
        torso_lengths = (a.trunk_center_above_hip + a.trunk_half_height + a.neck_length) * self.h
        return (above_hip + 0.01 - 1.9 * self.head_semi[2]) / torso_lengths

    def build(self) -> list[Solid]:
        return self._trunk() + self._head_and_neck() + self._arms() + self._legs()

    # ------------------------------------------------------------------ trunk
    def _trunk(self) -> list[Solid]:
        r, c, s = self.trunk_rotation, self.trunk_center, self.trunk_semi
        local = lambda v: c + r @ np.asarray(v)  # noqa: E731
        ribs = np.array([0.82 * s[0] / self.shape.abdomen**0.5, 0.82 * s[1], 0.42 * s[2]])
        ribs_center = local((0.0, 0.0, 0.30 * s[2]))
        rib_wall = 0.012 * self.h / REFERENCE_STATURE
        tissue, spongy = Material.SOFT_TISSUE, Material.SPONGY_BONE
        solids = [
            ellipsoid(c, s, tissue, r),
            ellipsoid(ribs_center, ribs, spongy, r, displaced=tissue),
            ellipsoid(ribs_center, ribs - rib_wall, tissue, r, displaced=spongy),
            ellipsoid(
                local((0.0, 0.40 * s[1], 0.32 * s[2])),
                (0.55 * ribs[0], 0.30 * s[1], 0.28 * s[2]),
                Material.LUNG,
                r,
                displaced=tissue,
            ),
            ellipsoid(
                local((0.0, -0.40 * s[1], 0.32 * s[2])),
                (0.55 * ribs[0], 0.30 * s[1], 0.28 * s[2]),
                Material.LUNG,
                r,
                displaced=tissue,
            ),
            ellipsoid(
                local((0.0, 0.0, -0.60 * s[2])),
                (
                    0.5 * ribs[0],
                    0.6 * s[1] * self.shape.hip_breadth / max(self.shape.shoulder_breadth, 0.5),
                    0.15 * s[2],
                ),
                spongy,
                r,
                displaced=tissue,
            ),
        ]
        spine_x = -0.5 * ribs[0]
        solids.append(
            cylinder_between(
                local((spine_x, 0.0, -0.60 * s[2])),
                local((spine_x, 0.0, 0.62 * s[2])),
                self.a.spine_radius * self.h,
                spongy,
                displaced=tissue,
            )
        )
        return solids

    # ------------------------------------------------------------------ head
    def _head_and_neck(self) -> list[Solid]:
        a = self.a
        top_exit = _ellipsoid_exit(
            self.trunk_center,
            semi_axes=self.trunk_semi,
            rotation=self.trunk_rotation,
            origin=self.trunk_center,
            direction=self.trunk_axis,
        )
        neck_start = self.trunk_center + self.trunk_axis * (top_exit - 0.01)
        neck_end = neck_start + self.trunk_axis * a.neck_length * self.h * self.torso
        neck_radius = a.neck_radius * self.h * self.g
        head_rotation = self.trunk_rotation @ rotation_from_euler(
            yaw=self.angles.head_yaw, pitch=self.angles.head_pitch
        )
        head_center = neck_end + head_rotation[:, 2] * 0.9 * self.head_semi[2]
        skull = self.head_semi - 0.004
        return [
            cylinder_between(neck_start, neck_end, neck_radius, Material.SOFT_TISSUE),
            cylinder_between(
                neck_start, neck_end, a.bone_radius * self.h * 1.3, Material.SPONGY_BONE, displaced=Material.SOFT_TISSUE
            ),
            ellipsoid(head_center, self.head_semi, Material.SOFT_TISSUE, head_rotation),
            ellipsoid(head_center, skull, Material.CORTICAL_BONE, head_rotation, displaced=Material.SOFT_TISSUE),
            ellipsoid(
                head_center,
                skull - a.skull_thickness,
                Material.SOFT_TISSUE,
                head_rotation,
                displaced=Material.CORTICAL_BONE,
            ),
        ]

    # ------------------------------------------------------------------ limbs
    def _limb(self, start: np.ndarray, direction: np.ndarray, length: float, radius: float) -> list[Solid]:
        end = start + direction * length
        bone_margin = 0.08 * length
        return [
            cylinder_between(start, end, radius, Material.SOFT_TISSUE),
            cylinder_between(
                start + direction * bone_margin,
                end - direction * bone_margin,
                self.a.bone_radius * self.h,
                Material.CORTICAL_BONE,
                displaced=Material.SOFT_TISSUE,
            ),
        ]

    def _arms(self) -> list[Solid]:
        a, h, g = self.a, self.h, self.g
        solids: list[Solid] = []

        for side, arm in ((1.0, self.angles.left_arm), (-1.0, self.angles.right_arm)):
            span = a.shoulder_half_span * h * self.shape.shoulder_breadth
            shoulder = self.trunk_rotation @ np.array([0.0, side * span, a.shoulder_above_hip * h * self.torso])
            outward = self.trunk_semi[1] + a.upper_arm_radius * h * g + 0.005
            shoulder += self.trunk_rotation[:, 1] * side * max(0.0, outward - span)
            upper_dir = _swung(_down_direction(arm.upper), side * arm.abduction)
            upper_len, fore_len = a.upper_arm * h, a.forearm * h
            elbow = shoulder + upper_dir * upper_len
            fore_dir = _swung(_down_direction(arm.fore), -side * arm.inward)
            gap = a.forearm_radius * h * g
            solids += self._limb(
                shoulder, direction=upper_dir, length=upper_len - 0.5 * gap, radius=a.upper_arm_radius * h * g
            )
            solids += self._limb(
                elbow + fore_dir * 0.5 * gap,
                direction=fore_dir,
                length=fore_len - 0.5 * gap,
                radius=a.forearm_radius * h * g,
            )
            hand_center = elbow + fore_dir * (fore_len + 0.05 * h / REFERENCE_STATURE)
            solids.append(
                ellipsoid(hand_center, np.array([0.05, 0.022, 0.05]) * h / REFERENCE_STATURE, Material.SOFT_TISSUE)
            )

        return solids

    def _legs(self) -> list[Solid]:
        a, h, g = self.a, self.h, self.g
        solids: list[Solid] = []

        for side, leg in ((1.0, self.angles.left_leg), (-1.0, self.angles.right_leg)):
            hip = np.array([0.0, side * a.hip_half_span * h * self.shape.hip_breadth, 0.0])
            spread = np.array([0.0, side * leg.spread, 0.0])
            direction = _down_direction(leg.thigh) * a.thigh * h * self.legs + spread
            length = float(np.linalg.norm(direction))
            direction /= length
            start_offset = _ellipsoid_exit(
                self.trunk_center,
                semi_axes=self.trunk_semi,
                rotation=self.trunk_rotation,
                origin=hip,
                direction=direction,
            )
            start = hip + direction * (start_offset - 0.02)
            knee = hip + direction * length
            thigh_radius = a.thigh_radius * h * g * self.shape.hip_breadth**0.5
            solids += self._limb(
                start,
                direction=direction,
                length=float(np.linalg.norm(knee - start)) - 0.3 * thigh_radius,
                radius=thigh_radius,
            )
            shank_dir = _down_direction(leg.shank)
            shank_radius = a.shank_radius * h * g
            shank_length = a.shank * h * self.legs
            ankle = knee + shank_dir * shank_length
            solids += self._limb(
                knee + shank_dir * 0.3 * thigh_radius,
                direction=shank_dir,
                length=shank_length - 0.3 * thigh_radius - 0.01,
                radius=shank_radius,
            )
            solids.append(self._foot(ankle, shank_dir=shank_dir, leg=leg))

        return solids

    def _foot(self, ankle: np.ndarray, shank_dir: np.ndarray, leg: LegAngles) -> Solid:
        """A relaxed foot at right angles to the shank, or a sole resting at `leg.foot` with its heel under
        the ankle (the ankle is `foot_height` above the sole)."""
        a, h = self.a, self.h
        size = (a.foot_length * h, 0.055 * h, a.foot_height * h)

        if leg.foot is None:
            pitch = leg.shank
            forward = np.array([np.cos(pitch), 0.0, np.sin(pitch)])
            center = ankle + forward * 0.35 * a.foot_length * h - shank_dir * 0.01

        else:
            pitch = leg.foot
            forward = np.array([np.cos(pitch), 0.0, np.sin(pitch)])
            up = np.array([-np.sin(pitch), 0.0, np.cos(pitch)])
            center = ankle + forward * 0.35 * a.foot_length * h - up * 0.5 * a.foot_height * h

        return box(center, size, Material.SOFT_TISSUE, rotation_from_euler(pitch=-pitch))

    # ------------------------------------------------------------------ confusers
    def carried_items(self, rng: np.random.Generator) -> list[Solid]:
        """Phone, keys and belt buckle just outside the body surface (metal confusers)."""
        a, h, g = self.a, self.h, self.g
        items: list[Solid] = []
        thigh_radius = a.thigh_radius * h * g * self.shape.hip_breadth**0.5
        legs = {1.0: self.angles.left_leg, -1.0: self.angles.right_leg}
        mid_thigh = lambda side: (  # noqa: E731
            np.array([0.0, side * a.hip_half_span * h * self.shape.hip_breadth, 0.0])
            + _down_direction(legs[side].thigh) * 0.55 * a.thigh * h * self.legs
        )

        if rng.random() < 0.7:  # Phone in the left trouser pocket (lateral thigh surface).
            center = mid_thigh(1.0) + np.array([0.0, thigh_radius + 0.006, 0.0])
            rotation = rotation_from_euler(pitch=np.pi / 2 - legs[1.0].thigh)
            items += [box(center, (0.150, 0.008, 0.072), Material.ELECTRONICS, rotation)]

        if rng.random() < 0.6:  # Keys in the right pocket.
            center = mid_thigh(-1.0) - np.array([0.0, thigh_radius + 0.008, 0.0])
            items.append(box(center, (0.07, 0.012, 0.03), Material.STEEL))

        if rng.random() < 0.5:  # Belt buckle on the front of the trunk at hip height.
            z_local = -0.55
            front = self.trunk_semi[0] * np.sqrt(1.0 - z_local**2) + 0.004
            center = self.trunk_center + self.trunk_rotation @ np.array([front, 0.0, z_local * self.trunk_semi[2]])
            items.append(box(center, (0.006, 0.06, 0.045), Material.STEEL, self.trunk_rotation))

        return items
