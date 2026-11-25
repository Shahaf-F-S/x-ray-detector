"""What a passage's inspection concludes: alarms, referrals and evidence (combinable flags).

Alarms send the vehicle to secondary inspection; they come from learned detection and from counting, which
improve with data. Referrals ask the officer for an action the system cannot take (identify the vehicle, read
the plate, look where X-rays cannot). Evidence comes from the physics-based checks with hand-set thresholds: it
is shown with the detections to explain them, but raises no alarm by itself. On held-out passages with realistic
vehicle-to-reference variation those checks fall short of alarm-grade performance (README, held-out evaluation).

Flag values are stored in the inspection database: never renumber or reuse them (8 and 16 were the rule-based
FILLED_CAVITY and LEAD_COVER alarms, now `Evidence`).
"""

from enum import Flag
from typing import Final


class AlarmReason(Flag):
    NONE = 0
    THREAT = 1
    """The scan detector found a weapon or explosive."""
    HIDDEN_PERSON = 2
    """The scan detector found a concealed person."""
    HEAVY_METAL = 4
    """The scan detector found lead shielding."""
    OCCUPANCY = 32
    """The scan shows more persons than the cameras see, or persons where no visible occupant sits."""
    UNVERIFIED_MODEL = 64
    """Referral: no candidate vehicle model matches the scan, so the model-based inputs are missing."""
    UNREAD_PLATE = 128
    """Referral: the license plate could not be read (operator entry needed)."""
    NOT_INSPECTABLE = 256
    """Referral: the beam does not get through where the empty vehicle is transparent; what is behind cannot be
    cleared from the scan."""


SECURITY_ALARMS: Final = (
    AlarmReason.THREAT | AlarmReason.HIDDEN_PERSON | AlarmReason.HEAVY_METAL | AlarmReason.OCCUPANCY
)
"""Reasons that send the vehicle to secondary inspection."""
REFERRALS: Final = AlarmReason.UNVERIFIED_MODEL | AlarmReason.UNREAD_PLATE | AlarmReason.NOT_INSPECTABLE


class Evidence(Flag):
    """Physics-based observations shown with the detections; they raise no alarm by themselves."""

    NONE = 0
    FILLED_CAVITY = 1
    """A normally empty space of the vehicle model holds material."""
    LEAD_COVER = 2
    """A normally empty space holds lead-like or opaque material."""
    LEAD_LIKE = 4
    """A region with a lead dual-energy signature that the vehicle model does not explain."""
