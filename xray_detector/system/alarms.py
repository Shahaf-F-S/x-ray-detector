"""What a passage's inspection concludes: alarms and referrals (combinable flags).

Alarms send the vehicle to secondary inspection; they come from the 3-D detector and from the occupancy fusion of
its persons with the stop cameras. Referrals ask the officer for an action the system cannot take (read the
plate, when the lane runs a plate reader).

Flag values are stored in the inspection database: never renumber or reuse them (8 and 16 were rule-based
alarms; 64 and 256 were referrals of the model-based checks, removed with the model prior).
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
    """The scan shows a person in the cabin whom the stop cameras should see but do not."""
    UNREAD_PLATE = 128
    """Referral: the plate reader could not read the license plate (operator entry needed)."""


SECURITY_ALARMS: Final = (
    AlarmReason.THREAT | AlarmReason.HIDDEN_PERSON | AlarmReason.HEAVY_METAL | AlarmReason.OCCUPANCY
)
"""Reasons that send the vehicle to secondary inspection."""
REFERRALS: Final = AlarmReason.UNREAD_PLATE
"""Reasons that ask the officer to act, without a security alarm."""
