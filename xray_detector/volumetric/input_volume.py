"""What the 3-D detector has to work with before anything is learned: the five encoded views lifted into its voxel
grid, with the network's own projection and sampling (`model.lift`).

Every voxel takes, from each view, the encoded input where it projects; the network samples its learned features
there instead. A view alone therefore fills the volume along its rays: a voxel holds what that view shows along the
whole ray through it. Where the top and the side transmission rays through a voxel are both dense, the dense matter
is there, or at a ghost crossing of two other objects' rays. Telling the two apart is the network's work, helped by
the backscatter views, which see what lies near the sides and the roof.

    volume = input_volume(sample)
    both = volume.layers[VolumeLayer.TRANSMISSION_BOTH]        # (nx, ny, nz), 0..1
"""

from dataclasses import dataclass
from enum import Enum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from xray_detector.data.sample import ScanSample
from xray_detector.detection.encoding import ENCODED_BACKSCATTER, ENCODED_HIGH_ENERGY, ENCODED_MATERIAL, EncodingSpec
from xray_detector.scanner.geometry import Modality
from xray_detector.scanner.portal import PortalSpec
from xray_detector.volumetric.dataset import VIEWS, VolumeDataset
from xray_detector.volumetric.geometry import VolumeSpec
from xray_detector.volumetric.model import lift


class VolumeLayer(Enum):
    """What a voxel of the input volume shows. A single view's layer has the view's name."""

    TRANSMISSION_BOTH = "transmission_both"
    """The smaller of the two transmission layers: high only where both views' rays through the voxel are dense."""
    TRANSMISSION_TOP = "transmission_top"
    """High-energy attenuation along the top view's ray through the voxel."""
    TRANSMISSION_SIDE = "transmission_side"
    """High-energy attenuation along the side view's ray through the voxel."""
    BACKSCATTER_ANY = "backscatter_any"
    """The largest of the three backscatter layers."""
    BACKSCATTER_LEFT = "backscatter_left"
    """Backscatter intensity of the left view's pencil beam through the voxel: what lies near the vehicle's left."""
    BACKSCATTER_RIGHT = "backscatter_right"
    BACKSCATTER_TOP = "backscatter_top"

    @property
    def is_transmission(self) -> bool:
        return self.value.startswith(Modality.TRANSMISSION.value)


VALUE_CHANNEL: Final = {Modality.TRANSMISSION: ENCODED_HIGH_ENERGY, Modality.BACKSCATTER: ENCODED_BACKSCATTER}
"""The encoded channel a view's layer shows."""
TRANSMISSION_LAYERS: Final = (VolumeLayer.TRANSMISSION_TOP, VolumeLayer.TRANSMISSION_SIDE)
BACKSCATTER_LAYERS: Final = (VolumeLayer.BACKSCATTER_LEFT, VolumeLayer.BACKSCATTER_RIGHT, VolumeLayer.BACKSCATTER_TOP)


@dataclass(frozen=True)
class InputVolume:
    """The encoded views of one passage in the detector's voxel grid."""

    spec: VolumeSpec
    layers: dict[VolumeLayer, NDArray[np.float32]]
    """(nx, ny, nz) per layer, in the encoded input's units (0..1)."""
    material: dict[VolumeLayer, NDArray[np.float32]]
    """(nx, ny, nz) material proxy of each transmission layer, as encoded (`EncodingSpec`: higher for heavier
    elements, 0 where the matter is too thin for a ratio)."""


def input_volume(
    sample: ScanSample,
    portal: PortalSpec = PortalSpec(),
    volume: VolumeSpec = VolumeSpec(),
    encoding: EncodingSpec = EncodingSpec(),
) -> InputVolume:
    """The passage's five views lifted into the voxel grid, as the detector receives them (no augmentation). The
    passage must have been scanned with `portal`: its views are checked against the portal's detectors."""
    check_views(sample, portal=portal)
    item = VolumeDataset([sample], portal=portal, volume=volume, encoding=encoding)[0]
    lifted = {
        view: lift(item.images[view][None], grid=item.grids[None, index])[0].numpy() for index, view in enumerate(VIEWS)
    }
    layers = {VolumeLayer(view.value): lifted[view][VALUE_CHANNEL[view.modality]] for view in VIEWS}
    layers[VolumeLayer.TRANSMISSION_BOTH] = np.min([layers[layer] for layer in TRANSMISSION_LAYERS], axis=0)
    layers[VolumeLayer.BACKSCATTER_ANY] = np.max([layers[layer] for layer in BACKSCATTER_LAYERS], axis=0)
    material = {
        VolumeLayer(view.value): lifted[view][ENCODED_MATERIAL]
        for view in VIEWS
        if view.modality == Modality.TRANSMISSION
    }
    material[VolumeLayer.TRANSMISSION_BOTH] = np.mean([material[layer] for layer in TRANSMISSION_LAYERS], axis=0)
    return InputVolume(spec=volume, layers=layers, material=material)


def check_views(sample: ScanSample, portal: PortalSpec) -> None:
    """The projection is right only for a passage scanned with `portal`: all five views, each with the rows of the
    portal's detector (ValueError otherwise)."""
    passage = sample.metadata.sample_id

    for view in VIEWS:
        if view not in portal.views or view not in sample.views:
            raise ValueError(f"passage {passage} or the portal has no {view.value} view; the 3-D input needs all five")

        rows, expected = sample.views[view].data.shape[1], portal.views[view].fan.n_samples

        if rows != expected:
            raise ValueError(
                f"passage {passage}: its {view.value} view has {rows} rows and the portal's {expected}, so it was "
                f"scanned with another portal"
            )
