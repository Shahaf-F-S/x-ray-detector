"""Drive-through X-ray portal simulator and hidden-threat detection pipeline.

Sub-packages
------------
physics    materials, attenuation coefficients (xraylib), tube spectra (SpekPy), dosimetry
geometry   rigid transforms and analytic solids (box / ellipsoid / cylinder)
scene      procedural vehicles, humans, weapons, explosives, clutter and scene randomization
scanner    ray tracing, transmission / backscatter physics, detector models, the portal
cameras    stop-line occupant cameras, person detection and occupancy reconciliation
data       scan samples, dataset generation, storage and visualization
detection  CNN detector, training and evaluation

Conventions (used everywhere): metres, keV, seconds, mA, linear attenuation in 1/m.
Vehicle frame: x forward (0 = rear-most point), y to the vehicle's left, z up (0 = road).
"""

__version__ = "0.1.0"
