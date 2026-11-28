"""3-D fusion of all X-ray views: one detector that sees every view and predicts objects as 3-D boxes.

Each view is encoded by a 2-D network; its features are lifted into a voxel grid of the vehicle frame by
projecting every voxel into the view with the portal geometry (fan source, detector path, column grid,
lateral position). A 3-D network fuses the views and predicts per-class centre heat maps with box offsets
and sizes. Transmission rays from above and from the side cross at the object, and backscatter adds the near
surfaces. The detector sees the scan alone: it needs no make, model or reference of the vehicle.
"""
