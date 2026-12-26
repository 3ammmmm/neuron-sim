"""Per-instance measurements from existing raster observations."""

from typing import NamedTuple

import numpy as np


class InstancePixelView(NamedTuple):
    pixel_count: np.ndarray
    bbox: np.ndarray
    centroid: np.ndarray
    depth_count: np.ndarray
    depth_min: np.ndarray
    depth_max: np.ndarray
    depth_mean: np.ndarray


def run(raster_geomid, raster_depth, label_to_instance, instance_id) -> InstancePixelView:
    """Measure (E,C,H,W) rasters in the order of the (Q,) instance_id queries.

    label_to_instance[label] gives the owner; negative owners and labels
    outside the table are background. Queries may repeat. Outputs start with
    (E,C,Q); boxes are half-open (left,top,right,bottom), and centroids are
    (x,y) in pixel-edge coordinates. Empty boxes and centroids are zero.
    Only finite positive depths contribute to depth_count and depth statistics;
    the latter are -1 when depth_count is zero.
    """
    if raster_geomid.ndim != 4 or raster_depth.shape != raster_geomid.shape:
        raise ValueError('expected matching (E,C,H,W) images')
    dtype = raster_depth.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 depth')
    if label_to_instance.ndim != 1 or instance_id.ndim != 1:
        raise ValueError('expected label_to_instance and instance_id vectors')
    if any(array.dtype.kind != 'i' for array in (raster_geomid, label_to_instance, instance_id)):
        raise TypeError('expected signed integer labels and IDs')
    if np.any(instance_id < 0):
        raise ValueError('instance_id must be nonnegative')

    nenv, ncam, height, width = raster_depth.shape
    shape = (nenv, ncam, instance_id.size)
    pixel_count = np.zeros(shape, np.int32)
    bbox = np.zeros((*shape, 4), np.int32)
    centroid = np.zeros((*shape, 2), dtype)
    depth_count = np.zeros(shape, np.int32)
    depth_min = np.full(shape, -1, dtype)
    depth_max = np.full(shape, -1, dtype)
    depth_mean = np.full(shape, -1, dtype)
    owner = np.full(raster_geomid.shape, -1, label_to_instance.dtype)
    mapped = (raster_geomid >= 0) & (raster_geomid < label_to_instance.size)
    owner[mapped] = label_to_instance[raster_geomid[mapped]]
    valid = np.isfinite(raster_depth) & (raster_depth > 0)
    axes = (-2, -1)
    for slot, query in enumerate(instance_id):
        visible = owner == query
        count = np.count_nonzero(visible, axis=axes)
        pixel_count[..., slot] = count
        for axis, size in enumerate((width, height)):
            bins = np.count_nonzero(visible, axis=axis - 2)
            index = np.arange(size)
            occupied = bins > 0
            start = np.min(np.where(occupied, index, size), initial=size, axis=-1)
            stop = np.max(np.where(occupied, index, -1), initial=-1, axis=-1) + 1
            bbox[..., slot, axis] = np.where(count, start, 0)
            bbox[..., slot, axis + 2] = stop
            total = (bins @ index).astype(dtype) + count.astype(dtype) * 0.5
            np.divide(total, count.astype(dtype), out=centroid[..., slot, axis], where=count > 0)

        measured = visible & valid
        samples = np.count_nonzero(measured, axis=axes)
        depth_count[..., slot] = samples
        nearest = np.min(raster_depth, axis=axes, where=measured, initial=np.inf)
        depth_min[..., slot] = np.where(samples, nearest, -1)
        depth_max[..., slot] = np.max(raster_depth, axis=axes, where=measured, initial=-1)
        depth_sum = np.sum(np.where(measured, raster_depth, 0), axis=axes)
        np.divide(depth_sum, samples.astype(dtype), out=depth_mean[..., slot], where=samples > 0)
    return InstancePixelView(pixel_count, bbox, centroid, depth_count, depth_min, depth_max, depth_mean)
