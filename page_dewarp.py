#!/usr/bin/env python
######################################################################
# page_dewarp.py - Proof-of-concept of page-dewarping based on a
# "cubic sheet" model. Requires OpenCV (version 3 or greater),
# PIL/Pillow, and scipy.optimize.
######################################################################
# Author:  Matt Zucker
# Date:    July 2016
# License: MIT License (see LICENSE.txt)
######################################################################

import os
import sys
import datetime
import logging
import argparse
import json
from pathlib import Path
import cv2
from PIL import Image
import numpy as np
import scipy.optimize
from tqdm import tqdm

# Import preprocessing module
try:
    from preprocessing import (
        preprocess_for_low_quality,
        auto_detect_quality,
        quantize_image
    )
    PREPROCESSING_AVAILABLE = True
except ImportError:
    PREPROCESSING_AVAILABLE = False
    logging.warning('Preprocessing module not available')

# for some reason pylint complains about cv2 members being undefined :(
# pylint: disable=E1101

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'
)
logger = logging.getLogger(__name__)

PAGE_MARGIN_X = 50       # reduced px to ignore near L/R edge
PAGE_MARGIN_Y = 20       # reduced px to ignore near T/B edge

OUTPUT_ZOOM = 1.0        # how much to zoom output relative to *original* image
OUTPUT_DPI = 300         # just affects stated DPI of PNG, not appearance
REMAP_DECIMATE = 16      # downscaling factor for remapping image

ADAPTIVE_WINSZ = 55      # window size for adaptive threshold in reduced px

TEXT_MIN_WIDTH = 15      # min reduced px width of detected text contour
TEXT_MIN_HEIGHT = 2      # min reduced px height of detected text contour
TEXT_MIN_ASPECT = 1.5    # filter out text contours below this w/h ratio
TEXT_MAX_THICKNESS = 10  # max reduced px thickness of detected text contour

EDGE_MAX_OVERLAP = 1.0   # max reduced px horiz. overlap of contours in span
EDGE_MAX_LENGTH = 100.0  # max reduced px length of edge connecting contours
EDGE_ANGLE_COST = 10.0   # cost of angles in edges (tradeoff vs. length)
EDGE_MAX_ANGLE = 7.5     # maximum change in angle allowed between contours

RVEC_IDX = slice(0, 3)   # index of rvec in params vector
TVEC_IDX = slice(3, 6)   # index of tvec in params vector
CUBIC_IDX = slice(6, 8)  # index of cubic slopes in params vector

SPAN_MIN_WIDTH = 30      # minimum reduced px width for span
SPAN_PX_PER_STEP = 20    # reduced px spacing for sampling along spans
FOCAL_LENGTH = 1.2       # normalized focal length of camera

DEBUG_LEVEL = 0          # 0=none, 1=some, 2=lots, 3=all
DEBUG_OUTPUT = 'file'    # file, screen, both

WINDOW_NAME = 'Dewarp'   # Window name for visualization

# nice color palette for visualizing contours, etc.
CCOLORS = [
    (255, 0, 0),
    (255, 63, 0),
    (255, 127, 0),
    (255, 191, 0),
    (255, 255, 0),
    (191, 255, 0),
    (127, 255, 0),
    (63, 255, 0),
    (0, 255, 0),
    (0, 255, 63),
    (0, 255, 127),
    (0, 255, 191),
    (0, 255, 255),
    (0, 191, 255),
    (0, 127, 255),
    (0, 63, 255),
    (0, 0, 255),
    (63, 0, 255),
    (127, 0, 255),
    (191, 0, 255),
    (255, 0, 255),
    (255, 0, 191),
    (255, 0, 127),
    (255, 0, 63),
]

# default intrinsic parameter matrix
K = np.array([
    [FOCAL_LENGTH, 0, 0],
    [0, FOCAL_LENGTH, 0],
    [0, 0, 1]], dtype=np.float32)


def debug_show(name, step, text, display):

    if DEBUG_OUTPUT != 'screen':
        filetext = text.replace(' ', '_')
        outfile = name + '_debug_' + str(step) + '_' + filetext + '.png'
        cv2.imwrite(outfile, display)

    if DEBUG_OUTPUT != 'file':

        image = display.copy()
        height = image.shape[0]

        cv2.putText(image, text, (16, height-16),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 0), 3, cv2.LINE_AA)

        cv2.putText(image, text, (16, height-16),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, image)

        while cv2.waitKey(5) < 0:
            pass


def round_nearest_multiple(i, factor):
    i = int(i)
    rem = i % factor
    if not rem:
        return i
    else:
        return i + factor - rem


def pix2norm(shape, pts):
    height, width = shape[:2]
    scl = 2.0/(max(height, width))
    offset = np.array([width, height], dtype=pts.dtype).reshape((-1, 1, 2))*0.5
    return (pts - offset) * scl


def norm2pix(shape, pts, as_integer):
    height, width = shape[:2]
    scl = max(height, width)*0.5
    offset = np.array([0.5*width, 0.5*height],
                      dtype=pts.dtype).reshape((-1, 1, 2))
    rval = pts * scl + offset
    if as_integer:
        return (rval + 0.5).astype(int)
    else:
        return rval


def fltp(point):
    return tuple(point.astype(int).flatten())


def draw_correspondences(img, dstpoints, projpts):

    display = img.copy()
    dstpoints = norm2pix(img.shape, dstpoints, True)
    projpts = norm2pix(img.shape, projpts, True)

    for pts, color in [(projpts, (255, 0, 0)),
                       (dstpoints, (0, 0, 255))]:

        for point in pts:
            cv2.circle(display, fltp(point), 3, color, -1, cv2.LINE_AA)

    for point_a, point_b in zip(projpts, dstpoints):
        cv2.line(display, fltp(point_a), fltp(point_b),
                 (255, 255, 255), 1, cv2.LINE_AA)

    return display


def get_default_params(corners, ycoords, xcoords):

    # page width and height
    page_width = np.linalg.norm(corners[1] - corners[0])
    page_height = np.linalg.norm(corners[-1] - corners[0])
    rough_dims = (page_width, page_height)

    # our initial guess for the cubic has no slope
    cubic_slopes = [0.0, 0.0]

    # object points of flat page in 3D coordinates
    corners_object3d = np.array([
        [0, 0, 0],
        [page_width, 0, 0],
        [page_width, page_height, 0],
        [0, page_height, 0]])

    # estimate rotation and translation from four 2D-to-3D point
    # correspondences
    _, rvec, tvec = cv2.solvePnP(corners_object3d,
                                 corners, K, np.zeros(5))

    span_counts = [len(xc) for xc in xcoords]

    params = np.hstack((np.array(rvec).flatten(),
                        np.array(tvec).flatten(),
                        np.array(cubic_slopes).flatten(),
                        ycoords.flatten()) +
                       tuple(xcoords))

    return rough_dims, span_counts, params


def project_xy(xy_coords, pvec):

    # get cubic polynomial coefficients given
    #
    #  f(0) = 0, f'(0) = alpha
    #  f(1) = 0, f'(1) = beta

    alpha, beta = tuple(pvec[CUBIC_IDX])

    poly = np.array([
        alpha + beta,
        -2*alpha - beta,
        alpha,
        0])

    xy_coords = xy_coords.reshape((-1, 2))
    z_coords = np.polyval(poly, xy_coords[:, 0])

    objpoints = np.hstack((xy_coords, z_coords.reshape((-1, 1))))

    image_points, _ = cv2.projectPoints(objpoints,
                                        pvec[RVEC_IDX],
                                        pvec[TVEC_IDX],
                                        K, np.zeros(5))

    return image_points


def project_keypoints(pvec, keypoint_index):

    xy_coords = pvec[keypoint_index]
    xy_coords[0, :] = 0

    return project_xy(xy_coords, pvec)


def resize_to_screen(src, maxw=1280, maxh=700, copy=False):

    height, width = src.shape[:2]

    scl_x = float(width)/maxw
    scl_y = float(height)/maxh

    scl = int(np.ceil(max(scl_x, scl_y)))

    if scl > 1.0:
        inv_scl = 1.0/scl
        img = cv2.resize(src, (0, 0), None, inv_scl, inv_scl, cv2.INTER_AREA)
    elif copy:
        img = src.copy()
    else:
        img = src

    return img


def box(width, height):
    return np.ones((height, width), dtype=np.uint8)


def get_page_extents(small):

    height, width = small.shape[:2]

    xmin = PAGE_MARGIN_X
    ymin = PAGE_MARGIN_Y
    xmax = width-PAGE_MARGIN_X
    ymax = height-PAGE_MARGIN_Y

    page = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(page, (xmin, ymin), (xmax, ymax), (255, 255, 255), -1)

    outline = np.array([
        [xmin, ymin],
        [xmin, ymax],
        [xmax, ymax],
        [xmax, ymin]])

    return page, outline


def get_mask(name, small, pagemask, masktype):

    sgray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    if masktype == 'text':

        mask = cv2.adaptiveThreshold(sgray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                     cv2.THRESH_BINARY_INV,
                                     ADAPTIVE_WINSZ,
                                     25)

        if DEBUG_LEVEL >= 3:
            debug_show(name, 0.1, 'thresholded', mask)

        mask = cv2.dilate(mask, box(9, 1))

        if DEBUG_LEVEL >= 3:
            debug_show(name, 0.2, 'dilated', mask)

        mask = cv2.erode(mask, box(1, 3))

        if DEBUG_LEVEL >= 3:
            debug_show(name, 0.3, 'eroded', mask)

    else:

        mask = cv2.adaptiveThreshold(sgray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                     cv2.THRESH_BINARY_INV,
                                     ADAPTIVE_WINSZ,
                                     7)

        if DEBUG_LEVEL >= 3:
            debug_show(name, 0.4, 'thresholded', mask)

        mask = cv2.erode(mask, box(3, 1), iterations=3)

        if DEBUG_LEVEL >= 3:
            debug_show(name, 0.5, 'eroded', mask)

        mask = cv2.dilate(mask, box(8, 2))

        if DEBUG_LEVEL >= 3:
            debug_show(name, 0.6, 'dilated', mask)

    return np.minimum(mask, pagemask)


def interval_measure_overlap(int_a, int_b):
    return min(int_a[1], int_b[1]) - max(int_a[0], int_b[0])


def angle_dist(angle_b, angle_a):

    diff = angle_b - angle_a

    while diff > np.pi:
        diff -= 2*np.pi

    while diff < -np.pi:
        diff += 2*np.pi

    return np.abs(diff)


def blob_mean_and_tangent(contour):

    moments = cv2.moments(contour)

    area = moments['m00']

    mean_x = moments['m10'] / area
    mean_y = moments['m01'] / area

    moments_matrix = np.array([
        [moments['mu20'], moments['mu11']],
        [moments['mu11'], moments['mu02']]
    ]) / area

    _, svd_u, _ = cv2.SVDecomp(moments_matrix)

    center = np.array([mean_x, mean_y])
    tangent = svd_u[:, 0].flatten().copy()

    return center, tangent


class ContourInfo(object):

    def __init__(self, contour, rect, mask):

        self.contour = contour
        self.rect = rect
        self.mask = mask

        self.center, self.tangent = blob_mean_and_tangent(contour)

        self.angle = np.arctan2(self.tangent[1], self.tangent[0])

        clx = [self.proj_x(point) for point in contour]

        lxmin = min(clx)
        lxmax = max(clx)

        self.local_xrng = (lxmin, lxmax)

        self.point0 = self.center + self.tangent * lxmin
        self.point1 = self.center + self.tangent * lxmax

        self.pred = None
        self.succ = None

    def proj_x(self, point):
        return np.dot(self.tangent, point.flatten()-self.center)

    def local_overlap(self, other):
        xmin = self.proj_x(other.point0)
        xmax = self.proj_x(other.point1)
        return interval_measure_overlap(self.local_xrng, (xmin, xmax))


def generate_candidate_edge(cinfo_a, cinfo_b):

    # we want a left of b (so a's successor will be b and b's
    # predecessor will be a) make sure right endpoint of b is to the
    # right of left endpoint of a.
    if cinfo_a.point0[0] > cinfo_b.point1[0]:
        tmp = cinfo_a
        cinfo_a = cinfo_b
        cinfo_b = tmp

    x_overlap_a = cinfo_a.local_overlap(cinfo_b)
    x_overlap_b = cinfo_b.local_overlap(cinfo_a)

    overall_tangent = cinfo_b.center - cinfo_a.center
    overall_angle = np.arctan2(overall_tangent[1], overall_tangent[0])

    delta_angle = max(angle_dist(cinfo_a.angle, overall_angle),
                      angle_dist(cinfo_b.angle, overall_angle)) * 180/np.pi

    # we want the largest overlap in x to be small
    x_overlap = max(x_overlap_a, x_overlap_b)

    dist = np.linalg.norm(cinfo_b.point0 - cinfo_a.point1)

    if (dist > EDGE_MAX_LENGTH or
            x_overlap > EDGE_MAX_OVERLAP or
            delta_angle > EDGE_MAX_ANGLE):
        return None
    else:
        score = dist + delta_angle*EDGE_ANGLE_COST
        return (score, cinfo_a, cinfo_b)


def make_tight_mask(contour, xmin, ymin, width, height):

    tight_mask = np.zeros((height, width), dtype=np.uint8)
    tight_contour = contour - np.array((xmin, ymin)).reshape((-1, 1, 2))

    cv2.drawContours(tight_mask, [tight_contour], 0,
                     (1, 1, 1), -1)

    return tight_mask


def get_contours(name, small, pagemask, masktype):

    mask = get_mask(name, small, pagemask, masktype)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)

    contours_out = []

    for contour in contours:

        rect = cv2.boundingRect(contour)
        xmin, ymin, width, height = rect

        if (width < TEXT_MIN_WIDTH or
                height < TEXT_MIN_HEIGHT or
                width < TEXT_MIN_ASPECT*height):
            continue

        tight_mask = make_tight_mask(contour, xmin, ymin, width, height)

        if tight_mask.sum(axis=0).max() > TEXT_MAX_THICKNESS:
            continue

        contours_out.append(ContourInfo(contour, rect, tight_mask))

    if DEBUG_LEVEL >= 2:
        visualize_contours(name, small, contours_out)

    return contours_out


def assemble_spans(name, small, pagemask, cinfo_list):

    # sort list
    cinfo_list = sorted(cinfo_list, key=lambda cinfo: cinfo.rect[1])

    # generate all candidate edges
    candidate_edges = []

    for i, cinfo_i in enumerate(cinfo_list):
        for j in range(i):
            # note e is of the form (score, left_cinfo, right_cinfo)
            edge = generate_candidate_edge(cinfo_i, cinfo_list[j])
            if edge is not None:
                candidate_edges.append(edge)

    # sort candidate edges by score (lower is better)
    candidate_edges.sort()

    # for each candidate edge
    for _, cinfo_a, cinfo_b in candidate_edges:
        # if left and right are unassigned, join them
        if cinfo_a.succ is None and cinfo_b.pred is None:
            cinfo_a.succ = cinfo_b
            cinfo_b.pred = cinfo_a

    # generate list of spans as output
    spans = []

    # until we have removed everything from the list
    while cinfo_list:

        # get the first on the list
        cinfo = cinfo_list[0]

        # keep following predecessors until none exists
        while cinfo.pred:
            cinfo = cinfo.pred

        # start a new span
        cur_span = []

        width = 0.0

        # follow successors til end of span
        while cinfo:
            # remove from list (sadly making this loop *also* O(n^2)
            cinfo_list.remove(cinfo)
            # add to span
            cur_span.append(cinfo)
            width += cinfo.local_xrng[1] - cinfo.local_xrng[0]
            # set successor
            cinfo = cinfo.succ

        # add if long enough
        if width > SPAN_MIN_WIDTH:
            spans.append(cur_span)

    if DEBUG_LEVEL >= 2:
        visualize_spans(name, small, pagemask, spans)

    return spans


def sample_spans(shape, spans):

    span_points = []

    for span in spans:

        contour_points = []

        for cinfo in span:

            yvals = np.arange(cinfo.mask.shape[0]).reshape((-1, 1))
            totals = (yvals * cinfo.mask).sum(axis=0)
            means = totals / cinfo.mask.sum(axis=0)

            xmin, ymin = cinfo.rect[:2]

            step = SPAN_PX_PER_STEP
            start = ((len(means)-1) % step) // 2

            contour_points += [(x+xmin, means[x]+ymin)
                               for x in range(start, len(means), step)]

        contour_points = np.array(contour_points,
                                  dtype=np.float32).reshape((-1, 1, 2))

        contour_points = pix2norm(shape, contour_points)

        span_points.append(contour_points)

    return span_points


def keypoints_from_samples(name, small, pagemask, page_outline,
                           span_points):

    all_evecs = np.array([[0.0, 0.0]])
    all_weights = 0

    for points in span_points:

        _, evec = cv2.PCACompute(points.reshape((-1, 2)),
                                 None, maxComponents=1)

        weight = np.linalg.norm(points[-1] - points[0])

        all_evecs += evec * weight
        all_weights += weight

    evec = all_evecs / all_weights

    x_dir = evec.flatten()

    if x_dir[0] < 0:
        x_dir = -x_dir

    y_dir = np.array([-x_dir[1], x_dir[0]])

    pagecoords = cv2.convexHull(page_outline)
    pagecoords = pix2norm(pagemask.shape, pagecoords.reshape((-1, 1, 2)))
    pagecoords = pagecoords.reshape((-1, 2))

    px_coords = np.dot(pagecoords, x_dir)
    py_coords = np.dot(pagecoords, y_dir)

    px0 = px_coords.min()
    px1 = px_coords.max()

    py0 = py_coords.min()
    py1 = py_coords.max()

    p00 = px0 * x_dir + py0 * y_dir
    p10 = px1 * x_dir + py0 * y_dir
    p11 = px1 * x_dir + py1 * y_dir
    p01 = px0 * x_dir + py1 * y_dir

    corners = np.vstack((p00, p10, p11, p01)).reshape((-1, 1, 2))

    ycoords = []
    xcoords = []

    for points in span_points:
        pts = points.reshape((-1, 2))
        px_coords = np.dot(pts, x_dir)
        py_coords = np.dot(pts, y_dir)
        ycoords.append(py_coords.mean() - py0)
        xcoords.append(px_coords - px0)

    if DEBUG_LEVEL >= 2:
        visualize_span_points(name, small, span_points, corners)

    return corners, np.array(ycoords), xcoords


def visualize_contours(name, small, cinfo_list):

    regions = np.zeros_like(small)

    for j, cinfo in enumerate(cinfo_list):

        cv2.drawContours(regions, [cinfo.contour], 0,
                         CCOLORS[j % len(CCOLORS)], -1)

    mask = (regions.max(axis=2) != 0)

    display = small.copy()
    display[mask] = (display[mask]/2) + (regions[mask]/2)

    for j, cinfo in enumerate(cinfo_list):
        color = CCOLORS[j % len(CCOLORS)]
        color = tuple([c/4 for c in color])

        cv2.circle(display, fltp(cinfo.center), 3,
                   (255, 255, 255), 1, cv2.LINE_AA)

        cv2.line(display, fltp(cinfo.point0), fltp(cinfo.point1),
                 (255, 255, 255), 1, cv2.LINE_AA)

    debug_show(name, 1, 'contours', display)


def visualize_spans(name, small, pagemask, spans):

    regions = np.zeros_like(small)

    for i, span in enumerate(spans):
        contours = [cinfo.contour for cinfo in span]
        cv2.drawContours(regions, contours, -1,
                         CCOLORS[i*3 % len(CCOLORS)], -1)

    mask = (regions.max(axis=2) != 0)

    display = small.copy()
    display[mask] = (display[mask]/2) + (regions[mask]/2)
    display[pagemask == 0] /= 4

    debug_show(name, 2, 'spans', display)


def visualize_span_points(name, small, span_points, corners):

    display = small.copy()

    for i, points in enumerate(span_points):

        points = norm2pix(small.shape, points, False)

        mean, small_evec = cv2.PCACompute(points.reshape((-1, 2)),
                                          None,
                                          maxComponents=1)

        dps = np.dot(points.reshape((-1, 2)), small_evec.reshape((2, 1)))
        dpm = np.dot(mean.flatten(), small_evec.flatten())

        point0 = mean + small_evec * (dps.min()-dpm)
        point1 = mean + small_evec * (dps.max()-dpm)

        for point in points:
            cv2.circle(display, fltp(point), 3,
                       CCOLORS[i % len(CCOLORS)], -1, cv2.LINE_AA)

        cv2.line(display, fltp(point0), fltp(point1),
                 (255, 255, 255), 1, cv2.LINE_AA)

    cv2.polylines(display, [norm2pix(small.shape, corners, True)],
                  True, (255, 255, 255))

    debug_show(name, 3, 'span points', display)


def imgsize(img):
    height, width = img.shape[:2]
    return '{}x{}'.format(width, height)


def make_keypoint_index(span_counts):

    nspans = len(span_counts)
    npts = sum(span_counts)
    keypoint_index = np.zeros((npts+1, 2), dtype=int)
    start = 1

    for i, count in enumerate(span_counts):
        end = start + count
        keypoint_index[start:start+end, 1] = 8+i
        start = end

    keypoint_index[1:, 0] = np.arange(npts) + 8 + nspans

    return keypoint_index


def calculate_quality_metrics(img, spans, initial_error, final_error, optimization_time):
    """Calculate quality metrics for the dewarping process."""
    metrics = {}

    # Optimization quality
    metrics['initial_error'] = float(initial_error)
    metrics['final_error'] = float(final_error)
    metrics['error_reduction'] = float(initial_error - final_error)
    metrics['error_reduction_pct'] = float((initial_error - final_error) / initial_error * 100) if initial_error > 0 else 0
    metrics['optimization_time'] = float(optimization_time)

    # Text detection confidence
    metrics['num_spans'] = len(spans)
    metrics['num_contours'] = sum(len(span) for span in spans)

    # Average span width (indicator of text line detection quality)
    span_widths = []
    for span in spans:
        width = sum(cinfo.local_xrng[1] - cinfo.local_xrng[0] for cinfo in span)
        span_widths.append(width)

    metrics['avg_span_width'] = float(np.mean(span_widths)) if span_widths else 0
    metrics['min_span_width'] = float(np.min(span_widths)) if span_widths else 0
    metrics['max_span_width'] = float(np.max(span_widths)) if span_widths else 0

    # Image sharpness (Laplacian variance)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    metrics['input_sharpness'] = float(laplacian_var)

    # Overall confidence score (0-100)
    confidence = 0
    if metrics['num_spans'] >= 3:
        confidence += 30
    elif metrics['num_spans'] >= 1:
        confidence += 15

    if metrics['error_reduction_pct'] > 50:
        confidence += 40
    elif metrics['error_reduction_pct'] > 20:
        confidence += 20

    if metrics['avg_span_width'] > 100:
        confidence += 20
    elif metrics['avg_span_width'] > 50:
        confidence += 10

    if laplacian_var > 500:
        confidence += 10
    elif laplacian_var > 100:
        confidence += 5

    metrics['confidence_score'] = min(100, confidence)

    return metrics


def optimize_params(name, small, dstpoints, span_counts, params,
                   method='Powell', max_iter=None, verbose=False):

    keypoint_index = make_keypoint_index(span_counts)

    iteration_count = [0]
    error_history = []

    def objective(pvec):
        ppts = project_keypoints(pvec, keypoint_index)
        error = np.sum((dstpoints - ppts)**2)
        iteration_count[0] += 1
        error_history.append(error)
        return error

    initial_error = objective(params)
    logger.info('  initial objective is %s', initial_error)

    if DEBUG_LEVEL >= 1:
        projpts = project_keypoints(params, keypoint_index)
        display = draw_correspondences(small, dstpoints, projpts)
        debug_show(name, 4, 'keypoints before', display)

    logger.info('  optimizing %s parameters using %s...', len(params), method)

    # Set up optimization options
    options = {}
    if max_iter:
        if method in ['Powell', 'Nelder-Mead']:
            options['maxiter'] = max_iter
        else:
            options['maxiter'] = max_iter

    if verbose:
        options['disp'] = True

    start = datetime.datetime.now()

    # Run optimization with error handling
    try:
        res = scipy.optimize.minimize(objective, params,
                                     method=method,
                                     options=options)
        success = res.success
    except Exception as e:
        logger.warning('  optimization failed with %s: %s', method, e)
        if method != 'Powell':
            logger.info('  falling back to Powell method...')
            res = scipy.optimize.minimize(objective, params,
                                         method='Powell')
            success = res.success
        else:
            raise

    end = datetime.datetime.now()
    optimization_time = (end-start).total_seconds()
    final_error = res.fun

    logger.info('  optimization took %s sec.', round(optimization_time, 2))
    logger.info('  final objective is %s (success: %s)', final_error, success)

    if verbose:
        logger.debug('  iterations: %d', iteration_count[0])
        if len(error_history) > 1:
            logger.debug('  convergence rate: %.2f%%',
                        (error_history[0] - error_history[-1]) / error_history[0] * 100)

    params = res.x

    if DEBUG_LEVEL >= 1:
        projpts = project_keypoints(params, keypoint_index)
        display = draw_correspondences(small, dstpoints, projpts)
        debug_show(name, 5, 'keypoints after', display)

    return params, initial_error, final_error, optimization_time


def get_page_dims(corners, rough_dims, params):

    dst_br = corners[2].flatten()

    dims = np.array(rough_dims)

    def objective(dims):
        proj_br = project_xy(dims, params)
        return np.sum((dst_br - proj_br.flatten())**2)

    res = scipy.optimize.minimize(objective, dims, method='Powell')
    dims = res.x

    logger.info('  got page dims %s x %s', dims[0], dims[1])

    return dims


def remap_image(name, img, small, page_dims, params, output_format='binary', output_dir='.'):

    height = 0.5 * page_dims[1] * OUTPUT_ZOOM * img.shape[0]
    height = round_nearest_multiple(height, REMAP_DECIMATE)

    width = round_nearest_multiple(height * page_dims[0] / page_dims[1],
                                   REMAP_DECIMATE)

    logger.info('  output will be %sx%s', width, height)

    height_small = height // REMAP_DECIMATE
    width_small = width // REMAP_DECIMATE

    page_x_range = np.linspace(0, page_dims[0], width_small)
    page_y_range = np.linspace(0, page_dims[1], height_small)

    page_x_coords, page_y_coords = np.meshgrid(page_x_range, page_y_range)

    page_xy_coords = np.hstack((page_x_coords.flatten().reshape((-1, 1)),
                                page_y_coords.flatten().reshape((-1, 1))))

    page_xy_coords = page_xy_coords.astype(np.float32)

    image_points = project_xy(page_xy_coords, params)
    image_points = norm2pix(img.shape, image_points, False)

    image_x_coords = image_points[:, 0, 0].reshape(page_x_coords.shape)
    image_y_coords = image_points[:, 0, 1].reshape(page_y_coords.shape)

    image_x_coords = cv2.resize(image_x_coords, (width, height),
                                interpolation=cv2.INTER_CUBIC)

    image_y_coords = cv2.resize(image_y_coords, (width, height),
                                interpolation=cv2.INTER_CUBIC)

    # Remap the image based on output format
    if output_format == 'color':
        # Remap color image
        remapped = cv2.remap(img, image_x_coords, image_y_coords,
                            cv2.INTER_CUBIC,
                            None, cv2.BORDER_REPLICATE)

        # Convert BGR to RGB for PIL
        remapped = cv2.cvtColor(remapped, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(remapped)
        suffix = '_color.png'

    elif output_format == 'grayscale':
        # Remap grayscale
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        remapped = cv2.remap(img_gray, image_x_coords, image_y_coords,
                            cv2.INTER_CUBIC,
                            None, cv2.BORDER_REPLICATE)

        pil_image = Image.fromarray(remapped)
        suffix = '_gray.png'

    else:  # binary (default)
        # Remap grayscale then threshold
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        remapped = cv2.remap(img_gray, image_x_coords, image_y_coords,
                            cv2.INTER_CUBIC,
                            None, cv2.BORDER_REPLICATE)

        thresh = cv2.adaptiveThreshold(remapped, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                       cv2.THRESH_BINARY, ADAPTIVE_WINSZ, 25)

        pil_image = Image.fromarray(thresh)
        pil_image = pil_image.convert('1')
        suffix = '_thresh.png'

    # Save to output directory
    output_path = Path(output_dir) / (name + suffix)
    threshfile = str(output_path)
    pil_image.save(threshfile, dpi=(OUTPUT_DPI, OUTPUT_DPI))

    if DEBUG_LEVEL >= 1:
        # Convert PIL image back to numpy for display
        display_img = np.array(pil_image)
        if len(display_img.shape) == 2 or display_img.shape[2] == 1:
            # Grayscale or binary
            if len(display_img.shape) == 3:
                display_img = display_img[:, :, 0]
        else:
            # Color - convert RGB to BGR for OpenCV
            display_img = cv2.cvtColor(display_img, cv2.COLOR_RGB2BGR)

        height = small.shape[0]
        width = int(round(height * float(display_img.shape[1])/display_img.shape[0]))
        display = cv2.resize(display_img, (width, height),
                            interpolation=cv2.INTER_AREA)
        debug_show(name, 6, 'output', display)

    return threshfile


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Page dewarping and thresholding using a cubic sheet model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  %(prog)s input.jpg
  %(prog)s *.jpg --output-dir ./output
  %(prog)s scan.jpg --debug-level 2 --output-format color
  %(prog)s pages/*.jpg --config my_config.json
        '''
    )

    # Positional arguments
    parser.add_argument(
        'images',
        nargs='+',
        help='Input image files to process'
    )

    # Output options
    parser.add_argument(
        '-o', '--output-dir',
        type=str,
        default='.',
        help='Output directory for processed images (default: current directory)'
    )

    parser.add_argument(
        '-f', '--output-format',
        choices=['binary', 'grayscale', 'color'],
        default='binary',
        help='Output format: binary (default), grayscale, or color'
    )

    parser.add_argument(
        '--output-zoom',
        type=float,
        default=OUTPUT_ZOOM,
        help=f'Output zoom relative to original (default: {OUTPUT_ZOOM})'
    )

    parser.add_argument(
        '--output-dpi',
        type=int,
        default=OUTPUT_DPI,
        help=f'Output DPI for PNG files (default: {OUTPUT_DPI})'
    )

    # Debug options
    parser.add_argument(
        '-d', '--debug-level',
        type=int,
        choices=[0, 1, 2, 3],
        default=DEBUG_LEVEL,
        help='Debug level: 0=none, 1=some, 2=lots, 3=all (default: 0)'
    )

    parser.add_argument(
        '--debug-output',
        choices=['file', 'screen', 'both'],
        default=DEBUG_OUTPUT,
        help='Where to send debug output (default: file)'
    )

    # Configuration
    parser.add_argument(
        '-c', '--config',
        type=str,
        help='JSON configuration file to override default parameters'
    )

    # Preprocessing options (Phase 2: Low-Quality Scan Support)
    preprocess_group = parser.add_argument_group('preprocessing options',
                                                  'Options for enhancing low-quality scans')

    preprocess_group.add_argument(
        '--preprocess',
        action='store_true',
        help='Enable preprocessing for low-quality scans'
    )

    preprocess_group.add_argument(
        '--auto-preprocess',
        action='store_true',
        help='Automatically detect quality and apply appropriate preprocessing'
    )

    preprocess_group.add_argument(
        '--denoise',
        action='store_true',
        help='Apply denoising (useful for grainy scans)'
    )

    preprocess_group.add_argument(
        '--denoise-strength',
        type=int,
        default=10,
        help='Denoising strength, 1-30 (default: 10)'
    )

    preprocess_group.add_argument(
        '--enhance-contrast',
        action='store_true',
        help='Enhance contrast using CLAHE'
    )

    preprocess_group.add_argument(
        '--sharpen',
        action='store_true',
        help='Sharpen image to improve text clarity'
    )

    preprocess_group.add_argument(
        '--sharpen-amount',
        type=float,
        default=1.0,
        help='Sharpening strength (default: 1.0)'
    )

    preprocess_group.add_argument(
        '--use-palette',
        action='store_true',
        help='Use palette quantization (noteshrink-style)'
    )

    preprocess_group.add_argument(
        '--palette-colors',
        type=int,
        default=8,
        help='Number of colors in palette (default: 8)'
    )

    # Processing options
    parser.add_argument(
        '--no-progress',
        action='store_true',
        help='Disable progress bar'
    )

    parser.add_argument(
        '--optimization-method',
        choices=['Powell', 'L-BFGS-B', 'Nelder-Mead', 'SLSQP'],
        default='Powell',
        help='Optimization method to use (default: Powell)'
    )

    parser.add_argument(
        '--max-iterations',
        type=int,
        default=None,
        help='Maximum iterations for optimization (default: method-specific)'
    )

    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Verbose output'
    )

    parser.add_argument(
        '-q', '--quiet',
        action='store_true',
        help='Quiet mode (minimal output)'
    )

    return parser.parse_args()


def load_config(config_file):
    """Load configuration from JSON file."""
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        logger.info('Loaded configuration from %s', config_file)
        return config
    except Exception as e:
        logger.error('Error loading config file %s: %s', config_file, e)
        sys.exit(1)


def apply_config(config, args=None):
    """Apply configuration parameters to global variables and args."""
    global PAGE_MARGIN_X, PAGE_MARGIN_Y, OUTPUT_ZOOM, OUTPUT_DPI
    global REMAP_DECIMATE, ADAPTIVE_WINSZ
    global TEXT_MIN_WIDTH, TEXT_MIN_HEIGHT, TEXT_MIN_ASPECT, TEXT_MAX_THICKNESS
    global EDGE_MAX_OVERLAP, EDGE_MAX_LENGTH, EDGE_ANGLE_COST, EDGE_MAX_ANGLE
    global SPAN_MIN_WIDTH, SPAN_PX_PER_STEP, FOCAL_LENGTH
    global DEBUG_LEVEL, DEBUG_OUTPUT

    # Apply each config parameter if present
    if 'page_margin_x' in config:
        PAGE_MARGIN_X = config['page_margin_x']
    if 'page_margin_y' in config:
        PAGE_MARGIN_Y = config['page_margin_y']
    if 'output_zoom' in config:
        OUTPUT_ZOOM = config['output_zoom']
    if 'output_dpi' in config:
        OUTPUT_DPI = config['output_dpi']
    if 'text_min_width' in config:
        TEXT_MIN_WIDTH = config['text_min_width']
    if 'text_min_height' in config:
        TEXT_MIN_HEIGHT = config['text_min_height']
    if 'adaptive_winsz' in config:
        ADAPTIVE_WINSZ = config['adaptive_winsz']

    # Apply preprocessing config to args if provided
    if args and 'preprocessing' in config:
        preproc = config['preprocessing']
        # Only override if not already set by command-line
        if not args.preprocess and preproc.get('enabled', False):
            args.preprocess = True
        if not args.auto_preprocess and preproc.get('auto_detect', False):
            args.auto_preprocess = True
        if 'denoise' in preproc and not args.denoise:
            args.denoise = preproc['denoise']
        if 'denoise_strength' in preproc:
            args.denoise_strength = preproc.get('denoise_strength', args.denoise_strength)
        if 'enhance_contrast' in preproc and not args.enhance_contrast:
            args.enhance_contrast = preproc['enhance_contrast']
        if 'sharpen' in preproc and not args.sharpen:
            args.sharpen = preproc['sharpen']
        if 'sharpen_amount' in preproc:
            args.sharpen_amount = preproc.get('sharpen_amount', args.sharpen_amount)
        if 'use_palette' in preproc and not args.use_palette:
            args.use_palette = preproc['use_palette']
        if 'palette_colors' in preproc:
            args.palette_colors = preproc.get('palette_colors', args.palette_colors)


def main():
    args = parse_arguments()

    # Set up logging level
    if args.quiet:
        logger.setLevel(logging.WARNING)
    elif args.verbose:
        logger.setLevel(logging.DEBUG)

    # Load config file if specified
    if args.config:
        config = load_config(args.config)
        apply_config(config, args)

    # Apply command-line overrides
    global DEBUG_LEVEL, DEBUG_OUTPUT, OUTPUT_ZOOM, OUTPUT_DPI
    DEBUG_LEVEL = args.debug_level
    DEBUG_OUTPUT = args.debug_output
    OUTPUT_ZOOM = args.output_zoom
    OUTPUT_DPI = args.output_dpi

    # Create output directory if needed
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if DEBUG_LEVEL > 0 and DEBUG_OUTPUT != 'file':
        cv2.namedWindow(WINDOW_NAME)

    outfiles = []

    # Setup progress bar
    image_files = args.images
    if not args.no_progress and not args.quiet:
        image_files = tqdm(image_files, desc='Processing images', unit='img')

    for imgfile in image_files:

        img = cv2.imread(imgfile)

        if img is None:
            logger.error('Failed to load image: %s', imgfile)
            continue

        basename = os.path.basename(imgfile)
        name, _ = os.path.splitext(basename)

        logger.info('loaded %s with size %s', basename, imgsize(img))

        # Phase 2: Preprocessing for low-quality scans
        if (args.preprocess or args.auto_preprocess or args.denoise or
            args.enhance_contrast or args.sharpen or args.use_palette):

            if not PREPROCESSING_AVAILABLE:
                logger.warning('Preprocessing requested but preprocessing module not available')
            else:
                # Auto-detect quality and get recommendations
                if args.auto_preprocess:
                    quality_score, recommendations = auto_detect_quality(img)
                    logger.info('  Quality score: %.1f/100', quality_score)

                    if quality_score < 60:
                        logger.info('  Low quality detected, applying auto preprocessing')
                        preprocess_config = recommendations
                    else:
                        logger.info('  Good quality, skipping preprocessing')
                        preprocess_config = None
                else:
                    # Use user-specified options
                    preprocess_config = {
                        'denoise': args.denoise or args.preprocess,
                        'denoise_strength': args.denoise_strength,
                        'enhance_contrast': args.enhance_contrast or args.preprocess,
                        'sharpen': args.sharpen or args.preprocess,
                        'sharpen_amount': args.sharpen_amount,
                        'use_palette': args.use_palette,
                        'palette_colors': args.palette_colors,
                    }

                # Apply preprocessing
                if preprocess_config:
                    logger.info('  Preprocessing image...')
                    img = preprocess_for_low_quality(img, preprocess_config)

        small = resize_to_screen(img)
        logger.info('  Resized to %s for processing', imgsize(small))

        if DEBUG_LEVEL >= 3:
            debug_show(name, 0.0, 'original', small)

        pagemask, page_outline = get_page_extents(small)

        cinfo_list = get_contours(name, small, pagemask, 'text')
        spans = assemble_spans(name, small, pagemask, cinfo_list)

        if len(spans) < 3:
            logger.info('  detecting lines because only %s text spans', len(spans))
            cinfo_list = get_contours(name, small, pagemask, 'line')
            spans2 = assemble_spans(name, small, pagemask, cinfo_list)
            if len(spans2) > len(spans):
                spans = spans2

        if len(spans) < 1:
            logger.warning('skipping %s because only %s spans', name, len(spans))
            continue

        span_points = sample_spans(small.shape, spans)

        logger.info('  got %s spans with %s points',
                    len(spans), sum([len(pts) for pts in span_points]))

        corners, ycoords, xcoords = keypoints_from_samples(name, small,
                                                           pagemask,
                                                           page_outline,
                                                           span_points)

        rough_dims, span_counts, params = get_default_params(corners,
                                                             ycoords, xcoords)

        dstpoints = np.vstack((corners[0].reshape((1, 1, 2)),) +
                              tuple(span_points))

        params, initial_error, final_error, optimization_time = optimize_params(
            name, small, dstpoints, span_counts, params,
            method=args.optimization_method,
            max_iter=args.max_iterations,
            verbose=args.verbose)

        page_dims = get_page_dims(corners, rough_dims, params)

        # Calculate quality metrics
        metrics = calculate_quality_metrics(img, spans, initial_error,
                                           final_error, optimization_time)

        # Log quality metrics
        if args.verbose:
            logger.info('  Quality Metrics:')
            logger.info('    Confidence Score: %d/100', metrics['confidence_score'])
            logger.info('    Error Reduction: %.1f%%', metrics['error_reduction_pct'])
            logger.info('    Spans Detected: %d', metrics['num_spans'])
            logger.info('    Input Sharpness: %.1f', metrics['input_sharpness'])

        outfile = remap_image(name, img, small, page_dims, params,
                             output_format=args.output_format,
                             output_dir=args.output_dir)

        outfiles.append(outfile)

        # Save metrics to JSON file if verbose
        if args.verbose:
            metrics_file = Path(args.output_dir) / (name + '_metrics.json')
            with open(metrics_file, 'w') as f:
                json.dump(metrics, f, indent=2)
            logger.info('  wrote metrics to %s', metrics_file)

        logger.info('  wrote %s (confidence: %d/100)', outfile, metrics['confidence_score'])
        logger.info('')

    logger.info('to convert to PDF (requires ImageMagick):')
    logger.info('  convert -compress Group4 %s output.pdf', ' '.join(outfiles))


if __name__ == '__main__':
    main()
