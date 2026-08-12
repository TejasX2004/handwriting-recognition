import cv2
import numpy as np


def create_ink_mask(image):
    """
    Extract blue/dark handwriting from the page.
    """

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    lower_blue = np.array([
        80,
        25,
        30
    ])

    upper_blue = np.array([
        150,
        255,
        220
    ])

    mask = cv2.inRange(
        hsv,
        lower_blue,
        upper_blue
    )

    # Remove tiny noise
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (3, 3)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    return mask


def split_tall_region(image, box):
    """
    Split a tall detected region into individual
    handwritten lines using horizontal projection.
    """

    x, y, w, h = box

    # Extract region
    region = image[
        y:y + h,
        x:x + w
    ]

    mask = create_ink_mask(region)

    # ----------------------------------------------
    # Horizontal projection
    # ----------------------------------------------

    projection = np.sum(
        mask > 0,
        axis=1
    )

    # ----------------------------------------------
    # Smooth only slightly
    # ----------------------------------------------

    projection = cv2.GaussianBlur(
        projection.astype(np.float32),
        (1, 5),
        0
    ).flatten()

    # ----------------------------------------------
    # Determine active rows
    # ----------------------------------------------

    threshold = max(
        2,
        int(w * 0.01)
    )

    active = projection > threshold

    # ----------------------------------------------
    # Find groups of active rows
    # ----------------------------------------------

    groups = []

    start = None

    for row, value in enumerate(active):

        if value and start is None:
            start = row

        elif not value and start is not None:

            end = row

            if end - start >= 8:
                groups.append(
                    (start, end)
                )

            start = None

    if start is not None:

        end = len(active)

        if end - start >= 8:
            groups.append(
                (start, end)
            )

    # ----------------------------------------------
    # Convert groups into global boxes
    # ----------------------------------------------

    result = []

    for y1, y2 in groups:

        # Padding
        pad_y = 4

        new_y1 = max(
            0,
            y + y1 - pad_y
        )

        new_y2 = min(
            image.shape[0],
            y + y2 + pad_y
        )

        # Find actual horizontal extent
        subregion = mask[y1:y2, :]

        columns = np.sum(
            subregion > 0,
            axis=0
        )

        xs = np.where(
            columns > 0
        )[0]

        if len(xs) == 0:
            continue

        new_x1 = max(
            0,
            x + int(xs[0]) - 10
        )

        new_x2 = min(
            image.shape[1],
            x + int(xs[-1]) + 10
        )

        new_w = new_x2 - new_x1
        new_h = new_y2 - new_y1

        if new_w < 100:
            continue

        if new_h < 10:
            continue

        result.append(
            (
                new_x1,
                new_y1,
                new_w,
                new_h
            )
        )

    return result


def detect_text_lines(image):
    """
    Detect handwritten text lines.

    Normal regions are returned directly.
    Tall regions are automatically split into
    individual handwritten lines.
    """

    mask = create_ink_mask(image)

    # ----------------------------------------------
    # Horizontal connection
    # ----------------------------------------------

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (25, 1)
    )

    connected = cv2.dilate(
        mask,
        horizontal_kernel,
        iterations=1
    )

    # ----------------------------------------------
    # Horizontal projection
    # ----------------------------------------------

    projection = np.sum(
        connected > 0,
        axis=1
    )

    projection = cv2.GaussianBlur(
        projection.astype(np.float32),
        (1, 5),
        0
    ).flatten()

    threshold = max(
        3,
        int(image.shape[1] * 0.0015)
    )

    active = projection > threshold

    # ----------------------------------------------
    # Find initial regions
    # ----------------------------------------------

    groups = []

    start = None

    for row, value in enumerate(active):

        if value and start is None:
            start = row

        elif not value and start is not None:

            end = row

            if end - start >= 8:
                groups.append(
                    (start, end)
                )

            start = None

    if start is not None:

        end = len(active)

        if end - start >= 8:
            groups.append(
                (start, end)
            )

    # ----------------------------------------------
    # Create initial boxes
    # ----------------------------------------------

    boxes = []

    for y1, y2 in groups:

        region = mask[y1:y2, :]

        columns = np.sum(
            region > 0,
            axis=0
        )

        xs = np.where(
            columns > 0
        )[0]

        if len(xs) == 0:
            continue

        x1 = int(xs[0])
        x2 = int(xs[-1])

        width = x2 - x1
        height = y2 - y1

        if width < 100:
            continue

        if height < 10:
            continue

        boxes.append(
            (
                x1,
                y1,
                width,
                height
            )
        )

    # ----------------------------------------------
    # Estimate normal handwriting line height
    # ----------------------------------------------

    if not boxes:
        return []

    heights = [
        h for x, y, w, h in boxes
        if h < 60
    ]

    if heights:

        median_height = np.median(
            heights
        )

    else:

        median_height = 30

    # ----------------------------------------------
    # Split tall regions
    # ----------------------------------------------

    final_boxes = []

    for box in boxes:

        x, y, w, h = box

        # If region is much taller than a normal line,
        # it is probably a paragraph.
        if h > median_height * 1.6:

            pieces = split_tall_region(
                image,
                box
            )

            if pieces:

                final_boxes.extend(
                    pieces
                )

            else:

                final_boxes.append(
                    box
                )

        else:

            final_boxes.append(
                box
            )

    # ----------------------------------------------
    # Sort top -> bottom
    # ----------------------------------------------

    final_boxes.sort(
        key=lambda b: b[1]
    )

    return final_boxes