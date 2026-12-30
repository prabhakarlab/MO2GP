import numpy as np
import cv2 as cv
from scipy import interpolate

def carea(contour):
    if len(contour) < 3:
        return 0  # Avoid invalid areas for too few points
    return abs(cv.contourArea(contour.astype('float32')))

def ccenter(contour):
    return contour - np.mean(contour, axis=0)

def cclose(contour):
    return np.append(contour, [contour[0]], axis=0)

def corient(contour):
    contour = contour.copy()
    if not np.array_equal(contour[0], contour[-1]):
        contour = cclose(contour)  # Ensure closed
    x, y = contour[:, 0], contour[:, 1]
    if contour.dtype.kind in 'iu':
        x, y = x.astype(object), y.astype(object)  # Avoid integer overflow in the signed area
    area = np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]) + (x[-1] * y[0] - x[0] * y[-1])
    if area < 0:
        contour = np.flip(contour, axis=0)
    return contour

def _safe_integer_contour(contour):
    # Promote only integer contours whose coordinate differences/squares can overflow.
    if contour.dtype.kind in 'iu':
        points = contour.astype(np.float64)
        delta = np.diff(cclose(points), axis=0)
        if contour.dtype.kind == 'u' or np.any(np.sum(delta**2, axis=1) > np.iinfo(contour.dtype).max):
            return points
    return contour

def cperimcum(contour):
    contour = cclose(_safe_integer_contour(contour))
    dx = np.diff(contour[:, 0])
    dy = np.diff(contour[:, 1])
    return np.insert(np.cumsum(np.sqrt(dx ** 2 + dy ** 2)), 0, 0)

def cperim(contour):
    return cperimcum(contour)[-1]

def edi(pt1, pt2, r=0.5):
    return r * (pt2 - pt1) + pt1

def csmooth(contour, n=0):
    if n == 0:
        return contour
    for _ in range(n):
        contour_fwd = np.roll(contour, shift=1, axis=0)
        contour_bwd = np.roll(contour, shift=-1, axis=0)
        contour = contour / 2 + contour_fwd / 4 + contour_bwd / 4
    return contour

def remove_duplicate_points(contour):
    return np.array(list(dict.fromkeys(tuple(row) for row in contour)))

def cinterpolate(contour, n=100, coarse=True, spline=True):
    """
    Interpolates a contour using arc-length resampling and optional periodic B-spline interpolation.
    
    Parameters:
    -----------
    contour : np.ndarray
        Input contour as a 2D numpy array (N x 2).
    n : int
        Number of points after interpolation. Default is 100.
    coarse : bool
        Whether to perform initial coarse interpolation. Default is True.
    spline : bool
        Whether to apply periodic B-spline interpolation (s=0). Default is True.
    
    Returns:
    -----------
    np.ndarray
        Interpolated contour.
    """
    if contour.shape[0] < 4:
        raise ValueError("Contour must have at least 4 points for interpolation.")

    # Remove duplicate points while preserving their order
    contour = remove_duplicate_points(contour)
    if n <= 0:
        raise ValueError("The number of interpolation points must be positive.")
    if len(contour) < 2:
        raise ValueError("Contour must contain at least two distinct points.")

    # Coarse interpolation (ensures uniform spacing)
    if coarse:
        contour = _safe_integer_contour(contour)
        orig = cperimcum(contour)
        if orig[-1] == 0:
            raise ValueError("Contour perimeter must be positive.")
        targ = np.linspace(0, orig[-1], n+1)
        cout = np.zeros((n, 2))
        cout[0] = contour[0]

        # Use searchsorted and vectorized interpolation for float64 contours.
        # Preserve the original scalar arithmetic for other dtypes.
        if contour.dtype == np.float64 and np.isfinite(orig).all() and np.all(orig[1:] >= orig[:-1]):
            k = np.searchsorted(orig, targ[1:n], side='right') - 1
            segment_length = orig[k+1] - orig[k]
            valid = segment_length >= 1e-9
            cout[1:][~valid] = contour[k[~valid]]
            k = k[valid]
            r = (targ[1:n][valid] - orig[k]) / segment_length[valid]
            cout[1:][valid] = edi(contour[k % len(contour)], contour[(k+1) % len(contour)], r[:, None])
        else:
            for i in range(1, n):
                valid_indices = np.where(orig <= targ[i])[0]
                k = valid_indices[-1] if len(valid_indices) > 0 else 0
                segment_length = orig[k+1] - orig[k]
                if segment_length < 1e-9:
                    cout[i] = contour[k]
                else:
                    r = (targ[i] - orig[k]) / segment_length
                    cout[i] = edi(contour[k % len(contour)], contour[(k+1) % len(contour)], r)
    else:
        cout = contour.copy()

    # Spline interpolation
    if spline:
        x, y = cout[:, 0], cout[:, 1]
        try:
            tck, u = interpolate.splprep([x, y], s=0, per=True)
            xi, yi = interpolate.splev(np.linspace(0, 1, n+1), tck)
            cout = np.column_stack((xi[:-1], yi[:-1]))
        except Exception as e:
            print(f"Warning: Spline interpolation failed: {e}. Skipping spline.")
            return cout  # Return without spline
    return cout


def preprocess(contour, n_interp=100, n_smooth=5, scale='area'):
    contour = cinterpolate(corient(ccenter(contour)), n=n_interp)
    if n_smooth > 0:
        contour = cinterpolate(csmooth(contour, n=n_smooth), n=n_interp)
    
    if scale == 'area':
        area = np.sqrt(carea(contour))
        if area > 0:
            contour /= area
    elif scale == 'perimeter':
        perim = cperim(contour)
        if perim > 0:
            contour /= perim
    contour = ccenter(contour)
    return contour
