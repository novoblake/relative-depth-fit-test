"""
Does your evaluation fit a relative-depth prediction in the right space?

Give the evaluation a perfect prediction, o = alpha / z + beta. For a network that predicts inverse depth up to scale
and shift, a correct evaluation reports zero error. This script shows both fits on flat ground seen at a tilt.
Replace `z` with the reference depth of one of your own tilted images (valid pixels, as a 1-D array) to test your data.

  python perfect_prediction_test.py        (needs only numpy)
"""
import numpy as np


def line_fit(x, y):
    """least-squares y = p x + q (also works when x is constant, as for a nadir view of flat ground)"""
    A = np.stack([x, np.ones_like(x)], axis=1)
    return np.linalg.lstsq(A, y, rcond=None)[0]


def fit_in_inverse_depth(o, z):
    """correct: least squares of 1/z on o, then invert"""
    a, b = line_fit(o, 1.0 / z)
    return 1.0 / (a * o + b)


def fit_in_depth(o, z):
    """wrong for an inverse-depth network: least squares of z on o"""
    s, t = line_fit(o, z)
    return s * o + t


def absrel(estimate, z):
    return np.mean(np.abs(estimate - z) / z)


def flat_ground(tilt_deg, vfov_deg, height=100.0, rows=1000):
    """depth of flat ground in each image row of a camera tilted tilt_deg from nadir"""
    y = np.linspace(-1.0, 1.0, rows) * np.tan(np.radians(vfov_deg) / 2)
    th = np.radians(tilt_deg)
    return height / (np.cos(th) + y * np.sin(th))


if __name__ == "__main__":
    vfov = 53.0
    print(f"flat ground, vertical field of view {vfov:.0f} deg")
    print("tilt   AbsRel, fit in inverse depth   AbsRel, fit in depth   estimate from geometry")
    for tilt in (0, 15, 30, 45):
        z = flat_ground(tilt, vfov)
        o = 3.0 / z + 0.2                       # any alpha > 0 and any beta give the same result
        k = np.tan(np.radians(tilt)) * np.tan(np.radians(vfov) / 2)
        estimate = 4 * np.sqrt(3) / 27 * k ** 2 / (1 - k ** 2) ** (2 / 3)      # within 2 % of the exact value, k <= 0.7
        print(f"{tilt:4d}   {absrel(fit_in_inverse_depth(o, z), z):28.4f}   {absrel(fit_in_depth(o, z), z):20.4f}   "
              f"{estimate:22.4f}")

    height = 100.0
    print(f"\nhow far the middle of the image is mapped too low by the fit in depth, flying height {height:.0f} m")
    print("tilt   sag (m)   H k^2 / 3 (m)")
    for tilt in (0, 15, 30, 45):
        z = flat_ground(tilt, vfov, height, rows=1001)
        zh = fit_in_depth(3.0 / z + 0.2, z)
        k = np.tan(np.radians(tilt)) * np.tan(np.radians(vfov) / 2)
        mid = len(z) // 2
        sag = height * (zh[mid] - z[mid]) / z[mid]
        print(f"{tilt:4d}   {sag:7.2f}   {height * k ** 2 / 3:13.2f}")
