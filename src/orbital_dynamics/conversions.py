"""Convert Cartesian states and Keplerian elements using SI units.

Keplerian elements are ordered as [a, e, i, omega, raan, nu], with a in
metres, e dimensionless, and angles in radians. Cartesian states are
[x, y, z, vx, vy, vz], with positions in metres and velocities in m/s.
"""

import numpy as np
import pyorb


def _validate_mu(mu_m3_s2: float) -> None:
    """Validate the standard gravitational parameter.

    Args:
        mu_m3_s2 (float): Gravitational parameter, m^3/s^2.

    Raises:
        ValueError: If the parameter is nonfinite or nonpositive.
    """
    if not np.isfinite(mu_m3_s2) or mu_m3_s2 <= 0:
        raise ValueError("Gravitational parameter mu must be finite and positive.")


def cartesian_to_keplerian(state_si: np.ndarray, mu_m3_s2: float) -> np.ndarray:
    """Convert a Cartesian state to osculating Keplerian elements.

    Args:
        state_si (np.ndarray): State of shape (6,) ordered as
            [x, y, z, vx, vy, vz]; positions in m and velocities in m/s.
        mu_m3_s2 (float): Gravitational parameter, m^3/s^2.

    Returns:
        np.ndarray: Elements of shape (6,) ordered as
            [a, e, i, omega, raan, nu]. Semi-major axis in m,
            eccentricity dimensionless, and all angles in rad.

    Raises:
        ValueError: If the state or gravitational parameter is invalid,
            the trajectory is radial or degenerate, or the resulting
            orbit is not elliptical.
    """
    _validate_mu(mu_m3_s2)
    state_si = np.asarray(state_si, dtype=float)

    if state_si.shape != (6,):
        raise ValueError("Cartesian state must contain exactly six values.")
    if not np.all(np.isfinite(state_si)):
        raise ValueError("Cartesian state must contain finite values.")

    position_m = state_si[:3]
    velocity_m_s = state_si[3:]
    position_norm_m = np.linalg.norm(position_m)
    speed_m_s = np.linalg.norm(velocity_m_s)

    if position_norm_m == 0:
        raise ValueError("Position vector must not be zero.")

    angular_momentum_norm_m2_s = np.linalg.norm(np.cross(position_m, velocity_m_s))
    if angular_momentum_norm_m2_s <= 1e-12 * position_norm_m * speed_m_s:
        raise ValueError("Radial trajectories are not supported.")

    elements_si = np.asarray(pyorb.cart_to_kep(state_si, mu=mu_m3_s2, degrees=False), dtype=float)

    if elements_si.shape != (6,) or not np.all(np.isfinite(elements_si)):
        raise ValueError("Failed to calculate finite Keplerian elements.")
    if elements_si[1] >= 1:
        raise ValueError("Only elliptical orbits (e < 1) are currently supported.")

    return elements_si


def keplerian_to_cartesian(elements_si: np.ndarray, mu_m3_s2: float) -> np.ndarray:
    """Convert elliptical Keplerian elements to a Cartesian state.

    Args:
        elements_si (np.ndarray): Elements of shape (6,) ordered as
            [a, e, i, omega, raan, nu]. Semi-major axis in m,
            eccentricity dimensionless, and all angles in rad.
        mu_m3_s2 (float): Gravitational parameter, m^3/s^2.

    Returns:
        np.ndarray: State of shape (6,) ordered as
            [x, y, z, vx, vy, vz]; positions in m and velocities in m/s.

    Raises:
        ValueError: If elements or the gravitational parameter are
            invalid or the computed state is nonfinite.
    """
    _validate_mu(mu_m3_s2)
    elements_si = np.asarray(elements_si, dtype=float)

    if elements_si.shape != (6,):
        raise ValueError("Keplerian elements must contain exactly six values.")
    if not np.all(np.isfinite(elements_si)):
        raise ValueError("Keplerian elements must contain finite values.")

    semi_major_axis_m, e, inclination_rad, _, _, _ = elements_si

    if semi_major_axis_m <= 0:
        raise ValueError("Semi-major axis must be positive.")
    if not 0 <= e < 1:
        raise ValueError("Only elliptical orbits (0 <= e < 1) are supported.")
    if not 0 <= inclination_rad <= np.pi:
        raise ValueError("Inclination must be between 0 and pi radians.")

    state_si = np.asarray(pyorb.kep_to_cart(elements_si, mu=mu_m3_s2, degrees=False), dtype=float)

    if state_si.shape != (6,) or not np.all(np.isfinite(state_si)):
        raise ValueError("Failed to calculate a finite Cartesian state.")

    return state_si


def sample_orbit(elements_si: np.ndarray, mu_m3_s2: float, samples: int = 181) -> np.ndarray:
    """Sample Cartesian positions along an elliptical Keplerian orbit.

    Args:
        elements_si (np.ndarray): Elements of shape (6,) ordered as
            [a, e, i, omega, raan, nu]. Semi-major axis in m,
            eccentricity dimensionless, and angles in rad.
            The input true anomaly is replaced with evenly spaced values.
        mu_m3_s2 (float): Gravitational parameter, m^3/s^2.
        samples (int): Number of points, at least 2.

    Returns:
        np.ndarray: Cartesian positions of shape (samples, 3), in m.

    Raises:
        ValueError: If the sample count, elements, or gravitational
            parameter are invalid or generated positions are nonfinite.
    """
    if (
        isinstance(samples, (bool, np.bool_))
        or not isinstance(samples, (int, np.integer))
        or samples < 2
    ):
        raise ValueError("Number of samples must be an integer >= 2.")

    elements_si = np.asarray(elements_si, dtype=float)
    keplerian_to_cartesian(elements_si, mu_m3_s2)

    orbital_elements_si = np.repeat(elements_si[:, np.newaxis], samples, axis=1)
    orbital_elements_si[5, :] = np.linspace(0.0, 2.0 * np.pi, samples)

    states_si = np.asarray(
        pyorb.kep_to_cart(orbital_elements_si, mu=mu_m3_s2, degrees=False), dtype=float
    )
    if states_si.shape != (6, samples) or not np.all(np.isfinite(states_si)):
        raise ValueError("Failed to generate finite orbital positions.")

    return states_si[:3, :].T.copy()


def describe_orbital_angles(
    elements_si: np.ndarray,
    eccentricity_tolerance: float = 1e-8,
    inclination_tolerance_rad: float = 1e-8,
) -> dict[str, float | str]:
    """Report orbital angles that remain defined for circular or equatorial orbits.

    Args:
        elements_si (np.ndarray): Keplerian elements of shape (6,),
            [a, e, i, omega, raan, nu]; a in m, angles in rad.
        eccentricity_tolerance (float): Dimensionless threshold for
            treating an orbit as circular.
        inclination_tolerance_rad (float): Threshold for treating an
            orbit as equatorial, in rad.

    Returns:
        dict[str, float | str]: Dictionary with orbit type and the
            physically defined angles; angular values are in rad.

    Raises:
        ValueError: If elements or tolerances are invalid.
    """
    elements_si = np.asarray(elements_si, dtype=float)
    if elements_si.shape != (6,) or not np.all(np.isfinite(elements_si)):
        raise ValueError("Expected six finite Keplerian elements.")

    if (
        not np.isfinite(eccentricity_tolerance)
        or eccentricity_tolerance <= 0
        or not np.isfinite(inclination_tolerance_rad)
        or inclination_tolerance_rad <= 0
    ):
        raise ValueError("Tolerances must be finite and positive.")

    _, e, i_rad, omega_rad, raan_rad, nu_rad = elements_si
    if e < 0 or not 0 <= i_rad <= np.pi:
        raise ValueError("Invalid eccentricity or inclination.")

    circular = e <= eccentricity_tolerance
    equatorial = min(i_rad, abs(np.pi - i_rad)) <= inclination_tolerance_rad

    def normalized(angle_rad: float) -> float:
        return float(angle_rad % (2.0 * np.pi))

    if circular and equatorial:
        return {
            "type": "circular_equatorial",
            "true_longitude_rad": normalized(raan_rad + omega_rad + nu_rad),
        }
    if circular:
        return {
            "type": "circular_inclined",
            "raan_rad": normalized(raan_rad),
            "argument_of_latitude_rad": normalized(omega_rad + nu_rad),
        }
    if equatorial:
        return {
            "type": "elliptical_equatorial",
            "longitude_of_periapsis_rad": normalized(raan_rad + omega_rad),
            "true_anomaly_rad": normalized(nu_rad),
        }
    return {
        "type": "elliptical_inclined",
        "argument_of_periapsis_rad": normalized(omega_rad),
        "raan_rad": normalized(raan_rad),
        "true_anomaly_rad": normalized(nu_rad),
    }
