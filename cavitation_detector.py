"""
Cavitation Detection and Fault Classification Module
=====================================================
Analyzes PINN-predicted bubble dynamics to detect cavitation faults
in centrifugal pumps.

Detection criteria:
    1. Bubble collapse: R(t) < 0.1 * R0
    2. Cavitation number: sigma(t) < sigma_critical = 0.3

Classification:
    - NORMAL: No collapse AND sigma > sigma_critical throughout
    - CAVITATION DETECTED: Otherwise

Author: Auto-generated for research paper
"""

import numpy as np
from rayleigh_plesset_pinn import (
    P_V, RHO_L, P0, OMEGA, SIGMA_CRITICAL, V_REF,
    DEFAULT_R0, DEFAULT_A
)


class CavitationDetector:
    """
    Cavitation fault detector for centrifugal pump analysis.

    Analyzes PINN-predicted bubble radius R(t) and computes:
        - Bubble collapse events
        - Local cavitation number sigma(t)
        - Fault classification with severity scoring
    """

    def __init__(self, R0=DEFAULT_R0, A=DEFAULT_A, sigma_critical=SIGMA_CRITICAL,
                 V_ref=V_REF, collapse_threshold=0.1):
        """
        Args:
            R0: Initial bubble radius [m]
            A: Pressure oscillation amplitude [Pa]
            sigma_critical: Cavitation number threshold
            V_ref: Reference flow velocity [m/s]
            collapse_threshold: Fraction of R0 below which collapse is detected
        """
        self.R0 = R0
        self.A = A
        self.sigma_critical = sigma_critical
        self.V_ref = V_ref
        self.collapse_threshold = collapse_threshold

    def compute_cavitation_number(self, t):
        """
        Compute cavitation number sigma(t) at given time points.

        sigma = (P_ref - P_v) / (0.5 * rho_l * V^2)

        where P_ref = P_inf(t) = P0 + A * sin(omega * t)

        Returns:
            sigma: cavitation number array
        """
        P_inf = P0 + self.A * np.sin(OMEGA * t)
        sigma = (P_inf - P_V) / (0.5 * RHO_L * self.V_ref**2)
        return sigma

    def detect_bubble_collapse(self, t, R):
        """
        Detect bubble collapse events where R(t) < collapse_threshold * R0.

        Returns:
            collapse_detected: bool
            collapse_times: array of times where collapse occurs
            min_radius: minimum radius observed
        """
        threshold = self.collapse_threshold * self.R0
        collapse_mask = R < threshold
        collapse_detected = np.any(collapse_mask)
        collapse_times = t[collapse_mask] if collapse_detected else np.array([])
        min_radius = np.min(R)

        return collapse_detected, collapse_times, min_radius

    def compute_collapse_velocity(self, t, R):
        """
        Compute bubble wall velocity dR/dt using finite differences.

        Returns:
            Rdot: velocity array
            max_collapse_velocity: maximum |dR/dt| (negative = collapse)
        """
        dt = np.diff(t)
        dR = np.diff(R)
        Rdot = dR / dt

        # Maximum collapse velocity (most negative velocity)
        max_collapse_velocity = np.min(Rdot) if len(Rdot) > 0 else 0.0

        return Rdot, abs(max_collapse_velocity)

    def compute_severity_score(self, t, R, sigma):
        """
        Compute cavitation severity score in [0, 1].

        Score components:
            - Radius ratio: how much the bubble collapses (0 = no collapse, 1 = full collapse)
            - Sigma violation: fraction of time sigma < sigma_critical
            - Velocity factor: normalized collapse velocity

        Returns:
            severity: float in [0, 1]
        """
        # Radius-based severity
        min_R = np.min(R)
        radius_severity = max(0, 1.0 - min_R / self.R0)

        # Sigma-based severity (fraction of time below threshold)
        sigma_violations = np.sum(sigma < self.sigma_critical) / len(sigma)

        # Velocity-based severity
        _, max_vel = self.compute_collapse_velocity(t, R)
        # Normalize by characteristic velocity (R0 * omega)
        char_velocity = self.R0 * OMEGA
        velocity_severity = min(1.0, max_vel / (10 * char_velocity))

        # Weighted average
        severity = 0.4 * radius_severity + 0.3 * sigma_violations + 0.3 * velocity_severity
        return np.clip(severity, 0.0, 1.0)

    def classify(self, t, R):
        """
        Full fault classification pipeline.

        Args:
            t: time array [s]
            R: predicted bubble radius array [m]

        Returns:
            result: dict with classification and all diagnostic info
        """
        # Compute cavitation number
        sigma = self.compute_cavitation_number(t)

        # Detect collapse events
        collapse_detected, collapse_times, min_radius = self.detect_bubble_collapse(t, R)

        # Check sigma violations
        sigma_violation = np.any(sigma < self.sigma_critical)
        sigma_min = np.min(sigma)

        # Compute collapse velocity
        Rdot, max_collapse_vel = self.compute_collapse_velocity(t, R)

        # Compute severity
        severity = self.compute_severity_score(t, R, sigma)

        # Classification decision
        if collapse_detected or sigma_violation:
            classification = "CAVITATION DETECTED"
            onset_time = collapse_times[0] if len(collapse_times) > 0 else t[sigma < self.sigma_critical][0]
        else:
            classification = "NORMAL"
            onset_time = None

        result = {
            'classification': classification,
            'collapse_detected': collapse_detected,
            'sigma_violation': sigma_violation,
            'onset_time': onset_time,
            'severity_score': severity,
            'min_radius': min_radius,
            'min_sigma': sigma_min,
            'max_collapse_velocity': max_collapse_vel,
            'collapse_times': collapse_times,
            'sigma': sigma,
            'Rdot': Rdot,
        }

        return result

    def print_report(self, result):
        """Print a formatted diagnostic report."""
        print(f"\n{'='*60}")
        print(f"  CAVITATION FAULT DETECTION REPORT")
        print(f"{'='*60}")
        print(f"  Classification:        {result['classification']}")
        print(f"  Collapse detected:     {result['collapse_detected']}")
        print(f"  Sigma violation:       {result['sigma_violation']}")
        print(f"  Minimum sigma:         {result['min_sigma']:.4f}")
        print(f"  Sigma critical:        {self.sigma_critical}")
        print(f"  Minimum bubble radius: {result['min_radius']:.6e} m")
        print(f"  Max collapse velocity: {result['max_collapse_velocity']:.6e} m/s")
        print(f"  Severity score:        {result['severity_score']:.4f} (0=none, 1=severe)")
        if result['onset_time'] is not None:
            print(f"  Onset time:            {result['onset_time']:.6f} s")
        print(f"{'='*60}")


if __name__ == "__main__":
    print("Testing Cavitation Detector module...")

    # Generate test data
    t = np.linspace(0, 0.1, 1000)

    # Normal scenario
    R_normal = DEFAULT_R0 * (1 + 0.01 * np.sin(OMEGA * t))
    detector = CavitationDetector(R0=DEFAULT_R0, A=500)
    result = detector.classify(t, R_normal)
    detector.print_report(result)

    # Cavitation scenario
    R_cavitation = DEFAULT_R0 * np.exp(-50 * t) * np.abs(np.cos(OMEGA * t))
    detector2 = CavitationDetector(R0=DEFAULT_R0, A=50000)
    result2 = detector2.classify(t, R_cavitation)
    detector2.print_report(result2)

    print("\nCavitation Detector module OK.")
